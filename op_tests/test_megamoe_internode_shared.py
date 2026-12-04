# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""MegaMoEInternode ``shared_in`` tiles (mega_moe_internode/shared_expert.py) on one GPU.

The shared expert of Kimi-K3 (hidden 7168, intermediate 2 x 3072, SiTUv2 beta 4 / linear beta 25) with the
dense model's per-token FP8 tensors: E4M3 rows with one FP32 scale a row, E4M3 weights in the (16, 16)
preshuffle with one FP32 scale a channel. Each tile runs standalone (one workgroup a unit) and is checked
against PyTorch:

  gemm1   the MXFP8 activation it writes, decoded, against SiTUv2 of the BF16 gate / up of the reference GEMM
  gemm2   its BF16 rows from that same activation (only the accumulation order differs)
  exact   its BF16 rows against the chain with an unquantized activation: the kernel's activation is group-32
          MXFP8, the dense one per-token FP8; both land ~2.6% (rel-L2) from it on random data, ~3.7% apart
  chain   its BF16 rows against the dense chain (per-token FP8 activation, as gemm_a8w8_bpreshuffle runs it)
  rows    rows past the call's are left untouched

    python3 op_tests/test_megamoe_internode_shared.py
    python3 op_tests/test_megamoe_internode_shared.py --rows 150 --block-m 64 --bench
"""

import argparse

import flydsl.expr as fx
import torch

from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.kernels.mega_moe_internode import shared_expert as se
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from aiter.ops.shuffle import shuffle_weight

MODEL_DIM, INTER_DIM, BETA, LINEAR_BETA = 7168, 6144, 4.0, 25.0
ROWS = [
    1,
    2,
    15,
    16,
    17,
    31,
    32,
    33,
    63,
    64,
    65,
    100,
    128,
    150,
    190,
    191,
    192,
    255,
    256,
]
_F8 = torch.float8_e4m3fn
_F8_MAX = 448.0
_launchers = {}


def per_token_fp8(x):
    """Per-token E4M3 and its FP32 row scales (dynamic_per_token_scaled_quant's math)."""
    amax = x.float().abs().amax(dim=-1).clamp(min=1e-10)
    scale = amax / _F8_MAX
    return (x.float() / scale[:, None]).clamp(-_F8_MAX, _F8_MAX).to(_F8), scale


def situv2(gate, up, beta=BETA, linear_beta=LINEAR_BETA):
    return (
        beta
        * torch.tanh(gate / beta)
        * torch.sigmoid(gate)
        * linear_beta
        * torch.tanh(up / linear_beta)
    )


def shared_weights(model_dim, inter_dim, device, seed=0):
    """Random per-channel FP8 weights: (raw gate_up, its scales, raw down, its scales) + preshuffled copies."""
    gen = torch.Generator(device=device).manual_seed(seed)

    def weight(rows, cols):
        w = torch.randn((rows, cols), device=device, generator=gen) / cols**0.5
        amax = w.abs().amax(dim=1).clamp(min=1e-10)
        scale = amax / _F8_MAX
        return (w / scale[:, None]).to(_F8), scale.float().contiguous()

    gu, gus = weight(2 * inter_dim, model_dim)
    dn, dns = weight(model_dim, inter_dim)
    return (
        gu,
        gus,
        dn,
        dns,
        shuffle_weight(gu, layout=(16, 16)),
        shuffle_weight(dn, layout=(16, 16)),
    )


def reference_gate_up(x_q, x_scale, gu, gus):
    """BF16 gate / up (the dense GEMM's output), as FP32."""
    y = (x_q.float() @ gu.float().t()) * x_scale[:, None] * gus[None, :]
    return y.to(torch.bfloat16).float()


def gated_act(gate, up, act="situv2", beta=BETA, linear_beta=LINEAR_BETA):
    if act == "situv2":
        return situv2(gate, up, beta, linear_beta)
    return torch.nn.functional.silu(gate) * up


def reference_chain(
    x_q,
    x_scale,
    gu,
    gus,
    dn,
    dns,
    inter_dim,
    act="situv2",
    beta=BETA,
    linear_beta=LINEAR_BETA,
):
    """The dense chain: gate_up -> activation -> per-token FP8 -> down, BF16 rows."""
    gate, up = reference_gate_up(x_q, x_scale, gu, gus).split(inter_dim, dim=-1)
    a_q, a_scale = per_token_fp8(gated_act(gate, up, act, beta, linear_beta))
    return ((a_q.float() @ dn.float().t()) * a_scale[:, None] * dns[None, :]).to(
        torch.bfloat16
    )


def decode_activation(q, qs, layout, rows):
    """The MXFP8 activation GEMM1 writes (GEMM2's fragment order, per m-tile), as FP32 [rows, inter]."""
    bm, inter = layout.bm, layout.inter_dim
    kt2 = inter // 128
    device = q.device
    r = torch.arange(rows, device=device)
    c = torch.arange(inter, device=device)
    mt, rr = (r // bm)[:, None], (r % bm)[:, None]
    rb, rl = rr >> 4, rr & 15
    gk, half, kb = (c >> 7)[None, :], ((c >> 6) & 1)[None, :], ((c >> 4) & 3)[None, :]
    off = (
        mt * (bm * inter)
        + ((rb * kt2 + gk) * 2 + half) * 1024
        + (kb * 16 + rl) * 16
        + (c & 15)[None, :]
    )
    s_off = (
        mt * (bm * inter // 32)
        + (rb * kt2 + gk) * 64
        + rl * 4
        + ((c >> 5) & 3)[None, :]
    )
    vals = q.view(_F8).flatten()[off.flatten()].float().view(rows, inter)
    exps = qs.flatten()[s_off.flatten()].to(torch.int32).view(rows, inter)
    return vals * torch.exp2((exps - 127).float())


def run_tile(which, layout, args, rows):
    key = (which, layout.key())
    if key not in _launchers:
        _launchers[key] = se.compile_shared_test(
            which=which,
            layout=layout,
            act="situv2",
            situ_beta=BETA,
            situ_linear_beta=LINEAR_BETA,
        )
    exe, n_units = _launchers[key]
    tiles = (rows + layout.bm - 1) // layout.bm
    stream = fx.Stream(torch.cuda.current_stream().cuda_stream)
    ptrs = [fx.Int64(t.data_ptr() if t is not None else 0) for t in args]
    _run_compiled(exe, *ptrs, fx.Int32(rows), fx.Int32(tiles * n_units), stream)


def rel_l2(ref, out):
    ref, out = ref.float(), out.float()
    return ((out - ref).norm() / ref.norm().clamp(min=1e-20)).item()


def check(
    rows,
    block_m,
    model_dim=MODEL_DIM,
    inter_dim=INTER_DIM,
    tol_act=4e-2,
    tol_g2=1e-2,
    tol_exact=4e-2,
    tol_chain=6e-2,
):
    device = torch.device("cuda")
    layout = se.SharedLayout(
        model_dim=model_dim,
        inter_dim=inter_dim,
        bm=block_m,
        nw=8,
        max_rows=max(rows, 1),
    )
    gu, gus, dn, dns, gu_sh, dn_sh = shared_weights(model_dim, inter_dim, device)
    gen = torch.Generator(device=device).manual_seed(1000 + rows)
    x = torch.randn((rows, model_dim), device=device, generator=gen).to(torch.bfloat16)
    x_q, x_scale = per_token_fp8(x)
    m_tiles = layout.m_tiles
    q = torch.full(
        (m_tiles * layout.act_tile_bytes,), 0x7F, dtype=torch.uint8, device=device
    )
    qs = torch.full(
        (m_tiles * layout.act_scale_tile_bytes,), 0, dtype=torch.uint8, device=device
    )
    run_tile(1, layout, (x_q, x_scale, gu_sh, gus, q, qs), rows)
    # Rows past the call's: sentinel rows must survive.
    out = torch.full((rows + 16, model_dim), 7.0, dtype=torch.bfloat16, device=device)
    run_tile(2, layout, (q, qs, dn_sh, dns, out, None), rows)
    torch.cuda.synchronize()

    gate, up = reference_gate_up(x_q, x_scale, gu, gus).split(inter_dim, dim=-1)
    act_ref = situv2(gate, up)
    act = decode_activation(q, qs, layout, rows)
    g2_ref = ((act @ dn.float().t()) * dns[None, :]).to(torch.bfloat16)
    exact_ref = ((act_ref @ dn.float().t()) * dns[None, :]).to(torch.bfloat16)
    chain_ref = reference_chain(x_q, x_scale, gu, gus, dn, dns, inter_dim)
    res = {
        "rows": rows,
        "block_m": block_m,
        "act": rel_l2(act_ref, act),
        "gemm2": rel_l2(g2_ref, out[:rows]),
        "exact": rel_l2(exact_ref, out[:rows]),
        "chain": rel_l2(chain_ref, out[:rows]),
        "tail_intact": bool((out[rows:] == 7.0).all().item()),
    }
    res["ok"] = (
        res["act"] < tol_act
        and res["gemm2"] < tol_g2
        and res["exact"] < tol_exact
        and res["chain"] < tol_chain
        and res["tail_intact"]
    )
    return res


def bench(rows, block_m, iters=50):
    """Standalone tile time on the whole GPU (an upper bound on what the persistent kernel's idle CTAs need)."""
    device = torch.device("cuda")
    layout = se.SharedLayout(
        model_dim=MODEL_DIM, inter_dim=INTER_DIM, bm=block_m, nw=8, max_rows=rows
    )
    _gu, gus, _dn, dns, gu_sh, dn_sh = shared_weights(MODEL_DIM, INTER_DIM, device)
    x_q, x_scale = per_token_fp8(
        torch.randn((rows, MODEL_DIM), device=device).to(torch.bfloat16)
    )
    q = torch.empty(
        layout.m_tiles * layout.act_tile_bytes, dtype=torch.uint8, device=device
    )
    qs = torch.empty(
        layout.m_tiles * layout.act_scale_tile_bytes, dtype=torch.uint8, device=device
    )
    out = torch.empty((rows, MODEL_DIM), dtype=torch.bfloat16, device=device)
    times = {}
    for which, args in (
        (1, (x_q, x_scale, gu_sh, gus, q, qs)),
        (2, (q, qs, dn_sh, dns, out, None)),
    ):
        run_tile(which, layout, args, rows)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        start.record()
        for _ in range(iters):
            run_tile(which, layout, args, rows)
        end.record()
        torch.cuda.synchronize()
        times[f"gemm{which}_us"] = start.elapsed_time(end) * 1000 / iters
    return times


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--rows", type=int, nargs="*", default=ROWS)
    p.add_argument("--block-m", type=int, nargs="*", default=[32, 64, 128])
    p.add_argument(
        "--bench", action="store_true", help="also time each tile standalone"
    )
    args = p.parse_args()
    if get_gfx_runtime() != "gfx950":
        print(f"skipped: needs gfx950, got {get_gfx_runtime()}")
        return
    failed = 0
    for block_m in args.block_m:
        for rows in args.rows:
            res = check(rows, block_m)
            if args.bench:
                res.update(bench(rows, block_m))
            failed += not res["ok"]
            print(
                " ".join(
                    f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                    for k, v in res.items()
                )
            )
    if failed:
        raise SystemExit(f"{failed} case(s) failed")
    print("all passed")


if __name__ == "__main__":
    main()
