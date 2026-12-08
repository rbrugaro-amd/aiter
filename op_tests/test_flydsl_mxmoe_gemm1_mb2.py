# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""MXMOE GEMM1 ``_mb2``: one workgroup tile covers two sort blocks of one expert.

``flydsl_mxmoe_g1_a4w4_128x256x256_situv2_mb2`` keeps the 128-row sorting (and
GEMM2) of ``flydsl_mxmoe_g1_a4w4_128x256x256_situv2`` and must hand GEMM2 the same
bytes: the MXFP4 codes and E8M0 scales of every live sorted row, and so the same
fused_moe output. The routing below gives experts 1, 2, 3 and 9+ sort blocks
(pairs, solo blocks, and runs past the pairing lookback).

Run directly for the Kimi-K3.1 shape: ``python op_tests/test_flydsl_mxmoe_gemm1_mb2.py --k31``.
"""

import argparse
import csv
import os
import tempfile

import pytest
import torch

import aiter.fused_moe as fm
from aiter import ActivationType, QuantType, dtypes
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.ops.flydsl.mxfp4_kname import _parse_mxfp4_g1_kname
from aiter.ops.shuffle import moe_shuffle_scale, moe_shuffle_weight

BASE = "flydsl_mxmoe_g1_a4w4_128x256x256_situv2"
MB2 = BASE + "_mb2"
G2 = "flydsl_moe2_layout_afp4_wfp4_bf16_t128x256x128_reduce_sbm128"

_SKIP = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx_runtime() != "gfx950",
    reason="gfx950 FlyDSL required",
)


def test_mb2_kernel_name():
    assert _parse_mxfp4_g1_kname(MB2)["m_blocks"] == 2
    assert _parse_mxfp4_g1_kname(BASE)["m_blocks"] == 1
    p = _parse_mxfp4_g1_kname(MB2)
    assert (p["BM"], p["BN"], p["BK"], p["act"]) == (128, 256, 256, "situv2")


@pytest.mark.parametrize(
    "kw",
    [
        dict(BM=64),
        dict(use_nt=True),
        dict(a_dtype="fp8"),
        dict(out_dtype="fp8"),
    ],
)
def test_mb2_rejects_other_pipelines(kw):
    from aiter.ops.flydsl.mxfp4_gemm1_kernels import _assert_supported

    args = dict(
        D_HIDDEN=3584,
        D_INTER=3072,
        BM=128,
        use_nt=False,
        inline_quant=False,
        m_blocks=2,
        act="situv2",
    )
    args.update(kw)
    with pytest.raises(NotImplementedError):
        _assert_supported(**args)


def _expert_loads(E, tokens, topk, device):
    """topk ids giving experts 1, 2, 3, ~15 and 36 sort blocks of 128 rows.

    Expert e gets rows[e] tokens; dealing the expert-sorted slots over tokens
    column by column gives every token topk distinct experts (rows[e] <= tokens).
    """
    small = [1, 64, 128, 129, 200, 256, 257, 300, 385, 4500]
    total = tokens * topk
    rest = E - len(small)
    left = total - sum(small)
    rows = small + [left // rest + (1 if i < left % rest else 0) for i in range(rest)]
    assert max(rows) <= tokens and sum(rows) == total
    slots = torch.repeat_interleave(torch.arange(E), torch.tensor(rows))
    ids = slots.view(topk, tokens).t().contiguous()
    return ids.to(torch.int32).to(device)


def _make_case(tokens, E, hidden, inter, topk, seed, skew):
    torch.manual_seed(seed)
    g = torch.Generator(device="cuda").manual_seed(seed)

    def mx(rows, cols, gate_up):
        q = torch.randint(
            0, 256, (E, rows, cols // 2), generator=g, device="cuda", dtype=torch.uint8
        )
        s = torch.randint(
            118, 123, (E * rows, cols // 32), generator=g, device="cuda", dtype=torch.uint8
        )
        w = moe_shuffle_weight(q.view(dtypes.fp4x2), experts_cnt=E, gate_up=gate_up)
        w.is_shuffled = True
        return w, moe_shuffle_scale(s, E, gate_up=gate_up)

    w1, w1_scale = mx(2 * inter, hidden, True)
    w2, w2_scale = mx(hidden, inter, False)
    x = torch.randn(tokens, hidden, generator=g, device="cuda").to(dtypes.bf16)
    if skew == "blocks":
        topk_ids = _expert_loads(E, tokens, topk, "cuda")
        topk_weights = torch.rand(tokens, topk, generator=g, device="cuda")
        topk_weights /= topk_weights.sum(-1, keepdim=True)
    else:
        logits = torch.randn(tokens, E, generator=g, device="cuda")
        logits += float(skew) * torch.randn(E, generator=g, device="cuda")
        topk_weights, topk_ids = torch.softmax(logits, -1).topk(topk, -1)
        topk_ids = topk_ids.to(torch.int32)
    return dict(
        hidden_states=x,
        w1=w1,
        w2=w2,
        topk_weight=topk_weights,
        topk_ids=topk_ids,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
    )


def _select(csv_dir, case, kn1):
    tokens, hidden = case["hidden_states"].shape
    row = {
        "gfx": get_gfx_runtime(),
        "cu_num": get_cu_num(),
        "token": 1 << (tokens - 1).bit_length(),
        "model_dim": hidden,
        "inter_dim": case["w2"].shape[-1] * 2,
        "expert": case["w1"].shape[0],
        "topk": case["topk_ids"].shape[1],
        "act_type": ActivationType.Situv2,
        "dtype": dtypes.bf16,
        "q_dtype_a": dtypes.fp4x2,
        "q_dtype_w": dtypes.fp4x2,
        "q_type": QuantType.per_1x32,
        "use_g1u1": 1,
        "doweight_stage1": 0,
        "block_m": 128,
        "ksplit": 0,
        "kernelName1": kn1,
        "kernelName2": G2,
        "us": 1.0,
        "run_1stage": 0,
    }
    path = os.path.join(csv_dir, f"{kn1}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        w.writeheader()
        w.writerow(row)
    os.environ["AITER_CONFIG_FMOE"] = path
    fm.cfg_2stages = None
    if hasattr(fm, "cfg_2stages_stage2_fp8"):
        fm.cfg_2stages_stage2_fp8 = ({}, {})
    fm.AITER_CONFIGS.get_config_file.cache_clear()
    fm.get_2stage_cfgs.cache_clear()


def _unshuffle(scale):
    r, c = scale.shape
    return (
        scale.view(r // 32, c // 8, 4, 16, 2, 2)
        .permute(0, 5, 3, 1, 4, 2)
        .reshape(r, c)
    )


def _gemm2_input(case):
    tokens = case["hidden_states"].shape[0]
    topk = case["topk_ids"].shape[1]
    inter = case["w2"].shape[-1] * 2
    kw = dict(activation=ActivationType.Situv2, quant_type=QuantType.per_1x32)
    inputs = fm.fused_moe_prepare_stage2(**case, **kw)
    num_valid = int(inputs._args[4][0])
    ids = inputs._args[2][:num_valid].long()
    live = ((ids & 0xFFFFFF) < tokens) & ((ids >> 24) < topk)
    codes = inputs.a2.view(torch.uint8)
    scales = _unshuffle(inputs.a2_scale.view(torch.uint8))
    return {
        "codes": codes.view(-1, codes.shape[-1])[:num_valid][live].clone(),
        "scales": scales[:num_valid][live][:, : inter // 32].clone(),
        "out": fm.fused_moe(**case, **kw).clone(),
        "blocks": torch.bincount(
            torch.bincount(inputs._args[3][: num_valid // 128].long())
        ).tolist(),
    }


def _compare(case, label):
    env = {k: os.environ.get(k) for k in ("AITER_SITUV2_A4W4", "AITER_CONFIG_FMOE")}
    os.environ["AITER_SITUV2_A4W4"] = "1"
    try:
        with tempfile.TemporaryDirectory() as d:
            got = {}
            for kn1 in (BASE, MB2):
                _select(d, case, kn1)
                got[kn1] = _gemm2_input(case)
    finally:
        for k, v in env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        fm.cfg_2stages = None
        fm.AITER_CONFIGS.get_config_file.cache_clear()
        fm.get_2stage_cfgs.cache_clear()
    ref, mb = got[BASE], got[MB2]
    print(f"{label}: experts by sort blocks {ref['blocks']}")
    for k in ("codes", "scales", "out"):
        diff = int((ref[k] != mb[k]).sum())
        assert diff == 0, f"{label}: {k} differs in {diff} bytes"
    assert torch.isfinite(mb["out"].float()).all(), f"{label}: non-finite output"


SMALL = dict(E=56, hidden=3584, inter=3072, topk=16)  # Kimi-K3 E56


@_SKIP
@pytest.mark.parametrize("tokens,skew", [(6000, "blocks"), (2048, 0.0), (2048, 2.0)])
def test_mb2_matches_base_small(tokens, skew):
    """56 experts: experts with 1, 2, 3, ~15 and 36 sort blocks, and random routing."""
    case = _make_case(tokens, seed=7, skew=skew, **SMALL)
    _compare(case, f"E56 tokens={tokens} skew={skew}")


@_SKIP
def test_mb2_large_launch_falls_back(monkeypatch):
    """Past MB_MAX_BLOCKS sort blocks the launch runs the single-block kernel."""
    import aiter.ops.flydsl.kernels.mxfp4_gemm1 as k
    import aiter.ops.flydsl.mxfp4_gemm1_kernels as g1

    monkeypatch.setattr(k, "MB_MAX_BLOCKS", 4)
    m_blocks = []
    orig = g1._get_compiled_mxfp4_gemm1_port

    def spy(*a, **kw):
        m_blocks.append(a[-1] if len(a) >= 21 else kw.get("m_blocks", 1))
        return orig(*a, **kw)

    monkeypatch.setattr(g1, "_get_compiled_mxfp4_gemm1_port", spy)
    case = _make_case(2048, seed=3, skew=0.0, **SMALL)
    _compare(case, "fallback")
    assert m_blocks and set(m_blocks) == {1}, m_blocks


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--k31", action="store_true", help="Kimi-K3.1 shape (896x3584x3072, top-16)")
    p.add_argument("--tokens", type=int, nargs="+", default=[1800, 4096, 8139, 8192, 12000, 16384])
    p.add_argument("--skews", nargs="+", default=["0.0", "2.0"])
    a = p.parse_args()
    if not a.k31:
        for tokens, skew in ((6000, "blocks"), (2048, 0.0), (2048, 2.0)):
            test_mb2_matches_base_small(tokens, skew)
        return
    for tokens in a.tokens:
        for skew in a.skews:
            case = _make_case(tokens, E=896, hidden=3584, inter=3072, topk=16, seed=11, skew=skew)
            _compare(case, f"k31 tokens={tokens} skew={skew}")
            del case
            torch.cuda.empty_cache()
    print("all equal")


if __name__ == "__main__":
    main()
