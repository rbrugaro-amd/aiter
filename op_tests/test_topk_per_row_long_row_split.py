# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Decode top-k long-row split (AITER_TOPK_DECODE_LONG_ROW_SPLIT, off by default).

The gate: off unless the flag is set; set, it admits only its own band on its
own arches, and leaves the adaptive bands and every other shape alone.

The kernel: on planes of mostly short rows with a few long ones (a DCP rank's
local decode logits when one request holds a far longer context), the split
kernel must select what the one-block kernel selects. Stable: the same indices
in the same (ascending) order and the same values, ties to the smaller index.
Unstable: the same set of indices per row, each with its own logit. Both
against a host reference, eager and on a replayed CUDA graph.

    python -m pytest op_tests/test_topk_per_row_long_row_split.py
"""

import pytest
import torch

from aiter.ops import topk
from aiter.ops import topk_decode_gate as gate

POISON = 1.0e30  # past every live length: a kernel that reads it selects it


def _arch():
    from aiter.jit.utils.chip_info import get_gfx_runtime

    return get_gfx_runtime()


needs_gfx950 = pytest.mark.skipif(
    not torch.cuda.is_available() or _arch() != "gfx950",
    reason="the long-row split band is gfx950 only",
)


# ---------------------------------------------------------------------- gate


def test_flag_off_by_default(monkeypatch):
    monkeypatch.delenv("AITER_TOPK_DECODE_LONG_ROW_SPLIT", raising=False)
    import importlib

    fresh = importlib.reload(gate)
    try:
        assert fresh._LONG_ROW_SPLIT is False
    finally:
        importlib.reload(gate)


@pytest.mark.parametrize("stable", [True, False])
def test_gate_off_keeps_todays_answer(stable):
    for width in (65_536, 131_072, 262_144):
        for rows in (1, 32, 60, 80, 120, 128):
            off = gate._decode_backend(
                "gfx950", 256, stable, width, rows, 2048, False, None, False
            )
            assert off != gate.BACKEND_SINGLE_SPLIT


@pytest.mark.parametrize("stable", [True, False])
def test_gate_on_band(stable):
    def on(width, rows, k=2048, arch="gfx950", indices_only=False, aw=None):
        return gate._decode_backend(
            arch, 256, stable, width, rows, k, indices_only, aw, True
        )

    split = gate.BACKEND_SINGLE_SPLIT
    for width in (65_536, 131_072, 200_000, 262_144):
        for rows in (1, 5, 60, 80, 100, 120, 128):
            for k in (512, 1024, 2048, 4096):
                assert on(width, rows, k) == split, (width, rows, k)
    # outside the band: today's answer
    for width, rows in ((65_535, 80), (262_145, 80), (131_072, 129)):
        assert on(width, rows) == gate._decode_backend(
            "gfx950", 256, stable, width, rows, 2048, False, None, False
        )
    assert on(131_072, 80, k=256) != split
    assert on(131_072, 80, arch="gfx942") != split
    # an adaptive band keeps its shape (indices only, bounded)
    if stable:
        got = on(262_144, 8, k=4096, indices_only=True, aw=262_144)
    else:
        got = on(262_144, 2, k=2048, indices_only=True, aw=262_144)
    assert got == gate.BACKEND_ADAPTIVE


# -------------------------------------------------------------------- kernel


def _plane(lens, width, ties, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(len(lens), width, generator=g, device="cuda")
    if ties:  # few distinct values: many exact ties at every boundary
        x = (x * 4).round() / 4
    col = torch.arange(width, device="cuda")[None, :]
    L = torch.tensor(lens, dtype=torch.int32, device="cuda")
    x = torch.where(col < L[:, None].long(), x, torch.full_like(x, POISON))
    return x, L


def _order_key(v):
    """The kernels' rank: ascending key == descending value, -0.0 below +0.0
    (op_tests/test_topk_per_row_stable.py's twiddle_in)."""
    bits = v.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    return torch.where(bits >> 31 == 1, bits, bits ^ 0x7FFFFFFF)


def _reference(x, lens, k):
    """By the kernels' order key, smaller index on ties, first k, ascending by
    index."""
    rows = x.shape[0]
    idx = torch.full((rows, k), -1, dtype=torch.int32, device="cuda")
    val = torch.full((rows, k), float("-inf"), device="cuda")
    for r, n in enumerate(lens):
        if n == 0:
            continue
        v = x[r, :n]
        o = torch.sort(_order_key(v), stable=True).indices[: min(k, n)]
        o = torch.sort(o).values
        idx[r, : o.numel()] = o.int()
        val[r, : o.numel()] = v[o]
    return idx, val


def _mixed_lens(rows, width, long_len, seed):
    g = torch.Generator().manual_seed(seed)
    lens = torch.randint(10_000, 32_768 + 1, (rows,), generator=g).tolist()
    for r in range(min(5, rows)):  # one request: 5 verify rows
        lens[r] = min(width, long_len)
    if rows > 8:  # short rows and an empty (padding) row
        lens[6], lens[7], lens[8] = 0, 100, 2047
    return lens


def _run(x, L, k, stable, values, split):
    rows = x.shape[0]
    idx = torch.full((rows, k), -7, dtype=torch.int32, device="cuda")
    val = torch.full((rows, k), 7.0, device="cuda") if values else None
    from aiter.ops.flydsl.topk import topk_per_row as fl

    backend = gate.BACKEND_SINGLE_SPLIT if split else None
    if split:
        fl._decode_with_backend(
            x, 1, L, idx, rows, x.stride(0), x.stride(1), k, stable, val,
            backend, None,
        )  # fmt: skip
    else:
        topk.top_k_per_row_decode(
            x, 1, L, idx, rows, x.stride(0), x.stride(1), k,
            stable=stable, values=val,
        )  # fmt: skip
    torch.cuda.synchronize()
    return idx, val


def _check(idx, val, ridx, rval, x, lens, k, stable):
    if stable:
        assert torch.equal(idx, ridx)
        if val is not None:
            assert torch.equal(val, rval)
        return
    # Unstable: any of the tied keys may be taken, so compare the selected
    # values as a multiset, and the indices as distinct live columns.
    for r, n in enumerate(lens):
        kk = min(k, n)
        got = idx[r, :kk]
        assert bool((idx[r, kk:] == -1).all()), r
        assert got.unique().numel() == kk and bool(((got >= 0) & (got < n)).all())
        want = torch.sort(rval[r, :kk]).values
        assert torch.equal(torch.sort(x[r, got.long()]).values, want), r
        if val is not None and kk:
            assert torch.equal(val[r, :kk], x[r, got.long()])


@needs_gfx950
@pytest.mark.parametrize("rows", [5, 60, 80, 120, 128])
@pytest.mark.parametrize("width", [65_536, 131_072, 262_144])
@pytest.mark.parametrize("stable", [True, False])
def test_split_matches_reference(rows, width, stable):
    k = 2048
    for long_len, ties, values in (
        (96_256, False, True),
        (width, True, True),
        (70_000, True, False),
    ):
        lens = _mixed_lens(rows, width, long_len, seed=rows + width)
        x, L = _plane(lens, width, ties, seed=rows)
        ridx, rval = _reference(x, lens, k)
        idx, val = _run(x, L, k, stable, values, split=True)
        _check(idx, val, ridx, rval, x, lens, k, stable)
        if stable:  # and bit-identical to today's kernel
            didx, dval = _run(x, L, k, stable, values, split=False)
            assert torch.equal(idx, didx)
            if values:
                assert torch.equal(val, dval)


@needs_gfx950
@pytest.mark.parametrize("k", [512, 1024, 4096])
@pytest.mark.parametrize("stable", [True, False])
def test_split_other_k(k, stable):
    width, rows = 131_072, 80
    lens = _mixed_lens(rows, width, 120_000, seed=k)
    x, L = _plane(lens, width, True, seed=k)
    ridx, rval = _reference(x, lens, k)
    idx, val = _run(x, L, k, stable, True, split=True)
    _check(idx, val, ridx, rval, x, lens, k, stable)


@needs_gfx950
@pytest.mark.parametrize("stable", [True, False])
def test_split_graph_replay(stable):
    """Captured once, replayed on new lengths and new logits: the per-row
    counters rearm and every replay matches the reference."""
    width, rows, k = 131_072, 80, 2048
    lens0 = _mixed_lens(rows, width, 96_256, seed=1)
    x, L = _plane(lens0, width, False, seed=1)
    idx = torch.empty((rows, k), dtype=torch.int32, device="cuda")
    val = torch.empty((rows, k), device="cuda")
    from aiter.ops.flydsl.topk import topk_per_row as fl

    def call():
        fl._decode_with_backend(
            x, 1, L, idx, rows, x.stride(0), x.stride(1), k, stable, val,
            gate.BACKEND_SINGLE_SPLIT, None,
        )  # fmt: skip

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        call()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        call()
    for seed, long_len in ((2, 131_072), (3, 40_000), (4, 96_256), (5, 96_256)):
        lens = _mixed_lens(rows, width, long_len, seed=seed)
        nx, nL = _plane(lens, width, seed % 2 == 0, seed=seed)
        x.copy_(nx)
        L.copy_(nL)
        idx.fill_(-7)
        val.fill_(7.0)
        g.replay()
        torch.cuda.synchronize()
        ridx, rval = _reference(x, lens, k)
        _check(idx, val, ridx, rval, x, lens, k, stable)


@needs_gfx950
def test_public_entry_point_under_flag(monkeypatch):
    """With the flag set, `top_k_per_row_decode` reaches the split kernel on a
    DCP-shaped call and returns what it returned without the flag."""
    width, rows, k = 131_072, 80, 2048
    lens = _mixed_lens(rows, width, 96_256, seed=9)
    x, L = _plane(lens, width, False, seed=9)
    off = _run(x, L, k, True, True, split=False)
    monkeypatch.setattr(gate, "_LONG_ROW_SPLIT", True)
    idx = torch.empty((rows, k), dtype=torch.int32, device="cuda")
    val = torch.empty((rows, k), device="cuda")
    call = (x, 1, L, idx, rows, x.stride(0), x.stride(1), k, True, val)
    assert topk.decode_backend_for_call(*call) == gate.BACKEND_SINGLE_SPLIT
    on = _run(x, L, k, True, True, split=False)
    assert torch.equal(on[0], off[0]) and torch.equal(on[1], off[1])
