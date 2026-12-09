# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""tgemm.mm with a row-strided A (a column slice of a fused projection's output):
backends that read A's leading dimension get the view as is, the others a dense
copy, and every one returns what a dense A gives."""

import pytest
import torch
import torch.nn.functional as F

import aiter.tuned_gemm as tg

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")

N, K, WIDE = 12288, 128, 12288 * 4 + 96 + 128  # Kimi-K3.1 KDA f_b_proj, fused in_proj row


def _slice(m, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    fused = torch.randn(m, WIDE, generator=g, device="cuda").bfloat16()
    return fused[:, 4 * 12288 + 96 : 4 * 12288 + 96 + K]


@pytest.mark.parametrize("m", [1, 2, 5, 10, 16, 40, 80])
def test_tuned_backend_reads_the_slice_like_its_copy(m):
    a = _slice(m, m)
    w = torch.randn(N, K, device="cuda").bfloat16() * 0.05
    got = tg.tgemm.mm(a, w)
    want = tg.tgemm.mm(a.contiguous().clone(), w)
    ref = F.linear(a.float(), w.float()).bfloat16()
    assert got.shape == (m, N)
    torch.testing.assert_close(got.float(), want.float(), atol=0, rtol=0)
    torch.testing.assert_close(got.float(), ref.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("libtype", ["skinny", "flydsl", "asm", "hipblaslt", "torch"])
@pytest.mark.parametrize("m", [1, 5])
def test_only_dense_row_backends_get_a_copy(monkeypatch, libtype, m):
    seen = {}

    def spy(inp, weights, *args, out=None, **kwargs):
        seen["a"] = inp
        return torch.zeros(inp.shape[0], weights.shape[0], device=inp.device, dtype=inp.dtype)

    monkeypatch.setitem(tg.solMap, libtype, spy)
    monkeypatch.setattr(
        tg, "get_GEMM_A16W16_config", lambda **kw: {"libtype": libtype, "solidx": 0}
    )
    a = _slice(m)
    tg._gemm_a16w16(a, torch.zeros(N, K, device="cuda", dtype=a.dtype))
    passed = seen["a"]
    assert torch.equal(passed, a)
    if libtype in tg._READS_ROW_STRIDED_A:
        assert passed.data_ptr() == a.data_ptr()  # the view itself, no copy
    else:
        assert passed.stride() == (K, 1) and passed.data_ptr() != a.data_ptr()
