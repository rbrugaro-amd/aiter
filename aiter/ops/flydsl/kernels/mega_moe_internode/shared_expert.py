# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Shared expert inside MegaMoEInternode (``shared_in``): per-token FP8 GEMMs on idle CTAs.

The shared expert of a model like Kimi-K3 reads every token of this rank, so it needs no dispatch and
no combine: the persistent kernel computes it on CTAs that would otherwise wait for the first routed
GMM1 job (Stage1's dispatch is dominated by the rail round trip), into a BF16 output of its own. Its
hidden size need not be the routed one (Kimi-K3: shared 7168 -> 6144 -> 7168, routed latent 3584).

The weights are the dense model's per-token FP8 pair (ATOM ``ptpc_fp8``): E4M3 in the (16, 16)
preshuffle of ``gemm_a8w8_bpreshuffle`` with one FP32 scale per output channel, so they are bound as
they are. The math follows the dense launches:

  GEMM1  x [rows, model_dim] E4M3 (one FP32 scale a row) x ``[gate | up]`` [2 inter, model_dim]
         -> gate / up scaled and rounded to BF16 -> the gated activation (SiTUv2 or SiLU)
         -> group-32 MXFP8, written in the fragment order the GEMM2 ring copies.
  GEMM2  that activation x down [model_dim, inter] -> scaled by the channel scale -> BF16 rows.

The one departure from the dense path is the activation's quantization: the dense ``*_and_mul_quant``
kernels scale a whole row (6144 values) by one FP32 scale, which a GEMM1 unit (``nw * 16`` columns of
the row) cannot compute alone; it uses one E8M0 scale per 32 columns instead (finer, power-of-two).

Both GEMMs run MegaMoEV2's ring core (``gemm_ring._Ring``, ``kt`` 128-K steps, the weights as the scaled
MFMA's operand A) with the activation tiles and epilogue order of ``v41_shared_expert`` (ROCm/aiter#8878),
widened to this kernel's 8-wave CTAs: a wave owns one 16-column gate block and its up block (GEMM1) or one
16-column block of the output (GEMM2). A unit is ``bm`` rows x ``16 nw`` columns; GEMM1 units of an m-tile
publish a ready epoch that its GEMM2 units wait for (see ``run_shared_units``).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .. import communication_ops_utils as comm_ops
from ..kernels_common import ceildiv
from ..tensor_shim import buf_base_i64, buf_copy_load, buf_copy_store, ptr_buf_tensor
from .gemm import _gate_up_batch

# --- Inlined from aiter main (mega_moe/gemm_ring.py, mega_moe/v41_shared_expert.py): backport only. ---
from flydsl._mlir.dialects import rocdl as rocdl_ops
from flydsl.expr.typing import Int16
from flydsl.expr.typing import as_ir_value as _raw
from ..mxfp4_gemm_common import lds_vec_load
from ..tensor_shim import buf_copy_atom


_STEP_K = 128


_SLOT = 1024


def _load_w(buf, unit, soff_dw, cm, width=4):
    frag = fx.make_rmem_tensor(width, fx.Int32)
    if width == 1:
        src = fx.slice(fx.logical_divide(buf, fx.make_layout(1, 1)), (None, unit))
    else:
        src = fx.slice(buf, (unit, None))
    fx.copy(
        buf_copy_atom(4 * width, fx.Int32, cm), src, frag, soffset=fx.Int32(soff_dw)
    )
    v = Vec(frag.load())
    return v[0] if width == 1 else v


def _dma_view(addr, nbytes):
    return fx.logical_divide(
        ptr_buf_tensor(addr, fx.Int8, num_records_bytes=nbytes), fx.make_layout(1, 1)
    )


def _dma(atom, src, voff, lds_i8, lds_off, soff):
    dst = fx.make_view(fx.add_offset(lds_i8, lds_off), fx.make_layout(1, 1))
    fx.copy(atom, fx.slice(src, (None, voff)), dst, soffset=fx.Int32(soff))


def _lds_i32(lds_base, off, n):
    if n == 1:
        return fx.Int32(lds_vec_load(lds_base, off, T.i32, T.i32))
    return Vec(
        lds_vec_load(lds_base, off, Vec.make_type(n, fx.Int32), fx.Int32, align=16)
    )


def _lane_ids(unit_zero):
    tx = fx.thread_idx.x + unit_zero
    lane = tx % 64
    wave = fx.Int32(rocdl.readfirstlane(T.i32, tx // 64))
    return lane, lane % 16, lane // 16, wave


class _Ring:
    """One ring K loop: ``kt`` 128-K steps over ``mr`` 16-row tiles, ``a_bytes``
    activation bytes a row and step, ``n_mma`` MFMAs a row tile and step."""

    def __init__(self, *, kt, mr, a_bytes, n_mma, nw, pf, nbuf):
        assert nbuf >= pf + 2 and 0 < pf < kt and nbuf <= kt
        self.kt, self.mr, self.a_bytes, self.n_mma = kt, mr, a_bytes, n_mma
        self.pf, self.nbuf = pf, nbuf
        self.slots = mr * a_bytes // 64
        self.pitch = self.slots * _SLOT
        assert self.slots % nw == 0 or nw % self.slots == 0

    def slot_ids(self, wave, nw):
        """The ring slots a wave issues each stage (waves share a slot when there are fewer slots than waves)."""
        if self.slots < nw:
            return [wave & fx.Int32(self.slots - 1)]
        return [wave + fx.Int32(nw * j) for j in range(self.slots // nw)]

    @property
    def atom(self):
        return fx.make_copy_atom(fx.rocdl.cdna4.BufferLoadAsyncLDS128b(), 128)

    def fragment(self, lds_base, lane, k, mi):
        """Row tile ``mi``'s activation operand at step ``k``: two slots (FP8) or one."""
        st = (k % self.nbuf) * self.pitch
        if self.a_bytes == 64:
            return _lds_i32(lds_base, fx.Int32(st + mi * _SLOT) + lane * 16, 4)
        lo = _lds_i32(lds_base, fx.Int32(st + 2 * mi * _SLOT) + lane * 16, 4)
        hi = _lds_i32(lds_base, fx.Int32(st + (2 * mi + 1) * _SLOT) + lane * 16, 4)
        return Vec.from_elements(
            [lo[i] for i in range(4)] + [hi[i] for i in range(4)], fx.Int32
        )

    def run(self, *, issue, load_w, read_a, read_sa, mma, w_ring):
        """The unrolled K loop. ``load_w(k)`` returns step ``k``'s weight loads as
        thunks and a ``finish`` giving its weights; ``w_ring`` holds the first ``pf``
        steps' weights, loaded by the caller."""
        kt, mr, pf, nbuf = self.kt, self.mr, self.pf, self.nbuf
        for t in range(nbuf - 1):
            issue(t)
        w_ring = list(w_ring)
        acc = [
            [fx.full(4, 0.0, fx.Float32) for _ in range(self.n_mma)] for _ in range(mr)
        ]
        rocdl.wait_asyncmark(nbuf - 2)
        fx.gpu.barrier()
        nxt = read_a(0, 0)
        issue(nbuf - 1)
        for k in range(kt):
            w = w_ring.pop(0)
            sa = read_sa(k)
            pieces, finish = load_w(k + pf) if k + pf < kt else ([], None)
            gap = max(1, mr * self.n_mma // max(len(pieces), 1))
            n = 0
            for mi in range(mr):
                cur = nxt
                if mi + 1 < mr:
                    nxt = read_a(k, mi + 1)
                elif k + 1 < kt:
                    rocdl.wait_asyncmark(min(nbuf - 2, kt - 2 - k))
                    rocdl.s_waitcnt(lgkmcnt=0)
                    fx.gpu.barrier()
                    nxt = read_a(k + 1, 0)
                    if k + nbuf < kt:
                        issue(k + nbuf)
                for c in range(self.n_mma):
                    if pieces and n % gap == 0:
                        pieces.pop(0)()
                    n += 1
                    acc[mi][c] = mma(k, mi, c, acc[mi][c], w, cur, sa)
                    rocdl.sched_barrier(0)
            for p in pieces:
                p()
            if finish is not None:
                w_ring.append(finish())
        return acc


def load_all(step):
    pieces, finish = step
    for p in pieces:
        p()
    return finish()


def _rounds(nbytes, nw):
    return ceildiv(ceildiv(nbytes, _SLOT), nw)


_AMAX_FLOOR = 1e-10


_INV_448 = 0x3B124925


_DPP_SWAP_1 = 0xB1


_DPP_SWAP_2 = 0x4E


_OOB_UNIT8 = 1 << 27


def _f32(bits):
    return fx.Int32(bits).bitcast(fx.Float32)


def _group_code(act_words):
    """The E8M0 exponent of the 32-value group a lane quad holds (eight BF16 values a lane)."""
    amax = fx.Float32(_AMAX_FLOOR)
    for w in range_constexpr(4):
        amax = fx.maxnumf(amax, ((act_words[w] & 0x7FFF) << 16).bitcast(fx.Float32))
        amax = fx.maxnumf(amax, (act_words[w] & 0x7FFF0000).bitcast(fx.Float32))
    for ctrl in (_DPP_SWAP_1, _DPP_SWAP_2):
        bits = amax.bitcast(fx.Int32)
        # Raw DPP quad permute: the dense kernel's in-quad exchange.
        peer = fx.Int32(
            rocdl_ops.update_dpp(T.i32, _raw(bits), _raw(bits), ctrl, 0xF, 0xF, False)
        )
        amax = fx.maxnumf(amax, peer.bitcast(fx.Float32))
    bits = (amax * _f32(_INV_448)).bitcast(fx.Int32)
    return fx.min(fx.max((bits + 0x7FFFFF).shrui(fx.Int32(23)), 1), 254)


def _quant_words(act_words, code):
    """A lane's eight E4M3 bytes (two i32) at the group exponent ``code``."""
    scale = (fx.Int32(code) << 23).bitcast(fx.Float32)
    pair_ty = T.vec(2, T.i16)
    words = []
    for h in range_constexpr(2):
        pair = fx.full(2, 0, Int16).ir_value()
        for sel in range_constexpr(2):
            src = Vec.from_elements([act_words[2 * h + sel]], fx.Int32).bitcast(
                fx.BFloat16
            )
            # Raw scaled convert: the dense kernel's BF16 -> E4M3 instruction.
            pair = rocdl_ops.cvt_scalef32_pk_fp8_bf16(
                pair_ty, pair, _raw(src), _raw(scale), sel == 1
            )
        words.append(fx.Vector(pair).bitcast(fx.Int32)[0])
    return words


def _f8_atom():
    return fx.make_mma_atom(
        fx.rocdl.cdna4.MFMA_Scale(
            16, 16, 128, fx.Float8E4M3FN, fx.Float8E4M3FN, opsel_a=0, opsel_b=0
        )
    )


def _mfma8(atom, acc, w, a, sw, sa):
    wf = fx.make_rmem_tensor(8, fx.Int32)
    af = fx.make_rmem_tensor(8, fx.Int32)
    cf = fx.make_rmem_tensor(4, fx.Float32)
    wf.store(w)
    af.store(a)
    cf.store(acc)
    fx.gemm(atom, cf, wf, af, cf, scale_a=sw, scale_b=sa)
    return cf.load()


def _w_loader(*, wbuf, swbuf, blocks, scale_rows, k_dim, w_cm, k0):
    """The per-step FP8 weight loads of one wave: ``blocks`` 16-row blocks (two 16-byte loads each: K
    halves 0 and 1 of the step, the (16, 16) preshuffle) and the dword of 32x32 scales of each of
    ``scale_rows`` (four K-group bytes a step). ``load_w(k)`` returns its loads as thunks and a
    ``finish`` returning (weights, scale words)."""
    sc_dwords = k_dim // _STEP_K

    def load_w(k):
        kg = k0 + k
        wbox = [None] * len(blocks)
        sbox = [None] * len(scale_rows)
        pieces = []
        for i, unit in enumerate(blocks):

            def piece(i=i, unit=unit):
                lo = _load_w(wbuf, unit, (2 * kg) * 256, w_cm)
                hi = _load_w(wbuf, unit, (2 * kg + 1) * 256, w_cm)
                wbox[i] = Vec.from_elements(
                    [lo[j] for j in range(4)] + [hi[j] for j in range(4)], fx.Int32
                )

            pieces.append(piece)
        for i, row in enumerate(scale_rows):

            def scales(i=i, row=row):
                sbox[i] = _load_w(swbuf, row * fx.Int32(sc_dwords), kg, 0, 1)

            pieces.append(scales)
        return pieces, lambda: (wbox, sbox)

    return load_w


def _scale_byte(word, q16):
    return (word >> (q16 * 8)) & fx.Int32(255)

__all__ = [
    "SHARED_BLOCK_M",
    "SharedExpertInput",
    "SharedLayout",
    "compile_shared_test",
    "make_shared_gemm1",
    "make_shared_gemm2",
    "run_shared_units",
]

# Rows of an m-tile (default). A unit streams its weight slice through one CU, so fewer, taller m-tiles cost
# less: on Kimi-K3 EP16 decode (150 rows) 128 adds 19-24 us to the kernel, 64 adds 37-43 us (MI355X, 2 nodes).
SHARED_BLOCK_M = 128
# Ring stages: weights pf 128-K steps ahead (default), nbuf = pf + 2 LDS stages. A unit streams its weight slice
# through one CU, so the bytes it keeps in flight (pf steps) bound its bandwidth.
SHARED_PREFETCH = 2
# E8M0 1.0: the MFMA block scale of the per-token / per-channel operands (their FP32 scales are applied
# to the accumulators).
_E8M0_ONE = 127
# Cache policy (sc0 | sc1) of the activation stores: their GEMM2 units may run on another XCD.
_SC0_SC1 = 17


class SharedLayout:
    """Static geometry of the shared expert of one operator instance (compile-time, hashable).

    ``model_dim`` / ``inter_dim``: the shared expert's hidden and intermediate sizes; ``bm``: m-tile rows;
    ``nw``: waves of the CTA; ``max_rows``: rows a call may have (the operator's ``max_tok_per_rank``);
    ``ctas``: how many CTAs claim units (the last ``ctas`` entry tickets; 0: every CTA that reaches GMM1);
    ``pf``: 128-K steps of weights a wave loads ahead (``nbuf = pf + 2`` activation stages in LDS).
    The rank-local workspace holds, in int32 words, the two parity claim heads (``HEAD``), one GEMM1
    count and one ready epoch per m-tile (``cnt_off`` / ``ready_off``), then the MXFP8 activation and its
    scales (``act_off`` / ``act_scale_off``, bytes).
    """

    HEAD = 0

    def __init__(
        self,
        *,
        model_dim,
        inter_dim,
        bm=SHARED_BLOCK_M,
        nw=8,
        max_rows,
        ctas=0,
        pf=SHARED_PREFETCH,
    ):
        self.model_dim, self.inter_dim = int(model_dim), int(inter_dim)
        self.bm, self.nw, self.max_rows, self.ctas = (
            int(bm),
            int(nw),
            int(max_rows),
            int(ctas),
        )
        if self.ctas < 0:
            raise ValueError("shared expert ctas must be >= 0")
        self.pf = int(pf)
        self.nbuf = self.pf + 2
        if not 1 <= self.pf <= 6:
            raise ValueError(f"shared expert prefetch must be in [1, 6], got {self.pf}")
        self.g1_cols = 16 * self.nw
        self.g2_cols = 16 * self.nw
        if self.bm not in (32, 64, 128, 192):
            raise ValueError(
                f"shared expert block_m must be 32, 64, 128 or 192, got {self.bm}"
            )
        if self.nw not in (4, 8):
            raise ValueError(f"shared expert waves must be 4 or 8, got {self.nw}")
        if self.model_dim % self.g2_cols or self.model_dim % 512:
            raise ValueError(
                f"shared model_dim {self.model_dim} must be a multiple of {max(self.g2_cols, 512)}"
            )
        if self.inter_dim % self.g1_cols or self.inter_dim < _STEP_K * self.nbuf:
            raise ValueError(
                f"shared inter_dim {self.inter_dim} must be a multiple of {self.g1_cols} "
                f"and at least {_STEP_K * self.nbuf}"
            )
        # The GEMM1 row pass gives each lane 8 columns of a row; a pass covers nw * 64 * 8 / g1_cols rows.
        if self.bm % (self.nw * 64 * 8 // self.g1_cols):
            raise ValueError("shared expert block_m must hold whole GEMM1 row passes")
        if not 1 <= self.max_rows:
            raise ValueError("shared expert max_rows must be positive")
        self.m_tiles = ceildiv(self.max_rows, self.bm)
        self.n1 = self.inter_dim // self.g1_cols
        self.n2 = self.model_dim // self.g2_cols
        self.cnt_off = 16
        self.ready_off = self.cnt_off + self.m_tiles
        sync_bytes = (self.ready_off + self.m_tiles) * 4
        self.act_off = ceildiv(sync_bytes, 256) * 256
        self.act_tile_bytes = self.bm * self.inter_dim
        self.act_scale_off = self.act_off + self.m_tiles * self.act_tile_bytes
        self.act_scale_tile_bytes = self.bm * self.inter_dim // 32
        self.workspace_bytes = (
            self.act_scale_off + self.m_tiles * self.act_scale_tile_bytes
        )

    def key(self):
        return (
            self.model_dim,
            self.inter_dim,
            self.bm,
            self.nw,
            self.max_rows,
            self.ctas,
            self.pf,
        )

    # Part of compile_stage1's cache key.
    def __eq__(self, other):
        return isinstance(other, SharedLayout) and self.key() == other.key()

    def __hash__(self):
        return hash(self.key())

    def __repr__(self):
        return (
            f"SharedLayout(model_dim={self.model_dim}, inter_dim={self.inter_dim}, bm={self.bm}, nw={self.nw}, "
            f"max_rows={self.max_rows}, ctas={self.ctas}, pf={self.pf})"
        )

    @property
    def name(self):
        return (
            f"sh{self.model_dim}i{self.inter_dim}m{self.bm}"
            + (f"c{self.ctas}" if self.ctas else "")
            + (f"p{self.pf}" if self.pf != SHARED_PREFETCH else "")
        )

    def lds_bytes(self):
        """LDS bytes the GEMM1 / GEMM2 tiles use from the start of the pool."""
        stage = self.bm // 16 * 2 * _SLOT
        g1 = self.nbuf * stage
        staging = self.bm * self.g1_cols * 4
        g2 = (
            self.nbuf * stage
            + _rounds(self.bm * self.inter_dim // 32, self.nw) * self.nw * _SLOT
        )
        return max(g1, staging, g2)

    def units(self, rows):
        """(GEMM1 units, all units) of a ``rows``-row call."""
        tiles = ceildiv(int(rows), self.bm)
        return tiles * self.n1, tiles * (self.n1 + self.n2)


# --- The tiles. ---


def _f32x4(words):
    return Vec(words).bitcast(fx.Float32)


def _splat4(value):
    return Vec.from_elements([value, value, value, value], fx.Float32)


def make_shared_gemm1(
    *,
    layout,
    act="situv2",
    situ_beta=1.0,
    situ_linear_beta=1.0,
    swiglu_limit=None,
    w_cm=0,
    out_cm=_SC0_SC1,
):
    """GEMM1 + gated activation + group-32 MXFP8 of one unit (``bm`` rows x ``16 nw`` activation columns).

    Writes the m-tile's activation in the order ``make_shared_gemm2`` copies it: per 16-row block and
    128-K step two 1 KiB slots (``q``), and one scale dword per row and step (``qs``) -- the layout of
    ``v41_shared_expert.make_v41_shared_gemm1``.
    """
    model_dim, inter_dim, bm, nw = (
        layout.model_dim,
        layout.inter_dim,
        layout.bm,
        layout.nw,
    )
    act_cols = layout.g1_cols
    kt = model_dim // _STEP_K
    kt2 = inter_dim // _STEP_K
    ring = _Ring(
        kt=kt,
        mr=bm // 16,
        a_bytes=_STEP_K,
        n_mma=2,
        nw=nw,
        pf=layout.pf,
        nbuf=layout.nbuf,
    )

    def tile(*, lds_base, lds_i8, lds_f32, x, xs, w, ws, q, qs, m_tile, n_tile, rows):
        """``x`` / ``xs``: the call's E4M3 rows and their FP32 scales (``rows`` of them); ``w`` / ``ws``: the
        ``[gate | up]`` weight and its FP32 channel scales; ``q`` / ``qs``: the activation buffers.
        """
        atom = _f8_atom()
        unit_zero = (m_tile < fx.Int32(0)).select(m_tile, fx.Int32(0))
        lane, l16, q16, wave = _lane_ids(unit_zero)
        row0 = m_tile * fx.Int32(bm)
        x_bytes = rows * fx.Int32(model_dim)
        x_view = _dma_view(x, x_bytes)
        wbuf = ptr_buf_tensor(w, fx.Int32, unit_elems=4)
        # The wave's 16 activation columns: gate block cb, its up block inter / 16 later.
        cb = n_tile * fx.Int32(act_cols // 16) + wave
        blocks = [
            (cb + fx.Int32(gu * (inter_dim // 16))) * fx.Int32(model_dim)
            + q16 * 16
            + l16
            for gu in range(2)
        ]
        load_w = _w_loader(
            wbuf=wbuf,
            swbuf=None,
            blocks=blocks,
            scale_rows=[],
            k_dim=model_dim,
            w_cm=w_cm,
            k0=0,
        )
        w_ring = [load_all(load_w(k)) for k in range(ring.pf)]

        # The epilogue's scales, loaded ahead of the K loop: the lane's four gate / up channels and the
        # row scale of each of its row blocks (rows past ``rows`` read 0 and stay 0).
        ws_buf = ptr_buf_tensor(ws, fx.Int32, unit_elems=4)
        ch = cb * fx.Int32(16) + q16 * fx.Int32(4)
        ws_gate = _f32x4(
            buf_copy_load(ws_buf, ch >> fx.Int32(2), fx.Int32, unit_elems=4)
        )
        ws_up = _f32x4(
            buf_copy_load(
                ws_buf,
                (ch + fx.Int32(inter_dim)) >> fx.Int32(2),
                fx.Int32,
                unit_elems=4,
            )
        )
        xs_buf = ptr_buf_tensor(xs, fx.Int32, num_records_bytes=rows * fx.Int32(4))
        x_scale = [
            buf_copy_load(xs_buf, row0 + fx.Int32(mi * 16) + l16, fx.Int32).bitcast(
                fx.Float32
            )
            for mi in range(ring.mr)
        ]

        a_src = []
        for d in ring.slot_ids(wave, nw):
            r = (d >> fx.Int32(1)) * 16 + l16
            off = (row0 + r) * fx.Int32(model_dim) + (d & fx.Int32(1)) * 64 + q16 * 16
            a_src.append((d, (row0 + r < rows).select(off, x_bytes)))

        def issue(t):
            if t >= ring.kt:
                return
            for d, src in a_src:
                _dma(
                    ring.atom,
                    x_view,
                    src,
                    lds_i8,
                    fx.Int32((t % ring.nbuf) * ring.pitch) + d * _SLOT,
                    t * _STEP_K,
                )
            rocdl.asyncmark()

        one = fx.Int32(_E8M0_ONE)

        def mma(k, mi, c, acc, wk, a, sa):
            wv, _sv = wk
            return _mfma8(atom, acc, wv[c], a, one, one)

        acc = ring.run(
            issue=issue,
            load_w=load_w,
            read_a=lambda k, mi: ring.fragment(lds_base, lane, k, mi),
            read_sa=lambda k: None,
            mma=mma,
            w_ring=w_ring,
        )
        # The ring's LDS becomes the activation staging tile: every wave is past its last read.
        fx.gpu.barrier()

        # Accumulator gu of row block mi: lane (l16, q16) holds gate (0) / up (1) channels ch .. ch + 4 of
        # tile row 16 mi + l16. Scaled and rounded to BF16 as the dense GEMM's output, then activated.
        for mi in range(ring.mr):
            rs = _splat4(x_scale[mi])
            gate = (Vec(acc[mi][0]) * rs * ws_gate).to(fx.BFloat16).to(fx.Float32)
            up = (Vec(acc[mi][1]) * rs * ws_up).to(fx.BFloat16).to(fx.Float32)
            vals = _gate_up_batch(
                [gate[e] for e in range_constexpr(4)],
                [up[e] for e in range_constexpr(4)],
                act=act,
                swiglu_limit=swiglu_limit,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
            )
            row = fx.Int32(mi * 16) + l16
            col = wave * fx.Int32(16) + q16 * 4
            ptr = fx.add_offset(
                lds_f32, fx.make_int_tuple(row * fx.Int32(act_cols) + col)
            )
            fx.ptr_store(Vec.from_elements(vals, fx.Float32), ptr)
        fx.gpu.barrier()

        # Row pass: a lane owns 8 consecutive activation columns of a row, a lane quad one 32-column group.
        tx = fx.thread_idx.x + unit_zero
        lanes_per_row = act_cols // 8
        rows_per_pass = nw * 64 // lanes_per_row
        col0 = (tx % fx.Int32(lanes_per_row)) * fx.Int32(8)
        q_tile = ptr_buf_tensor(
            buf_base_i64(q) + fx.Int64(m_tile) * fx.Int64(bm * inter_dim),
            fx.Int32,
            unit_elems=2,
            num_records_bytes=bm * inter_dim,
        )
        qs_tile = ptr_buf_tensor(
            buf_base_i64(qs) + fx.Int64(m_tile) * fx.Int64(bm * inter_dim // 32),
            fx.Int8,
            num_records_bytes=bm * inter_dim // 32,
        )
        # The GEMM2 128-K step, its 64-K half and 16-K lane block of the lane's columns.
        gcol = n_tile * fx.Int32(act_cols) + col0
        gk = gcol >> fx.Int32(7)
        half = (gcol >> fx.Int32(6)) & fx.Int32(1)
        kb = (gcol >> fx.Int32(4)) & fx.Int32(3)
        for p in range_constexpr(bm // rows_per_pass):
            r = fx.Int32(p * rows_per_pass) + tx // fx.Int32(lanes_per_row)
            f32_iter = fx.add_offset(
                lds_f32, fx.make_int_tuple(r * fx.Int32(act_cols) + col0)
            )
            frag = fx.make_view(f32_iter, fx.make_layout(8, 1)).load()
            words = [
                Vec.from_elements([frag[2 * i], frag[2 * i + 1]], fx.Float32)
                .to(fx.BFloat16)
                .bitcast(fx.Int32)[0]
                for i in range_constexpr(4)
            ]
            code = _group_code(words)
            quant = _quant_words(words, code)
            rb = r >> fx.Int32(4)
            rl = r & fx.Int32(15)
            off = (
                ((rb * fx.Int32(kt2) + gk) * 2 + half) * _SLOT
                + (kb * 16 + rl) * 16
                + (gcol & fx.Int32(15))
            )
            buf_copy_store(
                q_tile,
                off >> fx.Int32(3),
                Vec.from_elements(quant, fx.Int32),
                fx.Int32,
                unit_elems=2,
                cache_modifier=out_cm,
            )
            s_off = (
                (rb * fx.Int32(kt2) + gk) * 64
                + rl * 4
                + ((gcol >> fx.Int32(5)) & fx.Int32(3))
            )
            writer = (tx & fx.Int32(3)) == fx.Int32(0)
            buf_copy_store(
                qs_tile,
                writer.select(s_off, fx.Int32(bm * inter_dim // 32)),
                fx.Int8(code),
                fx.Int8,
                cache_modifier=out_cm,
            )
        rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()

    return tile


def make_shared_gemm2(*, layout, w_cm=0):
    """GEMM2 of one unit (``bm`` rows x ``16 nw`` hidden columns) from GEMM1's activation, traced by ``tile``;
    BF16 rows to ``out`` (row stride ``model_dim``)."""
    model_dim, inter_dim, bm, nw = (
        layout.model_dim,
        layout.inter_dim,
        layout.bm,
        layout.nw,
    )
    g2_cols = layout.g2_cols
    kt = inter_dim // _STEP_K
    ring = _Ring(
        kt=kt,
        mr=bm // 16,
        a_bytes=_STEP_K,
        n_mma=1,
        nw=nw,
        pf=layout.pf,
        nbuf=layout.nbuf,
    )
    sc_bytes = bm * inter_dim // 32
    sc_rounds = _rounds(sc_bytes, nw)
    sc_base = ring.nbuf * ring.pitch

    def tile(*, lds_base, lds_i8, q, qs, w, ws, out, m_tile, n_tile, rows, out_cm=0):
        atom = _f8_atom()
        unit_zero = (m_tile < fx.Int32(0)).select(m_tile, fx.Int32(0))
        lane, l16, q16, wave = _lane_ids(unit_zero)
        a_view = _dma_view(
            buf_base_i64(q) + fx.Int64(m_tile) * fx.Int64(bm * inter_dim),
            bm * inter_dim,
        )
        s_view = _dma_view(
            buf_base_i64(qs) + fx.Int64(m_tile) * fx.Int64(sc_bytes), sc_bytes
        )
        wbuf = ptr_buf_tensor(w, fx.Int32, unit_elems=4)
        blk = n_tile * fx.Int32(g2_cols // 16) + wave
        blocks = [blk * fx.Int32(inter_dim) + q16 * 16 + l16]
        load_w = _w_loader(
            wbuf=wbuf,
            swbuf=None,
            blocks=blocks,
            scale_rows=[],
            k_dim=inter_dim,
            w_cm=w_cm,
            k0=0,
        )
        w_ring = [load_all(load_w(k)) for k in range(ring.pf)]
        # The lane's four output channels and their scales, loaded ahead of the K loop.
        ch = blk * fx.Int32(16) + q16 * fx.Int32(4)
        ws_out = _f32x4(
            buf_copy_load(
                ptr_buf_tensor(ws, fx.Int32, unit_elems=4),
                ch >> fx.Int32(2),
                fx.Int32,
                4,
            )
        )
        a_src = [
            (
                d,
                (d >> fx.Int32(1)) * (kt * 2 * _SLOT)
                + (d & fx.Int32(1)) * _SLOT
                + lane * 16,
            )
            for d in ring.slot_ids(wave, nw)
        ]

        def issue(t):
            if t >= kt:
                return
            for d, src in a_src:
                _dma(
                    ring.atom,
                    a_view,
                    src,
                    lds_i8,
                    fx.Int32((t % ring.nbuf) * ring.pitch) + d * _SLOT,
                    t * 2 * _SLOT,
                )
            if t == 0:
                for qr in range(sc_rounds):
                    c = wave + fx.Int32(nw * qr)
                    _dma(
                        ring.atom,
                        s_view,
                        c * _SLOT + lane * 16,
                        lds_i8,
                        fx.Int32(sc_base) + c * _SLOT,
                        0,
                    )
            rocdl.asyncmark()

        def read_sa(k):
            return [
                _scale_byte(
                    _lds_i32(
                        lds_base, fx.Int32(sc_base + (mi * kt + k) * 64) + l16 * 4, 1
                    ),
                    q16,
                )
                for mi in range(ring.mr)
            ]

        one = fx.Int32(_E8M0_ONE)

        def mma(k, mi, c, acc, wk, a, sa):
            wv, _sv = wk
            return _mfma8(atom, acc, wv[c], a, one, sa[mi])

        acc = ring.run(
            issue=issue,
            load_w=load_w,
            read_a=lambda k, mi: ring.fragment(lds_base, lane, k, mi),
            read_sa=read_sa,
            mma=mma,
            w_ring=w_ring,
        )
        # Lane (l16, q16) of accumulator mi: output channels ch .. ch + 4, row 16 mi + l16 -- four BF16
        # values, one 8-byte store.
        out_rows = ptr_buf_tensor(
            out,
            fx.Int32,
            unit_elems=2,
            num_records_bytes=rows * fx.Int32(model_dim * 2),
        )
        for mi in range(ring.mr):
            r = m_tile * fx.Int32(bm) + fx.Int32(mi * 16) + l16
            words = (Vec(acc[mi][0]) * ws_out).to(fx.BFloat16).bitcast(fx.Int32)
            idx = (r * fx.Int32(model_dim) + ch) >> fx.Int32(2)
            buf_copy_store(
                out_rows,
                (r < rows).select(idx, fx.Int32(_OOB_UNIT8)),
                words,
                fx.Int32,
                unit_elems=2,
                cache_modifier=out_cm,
            )

    return tile


# --- The claim loop the persistent kernel runs. ---


@flyc.jit
def run_shared_units(
    lds_raw,
    mbox_dw,
    generation,
    is_reset_cta,
    sh_x,
    sh_xs,
    sh_gu,
    sh_gus,
    sh_dn,
    sh_dns,
    sh_out,
    sh_ws,
    sh_rows,
    *,
    layout,
    act,
    situ_beta,
    situ_linear_beta,
    swiglu_limit,
):
    """Claim and run shared-expert units until none is left (rank-local; every thread of the CTA).

    Units come from the rank's claim head of this generation's parity: first each m-tile's GEMM1 units,
    then their GEMM2 units, channel-major (the m-tiles of one weight slice are claimed together, so their
    weight reads meet in the caches). The last GEMM1 unit of an m-tile raises its ready epoch (the
    generation) and rewinds its count; a GEMM2 unit waits for that epoch. Every GEMM1 unit is claimed
    before any GEMM2 unit by CTAs that run it to completion without waiting, so a waiting GEMM2 unit
    always makes progress. ``is_reset_cta``: the one CTA that clears the other parity's head for the
    next launch (no CTA of this launch reads it). ``mbox_dw``: an LDS word past the tiles' bytes.
    """
    tx = fx.Int32(gpu.thread_id("x"))
    lds_base = fx.Int32(fx.ptrtoint(lds_raw))
    lds_i8 = fx.recast_iter(fx.Int8, lds_raw)
    lds_f32 = fx.recast_iter(fx.Float32, lds_raw)
    box = fx.add_offset(fx.recast_iter(fx.Int32, lds_raw), mbox_dw)
    box_view = fx.make_view(box, fx.make_layout(1, 1))
    ws = fx.Int64(comm_ops.wave_uniform_i64(sh_ws))
    parity = generation & fx.Int64(1)
    head = ws + fx.Int64(SharedLayout.HEAD * 4) + parity * fx.Int64(4)
    epoch = fx.Int32(generation)
    if is_reset_cta & (tx == fx.Int32(0)):
        comm_ops.store_i32_global_agent_release(
            ws + fx.Int64(SharedLayout.HEAD * 4) + (fx.Int64(1) - parity) * fx.Int64(4),
            fx.Int32(0),
        )
    act_q = ws + fx.Int64(layout.act_off)
    act_s = ws + fx.Int64(layout.act_scale_off)
    g1 = make_shared_gemm1(
        layout=layout,
        act=act,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
        swiglu_limit=swiglu_limit,
    )
    g2 = make_shared_gemm2(layout=layout)
    n_mt = (sh_rows + fx.Int32(layout.bm - 1)) // fx.Int32(layout.bm)
    g1_units = n_mt * fx.Int32(layout.n1)
    units = n_mt * fx.Int32(layout.n1 + layout.n2)
    active = fx.Int32(1) == fx.Int32(1)
    while active:
        gpu.barrier()
        if tx == fx.Int32(0):
            claim = fx.Int32(comm_ops.atomic_add_agent(head, fx.Int32(1)))
            fx.ptr_store(Vec.from_elements([claim], fx.Int32), box)
        gpu.barrier()
        u = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(Vec(box_view.load())[0])))
        if u < g1_units:
            n1 = u // n_mt
            m1 = u - n1 * n_mt
            g1(
                lds_base=lds_base,
                lds_i8=lds_i8,
                lds_f32=lds_f32,
                x=sh_x,
                xs=sh_xs,
                w=sh_gu,
                ws=sh_gus,
                q=act_q,
                qs=act_s,
                m_tile=m1,
                n_tile=n1,
                rows=sh_rows,
            )
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            gpu.barrier()
            if tx == fx.Int32(0):
                cnt = ws + fx.Int64(layout.cnt_off * 4) + fx.Int64(m1) * fx.Int64(4)
                if fx.Int32(comm_ops.atomic_add_agent(cnt, fx.Int32(1))) == fx.Int32(
                    layout.n1 - 1
                ):
                    comm_ops.store_i32_global_agent_release(
                        ws
                        + fx.Int64(layout.ready_off * 4)
                        + fx.Int64(m1) * fx.Int64(4),
                        epoch,
                    )
                    comm_ops.atomic_add_agent(cnt, fx.Int32(-layout.n1))
        if (u >= g1_units) & (u < units):
            v = u - g1_units
            n2 = v // n_mt
            m2 = v - n2 * n_mt
            if tx == fx.Int32(0):
                comm_ops.wait_i32_until_equals(
                    ws + fx.Int64(layout.ready_off * 4) + fx.Int64(m2) * fx.Int64(4),
                    epoch,
                )
            gpu.barrier()
            # The activation went past L2 before the epoch: only this CU's L1 can be stale.
            comm_ops.invalidate_l1()
            g2(
                lds_base=lds_base,
                lds_i8=lds_i8,
                q=act_q,
                qs=act_s,
                w=sh_dn,
                ws=sh_dns,
                out=sh_out,
                m_tile=m2,
                n_tile=n2,
                rows=sh_rows,
            )
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
        active = u < units
    gpu.barrier()


# --- Host side. ---


class SharedExpertInput:
    """The shared expert of one ``MegaMoEInternode.forward(shared_in=)`` call.

    ``x_fp8`` / ``x_scale``: the call's rows quantized per token (E4M3 ``[rows, model_dim]`` and FP32
    ``[rows]`` or ``[rows, 1]``, e.g. ``aiter.dynamic_per_token_scaled_quant``); ``gate_up`` /
    ``gate_up_scale``: the ``[gate | up]`` E4M3 weight ``[2 inter, model_dim]`` in the (16, 16) preshuffle
    and its FP32 channel scales ``[2 inter]``; ``down`` / ``down_scale``: the same for ``[model_dim, inter]``.
    These are the tensors of a per-token FP8 (``gemm_a8w8_bpreshuffle``) dense MLP, bound as they are.
    """

    def __init__(self, x_fp8, x_scale, gate_up, gate_up_scale, down, down_scale):
        self.x_fp8, self.x_scale = x_fp8, x_scale
        self.gate_up, self.gate_up_scale = gate_up, gate_up_scale
        self.down, self.down_scale = down, down_scale

    @property
    def rows(self) -> int:
        return int(self.x_fp8.shape[0])

    def check(self, layout: SharedLayout, device) -> None:
        """Raise ValueError unless the tensors fit ``layout`` (metadata only)."""
        rows, h, i = self.rows, layout.model_dim, layout.inter_dim
        if not 0 <= rows <= layout.max_rows:
            raise ValueError(
                f"shared_in rows must be in [0, {layout.max_rows}], got {rows}"
            )
        fp8 = (torch.float8_e4m3fn,)
        for name, t, dtypes_ok, numel in (
            ("x_fp8", self.x_fp8, fp8, rows * h),
            ("x_scale", self.x_scale, (torch.float32,), rows),
            ("gate_up", self.gate_up, fp8, 2 * i * h),
            ("gate_up_scale", self.gate_up_scale, (torch.float32,), 2 * i),
            ("down", self.down, fp8, h * i),
            ("down_scale", self.down_scale, (torch.float32,), h),
        ):
            if not isinstance(t, torch.Tensor) or t.dtype not in dtypes_ok:
                raise ValueError(f"shared_in.{name} must be a {dtypes_ok[0]} tensor")
            if t.numel() != numel or not t.is_contiguous() or t.device != device:
                raise ValueError(
                    f"shared_in.{name} must be contiguous with {numel} elements on {device}"
                )
            if t.data_ptr() % 16:
                raise ValueError(f"shared_in.{name} must be 16-byte aligned")
        if self.x_fp8.dim() != 2 or int(self.x_fp8.shape[1]) != h:
            raise ValueError(f"shared_in.x_fp8 must be [rows, {h}]")

    def tensors(self):
        return (
            self.x_fp8,
            self.x_scale,
            self.gate_up,
            self.gate_up_scale,
            self.down,
            self.down_scale,
        )


def compile_shared_test(
    *,
    which,
    layout,
    act="situv2",
    situ_beta=1.0,
    situ_linear_beta=1.0,
    swiglu_limit=None,
):
    """A standalone kernel of one shared GEMM (op_tests): one ``16 nw``-wave-wide workgroup a unit.

    ``which`` 1: (x, xs, w, ws, q, qs, rows) -> GEMM1; 2: (q, qs, w, ws, out, -, rows) -> GEMM2.
    Returns (launch, units per m-tile).
    """
    nw = layout.nw
    n_units = layout.n1 if which == 1 else layout.n2
    pool_bytes = layout.lds_bytes()
    body = (
        make_shared_gemm1(
            layout=layout,
            act=act,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            swiglu_limit=swiglu_limit,
        )
        if which == 1
        else make_shared_gemm2(layout=layout)
    )

    @fx.struct
    class Storage:
        pool: fx.Array[fx.Int8, pool_bytes, 16]

    @flyc.kernel(
        name=f"megamoe_internode_shared_test_g{which}_{layout.name}_w{nw}",
        known_block_size=[nw * 64, 1, 1],
    )
    def kernel(
        a0: fx.Int64,
        a1: fx.Int64,
        a2: fx.Int64,
        a3: fx.Int64,
        a4: fx.Int64,
        a5: fx.Int64,
        rows: fx.Int32,
    ):
        lds = fx.SharedAllocator().allocate(Storage).peek()
        lds_base = fx.Int32(fx.ptrtoint(lds.pool.ptr))
        lds_i8 = fx.recast_iter(fx.Int8, lds.pool.ptr)
        lds_f32 = fx.recast_iter(fx.Float32, lds.pool.ptr)
        unit = fx.Int32(fx.block_idx.x)
        m_tile = fx.Int32(rocdl.readfirstlane(T.i32, unit // fx.Int32(n_units)))
        n_tile = fx.Int32(rocdl.readfirstlane(T.i32, unit)) - m_tile * fx.Int32(n_units)
        if fx.const_expr(which == 1):
            body(
                lds_base=lds_base,
                lds_i8=lds_i8,
                lds_f32=lds_f32,
                x=a0,
                xs=a1,
                w=a2,
                ws=a3,
                q=a4,
                qs=a5,
                m_tile=m_tile,
                n_tile=n_tile,
                rows=rows,
            )
        else:
            body(
                lds_base=lds_base,
                lds_i8=lds_i8,
                q=a0,
                qs=a1,
                w=a2,
                ws=a3,
                out=a4,
                m_tile=m_tile,
                n_tile=n_tile,
                rows=rows,
            )

    @flyc.jit
    def launch(
        a0: fx.Int64,
        a1: fx.Int64,
        a2: fx.Int64,
        a3: fx.Int64,
        a4: fx.Int64,
        a5: fx.Int64,
        rows: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            a0,
            a1,
            a2,
            a3,
            a4,
            a5,
            rows,
            value_attrs={
                "rocdl.waves_per_eu": nw // 4,
                "rocdl.flat_work_group_size": f"{nw * 64},{nw * 64}",
            },
        ).launch(grid=(fx.Int64(grid), 1, 1), block=(nw * 64, 1, 1), stream=stream)

    return launch, n_units
