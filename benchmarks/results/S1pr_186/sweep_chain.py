"""Joint sweep of the Triton pair (GEMM prequant skip_reduce + reduce/RMSNorm) as one chain."""
import functools, itertools, json, sys
import torch
from aiter.ops.triton.gemm.basic.gemm_a16w8_blockscale import _get_config
from op_tests.op_benchmarks.triton.bench_fused_mla_qkv_a_proj_rmsnorm import make_inputs, triton_pair, _KEYS, _N, _K
from aiter.ops.triton.fusions.fused_mla_qkv_a_proj_rmsnorm import fused_mla_qkv_a_proj_rmsnorm
from op_tests.op_benchmarks.triton.utils.argparse import get_do_bench_graph_kwargs, get_parser, get_rot_bufs_kwargs
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import RotatingBufferBench
ap = get_parser(kernel_name="sweep"); args = ap.parse_args()
b = RotatingBufferBench.from_dict({**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)})
def t(m, fn):
    b.build_pool([functools.partial(make_inputs, m)], [_KEYS]); return b.bench(fn) * 1000
out = {}
for m in (1, 2, 4, 8, 16, 32):
    base, _ = _get_config(m, _N, _K, True); res = []
    bms = sorted({8, 16} if m <= 8 else {16, 32} if m <= 16 else {32})
    for bm, bn, ks, nw in itertools.product(bms, [64, 128, 256], [4, 6, 8, 12, 16, 24, 48], [2, 4]):
        cfg = dict(base, BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn, NUM_KSPLIT=ks, num_warps=nw)
        def fn(hidden, weight, weight_scale, q_norm_weight, kv_norm_weight, cfg=cfg):
            return triton_pair(hidden, weight, weight_scale, q_norm_weight, kv_norm_weight, config=dict(cfg))
        try: res.append((t(m, fn), bm, bn, ks, nw))
        except Exception as e: print("fail", m, bm, bn, ks, nw, str(e)[:60], flush=True)
    res.sort(); f = min(t(m, fused_mla_qkv_a_proj_rmsnorm), t(m, fused_mla_qkv_a_proj_rmsnorm))
    best = res[0]; again = t(m, lambda hidden, weight, weight_scale, q_norm_weight, kv_norm_weight: triton_pair(hidden, weight, weight_scale, q_norm_weight, kv_norm_weight, config=dict(base, BLOCK_SIZE_M=best[1], BLOCK_SIZE_N=best[2], NUM_KSPLIT=best[3], num_warps=best[4])))
    out[m] = dict(fused=round(f, 2), pair_best=round(min(best[0], again), 2), tile=best[1:], top3=[(round(x[0], 2),) + x[1:] for x in res[:3]])
    print("M", m, json.dumps(out[m]), "speedup", round(min(best[0], again) / f, 2), flush=True)
