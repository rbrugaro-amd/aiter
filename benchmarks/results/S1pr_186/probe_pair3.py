"""Sweep configs of gemm_a16w8_blockscale_preshuffle(prequant, skip_reduce) at the GLM-5.2 qkv_a shape."""
import functools, sys, json, itertools, time
import torch
from aiter.ops.triton.gemm.basic.gemm_a16w8_blockscale import gemm_a16w8_blockscale_preshuffle, _get_config
from op_tests.op_benchmarks.triton.bench_fused_mla_qkv_a_proj_rmsnorm import make_inputs, _KEYS, _Q, _KV, _ROPE, _K, _N, _EPS
from op_tests.op_benchmarks.triton.utils.argparse import get_do_bench_graph_kwargs, get_parser, get_rot_bufs_kwargs
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import RotatingBufferBench
ap = get_parser(kernel_name="probe"); ap.add_argument("--ms", default="8,32,1"); args = ap.parse_args()
b = RotatingBufferBench.from_dict({**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)})
def run(cfg, prequant, m):
    def gemm(hidden, weight, weight_scale, q_norm_weight, kv_norm_weight):
        return gemm_a16w8_blockscale_preshuffle(hidden, weight.view(_N // 16, _K * 16), weight_scale, prequant=prequant, skip_reduce=True, config=dict(cfg) if cfg else None)
    b.build_pool([functools.partial(make_inputs, m)], [_KEYS]); return b.bench(gemm) * 1000
for m in [int(x) for x in args.ms.split(",")]:
    base, _ = _get_config(m, _N, _K, True)
    print(f"M {m} default: prequant {run(None, True, m):.2f} us | no prequant (bf16 dot) {run(None, False, m):.2f} us", flush=True)
    best = []
    bms = [8, 16] if m <= 8 else [16, 32] if m <= 16 else [32]
    for bm, bn, ks, nw in itertools.product(bms, [32, 64, 128, 256], [4, 8, 16, 48], [2, 4, 8]):
        cfg = dict(base, BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn, NUM_KSPLIT=ks, num_warps=nw)
        try:
            t = run(cfg, True, m)
        except Exception as e:
            print("  fail", bm, bn, ks, nw, str(e)[:80], flush=True); continue
        best.append((t, bm, bn, ks, nw)); best.sort()
        print(f"  M {m} BM {bm} BN {bn} KS {ks} warps {nw}: {t:.2f} us   (best so far {best[0][0]:.2f})", flush=True)
    print(f"M {m} BEST5:", [(round(t, 2), bm, bn, ks, nw) for t, bm, bn, ks, nw in best[:5]], flush=True)
