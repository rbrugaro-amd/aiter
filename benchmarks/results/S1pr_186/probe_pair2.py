"""Split the pair's time: GEMM (prequant, skip_reduce) alone vs reduce+RMSNorm alone; print configs."""
import functools, sys, json
import torch
from aiter.ops.triton.gemm.basic.gemm_a16w8_blockscale import gemm_a16w8_blockscale_preshuffle, _get_config
from aiter.ops.triton.quant.fused_fp8_quant import fused_reduce_rms_fp8_group_quant
from op_tests.op_benchmarks.triton.bench_fused_mla_qkv_a_proj_rmsnorm import make_inputs, _KEYS, _Q, _KV, _ROPE, _K, _N, _EPS
from op_tests.op_benchmarks.triton.utils.argparse import get_do_bench_graph_kwargs, get_parser, get_rot_bufs_kwargs
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import RotatingBufferBench
ap = get_parser(kernel_name="probe"); args = ap.parse_args()
b = RotatingBufferBench.from_dict({**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)})
def gemm(hidden, weight, weight_scale, q_norm_weight, kv_norm_weight):
    return gemm_a16w8_blockscale_preshuffle(hidden, weight.view(_N // 16, _K * 16), weight_scale, prequant=True, skip_reduce=True)
for m in (1, 8, 32):
    cfg, _ = _get_config(m, _N, _K, True); print("M", m, "config", json.dumps(cfg), flush=True)
    b.build_pool([functools.partial(make_inputs, m)], [_KEYS]); g = b.bench(gemm) * 1000
    inp = make_inputs(m); y = gemm(*inp)
    def mk(m=m, y=y):
        return (torch.randn_like(y), torch.randn(_Q, dtype=torch.bfloat16, device="cuda"), torch.randn(_KV, dtype=torch.bfloat16, device="cuda"))
    def red(y, qw, kvw):
        return fused_reduce_rms_fp8_group_quant(y[..., :_Q], qw, _EPS, inp2=y[..., _Q:_Q + _KV], inp2_weight=kvw, inp2_epsilon=_EPS, inp3=y[..., _Q + _KV:], dtype=torch.bfloat16, output_unquantized_inp1=True)
    b.build_pool([mk], [["y", "qw", "kvw"]]); r = b.bench(red) * 1000
    print(f"M {m}: gemm {g:.2f} us  reduce+rms {r:.2f} us  y_pp {tuple(y.shape)}", flush=True)
