"""Probe: fused_mla_qkv_a_proj_rmsnorm vs the Triton pair
gemm_a16w8_blockscale_preshuffle(prequant, skip_reduce) -> fused_reduce_rms_fp8_group_quant."""
import functools, sys
import torch
from aiter.ops.triton.fusions.fused_mla_qkv_a_proj_rmsnorm import fused_mla_qkv_a_proj_rmsnorm
from aiter.ops.triton.gemm.basic.gemm_a16w8_blockscale import gemm_a16w8_blockscale_preshuffle, _get_config
from aiter.ops.triton.quant.fused_fp8_quant import fused_reduce_rms_fp8_group_quant
from op_tests.op_benchmarks.triton.bench_fused_mla_qkv_a_proj_rmsnorm import make_inputs, _KEYS, _Q, _KV, _ROPE, _K, _N, _EPS, fused_op
from op_tests.op_benchmarks.triton.utils.argparse import get_do_bench_graph_kwargs, get_parser, get_rot_bufs_kwargs
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import RotatingBufferBench

def pair(hidden, weight, weight_scale, q_norm_weight, kv_norm_weight):
    qw, kvw = q_norm_weight, kv_norm_weight
    w2 = weight.view(_N // 16, _K * 16)
    y = gemm_a16w8_blockscale_preshuffle(hidden, w2, weight_scale, prequant=True, skip_reduce=True)
    if y.dim() == 3:
        r = fused_reduce_rms_fp8_group_quant(y[..., :_Q], qw, _EPS, inp2=y[..., _Q:_Q + _KV], inp2_weight=kvw,
            inp2_epsilon=_EPS, inp3=y[..., _Q + _KV:], dtype=torch.bfloat16, output_unquantized_inp1=True)
        return r[1], r[2], r[4]
    r = fused_reduce_rms_fp8_group_quant(y[:, :_Q], qw, _EPS, inp2=y[:, _Q:_Q + _KV], inp2_weight=kvw,
        inp2_epsilon=_EPS, dtype=torch.bfloat16, output_unquantized_inp1=True)
    return r[1], r[2], y[:, _Q + _KV:]

def main():
    ap = get_parser(kernel_name="probe"); args = ap.parse_args()
    b = RotatingBufferBench.from_dict({**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)})
    print(f"{'M':>4}{'fused us':>10}{'pair us':>10}{'speedup':>9}  ksplit  maxrel(q,kv,rope) pair vs fused")
    for m in (1, 2, 4, 8, 16, 32):
        torch.manual_seed(m)
        inp = make_inputs(m)
        cfg, _ = _get_config(m, _N, _K, True)
        a = fused_op(*inp); p = pair(*inp)
        errs = [((x.float() - y.float()).abs().max() / y.float().abs().max()).item() for x, y in zip(p, a)]
        res = []
        for fn in (fused_op, pair, fused_op, pair):
            b.build_pool([functools.partial(make_inputs, m)], [_KEYS]); res.append(b.bench(fn) * 1000.0)
        f, pr = min(res[0], res[2]), min(res[1], res[3])
        print(f"{m:>4}{f:>10.2f}{pr:>10.2f}{pr / f:>9.2f}  {cfg.get('NUM_KSPLIT')}  " + " ".join(f"{e:.3e}" for e in errs) + f"   (runs: {res[0]:.2f}/{res[2]:.2f} vs {res[1]:.2f}/{res[3]:.2f})", flush=True)
main()
