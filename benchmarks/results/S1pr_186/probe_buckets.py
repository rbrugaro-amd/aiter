"""Do the per-M schedules work at other M? Run every schedule at several M and check against the fp64 reference."""
import torch
import aiter.ops.triton.fusions.fused_mla_qkv_a_proj_rmsnorm as mod
from aiter.ops.shuffle import shuffle_weight
from op_tests.triton_tests.fusions.test_fused_mla_qkv_a_proj_rmsnorm import generate_inputs, ref_qkv_a_proj_rmsnorm, _ROPE, _EPS
MS = (1, 2, 3, 4, 5, 7, 8, 12, 16, 24, 32)
print("rows: schedule; columns: M ->", MS, flush=True)
for s in (1, 2, 4, 8, 16, 32):
    cfg = mod._schedule(s); run = mod._run_chains if cfg["producer"] == "chains" else mod._run_small
    row = []
    for m in MS:
        res = ""
        for draw in ("benign", "cancel"):
            hidden, weight, ws, qw, kvw = generate_inputs(m, draw)
            sh = shuffle_weight(weight, layout=(16, 16))
            try:
                outs = run(hidden, sh, ws, qw, kvw, _ROPE, _EPS, cfg)
                torch.cuda.synchronize()
                refs = ref_qkv_a_proj_rmsnorm(hidden, weight, ws, qw, kvw)
                ok = all(torch.isfinite(o).all() and torch.allclose(o.float(), r, atol=2**-5, rtol=1e-2) for o, r in zip(outs, refs))
                res += "P" if ok else "F"
            except Exception as e:
                res += "X"
        row.append(res)
    print(f"M_{s:<3}", " ".join(f"{r:>3}" for r in row), flush=True)
