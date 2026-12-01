# PR ROCm/aiter#8218: replies to the review

Head after this work: `0e6c581c9bd28606bf6f6e2c65591b5110b98f2b` (rebased on upstream main `b507aa4b8`).
The AI `Co-Authored-By` lines are removed from all five commits. The code is the same as at `0e0b3f823`.
PR body to paste: `pr_drafts/upstream/mla-qkv-a-norm-quant-fused.md`.

## 1. Reply to the review of @Boss2002n

@Boss2002n Thank you for the review. Head `0e6c581c9` is rebased on main `b507aa4b8`. My answers are below.

### Must fix

**1. Main already has this op.**

You are right that the first revision did not compare with that pair. I measured it. `bench_fused_mla_qkv_a_proj_rmsnorm.py --baseline` now times `gemm_a16w8_blockscale_preshuffle(prequant=True, skip_reduce=True)` + `fused_reduce_rms_fp8_group_quant` on the same buffers. MI355X, CUDA-graph replay, rotating inputs, GLM-5.2 shape (N 2624, K 6144):

| M | this op us | pair, installed config us | pair, our tuned tile us | this op vs tuned pair |
|---:|---:|---:|---:|---:|
| 1 | 5.96 | 107.58 | 8.36 | 1.40x |
| 2 | 6.28 | 90.80 | 9.02 | 1.44x |
| 4 | 6.25 | 91.17 | 9.20 | 1.47x |
| 8 | 6.74 | 91.23 | 9.49 | 1.41x |
| 16 | 6.95 | 80.94 | 10.67 | 1.53x |
| 32 | 8.13 | 605.77 | 13.12 | 1.61x |

Notes on these numbers:
- "Installed config" is `DEFAULT.json` of `gemm_a16w8_blockscale_preshuffled` on main `b507aa4b8`. Main has a tuned file for the DeepSeek-V3 shape (N=2112, K=7168) but none for the GLM-5.2 shape (N=2624, K=6144), so this shape runs the default tile (1 warp, 8 splits up to M 8). That tile is slow here with `prequant=True`.
- The "our tuned tile" column is from a sweep that we did by hand, not from the AITER tuner. We timed the whole pair for BLOCK_SIZE_M/N, NUM_KSPLIT and num_warps, 84 candidates for each M. The fastest tiles are BLOCK_SIZE_N 64, NUM_KSPLIT 24, 2 warps up to M 16, and 128 / 24 / 4 warps at M 32. They are in the benchmark script only.
- The outputs of the pair and of this op agree within 7e-3 relative.

So this op is 1.4x to 1.6x faster than the pair at its best tile, at the six decode batch sizes. I would like to keep it as a separate op, for these reasons:
- Each schedule is built for one exact M. A backend of `gemm_a16w8_blockscale_preshuffle` must take every M and every shape that the wrapper takes.
- The producer and the finish share one partial layout (row pitch, shard count), which the schedule sets for both launches. The two wrappers exchange a plain `[splits, M, N]` tensor.
- The finish returns BF16 q. `fused_reduce_rms_fp8_group_quant` also returns the FP8 q and its scales.

Two questions:
- Is a separate op acceptable to you with this comparison in the PR?
- Do you want a tuned file for the GLM-5.2 shape of the existing pair (`GEMM-A16W8_BLOCKSCALE_PRESHUFFLED-N=2624-K=6144.json`) as a separate PR? It makes that path 8x to 46x faster at this shape. I would produce it with the AITER tuner and check `prequant=False` at the same tile, because the two modes share one file.

**2. The new GEMM has no tuner entry.**

I did not change this, and I want to explain why. The schedule keys are not independent tuning values. They select between code paths (producer kind, tile, waves, shards) that are valid only in the six listed combinations. Each schedule is a port of one hand-written kernel and was checked bit-exact against it. A sweep over these keys would launch combinations that do not compile, or that nobody checked.

`M_LEQ_<x>` buckets do not fit for the same reason. I ran every schedule at M = 1, 2, 3, 4, 5, 7, 8, 12, 16, 24 and 32 against the fp64 reference. Each schedule passes at its own M only. The exceptions are that the M 1 and M 2 schedules both pass at M 1 and M 2, and the M 8 and M 16 schedules both pass at M 8 and M 16. Other M are reported as not supported, and the caller keeps its fallback.

The op follows the Gluon ops that keep named schedules under `configs/gfx950/gluon/` and have no tuner entry, for example `fused_gdn_decode_qkvz` and `kda_decode`. If you see a way to express these schedules that the tuner accepts, I am happy to change it.

**3. A test fails off gfx950.** Fixed. `test_unsupported_calls_report_reason` calls `_require_supported` on a valid M = 1 call first.

**4. The support check accepts widths that no test runs.** Fixed with a second tested shape: q 1536, K 7168 at M = 1, 2, 8, 16 (`test_matches_reference_other_width`, 3 draws each). M = 4 and M = 32 do not take K 7168, and the probe reports that.

### Nice to fix

- Trace names: `_finish` and `_m32_project` carry their config constexprs.
- `test_determinism` and `test_matches_aiter_chain` are deleted.
- Benchmark: the CK/HIP `--baseline` is removed, and the script imports the test's input generator. `--baseline` is now the Triton pair of item 1.
- Config: the unused `packed` keys are deleted. `q_vec` and `finish_num_warps` are in the JSON.
- Helpers: the kernels call `_packed_offset`, `_axes3` and `_quantize_block`. The wrapper imports `arch_info.gluon_dialect_supported` (PR #8220 adds the same helper).
- One finish routine: not changed. `_finish` reads a pitched `[parts, M, pitch]` buffer in shards, and `_m32_finish` reads `[M, splits, N]` in two roles. One routine needs both layouts behind a flag.
- The two diagonal helpers have a comment. The README gives 2.1 to 2.7 TB/s, from the benchmark. The module and probe docstrings are short.
- The AI `Co-Authored-By` lines are removed from the commits.

Validation at this head, MI355X (gfx950), Triton 3.8.0: `pytest op_tests/triton_tests/fusions/test_fused_mla_qkv_a_proj_rmsnorm.py` gives 31 passed. `black --check` and `ruff check` (0.16.0) pass.

## 2. Reply for each Copilot thread

### test line 211: platform guard

Thread: https://github.com/ROCm/aiter/pull/8218#discussion_r4621891994

> Fixed in 0e6c581c9. The test now calls `_require_supported` on a valid `hidden[:1]` call first, so it skips where the platform reason comes before the shape reasons.

### kernel line 16: module docstring

Thread: https://github.com/ROCm/aiter/pull/8218#discussion_r4621892038

> Fixed in 0e6c581c9. The kernel-module docstring is two sentences: what the kernels are, and why the partials are FP32.

### kernel line 337: `_packed_offset`

Thread: https://github.com/ROCm/aiter/pull/8218#discussion_r4621892079

> Fixed in 0e6c581c9. Both places call `_packed_offset`. In the stream producer the M = 16 branch had the same value as the helper, so the branch is gone.

### kernel line 541: `_axes3`

Thread: https://github.com/ROCm/aiter/pull/8218#discussion_r4621892105

> Fixed in 0e6c581c9. `_m32_indices` calls `_axes3` and keeps only the dimension expansion.

### kernel line 561: `_quantize_block`

Thread: https://github.com/ROCm/aiter/pull/8218#discussion_r4621892131

> Fixed in 0e6c581c9. `_m32_apply_record` calls `_quantize_block` and keeps the layout conversion.

### wrapper line 49: shared probes

Thread: https://github.com/ROCm/aiter/pull/8218#discussion_r4621892185

> Fixed in 0e6c581c9 for this wrapper. The Triton 3.8 check is `gluon_dialect_supported` in `utils/_triton/arch_info.py`, and the arch check is `arch_info.get_arch()`. The wrapper has no local copy. I did not change the GDN wrappers in this PR. PR #8220 adds the same helper, so the two merge cleanly.

### wrapper line 105: probe docstring

Thread: https://github.com/ROCm/aiter/pull/8218#discussion_r4621892211

> Fixed in 0e6c581c9. The support-probe docstring is two sentences.

### wrapper line 245: finish tuning values

Thread: https://github.com/ROCm/aiter/pull/8218#discussion_r4621892248

> Fixed in 0e6c581c9. `q_vec` and `finish_num_warps` are in each small-batch schedule of the JSON. `_finish` takes `Q_VEC`, and its layouts use `gl.num_warps()`.

### README line 307: description

Thread: https://github.com/ROCm/aiter/pull/8218#discussion_r4621892290

> Fixed in 0e6c581c9. The description is short sentences, and the bandwidth cell gives the measured 2.1 to 2.7 TB/s.

### bench line 13: docstring

Thread: https://github.com/ROCm/aiter/pull/8218#discussion_r4621892326

> Fixed in 0e6c581c9. The benchmark docstring is two sentences.

### bench line 74: forwarding function

Thread: https://github.com/ROCm/aiter/pull/8218#discussion_r4621892362

> Fixed in 0e6c581c9. The benchmark passes `fused_mla_qkv_a_proj_rmsnorm` to `bench_one` directly.

### bench line 140: print

Thread: https://github.com/ROCm/aiter/pull/8218#discussion_r4621892388

> Fixed in 0e6c581c9. The benchmark uses `from aiter import logger` with `%` placeholders.

### test line 15: module docstring

Thread: https://github.com/ROCm/aiter/pull/8218#discussion_r4621892426

> Fixed in 0e6c581c9. The test-module docstring is two sentences.
