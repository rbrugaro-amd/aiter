# PR ROCm/aiter#8218: replies to the review

Head after this work: `0e0b3f82353da1265fadca5608a34da6b63fdbf9` (rebased on upstream main `b507aa4b8`).
PR body to paste: `pr_drafts/upstream/mla-qkv-a-norm-quant-fused.md`.

Two answers below are decisions for Rita, marked **DECISION**. Read section 3 before you post.

## 1. Reply to the review of @Boss2002n

Thank you for the review. Head `0e0b3f823` is rebased on main `b507aa4b8` and has the changes below.

### Must fix

1. **Main already has this op. DECISION (see section 3).** I added the comparison. `bench_fused_mla_qkv_a_proj_rmsnorm.py --baseline` now times `gemm_a16w8_blockscale_preshuffle(prequant=True, skip_reduce=True)` + `fused_reduce_rms_fp8_group_quant` on the same buffers, with the installed config and with the fastest tile of a sweep. MI355X, CUDA-graph replay, rotating inputs, N 2624, K 6144:

   | M | this op us | pair, installed config us | pair, fastest tile us | this op vs fastest pair |
   |---:|---:|---:|---:|---:|
   | 1 | 5.96 | 107.58 | 8.36 | 1.40x |
   | 2 | 6.28 | 90.80 | 9.02 | 1.44x |
   | 4 | 6.25 | 91.17 | 9.20 | 1.47x |
   | 8 | 6.74 | 91.23 | 9.49 | 1.41x |
   | 16 | 6.95 | 80.94 | 10.67 | 1.53x |
   | 32 | 8.13 | 605.77 | 13.12 | 1.61x |

   The installed config of the GEMM is slow at this shape with `prequant=True`. The fastest tile is from a sweep of BLOCK_SIZE_M/N, NUM_KSPLIT and num_warps over the whole pair (84 candidates for each M). The outputs agree within 7e-3 relative.

   I did not add the Gluon kernels as a backend of the two wrappers, for these reasons:
   - The schedules are built for one exact M each. A backend of `gemm_a16w8_blockscale_preshuffle` must take every M and every shape that wrapper takes.
   - The producer and the finish share one partial layout (row pitch, shard count) that the schedule sets for both. The two wrappers exchange a plain `[splits, M, N]` tensor.
   - The finish returns BF16 q. `fused_reduce_rms_fp8_group_quant` also returns the FP8 q and its scales.

2. **No tuner entry. DECISION (see section 3).** Not changed. The schedule keys select between code paths (producer kind, tile, waves, shards) that are valid only in the six listed combinations. They are ports of six hand-written kernels, each checked bit-exact against its original. They are not a space of independent values, so a sweep would launch combinations that do not compile or are not checked. `M_LEQ_<x>` buckets do not fit either: I ran every schedule at M = 1, 2, 3, 4, 5, 7, 8, 12, 16, 24 and 32. Each schedule runs its own M only, except that the M 1 and M 2 schedules both run M 1 and M 2, and the M 8 and M 16 schedules both run M 8 and M 16.

3. **A test fails off gfx950.** Fixed. `test_unsupported_calls_report_reason` calls `_require_supported` on a valid M = 1 call first.

4. **Untested widths.** Fixed with a second tested shape: q 1536, K 7168 at M = 1, 2, 8, 16 (`test_matches_reference_other_width`, 3 draws each). M = 4 and M = 32 do not take K 7168, and the probe reports that.

### Nice to fix

- Trace names: `_finish` and `_m32_project` carry their config constexprs.
- `test_determinism` and `test_matches_aiter_chain` are deleted.
- Benchmark: the CK/HIP `--baseline` is removed, and the script imports the test's input generator. `--baseline` is now the Triton pair of item 1.
- Config: the unused `packed` keys are deleted. `q_vec` and `finish_num_warps` are in the JSON.
- Helpers: the kernels call `_packed_offset`, `_axes3` and `_quantize_block`. The wrapper imports `arch_info.gluon_dialect_supported` (PR #8220 adds the same helper).
- One finish routine: not changed. `_finish` reads a pitched `[parts, M, pitch]` buffer in shards, and `_m32_finish` reads `[M, splits, N]` in two roles. One routine needs both layouts behind a flag.
- The two diagonal helpers have a comment. The README gives 2.1 to 2.7 TB/s, from the benchmark. The module and probe docstrings are short.
- `Co-Authored-By` lines: **DECISION (see section 3).**

Validation at this head, MI355X (gfx950), Triton 3.8.0: `pytest op_tests/triton_tests/fusions/test_fused_mla_qkv_a_proj_rmsnorm.py` gives 31 passed. `black --check` and `ruff check` (0.16.0) pass.

## 2. Reply for each Copilot thread

### test line 211: platform guard

Thread: https://github.com/ROCm/aiter/pull/8218#discussion_r4621891994

> Fixed in 0e0b3f823. The test now calls `_require_supported` on a valid `hidden[:1]` call first, so it skips where the platform reason comes before the shape reasons.

### kernel line 16: module docstring

Thread: https://github.com/ROCm/aiter/pull/8218#discussion_r4621892038

> Fixed in 0e0b3f823. The kernel-module docstring is two sentences: what the kernels are, and why the partials are FP32.

### kernel line 337: `_packed_offset`

Thread: https://github.com/ROCm/aiter/pull/8218#discussion_r4621892079

> Fixed in 0e0b3f823. Both places call `_packed_offset`. In the stream producer the M = 16 branch had the same value as the helper, so the branch is gone.

### kernel line 541: `_axes3`

Thread: https://github.com/ROCm/aiter/pull/8218#discussion_r4621892105

> Fixed in 0e0b3f823. `_m32_indices` calls `_axes3` and keeps only the dimension expansion.

### kernel line 561: `_quantize_block`

Thread: https://github.com/ROCm/aiter/pull/8218#discussion_r4621892131

> Fixed in 0e0b3f823. `_m32_apply_record` calls `_quantize_block` and keeps the layout conversion.

### wrapper line 49: shared probes

Thread: https://github.com/ROCm/aiter/pull/8218#discussion_r4621892185

> Fixed in 0e0b3f823 for this wrapper. The Triton 3.8 check is `gluon_dialect_supported` in `utils/_triton/arch_info.py`, and the arch check is `arch_info.get_arch()`. The wrapper has no local copy. I did not change the GDN wrappers in this PR. PR #8220 adds the same helper, so the two merge cleanly.

### wrapper line 105: probe docstring

Thread: https://github.com/ROCm/aiter/pull/8218#discussion_r4621892211

> Fixed in 0e0b3f823. The support-probe docstring is two sentences.

### wrapper line 245: finish tuning values

Thread: https://github.com/ROCm/aiter/pull/8218#discussion_r4621892248

> Fixed in 0e0b3f823. `q_vec` and `finish_num_warps` are in each small-batch schedule of the JSON. `_finish` takes `Q_VEC`, and its layouts use `gl.num_warps()`.

### README line 307: description

Thread: https://github.com/ROCm/aiter/pull/8218#discussion_r4621892290

> Fixed in 0e0b3f823. The description is short sentences, and the bandwidth cell gives the measured 2.1 to 2.7 TB/s.

### bench line 13: docstring

Thread: https://github.com/ROCm/aiter/pull/8218#discussion_r4621892326

> Fixed in 0e0b3f823. The benchmark docstring is two sentences.

### bench line 74: forwarding function

Thread: https://github.com/ROCm/aiter/pull/8218#discussion_r4621892362

> Fixed in 0e0b3f823. The benchmark passes `fused_mla_qkv_a_proj_rmsnorm` to `bench_one` directly.

### bench line 140: print

Thread: https://github.com/ROCm/aiter/pull/8218#discussion_r4621892388

> Fixed in 0e0b3f823. The benchmark uses `from aiter import logger` with `%` placeholders.

### test line 15: module docstring

Thread: https://github.com/ROCm/aiter/pull/8218#discussion_r4621892426

> Fixed in 0e0b3f823. The test-module docstring is two sentences.

## 3. Decisions for Rita

**A. Must-fix 1 and 2: keep this op, or change direction.**
The new measurement changes the picture. The existing Triton pair, with a tuned tile, is within 1.4x to 1.6x of this op, and it takes every M. Against the installed config the gap is 12x to 75x, but that is a config problem, not a kernel problem. The reviewer's two must-fix items ask for a tunable backend of the existing wrappers. This op cannot become that without new kernels, because its schedules are exact-M ports. The options:
1. Keep the PR as a separate op, with the replies drafted above. The reviewer may not accept "not changed" on must-fix 2.
2. Open a small PR with a tuned config for the existing pair at the GLM-5.2 shape. It gives AITER an 8x to 46x gain on that path with no new kernel. The shared config also serves prequant=False calls, so that tile must be checked there too. Keep or close #8218 after that.
3. Both: keep #8218 as the faster option and also send the config.
The replies in section 1 assume option 1.

**B. `Co-Authored-By` lines.**
The reviewer asked to remove the AI `Co-Authored-By` lines from the commits. The two new commits also carry one. Removing them is a history rewrite and a force-push of this branch. The same lines are on #8220 and #8222. Say if you want them removed on one or on all three.
