# PR ROCm/aiter#8220: replies to the review

Head after this work: `5db6b8ecdb2134a04664d832980b210a8eec910f` (rebased on upstream main `18c13ef2a`).

## 1. PR comment to post

@vgokhale All Copilot comments are addressed at head `5db6b8ecd`. The branch is rebased on main `18c13ef2a`, and the two merge conflicts are resolved.

Changed:
- **Output addressing (High).** An `out` buffer that spans 2 GB or more now keeps the previous path. The kernels store through 32-bit buffer offsets, so a host gate covers both the row term and the per-element offsets. New test: `test_sparse_mla_fp8_h64_decode_wide_out`.
- **Helper reuse.** The Triton 3.8 probe is `arch_info.gluon_dialect_supported` in `utils/_triton/arch_info.py`. `relayout` in `sparse_mla_fp8.py` takes an optional dtype and shape, and the small kernel uses it. The panel kernel imports `_wide_query_scores` from the split kernel. The 64-head tests use the shared `reference()`, which now masks -1 indices.
- **Docstrings.** Kernel-module, helper and test docstrings are one or two sentences.
- **Tests.** Floating-point inputs have an explicit dtype.
- **Benchmark.** `bench_sparse_mla.py` counts only valid indices as gathered cache rows when rows are padded with -1.

Not changed, with the reason:
- **Rows above 2048 indices (High).** <TODO(Rita): keep or replace, see section 3.> This route is for the -1-padded `[C, 2048]` top-k table. The `has_invalid` docstring states that no row may hold more than 2048 indices. The row lengths are GPU values, so a host check needs a sync and cannot run under CUDA graph capture.
- **Probe copies in other wrappers.** The GDN and paged-attention-output-gate wrappers keep their own probe in this PR. They can import the shared one in a follow-up.

Validation at this head, MI355X (gfx950), Triton 3.8.0: `pytest -q op_tests/triton_tests/attention/test_sparse_mla.py` gives 195 passed, 1 skipped. `black --check` and `ruff check` (0.16.0) pass. The full benchmark was run again against main `18c13ef2a`: rotating geomean 1.63x at a 151 MB pool, 1.51x at 2.42 GB and 1.51x at 4.29 GB versus main's fp8 path, all numerics rows pass. The PR description has a "Revision 2" section with these numbers.

The Aiter Test Gate failure on the old head was in "Standard Tests" shard 4, which also failed on #8222 at the same time. This PR changes only Triton files. The rebase starts a new run.

## 2. Reply for each Copilot thread

Threads that repeat one finding share one reply.

### `sparse_mla_fp8_h64_panel.py` line 13 (3 threads)

Threads: https://github.com/ROCm/aiter/pull/8220#discussion_r4621875107, https://github.com/ROCm/aiter/pull/8220#discussion_r4621875145, https://github.com/ROCm/aiter/pull/8220#discussion_r4621875184

> Fixed in 5db6b8ecd. The module docstring is now two sentences and points to `sparse_mla_fwd` for the contract.

### `sparse_mla_fp8_h64_panel.py` line 162 (1 thread)

Threads: https://github.com/ROCm/aiter/pull/8220#discussion_r4621875229

> Fixed in 5db6b8ecd. The panel kernel imports `_wide_query_scores` from `sparse_mla_fp8_h64_split.py`. The local copy is removed.

### `sparse_mla_fp8_h64_panel.py` line 164 (2 threads)

Threads: https://github.com/ROCm/aiter/pull/8220#discussion_r4621875277, https://github.com/ROCm/aiter/pull/8220#discussion_r4621875329

> Fixed in 5db6b8ecd. The panel kernel imports `_wide_query_scores` from `sparse_mla_fp8_h64_split.py`. The local copy is removed.

### `sparse_mla_fp8_h64_small.py` line 17 (3 threads)

Threads: https://github.com/ROCm/aiter/pull/8220#discussion_r4621875379, https://github.com/ROCm/aiter/pull/8220#discussion_r4621875436, https://github.com/ROCm/aiter/pull/8220#discussion_r4621875486

> Fixed in 5db6b8ecd. The module docstring is now two sentences and points to `sparse_mla_fwd` for the contract.

### `sparse_mla_fp8_h64_small.py` line 39 (2 threads)

Threads: https://github.com/ROCm/aiter/pull/8220#discussion_r4621875541, https://github.com/ROCm/aiter/pull/8220#discussion_r4621875598

> Fixed in 5db6b8ecd. `relayout` in `sparse_mla_fp8.py` now takes an optional dtype and shape. The small kernel calls it, and its own version switch is removed. The existing callers of `relayout` are unchanged, and the full `test_sparse_mla.py` suite passes.

### `sparse_mla_fp8_h64_small.py` line 712 (1 thread)

Threads: https://github.com/ROCm/aiter/pull/8220#discussion_r4621874969

> Resolved in 5db6b8ecd with a host gate, not an int64 cast. The stores are buffer stores, so the per-element offsets (`oh * out_stride1 + od`) are also 32-bit, and a cast of the row term alone does not cover a large `stride(1)`. `_h64_decode_config` now declines an `out` whose addressable span is 2 GB or more, and that call runs the previous path. The same gate covers the split and panel kernels. `test_sparse_mla_fp8_h64_decode_wide_out` checks that such a buffer is not routed and that the result is correct.

### `sparse_mla_fp8_h64_split.py` line 14 (3 threads)

Threads: https://github.com/ROCm/aiter/pull/8220#discussion_r4621875651, https://github.com/ROCm/aiter/pull/8220#discussion_r4621875691, https://github.com/ROCm/aiter/pull/8220#discussion_r4621875736

> Fixed in 5db6b8ecd. The module docstring is now two sentences and points to `sparse_mla_fwd` for the contract.

### `sparse_mla.py` line 725 (3 threads)

Threads: https://github.com/ROCm/aiter/pull/8220#discussion_r4621875777, https://github.com/ROCm/aiter/pull/8220#discussion_r4621875822, https://github.com/ROCm/aiter/pull/8220#discussion_r4621875866

> Fixed in 5db6b8ecd. The probe moved to `utils/_triton/arch_info.py` as `gluon_dialect_supported`, with a two-sentence docstring.

### `sparse_mla.py` line 729 (1 thread)

Threads: https://github.com/ROCm/aiter/pull/8220#discussion_r4621875910

> Fixed in 5db6b8ecd for this wrapper. The version check is now `arch_info.gluon_dialect_supported` in `utils/_triton/arch_info.py`, and `sparse_mla.py` has no local copy. I did not change `fused_gdn_decode_qkvz.py`, `fused_gdn_prefill_qkvz.py` or `paged_attention_output_gate.py` in this PR, to keep its scope to sparse MLA. They can import the shared probe in a follow-up.

### `sparse_mla.py` line 742 (3 threads)

Threads: https://github.com/ROCm/aiter/pull/8220#discussion_r4621875944, https://github.com/ROCm/aiter/pull/8220#discussion_r4621875983, https://github.com/ROCm/aiter/pull/8220#discussion_r4621876044

> Fixed in 5db6b8ecd. The docstring of `_h64_decode_config` is now two sentences.

### `sparse_mla.py` line 747 (1 thread)

Threads: https://github.com/ROCm/aiter/pull/8220#discussion_r4621875025

> TODO(Rita): see section 3 below. Default reply: Not changed. This route is for the -1-padded `[C, 2048]` top-k table, where each row holds exactly 2048 entries. The `has_invalid` docstring states the limit: no row may hold more than 2048 indices. The row lengths are values on the GPU, so a host check needs a sync and cannot run under CUDA graph capture. A ragged CSR with -1 sentinels, exactly C * 2048 indices and a row above 2048 is the only call that changes.

### `bench_sparse_mla.py` line 144 (1 thread)

Threads: https://github.com/ROCm/aiter/pull/8220#discussion_r4621875069

> Fixed in 5db6b8ecd. The benchmark now counts only indices >= 0 as gathered cache rows (KV traffic and FLOPs). The index-stream traffic still uses the padded length.

### `test_sparse_mla.py` line 531 (3 threads)

Threads: https://github.com/ROCm/aiter/pull/8220#discussion_r4621876094, https://github.com/ROCm/aiter/pull/8220#discussion_r4621876134, https://github.com/ROCm/aiter/pull/8220#discussion_r4621876175

> Fixed in 5db6b8ecd. The helper docstring is now two sentences.

### `test_sparse_mla.py` line 534 (3 threads)

Threads: https://github.com/ROCm/aiter/pull/8220#discussion_r4621876217, https://github.com/ROCm/aiter/pull/8220#discussion_r4621876276, https://github.com/ROCm/aiter/pull/8220#discussion_r4621876322

> Fixed in 5db6b8ecd. Both allocations have `dtype=torch.float32`.

### `test_sparse_mla.py` line 541 (3 threads)

Threads: https://github.com/ROCm/aiter/pull/8220#discussion_r4621876379, https://github.com/ROCm/aiter/pull/8220#discussion_r4621876422, https://github.com/ROCm/aiter/pull/8220#discussion_r4621876476

> Fixed in 5db6b8ecd. The `torch.rand` call has `dtype=torch.float32`.

### `test_sparse_mla.py` line 547 (3 threads)

Threads: https://github.com/ROCm/aiter/pull/8220#discussion_r4621876524, https://github.com/ROCm/aiter/pull/8220#discussion_r4621876579, https://github.com/ROCm/aiter/pull/8220#discussion_r4621876632

> Fixed in 5db6b8ecd. The `torch.rand` call has `dtype=torch.float32`.

### `test_sparse_mla.py` line 556 (3 threads)

Threads: https://github.com/ROCm/aiter/pull/8220#discussion_r4621876674, https://github.com/ROCm/aiter/pull/8220#discussion_r4621876740, https://github.com/ROCm/aiter/pull/8220#discussion_r4621876786

> Fixed in 5db6b8ecd. The scale has `dtype=torch.float32`.

### `test_sparse_mla.py` line 567 (4 threads)

Threads: https://github.com/ROCm/aiter/pull/8220#discussion_r4621876829, https://github.com/ROCm/aiter/pull/8220#discussion_r4621876871, https://github.com/ROCm/aiter/pull/8220#discussion_r4621876915, https://github.com/ROCm/aiter/pull/8220#discussion_r4621876975

> Fixed in 5db6b8ecd. `reference()` now masks -1 indices, and the 64-head tests call it on the dequantized q and cache. The second reference and its untyped allocation are removed.

## 3. Open decision: rows above 2048 indices

Copilot finding: with C=2 and `kv_indptr=[0, 4096, 4096]`, the call has C * 2048 indices and passes the route check, but the kernels read only the first 2048 entries of row 0. Before this PR the generic kernel handled that call correctly.

Options:
- **A. Keep the documented limit (current state).** No code change. The reply above explains it. Risk: a maintainer does not accept a "no change" answer on a High finding.
- **B. Explicit opt-in.** Route only when the caller passes a new optional keyword that promises the row bound. This is sound, but it adds a public keyword to `sparse_mla_fwd`.
- **C. Fail loudly on the device.** The kernels write NaN for a row whose count is above 2048. No API change, but it edits the three tuned kernels and needs a new timing run.

A host-side check of the row lengths is not an option: it needs a GPU sync and cannot run under CUDA graph capture.
