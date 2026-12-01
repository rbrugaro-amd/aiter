# PR ROCm/aiter#8222: replies to the review

Head after this work: `6725b62578f10e6cb058d14ae0f0259be36b176d` (rebased on upstream main `b507aa4b8`).
PR body to paste: `pr_drafts/upstream/glm52-fp8-indexer-prepare.md`.

## 1. PR comment to post

All Copilot comments are addressed at head `6725b6257`. The branch is rebased on main `b507aa4b8`.

Changed:
- **Padded rows and the rotary tables (High).** A padded row (slot < 0) can hold any position. The finish now clamps it to the rotary tables before the cos/sin loads, in the query path and in the key path (also key-only), as `csrc/kernels/cache_kernels.cu` does. New test: `test_dsa_indexer_prepare_pad_rows_clamp_positions` (positions -7, `max_pos` and 2^40 on padded rows).
- **Supplied outputs (High).** `q_out` and `weights_out` are checked for shape, dtype, device and contiguity before the launches. A bad buffer raises `ValueError`. New test: `test_dsa_indexer_prepare_rejects_bad_outputs`.
- **Benchmark slots (High).** `bench_dsa_indexer_prepare.py` draws the cache slots from the selected `--pages`.
- **Head count (Medium).** The support probe accepts 32 or 64 index heads only. It also requires `cos_cache` and `sin_cache` to have the same row count.
- The Triton 3.8 probe is `arch_info.gluon_dialect_supported` in `utils/_triton/arch_info.py`, and the module docstrings are one or two sentences.

Validation at this head, MI355X (gfx950), Triton 3.8.0: `python -m pytest op_tests/triton_tests/attention/test_dsa_indexer_prepare.py -q` gives 45 passed. `black --check` and `ruff check` (0.16.0) pass. `python op_tests/op_benchmarks/triton/bench_dsa_indexer_prepare.py` gives 5.7 to 8.7 us for 1 to 32 rows, 3.6x to 5.3x against the unfused aiter chain. The PR description has a "Revision 2" section.

The Aiter Test Gate failure on the old head was in "Standard Tests" shard 4, which also failed on #8220 at the same time. This PR changes only Triton files. The rebase starts a new run.

## 2. Reply for each Copilot thread

### `_gluon_kernels/gfx950/attention/dsa_indexer_prepare.py` line 442: padded rotary positions

Thread: https://github.com/ROCm/aiter/pull/8222#discussion_r4621893916

> Fixed in 6725b6257. `_load_rope` now takes the slot and the table row count. For a padded row (slot < 0) it clamps the position to `[0, max_pos - 1]` before the cos/sin loads, as `csrc/kernels/cache_kernels.cu` does. The query path and the key path (also key-only) both use it, so a padded K row reads inside the tables and its cache write stays masked. `test_dsa_indexer_prepare_pad_rows_clamp_positions` puts -7, `max_pos` and 2^40 on padded rows and checks q, the weights and the cache.

### `attention/dsa_indexer_prepare.py` line 442: supplied outputs

Thread: https://github.com/ROCm/aiter/pull/8222#discussion_r4621893977

> Fixed in 6725b6257. The wrapper checks `q_out` ([T, H, 128] fp8 e4m3fn) and `weights_out` ([T, H] fp32) for shape, dtype, device and contiguity before either launch, and raises `ValueError` otherwise. `test_dsa_indexer_prepare_rejects_bad_outputs` covers an undersized, a wrong-dtype and a strided `q_out`, and an undersized `weights_out`.

### `bench_dsa_indexer_prepare.py` line 86: cache slots

Thread: https://github.com/ROCm/aiter/pull/8222#discussion_r4621894003

> Fixed in 6725b6257. `make_inputs` takes the page count, and every call site passes `--pages`. The slots are sampled from `pages * PAGE`.

### `attention/dsa_indexer_prepare.py` line 178: head count

Thread: https://github.com/ROCm/aiter/pull/8222#discussion_r4621894034

> Fixed in 6725b6257. The probe checks `heads in (32, 64)`, so 0 heads is reported as unsupported. `test_dsa_indexer_prepare_supported_rejects` has this case.
