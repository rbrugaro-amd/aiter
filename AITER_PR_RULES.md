# AITER PR rules for agents

Give this file to any agent that prepares or updates a ROCm/aiter PR. It collects the written AITER rules that our
PRs broke and the feedback that reviewers gave on #8218, #8220, #8222, #9048, #9051 and #9157 (Nov-Dec 2026).
Most review findings were already written down in AITER's own README files. **Read those files before you write
code, and check every changed file against them before you ask for review.**

## 0. Read these files first (on current `upstream/main`, not from memory)

| File | What it rules |
|---|---|
| `aiter/ops/triton/README.md` | kernels, configs, tests, docs, PRs (29 numbered rules) |
| `aiter/ops/triton/AGENTS.md` | entry point for agents; links the files below |
| `aiter/ops/triton/configs/AGENTS.md` | config files, loaders, key schemes |
| `op_tests/triton_tests/README.md` | unit-test rules, device/dtype, speed, logging |
| `op_tests/op_benchmarks/triton/README.md` | benchmark rules (RotatingBufferBench only, Triton ops only) |
| `.github/instructions/aiter-ops-triton.instructions.md` | what Copilot flags on Triton PRs |
| `.claude/skills/review-pr/rules.md` | the maintainers' review rules (C4 arch literals, E5 owner sign-off, T8 knobs...) |
| `aiter/ops/triton/utils/_triton/tuning/AGENTS.md` | tuner entries and self-checks |
| `CONTRIBUTE.md`, `.github/pull_request_template.md` | PR process, one backend per PR, stacked PRs, self-review section |
| `CONTACTS.md` | area contacts: who reviews what |
| `aiter/moev2/README.md` | any change near `fused_moe` or `aiter/moev2/` (coordinate with @qli88) |
| `.github/scripts/pr_self_review.py` | the readiness bot; validate the PR body with it |
| `.github/scripts/select_triton_tests.py`, `check_heavy_ci_gate.sh`, `run_ci_label_gate.py` | which tests CI runs, and when |

These files change often. Re-read them for every PR and every review round.

## 1. Before you write a kernel

1. **Search AITER for an op or kernel with the same or almost the same function, and extend it.** README rule 1:
   "Extend or reuse them. Do not add a duplicate." Reviewers rejected new kernels next to an existing one (#8220 F2:
   three new sparse-MLA kernels next to `_sparse_mla_fp8`; #8218: "main already has this op", the
   `gemm_a16w8_blockscale_preshuffle` + `fused_reduce_rms_fp8_group_quant` pair).
2. **A new kernel needs evidence that extending the existing one was tried and failed.** Try a constexpr mode and
   config rows in the existing kernel first. If that fails, put in the PR description the branch or commit of the
   attempt, a table of the existing shapes before and after, and the state or loop that cannot be a mode.
3. **Compare against the best upstream path with a tuned config**, not only the installed default: tuned CSV rows,
   `get_gemm_config` buckets, or a quick sweep. Say which. Time with cold rotating inputs as well as hot.
4. **Use the shared helpers; do not copy code** (README rule 6). Check `_gluon_kernels/common/`,
   `_triton_kernels/common/`, other kernels of the same arch (quant, RMSNorm, RoPE, Hadamard, MFMA, buffer-load,
   `remap_xcd`, `pid_grid`, `make_kernel_repr`) and `aiter/ops/triton/quant/`. Kernels ported from the Artemis
   packs (OpenAI-partner kernel families) had duplicated blocks inside the new files (#8220 F3: four blocks of 16-36
   lines) and local copies of AITER helpers (#8218). Put each repeated block in one helper.
5. **Do not add helpers under `aiter/ops/triton/utils/` unless a reviewer asks.** Any change there makes CI run the
   full Triton suite (177 files), and unrelated shards then fail. Boss2002n rejected a new
   `arch_info.gluon_dialect_supported()` ("I dont think we need this"). Keep version or arch checks in the wrapper,
   as a module constant, following precedent (`_TRITON_GE_38 = Version(triton.__version__) >= Version("3.8.0")` in
   `attention/pa_decode_sparse.py`).
6. **Do not edit `aiter/ops/triton/gluon/README.md`** (it will be deprecated). Document the op in its docstrings.
7. **One backend per PR, one problem per PR** (README rules 22-23). Kernel + wrapper + unit test + benchmark go in
   the same PR (rule 2).

## 2. Wrapper and host code

1. **Host code launches no GPU work through PyTorch** (#8220 F1): no `torch.arange`, tensor arithmetic, dtype
   conversion, `.contiguous()`, or `reshape` that copies, on the call path. Pass scalars and tensors as given and
   convert in the kernel. Assert `is_contiguous()` and use `view`. If an index pointer is needed, take the caller's
   or write it with a kernel.
2. **No tuning values in Python** (README rule 11, configs/AGENTS.md rule 1): no size cuts that pick a mode
   (`row_first = tokens >= 8`), no literal vector widths or tile sizes in launches (#8222 F3). Put them in the
   `DEFAULT.json` buckets and read them through the `utils/` loaders. Keep only the checks the kernel asserts.
3. **Configs must work with the tuner**: GEMM keys are `M_LEQ_<x>` and `"any"` only (rule 13). Per-exact-M schedules
   that cannot be buckets were rejected (#8218). If you register a tuner entry, reuse the kernel's own limit check
   (`get_config_limit`) instead of a copy (#9051 Copilot).
4. **No new public API unless unavoidable.** Route through the existing entry point (`tgemm.mm`, `sparse_mla_fwd`,
   `pa_decode_sparse`, `fused_moe`) and follow the precedent there.
5. **Arch strings**: use `get_arch()` / arch names (rule 7). No new arch literal in central dispatch (review rule C4);
   a named constant in the kernel's own wrapper is fine.
6. **Every argument the kernel cannot serve must make the call fall back**, and other callers must keep their exact
   path. Check every argument of the entry point, including rarely used ones (#9048 missed `post_gemm2_rms_weight`)
   and layout tags (#9048 Copilot: reject incompatible `aiter_shuffle_layout`, interleave and scale tags; a missing
   tag may mean the served weights, so check what the real loader sets).
7. **Address arithmetic**: keep 64-bit arms for tensors of 2^31 bytes and more; served pools are often 2-4 GB.
   Test a pool larger than 2^31 bytes.
8. **Numerics**: decode special values like AITER's reference helpers do (E8M0 255 is NaN, not inf; #9048).
9. **Comments**: one or two short sentences (rule 18); ASD-STE100 style (rule 21); docstrings say what, args,
   return and limits (rule 19); contract docstrings must match the code (#9157).

## 3. Unit tests (`op_tests/triton_tests/`)

The reviewers' rule: **a Triton test checks kernel functionality against a PyTorch-native reference, and nothing
else.** This removed tests on #8218, #8220 and #8222.

1. Compare only with a PyTorch reference. Do not compare with a HIP/CK op (`aiter.ops.cache`...) or with another
   run or arm of the same kernel (#8222 F1). For an int64/large-pool arm, check it against the reference too.
2. Do not test host plumbing: no tests of the support predicate's reasons, of `ValueError` on bad arguments, of
   output-buffer passing, or of test helpers (#8218 F1, #8222 F2).
3. Do not test dispatch: no assertions on which config or path was selected, no tests that only check that an
   unrouted call still runs the old path (#8220 F4). Choose test shapes that the new path serves, and verify the
   routing in your own validation, not in the test.
4. Skip unsupported platforms with a module-level `pytestmark` on the arch (as
   `attention/test_paged_attention_output_gate.py`), not by calling the support predicate.
5. Fp32-output tests need fp32 tolerances (and a check that the output is not a bf16-rounded copy) (#9051 Copilot).
6. Follow `op_tests/triton_tests/README.md`: call the public wrapper; asserts, not prints; tensors made on the GPU
   with an explicit `dtype`; `torch.testing.assert_close`; `from aiter import logger` with `%` placeholders.
7. Changes near MoE dispatch also need the moev2 checks: `tests/test_moev2_*.py`,
   `python tests/moe_dispatch/snapshot.py --check`, and a case in `tests/moe_dispatch/gpu_differential.py` for any
   call that moev2 refuses (option `"legacy"` with the `why_not` reason for calls the path does not claim; `"declined"`
   is only for calls it claims and then declines).

## 4. Benchmarks (`op_tests/op_benchmarks/triton/`)

1. Time only through `RotatingBufferBench`. No `torch.cuda.Event` loops, no `do_bench`, no `--eager` mode (#8222 F4).
2. Benchmark only Triton ops. Do not time HIP/CK/ASM baselines in the script (#8222 F5); put the comparison table in
   the PR description.
3. Share the input generator with the unit test (import it from the test file). No accuracy asserts in benchmarks.

## 5. Commits and pushes

1. **No AI `Co-Authored-By` lines** (rule 29).
2. **After review starts, never force-push.** Merge `main` into the branch (one merge commit) and add fix commits on
   top. Reviewers lose context on a rebase.
3. AITER squashes the PR. **Each commit message describes the final change**, not the review history: do not open
   with "Review follow-up:" and do not describe an earlier version (#9157).
4. Merge `main` before you ask for re-review when the PR is far behind or GitHub shows a conflict. After the merge,
   re-run the tests: main changes the code under you (moev2 PR4-PR6 removed `clamps()` and restructured
   `comm_fused.py` under #9048; a CSV conflict on #9051 needed both sides kept).
5. Run `ruff` (CI pins 0.16.0) and `black` inside the repo, so the repo config applies.

## 6. PR description and the readiness bot

1. Use `.github/pull_request_template.md`. The `## PR Self-Review` section needs these exact `###` headings:
   `Reviewed revision`, `Behavior and intent`, `Validation and unverified scope`, `PR-specific question`,
   `Changed op tests`. Validate before posting:
   `python3 -c "import sys;sys.path.insert(0,'.github/scripts');import pr_self_review as g;print(g.validate_author_answers(open(DRAFT).read(), HEAD_SHA, CHANGED_TESTS)[0])"`
2. **Update `Reviewed revision` to the new head SHA after every push.** Otherwise the bot says "WAITING ON AUTHOR"
   (this happened on #8218 and #8220).
3. Answer every Copilot finding in its thread (a substantive reply, not "done"). Resolve the thread after replying.
4. Description parts: motivation, technical details, test plan, test results (rule 24). Graph-mode device time is
   the headline; state hot and cold inputs; give the exact versions (image, AITER SHA, Triton, flydsl).
5. No hard line wraps in paragraphs; no "Generated with" footer.
6. Name the precedent for each design choice (file:line on main) and say where there is none.

## 7. CI facts

1. **GPU CI runs only after an authorized non-author applies the `run-ci` label to the current head**
   (`run_ci_label_gate.py`). Without it every GPU job is skipped and the Aiter Test Gate shows failed. The label must
   be applied again after each push. Ask the reviewer for it in your comment.
2. `select_triton_tests.py` picks tests from the changed paths. Any change under `aiter/ops/triton/utils/`,
   `.github/` or the common kernel folders runs the full suite. It always adds
   `kimi_delta_attn/test_flash_kda.py`, `test_fast_launch.py` and `gemm/basic/test_gemm_a16w4.py`.
3. "Re-run failed jobs" reuses the old merge commit and its artifacts. It cannot pick up a fix on main, and it fails
   once the artifacts expire ("Artifact not found for name: triton_shards"). Push a merge of main instead.
4. Before you call a failure unrelated, show it: the failing test does not import your code, and main fails the
   same job (check main's own runs of that job). Examples: FlashKDA graph-capture bug (#9195, fixed by #9097);
   Standard Tests shards failing on main; Multi-GPU `test_mega_moe_tp.py` (skipped on main since #9516).
5. AITER CI pins Triton 3.9.0; the SGLang nightly ships 3.7.x. Test on both. Check `requirements.txt` for the flydsl
   pin (0.6.0 on 2026-12-18).

## 8. Reviewers and owners

- Use `CONTACTS.md` for the area contact; ping after about a week of no response, then the backup.
- `fused_moe.py` and other core dispatch files need owner sign-off (review rule E5; @valarLip for `fused_moe`).
  moev2 changes need @qli88.
- Triton/Gluon: @vgokhale, @azaidy, @Dewei-Wang-sh. GEMM tuned tables: @demonsan, @yifehuan.
- When a reviewer is away, check `git log` top committers of the changed files.

## 9. Fix the root cause, not the observed symptom

valarLip on #9157: the PR fixed the read that was seen failing but not a sibling read with the same hazard. When
you fix a bug, search for every other place with the same pattern and fix or name them.

## 10. Checklist before you ask for review

- [ ] Searched AITER for an existing op/kernel/helper; tried extending it; evidence in the description if not.
- [ ] No duplicated blocks inside the new files; shared helpers used.
- [ ] No changes under `aiter/ops/triton/utils/` or `gluon/README.md` unless asked.
- [ ] No tuning values or size cuts in Python; configs in `DEFAULT.json` with loader-compatible keys.
- [ ] No torch ops that launch GPU work on the host path.
- [ ] Tests compare only with a PyTorch reference; no plumbing, dispatch or helper tests.
- [ ] Benchmark uses only `RotatingBufferBench` and times only Triton ops.
- [ ] Every file checked against the README files in section 0.
- [ ] Tests pass on Triton 3.9.0 and 3.7.x; benchmark compared with the tuned upstream path, hot and cold.
- [ ] `ruff` 0.16.0 and `black` clean in the repo; no AI co-author lines; commit messages describe the final change.
- [ ] PR body validated with `pr_self_review.py`; `Reviewed revision` = current head.
- [ ] Every Copilot thread answered; `run-ci` requested.
