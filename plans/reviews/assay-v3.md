# Study cleanup and frozen assay review

Read-only review on 12 December 2026. The improve skill and its audit playbook were readable. Correctness, security, test coverage and finding format were applied. The plans index, frozen assay plan, architecture, ownership and execution documents were read as data. No source, index, environment or dependency was changed. Only this review file was written.

The review covered main changes since `9724a2a`, the pure assay milestone `e663bd2` integrated as `6a820d2`, and successive live assay snapshots. Findings below refer to the exact bytes inspected or executed. The worker continued editing during this review, so these findings are not a verdict on its eventual commit.

## Findings

After this review, coordinator v3 fixed interruption output retention in `d3cb1cc`. The new CPU checks first reproduced missing IDs, then passed for both a direct interruption and an interruption grouped with an accounting failure. All 18 backend CPU tests, Ruff and strict model typing passed. Fresh source-bound numerical and replay evidence remains required.

Coordinator v3 reviewed and integrated the startup device fix in `a2b83dd`. The parent samples and enforces allocated, reserved and peak bytes after load and attestation, before a child can reset allocator counters. Scalar over-limit tests require one shared close and zero opened scopes. All 183 integrated source/study/assay CPU tests passed, with Ruff and strict typing. This resolves the demonstrated control-flow gap. It does not establish the resource use of a real assay attempt.

### [Correctness-01] Enforce the shared startup device ceiling

New live orchestration defect. Impact P1. Effort S to M, including scalar resource checks. Fix risk MED because allocator reset windows and shared weight residency must remain distinguishable. Confidence HIGH for the missing gate. Actual hardware overrun was not exercised.

Evidence:

- `/home/qvost/.t3/worktrees/emend/emend-frozen-assay/src/emend/assay.py:1731` records outer startup with `_AssayRecorder`. At line 1773 it calls `_finish` without an allocation backend. Shared startup consequently has no device memory sample.
- The same snapshot's `assay.py:2159` boundary checks deadline, aggregate tokens and host high water mark. Its load at line 2189 synchronizes but never enforces the CUDA allocated or reserved peak ceiling.
- `/home/qvost/Projects/emend/src/emend/backend.py:295` resets CUDA peak counters when the first scope opens, at line 300. A temporary load or attestation peak can therefore disappear before the first child resource check.

Source identity:

| File | SHA-256 | mtime_ns |
| --- | --- | --- |
| Live `src/emend/assay.py` | `931810e325084cf0d8cd1f1acd9463d266a90e814e7a7f78d97355bd02137204` | `1797052219342485673` |
| Main `src/emend/backend.py` | `105ab5864ccd51dfd39bc6f94d92cd451cb848c34b159f811af9f385bfc81c3e` | `1797050335569474883` |
| Live `tests/test_assay.py` used for scalar fixtures | `5426741977ca073b6351a6ed77ed297af5407f6c77a2a9ffa089d11e5c7d705b` | `1797052103216925985` |

An attempt can report passed after exceeding its frozen device ceiling during startup. Historical prerequisite footprints and a free-memory admission sample do not measure that attempt's load peak.

Reproduction used the existing core Python and live test helpers in a temporary directory. Import the hash-pinned live assay into `emend.assay` in memory, then load its `tests/test_assay.py`. Use `prepared_run` with its toy tokenizer and scalar weights. Replace `_validate_prerequisites` with a no-op only to isolate execution from the synthetic evidence fixture. Wrap `_load_weights` to set a synthetic transient peak to `3 << 30`, above the fixture's `2 << 30` device ceiling. Wrap the first `weights.scope` to reset that peak to the scalar ledger's 2,000 bytes, reflecting the real backend reset. Run `run_assay`.

Observed result was `passed`, 224 scopes, one load and one close. All three shared startup costs had `memory=None` and `memory_reason="no allocation scope"`. The source bytes remained unchanged during the experiment. This proves the missing control path with scalar doubles. It does not establish a real CUDA overrun or measure a model footprint.

### [Correctness-02] Retain partial answers on interruption

Pre-existing backend defect in the reviewed path. Impact P2. Effort S, including an interruption test. Fix risk MED because interruption must retain its unsafe classification. Confidence HIGH.

Evidence:

- `/home/qvost/Projects/emend/src/emend/backend.py:741` appends each emitted token and advances the emitted counter. Line 746 catches only `Exception`, so `KeyboardInterrupt`, `SystemExit` and a `BaseExceptionGroup` bypass the partial-token wrapper.
- `/home/qvost/Projects/emend/src/emend/study.py:209` can retain only partial IDs carried by the exception. Its answer handler cannot recover the backend's local answer list after an interruption.
- `tests/test_backend.py:288` covers an ordinary continuation exception, but the reviewed suite has no equivalent interruption case.

Source identity:

| File | SHA-256 | mtime_ns |
| --- | --- | --- |
| Main `src/emend/backend.py` | `105ab5864ccd51dfd39bc6f94d92cd451cb848c34b159f811af9f385bfc81c3e` | `1797050335569474883` |
| Main `src/emend/study.py` inspected initially | `8ceabbfdb76c1d0664ebc69e599f06c7009117de321e274763761eda4fb3e0dd` | `1797051703899949924` |
| Main `tests/test_backend.py` | `7f564feb89df164c87ee61d1504c2422d5c25f54b95865c96c501113c3ac6f34` | `1797051518956991899` |

Failure reports can show an emitted-token count without the corresponding raw token IDs. Cleanup still completes, but the retained evidence loses output already produced before the interruption.

Exact reproduction, using CPU storage doubles only:

1. Run the existing backend Python with `PYTHONDONTWRITEBYTECODE=1`, `PYTHONPATH=/home/qvost/Projects/emend/src`, `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`.
2. Load `tests/test_backend.py` with `runpy.run_path`. Construct `StorageWeights`, open a scope, replay `(1,)`, then fork the parent.
3. Wrap `scope._advance_scratch` so its second call raises `KeyboardInterrupt` and its first call delegates to the original operation.
4. Call `scope.answer(scratch, Query("interrupt", (6,), 128))` and catch `BaseException` in the reproduction process.

Observed result was `KeyboardInterrupt`, no `partial_tokens` attribute, and `scope.ledger().emitted_tokens == 1`. Releasing scratch, closing the scope and closing weights left zero live states. No model was loaded and no CUDA kernel ran.

## Finding resolved during review

Main `study.py:1285` at SHA `8ceabbfdb76c1d0664ebc69e599f06c7009117de321e274763761eda4fb3e0dd`, mtime_ns `1797051703899949924`, promoted a later teardown timer failure ahead of an earlier method-close failure. An empty-workload CPU reproduction observed method close then timer failure, while the report selected the timer as primary and reversed their cleanup order.

Coordinator v3 accepted this finding and replaced the separate collections with chronological `final_errors`. The advisor read the resulting diff and reran `test_method_close_error_precedes_later_teardown_timer_error`, which passed. Verified corrected source SHA is `f0bfb0cf966f36bb9e691ed6ae1af028197501539c93e0a5ccb085f44f8233a1`, mtime_ns `1797052072710778095`. Test source SHA is `b1e74e340300876bfdc63d6bc2a39b3b39c25e5fb772b03cc72660669e5802a2`, mtime_ns `1797052056265698206`.

## Verification and remaining gaps

- Core study checks passed 61 tests before the added ordering test. Thirteen focused timer, wrapped-group, partial-answer and deadline checks passed after the change. The added ordering test passed separately. The coordinator reported all 62 study tests passing.
- All 16 backend CPU tests passed with the existing backend environment and explicit root `PYTHONPATH`. Pure assay checks passed all 18 tests in the core environment. Disabling pytest's cache plugin produced its expected unknown `cache_dir` configuration warning.
- A scalar live assay completed 224 scopes, 640 questions and 928 events with one load and one close. It consumed 536,016 attempted input tokens, retained 19,673,480 artifact bytes and passed inspection. This used toy evidence and tokenizer fixtures, with prerequisite validation bypassed to isolate orchestration. It establishes no model quality or real resource result.
- The existing evidence index SHA was verified as `807ec9c09f8a3de30bb075d146a4d4ef0a512b68552bba230e4df0084e61dbd4`. All 18 role sizes and hashes matched. Inspected contents included 435 source tensors, 435 destination entries, 96 MLP probes, two layer probes, 24 state layers, seven calibration cases, 14 holdout cases and the successful integrated replay bundle. The calibration artifact names an older converter; the holdout and integrated replay name the current backend. The live strengthened reader admitted the retained bundle without loading a tokenizer or model.
- The coordinator's independently identified prerequisite binding, stored-integrity trust and publication timer leaf issues were excluded from this finding list. Their changing fixes were not comprehensively retested here.
- Review remained within 12 substantive inspection and experiment groups. No dependency audit, broad research, model or tokenizer execution, GPU work, learned-method review or exhaustive fault combination search was performed. Final orchestration tests and the worker's final commit remain outside this partial review. Canonical fixed token steps and the documented publisher/runtime measurement limitations were not treated as defects.
