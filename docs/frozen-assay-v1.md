# Frozen assay v1 resource closeout

The original seed-zero assay on 12 December 2026 ended with an operational
resource failure. Its 1,800-second deadline expired during replay of a deletion,
before calibration completed. Task quality remains unresolved. This attempt
permits neither the declared version-two simplification nor representation or
learned repair experiments.

## Execution and source binding

The assay used [Plan 004](../plans/004-frozen-assay.md), the actual pinned
tokenizer, one shared model lifetime and the existing converted CUDA backend.
The executable revision was
`a3548656b6d0e6fe843ed737c1f07348439e703d`. Source, tests, configuration and
lockfile bytes stayed frozen through the final original CLI inspection.
The subsequent root revision `4f428c08c833986a9153677bbfa3f717ea9e2b46`
contained declared documentation changes only.

The run began at `2026-12-12T05:36:25.587623Z` and ended at
`2026-12-12T06:06:34.374562Z`. The wrapper measured
`1808.786822014` elapsed seconds and collected exit code 3. The primary error
was kind `budget`, type `_Failure`, message `assay elapsed deadline exceeded`,
at `delete.replay.boundary`. The deadline runs at operation boundaries and
cannot preempt a kernel. Its fixed limit did not change.

Preparation and manifest inspection exited zero. The final report inspection
also exited zero using the original frozen CLI. An inspection exit of zero
means the retained failed report is consistent, not that the assay passed.
There was one model invocation, with no retry or version-two execution.

## Retained results

The prepared manifest scheduled 32 contexts, with 8 calibration and 24
evaluation contexts. It contains 224 treatment scopes and 928 events, including
640 questions and 288 deletions. Source lengths range from 577 to 1,673 tokens.

| Retained item | Outcome |
| --- | --- |
| Calibration scopes | 31 complete, 1 failed and 24 skipped of 56 scheduled |
| Evaluation scopes | All 168 unopened and skipped |
| Questions | 86 complete answers and 554 skipped of 640 scheduled |
| Unique canonical calibration pairs | 38 complete and 26 skipped of 64 scheduled |
| Deletions | One failed deletion, with every scheduled event row retained |
| Output | 11,008 emitted IDs and their decoded text retained; no partial answer |
| Input accounting | 80,031 attempted and completed input tokens, exact |

The 86 observed answers scored zero correct under decoded ASCII task scoring.
All reached the 128-token generation bound. These are partial descriptive
observations. They do not constitute a valid quality-only negative or establish
model task inability. Evaluation has no decision file and no task result.

The 38 completed canonical pairs include 10 questions on unedited text
across five contexts and 28 after deletion. All 10 baseline answers were
wrong, so these results cannot attribute the misses to deletion. In 16
scheduled pairs, deletion changed the expected answer. The model missed
all 13 it answered. Even if it had answered the remaining three correctly,
it could have scored at most 3 of 16 against the required 12 of 16. This
calculation uses the retained scores and leaves the incomplete run's
resource failure unchanged.

The calibration decision includes incomplete coverage and non-quality
violations. Aggregate integrity messages mention order or repeat outputs and
union revisions because required comparisons include skipped scopes. All 48
available completed order or repeat comparisons agree exactly. All 12
completed union and alternate-order scopes have the expected target revision.
The incomplete aggregate messages do not demonstrate a mismatch between
completed outputs or revisions.

The report's `cleanup_errors` field retains 387 secondary deadline errors.
There are 193 at `scoring-after-scope-close.before`, 193 at
`scoring-after-scope-close.boundary` and one at `assay.boundary`. These errors
arose after the primary deadline. Actual scope teardown attempts and shared
closure succeeded.

## Resources and teardown

All 32 opened scopes report `teardown_complete=true` and zero `live_states`,
`live_state_bytes` and `live_readout_bytes`. All 154 retained child teardown
attempts succeeded without cleanup errors. Shared admission, load, attestation
and close also succeeded.

| Resource | Retained measurement | Fixed ceiling |
| --- | --- | --- |
| Host process lifetime high water mark | 1,832,034,304 bytes | 2,723,803,136 bytes |
| Maximum measured child or shared CUDA allocated peak | 1,035,064,320 bytes | 4,652,050,022 bytes |
| Maximum measured child or shared CUDA reserved peak | 1,130,364,928 bytes | 4,652,050,022 bytes |
| Consumed input tokens | 80,031 | 1,024,000 |
| Run, prerequisite artifacts and prerequisite index | 12,567,061 bytes | 67,108,864 bytes |

Counting the original prepared manifest as well gives 13,677,025 retained
bytes. Shared teardown separately records allocator residuals of 9,437,184
allocated and 1,130,364,928 reserved bytes. Those allocator values are distinct
from zero live owned state. The backend owner collected the exited process,
then observed an empty successful `nvidia-smi` compute-app query and no matching
assay run process in `/proc`. Process exit released the CUDA context.

CUDA figures are the largest retained scope or shared observations.
A continuous assay peak, GPU durations and isolated host peaks remain
unmeasured. The observed resources support no throughput or speedup claim.

## Commands and evidence

The historical commands below ran from `/home/qvost/Projects/emend` in the
existing model environment. Exact argument arrays, controlled environment,
timestamps, exit codes and log hashes remain in the four stage receipts.
This closeout used scalar inspection and CPU checks only.

```sh
emend_root=/home/qvost/Projects/emend
emend_backend=/home/qvost/.t3/worktrees/emend/emend-pinned-backend
emend_python="$emend_backend/.venv/bin/python"
emend_snapshot="$emend_root/.cache/huggingface/hub/models--linear-moe-hub--Gated-Deltanet-340M/snapshots/c83bdada453cde56932f37be71338df22ca29b7d"

export PYTHONPATH="$emend_root/src"
export FLA_CONV_BACKEND=triton FLA_USE_TMA=0 HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1
export MAX_JOBS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false TRANSFORMERS_OFFLINE=1 TRITON_NUM_THREADS=1
export HF_HOME="$emend_root/.cache/huggingface" TMPDIR="$emend_root/.cache/tmp"
export TORCHINDUCTOR_CACHE_DIR="$emend_root/.cache/torch"
export TRITON_CACHE_DIR="$emend_root/.cache/triton" UV_CACHE_DIR="$emend_root/.cache/uv"

"$emend_python" "$emend_root/examples/frozen_assay.py" prepare \
  --snapshot "$emend_snapshot" \
  --evidence "$emend_backend/artifacts/backend/assay-execution-evidence-refresh-d3cb1cc/index.json" \
  --output "$emend_root/artifacts/frozen-assay-v1" --seed 0 --task-version 1
"$emend_python" "$emend_root/examples/frozen_assay.py" inspect \
  --manifest "$emend_root/artifacts/frozen-assay-v1/manifest.json"
"$emend_python" "$emend_root/examples/frozen_assay.py" run \
  --manifest "$emend_root/artifacts/frozen-assay-v1/manifest.json" \
  --output "$emend_root/artifacts/frozen-assay-v1/run-001"
"$emend_python" "$emend_root/examples/frozen_assay.py" inspect \
  --report "$emend_root/artifacts/frozen-assay-v1/run-001/index.json"
```

Stage exits were respectively 0, 0, 3 and 0. The receipts directory is
`/home/qvost/.t3/worktrees/emend/emend-pinned-backend/artifacts/backend/frozen-assay-v1-execution-a3548656/`.
Its files are `prepare-receipt.json`, `inspect-manifest-receipt.json`,
`run-receipt.json`, `inspect-report-receipt.json` and `closeout.json`.
The source guard allowed declared documentation changes while preserving the
original run wrapper. Its earlier clean-tree refusal is retained as an
admission observation and involved no model invocation.

All report paths below are relative to `artifacts/frozen-assay-v1/` in the
root checkout. Generated evidence remains ignored rather than committed.

| File or identity | SHA-256 |
| --- | --- |
| `manifest.json` | `f45d321414c74b74d50a60b2acde335a9ead85c0070c44ca3c62bc023f8b03a1` |
| Prepared manifest identity | `5710059c8cb6373d1e55ff1bf3dcbd8a1f6fa6012f23aef0bbd8e72c69e99055` |
| `run-001/index.json` | `612388b54bf2b51880153ba5d5f737eb9726b3785508dc7cda45a63c7e8ea14c` |
| `run-001/report.json` | `bc7018a56d92937634042c8472ce12359450f528e31b10195838adea6e5068d0` |
| `run-001/calibration-decision.json` | `d90c293a7ac323f1037d34e492bdf9449222e32b4959823e31587ee75c73acc2` |
| `run-001/execution.json` | `6d79cfd32bb402032dce52ea3100435fe170558a54523b4f3eb0aaf7a45b166c` |
| Backend `closeout.json` | `229c8dbfb71091c27b59c5d3020415d247f967ce174238a362f0ce94b4ff57cf` |
| Backend `run-receipt.json` | `10f8226d52f96aaedd89a68a9ce20eacd17d23fb7fc85fcfc42d85103734fac2` |
| Backend `inspect-report-receipt.json` | `67e318d23f2886282e54ea238381e31218e8674f79f8e3f27afaf59a87a15f4f` |

Coordinator v5 verified these receipt hashes and all 52 retained prior files.
The scalar reader recomputed report integrity and gate decisions. The
coordinator checked decoded ASCII score arithmetic, cost coverage and closed
ledgers without model or tokenizer imports. It used retained decoded text
rather than decoding the IDs again.
An independent reviewer checked the classification and available comparisons.

## Reader fix and remaining gates

After execution, original inspection and model teardown completed, the
coordinator integrated the reviewed status fix as `5023e88`. The
[review and verification record](../plans/reviews/assay-v4.md) describes the
synthetic integrity-to-negative rewrite that motivated it. The fix shares the
exact quality-only predicate between execution, inspection and simplification.
It changes no backend, task policy, numerical bound or resource ceiling.

All 59 assay CPU tests, focused Ruff and format checks, and strict typing of the
assay, its tests and CLI passed. The tightened reader accepted the actual
failed report unchanged, rejected the retained synthetic status rewrite and
refused version two for the real deadline failure. No model runtime or
tokenizer import occurred during those inspections.

The [bounded backend and replay gates](execution.md) remain supported by their
source-bound evidence. Frozen task ability, oracle correction capacity,
injection and gradient checks, descriptor capture and learned comparisons
remain unresolved. Whole and segmented task-fidelity diagnostics, independent
replay comparison, state error and KL evidence were not collected here.

Further model work requires a separately reviewed execution and resource
decision. A completed quality-only first calibration would be required for the
predeclared simplification. Representation work requires a usable task gate.
Any later learned-cost claim must compare with tuned efficient replay under a
justified quality and numerical policy and count the complete workload.
The retained deadline failure supports none of those claims.
