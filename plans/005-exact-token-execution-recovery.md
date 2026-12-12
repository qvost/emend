# Plan 005: Recover exact token execution within the frozen assay budget

> Follow the gates in order. The coordinator owns integration, commits, pushes
> and `plans/README.md`. The backend owner is the only model environment and GPU
> operator. A failed gate stops its dependent execution while independent
> analysis can continue. This plan preserves the original failed attempt.
>
> Before implementation, run `git diff --stat 34fde6fbf8462e6eaeb9dbec6c442b0dcc3e7f38..HEAD -- src/emend/backend.py tests/test_backend.py examples/model_preflight.py`.
> Compare any changed implementation against the current-state excerpts below.
> Reconcile drift with the coordinator before editing.

## Status

- Priority is P1. Effort is M for the bounded prototype and L if integration
  needs substantial graph lifecycle work. These are planning estimates.
- Risk is HIGH because workspace reuse can corrupt private state or
  conceal failed token work.
- Category is performance and research execution recovery.
- Planned at `34fde6fbf8462e6eaeb9dbec6c442b0dcc3e7f38` on 12 December 2026.
- Depends on the complete-state and replay contracts in
  [architecture](../docs/architecture.md), [ownership](../docs/ownership.md),
  [Plan 004](004-frozen-assay.md) and the retained
  [original assay closeout](../docs/frozen-assay-v1.md).
- The [short synthetic pilot](../docs/token-graph-prototype.md) passed with all
  23 exact checks and clean process teardown. Its bound command and receipts are
  retained. Production implementation and the longer/source-bound checks remain
  in progress. Their exact commands require new source and resource bindings.
- The [execution investigation](../docs/execution-recovery.md) retains the
  deadline-limited long parity, separate profiler and failed efficient-policy
  diagnostic. The integrated boundary validation attempt also stopped at its
  fixed deadline with 33 of 40 pairs and 41 of 48 exact comparisons. Its
  scalar inspection and cleanup passed as failed evidence. Measured replay
  rates still supply no full-assay fit case. The bounded known-token queue
  completed its separate feasibility probe with 15 exact comparisons, ten full
  answers and clean closure. Its costs supply no improved resource case. No
  queue adoption or dependent model stage followed. Complete parity, a resource
  case and refreshed prerequisites remain required before the verified execution
  milestone.

## Why this work is next

The original assay reached its fixed deadline before calibration completed.
Its observed time is concentrated in model forwards. A bounded prototype can
test whether replaying the existing single-token kernels through a CUDA graph
removes enough host work while preserving exact numerical behavior. A successful
prototype enables a fresh source-bound attempt under the original limits.
It does not convert the retained partial attempt into a quality result.

## Current state and evidence

The original run used executable revision
`a3548656b6d0e6fe843ed737c1f07348439e703d`. It ended with exit 3 after
`1808.786822014` seconds. The primary error was `budget` at
`delete.replay.boundary`. The fixed boundary deadline was 1,800 seconds.
There were 31 complete calibration scopes, one failed scope and 24 skipped
calibration scopes. All 168 evaluation scopes remained unopened. All 32 opened
scopes closed with zero owned state and readout bytes, and the model process
exited. Command 4750 is historical and must not be resumed or duplicated.

The root artifacts are under `artifacts/frozen-assay-v1/`:

| Retained item | SHA-256 |
| --- | --- |
| `manifest.json` | `f45d321414c74b74d50a60b2acde335a9ead85c0070c44ca3c62bc023f8b03a1` |
| Prepared manifest identity | `5710059c8cb6373d1e55ff1bf3dcbd8a1f6fa6012f23aef0bbd8e72c69e99055` |
| `run-001/index.json` | `612388b54bf2b51880153ba5d5f737eb9726b3785508dc7cda45a63c7e8ea14c` |
| `run-001/report.json` | `bc7018a56d92937634042c8472ce12359450f528e31b10195838adea6e5068d0` |

The report retains 928 event rows, 86 complete answers, 554 skipped questions,
11,008 emitted IDs and text, and exactly 80,031 attempted and completed input
tokens. The observed answers were all incorrect under the frozen ASCII scorer.
Only 38 of 64 canonical calibration pairs completed. Even perfect answers on
the remaining 26 could not reach the 58-correct threshold. That arithmetic
predicts no passing completion of these particular observations. It does not
waive complete calibration, integrity, evaluator and teardown requirements or
make the failed attempt eligible for task version two.

Scalar sums over the 32 opened scopes give the following inclusive operation
times. The failed deletion remains charged.

| Operation | Attempts | Wall seconds | Consumed input tokens |
| --- | ---: | ---: | ---: |
| `setup.replay` | 32 | 744.448036486 | 33,746 |
| `delete.replay` | 35 | 742.318830923 | 33,620 |
| `ask.answer` | 86 | 311.691944728 | 12,665 |

Shared admission, loading and attestation total `5.444595830` seconds.
Question forks total `1.838662110` seconds. These measurements identify forward
execution as the useful first investigation. They do not measure GPU duration
or establish a speedup. The coordinator's ignored scalar extraction is
`.cache/coordinator/recovery-timings-v5.json`; the child reports are authoritative.

The exact prepared allowance is 150,985 input tokens for calibration and
430,079 for evaluation, 581,064 total. It counts the maximum emitted token
even though the final emitted token is not fed back. With every answer reaching
its 128-token bound, the corresponding consumed maxima are 150,825 and
580,424 for calibration and the full assay. Applying the observed aggregate
rate to the conservative allowances gives about 3,393 and 13,058 seconds.
Those are planning estimates, not measured completion times. Optimizing only
source prefill is insufficient to justify full-run fit. The old mean answer
time multiplied by 640 questions is about 2,320 seconds by itself.

The current code has these relevant contracts:

- `src/emend/backend.py:295` creates independent scopes on one shared model.
  Its default is `token_step=True`.
- `src/emend/backend.py:333` creates a token tensor and calls the existing
  frozen model under `torch.no_grad()`. It requires the same private `Cache`
  object, `[1,1,32000]` logits and finite logits.
- `src/emend/backend.py:769` advances each input token separately through
  `_run_forward`. `_run_forward` charges attempted and completed tokens,
  preserves forward and accounting failures, and normalizes `_seen_tokens`.
- `src/emend/backend.py:725` answers only on scratch state. It retains emitted
  IDs before a later failure. Greedy argmax, EOS 2 and the generation bound
  determine stopping.
- `src/emend/assay.py:2198` loads one model, attests once and passes it through
  calibration and conditional evaluation. Its timer begins before startup.
- `src/emend/assay.py:2905` checks that every child references the parent's
  shared attestation. Reusing children from separate model lifetimes does not
  satisfy that evidence contract.
- `tests/test_backend.py:98` tests complete parent and question-branch
  independence. Its `StorageWeights` double is the existing pattern for CPU
  allocation, ownership and failure tests. It establishes no CUDA result.

The nonempty state has 24 FP32 recurrent tensors shaped `[1,4,256,256]` and
72 BF16 convolution tensors shaped `[1,1024,4]`. All 96 tensors and every
layer cursor are persistent state. A full payload is 25,755,648 bytes.
Readout logits are separate owned storage. The original and accepted states
must survive question, failed candidate and workspace reuse unchanged.

## Decision and scope

Investigate an exact CUDA graph of the initialized, single-token forward.
The first empty-cache token remains eager. The graph must use the same pinned
FLA kernels, precision and arithmetic as `fixed-token-step-v1`.

The candidate uses one private workspace and graph pool per scope, with an
exclusive lease for a replay or complete answer operation. Import the 96 fields
before that operation and export them into the owning allocation afterward. Recurrent
outputs need copying back into stable graph inputs. Convolution buffers may
mutate in place only if the prototype confirms their exact installed behavior.
Clone the static readout before another lease can overwrite it. Advance the
cache-wide and 24 layer cursors explicitly and check the retained-token count.
Restore workspace state after warm-up and capture because both execute work.

Keep per-token finite-logit validation and the existing state-validation
boundaries. The prototype may aggregate device checks before one host decision
only if it preserves their failure and token-accounting semantics. It must not
claim exact completion of an unknown number of forwards after an error.
Graph preparation, copies, temporary readouts, validation, failure cleanup and
workspace all count toward time and memory.
Warm-up and capture also consume model inputs. Record their attempted and
completed preparation tokens separately from logical continuation tokens, and
include them in the unchanged assay-wide 1,024,000-token allowance. Restoring
cursors must not erase this work. If preparation fails, preserve its partial
coverage rather than claiming an exact completed count.

The bounded implementation scope, after prototype review, is:

- `src/emend/backend.py` for the private execution path and lifecycle.
- `tests/test_backend.py` for focused ownership, accounting and failure cases.
- `src/emend/study.py`, `src/emend/assay.py`, `tests/test_study.py` and
  `tests/test_assay.py` only for the separately reviewed
  [preparation accounting persistence](reviews/token-graph-accounting-v5.md).
  Preserve the existing aggregate cap and validate graph ownership on close.
- `examples/model_preflight.py` only if the existing numerical gate needs to
  expose exact eager/graph comparisons. Record a concrete diff before using
  this exception. A separate prototype stays in a coordinator-approved ignored
  artifact directory until its reviewed path is specified here.
- This plan and coordinator-owned execution documentation for reviewed command
  and evidence updates. The coordinator maintains the index.

No new public API, backend registry, descriptor, correction injector, trainer,
generic resumable runner or alternate task belongs in this implementation.
The accounting exception above does not permit changes to task construction,
scoring, fixture splits, thresholds, resource constants, configuration,
dependency locks or the pinned kernel package. An unexpected need to change
these requires a separate concrete review of the proposed change.

BLANK searches for recurrent inference execution and CUDA graph replay found
no matching backend block. Joint discovery returned a Convex action component,
which does not implement this Python tensor-state contract. No dependency or
component installation follows from that result. Existing inspected model and
CUDA sources remain the relevant implementation references. Resolve Context7
before any new external library documentation lookup.

## Commands and unresolved execution details

Run commands from `/home/qvost/Projects/emend`. Use the already installed model
environment. Do not install packages or download a model as part of recovery.
The backend owner controls that interpreter and the GPU.

| Purpose | Established command or required receipt | Expected result |
| --- | --- | --- |
| Inspect drift | `git diff --stat 34fde6fbf8462e6eaeb9dbec6c442b0dcc3e7f38..HEAD -- src/emend/backend.py tests/test_backend.py examples/model_preflight.py` | Every implementation change is reviewed before use |
| Read original evidence without model imports | `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src .venv/bin/python examples/frozen_assay.py inspect --report artifacts/frozen-assay-v1/run-001/index.json` | Exit 0 and retained status `failed` |
| Existing focused backend checks | `uv run --locked --extra model pytest tests/test_backend.py` | All focused CPU tests pass in the existing environment |
| Existing lint and format checks | `uv run --locked ruff check src/emend/backend.py tests/test_backend.py examples/model_preflight.py` and `uv run --locked ruff format --check src/emend/backend.py tests/test_backend.py examples/model_preflight.py` | Both exit 0 |
| Existing strict model typing | `uv run --locked --extra model mypy src src/emend/backend.py tests/test_backend.py examples/model_preflight.py examples/replay_smoke.py` | Exit 0 |
| Whitespace | `git diff --check` | Exit 0 |
| Exact prototype | Completed once. See the [pilot evidence](../docs/token-graph-prototype.md) for the exact array, environment binding and hashes. | Both processes exited 0; 23 exact checks and 30 timing rows retained; longer and failure checks remain pending |
| Refreshed preflight and replay | Use `examples/model_preflight.py` and `examples/replay_smoke.py` with the existing local snapshot and new output paths. Exact arrays and environment are unresolved until the execution path is reviewed. | Source-bound prerequisite reports pass unchanged numerical bounds and cleanup checks |
| Fresh assay prepare, inspect, run, inspect | Existing `examples/frozen_assay.py` subcommands. Exact evidence index, fresh destination and source guard are unresolved until prerequisites pass. | Stage receipts and preserved final report for exit 0, 2 or 3 |

The `uv` command forms come from `docs/execution.md`. They are verification
instructions, not new results from this planning pass. If a command would
resolve or install an environment, use the backend owner's verified existing
interpreter instead and retain the exact replacement command. Do not run an
unresolved row, infer arguments or reuse an old prerequisite index after the
backend source hash changes.

## Execution gates

### 1. Bind the bounded prototype before running it

The backend owner supplies its prototype path, full argument array, environment
and frozen host/device/time/artifact limits. Use only existing local weights,
token fixtures and packages. The coordinator confirms exclusive GPU ownership,
checks the path's source bytes and records the decision. No assay questions or
outcomes select the prototype fixtures or graph implementation.

The first prototype has a 240-second elapsed limit from pre-load admission,
one model load and no retries. It compares eager and graph execution at lengths
1, 3, 4, 5, 63, 64 and 65 using the two existing synthetic probe streams.
Include zero-to-nonempty initialization, repeated workspace leases, restored
continuation and independent interleaved scopes. Both candidates consume
identical token IDs. Record partial evidence if the limit prevents completion.

Before admitting a fresh assay, the integrated backend also needs a declared
longer stream representative of its 577-to-1,673-token source lengths and full
128-token decoding. Use declared synthetic inputs for execution checks. These
later checks need a separate concrete bounded command and cannot be inferred
from the first short prototype.

Verify with the exact prototype command, once supplied. Require bitwise equality
for all 96 field values, complete layout, every cursor and full readout logits.
Retain exact fingerprints and any mismatch. Matching argmax alone is
insufficient. An unmeasured or approximate graph does not pass this gate.

### 2. Prove ownership, failures and resource accounting

Hold original and two branches concurrently. Require all 288 field storages to
be pairwise disjoint and preserve the original fingerprint after each branch,
another scope and every workspace reuse. Mutate one branch and prove isolation.
Verify empty and repeated deletion semantics through the existing study path.
Use a cloned readout that remains unchanged after the next graph lease.

Exercise exceptions during capture, import, execution, export and release.
Preserve primary errors, ordered cleanup failures and partial emitted IDs.
Reject foreign/released handles and overlapping workspace leases. A failed
operation must not leave a later operation using stale or partly imported state.
Never recover from OOM, device/synchronization failure or uncertain ownership by
starting another GPU process, resetting the device or silently using eager mode.

Count all persistent graph inputs/outputs, private workspaces,
compilation allocations, copies and allocator reserves. Report preparation and
steady-state windows separately. Release each workspace and graph pool on scope
close. Closed scope state/readout ledgers and workspace ownership must be zero.
Shared-model teardown must release all remaining model references.

Verify with the supplied prototype command and focused backend CPU tests.
Expect exact comparisons, valid ledgers and no unsafe cleanup result. Any
failing exactness, ownership, accounting or limit check stops graph integration.

### 3. Establish a measured resource decision

Measure representative replay and full answer operations with synchronized wall
time. Include import/export and validation in operation costs. Record cold
preparation, capture, compilation and teardown separately. Alternate eager and
graph diagnostic order. Keep every attempt and avoid a best-of-run summary.

Use the sealed token and operation counts to estimate calibration and full-assay
time, with explicit allowance for startup, capture, scoring, publication and
teardown. The unchanged deadline includes these costs in their actual windows.
Fit of a tiny warm stream alone does not establish assay fit. State exactly
which input lengths and answer bounds were measured and which are extrapolated.
The coordinator decides whether the measured headroom justifies a fresh attempt.

Verify by reading the retained prototype report with standard-library scalar
code and comparing every reported total with its component rows. The exact
reader command is unresolved until the report schema exists. Do not invent a
speedup or graph success field before this evidence is available.

### 4. Integrate only the exact private execution path

After gates 1 through 3 pass, the coordinator reviews the complete diff. Keep
allocation and release inside the existing backend/runtime ownership model.
Keep the efficient whole/segmented diagnostic policies distinct. No arithmetic
change may retain the identity `fixed-token-step-v1` without exact proof.
The execution attestation must disclose the actual graph policy and source
identity, even when its numerical reference remains exact token steps.

Run the focused CPU tests, Ruff, format, strict typing and whitespace commands
above. Compare the original report hashes again. Then refresh the numerical and
replay prerequisite bundle against the integrated source. Re-run all established
canonical continuation and branch checks under unchanged bounds. Retain prior
reports and a new prerequisite index rather than replacing old evidence.

Verify through the supplied source-bound preflight and replay command receipts.
Require the current backend hash, exact canonical continuation, independent
storage and zero closed ownership. A previous backend hash cannot admit the
new assay. The coordinator integrates and pushes this verified execution
milestone before authorizing the new assay sequence.

### 5. Run one fresh version-one attempt under the unchanged protocol

Prepare a fresh manifest using task version one and seed zero. Its execution
binding will differ because the backend changed. Independently compare its
semantic content with the retained original. Require the same 32 fixtures,
8/24 split, records, nonce assignments, sealed token IDs and boundaries,
queries, references, seven schedules, operation counts, interpreter, ASCII
scoring, thresholds and bounds. Only declared execution/evidence provenance and
fresh output paths may differ. Persist that comparison before model execution.

Use one weights object for the complete attempted assay. Keep the original
2,723,803,136-byte host ceiling, 4,652,050,022-byte device ceiling, 64 MiB artifact
cap including prerequisites, 1,024,000 input-token cap and 1,800-second boundary
deadline. Recheck admission reserves from current host/device observations.
Charge cold capture or graph preparation where it actually occurs. Do not hide
it in an earlier process to make the attempt fit.

Run all 56 calibration scopes before deciding. The canonical sample remains
64 unique pairs, with at least 58 correct overall, at least 12 of 16 in every
topology group and at least 75 percent in the nonempty answer-changing slice.
All calibration schedules, scores, integrity and teardown checks must succeed.
Persist the calibration decision before any of the 168 evaluation scopes open.
Evaluation requires at least 173 of 192 correct, 36 of 48 in every group and
the same answer-changing rule. Preserve skipped rows after any stop.

The exact four-command sequence and source freeze must be reviewed before the
new model invocation. Freeze executable/configuration/lock/test bytes through
the run and final inspection. Inspect the final report for every run exit,
then collect model teardown before releasing that freeze.

Verify from the four stage receipts, source guard, manifest comparison and final
scalar inspection. Exit 0 is a complete passed task gate. Exit 2 is a valid
negative only when the strict reader recomputes a quality-only failure.
Exit 3 is operational/evidence failure and opens no quality-dependent gate.
Inspection exit 0 means the report is internally consistent, not that it passed.

### 6. Continue only the scientifically eligible work

A valid quality-only version-one calibration negative, with evaluation
unopened, permits the single predeclared version-two simplification in Plan 004.
Use its prior-report check, new manifest, separate attempt costs and unchanged
semantic records/splits/topology/limits/scoring/thresholds. Do not use the original
resource-failed report as that prior. No other prompt revision is available.
A negative evaluation ends this task's progression.

A complete usable task gate makes a separate representation plan eligible.
Before that gate, permitted work is this execution recovery, retained-evidence
inspection and concrete capacity planning. Do not add unused production
descriptors, injection methods, adapter abstractions or training code.

The later capacity plan should name these executable stages:

1. Use the exact accepted 32 sealed contexts and their 8/24 semantic split.
   Do not follow the earlier research note's suggestion to shorten them to
   512 tokens or eight records. Such fixtures may be separate plumbing probes,
   never replacements for the accepted assay.
2. Materialize a complete exact teacher state control and a complete teacher
   delta control in fresh storage. Derive the cursor from retained IDs. Check
   all 96 fields, numerical roundoff, continuation and branch isolation before
   blaming a representation for an injection failure.
3. Stream one teacher target at a time. On CPU, compute exact terminal SVD for
   the 96 recurrent head matrices at ranks 1, 2, 4 and 8, with exact dense
   convolution deltas. Measure field error, greedy agreement, task correctness
   and answer KL. Recurrent-only and convolution-only variants remain incomplete
   diagnostic treatments. Exact SVD optimizes Frobenius error and is not a proof
   that every rank-constrained repair must have the same answer quality.
4. Compare the union delta with the sum of exact singleton deltas, including
   behavior as well as interaction norms. A shared fixed-basis capacity test
   needs a separately designated training prefix. Never fit its bases from the
   eight calibration or 24 evaluation teachers.
5. Only a passing output-capacity gate permits descriptor and gradient plumbing.
   Verify finite nonzero gradients into both recurrent and convolution
   corrections through the pinned chunk path with frozen model parameters.
   Then use the bounded eight-training-context, four-mask, 200-update plumbing
   proposal before the separate learned comparison.

Each later stage needs its own resource limits, command, retained failure path
and acceptance rule before model execution. A small synthetic CPU projection
test would verify arithmetic only. It would establish no task, capacity,
descriptor, gradient or learned result.

## Why partial-scope resume is not the selected recovery

Completed scopes can be immutable scientific observations. Reusing them in a
new cumulative protocol can be valid only with the identical execution identity,
exact semantic inputs and a predeclared rule that selects all eligible completed
scopes without reference to outcomes. That protocol must retain failed work,
all startup/capture/load/close costs, separate process lifetimes, combined budgets,
canonical comparisons and a persisted complete calibration decision before
evaluation. It must replay the failed scope from its original input, not use an
unverified partially mutated cache. Cross-process equivalence needs evidence.

The current format instead requires one weights object, one shared attestation
and a single elapsed budget. A new process cannot truthfully inherit those
facts. A graph implementation also changes the source-bound execution identity.
Copying old child reports into a successful new index would therefore misstate
both evidence and costs. A fresh 1,800 seconds for only the remaining scopes
would silently extend the original attempt. Building that separate resume
protocol is higher-risk work and does not solve the measured slow forward path.
It is deferred. The original failed report remains unchanged.

## Done criteria

- The prototype command, controlled environment, limits, source hashes and
  output paths are recorded before model execution.
- Exact eager/graph complete-field, cursor and readout comparisons pass on the
  declared fixtures. Branch and repeated-workspace checks pass.
- Failure, partial-output, token-accounting and model/scope cleanup evidence
  passes. Every graph allocation is accounted for.
- Focused backend checks, lint, format, strict typing and whitespace checks pass.
- The refreshed prerequisite index binds integrated source and passes the
  existing numerical and replay gates.
- The new manifest comparison preserves every semantic v1 field and fixed
  limit. Old manifest/index/report hashes still match this plan.
- The fresh assay retains all rows and costs, completes final inspection and
  model teardown, and receives the exact supported status.
- The coordinator records which next gate that status permits. No partial
  failure is relabeled and no unsupported model-quality or speed claim appears.

## Stop conditions

Stop dependent execution and report the retained evidence if exact graph parity
fails, the workspace can alias accepted state, token completion becomes
unjustifiably exact after a failure, or a required allocation is unaccounted for.
Also stop for OOM, device/synchronization failure, uncertain cleanup, failed
source attestation or failed resource admission. Keep all available rows and
costs. Do not repeat a model command after failure without a new coordinator
decision tied to a concrete repaired cause.

Do not resolve inadequate runtime by increasing 1,800 seconds, shortening
sources or answers, reducing contexts or schedules, changing the scorer,
selecting replay-correct cases, opening evaluation early, switching models,
silently using CPU, quantizing, installing another CUDA stack or using paid
compute. If the exact candidate cannot fit, retain the resource finding and
review a different execution mechanism within the same scientific constraints.

## Maintenance and claim limits

Graph capture can depend on installed kernels, device, precision, shapes,
storage addresses and execution policy. Any relevant change invalidates its
source-bound evidence. Future learned-cost claims still require calibration-tuned
efficient full/checkpoint replay under a justified quality and numerical policy,
with complete workload and preparation costs. Faster execution of this frozen
correctness assay alone supports no learned-repair speedup claim.
