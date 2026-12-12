# Plan 002: Execute and report a replay-only study

Planned at commit `dd64825` on 12 December 2026. Priority P1. Effort M for orchestration and deterministic tests. Risk MED because acceptance, cleanup and measurement must agree. Real model integration is a separate conditional gate with unestimated compatibility work.

The executor owns only `src/emend/study.py`, `src/emend/methods.py` and `tests/test_study.py`. The coordinator maintains `plans/README.md`, package exports and milestone integration. Follow the accepted policies below. No selection questions or Plannotator approval are required. A missing dependency is a reported dependency, not permission to implement it here.

## Outcome and acceptance

Implement one serial, batch-one replay runner whose results identify every scheduled event, actual accepted revision, attempted operation, failure, skipped event and cleanup outcome. A failed treatment retains useful evidence without being counted complete. Original token semantics and all state storage remain owned by the accepted modules.

Finish the deterministic orchestration milestone without waiting for model compatibility. Call a real replay study verified only after the independent backend gate passes and a real run records answers, costs and teardown. No runtime, installed project checks, weights load or measurement is verified at plan-writing time.

## Current state and fixed design

`README.md:7` states that this checkout contains preparation artifacts and no runtime. `docs/architecture.md:52` assigns exact token/revision bookkeeping to `context.py`, method proposals to `methods.py`, storage to `backend.py` and study orchestration to `study.py`. Dependencies point toward context. Keep Python, sealed sources, cumulative deletions, the original anchor, complete state ownership, one frozen recurrent model and no public serving interface.

Relevant declarations, copied from `sketch/contracts.pyi:199` and `sketch/contracts.pyi:328`:

```python
def run_study(*, source: SealedSource, workload: Workload, plan: StudyPlan,
              methods: tuple[MethodPlan, ...]) -> StudyReport: ...

def delete(self, request: DeletionRequest) -> _EditAccepted | _MethodFailure:
    """Keep prior live, materialize separately, validate, then adopt or dispose.

    No-op keeps identical accepted storage without calling the adapter.
    Failed repair leaves prior usable; fallback creates another candidate.
    Successful adoption releases the superseded state unless it is original.
    Every proposal uses the unchanged original anchor, with measured costs.
    Cleanup failure after adoption preserves the new revision and stops the
    treatment. Report its actual accepted revision; never claim rollback.
    """
```

The fallback sentence describes later capability. The accepted first milestone disables fallback and retry. `docs/ownership.md:42` also requires stopping after uncertain disposal before adoption. `docs/ownership.md:48` requires every question to use an independently owned complete-state branch. `sketch/contracts.pyi:354` requires backend allocation registration before fallible work, including before a handle returns.

Use immutable dataclasses, precise types, integer token tuples and explicit failure kinds, as illustrated by `Revision` at `sketch/contracts.pyi:45` and `_MethodFailure` at `sketch/contracts.pyi:287`. No existing executable test is available as an exemplar. Use focused pytest tests once tooling lands. Stdlib `unittest.TestCase` is also compatible with that future runner. Do not copy every future sketch declaration into placeholders.

## Dependencies and scope

| Owner | Required contract | How to handle absence |
| --- | --- | --- |
| Source worker in `emend/exact-source` | Immutable context/event values, checked retained-ID resolution and admission that rejects stale, foreign and forged revisions | Report exact missing symbol/behavior. Do not edit context or duplicate its logic. |
| Source/tooling worker | Initial `__init__.py`, `py.typed`, minimal `pyproject.toml`, `uv.lock`, `.python-version`, pytest, Ruff and mypy commands | Use its locked commands when available. Do not install or invent passing checks. |
| Backend owner | One immutable frozen weights object, separate treatment allocation scopes, replay, complete validation, deep fork, answer, release, close, accounting and partial-allocation cleanup | A private structural seam permits deterministic orchestration tests. Real-model execution stays blocked. |
| Coordinator | Package exports, dependency integration, real fixture/output location, evidence review, commits and pushes | Import concrete modules during focused tests. Report required export changes. |

Out of scope are all other source/configuration files, the plans index, backend implementation or weight conversion, model downloads, environment setup, learned repair, descriptor capture, checkpoint tuning, full KL/state-scoring infrastructure, training, serving and additional model families. Reserve evaluator fields as explicitly unavailable when the narrow runner cannot produce those metrics. Do not claim zero error or perfect fidelity by comparing replay to itself.

Before implementation read each owned file fully if it now exists. Run these read-only drift checks:

```sh
git diff --stat dd64825..HEAD -- src/emend/study.py src/emend/methods.py tests/test_study.py
git status --short
```

Expected at initial dispatch is no existing competing implementation in these paths. Context/tooling additions are expected dependency changes. If an owned file has a competing implementation, compare its whole contents with this plan and report the conflict before overwriting it.

Use the coordinator-assigned isolated checkout. Keep one coherent replay commit after focused checks if the coordinator dispatch authorizes it. Do not push, merge or change branches on the coordinator's behalf. The advisor that wrote this plan makes no git changes.

## Concrete policy and result contract

Implement fixed versioned policies, not a configurable policy engine. Persist their exact canonical contents and digests in the resolved manifest. Use `initial-read-through-final-answer-v1` for the measurement rules below. Resolve `StudyPlan.failure_policy`, `fallback_policy` and `measurement_policy` against those contents before model operations. Reject unknown values explicitly.

- `abort-treatment-v1` stops the treatment at its first failure. Every remaining event gets a skipped row naming the blocking event, setup failure or teardown failure. Even a potentially independent later question is skipped under this public policy.
- `no-fallback-v1` makes one attempt and never retries or invokes replay again as recovery. A `FullReplay` edit is its primary method, not fallback.
- Failed validation or a contained proposal/query error may permit the next independent treatment only after successful teardown and confirmed zero live treatment allocations. OOM, device/synchronization failure or uncertain cleanup stops the entire study. Remaining treatments get explicit unattempted/skipped results. Never reset CUDA or switch devices automatically.
- Unknown method plans fail before loading weights. Implement `FullReplay` only. Reject `LearnedJoint` if supplied instead of silently treating it as replay.

Keep `run_study`'s public signature above. Implement its required study configuration/report values in `study.py` and `FullReplay` in `methods.py`. Put private immutable result records and their versioned serialization in `study.py`. Raw state handles never appear in results, adapters or public APIs. `StudyReport.artifacts` points to a bounded artifact index containing at least:

| Record | Required fields |
| --- | --- |
| Study | Schema version, resolved manifest/digest, source/workload identities, policies, ordered treatment IDs, complete/failed/skipped counts and overall status |
| Treatment | Stable instance ID even for duplicate method types, setup status, final actual revision or null before successful setup, workload completion, teardown completion, events, attempts, primary error, ordered cleanup errors and costs |
| Event | Schedule index, kind, requested prior/target or query revision, accepted revision before/after, explicit `adopted` boolean for edits, path, outcome, attempts, error or skip reason |
| Attempt | Stage, ordinal, success/failure, measured or partial cost, measurement coverage, token consumption, primary error and cleanup errors |
| Answer | Event/query ID, revision, raw output IDs, stop reason, complete/partial/unavailable output status and task score or an explicit unscorable reason |
| Measurement | Window, units, collection method, complete/partial/unmeasured coverage and reason for every unavailable value |

Every scheduled event has exactly one row with an outcome such as `accepted`, `unchanged`, `answered`, `failed` or `skipped`. Preserve stage attempts within that row. A skipped row has no model attempt, unavailable measurements and its reason. Do not manufacture measured zero time. A failed edit may have `adopted=true` and its target as `accepted_after`. Failure kind alone never implies rollback.

A treatment is complete only if setup, every event and teardown succeed. Keep workload completion separate so successful answers survive a failed close. Preserve the original operational error and all cleanup errors. If cleanup is the first failure, it is the primary error. Setup failure retains setup attempts/cost, an actual revision only if a complete state was adopted, and skipped rows for all events.

Validate reference coverage before model work. A query ID must bind one immutable query definition, including tokens, generation bound and pinned decode/stop policy. References are keyed by revision and query ID, as in `sketch/contracts.pyi:138`. Conflicting or missing references fail preflight. Greedy decoding, pinned EOS, a finite generation bound and no sampling are the initial policy. Invalid/empty query tokens, booleans used as token integers and nonpositive generation bounds fail admission. A model answer differing from the interpreter is a scored incorrect answer, not an orchestration exception.

Report scheduled, answered, failed, skipped and unscorable question counts. Preserve all scheduled questions in completion-adjusted utility, and distinguish accuracy among observed answers. Evaluator failure invalidates its aggregate and remains unscorable. It must not remove the case or become a model error. Never give `EvaluationPlan`, answers, questions or teachers to the replay adapter.

Create the output only under the plan's designated generated-artifact directory. Refuse to overwrite another run. Resolve destination and policy validity before model work. Bound artifact output, avoid full state dumps, and record serialization/write failures as study failures. If writing fails, clean all runtime resources and raise a typed error carrying the in-memory partial report and original failure. Never return success without the promised artifacts. Retain bounded sanitized error type, stage and message, without environment values or credentials.

## State and transaction requirements

Load exactly one factual immutable weights object per study through the private backend construction path. The backend owner must attest that it is frozen and in the declared execution mode. Reuse that object across treatment scopes. Each treatment independently reads the factual source into its own original state. Never reuse another treatment's original, accepted, candidate, scratch, descriptors or mutable model cache.

Keep the structural state-operation seam limited to `replay(tokens)`, `validate(state, retained_tokens=...)`, `fork(state)`, `answer(scratch, query)`, `release(state)` and `close()`, matching the concrete backend dependency. Backend-owned accounting must expose completed/partial work and live allocation evidence even after an operation raises. Agree that small dependency contract with its owner rather than inventing a generic backend package. Shared-weight setup failure retains startup cost/errors, cleans partially initialized shared resources and skips all treatments. Shared weights close only after every treatment scope, with closure failures recorded separately.

Within one treatment, `original is accepted` immediately after setup, without a second state allocation. Keep the original anchor until shutdown. The private adapter returns only `_ReplayProposal(target)`, has `observation_policy=None`, and idempotent close owns no runtime state. Its inputs contain no backend, allocation controls, teacher or query data.

For each deletion:

1. Under measurement, invoke the checked source admission operation. Check the complete prior against the runtime's actual revision and validate the canonical target and requested set. Resolve retained original IDs through context. Never reconstruct text or reimplement canonical revision hashing.
2. If the target equals the prior, return `unchanged` with identical state storage. Charge admission and bookkeeping. Do not call proposal, replay, injection, fork, replacement or release for this event.
3. Otherwise retain original and prior while requesting replay and materializing an independent candidate. Track the attempt before entering fallible backend work. Validate all complete state fields, cursor and retained length through the backend.
4. On failure before adoption, attempt candidate/partial-allocation cleanup and retain the prior revision and state. No fallback. Disposal failure stops the study under the policy above.
5. On success, update accepted state and revision together. Then release the superseded accepted state unless it is the original anchor. Failure of that release records `adopted=true`, the target as actual accepted revision and a failed treatment. Never claim rollback or execute another event.

For each query, check its expected revision and resource bounds, deep-fork accepted state, consume query and answer only in scratch, and release scratch in a finally path. A failure before `fork` returns is still covered by the backend allocation scope. A failed answer preserves accepted state but stops this public treatment. Test later independent querying of the preserved parent separately through a controlled private-runtime fixture with successful cleanup. Do not weaken the public fail-stop policy to make that test possible.

Open a backend allocation scope before any state construction that can fail. Register runtime resources as they become owned. Setup errors close initialized adapter resources and partial backend allocations even if no snapshot handle returned. Shutdown drops temporary borrows/proposals, attempts adapter close, and always attempts all backend releases/close despite earlier errors. Alias original/accepted is released once. Repeated close is safe. After closure only close is allowed. Backend ownership checks reject foreign or released handles.

## Cost and resource requirements

The workload window begins immediately before original factual reading and ends after the final answer and scratch release, or after the failure/disposal that terminates the attempted workload. Include admission, proposal, replay, complete validation, superseded-state release, state copies, transfers, question prefill, decode and failed attempts. A no-edit workload still charges its factual read and questions. A query-free workload ends after its final event. An empty event schedule ends after the factual read.

Record startup/loading/compilation, warmup, final teardown, evaluator/scoring and artifact publication separately. Also report workload plus teardown. No failed stage or cleanup disappears because it falls outside the workload window. Aggregate nonoverlapping phase rows. Parent workload timers are alternative totals, never additional summands. Keep wall and process CPU nanoseconds distinct. An unmeasured GPU duration is null, never zero. A failed synchronization makes dependent device values partial or unknown and blocks later treatments.

Use the backend owner's declared measurement hooks. Real accelerator timing must synchronize before/after the window and join all contributing work. The deterministic test double may supply a monotonic fake clock to check aggregation. Its durations are synthetic test inputs, never runtime evidence. Cold and warm runs have separate manifests/results. Do not warm a path inside the reported warm workload or compare asynchronous launch time to synchronized execution.

Separate the per-branch context bound from total model work. Pin `max_branch_consumed_tokens=2048` in the resolved execution policy, including retained source, query and conservative generation allowance. The existing `ResourceLimits.max_total_consumed_tokens` is an aggregate treatment-work budget across this study's factual reads, every replay attempt and question/decode work. For the no-retry replay schedule, derive a conservative required upper bound as the sum across treatments of source length, each non-no-op retained replay length and each query length plus maximum new tokens. Reject a supplied aggregate budget below that bound before model work. Record actual input tokens fed and emitted tokens separately. A final emitted token need not have been fed back. If failure prevents an exact count, retain a partial count and coverage reason. Keep evaluator and warmup consumption separate and visible.

Account for unique live storage, not handle count. Count the one shared weights object once in actual study residency. It remains an inclusive per-treatment baseline category, not a byte quantity to sum across treatment peaks. Count independent original, accepted, candidate and scratch storage while they coexist. Initial original/accepted aliases count once. Descriptor, checkpoint and repair weights are absent for replay and may have confirmed zero bytes, unlike an unavailable measurement. Include stored original token encoding and its method. Python object overhead is not known from token payload length.

Keep live owned storage, allocator allocated/reserved memory and process peaks distinct. Peaks combine by actual simultaneous measurement or maximum for nonoverlapping equivalent windows, never by summing per-stage maxima. Do not add weights to a measured peak that already includes them. Retain a whole-treatment peak window rather than resetting it for every nested operation. Host/device limits and artifact limits must be explicit positive bounds. If available hooks cannot enforce or measure a limit, report the limitation and block expansion. Do not call `empty_cache` proof of released live storage.

For this milestone perform task scoring after closing treatment scopes where possible, and record that schedule. Any evaluator teacher/storage overlap contributes to actual evaluation peak. Never pass a teacher to the adapter or use offline scoring to trigger unpaid runtime fallback. Unavailable isolated peaks remain null with a reason. Zero live treatment handles/bytes after successful teardown is a required ledger check, independent of allocator reservations or shared frozen weights.

## Implementation steps and planned gates

All commands below are planned, not verified. The source/tooling worker will establish the actual locked project commands. Confirm them from its `pyproject.toml` and lockfile before running. Do not install tools ad hoc or silently omit a failing gate. No build or model command exists at the audited baseline.

| Step | Work in owned files | Planned command | Expected result |
| --- | --- | --- | --- |
| 1 | In `methods.py`, implement `FullReplay`, private replay proposal and idempotent bound adapter. In `study.py`, add only required config/results, fixed policies and preflight. | `uv run --locked pytest -q tests/test_study.py -k admission` | Valid fixture admitted. Unknown policy/method, invalid reference/query and invalid budget rejected before backend operations. |
| 2 | Implement `_TreatmentRuntime` setup, deletion, query and close using dependency operations. A private structural operation seam and private factory are allowed for focused tests. | `uv run --locked pytest -q tests/test_study.py -k runtime` | No-op, exact replay, parent preservation, adoption and partial-allocation cases pass. |
| 3 | Implement serial `run_study`, fail-stop event rows, teardown, artifact serialization and stable instance IDs. | `uv run --locked pytest -q tests/test_study.py -k report` | One row per scheduled event, correct actual revisions/counts, failure/skip rows and artifact round trip pass. |
| 4 | Implement phase/accounting records, separate boundaries and resource checks with measured coverage. | `uv run --locked pytest -q tests/test_study.py -k cost` | Failed work retained, no double-counted time/weights/alias storage, peaks and unknown values pass deterministic checks. |
| 5 | Run focused integration and static checks using the established configuration. | Commands below | All available gates pass. Missing gates remain reported dependencies. |

Planned final focused commands:

```sh
uv run --locked pytest -q tests/test_context.py tests/test_study.py
uv run --locked ruff check src/emend/study.py src/emend/methods.py tests/test_study.py
uv run --locked ruff format --check src/emend/study.py src/emend/methods.py tests/test_study.py
uv run --locked mypy src/emend/study.py src/emend/methods.py
git diff --check
git diff --name-only
```

Expected results are zero exit status, all focused tests passing, no lint/format/type/whitespace errors, and modifications limited to the three owned files. An isolated executor compares the changed-file list against its own checkout baseline. Existing coordinator/worker changes are not its work. Do not update the plans index or exports yourself. If Ruff format checking or mypy scope differs in the established configuration, record the actual locked equivalent and its result. Do not describe a proposed command as installed or passing.

## Deterministic test plan

Keep the state double in `tests/test_study.py`. It owns mutable nested state and a complete allocation ledger, can fail before returning a handle, and exposes controlled clocks/counters. Inject it through a private factory or the private runtime constructor. No public `backend=` argument, backend registry or reusable multi-backend framework is needed. Tests call the real runner/runtime logic and assert externally relevant state, operations and artifacts.

- Admission tests reject forged targets, foreign revisions, stale priors, mismatched reference/query definitions, unsupported methods/policies and insufficient budgets before proposal or state mutation.
- Hand-author a ledger with prefix `(1,)`, A `(10, 11)`, B `(20,)`, C `(30, 31)`. Original IDs are `(1, 10, 11, 20, 30, 31)` and deleting A/C yields `(1, 20)` with cursor 2. Expected tuples are literals, not production-helper output. These are synthetic token IDs, not claimed valid model fixtures.
- Runtime tests compare A then C, C then A and union in independent treatment scopes. Empty/repeated deletion preserves revision and state identity, with zero proposal/replay/fork/release calls during that event. Admission still incurs cost.
- Test two actual adoptions. Original stays live; the second accepted state replaces and releases the first edited state. Every complete state belongs to its treatment scope. Shared weights have identical object identity across scopes, while all mutable state storage is disjoint.
- Fail setup, proposal, replay construction before a handle returns, candidate validation and candidate disposal. Assert actual revision, primary/cleanup errors, partial work and attempted scope cleanup. Pre-adoption failures leave the parent usable in a private-runtime fixture.
- For post-adoption release failure, first accept one non-original state, then accept a second candidate and fail release of the first. Assert target accepted revision, `adopted=true`, failed treatment, skipped remaining events and attempted full teardown. A first edit alone cannot exercise release of a superseded non-original state.
- Ask two questions and repeat one from the same accepted revision. Mutate nested scratch fields during decode and assert unchanged parent bytes/cursor and distinct branches. Fail fork/answer and verify scratch/partial allocation cleanup. A controlled private-runtime fixture can query the preserved parent after a contained query failure; the public study must skip later events.
- Fail adapter close and multiple backend releases. Assert every cleanup is attempted, original/accepted aliases are not double-freed, the primary error survives, all cleanup errors are retained, and close remains idempotent. Test forbidden calls after closure.
- Report tests cover setup failure with no accepted revision, event failure, completed answers plus failed teardown, explicit skips for all remaining events, duplicated `FullReplay` instances, study-wide stop after unsafe failure, output refusal/failed publication and bounded artifact round trips.
- Cost tests include failed attempt intervals, workload and teardown separation, no-edit factual reading, query inputs versus emitted/consumed output tokens, aggregate versus branch budgets, partial counters, unmeasured GPU/host values, one resident weights object, peak maxima and original/accepted alias accounting.

Use meaningful assertions on the actual runtime path. Do not assert only that a test double returns its configured answer. Passing these tests establishes orchestration contracts only. It does not verify FLA fields, numerical behavior, device timing, real allocator cleanup or model quality.

## Real-model compatibility gate

The source-backed conversion requirement is recorded in `plans/003-pinned-backend.md:31` and `plans/003-pinned-backend.md:33`. The packed checkpoint `mlp.gate_proj` header is `[5632, 1024]`, against current separate gate/up matrices `[2816, 1024]`, with 24 extra `attn.D` tensors of shape `[4]`. The coordinator verified that commit `b48ca31d947479e4b64ff13f0ee5dcd0550dee99` establishes the split order. The first 2,816 rows map to gate and the next 2,816 to up. Commit `834989cc5367049face0f5818659666b0b8c5f4a` removes only D initialization. Parsing the complete parent class at `be6f0015569f1a818e5ab7e31052242ee99abed1` found `self.D` only in initialization. This advisor read the coordinator's evidence record and did not independently repeat upstream inspection. The publisher's exact training checkout remains unknown.

The backend executor must account for every original tensor and destination parameter, split the packed rows in the documented order, and explicitly inventory and quarantine the unused D payloads with their provenance. This documented disposition is allowed. Require strict destination loading with zero unexplained keys or shapes, source-backed mapping tests and numerical comparison against a justified reference. Strict key coverage alone does not verify functional equivalence. Bind the original checkpoint, converter, conversion policy, dispositions and output inventory into execution provenance. No silent omission, randomly initialized substitutes, permissive loading, automatic model substitution or undocumented semantic conversion is allowed. Unverified conversion/loading/numerics block the real-model gate only.

After the backend owner supplies a compatible pinned implementation and resource evidence, the coordinator runs one bounded real replay study and records the exact command. No runnable real-model command is invented here. Required evidence is model/environment/tokenizer hashes, all 24 complete layer states with recurrent matrices and three convolution buffers, compacted cursor, independent storage, two independent questions, no-op identity, real teardown and synchronized cost coverage. The backend owner separately verifies clone/restore continuation and segmentation at 1, 63, 64 and 65, with replay-calibrated tolerances frozen before repair comparisons. A tokenizer-specific boundary witness must establish retained original IDs versus retokenized text.

## Done criteria

- The planned locked focused tests and static checks have actual recorded successful results for the deterministic orchestration milestone. Missing source/tooling dependencies block that milestone. Missing real-backend evidence does not.
- Tests exercise every case above through real orchestration. Results contain exactly one row per scheduled event and separate acceptance, workload completion and teardown completion.
- Fail-stop, no fallback/retry, primary/cleanup error preservation, partial allocation cleanup and initial-read-through-final-answer accounting are implemented under versioned resolved policies.
- No file outside the three assigned paths changes in the executor's diff. The coordinator receives required dependency/export updates instead of unowned edits.
- The executor reports deterministic orchestration and real-model gates separately. Model evidence remains blocked until strict compatibility and actual replay checks pass. No repair quality, novelty or speedup claim follows from this milestone.

## Stop conditions and maintenance

For deterministic orchestration, stop and report a precise conflict if a competing owned implementation exists, a required context/tooling dependency is missing, or implementing the agreed seam would require an unowned edit. A failed focused check gets a bounded correction attempt within owned files, then an explicit blocker rather than a broader rewrite. Unresolved weight loading, absent real backend or CUDA, unknown real persistent fields and unmeasured device limits do not block completing the deterministic state-fault tests and reporting that milestone separately.

For real-model execution, stop on unresolved conversion or strict loading, an unjustified numerical reference, unknown persistent state, unenforceable resource limits or device/cleanup failure that leaves ownership uncertain. Preserve the actual failed command and partial evidence. These conditions block the model gate and expansion, while preserving independently completed source and orchestration work.

Future learned methods must reuse this same acceptance, query, failure, accounting and result path. Adding fallback or continuation changes a versioned policy and requires new tests. Preserve original anchoring, factual-only observations and independent evaluator storage. Extend the private operation seam only for a demonstrated requirement of the selected backend. The coordinator records accepted deviations and completion in the index.
