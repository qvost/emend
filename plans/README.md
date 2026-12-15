# Emend implementation

The user authorized implementation, focused verification, milestone commits and pushes to `qvost/emend` on 12 December 2026. The user waived Plannotator approval and asked the coordinator to choose the recommended approach. The architecture in `docs/architecture.md` and the ownership contract in `docs/ownership.md` remain the implementation constraints.

The coordinator reviews evidence, integrates separate contributions and pushes verified milestones. Workers own separate files or isolated worktrees. Only one worker may install or execute the model environment at a time. Workers report results and blockers to the coordinator before receiving another assignment.

## Execution order

| Milestone | Deliverable | Required evidence | Status |
| --- | --- | --- | --- |
| Research | Recheck pinned sources and specify the executable replay path | Primary source links, compatibility findings, failure policy and resource limits | Complete, see `research/README.md` |
| Source | Minimal Python project and exact sealed-source revisions | Focused source tests, reproducible dependency commands | Complete, reviewed and checked in main |
| Backend | Pinned model loading and complete state ownership | Real short forward pass, state inventory, independent cache copies and continuation checks | Reviewed, integrated and bounded CUDA checks passed |
| Replay | One complete replay-only study | Answers, accepted revisions, failures, partial costs, skipped events and teardown evidence | Real CUDA smoke passed operational checks; timer and grouped-error cleanup checks pass |
| Assay | Frozen-model task ability on the planned 32 contexts | All cases reported, separate calibration and evaluation contexts | Original attempt reached the resource deadline; partial evidence retained, task quality unresolved |
| Execution recovery | Exact token execution under the unchanged assay limits | Eager/graph equality, private workspace ownership, complete costs and refreshed source evidence | [Long parity remains failed and the queue probe supplies no resource case](../docs/execution-recovery.md); complete CUDA gates and assay fit remain unresolved |
| Exact snapshots | Reuse canonical revisions with independent scope storage | Causal demand, complete ownership and physical costs, independent recomputation and unchanged scientific gates | [Plan 014](014-causal-cpu-snapshot-runtime.md) CPU caller and [Plan 015](015-cpu-diagnostic-persistence.md) diagnostic persistence passed independent review, pushed at `548e7f7` and `83b2a89`; scientific gates remain pending |
| Artifact encoding and storage | Preserve exact artifact bytes within explicit stored and decoded limits | Bounded decoding, integrity rejection, complete bounded inventory, no-overwrite publication and retained failure evidence | [Plan 012](012-encoded-study-publication.md) encoded publication and actual legacy/v2 assay reading passed independent review and 511 focused cases, pushed at `2423991`; complete future failure-output fit remains unresolved |
| Representation | Oracle correction capacity and usable gradients | Recurrent and convolution corrections, query fidelity and measured resource use | Pending usable task ability and a reviewed resource decision |
| Learned comparison | Factual descriptors and joint, additive and pooled repairs | Matched observations and budgets, tuned replay comparison, complete workload costs | Pending representation and resource evidence |
| Closeout | Reproducible commands and supported research conclusions | Improvement review, prose review, clean checks and remote milestone commits | Continuous |

The research gates can reject a mechanism. A failed task, compatibility or capacity gate is a result to retain. It does not justify fabricating a successful model run or proceeding to an unsupported claim. Paid resources require a separate resource decision.

## Ownership

| Worker | Owned files or responsibility |
| --- | --- |
| Coordinator | `plans/README.md`, implementation plans, integration, milestone review and pushes |
| Backend researcher | `plans/research/backend.md` |
| Replay researcher | `plans/research/replay-evaluation.md` |
| Repair researcher | `plans/research/repair-baselines.md` |
| Source worker | Isolated branch `emend/exact-source`. Core package, source tests and initial project configuration. |
| Backend worker | Isolated branch `emend/pinned-backend`. `backend.py`, backend checks, preflight and execution documentation. Exclusive model environment and GPU ownership. Configuration transfers after source integration. |
| Replay worker | Isolated branch `emend/replay-study`. `study.py`, `methods.py` and `tests/test_study.py` under plan 002. No model environment or GPU work. |
| Improvement advisor | `plans/reviews/initial-improve.md` and `plans/002-replay-study.md`. Source remains read-only. |
| Assay advisor | `plans/reviews/source-replay-v2.md` and `plans/004-frozen-assay.md`, integrated from `e181183`. Source remains read-only. |
| Assay worker | Isolated branch `emend/frozen-assay`. `assay.py`, `examples/frozen_assay.py` and `tests/test_assay.py`. No model environment or GPU work. |

Implementation workers receive isolated worktrees and explicit file ownership. Reviewers use the improve skill without modifying source. Documentation passes use unslop while preserving technical claims and evidence.

Before context exhaustion, the coordinator transfers reviewed state and worker links to a new thread named `coordinator emend v2`, then `v3` and so on. The successor receives the user's original execution and handoff instructions verbatim, the exact source session and worktree, outstanding tasks and next actions. Only one coordinator integrates or pushes at a time.

## Current verification baseline

The initial checkout at `dd6482595559b579de71734bed03b79a6a110476` contained documents and Python declarations. The source milestone adds an importable package, lockfile and focused verification commands.

The remote is `https://github.com/qvost/emend.git`, with `main` as its default branch. The repository is public. Generated weights, environments, caches and experiment artifacts remain outside source commits under the existing ignore rules.

The research milestone at `8b4fd74` contains inspected primary sources, compatibility findings and implementation plans. It establishes no CUDA, model quality or performance result. The backend report requires an inventoried packed-weight conversion and bounded numerical checks before accepting model loading.

The coordinator reviewed source worker commit `72d9ea5c0fb4c8525cbe1190e5b71eeaf1c26122`, integrated it and reran the required locked commands on Python 3.11.18. All 64 source tests passed. Ruff lint, Ruff format, strict mypy and whitespace checks passed. The worker also built and inspected the wheel and source archive and exercised the built wheel without site packages. These results establish the pure source and package milestone. They establish no model result. Configuration ownership now passes to the backend worker; package exports remain coordinator-owned.

The coordinator reviewed replay worker commit `a1c110a719769600e4cc0a71ae7d9671917f8648` and integrated it as `7ec9ab2`. The runner retains complete or partial answers, accepted revisions, primary and ordered cleanup errors, skipped events and separate workload/teardown costs. It publishes immutable scalar evidence with artifact hashes. Coordinator checks also enforce both allocated and reserved device peaks and expose the public study API. All 113 focused source/study tests, Ruff lint/format and strict mypy pass in the core environment. The package still imports without Torch. Token-reference scoring is distinct from decoded task correctness. Real model integration, KL, state fidelity and performance remain unverified.

Plan 004 specifies the frozen assay and its calibration decision. The private `_run_study_with_weights` operation reuses the existing transaction runner while leaving shared load and close to the parent assay. Child artifacts bind a compact reference to the parent's full execution attestation. Focused CPU checks verify separate scopes, continued use of the same weights and cleanup after child publication failure. The assay worker owns preparation, interpreter, scoring and orchestration. Real execution still requires the backend and replay gates.

The coordinator reviewed backend worker commit `8936bb716dd42c44bf82419ec9b2ae39d2f72b0c` and integrated it as `63f9f5b`. Final CUDA evidence binds the integrated backend's SHA-256. It passes all 14 calibration/heldout cases, 96 packed MLP probes, two historical layer probes, exact canonical continuation and 288 distinct storages across each parent and two branches. Closed ledgers report zero live state/readout bytes. The coordinator checked the artifact and reran all 127 source/study/backend tests with the existing model environment. Core-only verification passes 113 tests and skips the optional backend module. Ruff and strict production typing pass. See `docs/execution.md` for hashes, limits and claim boundaries.

The backend worker executed the integrated `examples/replay_smoke.py` on CUDA. Both treatments completed all 16 scheduled questions, repeated outputs agreed, the repeated deletion remained a no-op and closed state/readout storage was zero. The token-reference score was 0/16 with no operational failures. The coordinator checked the retained artifact hashes. This establishes the bounded replay path, while decoded task ability remains unresolved.

The coordinator fixed the assay worker's study cleanup finding. Timer starts and both finish attempts are guarded in operation, treatment, evaluation and publication windows. Missing measurements remain unavailable, and cleanup proceeds after persistent timer faults. The coordinator also reproduced a backend answer wrapper hiding grouped forward and accounting failures. Study classification now retains those ordered leaf errors while preserving partial tokens. All 140 source/study/backend CPU tests pass in the existing model environment, including one-shot and persistent timer faults, partial output, borrowed shared weights and grouped device/OOM faults. These fault tests execute no CUDA kernels and make no new model-quality claim.

Coordinator v3 reviewed the pure assay worker commit `e663bd2` and integrated it as `6a820d2`. It adds deterministic contexts, sealed schedules, interpreter references, decoded ASCII scoring and calibration decisions. The combined source, study, backend and pure assay suite passed 160 CPU tests after the operation deadline and teardown ordering fixes. Ruff lint/format and strict typing passed. The private parent deadline callback runs at operation boundaries and leaves cleanup unconditional.

The independent [v3 review](reviews/assay-v3.md) reproduced a later teardown timer failure replacing an earlier method-close failure. Commit `44e2f19` preserves chronological errors and passes all 62 study tests. The review also reproduced missing partial IDs on interruption. Commit `d3cb1cc` preserves the original interrupt and its emitted IDs, including grouped accounting failure. All 18 backend CPU tests, Ruff and strict model typing passed after that change. Its new backend file hash requires fresh numerical and replay evidence before real assay acceptance. Earlier reports remain retained.

Coordinator v3 reviewed assay worker commit `cf533ea` and integrated it as `a2b83dd`. The runner loads weights once, retains startup CUDA windows before scope resets, closes each treatment before the next, persists calibration before evaluation and preserves all 928 scheduled event rows. Inspection recomputes integrity and decision arithmetic from retained child evidence. Prerequisite checks enforce the frozen FP32/BF16 bounds, probe and storage coverage, conversion provenance and indexed replay reports. Prerequisite bytes count toward the 64 MiB attempt cap.

The integrated core suite passed all 183 source/study/assay CPU tests in a dedicated disk temporary directory. Ruff lint/format and strict typing of ten core/model/example files passed. The committed reader independently accepted the refreshed 18-role evidence bundle without importing Torch, FLA, Triton, tokenizers or the backend. Its index SHA-256 is `4c81a115065f4563382da9299db917089953e51c2bfa402b4c81de730d50b958`, bound to current backend SHA-256 `c14f91e441245da4dcbeac68f5f010324d95f909eb312348d58ef5033e84701d`. All paths, sizes and hashes passed. Refreshed numerical checks passed 98 source probes, 14 continuation cases and 50 grouped comparisons under unchanged bounds and original calibration. The refreshed replay passed all five operational checks and answered 16 questions, with token-reference score 0/16. See `docs/execution.md` for retained paths and claim limits.

Coordinator v4 authorized the original Plan 004 assay at reviewed root `a3548656b6d0e6fe843ed737c1f07348439e703d`, after independently repeating the guarded evidence read. The backend worker was the sole model environment and GPU owner. The authorized sequence was preparation with the actual tokenizer, manifest inspection, the original seed-zero run and report inspection under the frozen limits. Evaluation required persisted passed calibration. Representation and learned-method work remained gated on decoded task ability.

Coordinator v5 reviewed the completed original run, its final frozen CLI inspection and model teardown. The run exited 3 after 1,808.786822014 seconds, with the 1,800-second budget failure at `delete.replay.boundary`. Calibration retained 31 complete, one failed and 24 skipped scopes. All 168 evaluation scopes remained unopened. All 928 event rows remain retained, with 86 complete answers and 554 skipped questions. The observed zero correct answers are partial descriptive evidence, not a valid quality-only negative or a model task-inability result. All 32 opened scopes closed with zero live state/readout storage. No retry or version-two invocation occurred. The [assay closeout](../docs/frozen-assay-v1.md) records exact commands, receipt and artifact hashes, resource observations and claim limits.

After the original inspection and process teardown released the executable freeze, v5 integrated the reviewed two-file reader fix from `81d4b08` as `5023e88`. The [v4 review and resolution](reviews/assay-v4.md) documents the hash-valid synthetic status rewrite. Execution, inspection and simplification now share an exact quality-only predicate. The root reader accepted the real failed report unchanged, rejected that synthetic negative and refused version two for the real resource failure without importing model or tokenizer code. All 59 focused assay CPU tests, Ruff lint/format, strict typing of the assay, its tests and CLI, and the staged whitespace check passed. Earlier source, study and backend results remain separate historical checks.

The original attempt ended with task quality unresolved. The user then instructed v5 to continue the full goal. [Plan 005](005-exact-token-execution-recovery.md) specifies an exact execution prototype, refreshed prerequisite evidence and a fresh v1 attempt under the unchanged limits if the execution checks pass. The backend worker retains exclusive model environment and GPU ownership. Representation, injection, gradient, descriptor and learned gates remain pending usable task evidence. Future learned-cost claims require tuned efficient replay under a justified quality and numerical policy. No task-quality, repair-quality or speed claim follows from the original attempt.

Coordinator v6 independently reviewed the production graph and accounting contributions. The [backend review and resolution](reviews/token-graph-backend-v6.md) covers ordered capture and stream cleanup failures. The [accounting review and resolution](reviews/token-graph-accounting-v6.md) covers required preparation evidence, persistent scope inexactness and readable interrupted child reports. Both contributions and their corrections are integrated locally at `c24b616`. All 135 focused study/assay cases and 49 backend CPU cases pass, along with Ruff, formatting, strict core and optional typing, and whitespace checks. Model imports were blocked for the core checks, and CUDA was hidden for the backend checks. The original report remains readable with its pinned hashes unchanged. The production candidate still needs the declared longer exactness, resource and refreshed prerequisite checks before the verified execution milestone can be pushed or a fresh assay can start.

Coordinator v8 integrated the [reviewed boundary validation change](reviews/token-graph-backend-v8.md) and its pool-retention correction at `fb09a46`. All 91 focused backend CPU tests, strict optional typing, lint, formatting and whitespace checks pass on those exact bytes. The separate source-bound diagnostic completed all model work but failed terminal validation at an empty-tuple/list boundary. Its raw observations retain three whole-input numerical failures, all segmented comparisons within bounds and twelve exact 128-token answers. Both that failed attempt and the earlier deadline-limited graph parity remain unchanged. The [investigation record](../docs/execution-recovery.md) states the evidence and limits. This source and evidence milestone does not satisfy the verified execution gate or admit a fresh assay. The coordinator retains sole integration, release and push authority.

Coordinator v9 reviewed and released the fresh integrated parity once. It
stopped at the fixed operation deadline with 33 of 40 pairs and 41 of 48 exact
comparisons, all 16 full 128-token answer sides and 37,281 completed inputs.
The strict inspector accepted failed evidence. Independent scalar checks
confirmed storage and process closure. The fastest observed graph replay rate
still projects 2,549.85 seconds for assay replay alone, beyond the unchanged
1,800-second budget. This is an extrapolation, not a full-assay measurement.
Preflight, replay prerequisites and task gates remain closed. The coordinator
retains the failed evidence and a focused known-token queue feasibility proposal
under Plan 005. That proposal has no implementation or model-execution result.

Coordinator v10 reviewed the queue construction and resolved independent reader
and failure-retention findings before a separate one-attempt release. The probe
and its single scalar inspection exited zero. All 15 comparisons were exact,
all ten answers reached 128 tokens, and all 23,808 inputs reconciled. Scope,
graph, buffer, pool, model and process closure passed. Independent audit checked
425 identities and preserved all prior failures. The queued long-replay median
was 8.869452 seconds, and the complete planning components project 3,473.864
seconds before unmeasured costs. The queue supplies no assay resource case.
Full parity, refreshed prerequisites and quality-dependent gates remain closed.
The coordinator retains the [evidence and claim limits](../docs/execution-recovery.md).

Coordinator v11 reviewed the separate segmented contract and its 24 acceptance
and 39 rejection controls. The independent scalar audit checked 461 distinct
identities and preserved all 393 prior files. A separate read-only review found
four reader and publication defects, blocking reuse of those components.
Current artifacts fit, but retaining them alongside two new reports, logs and
terminal reserve would exceed the fixed artifact ceiling by 546,877 bytes.
All-position readout, accounting and canonical admission blockers also remain.
The [policy review](reviews/execution-policy-v11.md) records those findings and
the distinct exact snapshot direction. Plan 006 next permits compact contract
and scalar construction with focused controls for those defects. No scientific
gate passed.

Plan 007 adds a private lossless byte codec with a versioned header, decoded
length and SHA-256. It bounds output during decompression and rejects incomplete,
trailing or corrupted streams. Independent review found no blocker. Coordinator
checks passed all 85 focused tests, lint, formatting and strict typing. A sealed
1,114,375-byte scalar report roundtripped exactly through a 15,046-byte envelope
without changing the original file. Existing readers and writers still use
their current formats. Complete future capacity and scientific gates remain
unresolved.

The exact snapshot scalar construction passed its final reader inspection and
independent audit of 509 distinct identities. All 423 prior files remain intact.
Final controls passed 25 acceptance and 40 rejection cases after publication
and answer-bound corrections. The complete retained inventory is 471 files and
64,407,904 bytes. Its scalar reservation fits, while a future runtime report
bound remains unresolved. The separate CPU copier now passes independent review
and all 50 focused tests, strict optional typing, lint, formatting and whitespace
checks. Review corrections cover callback reentry, source leases, storage range
overlap and exceptions whose text conversion fails. This establishes no
canonical origin or CUDA result. Runtime integration and every scientific gate
remain unresolved.

Plan 009 adds a private standard-library artifact store over the Plan 007 codec.
It inventories declared exclusive roots through directory descriptors, bounds
entries and bytes, reserves terminal storage before returning, and publishes
without overwrite while charging staging and final coexistence. The one-shot
terminal remains explicitly incomplete. Independent review found no blocker.
The isolated worker and integrated root candidate each passed 37 focused tests,
Ruff, formatting, strict mypy and whitespace checks. The store is not
integrated into study or assay callers and proves no full runtime
failure-retention cap or scientific admission. All scientific gates remain
unresolved.

Plan 010 binds replayed state to the canonical source revision, exact retained
tokens, complete execution pin and raw execution attestation. The runtime checks
that origin before deletion proposal and answer fork. Independent review found
and corrected a missing assay test double implementation. Coordinator checks
passed 104 focused origin cases, all 106 study cases and 14 focused assay cases,
including the existing 224-scope run. Strict typing of the six original source
and test files, lint, formatting, AST and whitespace checks passed. The assay
test correction passed lint and formatting. Canonical provenance is a checked
identity, and snapshot reuse, CUDA behavior and scientific eligibility still
require their separate evidence.

Plan 011 adds a persisted artifact reader that creates no store and performs
no writes. It shares bounded stored and decoded identity checks with the
instance reader, opens each parent without following symlinks, prevents FIFO
opens from blocking and retains ordered read and cleanup failures. Independent
review found no blocker. The reviewer and coordinator each passed 156 focused
tests, with 34 deselected. Strict mypy, Ruff, formatting, AST and whitespace
checks passed. Writer code and all prior test definitions remain unchanged.
Study and assay integration, complete failure retention and scientific gates
remain pending.

Plan 012 publishes encoded study reports, raw bootstrap files and an explicit
index version, with legacy and version-two reading through the actual assay
inspector. Independent implementation review found skipped outer inventory,
early symlink following and an uncategorized deeply nested index. The corrected
reader verifies every outer physical entry through bounded no-follow reads,
checks global role/path uniqueness and retains the structural error cause.
Coordinator checks passed all 511 cases in the four changed test modules,
strict typing of all eight files, Ruff, formatting and whitespace. Staged bytes
matched the independently reviewed files before the normal push at `2423991`.
Complete in-memory failures and physical file charges remain retained. An index
cannot certify final descriptor closure, and no universal failure-output bound
or future assay fit follows from this source milestone.

Plan 013 implements explicit CPU snapshot save and materialize operations using
the existing copier and canonical origins. It registers pending storage before
copy, retains source leases, checks ownership transfer and preserves cumulative
costs. Independent review found grouped error leaves collapsed in copy ledgers.
The correction retains every ordered leaf and repeated occurrence. Coordinator
checks passed 50 selected backend cases, with 112 deselected, and all 63 copier
cases, plus strict typing, Ruff, formatting and whitespace. The normal push at
`9500482` matched the reviewed file hashes. CUDA support, independent canonical
recomputation and scientific gates remain pending.

Plan 014 implements a private in-memory CPU context through the existing treatment
loop across independent scopes. Independent review found two defects. A changed
device setting blocked scope disposal, and interrupted publication changed a
failed attempted request to skipped. The corrections dispose admitted actual CPU
storage without a device query and preserve failed hit/miss classification.
Final independent review approved all five files. Coordinator checks passed 71
CPU controls, 133 core controls and three focused backend cleanup controls,
strict five-file typing, Ruff, formatting and exact legacy dataclass, policy and
manifest comparisons. Optional pytest retained one cache configuration warning.
The normal push at `548e7f7` matched every reviewed file hash. This establishes
CPU storage diagnostics only. Unavailable final accounting remains failed with
physical closure unverified, even after safe disposal. CUDA, persistence, assay
integration and scientific gates remain pending.

The [CPU persistence requirements](research/cpu-persistence-v15.md) specify a
separate diagnostic schema, complete identity bindings and dedicated snapshot
validation. Two read-only research tracks and an independent review checked the
requirements against current source. Six disposable core-only byte fixtures
confirmed the formed-payload storage formula at the exact allowance and one byte
below it. This establishes no CPU persistence implementation, pre-execution
complete failure-output bound, whole-assay fit or scientific gate.

[Plan 015](015-cpu-diagnostic-persistence.md) specifies separate diagnostic
manifest, report and index formats, a standard-library reader and exact local
reservation from complete formed bytes. It preserves failed runtime shapes and
excludes model execution, legacy caller changes and scientific admission. Its
original worker stopped after the declared typing failure limit and remains
read-only. Coordinator v17 reproduced and corrected causal request, final
counter, copy success, exception occurrence and publication receipt defects.
Fresh independent review approved all three final files. Coordinator checks
passed 91 core tests, 13 guarded CPU tests, both scoped strict typing checks,
Ruff, formatting and staged whitespace. One optional pytest cache configuration
warning remains recorded. The normal push at `83b2a89` matched every reviewed
file hash. Complete failed partial copies, overlapping allocation diagnostics
and ordered cleanup occurrences remain readable. Exact local reservation covers
formed finite payloads only. Automatic runtime publication, full failure-output
bounds, whole-assay fit and scientific gates remain unresolved.

[Plan 016](016-preflight-study-projection.md) specifies a read-only projection
from verified ordinary study files to canonical logical prerequisite objects.
It retains physical index and payload identities separately. Independent design
and implementation review approved both final files. Coordinator v17 checks
passed 198 focused core tests, strict typing, Ruff, formatting and staged
whitespace. The normal push at `ea6f04e` matched the reviewed file hashes. This
creates no fresh prerequisite evidence and changes no scientific gate.

[Plan 017](017-preflight-payload-assembly.md) specifies one read-only ordinary
preflight payload assembler over verified smoke, fixture and study bytes. It
preserves statuses and historical pins, bounds canonical output and retains
physical source receipts separately. Independent implementation review approved
both final file hashes. Coordinator v18 checks passed 218 focused core tests,
strict two-file typing, Ruff, formatting and complete patch whitespace checks.
The unchanged assay reader accepts valid scalar legacy and encoded inputs and
rejects preserved failures and altered bindings. The original worker typing
failure remains recorded. This establishes representation and byte links only.
Full 18-role assembly, publication, resource derivation and scientific release
remain separate.

[Plan 018](018-cpu-snapshot-recomputation.md) adds independent synthetic CPU
recomputation through the existing snapshot path. The token, order, layer and
field sensitive writer compares all state fields and the full readout against
fresh ordinary replay on separate weights, with snapshot reuse disabled.
Controls cover first misses and later hits for all four revisions, complete
continuation and answer payloads, signed-zero bits, independent storage,
interleaved branches, EOS, the 128-token bound, no-ops and failed copies.
Independent review approved the exact test file. Coordinator checks passed all
11 cases, strict mypy, Ruff, formatting and complete patch whitespace checks.
The cache configuration warning and original static failures remain recorded.
Production files and existing fixtures remain unchanged. Real-model parity,
CUDA, resource fit and scientific gates remain pending.

[Plan 019](019-snapshot-workspace-storage.md) checks full device-qualified storage
intervals before snapshot copies and workspace restoration or export. Ownership
includes shared parameters and buffers, partial allocations, retained source and
revision payloads, pending copies, handoffs and all workspace tensors. Empty
intervals do not overlap, and adjacent intervals remain valid. Independent
review found missing retained-source references and registration checks at copy
and handoff boundaries. The corrections preserve the exact runtime binding
across allocation and protect saved storage after its source scope closes.
Coordinator checks passed 249 workspace controls, 63 copier controls, 50 selected
backend cases and 11 independent recomputation cases, strict three-file mypy,
Ruff, formatting and complete patch whitespace checks. The recomputation rerun
is separate from Plan 018's original evidence. The original worker stopped at
its declared failure limit and remains read-only. Its failures, coordinator
static corrections and optional CPU warnings remain recorded. CPU admission,
graph execution policy and all scientific gates remain unchanged.

[Plan 020](020-snapshot-completion-custody.md) tracks CPU completion before
producer and validation work and retains the exact weights, model, device and
storage owners. An outer import borrow protects the saved payload through
observation, final raw-bit comparisons and transfer. Cleanup retries safety and
disposal while operation failures remain latched. Independent review corrected
captured storage accounting, cleanup registration, unknown custody and repeated
error handling. Final review approved the four implementation and test files.
Coordinator checks passed 58 completion controls, 63 copier controls, 50 selected
backend cases and the required 249 workspace controls, strict three-file mypy,
Ruff, formatting and complete patch whitespace checks. The original worker and
first coordinator correction task stopped at their declared failure limits and
remain read-only. Their failures and the final task's owner-close correction
remain recorded. Public ledger schemas and existing scientific policy are
unchanged. These synthetic CPU controls establish no model parity, CUDA
completion, graph cleanup, assay fit or scientific gate.

[Plan 021](021-error-message-retention.md) implements safe message formatting in
the answer wrapper and execution-error classifier. It preserves complete
printable messages, original causes, partial answer IDs and ordered grouped
failures when an exception's text conversion raises. The exact two-file typing
selection exposed an unchanged optional-target diagnostic. The coordinator
reproduced it on the accepted baseline and made the existing missing-target and
registry checks explicit, preserving rejection order and exception text.
Final independent review approved the implementation and documentation.
Coordinator checks passed 22 new controls, four selected legacy cases, 20
registration controls and one captured-allocation cleanup control, strict
two-file mypy, Ruff, formatting and complete patch whitespace checks. The
original worker and first coordinator correction stopped under their declared
conditions and remain read-only. Their typing and formatting failures and the
known optional pytest warnings remain recorded. Raw formatting inside model
load, synchronization and forward paths remains part of separate custody
corrections. These CPU controls establish no device or scientific release.

[Plan 022](022-graph-cleanup-custody.md) specifies persistent graph input and
output custody, completion before restoration and cleanup, and finalization after
the caller's last validation. Independent source-bound design review approved
the three-file scope and two named legacy fault-test changes. Capture termination
uncertainty remains a separate blocker that synchronization cannot clear. The
plan retains exact replaced storage, counts its ownership and permits cleanup
through captured original objects. Implementation remains pending. Shared-model
close, eager and loader custody, actual device execution and scientific gates
remain separate work.

[Plan 023](023-declared-root-artifact-accounting.md) specifies one parent budget
over caller-declared artifact roots, with complete physical inventory, child
allowances and conservative failed-child floors. Independent source-bound
design review approved the five-file scope, combined root and physical entry
bound, queued decision/report/index peak admission and terminal-only handling
after attempted parent transport failure. A distinct parent index and bounded
read-only full-root inspection preserve legacy formats and scientific checks.
Implementation remains pending. Declared-root coverage and publication do not
certify final descriptor close, historical exclusivity, universal failure
retention, future assay fit or any scientific gate.

[Plan 024](024-borrowed-study-progress.md) lets a borrowed study retain its
completed treatments, partial answers, known costs and ordered failures if
scoring stops before a report exists. The private record counts treatment
entries separately, so an interrupted entry cannot be mistaken for a skip.
The parent still owns shared weights. Scoring and artifact formats are
unchanged. Strict typing, Ruff, formatting and all 156 guarded study cases
passed, including 23 new controls. The Plan 023 parent still needs to use
this evidence. The record is in memory only.

When decoding fails, the study now checks the partial answer on the escaping
exception before looking at its children. An empty tuple counts as a current
answer. If any token falls outside the vocabulary, the study marks the output
unavailable and retains the original failure. A property cannot hide a tuple
that the backend wrote directly to the exception. The CPU recorder keeps
signed token IDs in memory. Plan 015 still rejects a property on an original
leaf during artifact projection. Strict typing, Ruff, formatting and all 178
guarded study cases passed, including 22 new controls.

[Plan 002](002-replay-study.md) requires the study to stop scheduling
further treatments if synchronization fails. The recorder now identifies
that failure both before and after an operation. A failed initial
synchronization blocks the operation. Cleanup still runs, and the report
keeps the failed attempt and any later ledger observations. Strict typing,
Ruff, formatting and all 183 guarded study cases passed, including five
new controls.

A study can record final memory without an initial token count. This happens
when an operation opens its own scope or when the initial measurement fails
or is skipped. The study now reports that the initial token counters were
unavailable and leaves the token deltas unmeasured. Earlier reports remain
readable. Strict typing, Ruff, formatting and all 191 guarded study cases
passed, including eight new controls.

The study now keeps each Ask or Delete result once if an interruption
occurs while the treatment records it. When the event failed, its error
and cleanup errors precede the interruption in the failure record. If the
call never returns a result to the treatment, the event stays skipped even
if the runtime adopted a deletion. Strict typing, Ruff, formatting and all
209 guarded study cases passed, including 18 new controls.

## Findings considered and rejected

- A public serving API, UI and backend registry remain outside the accepted first research scope.
- Multiple edits alone do not establish originality. The comparison must test interaction-aware repair against simpler repairs and tuned replay.
- The historical low-disk warning is stale. Resource checks must use observations from the current execution host.
