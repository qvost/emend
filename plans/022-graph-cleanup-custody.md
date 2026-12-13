# Plan 022: Retain graph storage until cleanup is safe

## Status, dependency and authority

Priority P1. Effort L. Risk high at completion, cleanup and storage ownership.
This design was independently approved on 13 December 2026 after feasibility
and source-bound review. It is bound to accepted Plan 021 commit
`b0aa54c4a205ef72908316598d8ef9e440c3b58d`. Coordinator dispatch grants one
isolated implementation under the exact scope below. Design approval is not
implementation acceptance.

The backend is Plan 021's accepted implementation at SHA-256
`1ad6eb85c5a0c3237eb765acaf427ea5413270214a3bbe3420d6e3dedc7c0d68`.
Plan 021's independent review, scoped commit and normal push are complete.
The coordinator owns this plan, the index, acceptance, integration and pushes.
The live user authorizes the FULL implementation and focused checks, independent
review, coherent milestone commits and normal pushes. Plannotator is waived.

This unit corrects graph workspace, input and output custody and restoration
ordering. Shared-model close, eager and initialization custody, loader failure
cleanup, actual device admission and scientific execution remain separate units.
No real model, configuration, tokenizer, checkpoint, CUDA, driver, graph,
capture, replay, stream or kernel operation may run during this construction.
Recording Python objects and existing CPU storage writers establish no parity.

## Source binding and cause

Recheck all pins before editing. Stop on drift. The exact Plan 021 bytes have
been independently accepted and pushed. This design has its own review below.

| File | SHA-256 |
| --- | --- |
| src/emend/backend.py | 1ad6eb85c5a0c3237eb765acaf427ea5413270214a3bbe3420d6e3dedc7c0d68 |
| src/emend/_snapshot_tensors.py | 163df136de799b6cf7b2e16d3a6bfd618198757211bf27e9873dd00240d732a0 |
| tests/test_backend.py | c116a6c226211416884daa6e2e4595c8914c52ae6c93ff46a7f963e30cfe3da0 |
| tests/test_cpu_snapshot_runtime.py | 2f2fc70df93a655e039edfbd256f131cda063b334c249ccbb55a7c2e9a410eb9 |
| tests/test_cpu_snapshot_workspace.py | 06bec934152ad2dd6239446fd666f15c2120f7dabfea5ef1b4a16dfc2233f66c |
| tests/test_snapshot_completion.py | 6c93990135a1754a3170d4aab4ffac750e10fa2d9978073df5846f4a5eeca7e9 |
| docs/architecture.md | 6a8ee2eed12c35a5f8ba6472c8479fe08d3f58e8102167b03ef30dd088c37113 |
| docs/ownership.md | 1a6c75aa5af06ea97fe007b82349e89d3ddc7d98b6cd8dae3373db3e8f146a64 |

The coordinator read the current graph body, preparation, capture, restoration,
export, lease, caller final checks, release, close, interval and byte accounting
paths. Read every editable file end to end before editing. Read the complete
plan, architecture and ownership, Plan 020, strict CPU guards and storage writer,
workspace direct-call controls and graph test block, including excluded tests.

The current `close` records failed synchronization but still resets both graphs
and drops workspace buffers. `_lease` always clears its lexical flag, allowing
candidate release after uncertain work. `_body` and `export` replace references
during fallible work, and restoration copies before proving prior completion.
`_consume` and `_advance_scratch` perform final reads after `_run_tokens` exits
the lease. Mutable workspace, scope, weights, model, device and allocation fields
can also redirect cleanup or hide old storage. A lexical lease cannot represent
these persistent obligations.

BLANK backend registry search for graph cleanup custody and discovery for retained
resource cleanup after failed synchronization returned no suitable implementation.
The inspected existing scope, graph and snapshot ownership paths supply the
mechanisms. No external package, new backend or second copier is selected.

## Exact executor scope

- `src/emend/backend.py`, private graph custody, completion, restoration and
  cleanup, caller finalization and the existing storage/accounting consumers.
- New `tests/test_graph_cleanup_custody.py`, strict guarded CPU controls.
- `tests/test_backend.py`, only the two named fault functions below.

All other files are read-only to the executor. No changes to the copier, existing
CPU guard, storage writer, scientific schema or interface, execution policy,
public ledger, plan, index, dependency, lockfile, old evidence or standing rule.
No scheduler, public callback, general exception framework or alternate path.
Keep Plan 021 wrappers and the explicit snapshot registration checks unchanged.

## Private custody and identity

Use small typed state tied to the existing workspace and original scope. Capture
the exact scope, weights, model, explicit tensor device, original parameters and
buffers. Capture the workspace in its original scope independently of the mutable
`scope._graph` field. Preserve that registration until all owned graph storage,
graph handles and persistent allocation borrows retire. Deduplicate workspaces
and obligations by object identity, never serial, status or equality.

Persistent custody is separate from the lexical `_leased` flag. Before graph
preparation or entry reads an allocation, retain its exact object and current
cache, partial, handoff and readout tensor references. Retain returned outputs
before inspecting their properties. A mutable allocation or cache container is
not a substitute for those exact tensor references. Preserve old references
until completion covers their last use.

Reject new work and publication if scope, workspace, weights, model, configured
device, registered allocation, source tensors or captured parameter/buffer
identities differ. Cleanup uses the captured originals, even after replacement.
Only an expected backend-owned transition may change those identities. For
example, export registers its returned clone before replacing the allocation's
readout and records that exact new expected identity. Producer cache updates
retain every old and returned field and record their intended new identities.
Check the old expected registration immediately before the transition and the
new expected registration before later work or publication. An external field
replacement is not admitted by merely refreshing expected identities afterward.
This permits ordinary export without weakening external drift rejection.
Cleanup must not dispose replacement storage or remove a replacement registry entry.
After safety, an orphaned original allocation may be disposed directly; remove
its handle from the live registry only if the registry still holds that object.
The original weights registration prevents `FrozenModel.close` while custody
persists. Retire captured model and tensor references when custody ends.

Keep workspace-owned tensors separate from borrowed durable tensors. Graph
handles reference workspace storage, not the durable export allocation. Once
completion proves those durable uses safe, cleanup may settle their borrow
before resets. A later reset failure still retains workspace storage and pools.
Unknown tensor ownership or device remains a release blocker.

## Completion and production device behavior

Mark a phase unresolved before its first fallible tensor operation or read. A
successful operation boundary establishes completion before settling covered
references. A failed operation stays failed even if cleanup later proves safety.
Completion is a private bound method, also used as the CPU fault injection seam.

CPU completion is synchronous and performs no device API call. It first verifies
that every retained owned and borrowed tensor and captured parameter or buffer
actually has the admitted CPU device. For production CUDA, require an explicit
captured device index and exact agreement of all retained tensor devices, then
call `torch.cuda.synchronize(captured_device)`. Never use an implicit current
device, mutable `weights.synchronize`, `wait_stream`, configured replacement
device or a successful non-CPU no-op. Reject unsupported or unspecified devices
before work. Do not execute this CUDA branch during construction.

The production CUDA barrier catches RuntimeError and raises
`BackendError(_error_message(error), kind="synchronization") from error`,
preserving the existing synchronization category and original cause. Other
BaseException values and ordered groups retain their identities and structure.
An error injected at the private bound completion seam remains that actual
occurrence. Do not reclassify it merely because the seam represents completion.

Installed Torch 2.7.1+cu128 source was read without importing it. In
`torch/cuda/__init__.py`, `synchronize(device)` selects that device and waits all
its streams. `Stream.wait_stream` orders future work and does not establish host
completion. This source inspection supports the intended code only. Active
capture termination and actual stream/device behavior still need a separate
review and execution release. Cleanup cannot certify an uncertain active capture.

Represent capture termination separately from ordinary unresolved tensor work.
Set a conservative termination-uncertain latch before entering the actual Torch
graph context. Clear it only after normal graph-context exit and successful
enclosing stream/context cleanup prove termination. A failing or ambiguous
context entry, exit or enclosing cleanup leaves the latch set,
even if its body error is separately retained. Check this latch before any
completion API, restoration write, reset, affected disposal or reference release.
Its fresh StateOwnershipError is an actual refused safety attempt. Synchronization
success never clears it, and cleanup cannot force capture termination or query a
mutable current stream to infer it. Keep exact graph, pool, model, input and
output custody and refuse closure until a separate reviewed termination mechanism
exists. CPU controls exercise these private state transitions and recording
handles without entering `_capture` or any Torch graph/context API.

Each cleanup attempt makes one safety barrier for all then-covered unresolved
phases. On failure it attempts no restoration write, graph reset, affected
allocation disposal or reference retirement. Preserve the actual barrier error
once. On success settle all covered obligations without inventing repeated
synchronization calls. Other later phases may create new uncertainty normally.

## Producer references and restoration

Extract only the existing model invocation in `_body` into a small private
producer method. Its production implementation calls the captured model with the
same arguments. The strict CPU test replaces this private producer with a storage
writer. It never calls Linear.forward, FrozenModel._forward, real graph prepare
or a saved method that bypasses a guard. This is a test seam, not a new backend.

Before the producer call, retain exact input tensors and current cache fields.
Use a finally path to retain any changed cache tensors even if the call raises.
Keep the raw output object before accessing `logits` or `past_key_values`, and
keep the raw logits before fallible detach or validation. Capture recurrent and
convolution outputs before layout checks or static copies. Retain temporary
finite masks and reduction outputs as soon as returned. Never clear the old
recurrence/readout list while its work is uncertain. Internal temporaries never
returned by a failed external call are outside this claim.

After a successful completion boundary, retire obsolete outputs and temporaries
while retaining current workspace fields. Successful repeated tokens must not
accumulate history. Keep existing workspace byte assertions truthful, including
the current recurrence, readout, ids and finite-buffer formula.

Before `_restore` writes, establish completion of prior work. Retain source and
destination tensors and mark restoration unresolved before its first copy.
Complete after its final copy before declaring restored storage usable. A
restoration that itself fails must never be retried by outer preparation finally
or cleanup. An earlier model failure may still execute its original finally
restoration after safety succeeds, provided restoration has not already failed.
Preserve the five successful preparation resets and separate reset timing.
Cleanup retries safety and unfinished disposal only. It never retries a token,
preparation, capture, validation, restoration, export, observation, readiness,
origin assignment or publication.

## Caller finalization and compatible direct calls

An ordinary successful direct `_lease` exit completes and settles persistent
custody, preserving the existing direct-lease then release control. Only the
internal `_run_tokens` lease explicitly defers finalization to its caller.
Lexical exit always releases exclusive activity; it does not settle a deferred
borrow or uncertain work. New work rejects an outstanding borrow.

Both `_consume` and `_advance_scratch` finalize after assigning the final cursor,
recording peak storage, validating values and ownership, and assigning any replay
origin opportunity. Keep custody unresolved through every read and final check.
Finalize once before returning a handle or allowing an emitted answer to use the
result. If these post-lease checks fail, latch the exact workspace failed and run
safety-only cleanup with the original allocation retained. `_answer_graph` keeps
its final validation inside its ordinary lease, then finalizes before return.
Paths that never admitted a graph have no graph obligation; do not certify their
separate eager or initialization work through an empty graph finalization.

Preserve Plan 019's unadmitted inert CPU workspaces. Their direct `enter`,
`_restore` and `export`, including export to another scope, keep the existing
storage checks and synchronous behavior. Persistent runtime custody is admitted
through actual `_lease`, not mere `_TokenGraph` construction. An inert object
cannot acquire device authority or close real graph handles.

## Cleanup and ordered errors

On failure, latch the graph unavailable. Direct release of its unresolved input
or output allocation raises a fresh StateOwnershipError. Scope close attempts
graph safety first, then independent safe resources. It cannot claim closure
while graph custody, retained owned storage, graph handles or pools remain.
Keep the captured workspace reachable after mutable `_graph` replacement.

After safety succeeds, settle known-safe durable borrows, then attempt model and
validation graph reset in existing order. Retire each successful handle and pool
once. Retain the failed handle, pool and exact workspace buffers for retry.
Dispose buffers only after both handles retire. Repeated close must not reset a
retired graph, repeat copies, credit tokens or replay historical failure rows.
Preserve every actual repeated error occurrence in chronological order.

Only these existing test functions may change:

1. `test_graph_validation_failure_preserves_ordered_cleanup_errors_and_partial_ids`.
   Inject bound completion failure and arm its failure only inside the intended
   second validation replay failure. Do not fail initial restoration completion.
   Preserve `(7,)`, original parent bits, completed/attempted/emitted counts and
   unsafe primary classification. Initial leaves become classified primary with
   original cause, then the actual synchronization failure. No reset occurred.
   Later safety success may expose reset failures from actual attempted resets.
2. `test_graph_execution_and_ordered_cleanup_failures_keep_live_workspace_owned`.
   Arm uncertainty inside the intended failing replay. Initial consume leaves
   are primary, synchronization and fresh blocked-release StateOwnershipError.
   Scope close leaves are synchronization and another fresh blocked-release
   StateOwnershipError, while unrelated original state may be released. Assert
   zero affected disposal and reset calls before safety. After safety succeeds,
   retained injected reset and candidate-disposal failures appear in that order.
   Remove those faults and confirm final closure without repeating credits.

Use `_error_message` where this unit classifies its completion failure. Preserve
ordinary runtime, OOM, device, interruption and BaseExceptionGroup behavior.
An unavailable observation remains an actual failure. Do not deduplicate errors
by object identity or report failures from calls that did not happen. No edit
to other test bodies, shared fixtures, model arithmetic or broad assertions.

## Storage and accounting

Keep Plan 019 device-qualified full intervals, empty-interval nonoverlap,
adjacency, shared parameter/buffer coverage, snapshot pending/source/handoff
ownership and exact current-operation exclusions. All original scope registrations
must expose captured graph-owned and borrowed tensors after mutable field drift.

Workspace disjointness compares graph-owned candidates against borrowed source
storage and every unrelated owner. Borrowed references must not enter
`workspace.tensors()` as owned tensors or create a false self-alias. A current
allocation may be excluded only where its exact identity and permitted source
relationship justify it. Never exclude an entire scope, model or equal handle.
Distinct workspaces in one scope remain distinct occupied owners.

Count the union of device-qualified storages once using the existing counter.
Borrowed storage still live in an allocation is not charged twice. Orphaned
borrowed storage remains charged until released. Workspace byte totals include
owned workspace storage only. Captured model parameters and buffers remain
shared weight storage rather than being added as workspace bytes. Preserve
public MemoryLedger and snapshot schemas and all cost-window names.

For scopes with admitted graph custody, bind accounting to the captured device
and original retained storage. A changed configured device must not trigger a new
query during graph cleanup. Preserve ordinary non-graph CPU allocator observation,
including the existing mocked allocator-window test. Retire captured observation
state when all admitted graph custody ends, preserving final recorded peaks.

## Guarded CPU proof

The new module first imports `test_cpu_snapshot_runtime`, then reuses its
`storage_only` fixture and full mixed-precision Cache storage writer. Keep all
CUDA, driver, model loading, real model forward and Triton denials. Never replace
a CUDA denial with a fake API. Use inert workspaces, Python recording reset
handles and private bound completion injection. Exercise actual lease,
restoration, export, release, close, `_body` through the private producer seam,
and post-lease caller finalization. Recording Python replay handles invoke the
actual `_body` through the private CPU producer, or `_finite_body` for validation,
so actual `step`, `_replay`, `validate_boundary`, `_run_tokens` and final caller
paths execute. Do not patch `_run_tokens`, `step`, validation or finalization to
bypass the changed path. No actual prepare, Torch capture, CUDA replay, stream,
CUDA graph close or model operation may run. Workspace cleanup with recording
handles checks Python ownership only.

Required controls cover distinct behavior, not a product of unrelated cases:

- Completion failure makes zero restoration writes, resets and affected disposal
  calls. Lexical exit leaves persistent custody and charged retained bytes.
- Capture termination uncertainty rejects before synchronization or any reset,
  write, disposal or retirement. Ordinary safety success cannot clear its latch.
- One successful safety retry settles all covered obligations, permits disposal
  only and never retries any failed work, read, readiness or publication.
- Partial reset success retires exactly once, retains the other handle/pool and
  exact storage, and succeeds on later cleanup without replaying old errors.
- Partial body output, cache and readout replacement, property/detach failures,
  export failure and restoration failure keep exact old and returned references.
- Completion occurs before and after restoration; failed restoration is not
  retried by preparation finally or cleanup. Existing successful reset counts stay.
- Successful repeated producer calls retire obsolete references. Weak references
  prove historical workspace/model/tensor references retire when safe and closed.
- Actual `_consume` and `_advance_scratch` final-check failures after lexical exit
  retain custody. Successful finalization and ordinary direct lease settle once.
- Scope, workspace, weights, model, device, allocation registry and parameter or
  buffer mutation reject work. Cleanup reaches originals and preserves replacements.
- Allowed export and producer identity transitions retain old and new references
  and pass ordinary work; external replacement fails the same boundary checks.
- Retained ownership participates in alias checks and byte unions, including own
  source relationships, separate workspaces, empty/adjacent intervals and orphans.
- Ordered groups, repeated leaves and interruption preserve partial answers,
  unsafe categories, preparation events and exact attempted/completed counts.

## Focused commands and delivery

Use existing core and optional environments only. No install or /tmp cleanup.
Use one optional CPU process serially, CUDA hidden, no plugin autoload, absolute
ignored task-local TMPDIR and cache paths, PYTHONDONTWRITEBYTECODE=1,
PYTHONPATH=src, OMP_NUM_THREADS=1 and LANG=C.UTF-8. Record exact commands,
environment, before/after source pins, elapsed cost, exit and complete logs.

Core Python is `/home/qvost/Projects/emend/.cache/core-env/bin/python`.
Optional Python is
`/home/qvost/.t3/worktrees/emend/emend-pinned-backend/.venv/bin/python`.
Run static checks before optional runtime checks. The required selection is:

```text
OPTIONAL -m mypy --strict --follow-imports=silent --cache-dir=/dev/null src/emend/backend.py tests/test_graph_cleanup_custody.py
CORE -m ruff check src/emend/backend.py tests/test_graph_cleanup_custody.py
CORE -m ruff format --check src/emend/backend.py tests/test_graph_cleanup_custody.py tests/test_backend.py
OPTIONAL -m pytest -p no:cacheprovider tests/test_graph_cleanup_custody.py -q
OPTIONAL -m pytest -p no:cacheprovider tests/test_backend.py -k 'test_graph_leases_keep_snapshots_readouts_and_other_scopes_independent or test_graph_lease_rejects_overlap_foreign_and_released_handles or test_graph_state_reductions_run_only_during_preparation_and_at_boundaries or test_graph_close_attempts_both_resets_and_retains_buffers_until_retry or test_graph_validation_failure_preserves_ordered_cleanup_errors_and_partial_ids or test_graph_feedback_failures_preserve_partial_ids_and_input_counts or test_graph_failed_warmup_counts_unknown_completion_and_restores_before_cleanup or test_graph_preparation_reset_failure_retains_known_forward_counts or test_graph_execution_and_ordered_cleanup_failures_keep_live_workspace_owned or test_graph_partial_transfers_keep_every_allocation_registered' -q
OPTIONAL -m pytest -p no:cacheprovider tests/test_cpu_snapshot_workspace.py -q
git diff --check
```

The legacy selection has ten functions and sixteen static parameter cases. It
uses the existing host graph fixture only. Exclude all three tests that call
Torch's actual graph/context APIs under mocked CUDA, including the captured-pool
context tests. Read and preserve them, but use strict recording handles for new
pool-retention proof. Do not run an unchanged whole backend, snapshot, study or
assay suite. Run the required workspace module once on final changed production
bytes, distinct from historical Plan 019 evidence. Recheck only when subsequent
changes affect its concerns. Keep known cache-provider warnings explicit.

Leave the three-file implementation patch unstaged and uncommitted. Supply full
final files, every addition/hunk, exact hashes and patch identity, REPORT, HANDOFF,
complete command receipts/logs, environment, costs and all failure history.
Verify unchanged pins, exactly two existing test function changes, no remaining
optional process, and no other file modifications. Terminal worker is read-only.

Acceptance requires complete coordinator reads, actual-path tracing, independent
final review, focused final-byte checks and reviewed coordinator documentation.
Integrate only accepted bytes, inspect scoped staged hunks and whitespace, then
make one coherent commit and normal push. No whole-branch merge or tests-only
acceptance. Stop for source/scope/guard/comparison/custody/tool issues, any actual
device or real model operation, unknown retained ownership, or two verification
failures after one focused correction. Preserve the frozen patch and failures;
only a new coordinator task may resume work after a terminal stop.

## Limits and subsequent work

`FrozenModel.close` still clears its model after failed synchronization. Eager
and initialization clones, the first eager graph token, general eager outputs
and loader `model.to_empty` cleanup need separate custody corrections. This unit
cannot release actual CUDA, active capture or those excluded paths. Arbitrary
external mutation, unreturned internal temporaries, unbounded exception groups,
physical artifact durability, process death and final close are not universally
certified. Preserve incomplete terminal and failed observations.

Full parity remains failed at 33/40 pairs and 41/48 comparisons. Lifecycle and
mutation remain unreached. Fresh roles, resource fit, verified execution, frozen
quality, representation and learned gates remain incomplete. The 480 planned
requests remain unattempted. Frozen limits and historical failures remain.
This design and its CPU construction cannot complete the FULL objective.

## Independent design review

A fresh read-only reviewer read the complete 2,874-line backend, architecture,
ownership, Plan 020, strict CPU guard and storage writer, graph tests and actual
storage consumers. The final 392-line draft was approved at SHA-256
`5e6c94fd67ab980ac5ca1d523ef048fc4da5a97883f53a667642c36609afa462`.
All eight source pins matched before and after review. Corrections made capture
termination fail closed, specified permitted tensor identity transitions,
preserved synchronization categories and required proof through actual callers.
The reviewer confirmed the three-file scope, two named existing-test changes
and ten-function, sixteen-case legacy selection. No tests, runtime imports or
device operations ran during review. Implementation and scientific acceptance
remain separate.
