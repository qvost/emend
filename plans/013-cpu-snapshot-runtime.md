# Plan 013: Save and materialize canonical snapshots on CPU

## Status and authority

Proposed against root `36bb51a4d02ab696f4320bc4da7f26a725cb1415`,
12 December 2026. Priority P1, effort M, risk HIGH at ownership transfer.
Dependencies are Plans 006, 008 and 010. The coordinator owns review,
implementation dispatch, integration, commits and pushes. No executor is
assigned by this plan. The user waived Plannotator and routine approval.

The design passed independent review. This plan defines one CPU implementation
milestone. It grants no model command, CUDA operation, scientific release or
assay eligibility. The coordinator dispatches the reviewed four-file scope.

## Problem and intended result

Plan 008 copies exact CPU payloads and retains partial storage. Plan 010 binds
backend allocations to canonical replay origins. The two implementations have
no checked storage handoff. `ReadyCopy` exposes no payload, backend allocations
cannot import it, and scope accounting cannot see copier-owned partial imports.

Add explicit backend save and materialize operations. Saving a validated,
stamped replay produces an opaque snapshot handle. Materializing that handle
creates fresh scope-owned state through the existing copier. It performs no
forward and preserves the saved origin. A CPU storage fixture must exercise
the complete path through `StateBackend`, including forks, mutation and close.

This is the next runtime boundary. Automatic lookup, first-demand orchestration,
study and assay callers, physical report formats and CUDA support need later
units. Plan 012 separately owns encoded study publication.

## Source binding and inspected evidence

The root was clean at the revision above. The planning inspection read
`context.py`, `_replay_origin.py` and `_snapshot_tensors.py` completely. It
traced backend allocation, origin, ledger, fork, mutation and disposal paths,
the study setup/deletion call sites, and the relevant CPU test fixtures.
Unchanged model loading and graph implementation are not runtime evidence.
The executor must read all four implementation files end to end before editing.

| File | SHA-256 before implementation |
| --- | --- |
| `src/emend/backend.py` | `af2475e0c4c32bb7e23256d12dc74e945e5d725341fb75f7199b4d89a88b7017` |
| `src/emend/_snapshot_tensors.py` | `a45649728e2ee77c41056cc93cc34e0efe04d01c9a6f6fcad3b48b3b7f94842a` |
| `tests/test_backend.py` | `874264f2656de460a912e5e2fd6d25e368c74d84fb7d7b012f64f19ce95e153d` |
| `tests/test_snapshot_tensors.py` | `ea175ecbe9c36d2a277c432d3273ce4cfc28ac8ab60bd211697ab298bdb6652e` |
| `src/emend/context.py` | `2c1a9359da8702531ec2c03368ee2c601e906cd2def1953d990d882ac48f28a7` |
| `src/emend/_replay_origin.py` | `534071c7ea1ae48fa2511cb9b6b0af374dc70f3d32c02b951a9b6d044484d1d1` |
| `src/emend/study.py` | `11fa64a6a29d2b92690d8d9a533942e05d0a98ae6ff0cc87b40c52ff0dd2e9ca` |

Current anchors are `StateBackend._register` at `backend.py:877`,
`_owned_bytes` at 904, `bind_origin` at 1058, `validate_origin` at 1077 and
`release` at 1446. The copier registers before allocation at
`_snapshot_tensors.py:399`, validates completion at 478, acknowledges at 510,
and retains ready-source leases at 325 and 332. Its CPU payload validator also
checks full BF16 logits, exact storage extents and byte-range overlap. Backend
structural validation alone does not establish those guarantees.

The immutable scalar contract is
`artifacts/backend/exact-snapshot-policy-v1/policy.json` in
`/home/qvost/.t3/worktrees/emend/emend-pinned-backend`. Its SHA-256 remains
`dbaa790088107f4d85d2f137bb88d445917e73f199d93b8afe9accc0d193e15f`.
It requires first completely successful canonical demand, one context and at
most four revisions, complete validation and post-observation before readiness,
no fallback or retry, and no lookup/copy/forward/replacement for no-op deletion.
That package remains scalar evidence only and still authorizes no execution.

BLANK backend searches for `tensor snapshot ownership` and `replay cache copy`
returned no matching blocks. Discovery for `private Python tensor snapshot
ownership transfer` returned no supported matches. The existing reviewed copier
and ownership contract supply the implementation mechanism. No external block
is selected and no dependency is added.

## One concrete interface

Keep the snapshot owner and opaque handle in `backend.py`. This owner manages
actual storage and origin checks. Do not introduce another generic registry or
a second tensor copier. The proposed private backend interface is:

```python
SnapshotOwner(source: SealedSource, *, base_origin: ReplayOrigin)

StateBackend.save_snapshot(
    state: StateHandle,
    *,
    snapshots: SnapshotOwner,
    revision: Revision,
    expected: ReplayOrigin,
    post_observation: Callable[[], None],
) -> SnapshotHandle

StateBackend.materialize_snapshot(
    snapshot: SnapshotHandle,
    *,
    snapshots: SnapshotOwner,
    revision: Revision,
    expected: ReplayOrigin,
    post_observation: Callable[[], None],
) -> StateHandle

SnapshotOwner.release(snapshot: SnapshotHandle) -> None
SnapshotOwner.ledger() -> SnapshotLedger
SnapshotOwner.close() -> None
StateBackend.snapshot_ledger() -> SnapshotImportLedger
```

Define one immutable `SnapshotOperationLedger` per registered save/import. Its
fields are `serial`, `kind`, `origin`, `status`, `copy`, `transferred_bytes`,
`windows_ns` and `errors`. `kind` is `save` or `import`; `status` is `pending`,
`ready`, `moved`, `failed` or `released`. `copy` is the existing immutable
`CopyLedger`, `transferred_bytes` is `ByteCounts`, and `windows_ns` is an ordered
tuple of stage-name/nanosecond pairs. Errors use the existing `CopyFailure`
value. Record a window in a finally path so failed work retains its duration.

`SnapshotLedger` contains `operations`, `live_revisions`, `live_bytes`,
`partial_bytes`, `peak_owned_bytes`, `source_leases`, `lent_copies`, `closed`
and `errors`. `SnapshotImportLedger` contains `operations`, `live_bytes`,
`partial_bytes`, `transferred_bytes`, `peak_owned_bytes`, `closed` and `errors`.
The operations tuples retain cumulative CopyLedger counters after disposal.
The import ledger's transferred bytes are cumulative; its live/partial bytes
count only copier/handoff storage not yet fully in ordinary allocation custody.
Existing `MemoryLedger` and study result shapes remain unchanged. Extend the
existing memory calculation to include new scope-owned partial imports.

`SnapshotHandle` is frozen and owner-bound. It carries no Cache, Tensor,
SourceView or mutable container. Reject forged equal values by registered object
identity, as the existing copier does. The owner stores the checked origin
internally. A handle from another snapshot owner is always foreign.

The owner constructor resolves `source.retained_tokens(source.base)` and checks
all source, revision, cursor and token-digest fields of `base_origin`. It binds
the source and the execution-pin and raw-attestation digests for its lifetime.
Each operation independently resolves `source.retained_tokens(revision)`, which
validates the canonical revision, and reconstructs the expected origin using
those bound execution digests. Reject a mismatch before allocation or copying.
Preserve Plan 010's compact origin encoding and exact attestation semantics.

The owner permits at most four reserved revision entries, including pending
saves. A second save of an existing revision is an error before copying. It
does not return an implicit hit or replace storage. Closing or failed owners
admit no new operation. A failed save or import latches the owner for cleanup.
No automatic lookup interface belongs in this milestone.

## Save, copy and transfer paths

The following diagram is a proposal, not an observed implementation result.

```mermaid
flowchart LR
    A[Validated stamped backend state] --> B[Registered snapshot operation]
    B --> C[Existing CopyOwner save]
    C --> D[Opaque acknowledged snapshot]
    D --> E[Registered scope import through CopyOwner]
    E --> F[Checked move into scope allocation]
```

### Save a snapshot

1. Require CPU scope and live weights, no workspace lease or active copy
   operation, a non-scratch state, normal structural validation, and the exact
   canonical origin. Resolve original retained IDs through the bound source.
   A consumed, mutated, released, foreign or unstamped state fails before copy.
2. Register a snapshot operation and its `CopyOwner` before calling `stage`.
   Give each independently disposable save/import its own copier instance of
   the existing implementation. The operation retains that instance even when
   `stage` raises before returning `PendingCopy`, so its registered slots remain
   discoverable through ledger and close. Preserve its cumulative costs later.
3. Acquire an explicit source-allocation lease before constructing SourceView.
   The source view remains entirely inside backend code. The lease blocks
   release, close and any mutation of that allocation through completion,
   full validation and post-observation. It also holds a strong source reference.
4. Call the existing stage, complete and acknowledge sequence. Recheck the
   canonical revision and expected origin after post-observation, before
   publication, so callback-induced source drift cannot stamp old work. Publish
   the opaque snapshot handle only after all three return successfully. Retain
   the complete origin alongside the ready reference. Do not bind a snapshot
   from an arbitrary caller-supplied SourceView or question scratch allocation.
5. Settle the source-allocation lease exactly once when success or cleanup
   establishes safety. Failed uncertain copies retain the lease and all source
   and destination references. They stop dependent snapshot work.

Saving must leave the source unchanged. All 96 fields, independent full readout,
fresh cache/layer containers and all 26 cursors must pass the existing exact
copier validation. A complete saved payload occupies 25,755,648 state bytes and
64,000 readout bytes. Four payloads occupy 103,278,592 bytes in memory.

### Materialize independent backend state

1. Check the exact owner-bound snapshot handle, ready state, canonical revision
   and expected origin before work. Require the CPU device and an unleased live
   backend scope. A context snapshot is never a foreign StateHandle.
2. Register an empty destination `_Allocation` and its import operation before
   calling copier stage. The allocation must not be returned to the caller yet.
   Copy from the opaque ready reference using the existing copier. Its existing
   ready-source lease protects the snapshot through completion and comparison.
3. Complete and acknowledge the destination copy. Post-observation runs while
   the destination is still internal and fully counted. Its failure returns no
   handle, performs no replay fallback and cannot publish a stamped allocation.
   The copier settles its ready-source lease during `complete`, before
   acknowledgment. Keep the snapshot owner's operation guard active throughout
   post-observation and transfer so callbacks cannot release or close the source.
4. Recheck the canonical revision and expected origin after post-observation.
   Use the single checked ownership transfer below to move acknowledged
   destination storage into that registered allocation. Run normal backend
   validation and the copier's complete-payload checks at the adoption boundary.
   Compare the trusted stored origin to the independently expected origin.
5. Only after transfer and validation succeed, store the snapshot's existing
   origin and return a fresh StateHandle. Never set a replay-token marker or
   relax `bind_origin`. Snapshot import is a distinct provenance-preserving path.
   A later `fork` remains unstamped and owns independent scratch storage.

### One checked ownership transfer

Extend the existing copier with one private move operation, named
`CopyOwner._move_ready(ready, *, scope, state) -> None`. Its only receiver is
the backend's already registered empty allocation. Resolve circular imports
with typed imports and a local runtime import if necessary. Do not return a
payload or accept an arbitrary receiver callback.

The move verifies the original ready object and READY state, no borrowers or
outstanding source lease, and a live CPU backend allocation whose registered
import operation names this exact destination CopyOwner. A context snapshot
owner cannot move its saved payload directly into a scope. It must first copy
into that scope's independently registered destination copier.

Keep a handoff record in the destination allocation before touching references.
The donor owns every slot until complete cache/readout references are installed
in the destination. Then invalidate its pending, receipt and ready references
and remove its live payload ownership. Preserve allocation/copy totals and its
historical peak. The receiving scope owns the storage after the move and can
release or mutate it independently of the context snapshot owner.

No observation, user callback or model call runs during the move. Reentry into
lifecycle operations is rejected. On interruption or failure, the handoff record
must identify whether the copier or allocation owns each reference. Keep every
buffer visible and counted. Before donor invalidation, discard destination
aliases and clean up through the donor. After donor invalidation, clean up
through the registered backend allocation. Do not leave a mutable alias in a
retired copier, including in payload, slot and source records. Do not return a
partially adopted handle. Tests inject a failure on both sides of donor
invalidation and check each donor reference after success.

## Accounting, leases and failure behavior

Count state and readout storage by unique byte intervals across backend
allocations, active destination copiers and handoff records. This prevents both
hidden pending imports and double counting during reference transfer. Include
every partial destination before its handle can return. Context snapshot
storage belongs to SnapshotOwner and is counted separately. Its ledger must
not report zero while an import retains a lease on a saved payload.

Retain allocation attempts/attempted bytes, storage actually returned, copy
attempted/confirmed/unknown bytes, partial/live bytes, completed saves/imports,
bytes moved to scope custody, lease counts and ordered errors. Keep state and
readout splits. Preserve all totals after release and transfer. An acknowledged
import increments its completion count once. Duplicate completion or release
cannot copy again, transfer twice or credit work twice. These operations leave
all physical input, attempted-input, preparation and emission counters unchanged.

Record save/import/validation/post-observation/release windows and each owner's
owned peak. A transfer changes custody, not allocated byte volume. A scope
peak must include its pending import at the point of maximum overlap. Context
closure requires zero snapshot storage and zero source/import leases. Scope
closure requires zero state, readout, workspace and partial-import bytes.
Shared weights cannot close while any registered snapshot owner remains live.
Register the owner with the shared weights at first save/import, bind it to that
exact weights object, and unregister only after safe context close. Reject use
with a different weights object before any copy.

Latches must be set before formatting an exception. Reject lifecycle reentry
during copying, acknowledgment and transfer. Allow read-only ledger observation.
Mutation and disposal guards must cover replay initialization/continuation,
fork, answer scratch advancement, graph export, release and close as applicable.
No CUDA path becomes available through these changes.

On failure, return no snapshot or state handle and preserve the prior accepted
state. Latch dependent snapshot work and the affected scope against further
materialization or execution. Inspection and safe cleanup remain possible.
Attempt every independently safe cleanup and preserve primary then ordered
cleanup failures. A safe cleanup failure with zero bytes is still an error.
Uncertain completion keeps storage and leases registered until safety is proved.
Do not clear those registrations merely because an operation raised or close
was attempted. Failed saves remain observable through snapshot and source-scope
accounting after an attempted source-scope close. Existing Plan 010 provenance
invalidation stays intact.

## Four-file implementation scope

| File | Responsibility |
| --- | --- |
| `src/emend/backend.py` | Concrete SnapshotOwner and handles, explicit save/materialize methods, source leases, scope import accounting, shared-weight lifetime registration and cleanup. |
| `src/emend/_snapshot_tensors.py` | One checked ready-copy move and its custody bookkeeping. Reuse the existing copy and validation implementation. |
| `tests/test_backend.py` | Full backend save/materialize path with actual CPU payloads and small storage-only doubles. |
| `tests/test_snapshot_tensors.py` | Move identity, custody, interruption and donor invalidation controls. |

Keep context/source encoding, replay-origin value, study, assay, methods,
configuration, package exports, dependencies, lockfiles, codec/store and retained
scientific artifacts unchanged. Do not modify existing float32 readout fixtures
to conceal the copier's BF16 policy. Add a dedicated CPU storage fixture with
BF16 `(1, 1, 32000)` logits. Its tiny CPU test module is a double, and no real
model/configuration constructor, weights, tokenizer or scientific task runs.

## Focused verification

Name every new backend case with `cpu_snapshot_runtime` in its test name. Use
the pinned Cache and FLALayer classes and actual full-size CPU payloads. Keep
the registration-only Triton driver denial, zero benchmark-call assertions and
uninitialized-CUDA assertions from the existing CPU fixtures.

Required behavior checks are:

- A stamped canonical replay saves, then materializes into two separate scopes.
  All 97 raw tensor byte comparisons and all 26 cursors agree, including signed
  zero. Cache/layer/container identities and storage intervals are disjoint.
  Mutating or answering a fork, releasing a scope and later rematerializing
  preserve the saved snapshot. Successful imports retain the expected origin;
  scratch and consume results cannot acquire a replay stamp.
- Foreign/forged/released handles, changed source/revision/cursor/token digest,
  execution pin, raw attestation, missing readout, scratch source, wrong logits
  dtype, extra metadata and aliased storage fail before publication. Explicitly
  reject a fifth reserved revision and a second save of the same revision.
- Saving and import failure at allocation, copy, completion, validation,
  post-observation and both transfer custody boundaries return no handle. Keep
  actual attempted/returned/confirmed/unknown bytes and the previous state.
  Check that stage failure before PendingCopy returns remains discoverable.
- Source release/close/mutation and snapshot release/close during an uncertain
  destination copy cannot hide storage or settle a lease early. A repeated safe
  cleanup settles each lease once. Faulted cleanup preserves ordered errors and
  stops dependent work. Include a throwing exception `__str__` and lifecycle
  reentry through post-observation.
- Full copy costs survive transfer and state release. Physical forward and
  preparation counters do not change during save/materialize. Scope/context
  peaks include pending copies. At the overlap boundary, the sum of the context
  and scope live-byte ledgers equals the distinct resident storage. Safe
  closure yields zero ownership, while shared close with a live registered
  snapshot owner fails. CPU guards reject a non-CPU destination without device
  discovery or CUDA allocation.

Run these exact commands from the implementation worktree. The interpreter
paths identify existing environments and are not installation instructions.

```sh
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
PYTHONPATH=src OMP_NUM_THREADS=1 \
/home/qvost/.t3/worktrees/emend/emend-pinned-backend/.venv/bin/python \
-m pytest -p no:cacheprovider tests/test_backend.py \
-k cpu_snapshot_runtime -q
```

```sh
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
PYTHONPATH=src OMP_NUM_THREADS=1 \
/home/qvost/.t3/worktrees/emend/emend-pinned-backend/.venv/bin/python \
-m pytest -p no:cacheprovider tests/test_snapshot_tensors.py -q
```

```sh
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src OMP_NUM_THREADS=1 \
/home/qvost/.t3/worktrees/emend/emend-pinned-backend/.venv/bin/python \
-m mypy --strict --follow-imports=silent --cache-dir=/dev/null \
src/emend/backend.py src/emend/_snapshot_tensors.py \
tests/test_backend.py tests/test_snapshot_tensors.py
```

```sh
PYTHONPATH=src /home/qvost/Projects/emend/.cache/core-env/bin/python -m ruff check \
src/emend/backend.py src/emend/_snapshot_tensors.py \
tests/test_backend.py tests/test_snapshot_tensors.py
```

```sh
PYTHONPATH=src /home/qvost/Projects/emend/.cache/core-env/bin/python \
-m ruff format --check src/emend/backend.py src/emend/_snapshot_tensors.py \
tests/test_backend.py tests/test_snapshot_tensors.py
```

```sh
git diff --check
```

Run the two pytest selections in separate processes because combined Triton
registration isolation is unverified. The copier suite changes in this unit,
so its focused full module is necessary. Do not rerun the unchanged backend,
study or assay suites. Deliver every changed hunk, exact commands/exits, selected
case counts, warnings and SHA-256 identities uncommitted. The coordinator
independently reviews and verifies before one coherent milestone push.

## Later causal integration and scientific gates

A later context runtime must call this boundary on the first completely
successful canonical demand for a missing origin. Save before question scratch
mutation. Publish the lookup key only after full save validation and successful
post-observation. Do not precompute future revisions, select hits from answer
quality, reuse across contexts, silently fall back or retry after copy failure.
Keep one context and at most four revisions resident, close it before changing
contexts, and stop dependent schedules after failed context work.

Admission still handles repeated or empty deletion first. If the target equals
the accepted revision, perform no lookup, copy, forward or state replacement.
Retain all semantic requests separately from attempted hit/miss classification,
represented tokens and actually executed inputs. The scheduled 128 misses and
352 hits remain a complete-success hypothesis, not observations. This unit adds
no public lookup or study/assay request rows and does not claim those counts.

CUDA support needs a separately reviewed source-bound release. It must prove
completion ordering, independent canonical recomputation with reuse disabled,
all payload bytes/cursors, continuation and workspace isolation. It also needs
complete parity coverage, fresh numerical preflight and replay, a fresh 18-role
bundle, measured simultaneous residency/copy/compilation/time fit, bounded full
success and failure publication, and a reviewed execution milestone push before
assay admission. The scalar package and CPU fixtures establish none of these.

Keep the approved Python recurrent architecture, model, task fixtures, splits,
schedules, scoring, quality thresholds, EOS, answer bound and resource limits.
The full parity failure remains failed. Lifecycle, mutation, v1/v2 quality,
representation and learned gates remain unresolved. Future learned-cost claims
still require tuned efficient replay and justified quality and numerical policy.

## Stop conditions and acceptance

Stop for unexpected source drift, a required fifth implementation file,
unrepresentable transfer custody, hidden storage, a source lease that cannot be
settled safely, a need to weaken origin or payload checks, unavailable tools,
or two failures after a focused correction. Report the concrete blocker.
Do not add a second copier, expose mutable snapshot payloads, widen the CPU
device guard or change scientific policy to make the unit pass.

Acceptance requires the functional backend path, complete partial accounting,
checked single transfer, lease-safe cleanup and the focused checks above.
No test or implementation has run under this plan yet. No model release or
scientific completion follows from accepting this milestone.

## Coordinator design review

The independent read-only review checked every source hash and found no
blocking design issue. The coordinator made three acceptance checks explicit.
The snapshot owner's guard survives the copier's earlier source-lease release,
a move clears all donor payload, slot and source aliases, and failed saves
remain visible after an attempted source-scope close.

The reviewer rechecked the clarified design at SHA-256
`88de2710bb75b56de0e036240d1a3af1596f8753e348752f95ef4136042f4ceb`
and found no blocker or contradiction. Plan 011 introduced no relevant source
drift. These are implementation requirements. No CPU runtime result, causal
orchestration, CUDA support or scientific eligibility follows from this review.
