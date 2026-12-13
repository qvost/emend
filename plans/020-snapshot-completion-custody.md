# Plan 020: Retain snapshot sources through completed runtime checks

## Status and authority

Planned at c4dd123165b3e46ec7e1339d889e6db77f12679e on 13 December 2026.
Priority P1, effort L, risk high at completion, lease and custody boundaries.
Plan 019 passed final source-bound independent review, focused verification and
a normal push. Fresh source-bound independent design review approved this plan
before implementation dispatch. Implementation acceptance and any model release
remain separate.

The user authorizes implementation, focused verification, independent reviews,
coherent commits and normal pushes without Plannotator or routine approval.
The coordinator owns plans, the index, review, integration, commits and pushes.
An executor receives only the explicit four-file scope after design approval.

This unit adds private completion ordering and source custody on guarded CPU
fixtures. Keep CPU admission, payload layout, synchronous operation semantics,
model arithmetic, scientific schemas, frozen limits and all model releases
unchanged. No CUDA, driver, real model, config, tokenizer, checkpoint, capture,
replay, stream or graph cleanup operation is authorized. This plan cannot make
the existing graph or shared-model cleanup safe for uncertain device work.
Those paths need a separate correction before any device admission.

## Cause and intended result

At the current source, save_snapshot validates tensor values before registering
the operation and source lease. A failure before the first copier record would
have no tracked producer obligation. CopyOwner.complete marks copying safe,
then performs validation reads, and releases its saved-source borrow before
observation and final runtime checks. Final import validation can fail after
donor records have been retired. These are distinct completion boundaries.

Register source custody before producer or value work. Bind each runtime
operation to its exact weights object, model object and CPU device. Track an
unresolved completion obligation before work that may read or write tensors.
Establish completion before confirming copied bytes, issuing a receipt,
settling a source lease, committing transfer or publishing a handle. A failed
operation remains failed even when later cleanup establishes safe disposal.
Cleanup retries safety and disposal only. It must not retry validation, copy,
observation, import, save, origin assignment or publication.

CPU is synchronous, so the production CPU completion path performs no device
call. Tests inject uncertainty through a private bound method. This construction
does not exercise CUDA or establish a future CUDA completion implementation.

## Source binding and required reads

Base commit is c4dd123165b3e46ec7e1339d889e6db77f12679e. Verify all ten
source pins below in the prepared worktree. Run git diff c4dd123..HEAD on these
paths, pyproject.toml and uv.lock. Source drift, a dirty baseline or an existing
target test requires a stopped report. Other reviewed plan documents may follow
the base. No implementation starts before independent design approval.

| File | SHA-256 |
| --- | --- |
| src/emend/backend.py | 4e24f4ddedc2c2b59bd79d1200b21dc1916a82e6b166386bb7b916914a26cf5e |
| src/emend/_snapshot_tensors.py | ff191d8a986268e3d662a3ba6fe6de687272ed6a45bf0f06ca38e7455e32a0e8 |
| tests/test_backend.py | b8bb1ba4ce9bb4799802db500f329e987079eab2528eecdad16350b472ecbd8f |
| tests/test_snapshot_tensors.py | 729624ae6c7b72eba51f8acd1a4bfda42ba02c77bd03fb0122dc7d45b651c1b0 |
| tests/test_cpu_snapshot_runtime.py | 2f2fc70df93a655e039edfbd256f131cda063b334c249ccbb55a7c2e9a410eb9 |
| tests/test_cpu_snapshot_workspace.py | 06bec934152ad2dd6239446fd666f15c2120f7dabfea5ef1b4a16dfc2233f66c |
| src/emend/_cpu_snapshot_runtime.py | 5bc0f1a023445914eb53ec6002e8aa984e130efe237c99d1b1a4a1fa81a9d357 |
| src/emend/_cpu_snapshot_artifacts.py | 48e0d3385a7e33ea717e1679b2be79625e88d45f4094e05cdd31c333508ab674 |
| docs/architecture.md | 6a8ee2eed12c35a5f8ba6472c8479fe08d3f58e8102167b03ef30dd088c37113 |
| docs/ownership.md | 1a6c75aa5af06ea97fe007b82349e89d3ddc7d98b6cd8dae3373db3e8f146a64 |

Before implementation, read the complete editable files, this plan, Plans 008,
013, 014 and 019, docs/architecture.md and docs/ownership.md. Read the guarded
CPU fixture and the operation serialization consumers. Follow the actual save,
import, copier, observation, transfer, error-accounting and cleanup paths.
No file may be edited after a search-window-only read.

Existing mechanisms to preserve:

- SnapshotOwner._register installs the exact copier._runtime_operation.
  Operations appear in both scope and context registries. Match object identity.
- CopyOwner.stage captures its exact runtime operation before fallible work,
  registers each returned slot before charging and checks pointer identity and
  destination ownership before a copy attempt. Preserve that captured binding.
- Plan 019 enumerates context operations and retained revision operations with
  object-identity deduplication. It follows retained copier source records and
  payloads, validates the source snapshot again after observation and preserves
  runtime registration at both handoff custody checks. Keep these protections.
- CopyOwner._settle confirms each returned slot at most once, using its
  confirmed flag. Copy completion and validation completion are separate facts.
- CopyOwner._borrow increments the actual source record's borrowers. Context
  lent_copies already reports that count. Do not invent an unreported borrow.
- _move_ready requires its inner copy borrow to have settled, checks both
  custody boundaries and retires donor records when allocation custody commits.
- Scope and context failure latches prevent further work. Existing cleanup
  preserves primary and repeated cleanup failure occurrences in order.
- Scientific operation serialization has exactly serial, kind, origin, status,
  copy, transferred_bytes, windows_ns and errors. Window names are save, import,
  stage, validation, post-observation, transfer and release. Keep this interface.

BLANK registry search for copy completion leases found no backend block.
Discovery for synchronous tensor copy source lease completion found no matching
mechanism. The inspected existing copier and runtime provide the needed paths.
No dependency, external package or alternate backend is selected.

## Exact editable scope

One isolated executor may edit only:

- src/emend/backend.py, private bound completion, outer leases and their callers.
- src/emend/_snapshot_tensors.py, integration with its exact runtime operation.
- New tests/test_snapshot_completion.py, guarded CPU controls.
- tests/test_backend.py, only the truthful context lent_copies assertions in
  test_cpu_snapshot_runtime_guards_survive_complete_and_overlap_is_counted and
  test_cpu_snapshot_runtime_uncertain_stage_is_discoverable_after_scope_close.

The observation assertion currently expects zero. The outer runtime borrow
makes it one. The import copier's borrowed_sources remains zero after its inner
copy borrow settles. During uncertain copy completion, the existing inner borrow
is still live, so adding the outer borrow changes that context assertion from
one to two. Preserve these phase-specific counts and all existing guard
assertions. No other existing-test edit is authorized.

All other files, plans and historical artifacts are read-only. The coordinator
updates documentation and integrates accepted files. Do not stage, commit,
push, create a PR, install, clean up historical files or start another worker.

## Bound completion and custody

Use small private typed helpers on the existing runtime operation. Do not add a
second copier, public callback, generic scheduler, stream abstraction, alternate
transfer route or public asynchronous API. Retain the operation's exact weights,
model and admitted CPU device at runtime admission. Keep strong references while
any obligation or source borrow remains live.

Keep SnapshotOwner._register as structural registration. Add a distinct private
runtime admission step during actual save/import assembly, after the scope,
copier and source or destination allocation are attached, before any producer
completion or tensor value work. That step captures the exact weights, model,
CPU device, scope, context, copier, allocation and leases for work and cleanup.
An actual runtime operation cannot start work or publish without admission.

Plan 019 storage controls also register inert operations, then attach a copier
and scope without running save/import. They must remain visible to ownership
enumeration and retain cleanup of their actual copier storage. Do not treat
structural registration alone as immutable runtime admission. Unadmitted inert
operations cannot publish a runtime result. Standalone CopyOwner and its direct
move fixtures keep their existing path.

For an admitted operation, mutable reference changes reject work and publication
while cleanup still reaches the captured copier, allocation and leases. Do not
follow a replacement into cleanup or silently lose the originally admitted owner.

Storage enumeration must also follow the captured admitted copier and the outer
saved-source payload and source record after the inner copier borrow settles.
These retained references remain visible if a mutable copier or registry entry
changes. Preserve retained revision enumeration and deduplicate by object
identity. During a destination's own check, exclude only its exact destination
copier or allocation. Its retained outer saved-source storage remains occupied
source storage, including when the current operation supplies that reference.

Retire strong captured model references only after the operation has no live
payload, operation-owned allocation custody, copier record, unresolved phase
or lease. A successfully moved import becomes an ordinary scope-owned allocation.
It does not keep import-operation custody alive or prevent SnapshotOwner.close.
Independent imported states may remain usable after context closure. Their scope
and shared weights retain ordinary ownership. Closed owners retain historical
operation objects, so an unused binding must not keep model storage alive after
its own custody ends. A ready snapshot retains its binding until release.
Include a guarded CPU weak-reference or equivalent retirement control without
adding a public ledger field.

Every work or publication boundary must reject a foreign copier, changed scope,
context registration, weights identity, model identity or configured device.
Check admitted identity before value comparisons so existing registration
failures retain their ordering. At each final import boundary, registration,
exact-slot and storage-alias checks precede the added raw-bit comparison under
the tracked value-read obligation. Ownership failures retain their existing
error and ordering. Complete the comparison before custody commits. Do not
replace identity with equal values or a serial number. CPU checks must inspect
actual retained tensor devices as appropriate and must not call CUDA,
FrozenModel.synchronize, a driver API or a real model method.

Before borrowing a saved snapshot, compare its retained binding with the new
import's exact weights, model and device binding. Capturing a replacement model
on a new operation must not legitimize an old-model snapshot. A ready save can
outlive its source scope. Validate that save through the registered context,
retained binding and live copier record, without requiring its historical
source scope to remain registered. The current import scope must be live.

Cleanup uses the immutable admitted CPU binding and retained objects. A later
mutation of weights.device must not redirect cleanup or trigger a device call.
Do not infer safety from mutable settings, an empty record registry, operation
status, successful copy confirmation or the absence of a ready handle. Invalid
actual storage or unknown custody must remain retained and fail closed.

Mark an obligation before the first potentially fallible tensor read or write
in each phase. Clear it only after that phase's completion succeeds. Do not
erase confirmed copy bytes when validation becomes uncertain. Retrying safety
must not double-confirm slots or repeat a successful phase completion. Use
existing allowed accounting windows. New private phase state does not change
the serialized ledger schema or add window names.

The production default CPU completion is synchronous and inert. Test it by
patching a private operation method, not by exposing a new runtime callback or
changing scientific admission. Preserve standalone CopyOwner behavior when
_runtime_operation is None, including its existing completion hook and states.

Keep CopyOwner._settle as the sole authority that calls its existing _completion
copy hook and credits returned slots. Existing runtime controls replace that
hook inside _copy or complete and expect cleanup to retry it after failure.
Do not invoke it through a second bound layer or replace it with a new hook.
record.safe continues to describe copy safety. Runtime producer, source-value,
comparison, observation and final-check obligations are private separate state.
A bound record's failure classification, release, acknowledge and stage-exception
source settlement must also respect unresolved runtime obligations. record.safe
being true must not erase uncertain validation, produce a receipt or permit
source disposal. Standalone failure states and existing direct _move_ready
fixture behavior stay unchanged.

## Required order

1. Save performs structural ownership, availability, canonical-revision,
   duplicate and four-revision checks first. Obtain the exact complete source
   allocation without tensor value reads. Register the operation, immutable
   binding and source lease through runtime admission before producer
   completion or value validation.
   Set active guards before those phases. Mark producer completion unresolved
   before attempting it. On failure, retain the lease even with zero records.
   No allocation or copy attempt follows a failed producer phase.
2. Run initial source value and origin validation with a tracked validation
   obligation. Establish completion before allocating a destination. The lease
   remains active. A validation exception cannot imply safe release by itself.
3. In the existing copier, track source validation, copy work and copied/source
   byte validation in their actual order. Copy completion must succeed before
   returned slots are confirmed. Source validation in stage must complete before
   the first destination allocation or copy, including for an import. Mark
   validation unresolved before finite or equality reads. Establish completion
   before creating CopyReceipt or settling the copier's source borrow. Preserve
   all Plan 019 pre-copy checks.
4. An import acquires a separate outer borrow of the exact saved ReadyCopy
   through the existing source copier._borrow. Store its owner and record on
   the runtime operation. Keep it through observation, final byte/origin checks,
   both handoff custody checks and post-move validation. Its inner copier borrow
   still settles after completed copy validation, allowing _move_ready to run.
   Increment and decrement the real source borrowers once. Never make it negative.
5. Retain custody during post_observation. If observation raises after possibly
   issuing tensor work, cleanup must establish safety before dropping related
   references. Before final save validation or transfer, ensure all work issued
   by the observation has completed under the bound operation. Do not re-run
   the callback during cleanup. Bound acknowledge must complete observation
   safety before creating ReadyCopy. Keep existing canonical and raw-bit checks.
6. Track all value-reading checks within _move_ready and after handoff. Establish
   a new full raw-bit comparison of the import payload against the outer retained
   saved payload after observation, after the registration, exact-slot and
   storage-alias checks at that boundary, and before custody commits. The current
   comparison in CopyOwner.complete precedes observation and cannot supply this
   final check. Complete these comparison reads before committing custody.
   Preserve the full mixed-precision payload and signed-zero bits. Establish
   completion before donor retirement at the first custody boundary, and before
   returning from the allocation custody boundary. A failure after retirement
   retains the destination allocation and outer source borrow until safe cleanup.
   Do not undo committed custody or resurrect donor references.
7. Final save and import checks complete before assigning ready/moved success,
   returning a usable handle or settling the outer source lease. Final origin,
   complete payload, exact slot references, storage ownership and raw-bit checks
   remain required. Failed operations never regain ready or moved success.

## Cleanup and error accounting

Teach _cleanup_snapshot_operation to resolve private completion obligations as
well as copier records. Zero records is not proof of completed producer work.
Only after completion may cleanup dispose partial allocations, drop copier
storage or release source leases and the outer saved-source borrow. Respect
copier versus allocation custody on every exception path.

SnapshotOwner.close resolves save and import obligations through operation
cleanup. SnapshotOwner.release must either reject an unresolved failed save
without a usable handle, or use the same operation safety path before disposal.
It cannot bypass private obligations by closing only the copier. Scope.close
continues to clean imports and may remain blocked by an active save source lease
until context cleanup establishes safety. Do not claim scope closure while
that lease remains. No new operation or validation retry occurs in either path.

Scope and context closure must remain incomplete and registered on the weights
while any unresolved obligation, retained allocation, active source lease or
outer borrow remains. Direct release and new work must reject affected sources.
Keep the existing close ordering and accurate live, partial, attempted, confirmed,
unknown and transferred counts. A safety retry can dispose safely while leaving
operation and context failure latched. Repeated safe cleanup is idempotent.

Retain ordered primary and cleanup failures, including repeated uses of the
same exception object and nested BaseExceptionGroup leaves. Append actual
completion failures to existing error accounting. Do not truncate or relabel a
failure to make a test pass. This does not establish a universal durable output
bound for arbitrary groups, process death, writes or final close.

## Guarded CPU controls

The new module imports test_cpu_snapshot_runtime first and reuses storage_only,
the actual pinned Cache/FLALayer and its frozen storage placeholder. CUDA is
hidden and every driver, CUDA, real model loading and Triton denial remains.
Use full pinned mixed-precision payloads, 24 FP32 recurrent matrices, 72 BF16
convolution buffers and one BF16 readout. Use actual scope/context operations and finally
cleanup. Do not construct or operate even an inert graph in this unit.

Cover these distinct behavior boundaries:

1. Positive save, two independent imports and a fork preserve full raw bits,
   signed zero, cursor metadata, containers and origin. Save/import phase events
   occur in the required order with no forward, preparation or emission increase.
2. Producer failure before the first record retains one source lease, zero
   destination attempts and no handle. Source, scope, context and weights release
   reject uncertainty. Cleanup safety failure retains them; later safety success
   permits disposal without copy, validation, observation or publication retry.
3. Initial value validation failure retains its obligation and source lease.
   Invalid canonical structural requests still reject without registration.
4. Partial copy failure preserves returned allocations and attempted/confirmed/
   unknown bytes. Successful safety cleanup confirms each returned slot once.
5. Copy succeeds but validation completion fails. Confirmed bytes remain complete,
   validation remains unresolved, receipt and ready handle are absent, and no
   source borrow settles until safety succeeds. No revalidation during cleanup.
6. At import observation, context lent_copies is one and the import copier's
   borrowed_sources is zero. The exact outer lease survives exceptions in
   observation, final raw-bit/origin checks and both handoff custody boundaries.
   Mutating copied bytes during observation must fail the new complete final
   comparison before custody commit, with the saved source bits unchanged.
7. Failure after allocation custody retains allocation storage and the outer
   borrow with donor records already retired. Final cleanup clears them exactly
   once after safety. Transfer counters retain the actual committed bytes.
8. Mutating configured device, model or operation/copier registration rejects
   further work/publication. CPU cleanup uses captured binding without CUDA or
   current-device queries. Reject model replacement between save and import.
   A valid ready save still imports after its source scope closes. Test
   registration/object identities, not only serials, and eventual binding
   retirement, including context closure while independent imports remain live.
   Inert structural registrations remain visible as occupied storage
   without acquiring an admitted runtime binding or a usable runtime result.
   Captured admitted copier and outer saved-source storage remain enumerable
   after the inner borrow settles and a mutable copier or registry is replaced.
   Excluding the current destination must still expose its outer source alias.
9. Repeated cleanup is idempotent. Primary, nested and repeated cleanup exception
   occurrences remain ordered. Failure latches remain set and no new operation
   is admitted after cleanup. No test weakens payload, storage or CPU guards.

The existing standalone copier module must retain its behavior. The backend
selection must pass with only the two authorized lease assertions changed.
Run Plan 019's guarded module once on changed production bytes to verify its
new storage checks remain intact. Keep each run and source binding distinct.

## Focused commands and delivery

Use existing environments only. Create ignored .cache/tmp-plan020 and export its
absolute path as TMPDIR for logs, fixtures and caches. No /tmp writes, installs,
dependency resolution or historical cleanup. One optional CPU process at a time.

Use CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE=1,
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1, PYTHONPATH=src and OMP_NUM_THREADS=1 with
/home/qvost/.t3/worktrees/emend/emend-pinned-backend/.venv/bin/python.
Run these selections in separate processes with -m pytest -p no:cacheprovider:

- tests/test_snapshot_completion.py -q
- tests/test_snapshot_tensors.py -q
- tests/test_backend.py -k cpu_snapshot_runtime -q
- tests/test_cpu_snapshot_workspace.py -q, once against the changed source.

Run these exact static selections, with the same absolute task-local TMPDIR:

```sh
/home/qvost/.t3/worktrees/emend/emend-pinned-backend/.venv/bin/python \
  -m mypy --strict --follow-imports=silent --cache-dir=/dev/null \
  src/emend/backend.py src/emend/_snapshot_tensors.py tests/test_snapshot_completion.py
/home/qvost/Projects/emend/.cache/core-env/bin/python -m ruff check \
  src/emend/backend.py src/emend/_snapshot_tensors.py tests/test_snapshot_completion.py
/home/qvost/Projects/emend/.cache/core-env/bin/python -m ruff format --check \
  src/emend/backend.py src/emend/_snapshot_tensors.py tests/test_snapshot_completion.py
git diff --check
```

Check the exact two-assertion existing-test diff, format and whitespace too.
Existing whole-file test typing debt is outside the new strict selection and
must not trigger unrelated changes. Every focused command must exit zero. Do not
rerun unchanged whole backend, study, assay, artifact or recomputation suites.

Deliver COMPLETE or STOPPED, exact plan/base/source hashes, full four-file patch
including the new file, final hashes, REPORT, HANDOFF and command receipts under
.cache/tmp-plan020. Receipts include argv, environment, timing, exit, counts,
warnings, complete logs with hashes and all failures/corrections. Leave files
unstaged and uncommitted and become read-only at terminal delivery. Coordinator
acceptance requires complete file/hunk reads, fresh independent review, focused
verification of final bytes and a scoped coherent commit and normal push.

## Stop conditions and claim limits

Stop for source drift, a fifth editable file, changed scientific serialization,
unknown custody, required graph/device/model work, unavailable tools, weakened
guards, a public alternate completion/copier route, or two verification failures
after one focused correction. Preserve failures and report the exact gap.

This plan supplies CPU construction evidence only. Graph close/reset, retained
graph input/output allocations, preparation restoration after uncertain work and
FrozenModel.close safety require separate source-bound design and implementation.
Later CUDA completion and admission also require separate design review, actual
device policy and reviewed execution release. Never widen CPU guards alone.

Full parity remains failed at 33/40 pairs and 41/48 comparisons. Lifecycle and
mutation remain unreached. Fresh roles, resources, numerical/replay prerequisites,
verified execution, frozen task quality, representation and learned gates remain
incomplete. Planned 480 requests remain unattempted. Frozen ceilings and failed
evidence do not change. FULL remains incomplete.

## Independent design review

The independent reviewer read the complete 406-line design and verified all ten
source pins against the clean accepted Plan 019 source. Review approved design
SHA-256 1591e09d11a8297057bd4ea3263e5879755f53d4bac23f32579cb8315b571201.
The review covered the full backend and copier, guarded CPU and standalone move
fixtures, architecture, ownership, Plans 008, 013, 014 and 019, serialization and
cleanup callers. No design blocker remains.

Corrections made structural registration distinct from runtime admission,
retired captured model references after operation custody ends, preserved
ownership checks before final equality and included captured copier and outer
saved-source references in storage enumeration. The reviewer approved the
four-file scope and guarded CPU construction only. Implementation has not run,
and no scientific or device release follows from this review.
