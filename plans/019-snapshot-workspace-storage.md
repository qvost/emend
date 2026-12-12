# Plan 019: Check snapshot and workspace storage before writes

## Status and authority

Planned at `08ec19c75a7c5ec35fc29536c1f323971996590d` on 13 December
2026. Priority P1, effort M, risk high at storage registration and transfer.
The user authorized implementation, focused verification, independent review
and normal milestone pushes without Plannotator or routine approval. The
coordinator owns this plan, its index, review, integration, commits and pushes.
The design passed independent review before implementation.

Plans 008, 013 and 014 provide the existing copier, CPU snapshot operations and
causal context. Plan 018 independently exercises synthetic recomputation. Its
worker owns only a new test file and is disjoint. Do not integrate production
changes into main until Plan 018 has a terminal delivery and its source binding
has been checked. A Plan 018 defect or stopped result must be resolved honestly.
It cannot be concealed by modifying the source under its evidence.

This unit constructs storage validation on guarded CPU fixtures only. Keep
CPU admission, synchronous completion, graph execution policy, model arithmetic,
provenance, scientific schemas and frozen limits unchanged. No model, config,
tokenizer, checkpoint, CUDA, driver, graph capture or stream operation is
released by this plan. An inert `_TokenGraph` object may hold CPU tensors for
validation tests. It must never execute preparation, capture or replay.

## Cause and intended result

The current workspace checker compares storage base pointers and visits ordinary
allocations and other workspaces. It omits retained context snapshots and pending
copier storage. The import handoff checker visits other ordinary allocations
only. A copier checks its own source and destination slots, but has no knowledge
of unrelated live backend storage. Workspace `enter` writes through `_restore`
before checking aliases. These checks do not express the complete ownership
invariant required before later CUDA snapshot support.

Use full storage byte intervals qualified by exact device. Check each newly
registered destination before copying into it, check workspace storage before
restoration or export writes, and recheck final snapshots and both transfer
custody boundaries. Reject overlap with every unrelated live owner. Permit only
the current move's explicit donor/recipient aliases. Normal CPU allocations are
not claimed to have demonstrated an alias bug. The new controls deliberately
inject such storage to verify this previously incomplete contract.

## Source binding and read scope

The coordinator read all of `backend.py` and `_snapshot_tensors.py`, plus the
architecture and ownership contract, and inspected actual CPU fixture and
transfer controls. The executor must read the complete editable files, this
plan, Plans 006, 008, 013 and 014 and the relevant fixture paths before editing.
Read `docs/architecture.md` and `docs/ownership.md`. Preserve their single
runtime owner, independent query storage and ordered safe cleanup rules.

Verify these initial SHA-256 pins in the prepared worktree:

| File | SHA-256 |
| --- | --- |
| `src/emend/backend.py` | `1eefb8949fee04b3fd673990c33c9cc254f096244f7bec7c947b44d6b8b3a8c1` |
| `src/emend/_snapshot_tensors.py` | `a88b1d589e50610790e158b6da4ac4e9abbab70324df037647fa06ece0f13da2` |
| `src/emend/_cpu_snapshot_runtime.py` | `5bc0f1a023445914eb53ec6002e8aa984e130efe237c99d1b1a4a1fa81a9d357` |
| `src/emend/context.py` | `2c1a9359da8702531ec2c03368ee2c601e906cd2def1953d990d882ac48f28a7` |
| `src/emend/study.py` | `bd308e6a9bac95a755c44d0c4a2a01367af5786bfb318527f23d6de15ad28423` |
| `tests/test_cpu_snapshot_runtime.py` | `2f2fc70df93a655e039edfbd256f131cda063b334c249ccbb55a7c2e9a410eb9` |
| `tests/test_snapshot_tensors.py` | `729624ae6c7b72eba51f8acd1a4bfda42ba02c77bd03fb0122dc7d45b651c1b0` |
| `docs/architecture.md` | `6a8ee2eed12c35a5f8ba6472c8479fe08d3f58e8102167b03ef30dd088c37113` |
| `docs/ownership.md` | `1a6c75aa5af06ea97fe007b82349e89d3ddc7d98b6cd8dae3373db3e8f146a64` |

Run `git diff 08ec19c..HEAD --` on these nine paths and `pyproject.toml` and
`uv.lock`. Other reviewed plan documents or the new Plan 018 test may follow
the base. Listed source drift, a dirty baseline or an existing target requires
a stopped report rather than an overwrite.

Current code anchors at this base:

- `_interval` and `_overlap`, `_snapshot_tensors.py:172`, compare full backing
  storage extents. `_storage_counts` already groups them by device.
- `CopyOwner.stage`, `_snapshot_tensors.py:432`, attaches each returned tensor
  to a registered slot, accounts returned bytes and validates layout before
  setting copy-attempted bytes and calling `_copy`.
- `_copy_storage`, `backend.py:585`, enumerates registered destination slots.
  A single operation appears in scope and context registries. Do not count its
  duplicate registry references as unrelated ownership.
- `SnapshotOwner.ledger`, `backend.py:688`, observes context saves.
  `StateBackend._owned_bytes`, line 1284, already enumerates allocation,
  handoff, pending import and workspace storage for accounting.
- `_check_snapshot_handoff`, line 1372, validates exact move custody and checks
  imported fields against other allocations. Preserve all custody assertions.
- `save_snapshot`, line 1500, publishes a handle only after observation and raw
  comparison. `materialize_snapshot`, line 1571, uses the single `_move_ready`.
- `_check_workspace_storage`, line 1917, currently uses pointer-set equality.
  `_TokenGraph.enter`, line 1127, restores before calling this checker.
  `export`, line 1150, writes durable destinations after checking workspace.

BLANK searches for `tensor storage ownership` found no backend block. Discovery
for `recurrent snapshot storage overlap` returned container services and generic
storage libraries. They do not implement this runtime's tensor custody. Use the
existing inspected interval, copier, registration and failure paths. No new
dependency or external backend is selected.

## Exact editable scope

Use one isolated worktree and edit only:

- `src/emend/backend.py`, ownership enumeration and its existing validation paths.
- `src/emend/_snapshot_tensors.py`, the minimal registered-runtime destination
  check before an existing copy. Keep the single copier and transfer path.
- New `tests/test_cpu_snapshot_workspace.py`, guarded actual CPU controls.

Existing tests, runtime/context/study/assay, loaders, model arithmetic, exports,
configuration, dependencies, lockfiles, plans and all historical scientific
artifacts stay read-only. The third file is necessary because backend-only
validation after `CopyOwner.stage` would detect overlap after a write. Do not
replace this with a second copier or an unregistered destination callback.

## One ownership enumeration

Implement small private typed helpers in `backend.py` around existing registries.
They must enumerate actual live tensor references without calling ledgers,
querying a device, synchronizing, running callbacks, copying or mutating storage.
Full interval comparison uses `(device, start, end)`. Equal numeric addresses on
different devices do not overlap. Empty intervals do not overlap. Check for
nonempty intervals explicitly in the new helper. Do not alter the standalone
copier's existing overlap function to add device qualification.

Treat the shared model's actual parameters and buffers as occupied. Frozen eval
state does not prevent a write through an aliased tensor. Enumerate those tensor
references without executing the model or changing their storage. Repeated tied
weight references are allowed within that immutable owner.

For every scope on the same weights, include allocation partial tensors, cache
fields, readout, handoff cache/readout, every `_TokenGraph.tensors()` item and
its readout, and every registered pending save/import copier slot. Also include
operations retained by every registered `weights._snapshot_owners` owner, even
when the source scope has closed. Include retained ready payload references so
an inconsistent payload/slot reference cannot disappear from inspection.

Visit operation objects by identity across both registries. Serial numbers are
local and cannot deduplicate different operations. Duplicate references to one
owner are normal. This operation checks disjointness between the candidate and
unrelated ownership, not intentional repeated references inside one owner.

Exclusions must name the exact current object, not a whole scope or context:

- A pending destination check excludes the current operation's own slots and
  payload references. Its current source allocation or saved snapshot remains
  occupied and must be disjoint from the new destination.
- A final save check excludes only that save operation. Its source, other saves,
  imports, allocations and workspaces remain occupied.
- A handoff check excludes only its destination allocation, that allocation's
  handoff references and the exact current import operation. The existing
  donor-slot equality and retired-donor checks must still hold.
- A workspace check excludes only that workspace's own repeated tensor
  references. Every durable allocation and every other workspace remains
  occupied, including another workspace in the same weights object.

Do not infer ownership from status alone. Failed and partially cleaned slots
remain occupied while a reference is registered. Do not exclude all operations
sharing an origin, source, copier class, handle value, serial or context.

## Check before copying and at publication

Keep registration and accounting order in the existing copier. After `_allocate`
returns, attach the tensor to its slot and count the actual returned storage.
After existing layout and source/own-slot overlap checks, invoke a narrow check
through the exact `_runtime_operation` already registered by the backend. Its
scope validates the operation's actual registration and destination interval
against unrelated storage. Run this check before marking the current copy
attempt or calling `_copy`.

Standalone CopyOwner behavior stays the same when no runtime operation is bound.
No arbitrary user callback is added. A missing, foreign or inconsistent bound
runtime scope must fail closed. Existing source leases remain active. A failed
check follows the existing copier failure latch, cumulative counts and safe
cleanup. A returned allocation is charged even if it is rejected before copy.
Earlier successful copies retain their attempted/confirmed/unknown counts.
The forbidden destination receives no new write.

After post-observation and before save publication, validate the final complete
payload and its exact slot references and compare it against all unrelated
owners. Check the final imported payload at both existing `_move_ready` custody
boundaries. Do not skip the full payload, canonical origin, byte comparisons or
post-observation checks already present. Observation-time reference changes
must fail without returning a usable new handle.

## Check workspace storage before writes

Replace pointer-set intersection with the same device-qualified full interval
comparison and complete ownership enumeration. Keep current graph execution
semantics and storage layout. Add the check before `_restore` in `enter` and
before every other workspace restoration write that can overwrite live state.
Preserve checks after preparation, at validation boundaries and before export.
Export must reject workspace/destination overlap before cloning or writing
through destination fields.

Do not require workspace tensors to be mutually disjoint. Static/cache fields
and recurrence references can intentionally repeat within one workspace.
The required invariant is that its full backing storage is disjoint from every
unrelated owner. Existing `_snapshot_execution_guard` remains in effect.
Do not widen CPU snapshot preflight or transfer guards. This unit proves no
CUDA completion, graph correctness, canonical model parity or resource fit.

## Focused controls

The new test module imports `test_cpu_snapshot_runtime` first, then reuses its
`storage_only` fixture, actual pinned Cache/FLALayer, source fixture and frozen
storage placeholder. Run the module alone with CUDA hidden. Preserve every
CUDA/driver/model/loading/Triton denial and uninitialized-CUDA assertion.
Use full-size ordinary CPU payloads. No real model constructor is permitted.

Use inert `_TokenGraph(scope)` CPU storage objects for validation. Its constructor
makes no CUDA call. Do not call prepare, capture, body, replay, step, validation
graph, graph close, stream or synchronization methods. A test needing restore
or export may use the existing CPU tensor-only operation with all graph handles
absent. Explicitly detach inert objects before normal CPU scope cleanup.

Test these actual boundaries with positive disjoint and injected alias cases:

1. Workspace comparisons cover shared parameters and buffers, ordinary/partial
   allocation fields and readouts,
   context saves whose source scope is closed, pending save/import slots,
   handoff payloads and another workspace. Exercise all workspace categories,
   including static/cache, partial, recurrence, IDs, finite flags and readout.
   Use a parameter matrix rather than a separate runtime implementation.
2. Include shared base-pointer aliases and actual `torch.frombuffer` storages
   with distinct base pointers and overlapping full byte intervals. Keep backing
   bytes live. Include disjoint adjacent intervals. Test device qualification
   on scalar interval records without constructing a non-CPU Tensor or querying
   a device. Pointer inequality is never the only evidence.
3. An injected destination from `_allocate` that overlaps an unrelated live
   owner fails before `_copy` for that slot. Cover save and import, state and
   readout, shared parameters and buffers, other retained saves, ordinary/partial
   allocations, pending slots
   and inert workspace storage. Before/after raw bytes of the unrelated owner
   must agree. Assert returned allocation bytes are charged, the rejected slot
   adds no attempted-copy bytes, no handle is returned, failure remains latched
   and safe close releases the actual registered references.
4. Inject overlapping reference changes at post-observation and both handoff
   custody checks. Reject them without excluding the source snapshot or another
   operation with the same local serial. Preserve donor versus allocation
   custody, ordered failures and all partial accounting through cleanup.
5. Workspace `enter` must detect an existing alias before `_restore` can modify
   the aliased owner. Check raw bits before/after with differing source bytes.
   Exercise export's pre-write rejection and a disjoint successful CPU restore
   and export. Do not execute a CUDA graph to test these boundaries.
6. Positive full save/import path, two independently imported states, a fork,
   unchanged source/snapshot bits and normal safe closure continue to work.
   Assert forward/preparation/emission counters do not change during checks,
   save or import. Retain the existing no-op and origin rules.

Use finally cleanup and retain failed operation evidence. Injecting aliases
must not turn test instrumentation references into a claimed resource result.
Unknown completion remains registered and unavailable; this unit adds no
completion policy and cannot claim safe disposal after uncertain device work.

## Commands and delivery

Use existing environments only. Create ignored `.cache/tmp-plan019`; use its
absolute path as TMPDIR for all commands. Keep logs, fixtures and caches there.
No installs, dependency resolution or historical cleanup. One optional CPU
process at a time. Run the new test module and the changed copier's focused
module in separate processes, plus the existing backend snapshot selection:

```sh
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
PYTHONPATH=src OMP_NUM_THREADS=1 \
/home/qvost/.t3/worktrees/emend/emend-pinned-backend/.venv/bin/python \
-m pytest -p no:cacheprovider tests/test_cpu_snapshot_workspace.py -q

CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
PYTHONPATH=src OMP_NUM_THREADS=1 \
/home/qvost/.t3/worktrees/emend/emend-pinned-backend/.venv/bin/python \
-m pytest -p no:cacheprovider tests/test_snapshot_tensors.py -q

CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
PYTHONPATH=src OMP_NUM_THREADS=1 \
/home/qvost/.t3/worktrees/emend/emend-pinned-backend/.venv/bin/python \
-m pytest -p no:cacheprovider tests/test_backend.py -k cpu_snapshot_runtime -q

CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src OMP_NUM_THREADS=1 \
/home/qvost/.t3/worktrees/emend/emend-pinned-backend/.venv/bin/python \
-m mypy --strict --follow-imports=silent --cache-dir=/dev/null \
src/emend/backend.py src/emend/_snapshot_tensors.py tests/test_cpu_snapshot_workspace.py

/home/qvost/Projects/emend/.cache/core-env/bin/python -m ruff check \
src/emend/backend.py src/emend/_snapshot_tensors.py tests/test_cpu_snapshot_workspace.py
/home/qvost/Projects/emend/.cache/core-env/bin/python -m ruff format --check \
src/emend/backend.py src/emend/_snapshot_tensors.py tests/test_cpu_snapshot_workspace.py
git diff --check
```

Every command must exit zero. These checks use guarded storage fixtures only.
Do not rerun unchanged whole backend, study, assay or artifact suites. If Plan
018 has been accepted before this unit's final checks, additionally run only
its test module once against these changed production bytes, with its existing
CPU guards. Keep that evidence distinct from the original Plan 018 run.

Deliver COMPLETE/STOPPED, exact plan/base/source binding, full three-file patch,
final hashes, REPORT, HANDOFF and exact commands, environments, exits, counts,
warnings, every failure and focused correction under `.cache/tmp-plan019`.
Leave the three files unstaged and uncommitted. The worker becomes read-only
at terminal delivery. Coordinator acceptance requires complete file/hunk reads,
independent review, focused checks of final bytes and a coherent normal push.

## Stop conditions and claim limits

Stop for source drift, a fourth editable file, unknown custody, required CUDA
or real-model work, unavailable tools, weaker payload/guard/lease semantics,
changed scientific interfaces, or two failures after one focused correction.
Never widen a guard to make a test pass. Retain original failures and warnings.

Later CUDA implementation still needs an exact-device completion policy for
producer, copy and validation work, retained leases on uncertain completion,
ordered graph import/export, simultaneous resource observations and safe
cleanup. It needs a separate source-bound review before code and a separate
reviewed model release before any execution. No such release follows here.

Full parity remains failed at 33/40 pairs and 41/48 comparisons. Lifecycle and
mutation remain unreached. Fresh numerical/replay prerequisites and 18-role
evidence, complete time/output/resource fit, verified execution, frozen task
quality, representation and learned gates remain incomplete. Frozen host,
device, artifact, input and deadline ceilings remain unchanged. Exact local
reservation covers formed finite bytes only. No universal durable failure-output
bound or future assay fit follows from this milestone. FULL remains incomplete.

## Independent design review

A read-only reviewer read the complete draft, both editable source files,
Plans 006/008/013/014 and the architecture and ownership contracts. The review
verified all nine source pins, the unchanged source/configuration diff, actual
CPU guards and both transfer custody controls. It approved draft SHA-256
`e93e1ba98b4e32d6ecb3a42e9d35fd62761d0bbeddf62433ae8119fe4a2847af`.

The first draft omitted shared parameters and buffers from occupied storage.
The correction includes those tensors and corresponding injected-alias controls.
It also makes empty-interval handling explicit in the qualified helper without
changing standalone copier behavior. The reviewer approved the corrected
three-file scope. No runtime check, implementation acceptance, CUDA result or
scientific admission follows from design review.
