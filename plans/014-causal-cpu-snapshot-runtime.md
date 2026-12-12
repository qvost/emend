# Plan 014: Reuse canonical demands across CPU treatment scopes

## Status and authority

Planned against `24239919c9e0ba7d0a678474e7e3e60718786380`,
13 December 2026. Priority P1, effort M, risk HIGH at the caller and observation
boundaries. Dependencies are Plans 006, 010, 012 and 013. The coordinator owns
review, integration, this plan, the index, commits and pushes. The executor
receives an isolated worktree and makes no commits, pushes or subagents.
The user authorized implementation and waived Plannotator and routine approval.

This unit implements a private CPU diagnostic. It accepts already constructed
storage-test weights. It provides no loader, tokenizer, command-line entry,
assay admission or CUDA path. All scientific gates remain separate.

## Problem and intended behavior

The backend can save a canonical CPU state and materialize independent storage.
The treatment runner still recomputes every demand. Nothing owns snapshots
across the seven schedules of one context or publishes a key after all caller
observations succeed.

Run several supplied workloads through the existing treatment event loop under
one context owner. The first successful demand replays, validates and saves.
A later equal origin imports independent scope storage. Repeated deletion still
performs admission only. A failed demand stops dependent schedules without retry
or fallback. Close each scope and finally the context, retaining physical costs
and every ordered failure. A diagnostic result identifies this mechanism
explicitly and cannot be passed off as an ordinary study or frozen assay.

## Source binding and current path

Read the complete five editable files before editing, plus `context.py`,
`_replay_origin.py`, the snapshot interfaces in `backend.py`, existing CPU
storage fixtures and the architecture/ownership contracts. New files have no
prior contents. The initial hashes are:

| File | SHA-256 |
| --- | --- |
| `src/emend/backend.py` | `271ffe90ae06a738257a51ad5bb7fb077c8150d5afcb90222586688fb471fbcb` |
| `src/emend/study.py` | `6b8e41c75c14083828aa019e23c561d21cb62db549fc868da3117ba6a458d986` |
| `tests/test_study.py` | `87bfb26b80d1b99d658fcfb3b7d28a5012a87b8ca3f70314f224b2186299f59e` |
| `src/emend/_snapshot_tensors.py` | `a88b1d589e50610790e158b6da4ac4e9abbab70324df037647fa06ece0f13da2` |
| `src/emend/_replay_origin.py` | `534071c7ea1ae48fa2511cb9b6b0af374dc70f3d32c02b951a9b6d044484d1d1` |

`study._TreatmentRuntime.setup` at line 966 replays the base, registers it with
`_own`, validates, binds its origin and adopts it. `delete` at line 1027 first
validates the request, then returns unchanged when target equals prior. Changed
deletions still validate the prior origin and adapter proposal before resolving
tokens. Candidate adoption and disposal belong to this existing runtime.
`_run_treatment` at line 1327 owns the event loop, skipped rows and finally
teardown. Reuse it rather than implementing another treatment loop.

`_Recorder.run` synchronizes the weights before and after operations. Its
`_limits` rejects missing CUDA peaks. `FrozenModel.synchronize` invokes CUDA
even for CPU weights. CPU construction therefore needs explicit observation
behavior before setup, rather than fake zero CUDA observations.

`SnapshotOwner` at `backend.py:572` binds the source and complete origins.
`StateBackend.save_snapshot` at 1457 and `materialize_snapshot` at 1528 guard
copies through post-observation and transfer. Owners permit four reserved
revisions. `FrozenModel.close` refuses live scopes or snapshot owners.
The copier already implements full payload validation and custody transfer.
Use it unchanged.

BLANK backend searches for `artifact inventory verification` and discovery for
`bounded descriptor artifact verification` returned no matching backend block.
Earlier snapshot ownership searches also found no matching block. The existing
reviewed runtime and copier supply the mechanism. No dependency is added.

## Exact file ownership

Only these five files may change:

- `src/emend/backend.py`, one early CPU owner factory.
- `src/emend/study.py`, private materialization, runtime construction and
  observation injection points.
- New `src/emend/_cpu_snapshot_runtime.py`, the CPU context and diagnostic.
- `tests/test_study.py`, focused legacy preservation and injection checks.
- New `tests/test_cpu_snapshot_runtime.py`, real backend CPU storage controls.

Keep public exports, methods, context semantics, existing result dataclasses,
study/assay policies, artifact formats and assay callers unchanged. In
particular, `_scalar` emits every dataclass field, so an optional mechanism
field on an existing result would change ordinary manifests and reports.
Do not edit the copier, reuse tensor fixtures by importing another test module,
add scientific dependencies, or change the pinned model or numerical policy.

## One private diagnostic entry

Create this operation in `_cpu_snapshot_runtime.py`:

```python
def _run_cpu_snapshot_context(
    *,
    source: SealedSource,
    workloads: tuple[tuple[str, Workload], ...],
    plan: StudyPlan,
    weights: FrozenModel,
    attestation: bytes,
    check_boundary: Callable[[], None] | None = None,
) -> _CpuContextResult:
    ...
```

The weights are borrowed. This operation never loads or closes them. Require
one to seven uniquely named workloads, at most 64 total events and at most four
distinct canonical demanded revisions, including the base. Reject malformed
workload tuples and conflicting names before creating an owner or scope.
Run existing `_admit` for each workload with one `FullReplay` to validate source,
execution, references, canonical schedules, limits and conservative input work.
Its manifest bytes may be hashed in memory. Create no output directory or file.
Require `plan.model_snapshot is None`; there is no path to `_load_weights`.

Bind source, complete execution digest, exact raw attestation digest, ordered
named workload digests and the admitted manifest digests in a distinct
`cpu-causal-snapshots-v1` mechanism identity. This diagnostic accepts a
nonempty raw bytes attestation as an identity. It does not certify model
provenance, use the real assay's shared-attestation admission, score task
quality or establish scientific eligibility. Its result carries
`scientific_eligible=False` and the mechanism identity.

Add `FrozenModel._cpu_snapshot_owner(source, *, base_origin)` as the early
backend factory. Before any scope or forward, require live frozen eval weights,
configured CPU device and actual CPU parameters and buffers. Check the real
module's tensors without querying CUDA or moving them. Refuse an existing
scope or another snapshot owner. Create `SnapshotOwner` and bind the exact
weights object through its existing registration. Failed registration must
clean up the new owner before returning an error. A caller Boolean cannot
grant CPU admission. Recheck live exact weights and CPU storage at every
diagnostic scope boundary. The existing per-operation CPU guards still apply.

## Share the treatment and recorder paths

Add an optional private canonical-demand callable to `_TreatmentRuntime`.
It accepts the runtime, canonical revision, resolved tokens and setup/delete
stage, plus an explicit event index that is `None` for setup. It returns a
runtime-owned state plus its expected `ReplayOrigin`.
Use a small typed protocol rather than importing the optional CPU module into
`study.py`. Runtime and adapter ownership stays unchanged.

The absent callable follows the current replay, validation and origin binding
path with the same stage names and acceptance order. The supplied callable is
used only for base setup and a changed deletion after existing admission,
prior-origin and proposal checks. Common adoption and cleanup remain in the
runtime. A no-op never calls it. Register any returned allocation with `_own`
inside the fallible operation, before recorder post-observation can fail.

Add an optional private runtime factory to `_run_treatment`, defaulting to the
current constructor. The CPU context supplies its demand callable and recorder
through that factory. Do not propagate a context through public study or assay
entry points in this unit. The CPU driver passes the exact borrowed weights,
raw attestation, token offset and boundary callback to the same treatment loop.
Advance the cumulative token offset with each scope's final observed
`attempted_input_tokens`, counted exactly once. Never sum cumulative operation
snapshots. Missing or inexact final accounting latches the context and blocks
later work. Do not substitute zero or an inferred saved-token credit.

Introduce only the recorder hooks required for this caller. Factor default
weight synchronization and default CUDA peak validation into protected methods.
Keep host HWM and aggregate attempted-input checks in the shared limit path.
Add a default no-op observation method called at before/after boundaries,
including cleanup. Record an observation failure in chronological order using
the existing error machinery. All default methods preserve ordinary behavior.

The CPU recorder uses the admitted CPU capability for synchronization, keeps
CUDA fields `None`, rejects graphs or workspaces, and preserves host/token
limits. It samples actual simultaneous ownership. Backend copy post-observation
calls that same sampler while copy guards are held. CPU observation failure
must remain an operation failure even when storage construction succeeded.
Keep final timing/cleanup through the existing safe begin/finish helpers.
Begin a context-wide safe timing window before diagnostic preflight and
admission. Finish it in `finally` after the last attempted scope cleanup,
context close and final ownership observation. Retain its `RuntimeCost` and
every timing error. Also retain a separate context-close window that includes
owner close and final observation. These windows are alternative totals, not
summable components. Introduce no new deadline or change to frozen limits.
If preflight fails before a result can be formed, a private admission exception
retains the aggregate timing cost and original cause without opening a scope.

## Causal demand and failure rule

One private context owns one `SnapshotOwner`, a full `ReplayOrigin` to opaque
handle map and a failure latch. Reconstruct each expected origin from original
retained IDs, canonical revision, execution and exact raw attestation. Use all
six fields as the key. Verify the exact scope weights object before lookup.

On a miss, replay into registered runtime ownership. Validate the full state,
bind and validate the canonical origin, then save with the existing backend
operation. Save before any question forks scratch. Keep the resulting handle
provisional until the enclosing recorder call has passed its finish, boundary
and resource observations. Only then publish the usable key. A later observation
failure cannot leave a usable key, even if the backend returned a handle.

On a hit, materialize into fresh scope storage, immediately register it with
`_own`, and validate normal structure and the preserved origin. Do not stamp it
with `bind_origin` or set a replay marker. Adopt only after all caller checks
succeed. Never use `SourceView` or mutable payloads outside the backend.

Any demand, treatment or observation failure latches the context. Preserve
the actual accepted revision and complete partial costs. No retry, replacement,
fallback or later scope may run. Predeclare later results as skipped. Always
attempt treatment cleanup and context close. Context cleanup must follow the
last attempted scope cleanup, including after an unexpected exception. Verify
zero live/partial context bytes, zero source leases and zero lent copies before
reporting physical closure. A subsequent context can start on the same weights
only after all scopes and owners have closed. Keep operational failure separate
from safe physical closure and retain historical errors.

## Diagnostic evidence and accounting

Use separate frozen diagnostic records. The result contains mechanism identity,
source/execution/attestation bindings, ordered treatment results, predeclared
request rows, context ledger, per-scope import ledgers, simultaneous observations,
physical closure, primary and ordered cleanup errors. Retain original exceptions
caught by the new CPU layer alongside its scalar error records. Existing study
error representation is unchanged. Do not trim nested groups or partial IDs.
Retain the context-wide and context-close costs even when a timing or cleanup
operation fails. A failed clock cannot prevent physical cleanup.

Declare one replay request for every setup and changed deletion. No-op deletion
remains an ordinary unchanged event and adds no replay request. Each request
records workload, setup/event position, canonical origin, represented tokens,
status and nullable lookup. Status is `complete`, `failed`, `skipped` or
`unattempted`; lookup is `hit`, `miss` or `None`. Predeclared rows start
unattempted with null lookup. Only attempted lookups acquire a classification.
A failed attempted miss/hit retains that classification. Failure before lookup
has null lookup. Later blocked work has skipped status and null lookup. A hit
must refer to an earlier completely successful same-context miss.

Keep represented tokens, actual/attempted forward inputs, emissions, preparation,
allocated/completed copied bytes and transferred bytes distinct. Copy operations
occur in both context and scope history. Count each once by context plus serial.
`SnapshotImportLedger.live_bytes` is already included in scope memory. The
simultaneous mutable payload total is scope state/readout bytes plus context
snapshot bytes, with shared weights counted once. Do not add partial bytes or
import bytes a second time. Partial bytes are a subset of live bytes.

Sample before/after operations, within copy post-observation, after scope close
and after context close. Retain all components and the observed sum. Report an
observed peak, not a continuous whole-process peak or a sum of owner peaks.
Operation windows are nested. Preserve their labels and nanoseconds but never
sum a parent window with its children. Full copy costs survive transfer and
release. No physical-input credit is inferred from a planned hit.

This unit returns in-memory diagnostics only. A later persisted CPU profile
needs a distinct decoded schema, strict parent/child bindings, dedicated
snapshot-ledger validation and a concrete finite output reservation. Existing
assay `*_ledger` recursion assumes ordinary token memory and must not inspect
these records as if they had that shape. No universal durable failure-output
bound follows from bounded workloads or encoded publication.

## Focused controls and commands

Use storage-only CPU fixtures patterned on `tests/test_backend.py:2245`, with
the pinned Cache/FLALayer classes, all 96 fields, BF16 full readout, signed zero
and complete cursors. A small frozen `torch.nn.Linear` storage placeholder is
allowed. Never instantiate the real model, config, tokenizer or checkpoint.
Block CUDA driver discovery, CUDA APIs, model loading and Triton runtime work.
Assert CUDA remains uninitialized before and after each optional test process.

New controls must exercise:

- First miss and later hit across fresh scopes, all four canonical revisions,
  save-before-question ordering and independent imported/query storage.
- No-op admission leaves lookup, copy, forward, accepted handle and revision
  unchanged. Proposal validation still precedes every changed demand.
- Wrong source, execution, raw attestation, forged handle, foreign weights,
  non-CPU configured device or actual parameter/buffer, and fifth revision
  fail before unintended work. Device rejection performs no CUDA query.
- Replay, validation, save/import and copy post-observation failures; an outer
  recorder failure after backend success publishes no usable key. There is no
  replay fallback after failed import. All later dependent rows remain honest.
- Complete nested cleanup errors, interruption partial IDs, context close after
  failed scope cleanup, zero physical ownership after safe closure, and refusal
  of shared close or a second context while prior storage remains live.
- Exact physical/preparation/copy counters, simultaneous overlap without double
  counting, and no addition of nested timing windows.
- Legacy public entry points, result fields, policy/manifest bytes and recorder
  device gates remain unchanged when no CPU capability is provided.

Run the new optional module and changed core study module in separate processes.
Use writable worktree-local TMPDIR, not `/tmp`, which returned EDQUOT in v14.
Create only an ignored `.cache/tmp-plan014` directory for logs and fixtures.
No installation or dependency resolution is permitted.

```sh
TMPDIR=.cache/tmp-plan014 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src OMP_NUM_THREADS=1 \
/home/qvost/.t3/worktrees/emend/emend-pinned-backend/.venv/bin/python \
-m pytest -p no:cacheprovider tests/test_cpu_snapshot_runtime.py -q
```

```sh
TMPDIR=.cache/tmp-plan014 PYTHONDONTWRITEBYTECODE=1 \
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src \
/home/qvost/Projects/emend/.cache/core-env/bin/python \
-m pytest tests/test_study.py -q
```

```sh
TMPDIR=.cache/tmp-plan014 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=src OMP_NUM_THREADS=1 \
/home/qvost/.t3/worktrees/emend/emend-pinned-backend/.venv/bin/python \
-m mypy --strict --follow-imports=silent --cache-dir=/dev/null \
src/emend/backend.py src/emend/study.py src/emend/_cpu_snapshot_runtime.py \
tests/test_study.py tests/test_cpu_snapshot_runtime.py
```

```sh
TMPDIR=.cache/tmp-plan014 /home/qvost/Projects/emend/.cache/core-env/bin/python \
-m ruff check src/emend/backend.py src/emend/study.py \
src/emend/_cpu_snapshot_runtime.py tests/test_study.py tests/test_cpu_snapshot_runtime.py
TMPDIR=.cache/tmp-plan014 /home/qvost/Projects/emend/.cache/core-env/bin/python \
-m ruff format --check src/emend/backend.py src/emend/study.py \
src/emend/_cpu_snapshot_runtime.py tests/test_study.py tests/test_cpu_snapshot_runtime.py
git diff --check
```

All commands must exit zero. Do not rerun unchanged whole backend, copier,
assay, store or reader suites. Deliver final hashes, every changed hunk,
commands, counts, warnings and failures uncommitted. The coordinator performs
independent review and focused final-byte verification before integration.

## Stop conditions and later work

Stop for source drift, a required sixth editable file, missing existing tools,
two failures after a focused correction, a real-model/CUDA requirement, unknown
storage custody or a need to weaken origin/observation checks. Report the
concrete issue. Do not add a second copier, second treatment loop, registry,
public mechanism switch or serialization workaround.

CPU acceptance requires causal publication, correct independent imports,
unconditional ordered cleanup, honest diagnostic counters and the focused
checks. Persisted CPU/assay integration is the next separate design. CUDA
implementation needs a source-bound reviewed release, independent canonical
recomputation with reuse disabled, full parity/lifecycle/mutation, fresh
numerical and 18-role evidence, simultaneous resources, complete attempt time
and retained-output fit before any verified execution or new assay milestone.
Original resource failure still does not admit v2. Representation and learning
remain gated. Future learned-cost claims need tuned replay with justified
quality and numerical policy.

## Independent design review

Two read-only reviewers checked the complete design against integrated source,
the approved contracts and all five pinned source hashes. The spec review found
one timing omission. The correction requires an aggregate context clock around
admission through final cleanup, a separate close window and cumulative observed
attempted inputs counted once per scope. Setup/event request binding is explicit.
Both reviewers rechecked those clauses at design SHA-256
`d91393ddaa5be79ed5a40d3467c966957e693415f23f2c78ae8011585665ebab`
and found no remaining blocker. No implementation or runtime check has run
under this plan. The coordinator may dispatch its exact five-file CPU scope.
