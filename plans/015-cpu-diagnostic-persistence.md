# Plan 015: Persist and verify complete CPU snapshot diagnostics

Follow this plan in one isolated worktree. Read it completely before editing.
Run the focused commands below. Stop for a listed stop condition. Deliver the
three editable files uncommitted and unstaged. The coordinator owns this plan,
the index, independent review, integration and normal pushes.

## Status and source binding

Priority P1. Effort L. Risk high. Category diagnostic integrity and persistence.
Depends on accepted Plan014. Planned against
`548e7f7909a848d505af13e8598f2da0a346fbf5` on 13 December 2026.
The user authorized implementation and focused verification without Plannotator
or routine approval. That authorization does not permit model execution.

Read `docs/architecture.md`, `docs/ownership.md` and the committed
`plans/research/cpu-persistence-v15.md`. The experiment runner owns transactions;
the backend owns registered storage. This unit persists a returned diagnostic.
It does not create a second treatment loop, run a model or change acceptance.

Before editing, verify these SHA-256 values and compare the complete source:

| Read-only source | SHA-256 |
| --- | --- |
| `src/emend/_cpu_snapshot_runtime.py` | `5bc0f1a023445914eb53ec6002e8aa984e130efe237c99d1b1a4a1fa81a9d357` |
| `src/emend/backend.py` | `1eefb8949fee04b3fd673990c33c9cc254f096244f7bec7c947b44d6b8b3a8c1` |
| `src/emend/study.py` | `bd308e6a9bac95a755c44d0c4a2a01367af5786bfb318527f23d6de15ad28423` |
| `src/emend/context.py` | `2c1a9359da8702531ec2c03368ee2c601e906cd2def1953d990d882ac48f28a7` |
| `src/emend/_artifact_codec.py` | `e9e201c8fbcb053720f07872874f0b4b911486e8ceccdcf329f21cecb9ea3884` |
| `src/emend/_artifact_store.py` | `896b13ece8230b9cea0c7954b77d36db77f2a20cf5ee1c08b819cecd7b2c48dc` |
| `src/emend/_study_artifacts.py` | `8f399f854a95e8a746afc35e758356429b4bdfacdaf9174b7a14155d8f82b8d6` |
| `src/emend/_replay_origin.py` | `534071c7ea1ae48fa2511cb9b6b0af374dc70f3d32c02b951a9b6d044484d1d1` |

Run `git diff --stat 548e7f7..HEAD -- src tests pyproject.toml uv.lock`.
Documentation-only commits after that base are allowed. A source/hash mismatch,
existing new module, dependency change or dirty baseline requires a report.
Never overwrite it or infer acceptance from this plan.

## Why this unit is needed

Plan014 returns complete in-memory CPU storage diagnostics with original
exceptions. Those objects cannot pass through generic scalar serialization.
Existing study and assay formats interpret ordinary token memory and cannot
validate snapshot copy histories. A separate format must verify canonical
bindings, attempted requests, overlapping ownership and honest failures.

Publish only fully formed finite bytes. This permits an exact local storage
reservation. It does not establish a pre-execution failure-output bound, a
whole-attempt resource case, tensor independence or a scientific result.

## Current mechanisms

`_CpuContextResult` in `_cpu_snapshot_runtime.py:97` contains the mechanism and
parent digest, source/execution/raw-attestation/workload/manifest digests,
treatments, requests, context and scope ledgers, simultaneous observations,
published origins, physical closure, runtime errors, original exception
occurrences, context/close costs and exact/null attempted-input totals.

Admission hashes exact `study._encode(plan.execution)` and raw attestation bytes.
Its parent identity is `study._digest` of this exact tuple:

```python
(
    "cpu-causal-snapshots-v1", source.id, execution_sha256,
    attestation_sha256, ordered_workload_digests, ordered_manifest_digests,
)
```

Raw attestation need only be nonempty bytes. This digest establishes byte
identity. It does not establish an independently checked environment, model or
numerical attestation.

`study._admit` at `study.py:544` validates semantics and forms the legacy child
manifest. Its final path check resolves paths and rejects existing output.
The retained reader must never call it or the CPU `_admit`. Reconstruct semantic
admission without filesystem access. Recorded plan paths remain inert metadata.
Reconstruct child manifest bytes with the exact existing canonical dictionary:

```python
{
    "schema_version": study._SCHEMA,
    "source": source, "source_id": source.id,
    "workload": workload, "workload_id": study._digest(workload),
    "plan": plan,
    "policies": {
        name: {"contents": value, "digest": study._digest(value)}
        for name, value in study._POLICIES.items()
    },
    "treatments": ("full-replay-0000",),
    "required_token_upper_bound": conservative_work_for_this_workload,
}
```

The manifest includes source private fields and exact plan path strings because
`study._encode` serializes dataclasses. Preserve that representation losslessly.
The conservative work is initial factual length plus each changed deletion's
retained length and each question's prompt length plus generation cap.

`_study_artifacts._raw_bytes` already performs bounded no-follow regular-file
reads with nonblocking opens and ordered descriptor cleanup. Reuse it for raw
files. Reuse `_artifact_store.read_stored_artifact` and `StoredArtifact` for the
encoded report. Reuse `_artifact_codec` and `ArtifactStore.publish_raw` for
exact prepared bytes. Do not copy or alter their I/O implementations.

## Editable scope

Create only:

- `src/emend/_cpu_snapshot_artifacts.py`
- `tests/test_cpu_snapshot_artifacts.py`
- `tests/test_cpu_snapshot_artifacts_runtime.py`

All existing source/tests, public exports, examples, CLI, dependency files,
study/assay schemas and scientific artifacts remain read-only. No automatic
publication call enters Plan014. No model/CUDA operation, driver query, install,
provider/model switch, staging, commit, push, PR or subagent is allowed.
Create logs and disposable fixtures only under ignored `.cache/tmp-plan015`.
Do not use `/tmp`, which has returned EDQUOT. Never clean historical artifacts.

## Module and caller contract

The new module is importable and usable with the existing core environment.
It may import standard-library modules and existing core `context`, `study`,
`_replay_origin`, codec, store and raw-reader helpers. Import CPU runtime/backend
and copier types only inside `TYPE_CHECKING`. No dynamic runtime import or
optional dependency probe is allowed. Preserve package import without Torch.

Provide these private-module operations with precise typed records:

```python
prepare_cpu_snapshot_artifacts(
    *, source: SealedSource, workloads: tuple[tuple[str, Workload], ...],
    plan: StudyPlan, attestation: bytes, result: _CpuContextResult,
    stored_limit: int, decoded_limit: int,
) -> PreparedCpuSnapshotArtifacts

publish_cpu_snapshot_artifacts(
    prepared: PreparedCpuSnapshotArtifacts, *, output: Path, total_limit: int,
) -> CpuSnapshotPublication

read_cpu_snapshot_artifacts(
    index: Path, *, stored_limit: int, decoded_limit: int,
) -> CpuSnapshotArtifacts
```

Preparation creates the complete manifest, raw attestation, decoded report,
encoded envelope and index bytes once. Its record exposes exact required local
peak bytes and entries. Publication validates that prepared content again before
I/O, creates one fresh output directory, publishes the exact bytes and closes
all owned descriptors. Invalid or internally inconsistent prepared content must
fail before store creation, including changed identities or reservation fields.
Self-consistent scalar bytes cannot authenticate that a runtime executed. This
profile checks declared diagnostic integrity and makes no execution attestation.

Use new error types for invalid profiles and publication failures. A publication
error retains the complete prepared profile/result reference and every original
publication/terminal/close cause in order. Preparation failure keeps the original
result accessible. Original runtime exceptions stay unchanged in memory.

The publication return distinguishes payload/index publication from final store
close. A decoded runtime report contains no claim about its later publication
or descriptor closure. No later mutation changes its already prepared bytes.
Reader output returns exact verified manifest, attestation and decoded report
bytes plus physical identities for all five files, including the index itself.
It does not return a StudyReport or scientific admission.

## Explicit formats and bindings

Use these exact schemas:

- `emend-cpu-snapshot-manifest-v1`
- `emend-cpu-snapshot-report-v1`
- `emend-cpu-snapshot-index-v1`

Every profile requires mechanism `cpu-causal-snapshots-v1` and
`scientific_eligible=false` as exact values. Reject unknown keys, unsupported
versions, duplicate JSON keys, nonfinite numbers, booleans used as integers and
invalid scalar/container types. Canonical JSON uses the existing compact ASCII,
sorted-key, no-NaN encoding. Reject a noncanonical index/manifest/report rather
than normalizing hash-bound input silently. Catch structural recursion failures
with a categorized error and retained cause.

The manifest carries the full sealed source scalar representation, source ID,
full plan, execution digest, raw-attestation digest, ordered named workload
contents/digests, lossless canonical child manifest objects and their digests,
and recomputed parent mechanism identity. Bind exact supplied source/workloads/
plan/attestation/result before returning prepared bytes.

The report has its own schema, parent identity, full explicitly projected result
and an ordered scope-binding record for each admitted named workload. Each scope
binding carries parent identity, ordinal, name, workload digest and child
manifest digest. Its rows correspond exactly to result treatment order. Timing
metadata states that runtime context includes scope/context cleanup and excludes
later artifact preparation, publication and descriptor close. Keep those
limitations explicit, including when publication itself succeeds.

Reconstruct source through `SealedSource.seal` with prefix, ordered TokenRecord
blocks and TokenizationPin. Verify every retained private/computed source field,
ID, base revision and record set. Reconstruct canonical revisions/requests and
Workload values using core constructors. Reconstruct StudyPlan/ExecutionPin and
its evaluation/resources with exact field sets. Treat paths as strings converted
to inert Path values solely for byte reconstruction. Never resolve, stat, mkdir,
open or require those recorded paths. Actual output I/O is only the explicit
publication output or reader index path.

Repeat the pure semantic checks from study admission using its pinned constants,
policy digests and core helpers. Check references, query definitions, vocabulary,
EOS, branch/generation limits, revision sequence, resource positive integers,
model_snapshot=None, execution/tokenization consistency, one to seven unique
nonblank workload names, at most 64 total events, at most four canonical request
origins and aggregate conservative work within the supplied token limit.
Reconstruct each exact child manifest and its digest. Recompute parent identity
and compare it everywhere. Do not copy host environment or look for checkpoints.

## Safe complete result projection

Project every field of `_CpuContextResult`, every treatment/attempt/event/answer/
cost/memory record, origin, snapshot/copy ledger, observation and scope ledger.
Use named schema-specific serializers and validators. A recursive conversion
of arbitrary dataclasses, exception attributes or `__dict__` is insufficient.
Type-only backend types do not justify importing their modules at runtime.

For every error-bearing record, preserve list length, order and repeated
occurrences. Retain safe structural stage identifiers and replace every raw
message with the exact constant `raw error detail omitted`. Map category/type
strings through explicit finite allowlists of known built-in/runtime categories;
unknown values become `other`. No arbitrary `kind` attribute, type name, message,
repr, traceback, path or environment value enters an error field. Apply this to
study errors, copy failures, operation/ledger errors and runtime exceptions.
Preserve the separate exception/treatment/attempt arrays. The parent summary
already deduplicates some equal diagnostics and is not an occurrence inventory.

For each `_CpuException`, preserve stage, ordered sanitized captured errors and
its captured `partial_tokens` exactly. These diagnostic integer tuples may be
signed or outside the vocabulary. Do not confuse them with validated answer
tokens, filter them or truncate them. Replace `original` in the persisted
projection with an ordered safe leaf record list. Traverse BaseExceptionGroup
children and grouped causes in the same order as study `_errors`, using an
iterative traversal that retains repeated occurrences. Never call str or repr.
For each original leaf retain its occurrence position, allowlisted type/category
and a statically inspected `partial_tokens` tuple or null. Use
`inspect.getattr_static` so extraction executes no custom property. Unsupported
non-scalar/descriptor values reject the complete projection before I/O and keep
the original result. Do not claim a captured first-group tuple contains every
leaf's partial output. This leaf list supplies the additional ordered tuples.
No raw exception object is stored in JSON. Do not silently omit an extraction
failure, original leaf or repeated occurrence.

Reject a complete oversized projection without removing errors, observations,
requests, answers, tokens or histories. There is no universal failure-leaf bound.
Decoded limit is a caller-supplied positive integer capped at 64 MiB. Index limit
is 16 KiB. Stored limits constrain complete stored output and the prepared peak.
Arbitrary failure depth/count can exceed these limits and remain an in-memory
failure. This is an honest stop, not permission for a shortened successful file.

## Request causality and accepted revisions

Reconstruct exactly one setup request and each changed deletion request in
workload/event order. No-op deletions add no request. Check the full six-field
ReplayOrigin, represented token count, workload and event index. Reject omitted,
duplicated, reordered or invented requests and origins.

Require statuses complete/failed/skipped/unattempted and lookup hit/miss/null.
Skipped/unattempted requests have null lookup and saved_by. Complete requests
have hit or miss. A miss has null saved_by. Every hit must have an earlier
complete same-origin miss. A complete hit's saved_by names that miss; failed
hits may have null saved_by if interruption occurred before ancestry assignment.
If saved_by is present it must point strictly backwards to that exact miss.
A failed request may have null lookup when failure preceded lookup. Preserve
failed attempted hit/miss classification. Published origins contain the ordered
first complete misses. One additional final failed attempted miss may occur if
interruption followed handle insertion but preceded request completion. Require
its matching registered save operation, a retained unexpected treatment failure,
no duplicate origin and no later attempted request. That failed insertion cannot
supply hit ancestry. Preserve this partial publication as failed. Never turn it
into a successful miss or erase the inserted origin.

Request completion means successful snapshot-demand publication. It precedes
runtime adoption. A complete request may coexist with failed setup/event or an
old accepted revision. Interrupted demand publication may leave a failed request
beside a skipped event. Do not impose an equivalence between these statuses.
Validate actual accepted revision transitions independently. Check every event's
index, kind, requested revisions, answer query/digest/revision and bounds against
the canonical workload. Adoption can change a revision only to that deletion's
canonical target; unchanged and failed-before-adoption events preserve the actual
prior. A failed event with adopted=True retains its new actual revision.
An unexpected exception after adoption but before event return can synthesize
the first skipped deletion row with both accepted fields set to the new target
and adopted=False. Permit this single boundary only in a failed treatment with
a retained unexpected treatment exception, a complete corresponding canonical
demand and its matching successful save/import operation. Later rows must all
remain skipped at that actual revision. Preserve the synthesized fields; do not
invent an adopted event or successful outcome. Other skipped rows cannot invent
a revision transition. Check this boundary independently of request completion.
Setup succeeded implies base acceptance; setup failure may retain null or base
if interruption followed acceptance. Final revision equals the last retained
actual accepted revision. Do not infer scientific correctness or score answers.

## Ledger, observation and counter checks

Use exact nonnegative integers for byte/counter/duration fields and exact booleans
for flags. Nullable observations remain null. Accept legitimate incomplete failed
profiles without replacing unavailable measurements with zero.

Implement dedicated validators for ordinary CPU memory, CopyLedger,
SnapshotOperationLedger, SnapshotLedger, SnapshotImportLedger, costs and the CPU
simultaneous observation. Do not use assay's generic `*_ledger` recursion.

Required equations and constraints include:

- ByteCounts has exactly state/readout. Partial bytes are componentwise within
  live bytes. Copy states are known and their count equals live_records.
- Copy unknown equals attempted minus confirmed, componentwise. Confirmed is
  within attempted; model_inputs is zero. Cumulative allocation/copy attempts,
  actual allocations, confirmations and peaks never decrease across observations.
- Do not require actual allocated bytes <= allocation-attempted bytes. Invalid
  oversized allocator returns are recorded before rejection. Do not equate an
  aggregate union-of-storage live total to summed operation live totals, since a
  failed alias check can detect overlapping storage.
- Scope import partial equals its live bytes. Its transferred bytes sum only
  kind=import operations. Scope operations include saves as well as imports.
- Serial is unique within one context. Repeated operation histories use the
  same serial/kind/origin. Deduplicate final operation cost by parent identity
  plus serial. Scope histories, observations and final context are snapshots of
  those operations at different times. Compare immutable binding and ordered
  error/window prefixes and monotone cumulative counters; status/live bytes may
  change. Do not require whole-row equality. Reject invented contradictory
  duplicates, omitted finalized operations or double-accounted cost summaries.
- Ordinary CPU memory has all four CUDA fields null, no graphs and no workspace.
  Completed inputs do not exceed attempted inputs. Exact counts reconcile.
  Physical inputs equal logical plus preparation inputs, separately for completed
  and attempted. Validate every ordinary memory record and labeled RuntimeCost.
- Observation state/readout totals equal sums of its scope memory components.
  mutable = scope state + scope readout + context live bytes.
  total = mutable + shared weights once. Scope import bytes are already in memory;
  partial bytes are a subset. Do not add either a second time.
- Observed peak is the maximum retained simultaneous total, null for no successful
  observation. Do not substitute a sum of owner peaks or claim a continuous
  whole-process measurement.
- Each final scope token offset equals the sum of preceding available final
  attempted counters once per scope. Missing/inexact accounting means exact
  aggregate null and failed runtime. The retained lower bound equals that sum.
  Unexpected failures can omit a final scope ledger; preserve that gap and null
  exact aggregate. Never credit represented tokens or planned hits as inputs.
- Preserve separate cpu-context and cpu-context-close parent windows, operation,
  treatment and copy windows with their labels. Validate available durations and
  coverage. Never sum a parent window with a nested child.

`physical_closed=true` requires a successful final `cpu-context.closed`
observation and final closed zero context live/partial/leases/lent storage.
Within that final observation, require every opened scope to have a closed zero
import ledger, zero memory live_states/state/readout and zero live/partial/
borrowed/lent copy storage. Require those zero copy counts in final context
operations too. Cover every scope seen in any prior observation, scope ledger,
treatment allocation or associated operation. A workload can remain unopened,
and the opened-scope set can be empty after an admitted factory failure.
Earlier `scope_ledgers` precede context close and can retain live imports or
incomplete cleanup; do not require them to already have final zero storage.
An omitted earlier final scope ledger does not invalidate later complete scope
coverage, but absent final closure observation or scope coverage cannot support
true. A closed context alone does not prove closed scopes. A false flag remains
conservative even with zero retained storage. A complete runtime needs
complete treatments/requests, exact counters and verified physical closure with
no runtime errors. Failed runtime shapes remain failed after successful artifact
publication. Neither status authorizes a scientific gate.

## Exact formed-byte publication

Use fixed basenames `manifest.json`, `execution.bin`, `report.emend`, `index.json`
and `.emend-terminal.json`. The index has exact schema/mechanism/scientific fields,
parent identity, publication_boundary=`payloads-and-index`, and four unique
entries for manifest, attestation, report and terminal. Every entry declares raw
or `emend-artifact-v1` encoding, stored length/hash; the report also declares its
exact decoded length/hash. Terminal success allocation is 1024 ASCII spaces.
The reader returns its own index identity too. Before reading payloads, require
exact index length plus all four indexed stored lengths counted once to fit
stored_limit. Bound raw manifest and attestation reads by their declared receipt
and supplied limits. No arbitrary path or filename is accepted from an index,
and the ordinary study reader rejects this schema.

Preencode the report exactly once. Verify codec round-trip and explicit stored
and decoded ByteIdentity values during preparation. Bind a StoredArtifact to the
actual absolute output path only during publication or reading. Derive the complete
index bytes from exact known identities and fixed names before store creation.
Keep reservation metadata outside those bytes to avoid a size fixed point.

For complete byte lengths M=manifest, A=raw attestation, C=encoded report,
I=index and T=1024, reserve exactly:

```text
R = T + max(2*M, M+2*A, M+A+2*C, M+A+C+2*I)
```

This unit uses `ArtifactStore.create_output`, so immutable baseline B is zero.
Six peak entries cover terminal, earlier finals, current stage and current final.
The output parent must already exist. Reject insufficient total_limit or entry
capacity before creating the output; preserve exact prepared data for review.
Publish M,A,C,I in that order through publish_raw. Do not recompress C or derive
receipts from a later different envelope. Check returned identities and complete
store inventory against expected paths/identities before publishing the index.

On any publication interruption/failure, retain its original cause, attempt the
existing one-shot incomplete terminal, and unconditionally attempt store close.
Retain terminal and every close failure in order. If close fails after index
publication, keep that error in memory and report publication boundary separately;
do not claim that the index attests successful close or silently rewrite its
bound bytes. The terminal remains explicitly incomplete when used. Permanent
write failure/process death/final-close failure can prevent durable full output.

The formula covers these already formed local files only. Prerequisites,
historical evidence, logs, outer directories and a future scientific attempt
need separate verified parent inventory once. No fresh local allowance proves
fit under the frozen 64 MiB complete-attempt ceiling.

## Focused controls

Core tests block torch, fla, triton, tokenizers, transformers, safetensors,
numpy and emend.backend imports throughout import/preparation/reading/publication.
Construct scalar fixtures through the explicit accepted schema; optionally use
TYPE_CHECKING runtime types for annotations. Verify:

- Complete and failed profiles round-trip exact bytes and every physical identity.
  Recorded plan paths may exist or be unavailable without reader filesystem use.
- Canonical source, execution, raw attestation, child/parent bindings and each
  request/origin are recomputed. Reject altered/rehashed identities, invented
  hits, wrong saved_by, omitted/reordered requests, no-op drift and false closure.
- Failed lookup before ancestry assignment, failed request beside skipped event,
  complete request before adoption failure, null/inexact counters and conservative
  false closure remain honest readable failures.
- Fault immediately after handle insertion and before request completion, and
  after deletion adoption but before event return. Retain the failed insertion
  and separately accepted revision without inventing complete request/event rows.
  Verify closure from the final observation after context cleanup, including a
  failed earlier scope ledger and an admitted failure with no opened scope.
- Contradictory operation histories, double counting, bad unknown/partial/input
  arithmetic, CUDA fields, forged peaks and invented accepted revisions fail.
  Legitimate failed oversized allocations/overlaps are not rejected solely by
  invalid universal inequalities.
- Every failure occurrence and captured/leaf partial tuple survives in order,
  including repeated exception objects, grouped causes, interruptions and signed
  diagnostic IDs. Error text/unknown attributes/type names never enter output.
  Static extraction must not execute a throwing property or text conversion.
- Oversized complete errors/observations reject before store creation without
  truncation. Decode/index caps, duplicate keys, malformed codecs, symlinks,
  FIFOs, traversal names, changed identities and nonblank terminals are rejected.
- Formed compressible and incompressible profiles publish at exact R. One byte
  below refuses before output creation. Separately drive the existing store with
  the same prepared bytes at R-1 and one entry below six to verify the predicted
  failure stage and incomplete terminal. Do not change store internals.
- Combined write/terminal/final-close faults retain all ordered in-memory causes
  and attempt every owned close. A close fault after complete index publication
  cannot become successful final closure.
- The unchanged ordinary study reader rejects this index version. Existing
  ordinary formats and all their source bytes stay unchanged.

Optional CPU tests run separately. Reuse the existing storage-only fixture and
CUDA/model/driver guards from `tests/test_cpu_snapshot_runtime.py`, importing
those helpers from tests without editing them. Use pinned Cache/FLALayer storage,
all 96 fields and BF16 readout. A small frozen Linear placeholder is allowed.
Never construct the real model, config, tokenizer or checkpoint. Assert CUDA
uninitialized before/after and no forbidden-call denials. Round-trip an actual
returned complete result and focused failed results for save/import interruption,
configured-device mutation, unreturned allocation and grouped repeated failures.
A core-only subprocess must read the resulting actual CPU artifact bytes with
scientific imports denied. It must reject tampered versions semantically.

## Commands and delivery

Use the existing interpreters only. Set an absolute writable task-local TMPDIR.
No installation or dependency resolution is permitted.

```sh
mkdir -p .cache/tmp-plan015
TMPDIR="$PWD/.cache/tmp-plan015" PYTHONDONTWRITEBYTECODE=1 \
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src \
/home/qvost/Projects/emend/.cache/core-env/bin/python \
-m pytest tests/test_cpu_snapshot_artifacts.py -q
```

```sh
TMPDIR="$PWD/.cache/tmp-plan015" CUDA_VISIBLE_DEVICES='' \
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src \
OMP_NUM_THREADS=1 \
/home/qvost/.t3/worktrees/emend/emend-pinned-backend/.venv/bin/python \
-m pytest -p no:cacheprovider tests/test_cpu_snapshot_artifacts_runtime.py -q
```

```sh
TMPDIR="$PWD/.cache/tmp-plan015" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
/home/qvost/Projects/emend/.cache/core-env/bin/python \
-m mypy --strict --follow-imports=silent --cache-dir=/dev/null \
src/emend/_cpu_snapshot_artifacts.py tests/test_cpu_snapshot_artifacts.py
TMPDIR="$PWD/.cache/tmp-plan015" CUDA_VISIBLE_DEVICES='' \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src OMP_NUM_THREADS=1 \
/home/qvost/.t3/worktrees/emend/emend-pinned-backend/.venv/bin/python \
-m mypy --strict --follow-imports=silent --cache-dir=/dev/null \
src/emend/_cpu_snapshot_artifacts.py tests/test_cpu_snapshot_artifacts_runtime.py
```

```sh
TMPDIR="$PWD/.cache/tmp-plan015" \
/home/qvost/Projects/emend/.cache/core-env/bin/python -m ruff check \
src/emend/_cpu_snapshot_artifacts.py tests/test_cpu_snapshot_artifacts.py \
tests/test_cpu_snapshot_artifacts_runtime.py
TMPDIR="$PWD/.cache/tmp-plan015" \
/home/qvost/Projects/emend/.cache/core-env/bin/python -m ruff format --check \
src/emend/_cpu_snapshot_artifacts.py tests/test_cpu_snapshot_artifacts.py \
tests/test_cpu_snapshot_artifacts_runtime.py
git diff --check
```

All commands must exit zero. Do not rerun unchanged whole backend/copier/study/
assay/store/reader suites. Keep failed commands and optional warnings in logs.
Deliver COMPLETE/STOPPED, per-step results, exact commands/counts, failure and
warning history, every changed hunk, all three hashes and an explicit binding to
this plan/source. Leave the three files unstaged/uncommitted. Independent cold
review and coordinator focused final-byte checks precede integration.

## Stop conditions and deferred work

Stop for source drift, a fourth editable file, new dependency/install, required
real-model/CUDA work, a scientific release assumption, two failures after a
focused correction, unrepresentable returned diagnostics, unknown storage
custody or a need to weaken validation or discard complete failures. Report the
concrete incompatibility and retained evidence. Do not reinterpret this plan as
authorization to widen scope or run a fresh model attempt.

The historical assay assembler still needs a later separate reviewed unit for
verified physical encoded reads, a canonical logical legacy embedded index and
separate physical identities. No assay mechanism switch belongs here.

Full parity remains failed at 33/40 pairs and 41/48 comparisons, with 16 complete
128-token answer sides and 37,281 inputs. Lifecycle/mutation remain unreached.
Fresh 18-role evidence, simultaneous resources, complete attempt time, retained
output fit, verified execution, v1/v2 quality, representation and learning gates
remain incomplete. The original resource failure does not admit v2. Future
learned-cost claims need tuned replay with justified quality/numerics. Planned
480 requests remain unattempted with null lookup. No CPU persistence success
changes any of these gates or proves a universal durable failure-output bound.
