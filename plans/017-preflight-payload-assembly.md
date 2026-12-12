# Plan 017: Assemble ordinary preflight payloads from verified files

Follow this plan in one isolated worktree. Read it completely before editing.
Deliver the two new files unstaged and uncommitted. The coordinator owns this
plan, independent review, integration and normal pushes.

## Status and source binding

Priority P1. Effort M. Risk medium. Category artifact integrity.
Planned against `ea6f04ef5012bdb2f35f2e7c2927b53213c0dacb` on 13 December 2026.
Depends on accepted Plan016. It is independent of CPU diagnostic publication.
The user authorized implementation and focused verification without Plannotator
or routine approval. This plan authorizes no model or CUDA command.

Read `docs/architecture.md`, `docs/ownership.md`, the complete Plan016 bridge,
the ordinary reader and the unchanged assay prerequisite consumer. Verify these
read-only source SHA-256 values before editing:

| Source | SHA-256 |
| --- | --- |
| `src/emend/_preflight_study.py` | `de32a9dd5e6ec8ad643305e55301658f4c82722af57b3fda2969e503524d3fd1` |
| `src/emend/_study_artifacts.py` | `8f399f854a95e8a746afc35e758356429b4bdfacdaf9174b7a14155d8f82b8d6` |
| `src/emend/_artifact_store.py` | `896b13ece8230b9cea0c7954b77d36db77f2a20cf5ee1c08b819cecd7b2c48dc` |
| `src/emend/study.py` | `bd308e6a9bac95a755c44d0c4a2a01367af5786bfb318527f23d6de15ad28423` |
| `src/emend/assay.py` | `45e135e7fa257d064ccf1c95bbff6ef1a5be7426b5d17926889197c9485e6a98` |
| `tests/test_preflight_study.py` | `9eb589c516bad2fa408b2f596d1af569331a83ee1c313a6b7e569ee43750549b` |
| `tests/test_assay.py` | `712ac5ae2537cfd836bd10d9f45f0c4fbefdc07f143be213daf853ef116f4f6a` |
| `examples/replay_smoke.py` | `7426bfc262e090bc08dc2d02adbc24ea83e2e848df9c4f71689fa39f3580ed3f` |

Run `git diff --stat ea6f04e..HEAD --` with these eight paths. Documentation and
unrelated Plan015 files may follow the base. Listed source drift, existing new
module/test, dependency drift or a dirty baseline requires a report. Never
write over existing work or restart a terminal worker.

## Why this unit is needed

The historical ignored assembler parses every physical study file as JSON.
Accepted Plan016 replaces that invalid step with exact canonical logical bytes
and separately verified physical identities. Its tests still construct the
outer `study-preflight` object by hand at `tests/test_preflight_study.py:767`.
The consumer reads that object at `assay.py:1595`.

Create the reusable assembly operation for that one payload. It reads retained
smoke, fixture and ordinary study bytes. It copies their statuses and source
pins without treating byte assembly as scientific evidence. Full 18-role
assembly, resource-limit derivation, publication and release remain separate.

## Existing mechanisms

`read_preflight_study` at `_preflight_study.py:213` calls the actual ordinary
reader and binds first index, returned payloads and final index. It returns
exact logical `study_index` and `study_reports` bytes, the physical index and
indexed physical file identities. Those observations do not prove a continuous
filesystem snapshot, complete directory inventory or final writer closure.

The same module's `_canonical_object` rejects duplicate keys, nonfinite and
overflowing numbers, malformed Unicode, noncanonical bytes and non-object JSON.
Reuse it. Use `_study_artifacts._raw_bytes` for bounded no-follow reads and
ordered descriptor failures. Use ByteIdentity, FileIdentity and `_absolute_path`
from `_artifact_store`. Do not copy filesystem I/O or change shared helpers.

`examples/replay_smoke.py:233` writes status, checks, study_index, questions,
fixture_sha256, after_close and a claim. It derives its status from five exact
boolean checks. Those retained checks are observations. This unit does not
recompute tensors, independent answers or scientific admission.

The unchanged assay consumer requires the logical legacy study index, checks
smoke-to-fixture and report-to-manifest-to-execution bindings, and independently
rejects failed prerequisites. The historical assembler also derives new resource
limits from live admission data. Do not copy that derivation into this unit.
Frozen experiment limits remain unchanged.

## Editable scope

Create only:

- `src/emend/_preflight_payload.py`
- `tests/test_preflight_payload.py`

Existing source, tests, public exports, examples, CLI, schemas, dependencies,
historical scripts and scientific artifacts are read-only. No CPU profile
caller or assay switch belongs here. No model/config/tokenizer/checkpoint
constructor, CUDA operation, driver query, install, server, PR, subagent,
staging, commit or push is allowed.

Keep logs and disposable fixtures under ignored `.cache/tmp-plan017` and use its
absolute path as TMPDIR. Do not use `/tmp` or clean historical artifacts.

## Operation and result

Add one private operation with explicit byte receipts:

```python
read_preflight_payload(
    *, smoke: FileIdentity, fixture: FileIdentity, study_index: FileIdentity,
    stored_limit: int, decoded_limit: int,
) -> PreflightPayload
```

The caller selects receipts and paths. They become verified only after actual
reads. Accept exact FileIdentity and ByteIdentity types and positive exact
integer limits, excluding booleans. Cap decoded limits at the existing 64 MiB
maximum. Make paths absolute through the existing helper without resolving
symlinks, and require their spelling to match their normalized FileIdentity
path. Reject duplicate paths across incompatible roles.

Return frozen typed records holding immutable bytes and tuples. Include exact
smoke and fixture bytes, the actual PreflightStudyProjection, canonical payload
bytes and ByteIdentity, sorted unique physical source FileIdentity values and
their total stored bytes. Do not expose nested mutable dictionaries as verified
authoritative data. Do not accept a caller-supplied projection or parsed object.
No output directory is created and no file is written.

Define a categorized error with fixed safe text and the original chained cause.
Preserve underlying ordered read/descriptor failures. Never retry a failed read,
substitute unverified parsed bytes or call exception text conversion. Original
interruptions and memory failures may propagate. No error means successful
assembly.

## Read and bind the inputs

1. Validate receipt types, paths and limits before I/O. Require the supplied
   smoke and fixture byte lengths to fit stored_limit together, leaving positive
   space for the study. Bound each raw read by the smaller of its allowance and
   decoded_limit. Verify exact supplied bytes and SHA-256 through `_raw_bytes`.
2. Parse the exact smoke and fixture bytes with `_canonical_object`. Preserve
   all their fields, including failures, historical paths, pins, costs and
   claim text. Require smoke.status to be exactly passed or failed. Require
   smoke.checks to contain exactly closed_storage, complete, no_op, questions and
   repeat_outputs, with exact boolean values. Require passed if and only if all
   five values are true. A failed smoke remains representable.
3. Require smoke.fixture_sha256 to be the exact lowercase SHA-256 of verified
   fixture bytes. Never follow fixture.backend_evidence.path or any path recorded
   inside either JSON object. Full backend evidence checking stays with the
   unchanged all-role consumer.
4. Call the actual read_preflight_study once on the explicit study_index path,
   with stored_limit reduced by the two raw source charges and decoded_limit
   capped as above. Require the returned physical index FileIdentity to equal
   the supplied receipt. The returned study fields must come from this actual
   call. CPU diagnostic and unsupported study schemas fail through the bridge.
5. If smoke.study_index exists, require an absolute string whose lexical
   normalized path equals the explicit verified study index path. Never follow
   a recorded path, resolve symlinks, silently rewrite it or permit a conflicting
   index claim. Absence remains supported for legacy scalar retained fixtures.
6. If fixture.environment exists, require its canonical digest to equal the
   ordinary execution object's environment_digest. Do not construct a fresh
   environment, import a backend or rewrite historical environment pins. Missing
   optional fixture.environment stays missing. Other execution identity checks
   remain with the bridge and unchanged scientific consumer.
7. Re-read smoke and fixture through `_raw_bytes` with their original verified
   identities after the study call. Reject drift and retain original causes.
   These observations still do not provide a continuous snapshot.
8. Form the physical source list from smoke, fixture, physical study index and
   every indexed physical study file. Reject overlapping role paths. Sort by
   path, count each declared path once and reconcile the sum with bridge.stored_bytes
   plus smoke and fixture lengths. Require the total to fit stored_limit. A hard
   link at a distinct path remains a separately charged path. This is a declared
   source-file charge, not a complete inode or directory inventory.

## Assemble unchanged logical bytes

Produce exactly these top-level fields through `study._encode`:

```python
{
    "status": smoke_object["status"],
    "smoke": smoke_object,
    "fixture": fixture_object,
    "study_index": parsed_verified_projection.study_index,
    "study_reports": parsed_verified_projection.study_reports,
}
```

In this example, parsed_verified_projection means parsing the actual returned
canonical bytes with the same strict helper. Do not accept new supplied objects.
Require the complete canonical output length to fit decoded_limit without
truncation. Return its exact identity. The logical output has no new physical
file until a separate writer publishes it. Do not count its decoded length as
another source file or subtract retained physical study files because they are
embedded. This local source allowance is not the complete 64 MiB assay budget.

Copy status from the smoke. Never assign passed because reads succeeded, strip
errors, replace raw attestations, alter study status or relabel pins as fresh.
A passed smoke combined with a failed study stays unchanged in the assembled
objects and must fail the unchanged scientific consumer. This operation checks
representation and the stated byte links only.

## Focused controls

Block torch, fla, triton, tokenizers, transformers, safetensors, numpy and
emend.backend during initial import, every operation and a core subprocess.
Use only disposable scalar fixtures. Reuse unchanged test helpers from
`tests/test_preflight_study.py` and `tests/test_assay.py` where useful.

- Legacy and encoded ordinary studies produce identical logical payload bytes
  for the same decoded inputs and identical smoke bytes with optional
  smoke.study_index absent. Test present recorded paths separately, since
  preserving different physical paths changes the embedded smoke bytes. Verify
  exact different physical charges. Verify
  original files remain byte-identical and no output path appears.
- Accept at the exact stored source allowance and exact output decoded allowance.
  Reject one byte below either. Count index, terminal, smoke and fixture once.
  Confirm no logical decoded payload is charged as another physical source.
- Reject malformed receipt types/limits, booleans, duplicate role paths, changed
  index receipt, smoke/fixture digest or byte length drift, conflicting recorded
  study path, fixture environment digest drift and CPU diagnostic schemas.
- Reject duplicate keys, noncanonical JSON, NaN/Infinity/overflow, invalid Unicode,
  deep structures and non-object smoke/fixture inputs with retained causes.
- Symlinked source/ancestor and FIFO inputs fail without blocking. Simulate raw
  source mutation during the study call and before final checks. Original read
  and ordered cleanup causes remain available. No retry occurs.
- Preserve failed smoke and failed study fields, repeated errors, costs and old
  source pins. Require exact booleans and the stated smoke status/check equation.
- Reuse write_evidence to create separate scalar legacy/v2 physical inputs.
  Add the ordinary report schema as Plan016 controls do. Replace only the
  study-preflight bytes with the returned payload and update its outer receipt.
  The unchanged read_execution_evidence must accept both valid cases. Failed
  smoke, failed study, bad logical receipts or altered source bindings must
  fail that unchanged reader. These fixtures are not fresh 18-role evidence.
- A core subprocess imports and calls the operation under the same import denial.
  Frozen results reject mutation and no optional dependency appears in modules.

## Commands and delivery

Use the existing core interpreter, no dependency resolution:

```sh
mkdir -p .cache/tmp-plan017
TMPDIR="$PWD/.cache/tmp-plan017" PYTHONDONTWRITEBYTECODE=1 \
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src \
/home/qvost/Projects/emend/.cache/core-env/bin/python \
-m pytest tests/test_preflight_payload.py -q

TMPDIR="$PWD/.cache/tmp-plan017" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
/home/qvost/Projects/emend/.cache/core-env/bin/python \
-m mypy --strict --follow-imports=silent --cache-dir=/dev/null \
src/emend/_preflight_payload.py tests/test_preflight_payload.py

TMPDIR="$PWD/.cache/tmp-plan017" \
/home/qvost/Projects/emend/.cache/core-env/bin/python -m ruff check \
src/emend/_preflight_payload.py tests/test_preflight_payload.py

TMPDIR="$PWD/.cache/tmp-plan017" \
/home/qvost/Projects/emend/.cache/core-env/bin/python -m ruff format --check \
src/emend/_preflight_payload.py tests/test_preflight_payload.py

git diff --check
```

Every command must exit zero. Do not rerun unchanged whole assay, study, bridge,
store or backend suites. Retain exact commands, logs, warnings and failed checks.
Deliver COMPLETE/STOPPED, both final SHA-256 values, complete two-file diff and
exact plan/base/source binding. Leave both files unstaged and uncommitted for
independent cold review and coordinator checks of final bytes.

## Stop conditions and claim limits

Stop for listed source drift, existing target files, required third editable
file, installs, model/CUDA work, unknown read custody, unrepresentable canonical
bytes, changed scientific semantics or two failures after a focused correction.
Do not weaken validation, normalize unverified evidence or expand scope.

This creates no file, fresh prerequisite bundle or scientific admission. Full
parity remains failed at 33/40 pairs and 41/48 comparisons. Lifecycle/mutation
remain unreached. Fresh 18-role evidence, simultaneous resources, complete time
and retained-output fit, verified execution, v1/v2 quality, representation and
learning gates remain incomplete. The original resource failure does not admit
v2. Frozen limits and decisive historical evidence remain unchanged. Universal
durable failure-output guarantees, arbitrary groups, permanent write failure,
process death and final-close failure remain unresolved.
