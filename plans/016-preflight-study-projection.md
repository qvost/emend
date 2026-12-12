# Plan 016: Project verified study bytes for prerequisite assembly

Follow this plan in one isolated worktree. Read it completely before editing.
Deliver the two editable files unstaged and uncommitted. The coordinator owns
this plan, independent review, integration and normal pushes.

## Status and source binding

Priority P1. Effort M. Risk medium. Category artifact integrity.
Planned against `c37a76c9d41b0b5d2c5d0f2d2e0846aabfa144d7` on 13 December 2026.
This unit depends on accepted Plan012 ordinary study publication and reading.
It is independent of the running Plan015 CPU diagnostic persistence unit.
Neither unit changes scientific admission or authorizes a model command.

Read `docs/architecture.md`, `docs/ownership.md`, this complete plan and the
complete ordinary study reader. Verify these read-only source hashes:

| Source | SHA-256 |
| --- | --- |
| `src/emend/_study_artifacts.py` | `8f399f854a95e8a746afc35e758356429b4bdfacdaf9174b7a14155d8f82b8d6` |
| `src/emend/study.py` | `bd308e6a9bac95a755c44d0c4a2a01367af5786bfb318527f23d6de15ad28423` |
| `src/emend/assay.py` | `45e135e7fa257d064ccf1c95bbff6ef1a5be7426b5d17926889197c9485e6a98` |
| `src/emend/_artifact_store.py` | `896b13ece8230b9cea0c7954b77d36db77f2a20cf5ee1c08b819cecd7b2c48dc` |
| `tests/test_assay.py` | `712ac5ae2537cfd836bd10d9f45f0c4fbefdc07f143be213daf853ef116f4f6a` |
| `tests/test_study_artifacts.py` | `d2e091d88bd432a759b74f9aaecd4178d29aaf765cb9af79dd8eb2359da87f6d` |

Run `git diff --stat c37a76c..HEAD --` with those six paths. Documentation-only
changes and unrelated Plan015 files are permitted. Any listed source drift,
existing proposed module/test, dependency change or dirty baseline requires a
report before editing. Never overwrite existing work.

## Why this unit is needed

New ordinary studies publish an encoded `report.emend` and a blank terminal.
The historical ignored assembler reads every physical entry with `json.loads`.
It cannot consume either of those files as ordinary JSON. Assay prerequisites
intentionally expect a logical legacy embedded `study_index` over canonical
decoded objects named `manifest.json`, `report.json` and `execution.json`.

The prior disposable historical probe showed that this representation boundary
is feasible. It did not implement a production operation or fresh prerequisites.
This unit creates a reusable read-only projection, with exact physical identities
kept separately. It performs no full evidence assembly, publication or release.

## Existing mechanisms

`read_study_artifacts` in `_study_artifacts.py:127` verifies legacy and version-two
study files through bounded no-follow reads. It checks encoded report receipts,
aggregate stored size and the version-two blank success terminal. Its returned
`StudyArtifacts.files` contains each indexed payload identity, but not the index
itself. It deliberately returns exact bytes without parsing their JSON.

`study._encode` at `study.py:101` produces compact ASCII JSON with sorted keys
and `allow_nan=False`. In `assay.py:1610`, `_validate_prerequisites` accepts only
the logical legacy embedded index and checks every entry by re-encoding the
embedded object. The same function checks the report manifest digest and the
manifest execution-attestation digest against those canonical objects.

The full reader call chain is `read_execution_evidence`, then artifact and pin
checks, then `_validate_prerequisites`. It is core-only. Do not change that chain
or infer that projection success satisfies any scientific prerequisite.

## Editable scope

Create only:

- `src/emend/_preflight_study.py`
- `tests/test_preflight_study.py`

Existing readers, store, codec, study, assay, tests, public exports, CLI, examples,
dependencies, historical scripts and scientific artifacts remain read-only.
No Plan015 file belongs here. No model/config/tokenizer/checkpoint constructor,
CUDA operation, driver query, installation, server, PR, subagent, staging, commit
or push is allowed. Keep logs and disposable fixtures under ignored
`.cache/tmp-plan016`, using its absolute path for TMPDIR. Do not use `/tmp` or
clean historical artifacts.

## Module and result

Add one operation in the private module:

```python
read_preflight_study(
    index: Path, *, stored_limit: int, decoded_limit: int,
) -> PreflightStudyProjection
```

Use frozen typed records containing immutable bytes and tuples. Return exact
canonical manifest, report and execution bytes; canonical logical `study_index`
and `study_reports` bytes; the physical index schema and FileIdentity; all
verified indexed physical FileIdentity values; and the aggregate physical
stored bytes including the index once. A convenient named three-payload record
is sufficient. Do not expose mutable nested dictionaries as authoritative data.
No output directory is created and no caller-supplied object is trusted as a
verified reader result.

Use standard-library imports and existing core helpers only. Reuse
`read_study_artifacts`, `_raw_bytes`, `_absolute_path`, ByteIdentity and
FileIdentity. Do not copy their filesystem I/O. `study._encode` may be reused.
No optional import, dependency probe or backend import is permitted.

Define a categorized error that retains its original cause and uses fixed safe
messages. Preserve ordered descriptor/read failure causes already retained by
the underlying reader. Never retry a failed operation or substitute parsed
unverified bytes. Memory exhaustion or an interruption may propagate with its
original cause. No error implies successful projection.

## Verify the physical representation

1. Validate positive exact integer stored/decoded limits, excluding booleans.
   Cap decoded bytes at the existing 64 MiB limit. Make the explicit index path
   absolute with the existing helper without resolving symlinks.
2. Read the physical index through `_raw_bytes`, bounded by the smaller of
   stored_limit and the existing 16 KiB index cap. Parse it strictly and retain
   these exact bytes and their ByteIdentity.
3. Require exact canonical index bytes. Support only physical schema
   `emend-replay-study-v1` or `emend-replay-study-index-v2`. The former has exactly
   schema_version/files; the latter also has exactly
   publication_boundary=`payloads-and-index`. Require execution.json here,
   although the general reader permits its absence.
4. Legacy files are exactly manifest.json, report.json and execution.json.
   Version-two files are exactly manifest.json, report.emend, execution.json and
   .emend-terminal.json. Require unique fixed names and exact per-entry fields,
   raw versus encoded markers and valid stored/decoded ByteIdentity values.
   Require index bytes plus all indexed stored bytes counted once to fit the
   supplied stored limit before reading payloads. Reject unknown paths, extras,
   traversal, unsupported schemas and CPU diagnostic indices.
5. Call the actual `read_study_artifacts` once with the explicit index path and
   limits. Check its schema, exact returned filename/path set and each physical
   stored identity against the first index. Require a non-null execution
   payload. For version two, compare returned report bytes to its exact decoded
   receipt. For legacy, compare them to its raw report identity. Also reconcile
   returned manifest/execution bytes to their raw identities. The underlying
   reader verifies the terminal's exact 1024 ASCII spaces. Retain its identity.
6. Re-read the physical index through `_raw_bytes` with its original identity
   after payload verification. Reject drift. Retain the separately verified
   index identity and sorted indexed payload identities. Count every physical
   file once, including index and terminal. Do not treat logical decoded lengths
   as additional physical files or replace stored sizes with decoded sizes.

These observations do not establish a continuous filesystem snapshot, exclude
unindexed directory contents or prove final writer descriptor closure. Keep that
limit in the result documentation. Never claim a complete directory inventory.

## Construct the logical representation

Parse each of the three exact verified decoded byte strings with duplicate-key
and nonfinite-number rejection. Require a JSON object and then require
`study._encode(parsed) == exact_payload`. Reject malformed Unicode, noncanonical
spacing/key order/escapes, duplicate keys, NaN/Infinity, structural recursion and
serialization failure with categorized retained causes. A finite JSON number
that overflows to infinity must also fail. Never silently normalize evidence.

Require the ordinary report schema `emend-replay-study-v1`. Require its manifest
digest to equal SHA-256 of exact manifest bytes. Require the manifest's
execution_evidence_digest to equal SHA-256 of exact execution bytes. These are
exact lowercase digests. Preserve all other fields unchanged, including failed
runtime status, errors, raw attestation, timings and historical source pins.
The projection checks representation and these byte bindings only. Full report
semantics and scientific eligibility remain with unchanged assay validation.

Construct exactly this logical index, using the fixed order shown:

```python
{
    "schema_version": "emend-replay-study-v1",
    "files": [
        {"path": "manifest.json", "bytes": len(manifest), "sha256": sha(manifest)},
        {"path": "report.json", "bytes": len(report), "sha256": sha(report)},
        {"path": "execution.json", "bytes": len(execution), "sha256": sha(execution)},
    ],
}
```

`study_reports` contains exactly those three names and parsed objects. Encode
both logical objects canonically. Never put report.emend, the terminal, the
physical index or a physical stored receipt in the logical legacy index.
Retain physical identities separately for a later assembler to account once.
No status is assigned, upgraded or relabeled fresh by this function.

## Focused controls

The new tests block torch, fla, triton, tokenizers, transformers, safetensors,
numpy and emend.backend imports throughout module import and every operation.
Use scalar disposable fixtures only. Verify:

- Valid legacy and encoded fixtures return identical exact logical bytes and
  identities for the three decoded payloads, with different correct physical
  inventories. Verify index and terminal charges and original file preservation.
- Missing execution, unsupported and CPU schemas, unknown/duplicate/traversal
  names, extra entry fields, bad markers, changed stored/decoded identities,
  wrong bindings, missing/nonblank terminal and byte limits are rejected.
- Duplicate keys, nonfinite/overflow numbers, noncanonical JSON, wrong top-level
  types, unsupported report schema, malformed Unicode and deep recursion fail
  before any logical result returns. Retain the structural cause.
- Mutate the index between its first read and the actual reader, and between
  reader return and final recheck. Both fail. Source errors retain their cause.
  Symlinked index/ancestor/payload and FIFO inputs fail without blocking.
- Preserve a failed report as failed when its exact byte bindings are valid.
  Rewriting only status does not turn it into a passed prerequisite.
- Reuse `write_evidence` from `tests/test_assay.py` without changing that file.
  Build separate legacy/v2 physical study fixtures from its synthetic embedded
  reports. Add the ordinary report schema if needed to match the real format,
  and maintain all exact digests. Replace only the synthetic study-preflight's
  logical fields from the projection, updating its outer receipt. The unchanged
  `read_execution_evidence` must accept both under scientific-import denial.
  Altered logical digest, decoded-object drift, direct v2 embedded index and
  failed study status must fail the unchanged reader. These are scalar controls,
  not a fresh 18-role scientific bundle.
- A core-only subprocess imports and calls the operation with the same import
  denial. No backend or optional dependency appears in sys.modules. Output data
  stays byte-identical and no production reader/source file changes.

Do not rerun historical probes or whole study/assay/store suites. These new tests
exercise the actual reader and new boundary through focused fixtures.

## Commands and delivery

Use the existing core interpreter only, with no dependency resolution:

```sh
mkdir -p .cache/tmp-plan016
TMPDIR="$PWD/.cache/tmp-plan016" PYTHONDONTWRITEBYTECODE=1 \
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src \
/home/qvost/Projects/emend/.cache/core-env/bin/python \
-m pytest tests/test_preflight_study.py -q

TMPDIR="$PWD/.cache/tmp-plan016" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
/home/qvost/Projects/emend/.cache/core-env/bin/python \
-m mypy --strict --follow-imports=silent --cache-dir=/dev/null \
src/emend/_preflight_study.py tests/test_preflight_study.py

TMPDIR="$PWD/.cache/tmp-plan016" \
/home/qvost/Projects/emend/.cache/core-env/bin/python -m ruff check \
src/emend/_preflight_study.py tests/test_preflight_study.py

TMPDIR="$PWD/.cache/tmp-plan016" \
/home/qvost/Projects/emend/.cache/core-env/bin/python -m ruff format --check \
src/emend/_preflight_study.py tests/test_preflight_study.py

git diff --check
```

All commands must exit zero. Retain exact commands, logs, failure history and
warning history. Deliver COMPLETE/STOPPED with per-step results, both final
SHA-256 values, the full two-file diff and exact plan/base/source binding.
Leave both files unstaged and uncommitted for independent cold review and
coordinator verification of final bytes.

## Stop conditions and claim limits

Stop for listed source drift, an existing target file, required third editable
file, install/dependency change, real model/CUDA work, unknown read custody,
unrepresentable canonical bytes, or two failures after a focused correction.
Do not weaken validation or normalize input to bypass a stop. Keep evidence.

This operation changes representation only. It creates no evidence bundle and
establishes no fresh prerequisite, execution, task-quality, time, memory or
retained-output gate. Historical evidence remains historical. It does not make
CPU diagnostics eligible for the assay. Full parity remains failed at 33/40
pairs and 41/48 comparisons. Lifecycle/mutation are unreached. Fresh 18-role
evidence, resources, verified execution, v1/v2 quality, representation and
learning gates remain incomplete. The original resource failure does not admit
v2. No model release or universal durable failure-output proof follows.
