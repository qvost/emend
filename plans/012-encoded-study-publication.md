# Plan 012: Publish encoded study reports and inspect both storage versions

> **Executor instructions**: Read this plan and the in-scope files completely.
> Implement the writer and reader migration together in one isolated checkout.
> Run the focused commands below and deliver the diff uncommitted. The
> coordinator owns this plan, the index, review, integration, commits and pushes.
> Stop on a STOP condition. The user waived routine Plannotator approval.
>
> **Drift check**: `git diff --stat 36bb51a4d02ab696f4320bc4da7f26a725cb1415..HEAD -- src/emend/_artifact_store.py src/emend/_study_artifacts.py src/emend/study.py src/emend/assay.py tests/test_artifact_store.py tests/test_study_artifacts.py tests/test_study.py tests/test_assay.py`

## Status

- Priority P1, effort L, risk HIGH at ownership, compatibility and failure boundaries.
- Depends on reviewed Plan 007, Plan 009 and the integrated Plan 011 implementation.
- Category: migration.
- Planned at `36bb51a4d02ab696f4320bc4da7f26a725cb1415`, 12 December 2026.
- The design passed independent review. Implementation and scientific results
  remain pending.

## Why this matters

Study publication still stores the full scalar report as raw JSON. Assay
inspection reads each child through a hard-coded `report.json` path. Publish
only the study report through the existing lossless codec, preserve its exact
decoded bytes, and migrate the actual assay reader in the same unit. This
provides storage relief for reports that fit the declared limits. It does not
prove that a future assay, its complete historical inventory or every failure
report will fit.

## Current state and source binding

The core package requires Python 3.11 and has no runtime dependencies. Match
the frozen, slotted dataclasses, exact integer validation and fixed public
failure messages in `_artifact_store.py`. Keep optional model imports lazy.
The approved Python recurrent architecture and runtime ownership remain in
`docs/architecture.md` and `docs/ownership.md`. This migration changes artifact
ownership only. It does not change state ownership or scientific policy.

These are the source hashes after reviewed Plan 011 integration:

| File | SHA-256 |
|---|---|
| `src/emend/_artifact_store.py` | `ad2df78e3e93a8fc4592c38c7f9109f617d9df232042df95b29c83bc8889b1d1` |
| `src/emend/_artifact_codec.py` | `e9e201c8fbcb053720f07872874f0b4b911486e8ceccdcf329f21cecb9ea3884` |
| `src/emend/study.py` | `11fa64a6a29d2b92690d8d9a533942e05d0a98ae6ff0cc87b40c52ff0dd2e9ca` |
| `src/emend/assay.py` | `7cf0ae067c36477799aaab343fbc0e9086236a80c3da4a3db7a8a6c5e737f054` |
| `tests/test_artifact_store.py` | `bb8f9c16cefadeb85e02b3ccf2f0c9de0b613a0551b914ceffd9caf34faa8940` |
| `tests/test_study.py` | `6d8fbb54ebc050a9d23f16a58bb38adc4922a131ab26c8127203393038dc3bf6` |
| `tests/test_assay.py` | `c5e377546e369c9c120445eeda21eb6af6e2e02af8a86f618fd0ab17bee0d047` |

Plan 011 was integrated and pushed at
`36bb51a4d02ab696f4320bc4da7f26a725cb1415`. Its implementation changes only
the store and its tests. Its required API
is `read_stored_artifact(artifact: StoredArtifact, *, stored_limit: int,
decoded_limit: int) -> bytes`. It verifies both identities through bounded,
no-follow reads, opens the leaf with `O_NONBLOCK`, and retains ordered cleanup
failures. The coordinator reviewed the exact two-file delta and independently
passed 156 focused tests, strict mypy, Ruff, formatting and whitespace checks.
Recheck the table before implementation. Any other source drift requires
coordinator review before implementation.

Read these complete paths before editing:

- `study.py:1600` writes raw manifest, optional execution wrapper, report and
  index. `_SCHEMA` is shared by the decoded report and manifest. Do not bump it
  globally for a storage change. `_encode` preserves compact sorted ASCII JSON.
- `study.py:1750` currently reserves output with `output.mkdir()` before model
  loading. The store must take that reservation before load instead.
- `study.py:1897` catches only `Exception` and converts publication into one
  `_error`. `_errors` at line 196 preserves every grouped leaf and interruption.
- `_artifact_store.py:449` inventories all declared existing roots and then
  creates a fresh descendant output. `_artifact_store.py:628` publishes only
  encoded bytes, reserving staging and final paths together.
- `_artifact_store.py:199`, line 216 and line 233 can discard close failures.
  Publication at line 710 can also suppress its staging close failure. Plan
  011 leaves those writer paths unchanged. This unit must preserve those errors
  before using the writer in study execution.
- `_scan` separately discards file and nested-directory close failures after
  a primary error. Include its descriptor cleanup and group propagation in
  the same ordered-error correction. Scanning the blank terminal is already
  reachable on the first publication.
- `assay.py:2132` gives a child the remaining allowance after prerequisites,
  prior child files and the parent's existing reserve. `_schedule_plan` at
  line 2225 puts that allowance in the child's resource plan.
- `assay.py:2631` records `child_index` only when the child call returns. Its
  failure branch preserves a child report with `child_index=None`.
- `assay.py:3154` directly reads `report.json`. It verifies that the child index
  occurs in the parent inventory, but does not parse that child index.
- `assay.py:1567` consumes embedded raw preflight objects and validates their
  canonical identities. This is a different representation and remains raw.
- `assay.py:2389` publishes the outer report, decisions and index as raw JSON.
  Its inventory already hashes physical child files without decoding them.

Current output admission is:

```python
output, manifest = _admit(source, workload, plan, methods)
try:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir()
except OSError as error:
    raise StudyAdmissionError("cannot reserve a new artifact directory") from error
```

Calling `ArtifactStore.create` over the assay root with the child's remaining
allowance would charge prior children twice. Calling it after `output.mkdir()`
would reject the already reserved output. Resolve both boundaries below.

## Scope

The executor may change only these eight files:

- `src/emend/_artifact_store.py`
- `src/emend/_study_artifacts.py`, new
- `src/emend/study.py`
- `src/emend/assay.py`
- `tests/test_artifact_store.py`
- `tests/test_study_artifacts.py`, new
- `tests/test_study.py`
- `tests/test_assay.py`

Keep codec bytes, existing identity dataclasses and encoding tag unchanged.
Keep public result schemas, canonical manifest and attestation meanings, score
arithmetic, treatment ordering, admission policies, calibration/evaluation
decisions and historical files unchanged. Do not change the parent's raw
publication helpers, reserve size or evidence-bundle representation. No old
artifact rewrite, deletion, raw fallback, format sniffing or compression-ratio
admission belongs to this unit.

Use only the existing core environment and disposable test fixtures. No model
or tokenizer construction, optional scientific import, GPU/CUDA command,
installation, dependency resolution, scientific artifact writes or subagents.
The executor must not commit, push, edit plans or change package exports.

## Ownership and store APIs

Add this exact private constructor while preserving `ArtifactStore.create`:

```python
ArtifactStore.create_output(
    *, output: Path, total_limit: int, terminal_bytes: int, max_entries: int,
) -> ArtifactStore

store.publish_raw(name: str, payload: bytes, *, stored_limit: int) -> FileIdentity
```

`create_output` exclusively creates the fresh output under an existing parent.
Traverse the absolute parent through no-follow directory descriptors. Register
each acquired descriptor before another fallible operation. The resulting
store owns and inventories exactly the new output subtree, with a held root
descriptor independent of its held output descriptor. It never scans siblings,
parent output or prerequisite directories. Its local baseline is empty and its
actual terminal allocation is charged before return. Reuse the common store
initialization and terminal preparation. Do not implement a second publisher.

`create_output` rejects an existing output, symlink/special parent, unavailable
safe-open/preallocation support or insufficient terminal/entry allowance before
any model load. Retain any files created before construction failed. The
failure must preserve all acquired-descriptor cleanup errors in order.

`publish_raw` validates exact bytes and positive stored limit before I/O. Share
the existing tracked transport with encoded `publish`. Both operations scan,
admit the entire physical peak, write completely, fsync, link without overwrite,
fsync, unlink only their successful staging name and fsync again. Use the same
failed-write latch, conservative reservations and immutable receipts. A raw
receipt has physical identity only. Do not label it encoded or invent a decoded
receipt. Retain the existing conservative two-path byte charge for both forms.

Fix the two writer traversal helpers, `_scan` descriptor cleanup, and
constructor/publication cleanup only as needed to make every acquired
descriptor tracked and every failure visible.
On primary failure, attempt all owned cleanup once and preserve the primary
leaf first, followed by cleanup leaves in attempted order. On interruption,
perform the same cleanup and preserve the original `BaseException`. Never retry
an ambiguous close, hide its error, or close a borrowed descriptor. Reuse Plan
011's cleanup conventions without weakening its read behavior or error order.

In `_execute_study`, preserve `_admit`'s canonical containment checks and exact
manifest encoding, and preserve parent-directory creation. Separately form
the absolute lexical `plan.output` without `resolve`, reject `..`, and pass
that lexical path to `create_output` instead of calling `output.mkdir()`.
Do not pass `_admit`'s resolved output to the constructor. Resolution would
erase a supplied symlink before no-follow traversal could reject it. Keep the
resolved output identity for manifests and returned artifact paths. A supplied
symlink ancestor or leaf must fail before `_load_weights`, before a borrowed
treatment starts and before any model scope opens. This does not claim that
parent-directory creation performs no filesystem work. Use these constants:

```python
STUDY_INDEX_SCHEMA = "emend-replay-study-index-v2"
STUDY_DECODED_LIMIT = 64 * 1024 * 1024
STUDY_INDEX_LIMIT = 16 * 1024
STUDY_TERMINAL_BYTES = 1024
STUDY_MAX_ENTRIES = 32
```

The 64 MiB decoded ceiling is a separate scalar-report safety bound, chosen to
retain the preexisting assay-sized maximum while allowing a smaller stored
allowance to benefit from encoding. It is not a host-memory peak guarantee or
a change to scientific resource constants. The format permits one report and
at most four referenced files. Validate that cardinality before payload reads,
and invoke the decoder once, so extra entries cannot multiply the decoded cap.

Store these constants in `_study_artifacts.py`. The local store's `total_limit`
is exactly `plan.resources.retained_artifact_bytes`. A standalone run owns its
new subtree within that allowance. A borrowed run owns its new subtree within
the remaining allowance passed by its parent. Parent execution is sequential.
It must not write into that subtree while the child store is open. On return or
failure, retained child files become immutable parent inventory and are charged
by the parent's next scan. The child never adds prerequisite or sibling bytes
to its local allowance. Do not call this complete historical accounting.

## Versioned study index and read API

Create a standard-library-only `_study_artifacts.py`. It may import the codec
and store, but must not import `study`, `assay` or optional scientific modules.
Use frozen, slotted `StudyArtifacts` with these fields:

```python
index_schema: str
report: bytes
manifest: bytes
execution: bytes | None
files: tuple[FileIdentity, ...]
```

`files` contains sorted absolute physical identities for the referenced files,
excluding the index itself. Add:

```python
def read_study_artifacts(
    index: Path, *, stored_limit: int, decoded_limit: int,
) -> StudyArtifacts:
    ...
```

Require positive built-in limits. Read the raw index with a 16 KiB bound through
tracked no-follow descriptors and `O_NONBLOCK`; reject nonregular files, growth,
truncation and cleanup failure. Reuse that bounded raw reader for raw entries.
Do not use an unbounded `Path.read_bytes()` after a stat check. Raw identity
verification must finish before parsing the corresponding JSON in the caller.
Use fixed `ValueError` messages for malformed study structure and preserve
operational causes. Preserve store reader failures with their original cause.

Choose the branch from the exact index schema, before reading any report:

- Legacy `emend-replay-study-v1` uses raw `manifest.json`, raw `report.json` and
  optional raw `execution.json`. Each entry has only `path`, `bytes`, `sha256`.
- Version two uses raw `manifest.json`, encoded `report.emend`, optional raw
  `execution.json`, and the raw 1024-byte `.emend-terminal.json` allocation.
  The top-level keys are exactly `schema_version`, `publication_boundary` and
  `files`. The boundary is exactly `payloads-and-index`.

Version two raw entries have exactly `path`, `encoding`, `bytes`, `sha256`,
with `encoding="raw"`. The report entry adds `decoded` and uses
`encoding="emend-artifact-v1"`. Its `decoded` object has exactly `bytes` and
`sha256`. All entry `bytes` and `sha256` fields continue to mean physical stored
bytes. The decoded fields describe the exact canonical report bytes supplied
to the codec. Require exact nonnegative integers and lowercase SHA-256.

Require exactly one manifest and report, at most one execution wrapper, unique
entries and the version's exact basenames. Reject unknown versions, missing
schema, duplicate/mixed raw and encoded reports, extra encoding fields in
legacy entries, unexpected paths and extra version-two fields. No magic-byte
sniffing or raw fallback is permitted. Legacy top-level report/index fields
already accepted by the historical format remain compatible.

For encoded reports, build a `StoredArtifact` from the validated parent-relative
path and both identities, then call Plan 011's persisted reader. Enforce both
caller limits, the 64 MiB report ceiling and the complete stored-file sum plus
index length before payload reads. Static files are raw and separately bounded
by the supplied stored allowance. Require the version-two terminal to match its
physical identity and contain exactly 1024 spaces. A written incomplete terminal
therefore cannot pass this success-index reader after someone rehashes it.

`read_study_artifacts` returns verified payload bytes. It does not classify a
study as operationally successful, prove descriptor closure or establish a
scientific gate. Keep the decoded report's schema `emend-replay-study-v1` and
all decoded semantic checks in the existing callers.

## Publication sequence, limits and failure meaning

Use one store for the full study lifetime. Its creation precedes model load.
All study files go through that store. After runtime cleanup and evaluation:

1. Publish the exact resolved `manifest.json` and optional exact execution
   wrapper bytes through `publish_raw`. Never reencode the incoming parent
   attestation to derive provenance. Preserve Plan 010's raw-attestation binding.
2. Finish the existing publication timer through static publication. Preserve
   all timer errors in the candidate report. Its coverage remains partial and
   explicitly excludes final report/index publication and store closure.
3. Encode the final candidate report exactly once with `study._encode`. Reject
   a decoded report above 64 MiB without trimming rows, errors or partial IDs.
   Publish `report.emend` with the codec and local stored limit. Never also
   write `report.json` for a new run.
4. Take a complete local inventory. On the successful path it must contain only
   the exact static files, encoded report and blank terminal. Construct the
   sorted version-two index from their receipts, including the report's decoded
   identity. Check its 16 KiB bound, then publish raw `index.json` last through
   `publish_raw`. The index excludes itself from its file list.
5. Attempt store closure. Return the report only if publication and every close
   completed without error. Never assign a successful child index before this.

At every ordinary write the store admits its existing local files and terminal
plus both staging and final lengths. These are finite checked physical bounds,
not a future compression-ratio guarantee. A successful result means its exact
decoded report was at most 64 MiB, its index was at most 16 KiB, its retained
local bytes and conservative publication peaks fit its local allowance, and
all required store cleanup returned successfully. Do not lower the decoded
ceiling to the child's remaining disk allowance. That would defeat encoding.

Failure reports have no universal finite maximum. `_errors` can retain an
arbitrary number of hook-supplied group leaves. Preserve its complete in-memory
evidence and order, including emitted partial IDs and all runtime cleanup.
Eligible failed reports that fit the same limits may be encoded in full. An
oversized failure report stops publication and attempts the existing one-shot
incomplete terminal. It never becomes a truncated complete report.

On any publication failure, disable ordinary writes, retain all partial/staged/
final files, attempt the matching fixed terminal while its held descriptor is
available, then attempt every remaining close. Preserve errors in this order:
existing runtime primary and cleanup, publication/timing failures, terminal
failure if any, descriptor-close failures. Do not replace an earlier primary.
Retain all publication leaves using `_errors`, rather than one `_error`.
`StudyArtifactError.original` must accept `BaseException` and preserve the full
ordered underlying publication/terminal/close group. Its report is failed and
contains the same scalar error leaves. Keep arbitrary exception text omitted.
Preserve the latest report candidate, including publication timer errors, when
constructing that failed report. Rebuilding it from the prepublication report
must not discard errors already collected inside `_publish`.
Ensure store cleanup also runs if report assembly exits before `_publish`.

After an otherwise successful final index write, a close error raises
`StudyArtifactError`. The terminal descriptor may already be closed, so no
terminal success may be claimed and no path reopen, overwrite or retry is
allowed. The v2 index states only the payload-publication boundary. It cannot
attest its own final descriptor close. A standalone index alone is therefore
insufficient evidence of operational success. This is an explicit limitation.

In an assay, a child call that raises leaves `child_index=None`. Preserve every
publication/terminal/close leaf from `failure.original` in the parent's existing
`child.publication` error path, preserve the failed child treatment, and block
further unsafe work. The parent index inventories all retained physical files,
including any physically complete child index whose call failed. Mere presence
in that inventory must not grant the child a successful result. Inspection must
return the persisted parent's failed outcome with its errors intact and deny
scientific admission. No local file protocol detects total fabrication that
removes every error and rewrites every self-asserted hash. This unit makes no
such claim.

The terminal keeps `evidence_complete=false`,
`current_inventory_complete=false` and `failure_cap_proven=false`. It has no
full error array or partial-ID list. If its write, fsync or later cleanup fails,
the in-memory exception remains the available evidence. Neither preallocation
nor this migration proves complete durable failure retention.

## Assay compatibility and semantic checks

Replace the physical child-report read and its lexical path handling in
`inspect_report`. Read the child index with `read_study_artifacts`, then parse
the returned report
and execution JSON and retain every existing lifetime, treatment, memory,
attestation, score and decision check. Convert malformed study artifacts into
the existing assay admission error category with a fixed message and cause.
Supply `min(ARTIFACT_CAP, evidence.resources.retained_artifact_bytes)` as the
stored reader allowance and `STUDY_DECODED_LIMIT` as its decoded allowance.
The child's creation-time remaining allowance is not reconstructed by inspection.

Preserve the lexical `schedule.child_index` path. Make a relative path absolute
without resolving any component, reject `..`, check lexical containment under
the established assay root, and pass that path to `read_study_artifacts`.
Remove the existing child-index `resolve()` at this boundary. Do not substitute
a resolved path from `resolve_artifacts`, since that helper follows symlinks.
The new byte reader must reject a symlink in any child path component through
the actual assay inspection call. Keep prerequisite and parent raw readers
outside this migration; their existing resolution is no substitute for the
child reader's own no-follow checks.

Before accepting any child payload, require each returned physical identity
to appear in the already verified outer assay inventory at exactly its relative
path with equal stored length and SHA-256. Child paths must remain beneath the
assay root. Checking only that the child index itself occurs is insufficient.
Never reinterpret an outer `Artifact` identity as a decoded identity.

Legacy parent reports and their raw child indices remain readable. Keep the
outer assay report/index, manifests, attestations, decisions and simplification
reader raw. The embedded `study-preflight.study_reports` representation remains
legacy raw. Explicitly reject a version-two embedded `study_index` there rather
than reencoding decoded objects and comparing them with stored-envelope hashes.
Continue accepting the existing embedded fixture with no index schema and the
legacy schema. A future encoded evidence-bundle representation is separate work.

## Steps and focused verification

Read existing CPU doubles and fault controls before implementation.
`tests/test_study.py:614` checks physical index identities, line 831 checks
publication refusal, and line 1286 checks grouped partial-answer retention.
`tests/test_assay.py:855` checks primary/cleanup ordering, line 1183 deliberately
rehashes semantic tampering, and line 1293 checks failed child inspection.
Adapt their report helpers for explicit versions, preserving those semantic
tests. Do not weaken them to stale-hash rejection.

1. Implement tracked subtree creation and the shared raw/encoded transport.
   Run only `tests/test_artifact_store.py`. Check existing `create`, Plan 011
   persisted reads and instance reads still pass alongside the new faults.
2. Implement the versioned byte reader and its new focused test file. Run
   `tests/test_study_artifacts.py`. It must verify legacy and encoded fixtures
   without importing `study`, `assay` or optional scientific modules.
3. Migrate study ownership and publication, then the actual assay reader and
   child failure transfer. Update the narrowly affected test helpers. Run the
   combined four-file suite once after those dependent changes.
4. Run lint, format, strict typing, whitespace and scope checks below. Deliver
   exact exits, changed-file hashes and the uncommitted diff. The coordinator
   independently reviews every hunk before integration.

Use the existing environment without dependency resolution:

```sh
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/qvost/Projects/emend/.cache/core-env/bin/python -m pytest tests/test_artifact_store.py
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/qvost/Projects/emend/.cache/core-env/bin/python -m pytest tests/test_study_artifacts.py
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/qvost/Projects/emend/.cache/core-env/bin/python -m pytest tests/test_artifact_store.py tests/test_study_artifacts.py tests/test_study.py tests/test_assay.py
/home/qvost/Projects/emend/.cache/core-env/bin/python -m ruff check src/emend/_artifact_store.py src/emend/_study_artifacts.py src/emend/study.py src/emend/assay.py tests/test_artifact_store.py tests/test_study_artifacts.py tests/test_study.py tests/test_assay.py
/home/qvost/Projects/emend/.cache/core-env/bin/python -m ruff format --check src/emend/_artifact_store.py src/emend/_study_artifacts.py src/emend/study.py src/emend/assay.py tests/test_artifact_store.py tests/test_study_artifacts.py tests/test_study.py tests/test_assay.py
PYTHONPATH=src /home/qvost/Projects/emend/.cache/core-env/bin/python -m mypy src/emend/_artifact_store.py src/emend/_study_artifacts.py src/emend/study.py src/emend/assay.py tests/test_artifact_store.py tests/test_study_artifacts.py tests/test_study.py tests/test_assay.py
git diff --check
git diff --name-only
git ls-files --others --exclude-standard
```

Every verification command must exit zero. The two final path lists must
contain only the eight permitted files. Run no unchanged backend suite.

## Required acceptance and fault controls

- Roundtrip the real new study writer through the persisted reader. Compare
  exact decoded report bytes with `_encode` of the returned report, and compare
  manifest/execution bytes and their existing digests without normalization.
  Assert no new `report.json`, no raw fallback and an explicit v2 index.
- Use a deterministic repetitive scalar report fixture whose raw report plus
  static files exceeds a selected local disk allowance while its full encoded
  publication peaks, terminal and raw index fit. The new production publisher
  must succeed and report exact stored/decoded identities. This proves actual
  local storage relief for that fixture only. Also test incompressible expansion.
- Reject exact one-byte stored/decoded/index overflow, including an oversized
  declared decoded identity before opening or decompressing. Never treat the
  sampled compression ratio as admission. Verify every retained and staged
  file stays charged, with no released reservation reused after uncertainty.
- Before-load faults cover existing output, parent no-follow rejection,
  terminal capacity/preallocation/fsync and multi-component traversal open or
  close failure. Assert neither `_load_weights` nor a borrowed scope runs.
  Test a symlinked ancestor through the actual study entry point, not only the
  store constructor. Preserve the accepted canonical manifest identity.
- Multi-child CPU assay fixtures include preexisting siblings/prerequisite
  charges, successful children and a failed staged child. Verify a child's
  subtree allowance charges its own files once, the parent's subsequent used
  count charges all retained child paths once, and a next child cannot reuse
  failed bytes. Keep parent reserve and raw publication behavior unchanged.
- Cover both index versions through the actual assay inspection path. Reject
  unknown/missing schema, mixed formats, duplicates, path escape, symlinks,
  FIFO/special leaf, growth/truncation, corrupt stored/decoded identity, missing
  outer membership and mismatched outer physical identity. Reject rehashed
  semantic treatment/provenance/memory tampering after decoding.
  Exercise symlinked child-index ancestors through actual `inspect_report`,
  proving that no caller resolves them before the new byte reader.
- Inject short/zero writes, scan, codec, fsync, link, unlink, report/index write,
  terminal and each descriptor-close failure, including interruptions and
  multiple simultaneous errors. Assert immutable older files, retained partial
  names, stopped normal writes, single terminal attempt, all cleanup attempted
  once and complete ordered in-memory errors with the original primary.
  Include inventory file-read plus close failure and nested-directory
  traversal plus multiple close failures. Preserve the original primary first
  and every attempted-close leaf afterward through `_scan` and publication.
- Inject an unbounded-by-contract grouped error large enough to exceed the
  report bound using a lowered test limit. Preserve every leaf and partial ID
  in the exception report. Persist only the honest incomplete terminal if it
  succeeds. Do not truncate or label the failure durable-complete.
- Inject close failure after successful index publication. Assert failed
  `StudyArtifactError`, all close leaves retained, no successful return and no
  terminal claim after its descriptor is unavailable. In a borrowed child,
  assert `child_index=None`, persisted parent failure with ordered errors,
  normal inspection returning failed, and denied scientific admission.
- Keep legacy embedded preflight fixtures accepted and encoded embedded fixtures
  rejected explicitly. Outer raw report/index/decision paths retain their
  schema and physical hash meanings. Block optional scientific imports during
  the core tests through the existing fixture pattern or a scoped import guard.

## Done criteria and STOP conditions

Done requires all eight-file scope checks and focused commands to pass, the
actual publisher/assay reader to use the versioned format, legacy fixtures to
remain readable, and every fault control above to have an explicit assertion.
The coordinator must review the integrated Plan 011 delta and the final diff.
No model command or scientific milestone follows from this completion.

Stop and report rather than improvise if:

- Plan 011 is absent, unreviewed, violates its frozen API, or unexpected source
  drift changes any described ownership, identity, semantic or error behavior.
- A shared writer transport cannot preserve existing store behavior within
  scope, or a cleanup path loses an acquired descriptor or ordered error leaf.
- A child must scan sibling/prerequisite roots against its remaining allowance,
  or another owner writes its subtree during the local store lifetime.
- Compatibility requires changing decoded result schemas, canonical digests,
  parent raw writers, existing scientific policies or evidence-bundle formats.
- An oversized report needs row/error/partial-ID removal or raw fallback to
  fit. Return failed evidence and an incomplete terminal attempt instead.
- Acceptance requires the standalone index alone to certify the final close,
  universal complete failure retention, complete retained historical accounting
  or future assay fit. Those claims exceed this protocol and remain unresolved.
- Required core tools are absent, a check fails twice after a focused fix, or
  implementation needs an out-of-scope file or optional scientific dependency.

## Maintenance and remaining gates

Future raw or encoded file roles must extend the closed storage schema and its
reader/writer tests together. Future changes to publication or descriptor
ownership must recheck the payload-publication boundary and parent outcome.

Before a later model release, separately review complete retained roots and
their exclusive owners, immutable history/prerequisite/log charges, measured
future success and failure output requirements, parent report/index peaks and
the actual remaining capacity. A finite operational error contract would need
explicit design and review. Compression and an incomplete terminal cannot
supply it. Full parity, lifecycle/mutation, refreshed prerequisite, resource,
frozen task, representation and learned-quality gates remain unresolved.

## Coordinator design review

The independent read-only review found two blocking specification gaps. Early
path resolution could hide a symlink from the store and child reader, and
inventory cleanup could discard a close failure. The corrected plan preserves
lexical paths through both actual callers and includes `_scan` cleanup and
primary-first error groups. It requires production caller and combined-fault
controls for those changes.

The reviewer rechecked the complete corrected design at SHA-256
`8be6ee860e669b69514acd115d56e690d645e725f46bf9805086510db6e8cdeb`
and found no remaining blocker. The coordinator checked every source binding
against pushed Plan 011 at `36bb51a4d02ab696f4320bc4da7f26a725cb1415`.
This review establishes the implementation scope only. No implementation,
future capacity, complete failure retention or scientific result follows.
