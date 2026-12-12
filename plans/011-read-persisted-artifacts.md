# Plan 011: Read persisted encoded artifacts without creating a store

> **Executor instructions**: Read this plan and both in-scope files completely.
> Follow the steps and verification commands below. Stop and report on a STOP
> condition. Deliver the two-file implementation uncommitted. The coordinator
> owns this plan, `plans/README.md`, review, integration, commits and pushes.
>
> **Drift check**: `git diff --stat 55f8c7e2fdb167ff7c1d3bddf2b3dfbfe0e12c59..HEAD -- src/emend/_artifact_store.py tests/test_artifact_store.py`

## Status

- Priority P1, effort S, risk MED at file-read and descriptor-cleanup boundaries.
- Depends on Plan 007 and Plan 009, both integrated.
- Category: direction.
- Planned at `55f8c7e2fdb167ff7c1d3bddf2b3dfbfe0e12c59`, 12 December 2026.
- Implementation passed independent review and coordinator verification.
  The user waived routine Plannotator approval.

## Why this matters

The artifact store publishes encoded bytes and returns a receipt containing
both stored and decoded identities. Its reader requires the creating store to
remain open. A later process needs to verify a persisted receipt without
creating output, inventorying directories or reserving terminal storage. This
unit supplies that reader before study publication or assay inspection changes.

## Current state and source binding

Read `src/emend/_artifact_codec.py`, its tests, Plan 009 and both in-scope files.
The implementation uses only the standard library and the existing codec.
Its conventions are frozen, slotted identity dataclasses, exact argument checks,
fixed `ArtifactStoreError` codes and operational exceptions retained as causes.

At this plan's base, source identities are:

| File | SHA-256 |
|---|---|
| `src/emend/_artifact_store.py` | `b4e985bf0b0781201b6804516ca220e1069255d280251c08fffc5ebfe6ec01fa` |
| `tests/test_artifact_store.py` | `c97e8eb463e03c47def4a5ad65a30f883b81bb064e7ecec4c84e24c4258150dd` |

`StoredArtifact` at `_artifact_store.py:105` already defines the required value:

```python
@dataclass(frozen=True, slots=True)
class StoredArtifact:
    path: str
    encoding: str
    stored: ByteIdentity
    decoded: ByteIdentity
```

Its constructor requires an absolute path without `..` or null bytes, the exact
encoding `emend-artifact-v1`, and exact `ByteIdentity` values. `ByteIdentity`
requires a nonnegative built-in integer byte length and lowercase SHA-256.
Do not change these dataclasses or add another receipt/schema.

`ArtifactStore.read` at `_artifact_store.py:744` currently begins this way:

```python
def read(
    self, artifact: StoredArtifact, *, stored_limit: int, decoded_limit: int
) -> bytes:
    with self._lock:
        self._require_open()
        stored_limit = _positive_integer(stored_limit, "stored_limit")
        decoded_limit = _positive_integer(decoded_limit, "decoded_limit")
```

It then requires the receipt's parent to equal `self._output_path`, opens the
basename relative to `self._output_fd` with no-follow flags, reads bounded
chunks, checks stored identity, calls the codec and checks decoded identity.
The present leaf open uses `O_RDONLY` alone before the no-follow flags. A FIFO
substituted at that path can block before the subsequent regular-file check.
Keep the new read path safe against that case.

The existing `_directory_flags`, `_file_flags`, `_validate_name`, `_identity`
and `_positive_integer` helpers supply the local conventions. The current
`_open_directory` opens a child, closes the previous descriptor and only then
assigns the child as current. If that close raises, the new child is untracked.
Its error path also discards some close failures. Do not change that shared
writer helper for this unit. Implement a small private read-only traversal
that immediately appends every successful open to an owned descriptor list
and retains the parent descriptors until final cleanup. Reuse the existing
flag helpers. Never call the unchanged `_open_directory` from the new API.

Tests at `tests/test_artifact_store.py:358` independently modify stored and
decoded identities. The following malformed-envelope test rehashes corrupted
stored bytes before expecting a codec rejection. The close-fault test at the
end of the file records descriptor order and raises after actual close. Use
these fixtures and fault-control patterns.

## Scope

The executor may edit only:

- `src/emend/_artifact_store.py`
- `tests/test_artifact_store.py`

Do not change codec bytes or implementation, dataclasses, encoding tags,
publication, inventory, reservations, terminal behavior, writable lifecycle,
package exports, study/assay callers, report formats, examples, configuration,
dependencies, lockfiles or scientific artifacts. Do not introduce raw fallback,
JSON parsing, schema sniffing, root authority claims or scientific validation.
The new function reads the absolute path supplied in a typed receipt. Future
index consumers must separately enforce their allowed-root and semantic rules.

Use the existing core environment read-only. No installation, dependency
resolution, optional scientific imports, model/tokenizer construction, GPU/CUDA
execution or query, model environment changes, model commands or subagents.
Tests create disposable temporary fixtures only. The executor must not commit,
push or update plans. The coordinator reviews every hunk before integration.

## Required private API

Add this module-level function:

```python
def read_stored_artifact(
    artifact: StoredArtifact,
    *,
    stored_limit: int,
    decoded_limit: int,
) -> bytes:
    ...
```

Share one private bounded file-read and identity/decode implementation between
this function and `ArtifactStore.read`. The module function owns descriptors it
opens. The instance method borrows its existing output-directory descriptor,
retains its lock throughout, rejects closed stores before work and preserves
the exact-parent restriction. It must not reopen the output path, close the
held output descriptor, call the module function blindly or use a second
decoder. No read failure may change inventory, publication reservations,
terminal opportunity, normal-write latch or another store's state.

### Arguments and opening

Require an exact `StoredArtifact` and the existing encoding. Require positive
built-in integer limits, rejecting booleans. Validate the basename with
`_validate_name`. Reject stored or decoded receipt lengths beyond their limits
before opening a path or invoking the codec. Zero decoded bytes remain valid
with a positive decoded limit.

Preserve the instance method's check order: take its lock, reject closed state,
validate both limits, validate receipt type and encoding, require its exact
output parent, validate its basename, then check declared receipt lengths and
safe-open capability. The module function uses the same order without the
store-state and exact-output-parent checks. A declared receipt length beyond
its supplied bound uses `invalid_argument` and performs no file I/O. Do not
let a new metadata check replace an earlier closed-store or foreign-output
rejection. Fixed-message wording may change only where this plan adds a check.

For the module function, open each absolute parent path component using
read-only directory descriptors with `O_DIRECTORY` and `O_NOFOLLOW`, beginning
at `/`. Register each descriptor before the next fallible operation. Do not
resolve symlinks or open a full path after checking it. Prefer a small local
descriptor list closed in reverse acquisition order so read-path traversal
errors and later cleanup failures can both be retained.

Open the leaf relative to its parent using
`_file_flags(os.O_RDONLY | os.O_NONBLOCK)`. Require `O_NONBLOCK` support and
reject unsupported safe-open capability with `invalid_argument`. Do not change
`_file_flags` globally. Immediately reject nonregular files using `fstat`.
The instance reader uses these same leaf flags with its held descriptor.

### Bounded bytes and identity checks

Reject a file whose initial size exceeds `stored_limit` or differs from
`artifact.stored.bytes`. Read in requests no larger than 64 KiB, allowing at
most `stored_limit + 1` bytes for overflow detection. Reject growth, truncation
or a final length differing from the initial size. Return no data on a failed
read. Independently verify exact stored length and SHA-256 before decoding.

Call `_artifact_codec.decode_artifact` with both original supplied limits.
Independently compare the returned payload's length and SHA-256 with
`artifact.decoded`. Return its exact bytes, including empty, binary and
noncanonical JSON bytes. No normalization, raw fallback or encoder call belongs
to this path. The codec bounds decompressor output; assembling byte strings
does not establish a process peak-memory bound.

### Failure and descriptor cleanup

Use existing error codes only. Invalid types, limits, encoding, basename or
declared lengths, and unsupported safe-open capability, use `invalid_argument`.
After opening, check regular-file type and `stored_limit` before comparing
the initial size with the stored receipt. A nonregular file or file exceeding
the read bound uses `read_failed`; a bounded initial file length differing
from the receipt uses `identity_mismatch`. Opening, reading or an observed
size change during reading uses `read_failed`. Remaining identity disagreement
uses `identity_mismatch`; codec failure uses `codec_failed`.
Keep fixed messages and preserve original operational exceptions as causes.
Do not render arbitrary exception text while recording an error.

Attempt every read-owned descriptor close once, in reverse acquisition order,
after success, ordinary errors or interruptions. Never close a borrowed store
descriptor. A failure is an uncertain close, so do not retry the same numeric
descriptor. Report it and keep attempting the remaining closes.

- If reading failed and all closes succeed, preserve the existing primary
  exception and reason code. An interruption propagates unchanged.
- If only closes fail, raise `ArtifactStoreError("close_failed", fixed_message)`
  with an ordered `BaseExceptionGroup` of the close failures as its cause.
- If an ordinary read failure and closes fail, raise an `ArtifactStoreError`
  retaining the primary reason code. Its cause is an ordered
  `BaseExceptionGroup` containing the original primary exception first, then
  every close failure in attempted order.
- If a `BaseException` outside `Exception` and closes fail, propagate an ordered
  `BaseExceptionGroup` containing that primary first and the close failures.
  Do not turn the interruption into an ordinary success or retry.

These rules apply to descriptors acquired before a parent-traversal failure as
well as the final file. Do not change cleanup behavior in writer operations.

## Commands

Run from the prepared worktree with no setup or dependency resolution. Name
every added test with `persisted` so the selection below includes all new cases.

| Purpose | Command | Expected |
|---|---|---|
| Focused tests | `PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/qvost/Projects/emend/.cache/core-env/bin/python -m pytest tests/test_artifact_store.py -k 'persisted or read_' -q` | exit 0; all new persisted cases and existing selected read cases pass |
| Strict typing | `PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 /home/qvost/Projects/emend/.cache/core-env/bin/python -m mypy --strict --follow-imports=silent --cache-dir=/dev/null src/emend/_artifact_store.py tests/test_artifact_store.py` | exit 0; no errors |
| Lint | `/home/qvost/Projects/emend/.cache/core-env/bin/python -m ruff check src/emend/_artifact_store.py tests/test_artifact_store.py` | exit 0 |
| Format | `/home/qvost/Projects/emend/.cache/core-env/bin/python -m ruff format --check src/emend/_artifact_store.py tests/test_artifact_store.py` | exit 0 |
| Whitespace | `git diff --check` | exit 0 |
| Scope | `git status --short` and `git diff --stat` | only the two in-scope implementation paths changed |

## Steps

### Step 1: Confirm the base and add the shared read path

Run the drift command and source hash check. Read all required files. Add the
module API, share read/decode code with the instance method, and keep existing
held-descriptor and error-code behavior. Add focused exact-payload, closed-store
and foreign-output tests before expanding fault controls.

**Verify**: run the focused test command. It must pass the new happy-path cases
and existing selected read cases. If it fails, retain the failure and correct
only an in-scope cause before proceeding.

### Step 2: Prove that persisted reading performs no writes

Publish through the actual store into `tmp_path`, retain primitive receipt
values, then close the store. Reconstruct exact `ByteIdentity` and
`StoredArtifact` values and read through the module function. During that read,
deny store creation, inventory, encoder calls, directory creation, write-capable
opens, writes, positioned writes, allocation, link, unlink, rename and fsync.
Permit only required read-only opens, reads, metadata queries and closes.
Compare directory entry names, file lengths and hashes before and after.
Assert byte-exact empty, arbitrary binary and noncanonical JSON payloads.

**Verify**: the focused test command exits 0. The no-write test passes while the
denied operations raise immediately if reached.

### Step 3: Exercise limits, hostile paths and ordered failures

Add meaningful cases for both entry points where they share behavior:

- Exact size boundaries, boolean/zero/negative limits and oversized receipt
  declarations. Oversized declarations must fail before `os.open` or decode.
- Stored and decoded length/hash disagreement. Stored rejection precedes the
  codec. Distinguish nonregular/observed-size failure from digest mismatch.
- Malformed, truncated and trailing envelope streams with matching stored
  identities, using the actual codec. Include a decoded expansion limit case.
- Missing files, leaf symlinks and intermediate parent symlinks. Reject
  directories and FIFO leaves. Inspect final open flags before delegating to
  the real open so an implementation missing `O_NONBLOCK` fails promptly in
  the test instead of hanging the suite.
- Fault-controlled short reads, file growth or truncation, read `OSError`,
  decoder failure and `KeyboardInterrupt`. Track acquired and closed
  descriptors and verify borrowed store descriptors remain usable.
- Partial parent traversal followed by open failure. Every already acquired
  read-owned descriptor receives a close attempt. Inject failure at multiple
  component depths, then inject failure after closing earlier and later owned
  descriptors. Verify the newly opened child is always registered, all remaining
  descriptors are attempted and the original traversal failure stays first.
- A read failure plus multiple close failures, a success plus close failure,
  and an interruption plus close failure. Raise after real close in ordinary
  cleanup controls so fixtures do not leak descriptors. Verify exact original
  exception identity, primary-first ordering and fixed outer text. Include an
  exception whose `__str__` raises to prove recording does not depend on text.
- Existing instance reader still holds its lock, rejects closed/foreign-output
  requests, borrows its held parent descriptor and preserves readable output
  through a pathname rename. Do not reopen that path for the instance call.

**Verify**: run the focused test command. Every new parameterized case must be
selected by `persisted`, and every selected test passes.

### Step 4: Check typing, formatting and scope

Run all static commands above. Inspect every hunk. Confirm no writer,
accounting, receipt, codec or caller behavior changed. Deliver final file hashes,
exact commands and exits, selected test count, initial failures and corrections,
two-file diff and explicit limits. Do not edit this plan or its index.

**Verify**: mypy, Ruff, format and whitespace checks exit 0. Scope shows only
the two implementation paths. The coordinator independently reviews and runs
the focused checks before integration.

## Done criteria

- [x] `read_stored_artifact` returns exact persisted bytes after publisher close.
- [x] New tests prove no-write operation under denied mutation entry points.
- [x] No-follow parent traversal and nonblocking regular-file leaf checks pass.
- [x] Both identities and limits reject malformed or altered data before return.
- [x] Ordered cleanup controls preserve primary and all attempted-close errors.
- [x] Instance read retains lock, held descriptor, closed and exact-parent rules.
- [x] Every added test is selected by `persisted or read_` and passes.
- [x] Strict mypy, Ruff, format and whitespace commands pass.
- [x] Only the two in-scope source/test files changed in the executor worktree.
- [x] Coordinator reviewed and integrated the exact verified files and status.

## STOP conditions

Stop and report if the source hashes differ without a coordinator-reconciled
drift check; an in-scope API differs materially from this plan; safe no-follow
or nonblocking opens are unavailable; required tools are missing; correct
behavior needs any out-of-scope edit; or a focused check fails twice after a
reasonable in-scope correction. Stop if the proposed fix needs codec/schema
changes, new error codes, writer/accounting changes, raw fallback, model work,
scientific admission or a claim of complete failure retention.

## Maintenance notes and limits

Later study publication must explicitly version encoded report entries and
update assay consumers while retaining a separate legacy raw branch. Keep
bootstrap indexes, manifests, attestations, decisions, tokenizer and
configuration raw in that later integration. Canonical scientific digests must
retain their existing meanings. Those format and caller changes are outside
this plan.

The reader verifies bytes against a supplied receipt. The receipt's trust,
allowed root, canonical report schema and scientific role remain caller checks.
No report capacity, complete failure-retention bound, model release, parity,
fresh assay, representation, learned-method or performance gate follows.

## Coordinator plan review

A separate read-only reviewer checked the plan against the store, codec and
focused test fixtures. The reviewed plan SHA-256 was
`fb4a0f7bf5188c53e41c5034a9fb2fe4d23fbcbeeb97511d396e811100ca3266`.
The review found no blocker in validation precedence, no-follow parent
traversal, nonblocking leaf opens, bounded identity checks or ordered cleanup.
It also confirmed the instance reader's held-descriptor and locking rules.
The coordinator rechecked both source hashes after Plan 010 integration. They
are unchanged. No implementation or scientific result follows from this review.

## Coordinator implementation review

The separate read-only reviewer and coordinator inspected every source and
test hunk. Neither found a blocker. Both independently passed 156 focused
tests, with 34 deselected. The coordinator also passed the exact strict mypy,
Ruff, format and whitespace commands above. AST comparison confirmed that
all preexisting definitions except `ArtifactStore.read` remain unchanged,
including writer operations and all 31 prior test functions and classes.

The integrated source SHA-256 is
`ad2df78e3e93a8fc4592c38c7f9109f617d9df232042df95b29c83bc8889b1d1`.
The integrated test SHA-256 is
`bb8f9c16cefadeb85e02b3ccf2f0c9de0b613a0551b914ceffd9caf34faa8940`.
The coordinator checked byte equality after copying only those two files.
The reader remains private. Caller integration, receipt trust, allowed roots,
semantic validation, complete failure retention and scientific gates remain
separate work. No model command or CUDA operation ran for this milestone.
