# Plan 007: Preserve artifact bytes with bounded lossless encoding

Planned against `02d9f82b7a20ef71e342cd4d7b828503de1c008f` on 12 December 2026.
Priority P1, effort S, implementation risk LOW while callers remain unchanged.
The user authorized implementation, focused verification and milestone pushes.
The coordinator owns integration, releases, commits and pushes. A separate
executor owns only the two new files below in its isolated checkout.

## Problem and evidence

The complete retained scientific inventory occupies 63,985,725 bytes under a
67,108,864-byte ceiling. Plan 006 reserves at most 524,288 additional construction
bytes. Every later prerequisite, report, log, atomic temporary and terminal
reserve must fit the remaining 2,598,851 bytes if that allocation is filled.

Current study publication writes raw canonical JSON. The assay reader directly
parses raw JSON. Its child reserve is 4 MiB, and its budget does not enumerate
the complete retained historical inventory. The previous 18-role bundle is
7,306,787 bytes, including an index and a 3,505,751-byte tokenizer copy.
The later integration must revise these choices under the current complete
inventory requirement. Do not change them in this unit.

Read-only compression of 32 existing calibration child reports reduced their
1,153,909 bytes to 93,217 bytes with exact decompression. A synthetic graph
parity report reduced 1,838,181 bytes to 80,128 bytes. These are old-data
measurements, not future report maxima, timing results or an assay fit case.

## Scope and interface

Create only `src/emend/_artifact_codec.py` and `tests/test_artifact_codec.py`.
Use the Python standard library and existing strict typing and test conventions.
Read `pyproject.toml`, `src/emend/study.py` serialization and publication,
`src/emend/assay.py` artifact reading and budgets, and neighboring tests first.

Implement a private byte-to-byte codec with these operations:

```python
def encode_artifact(
    payload: bytes, *, stored_limit: int, decoded_limit: int
) -> bytes: ...

def decode_artifact(
    payload: bytes, *, stored_limit: int, decoded_limit: int
) -> bytes: ...
```

Use one explicit versioned envelope. Declare its exact magic and header layout
in the module. Include the decoded byte length and its SHA-256, followed by one
zlib stream. Use a fixed compression setting. Both limits are required positive
integers, excluding booleans. Neither operation performs filesystem I/O.

Encoding preserves the supplied bytes exactly. It does not parse or normalize
JSON, validate scientific evidence, replace canonical digests or grant a gate.
The caller remains responsible for semantic validation and file publication.
The stored limit includes the complete envelope. Reject an input larger than
its applicable limit before expensive work.

Decoding must check the stored size, complete header and declared decoded
length before decompressing. Bound decompressor output during decompression,
including when a malicious header understates the length. Require exact length,
matching SHA-256, end of one complete stream and no trailing or concatenated
stream. Wrap malformed compression errors in a consistent ValueError subtype.
Do not use an unbounded decompression followed by a length check.

The module exposes no automatic fallback to raw JSON. Existing callers and
formats remain unchanged. Do not edit package exports, backend, study, assay,
examples, dependencies, lockfiles, prior artifacts or Plan 006. No scientific
imports, model runtime, GPU/process query, installation, commit or push belongs
to the executor's unit.

## Focused verification

Test byte-exact roundtrips for canonical JSON bytes, non-ASCII bytes, empty input
and deterministic incompressible bytes. Exercise the exact stored/decoded
limits and one-byte overflow. Verify the stored size includes its header and
allow for compression expansion on incompressible data.

Reject a missing or malformed header, unsupported version, truncated stream,
trailing bytes, concatenated streams, incorrect declared length, incorrect
decoded hash and excessive decoded output. Include an understated header
around highly compressible input. Prove an oversized declared length is
rejected before invoking the decompressor. Cover invalid limit types and values.

Use the existing core environment without installing anything. From the
executor checkout, run:

```sh
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/qvost/Projects/emend/.cache/core-env/bin/python -m pytest tests/test_artifact_codec.py
/home/qvost/Projects/emend/.cache/core-env/bin/python -m ruff check src/emend/_artifact_codec.py tests/test_artifact_codec.py
/home/qvost/Projects/emend/.cache/core-env/bin/python -m ruff format --check src/emend/_artifact_codec.py tests/test_artifact_codec.py
PYTHONPATH=src /home/qvost/Projects/emend/.cache/core-env/bin/python -m mypy src/emend/_artifact_codec.py tests/test_artifact_codec.py
git diff --check
```

All commands must exit zero. Stop and report if that existing environment is
unavailable. Do not create an environment or resolve dependencies. Do not repeat
unrelated suites. Deliver the uncommitted diff, exact commands/results, hashes
and any limitations to the coordinator. The coordinator reviews every hunk,
performs focused verification and alone decides integration and push.

## Acceptance and later integration

Acceptance requires the two-file scope, bounded decoding and all focused checks.
The coordinator must also verify byte-for-byte roundtrip of one existing sealed
scalar artifact without modifying that artifact. Report stored and decoded sizes
and hashes separately. Compression ratio is descriptive and supplies no future
capacity bound.

Later readers and writers must bind both physical stored identity and decoded
evidence identity. They must account for every physical file once, including
atomic coexistence, complete history and immutable references. Errors, failed
operations, partial IDs and cleanup evidence cannot be dropped to fit a cap.
The current source has no finite worst-case grouped-error payload bound, so
codec limits alone cannot prove complete future retention.

This unit establishes a safe encoding boundary only. It does not amend an
execution policy, admit snapshot tensors, refresh prerequisites, establish assay
fit or authorize a model command. Source binding and complete capacity review
remain mandatory before later use.

## Reviewed verification

The coordinator and an independent reader reviewed both new files end to end.
The independent review found no blocker. Its additional read-only checks passed
19 roundtrips and rejected 90 malformed or length-mismatch cases. Coordinator
verification passed all 85 focused tests, Ruff lint and formatting, and strict
mypy. The final configured pytest command produced no warnings. An earlier
coordinator command disabled pytest's cache plugin and produced a configuration
warning. Restoring the configured command resolved that warning.

One immutable segmented scalar failure report was encoded and decoded in memory.
Its decoded 1,114,375 bytes have SHA-256
`14cfef9ef347e494e9e472300a991e82ecc686b864d01176dfd2f1fb3dcc97d2`.
Its complete 15,046-byte envelope has SHA-256
`39dfbb0ce5938f6ceaec1f2d57ed98cd2607643329f81943d4ddb3563bb44d01`.
The decoded bytes matched exactly, and a second read verified the original file
unchanged. The envelope was not persisted. The local coordinator receipt is
`.cache/coordinator/artifact-codec-review-v11-001/roundtrip.json`.

These checks establish the codec's byte and integrity behavior. The byte-returning
API assembles the complete result, so its limits do not establish a peak process
memory ceiling. Existing scientific readers and writers still need a separately
reviewed integration and complete future capacity bound.
