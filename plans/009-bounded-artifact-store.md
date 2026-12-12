# Plan 009: Publish encoded artifacts with complete physical accounting

Planned against `14b8a5b8e63a4b8955b3154e085bc6e760774001` on 12 December 2026.
Priority P1, effort M, risk HIGH at publication and failure boundaries. The
user authorized implementation, focused verification and reviewed pushes. The
coordinator alone integrates, releases model commands, commits and pushes.

## Problem and two-file scope

Plan 007 supplies a reviewed byte codec. Its callers still write raw reports
and the current assay budget counts selected prerequisites and current output.
A later integration needs complete retained-file accounting, separate stored
and decoded identities, and a truthful failure receipt when publication fails.
Current retained scientific artifacts contain 471 files and 64,407,904 bytes.
The remaining 2,700,960 bytes are an observation, not a future capacity proof.

Implement only `src/emend/_artifact_store.py` and
`tests/test_artifact_store.py` in a fresh isolated checkout. Use only the
standard library and `emend._artifact_codec`. Read Plan 007, the codec and its
tests, study serialization/publication, assay artifact resolution/budgeting and
the project conventions before coding. The coordinator owns this plan.

The unit publishes opaque byte payloads in disposable test directories. It
changes no existing format, caller, export, backend, study, assay, example,
configuration, dependency, lockfile or scientific artifact. No scientific
import, model environment, tokenizer, GPU/process query, installation, model
command, commit or push belongs to the worker. Deliver the diff uncommitted.

## Proposed private interface

Use frozen, slotted `ByteIdentity(bytes, sha256)`,
`FileIdentity(path, stored)`, `StoredArtifact(path, encoding, stored, decoded)`
and `Inventory(files, stored_bytes)` dataclasses. Identity values and supplied
limits require exact validation. Limits are positive built-in integers,
excluding booleans. The only encoded representation is `emend-artifact-v1`.

```python
ArtifactStore.create(
    *, owned_roots: tuple[Path, ...], output: Path,
    total_limit: int, terminal_bytes: int, max_entries: int,
) -> ArtifactStore

store.inventory() -> Inventory
store.publish(
    name: str, payload: bytes, *, stored_limit: int, decoded_limit: int,
) -> StoredArtifact
store.read(
    artifact: StoredArtifact, *, stored_limit: int, decoded_limit: int,
) -> bytes
store.terminal(reason: TerminalReason) -> FileIdentity
store.close() -> None
```

`TerminalReason` has only `inventory_failed`, `capacity_exceeded`, `codec_failed`,
`publication_failed` and `interrupted`. Use `ArtifactStoreError` with a bounded
reason code. Preserve an original operational exception as its cause. Never
copy arbitrary exception text into the terminal. Resolve the exact typed API
before implementation and report any material departure.

## Inventory and exclusive ownership

The caller declares every owned root and keeps those roots exclusive throughout
store operation. Existing retained files are immutable. Inventory visits all
directories and regular files under the explicit roots. Deduplicate overlapping
roots and repeated references by resolved path. Distinct paths remain separately
charged, including copies and hard links. Bound traversal by `max_entries` and
reject symlinks, special files, unreadable entries and path escapes. Never
return a partial inventory as complete.

Use directory descriptors and no-follow opens for path components. Resolving
a path and then opening it normally is insufficient. The output must be a
fresh directory inside the owned roots. Exclusively create it after complete
baseline inventory and capacity admission. Keep writes flat with bounded ASCII
basenames. Reject traversal, reserved names and existing destinations. Add no
replacement, directory creation or deletion API for callers.

Before `create` returns, reserve and write the actual terminal allocation and
fsync it. Retain its descriptor. Prepare every permitted terminal reason frame
at construction and verify each complete padded frame fits. Reject impossible
terminal budgets before promising the failure path. Initial inventory must
succeed before that guarantee exists. `close` releases descriptors and deletes
nothing, preserving ordered close failures and idempotent safe cleanup.

## Publication and byte identity

`publish` uses Plan 007's encoder, counts the complete envelope and computes
both stored and decoded identities. Preserve payload bytes exactly. There is
no raw fallback, JSON parsing, normalization or scientific admission.

Admit the entire physical publication peak before creating its staging file.
Existing files and terminal reserve stay charged. Use no-overwrite publication,
such as link then unlink, and charge both staging and final paths during their
coexistence. Remove only this operation's staging name after successful
publication. Keep older report versions charged throughout.

On write, fsync or publication failure, retain every remaining partial, staging
and final file. Keep the conservative reservation and disable normal writes.
Do not retry, overwrite or roll back files to recover capacity. A failed scan
also stops normal work. Do not invent successful confirmation for unknown
physical bytes. Capacity must include logs, indexes and partial files present
under the roots, regardless of whether the store created them.

`read` validates the explicit encoding and performs a bounded file read. Check
stored length and SHA-256 before decoding. Call Plan 007's decoder with both
limits, then independently check decoded length and SHA-256. Reject changes
to either identity. Canonical JSON and role-specific evidence validation belong
to later callers. A historical raw format needs a separate explicit integration
branch, not codec sniffing here.

## One-shot incomplete terminal

The terminal uses a closed JSON schema and fixed space-padded allocation. Every
reason frame declares `evidence_complete=false`,
`current_inventory_complete=false` and `failure_cap_proven=false`. Label its
accounting as baseline observations. It contains no arbitrary exception text,
error arrays or partial-ID arrays. These omissions must never imply that a
complete failure report was durably published.

Consume the single terminal opportunity before its first write. Use only the
held descriptor and prebuilt frame. Do not scan, reopen a path, invoke the
codec, request more artifact capacity or call ordinary publication. Persistent
inventory failure after store creation must still permit this attempt. Terminal
write or fsync failure returns no publication receipt and permits no second
attempt. Preallocation cannot guarantee every filesystem operation succeeds.

This terminal is readable evidence of incomplete publication. It cannot
establish complete error or partial-ID retention. Full in-memory reports and
their ordered errors remain the responsibility of later caller exceptions.

## Focused acceptance

Exercise exact opaque roundtrips with actual codec calls, stored and decoded
tampering, invalid identities/limits, expansion and oversized inputs. Check
complete overlapping-root inventory, repeated references, distinct copies and
hard links, nested files, symlinks, path escapes, unreadable and special files,
entry limits, existing destinations and no-overwrite publication.

Use focused filesystem fault controls for partial write, fsync, link/publication
and close failures. Verify old files remain unchanged, failed staging remains
retained, atomic coexistence is charged and uncertain reservations cannot be
reused. Verify persistent inventory failure does not block the reserved terminal
through a second scan. Cover every prebuilt reason, insufficient terminal size,
Unicode-independent constant frames, one-shot exhaustion and terminal write
failure. No failed path may grant a scientific or complete-retention result.

Use the existing core environment read-only, without setup or dependency
resolution. Run only `tests/test_artifact_store.py`, lint/format and strict mypy
for the two new files, plus whitespace checks. Set `PYTHONPATH=src`,
`PYTHONDONTWRITEBYTECODE=1` and `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`. If required
tools are absent, stop and report. Deliver exact commands, exits, hashes and
the uncommitted two-file diff for independent coordinator review.

## Later integration remains separate

Study publication and assay inspection will later share these helpers for new
encoded scalar reports. Keep bootstrap indexes, manifests, attestations,
decisions, tokenizer and configuration raw in that first caller integration.
Existing scientific digests must keep their canonical meanings. Preserve legacy
raw inspection through an explicit version branch, and validate both identities
before passing decoded bytes to existing semantic checks.

No complete runtime failure-cap proof exists. Grouped-error cardinality and some
exception text remain unbounded. A codec size check or an incomplete terminal
does not prove full future retention. Fresh complete inventory, successful and
failed report bounds, source-bound prerequisite refresh, exact execution and
resource gates remain required before any model release or fresh assay. This
unit changes no scientific policy, scoring, split, threshold or v2 eligibility.

## Coordinator review and verification

The coordinator integrated the worker's two new files after a complete source
and test review. Independent review found no blocking contract gaps. The final
source SHA-256 is `b4e985bf0b0781201b6804516ca220e1069255d280251c08fffc5ebfe6ec01fa`;
the final test SHA-256 is
`c97e8eb463e03c47def4a5ad65a30f883b81bb064e7ecec4c84e24c4258150dd`.
The isolated worker and integrated root candidate each passed all 37 focused
tests, Ruff, format, strict mypy, AST, whitespace and new-file diff checks.
No caller integration, full runtime failure-retention proof, model execution or
scientific admission follows from this unit.
