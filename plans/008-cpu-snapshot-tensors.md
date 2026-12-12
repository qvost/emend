# Plan 008: Verify private snapshot tensor copying on CPU

Planned against `23de1843b37b373ea708bdb251f9f8e1a7f09645` on 12 December 2026.
Priority P1, effort M, risk HIGH at ownership and failure boundaries. The user
authorized implementation, focused verification and milestone pushes. The
coordinator alone integrates, releases model commands, commits and pushes.

## Accepted starting point

Plan 006's scalar construction is closed and immutable. The coordinator read
all five scripts and independently verified 509 distinct identities, including
all 423 prior files. The new 48-file package occupies 422,179 bytes. Complete
retained history now contains 471 files and 64,407,904 bytes. Its final reader
inspection passed with 25 acceptance and 40 rejection controls. Three review
corrections cover encoded terminal error size, nested terminal inventory and
the 127-feedback limit at 128 emissions.

The contract proves no tensor copy, canonical provenance, CUDA ordering or
assay fit. Plan 007's reviewed codec is pushed, but its scientific readers and
writers are unchanged. Full parity and all prerequisite and quality gates
remain unresolved.

## Two-file implementation boundary

The existing backend owner may add only these files in its current worktree:

- `src/emend/_snapshot_tensors.py`
- `tests/test_snapshot_tensors.py`

Use the actual pinned FLA `Cache` and `FLALayer` classes and CPU tensors. The
module is optional and private. Reject non-CPU payloads in this unit. Existing
backend arithmetic, study, assay, package exports, configuration, dependencies,
lockfiles and every historical artifact remain outside the editing scope.

The existing model environment may be read for these CPU tests only. Hide CUDA
with `CUDA_VISIBLE_DEVICES=''`. No model construction, weight load, tokenizer,
forward call, CUDA operation, GPU/process query, installation or dependency
resolution is authorized. No tensor artifact is written. Deliver the two-file
diff uncommitted. Do not merge the historical backend branch.

Read this plan, Plan 006, `docs/ownership.md`, all of `backend.py`, its tests and
the installed pinned cache implementation before writing the new module.

## Ownership and completion interface

Use one ownership implementation with separate instances for context snapshots
and destination storage. Prefer the following small interface. Resolve exact
typed names before implementation and report any material departure:

```python
owner.stage(source_view_or_ready_copy) -> PendingCopy
owner.complete(pending) -> CopyReceipt
owner.acknowledge(pending, receipt, *, post_observation) -> ReadyCopy
owner.release(copy)
owner.ledger()
owner.close()
```

A source view supplies a cache, complete logits and the handle-equivalent
cursor. It is a payload description, never evidence of canonical origin.
Pending copies and receipts are opaque owner-bound references. Neither grants
payload access, lookup, materialization or readiness. A destination owner can
copy from an opaque ready snapshot without exposing its mutable storage.
Receipt and handle identity checks reject foreign, forged or released values.
Copying an opaque ready record retains a lease on its source owner until safe
completion. Releasing or closing that source must not hide its retained bytes
while another copy has uncertain completion. A caller-supplied source view
remains the caller's responsibility; retain a strong reference during uncertain
completion and make that boundary explicit. Settle a ready-source lease exactly
once, including repeated completion and cleanup calls.

`stage` registers a pending record and all 97 destination slots before the
first allocation. Mark each allocation attempt before calling `empty_like`.
Attach each returned tensor to the registered slot immediately, then record
copy-attempted bytes before calling `copy_`. Allocation and copy failures must
leave every returned destination tensor owned and counted. Do not use a clone
whose returned storage can escape registration after a fallible copy.

`complete` establishes completion and validates the full copied payload.
`acknowledge` invokes the supplied post-operation observation and creates a
ready reference only if that observation succeeds. Repeated completion or
acknowledgment must not copy again or credit work twice. Validation and
post-observation failures retain completed work and publish no ready object.

Use explicit states for copying, completed, validated, ready, failed-safe and
failed-uncertain records. An uncertain completion retains source references
and destination buffers, blocks dependent work, and permits their disposal
only after completion is established. A controlled completion hook may test
this state on CPU. It establishes no CUDA behavior.

Cleanup attempts every safe release and retains primary then ordered cleanup
errors. A failed post-close observation may coexist with zero owned bytes.
Do not equate storage closure with an error-free operation. Failed uncertain
records remain visible if safe completion cannot be established.

## Exact payload and resource validation

Copy all 96 recurrent and convolution fields, the full logits, fresh cache and
layer metadata, and all 26 cursors. Preserve raw bytes including signed zero.
A complete payload contains 25,755,648 state bytes and 64,000 readout bytes.

Validate the exact pinned cache and layer classes, metadata allowlists,
initialization, no sliding/window/offloading, absent KV and auxiliary storage,
CPU device, exact shapes/dtypes, contiguity, detached tensors and finite values.
Require exact storage extents so a view cannot conceal a larger allocation.
Validate logits as BF16 `(1, 1, 32000)`. Current `backend.validate` omits logits,
so handle validity cannot substitute for this validation. Reproduce required
metadata explicitly. Installed `Cache.update` does not advance its global
cursor; assign and check that cursor independently of all layer cursors.

Reject state/readout aliases and unexpected storage. The source, snapshot and
two destinations need disjoint tensor storage and independent mutable cache,
layer, dictionary and tuple containers. Copying from one ready snapshot must
preserve that snapshot through destination mutations and repeated imports.

The ledger separates allocation attempts, storage actually returned, copy
attempts, confirmed and unknown copy bytes. Include state/readout splits,
retained partial storage and peak owned bytes. These costs never increment
model inputs. A completion failure cannot promote attempted bytes to confirmed.
A later observation failure cannot erase already confirmed work.

## Focused CPU verification

Use full-size actual pinned cache fixtures without loading a model. Verify
source to snapshot to two independent destinations, all 97 raw byte comparisons,
all 26 cursors, signed zeros, source preservation and branch mutation isolation.
Reject cache/readout corruption, missing fields, metadata drift, aliases,
gradients, nonfinite values and foreign or forged references.

Inject faults around allocation registration, returned storage attachment,
recurrent/conv/readout copies, cache assembly, completion, validation,
post-observation and release. Assert no early ready object, truthful partial
allocated/attempted/confirmed/unknown bytes, retained uncertain ownership,
ordered errors and zero ownership after safe close. Include repeated
acknowledgment and post-close observation errors.
Try closing and releasing the source owner during an uncertain destination
copy. Its source storage must remain owned until the copy safely settles.

Run only the new focused tests, lint, formatting, strict typing and whitespace
checks using the existing environment. The owner must report the exact command
arrays, interpreter, exits and tested source hashes. Stop for unavailable tools
instead of installing. Do not rerun the unchanged 91-case backend suite.
The coordinator independently reviews every hunk and runs appropriate focused
acceptance before integration.

## Later consumer and honest limits

A later backend entry point must establish a canonical completed origin stamp,
exact retained-ID binding, no scratch mutation, source leases and workspace
isolation. It will use this copier for pending saves, complete validation,
post-observation acknowledgment and only then key publication. A hit will
pre-register scope ownership, copy into fresh storage through the same code
and adopt only an acknowledged destination. Add no second copier later.

This unit intentionally stops before that integration. The backend currently
has no canonical-origin stamp. Payload validity cannot establish which tokens
or execution policy produced it. First-demand policy, context/shared registries,
peak sampling before scope resets, physical runtime reporting and CUDA ordering
need separately reviewed integration. Independent canonical recomputation with
reuse disabled is mandatory before accepting any CUDA exactness claim.

Complete future success and failure artifact capacity is unresolved because
grouped-error cardinality and some text remain unbounded. A readable incomplete
terminal cannot grant that retention gate. No model release, fresh assay,
version-two, representation or learned-method eligibility follows from this
CPU unit. Keep every scientific constant and historical failure unchanged.

## Reviewed CPU result

Coordinator v12 read both files end to end and independently verified their
hashes and focused checks. The module contains 616 lines and 21,872 bytes,
SHA-256 `a45649728e2ee77c41056cc93cc34e0efe04d01c9a6f6fcad3b48b3b7f94842a`.
The tests contain 821 lines and 28,358 bytes,
SHA-256 `ea175ecbe9c36d2a277c432d3273ce4cfc28ac8ab60bd211697ab298bdb6652e`.

Independent review found and resolved callback reentry, premature source-lease
settlement and overlapping storage ranges. A later review found that an
exception whose `__str__` raises could prevent failure latching and permit
acknowledgment retry. The worker reproduced that failure before correction.
The corrected implementation records the primary error and failed state before
rendering diagnostic text. New controls retain the original error, reject later
readiness and preserve ordered cleanup failures.

Coordinator verification passed all 50 focused CPU tests in 5.71 seconds,
strict optional mypy, Ruff lint and formatting, AST and whitespace checks.
Tests used actual pinned Cache and FLALayer objects with CUDA hidden and the
registration-only Triton benchmark denial. Every test asserted zero benchmark
calls and uninitialized CUDA. The first direct import attempt failed during
collection because Triton found no active driver. That failure remains recorded.
The final invocation emitted one pytest cache-plugin configuration warning and
three pinned FLA CPU-fallback warnings.

The coordinator extended the existing default mypy exclusions to the optional
tensor module and test. Explicit strict checking in the pinned environment
remains required. The focused test subprocess contains the import-time driver
replacement. Combined-suite driver isolation is unverified.

These checks establish CPU copy ownership and failure behavior. No canonical
origin, CUDA ordering, lookup, backend integration, runtime fit or scientific
eligibility follows. The unchanged 91-case backend suite was not repeated.
