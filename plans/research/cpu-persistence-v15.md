# CPU diagnostic persistence requirements

Source review against `7bca472492f066efa3d4b4fc1b375bc4d4722b63`.
The Plan014 implementation is running separately. These requirements are
source-inspected design work. They are not an implementation, runtime result,
complete failure-output proof or scientific admission.

Two independent read-only research tracks examined schema/bindings and finite
publication/failure accounting. The coordinator checked their decisive source
references. No scientific imports, model commands, CUDA operations, installation
or changes to scientific artifacts were needed.

## Result

Use a separate CPU diagnostic profile with a standard-library reader and explicit
snapshot validators. Admit publication only after the complete finite payloads
exist and their exact encoded lengths are known. A future pre-execution resource
release needs additional failure-producer and whole-attempt accounting.

## Schema and bindings

The existing study reader accepts only the legacy study schema and its encoded
index version at `src/emend/_study_artifacts.py:127`. Study publication writes that
ordinary index at `src/emend/study.py:1695`. Reusing the ordinary StudyReport path
would conflate the mechanism's meaning and use an incompatible ledger validator.

The diagnostic needs distinct index, manifest and decoded report schema names.
Require the exact mechanism `cpu-causal-snapshots-v1` and
`scientific_eligible=false`. Separate operational runtime status, physical
closure and publication status. A valid index establishes the declared payload
publication boundary. It cannot attest its own later descriptor close.

Bind the complete source, execution pin, exact raw-attestation digest, ordered
named workloads and admitted manifest digests. Retain the source and workload
contents needed for independent reconstruction. Each scope binds the same parent
mechanism digest, its position/name and its admitted manifest digest. Reconstruct
every request and all six canonical origin fields. The origin fields and canonical
encoding are defined in `src/emend/_replay_origin.py:23`.

Validate no-op exclusion, request ordering and attempted lookup classification.
A hit requires an earlier completely successful same-context miss with equal
origin. Keep failed attempted lookups, null lookup before lookup, skipped
dependent work and actual accepted revisions.

## Ledger validation

`src/emend/assay.py:1285` interprets every `memory` or `*_ledger` field as
ordinary token memory. Snapshot ledgers at `src/emend/backend.py:435` instead
contain copy histories, byte pairs, source leases and lent copies. They require
dedicated validation. Renaming fields to bypass ordinary recursion would leave
their semantics unchecked.

Deduplicate copy operations by context and serial. Validate partial bytes as a
subset of live bytes. Scope import bytes are already included in scope memory.
Simultaneous observations add scope payload bytes, context snapshot bytes and
shared weights once. Preserve observed peaks and labeled timing windows. Never
sum parent windows with children.

Reconcile cumulative physical/attempted inputs once per final scope observation.
Missing or inexact accounting must remain a failure. Represented tokens and
planned later demand cannot justify measured savings. Physical closure requires
zero scope/context live and partial storage, zero source leases and zero lent
copies.

## Exact finite publication reservation

The existing store admits both staging and final path charges before each
publication at `src/emend/_artifact_store.py:937`. For exact stored payload
lengths `p1..pn`, terminal allocation `T` and immutable baseline `B`, the
required peak is:

```text
R = B + T + max_j(sum(p_k for k < j) + 2 * p_j)
```

For raw manifest `M`, exact raw attestation `A`, encoded report `C` and raw
index `I`, in that publication order:

```text
R = B + T + max(2*M, M+2*A, M+A+2*C, M+A+C+2*I)
```

The profile must use actual byte lengths. Preencode the report once. Construct
and verify its explicit stored/decoded receipt. The existing `publish_raw`
transport can publish that exact envelope without recompression. Derive exact
index bytes from the known identities and fixed permitted file names before
store creation. Require entry capacity for final files and the one additional
staging path. Verify the admitted calculation against actual store behavior at
the exact byte boundary.

This formula covers the named already formed finite files. It supplies no
pre-run complete failure bound, whole-process memory bound or frozen assay fit.
History, prerequisites, logs and external child files need explicit parent
accounting once. A fresh local output allowance cannot establish that total.

## Failure and privacy constraints

Generic `_scalar` at `src/emend/study.py:85` cannot serialize original exception
objects. Define an explicit diagnostic projection. Keep original exceptions in
memory and preserve every ordered scalar failure occurrence and partial token.
Reject an oversized complete projection without truncating it.

The schedules bound some operation counts. Seven setups and at most 64 events
give at most 71 canonical requests. They do not bound error leaves.
`src/emend/study.py:204`, `src/emend/_snapshot_tensors.py:334` and
`src/emend/backend.py:556` retain arbitrary nested group leaves.
Names and some failure fields also lack finite encoded limits.

The copy error projection at `src/emend/_snapshot_tensors.py:134` retains raw
exception text, while the ordinary study projection at
`src/emend/study.py:185` omits most raw messages. A persistence plan must decide
a safe explicit representation without discarding error occurrences or changing
the in-memory original exceptions. Do not persist arbitrary exception objects,
tracebacks, environment values or paths through generic serialization.

The terminal at `src/emend/_artifact_store.py:386` explicitly declares incomplete
evidence, incomplete current inventory and an unproved failure cap. Preserve
those semantics. Permanent write failure, process death and final descriptor
close can prevent complete durable failure evidence.
`src/emend/study.py:1850` retains a final-close failure in memory even if the
payload index already exists.

## Next executable unit

Wait for accepted final Plan014 bytes before freezing its persisted result
projection or observation cardinalities. Then prepare one self-contained plan:

1. Specify the diagnostic schemas and explicit scalar projection.
2. Implement a standard-library reader with strict structural, identity,
   parent/child, canonical request, snapshot and accounting checks.
3. Publish the already formed finite profile through the existing codec/store,
   using exact reservations and unconditional ordered cleanup.
4. Exercise altered identities, invented hits, omitted requests, no-op drift,
   duplicate operation accounting, false physical closure, incompatible ordinary
   schemas, oversized full failures and combined write/terminal/close faults.

Keep ordinary study and assay entry points, formats, policies and gate arithmetic
unchanged. No CPU-to-assay mechanism switch belongs to that unit.

A later model release still needs independent canonical recomputation with reuse
disabled, full parity, lifecycle/mutation, refreshed numerical and 18-role
evidence, simultaneous resources, complete attempt time and retained-output fit.
Current parity remains failed at 33/40 pairs and 41/48 comparisons. Lifecycle and
mutation remain unreached. The original resource failure does not admit v2.
Representation and learning remain gated.

## Open requirements

The actual Plan014 diagnostic records and observation cardinalities are not
available for final-byte review yet. A universal complete failure-output bound is
unproved. The finite publication formula above is derived from inspected source.
A disposable core-only check exercised compressible, incompressible and small
already formed payload sets. All three succeeded at the exact formula allowance
and failed at one byte below it at the predicted publication. Each rejection
retained the explicitly incomplete terminal. Required fixture allowances were
2,795, 141,284 and 2,654 bytes. The check blocked scientific imports and retained
its result in the coordinator's ignored evidence. This verifies the finite
store calculation for six fixture cases. No CPU profile, pre-execution failure
bound, whole-attempt fit or scientific result follows from it.
