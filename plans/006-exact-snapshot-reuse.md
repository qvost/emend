# Plan 006: Investigate exact snapshot reuse for repeated replay requests

The coordinator owns this plan, integration, releases, commits and pushes.
The existing backend worker remains the sole model environment and GPU owner.
The user authorized autonomous work and waived Plannotator approval. This plan
authorizes the construction unit below. It does not release a model command.

## Status and decision

Planned at `044d9004185bf82c100bed42209e877ca25dc241` on 12 December 2026.
Priority P1, effort M for construction, risk HIGH for a later implementation.
Category is exact execution recovery. Dependencies are the architecture,
ownership contract and frozen scientific gates in Plans 004 and 005.

Investigate exact in-memory snapshots as a distinct execution mechanism.
Reuse must preserve canonical token-step state bytes and create independent
scope storage. It must disclose all physical work and snapshot costs.
Transparent memoization behind unchanged FullReplay reporting is not admitted.

The segmented replay investigation remains diagnostic. An approximate parent
cannot acquire canonical assay eligibility from exact answers on that parent.
Finish and inspect its current contract construction without implementing a
hybrid. Do not run both investigations as competing model processes.

## Why this mechanism deserves a bounded investigation

The known-token queue preserved token-step arithmetic but did not improve long
replay. Its observations provide no full-assay fit case. Snapshot reuse instead
avoids repeated computation of identical retained streams across the seven
schedules of one context. It changes the amount of physical work rather than
the arithmetic of each computed state.

Independent standard-library extraction from original manifest SHA-256
`f45d321414c74b74d50a60b2acde335a9ead85c0070c44ca3c62bc023f8b03a1`
finds the following complete-success demand. These are scheduled counts, not
observed lookup outcomes or measurements.

| Split | Semantic replay requests | First computations | Snapshot hits | Miss forward inputs | Inputs represented by hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Calibration | 120 | 32 | 88 | 33,208 | 94,057 |
| Evaluation | 360 | 96 | 264 | 93,544 | 265,445 |
| Full | 480 | 128 | 352 | 126,752 | 359,502 |

The existing protocol still has 224 scopes and 640 answers. Maximum question
and feedback inputs remain 94,170. If four preparation inputs per scope remain
necessary, 896 preparations would give 221,818 actual model inputs. A future
implementation must derive its own preparation count. The previous 581,320
modeled inputs remain the count for the implementation without snapshot reuse.
Do not substitute represented inputs for completed model work.

Four snapshots contain 103,022,592 persistent field bytes before readouts and
metadata. Keep them in memory and include them in simultaneous host/device
peaks. Saving even these four payloads as generated files would exceed the
unchanged 67,108,864-byte artifact cap. No snapshot timing or resource fit has
been established.

## Current code and contracts

Read these files before designing the construction. Match the current frozen
dataclasses, typed handles, explicit error ordering and scalar evidence style.

- `src/emend/methods.py` defines `FullReplay` as reading the original source
  and replaying each changed retained stream. `_BoundReplay.propose` returns
  a checked revision request. Preserve this proposal interface.
- `src/emend/study.py` pins `execution-v1.forward_schedule` to fixed token steps
  for factual reading, replay, questions and decoding. `_run_treatment` obtains
  its own scope and owns transactional acceptance and query scratch lifetime.
  Existing logical token counters count model inputs excluding preparation.
- `src/emend/backend.py` creates a fresh `_Allocation` in `_consume`, initializes
  a private Cache, advances tokens, validates and returns its handle. Failure
  releases the registered partial allocation. `fork` clones all fields and
  readout storage. Foreign handles remain invalid.
- `src/emend/assay.py` orders contexts within each split and runs seven scopes
  per context on one weights object. A context owner does not exist yet.
  The assay currently sums per-scope input counts and retains parent startup,
  teardown and allocator observations. Those facts need explicit extensions
  before any snapshot implementation can enter a real assay.
- `docs/ownership.md` gives each treatment its independent mutable state.
  Closing a scope must still leave zero owned state/readout/workspace bytes.
  A separate context snapshot owner would have a different, declared lifetime.
- Plan 002 currently declares checkpoint storage absent for replay. Plan 004
  excludes checkpoint tuning from its original scope. Plan 005 permits review
  of a different execution mechanism under unchanged scientific constraints.
  This plan starts that review and does not silently amend those contracts.

The current backend SHA-256 is
`ed8fcb8ac4c36ef835cf767d975e51b4873e6d90121cc459ed928bb27c640223`.
Its 91 focused CPU checks and strict checks already passed. Source is unchanged.
Do not repeat that suite as evidence for this unimplemented mechanism.

## Authorized construction unit

After the segmented contract package has closed and its complete inventory is
verified, the coordinator assigns one fresh ignored directory to the existing
owner. Use `artifacts/backend/exact-snapshot-policy-v1` in that owner's worktree.
Do not modify any prior artifact. The construction may create only a policy
contract, fixed-demand ledger, source/reference/prior inventory, immutable
scalar snapshot ownership and failure fixtures, strict standard-library reader,
bounded publication controls and construction receipts.

The segmented package is closed and immutable. Its 461 distinct bound identities
and all 393 prior files passed independent rehashing. Its 30 new files bring the
complete current inventory to 423 files and 63,985,725 bytes. Preserve every file.
Its declared controls passed, but independent review found four reader and
publication gaps. Do not import or copy those components unchanged.

No tensor adapter, launcher, model argument array, release, scientific import,
tokenizer import, GPU/process query, profiler, install, production edit or model
invocation belongs in this unit. The coordinator separately reviews actual
bytes, resource capacity and any later implementation or release.

### Define a causal snapshot policy

Freeze a first-successful-demand rule before results. Only a completely
validated canonical replay may populate a missing key. Save before questions
mutate scratch state. Hits must not depend on answer outcomes, task correctness,
future questions or inspection of evaluation results. No speculative prefill.

Bind every key to context/source identity, exact retained-ID digest, revision,
cursor, model, numerical policy, executable source and environment identity.
Reject collisions and mismatched layout, dtypes or metadata. Limit residency
to the four possible revisions of one context, then release all snapshots
before entering another context. Include a failed-context stop path.

### Specify ownership and immutable storage

Name one private context snapshot owner, separate from treatment scopes and
method adapters. It registers every full and partial snapshot before fallible
copies and exposes only checked materialization into fresh scope allocations.
Snapshots cannot be foreign StateHandles or borrowed mutable allocations.
Neither methods nor questions receive access to them.

A hit creates a new Cache, all 96 tensors, independent full readout storage and
all metadata. Preserve tensor bytes including signed zero, layout and all 26
cursors. Validate normally before runtime acceptance. The original, snapshot,
two branches and workspace storage must remain disjoint. Mutating a branch,
using another scope or reusing a workspace must preserve every snapshot byte.
Repeated no-op deletion performs no lookup, import, computation or replacement.

Miss failures register no usable snapshot. Save/import/validation failure stops
dependent work without a silent miss fallback or retry. Preserve the accepted
revision and earlier costs. Any uncertain device completion or ownership keeps
the relevant storage registered until safe cleanup is established. Attempt
every safe release and preserve primary and ordered cleanup errors.

### Define work, memory and failure evidence

Retain all 480 scheduled semantic requests separately from physical inputs.
Observed request status is completed, failed, skipped or unattempted. Only an
attempted lookup receives a hit or miss classification. Record its key,
represented token length, copied bytes and source identity. A failed miss
creates no usable snapshot and cannot justify later hits. Nominal 128/352
counts apply only to complete-success demand. Unopened evaluation requests
retain no invented lookup outcomes when calibration stops.

Only executed forwards increment model input counters. Preparation, failed
work, partial answer IDs and emissions retain their existing meanings.
Duplicate confirmation must not double-credit inputs, saves or imports.

Record save/import/validation and release windows, hit/miss counts, partial
allocations and snapshot residency. Scope closure still requires zero scope
ownership. Context closure requires zero snapshot ownership. Shared close
requires both. The parent must sample command peaks before scope resets so
snapshot residency cannot disappear from resource evidence.

All startup, compilation, copying, synchronization, validation, scoring,
publication and teardown remain inside the attempt clock. Retain the original
host 2,723,803,136-byte and device 4,652,050,022-byte ceilings, 1 GiB host and
512 MiB device reserves, 1,024,000-input allowance and 1,800-second assay
deadline. No new diagnostic deadline or runtime command is granted here.

Rehash the complete prior inventory after the segmented construction closes.
The earlier 393-file, 60,612,184-byte inventory is a starting observation, not
the new inventory. Keep every historical file. Prove actual compact report,
two report versions, logs, construction and terminal-reserve growth fit the
same artifact ceiling. Stop if adequate failure publication cannot fit.

Keep this construction compact. Its complete new directory, including fixtures,
inventories and receipts, must stay within 524,288 bytes. Use bounded cases and
in-memory mutations instead of persisting repeated large examples. Declare
actual report and log caps for the distinct snapshot unit and prove old/new
atomic coexistence against the complete inventory. The segmented unit's two
1,179,648-byte report slots and two 524,288-byte logs do not fit future growth
when added to every retained file. They grant no capacity to this unit.

### Exercise scalar controls

The reader must accept legitimate in-memory and JSON-roundtripped states and
reject absent/changed identity fields, cursor drift, aliased state/readouts,
hidden snapshot storage, cross-context reuse and incomplete cleanup. Include
first miss, repeated hit, all four revisions, no-op deletion, partial save,
partial import, observation failure after completed copies, interrupted answer,
failed context release and failed shared close. Cover calibration stopping
before evaluation, failure before snapshot publication, and later scheduled
requests skipped after a failed miss. Never populate nominal hits on those rows.

Add focused controls for all four independently reproduced segmented gaps.
Reject any ID after EOS even in failed output. Require a completed query before
the first emission and no feedback before that emission. Permit a truthful
shared-model close failure after all scopes have closed, retaining its ordered
errors and ownership independently. Publish a bounded terminal failure from a
reserved allocation when inventory remains unavailable. That path must not
repeat the failed scan. Cover persistent inventory failure, not only a failing
injected callback followed by a successful real scan. Preserve legitimate
partial answers and shared-close failures as readable failed evidence.

Use scalar fixtures to verify the contract only. They establish no tensor
copy correctness, CUDA ordering, numerical equivalence, model output or time.
Do not present the count extraction as a snapshot implementation.

## Commands and acceptance

Run scalar commands with `/usr/bin/python3`, `PYTHONDONTWRITEBYTECODE=1`, no
project or scientific imports, and the owner's fresh artifact paths. The owner
must deliver exact arrays for its reader and controls after implementing them.
The coordinator reads those scripts before running them. Unspecified command
arguments must not be guessed or released.

The coordinator's count extraction is retained at
`.cache/coordinator/exact-snapshot-v11-001/analyze.py`. From root:

```sh
PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 .cache/coordinator/exact-snapshot-v11-001/analyze.py
```

It must exit zero and print the original manifest hash, 480 requests,
128 misses, 352 hits and 126,752 miss forward inputs. These checks read sealed
IDs and schedules only. They do not evaluate the 24 task contexts.

Construction acceptance requires a complete source/reference/prior binding,
actual byte counts and hashes, positive and negative control receipts,
worst-case publication evidence, no unauthorized execution files or model
activity, and unchanged tracked source and historical artifacts. The current
canonical reader must remain strict. A policy string grants no eligibility.

## Later gates remain separate

Only a later reviewed implementation may build a synthetic tensor snapshot
prototype. It must independently recompute canonical references with reuse
disabled, compare all 96 fields, full logits, signed zero, metadata and cursors,
and prove continuation, branch, interleaved scope and workspace isolation.
Cache hits cannot prove exactness against their own saved source.

The current failed full-parity report remains failed. Complete execution
coverage, source-bound preflight and replay, a refreshed 18-role prerequisite
bundle, actual resource headroom and an integrated reviewed milestone push
remain required before a fresh canonical v1 assay. A new source or schedule
needs its own reviewed binding and bounded release. No historical command is
retried under this construction authorization.

Task fixtures, splits, retained IDs, schedules, questions, scoring, thresholds,
EOS 2, 128-token answer bound, model and resource constants stay frozen. The
old resource failure remains ineligible for v2. Representation and learning
remain gated on usable task evidence. Full objective completion is unresolved.

## Stop conditions

Stop construction for required production changes, a missing owner, unsafe or
unrepresentable failure accounting, source drift, an inadequate artifact
reserve, or an inability to distinguish represented inputs from physical work.
Return concrete evidence to the coordinator. Do not widen this scope to make
construction pass. Later snapshot reuse must not be claimed as full replay
throughput or a learned-method advantage.

## Construction reviewed on 12 December 2026

The scalar construction closed at root `02d9f82b7a20ef71e342cd4d7b828503de1c008f`.
The coordinator read all five scripts and independently rehashed 509 distinct
identities. All 423 prior files and their 63,985,725 bytes remain unchanged.
The new 48 files occupy 422,179 bytes. Complete retained inventory now contains
471 files and 64,407,904 bytes. The independent reader inspection exited zero.

Final controls pass 25 acceptance and 40 rejection cases. They cover completed
copy work followed by observation failure, allocation before copying, truthful
shared-close failures, no-op requests and unopened evaluation. They also cover
all four prior segmented defects. Three additional review findings were fixed
before sealing. The terminal now bounds encoded Unicode errors and counts
nested terminal files. Failed answers cannot consume a 128th feedback input
at the 128-emission bound. Coordinator read-only controls verified those fixes.

The complete scalar reservation is 65,108,029 bytes, including every prior file,
the full construction allowance, two 262,144-byte reports, two 32,768-byte logs
and an 8,192-byte terminal. This leaves 2,000,835 bytes below the fixed artifact
ceiling. The package explicitly establishes no future full runtime report bound.

The immutable package is `artifacts/backend/exact-snapshot-policy-v1` in the
backend owner's worktree. Its binding SHA-256 is
`c000a87c5f67a573e92b9812b1262d73b7bc67ad872ed8444481c19fcb99e33b`.
Its seal SHA-256 is
`e6757c65a8919f85502d93f1b7442869511934f2605a3d8f1b7fc6b33faff288`.
The coordinator audit is `.cache/coordinator/exact-snapshot-review-v11-001/`.
No scientific gate passed. [Plan 008](008-cpu-snapshot-tensors.md) defines the
next separately bounded CPU tensor implementation. No model command follows.
