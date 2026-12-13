# Plan 023: Account for declared artifact roots across assay and child publication

## Status and authority

This design was independently approved on 13 December 2026 against
`2d7439e5f463095dff2a1e0910bf337551931a92`. Coordinator dispatch grants one
isolated implementation under the exact five-file scope below. Design approval
is not implementation acceptance. Priority P1, effort L, risk high at filesystem,
child ownership, publication and compatibility boundaries. The user authorized implementation,
focused verification, independent review, coherent commits and normal pushes.
The user waived Plannotator and routine approval. The coordinator owns plans,
the index, acceptance, integration, execution releases, commits and pushes.

Plan022's isolated worker is terminal read-only after its verification stop.
Its implementation remains unaccepted. The coordinator owns any separately
bounded recovery task and the sole optional CPU process slot. This design
and its review use core source reads only. Its five implementation files are
disjoint from Plan022. No scientific release follows from either unit.

## Problem and intended result

`assay._ArtifactBudget` currently adds selected prerequisite sizes to files
found under the new output. It writes parent payloads directly and loses the
child's unused-versus-uncertain reservation distinction after child failure.
It does not inventory every caller-declared retained root or directory entry.
The existing `ArtifactStore` already supplies no-follow scans, tracked raw
publication, staging coexistence, conservative failed reservations and a held
incomplete terminal. Use that transport for the parent as well.

The result is one synchronous parent budget over explicitly declared roots.
Each child receives a nonoverlapping byte and entry allowance. Its finally
path reconciles the complete roots before the parent can publish or start
another child. New parent indices have an explicit version and a read-only
full-root inventory check. Legacy parent and child formats remain readable.

The proof is limited to declared-root physical paths at observed boundaries
and the actual synchronous owner result. Root completeness and exclusivity are
caller assertions. This protocol cannot prove historical writer inactivity,
final descriptor closure from an index, universal finite failure output,
persistent-I/O durability or survival of process death. Model input storage
outside declared roots is excluded. A later execution release must account
for every required retained artifact and log before claiming complete attempt
fit. Preserve every named limitation and all failed scientific evidence.

## Source binding and file ownership

Recheck every hash before implementation. A different root commit with these
exact files is permissible only after coordinator source and scope review.
Read all five implementation files end to end before editing. Also read the
complete architecture, ownership, Plan009, Plan012 and `_study_artifacts.py`,
plus study admission, borrowed-weight, publication and store-close paths.

| File | SHA-256 |
| --- | --- |
| `src/emend/assay.py` | `45e135e7fa257d064ccf1c95bbff6ef1a5be7426b5d17926889197c9485e6a98` |
| `src/emend/_artifact_store.py` | `896b13ece8230b9cea0c7954b77d36db77f2a20cf5ee1c08b819cecd7b2c48dc` |
| `tests/test_assay.py` | `712ac5ae2537cfd836bd10d9f45f0c4fbefdc07f143be213daf853ef116f4f6a` |
| `tests/test_artifact_store.py` | `90c6cac9053c75b1cb9611ed5e493970ddb9ab914aac3b46814c42a80dd7577a` |
| `examples/frozen_assay.py` | `71d402ad018a6fce05cfe5a3c72b193a502f305d2d66ee4ba2f648d01e89bbe5` |
| `src/emend/study.py` | `bd308e6a9bac95a755c44d0c4a2a01367af5786bfb318527f23d6de15ad28423` |
| `src/emend/_study_artifacts.py` | `8f399f854a95e8a746afc35e758356429b4bdfacdaf9174b7a14155d8f82b8d6` |
| `docs/architecture.md` | `6a8ee2eed12c35a5f8ba6472c8479fe08d3f58e8102167b03ef30dd088c37113` |
| `docs/ownership.md` | `1a6c75aa5af06ea97fe007b82349e89d3ddc7d98b6cd8dae3373db3e8f146a64` |
| `plans/009-bounded-artifact-store.md` | `e2ea35f7545bd1cfa825069a7f6e7eb0191ae77952b2073e898719baab521e69` |
| `plans/012-encoded-study-publication.md` | `079abbd621af83de7077489fde2efd490b5287b157ec342826ba62f3c9185111` |

The worker may edit exactly `src/emend/assay.py`,
`src/emend/_artifact_store.py`, `tests/test_assay.py`,
`tests/test_artifact_store.py` and `examples/frozen_assay.py`.
Everything else is read-only, including backend, study, codec, decoded
schemas, scientific artifacts, configuration, dependencies and exports.
Keep changes unstaged and uncommitted. No worker delegates or releases work.

The historical design input is
`.cache/coordinator/failure-output-final-direction-v19.json`. Its CLI line
count was wrong. The unchanged CLI is 118 lines and 4,043 bytes, not 100 lines.
Fresh bindings are in `.cache/coordinator/plan023-source-binding-v19.json`.

## Actual path and proposed ownership

The current path is `run_assay` at assay line 2474, `_ArtifactBudget` at
line 2143 and `_publish_assay` at line 2422. The child enters
`study._run_study_with_weights` at study line 1828 and closes its local store
before returning at line 1942. `StudyArtifactError` can carry a complete child
report after a physically complete child index was written but close failed.
The parent already keeps `child_index=None` on that exception. Preserve it.

```mermaid
flowchart TD
    Roots[Caller declares exclusive roots] --> Parent[Parent budget and held store]
    Parent --> Lease[One child allowance]
    Lease --> Child[Existing subtree study store]
    Child --> Reconcile[Finally scan and compare roots]
    Reconcile --> Parent
    Parent --> Final[Admit queued decisions, report and index]
```

Before, the parent adds selected sizes and performs direct writes. After,
`_ArtifactBudget` owns its store, actual inventory, conservative floors, active
child lease and finalization state. All parent capacity-changing entrypoints
go through this object. `ArtifactStore` remains the single filesystem scanner
and publisher. The existing child owns only its fresh subtree, still limited
by its `StudyPlan`, and never scans sibling or prerequisite roots against its
local allowance. The parent never writes while the child is active.

## Caller contract and root admission

Require `run_assay(*, manifest: Path, output: Path,
owned_roots: tuple[Path, ...], max_entries: int)`. Add repeatable required
`--owned-root` and required `--max-entries` to the run CLI. Inspection accepts
`inspect_report(path, *, stored_limit=ARTIFACT_CAP, max_entries=None)`.
The caller must supply `max_entries` for a new index. The legacy reader keeps
its old optional entry behavior. Add optional inspection CLI flags for these
two allowances. Preserve existing exit codes and decoded result meanings.

Roots must be a nonempty exact tuple of existing absolute lexical directories.
Reject booleans/nonpositive limits, NUL, `..`, symbolic links, special files
and an output outside or equal to a declared root. Never `resolve` a supplied
root, output or new-index path. Normalize redundant lexical components and
collapse overlapping roots, sorting by path depth and then path. Distinct
paths remain separately charged, including hard links and identical copies.
Every normalized root and retained path has at most 4096 filesystem-encoded
bytes. Root count, recorded file count and descendant directory count together
must fit the single declared max_entries bound. Let N be the number of
normalized roots and E the charged physical file/directory entry count,
including the held terminal. Every new API and parent admission enforces
`N+E<=max_entries`, plus the prospective staging/final entries described
below. Roots count as metadata only and never also as traversal entries.
Empty descendant directories are physical entries. Keep N fixed for the run.

Use `L = min(ARTIFACT_CAP, evidence.resources.retained_artifact_bytes)`.
No scientific ceiling or reserve changes. The parent has logical final
headroom `H=4*1024*1024` and an actual held terminal allocation of 1024 bytes.
H is conservative logical headroom, not a promise that every report fits.
Remove the old `failure-index-reserve` file and its direct/unlink writer path.
The held terminal stays charged in every actual and conservative total.

Scalar prepared/evidence parsing may precede store creation. Immediately after
the store is returned, establish one owning try/finally before another
fallible operation. Take a complete capacity snapshot. Baseline files exclude
only the new output's terminal; baseline directories exclude only the new
output directory. Admit initial charged bytes plus H, and N+E plus enough
prospective entries for the required parent work, before tokenizer, model or
resource/device calls.

Before any optional construction, verify baseline coverage by lexical path
and full byte identity for the original supplied manifest, the execution
index path named by that manifest, every prerequisite path formed from that
index's parent and declared relative artifact path, any prior report index,
and the snapshot's distinct `config.json` and `tokenizer.json` paths. These
copies count separately from evidence-role copies. Do not hide an alias by
using a resolved path returned by an existing semantic helper. Verify the
original manifest bytes and copy those exact bytes through `publish_raw`.
The raw manifest's canonical content and semantic identity stay unchanged.

Checkpoint weight files outside the declared roots are excluded from this
artifact inventory. Declaring a model input root intentionally includes all
its files and can exceed L. Never silently omit files to make it fit.
No automatic traversal of an undeclared model directory is added.

Move snapshot checks, tokenizer creation, live tokenization checks,
simplification checks and subsequent work under the parent owner. If failure
occurs before a real `AssayReport` exists, attempt the held terminal and all
closes and preserve primary, terminal and close failures in that order.
Do not fabricate a report, zero cost, attempted row or successful cleanup.
Ordinary admission failures may use a fixed `AssayAdmissionError` with the
ordered original cause. Preserve interruption identity and grouped leaves.

## Store additions

Keep `Inventory`, `ByteIdentity`, `FileIdentity`, existing encodings, terminal
frames, create/read/publish behavior and child constructors compatible. Add
frozen slotted `StoreCapacity` with normalized absolute `owned_roots`,
`inventory: Inventory`, sorted unique absolute `directories`, `entry_count`,
`charged_bytes` and `charged_entries`. Validate exact types and consistent
file/directory counts. Physical directories exclude only declared root dirs.
Root count is separate from entry_count and charged_entries. These new APIs
require `len(owned_roots)+charged_entries<=max_entries`. Enforce that sum
before traversal grows and before capacity reservations are accepted. Do not
change the existing child's root-excluding legacy constructor or scanner
contract. The parent reserves its metadata N once on top of physical credits.

Add `inventory_roots(*, owned_roots: tuple[Path,...], total_limit: int,
max_entries: int) -> StoreCapacity`. It opens existing roots through tracked
no-follow descriptors, runs the complete existing scanner and closes every
acquired descriptor in reverse order. It creates nothing and needs no store,
output, terminal or writer. It bounds path bytes, roots and entries before
unbounded traversal. Read-only charges equal actual observations. Preserve
primary then every attempted-close leaf, including interruptions and combined
scan/close failures. Never return a partial inventory.

Add `store.capacity() -> StoreCapacity`. Reuse the same scanner, lock and
failure latches as `inventory`. Its charged totals are
`max(actual, existing reservation)` independently for bytes and entries.
It must not release a failed staging reservation. `inventory()` stays
compatible. Add `store.mkdir(name: str) -> Path` only for a fresh flat child of
its held output descriptor. Reuse bounded free-basename checks. Reserve one
entry before mkdir, open/register any acquired fd before further operations,
fsync the parent and close owned fds. Reject existing destinations and path
traversal. On any uncertainty retain reservation, latch normal writes off,
preserve created paths and ordered failures. Do not add recursive mkdir,
deletion, overwrite or a second publication transport.

Keep legacy store callers compatible. New path/metadata restrictions apply
to these new capacity/root APIs and the new parent protocol. Do not loosen
existing bounds or add optional imports. Existing `_scan` users must retain
their exact full-inventory and cleanup behavior.

## Parent state and publication accounting

The private budget owns active, finalizing, failed/uncertain and closed states.
Every parent write, scopes mkdir, child admission, terminal, finalization and
close checks these states before touching the store. All capacity-changing
entrypoints reject an active lease, including terminal and close. The child's
finally always settles active custody before parent cleanup. Ordinary store
failed/closed behavior remains independent and unchanged.

Let C and E be the maximum of actual store snapshot, store reservations and
the parent's conservative byte/entry floors. Before ordinary payload P,
require `C+2*len(P)+H<=L` and `N+E+2<=max_entries`. Reserve
the parent's `C+2P` floor before transport. Use only `store.publish_raw`.
After complete success retire exactly one P/staging-entry credit. Any failure
keeps the full reservation. Any attempted parent transport failure, including
mkdir, disables both ordinary writes and final bundle publication. Only the
held incomplete terminal and cleanup remain. No partial
path, failed reservation, old report, prior child or terminal credit is freed.
Before a scopes directory write, require `N+E+1<=max_entries` and reserve its
one physical entry with the same policy.

Distinguish pre-transport headroom refusal from attempted transport failure.
A decision whose headroom check refuses before any store publication may be
queued, with its exact bytes, for the final bundle if all inventory and parent
store checks remain sound. A known stopped child failure also preserves a
healthy parent store's finalization eligibility. An attempted parent
publish_raw or mkdir failure permanently enters terminal-only state. Never
queue its attempted payload for a retry, call finalization afterward, bypass
the store's failed latch, reopen a store or create a second writer. Unknown
inventory or child custody also enters terminal-only state.

Before and after each parent operation, compare immutable baseline identities
and previously retained actual paths/directories. Only the named operation's
admitted additions are allowed. An unexpected mutation, deletion, addition,
scan failure or unknown custody disables ordinary and final publication.
Only the held incomplete terminal and safe cleanup remain. No scan recovery
or disappearance of bytes re-enables capacity after uncertainty.

## Single child lease

Create `scopes` once through the parent store's flat mkdir. For each child,
take a complete reconciled snapshot before building its plan. Let
`A=L-C-H`. Require A positive and `N+E+33+6<=max_entries` before the child.
The 33 credits cover the existing child's 32 internal entries plus its new root
directory. Six credits conservatively cover remaining parent publication.
Register the exact child path, before-inventory, C/E and A/33 reservation in
the parent before invoking `_run_study_with_weights`. Use its existing copier,
publication, terminal and close paths. Pass exactly A as the child's stored
allowance. Keep input/deadline/scoring decisions and child data unchanged.

In a synchronous finally after every return, exception or interruption, ensure
child publication has stopped and its cleanup was attempted, then scan all
declared roots. Baseline and earlier run files/directories must match exactly.
Additions must be only beneath this exact child subtree, no more than A bytes
and 33 entries including its directory. Every retained child physical path is
charged once, including failed staging/final/terminal files and a child index
whose close failed. No other child may start before reconciliation finishes.

On successful return and successful reconciliation, release only the unused
allowance and retain actual child files. Existing study return semantics prove
the local store close returned. A failed returned study remains failed.
On any exception with known stopped/cleanup-attempted child and successful
reconciliation, keep byte floor `max(global_actual, C_before+A)` and entry
floor `max(global_actual_entries,E_before+33)`. Do not add A to actual bytes.
Keep `child_index=None` on `StudyArtifactError`, every actual treatment row,
every ordered error, lower-bound counts and unsafe-work stops. No next child
or ordinary parent write may use uncertain credits. Queue later decision
payloads for the final bundle. Unknown reconciliation or custody instead
latches terminal-only failure. Child cleanup never credits inputs or safety.

## Exact final bundle

Keep raw parent manifests, execution wrappers, decisions and report schema v1.
After children stop and shared cleanup, rows, decisions, errors and timers are
fixed, queue any unwritten calibration/evaluation decisions with their exact
bytes. At most two decision payloads are pending. The current loop assigns a
decision before writing it. Preserve complete report/decision/integrity
consistency when an earlier child failure exhausts ordinary headroom.

The final ordered bundle consists of pending decisions in split order, final
`report.json`, then raw `index.json`. Form each once. Include prospective
decision/report identities in the index before writing. Never write an index
that references a missing decision. Keep all existing physical child files
in the prospective index, including partial evidence whose child_index is null.

For ordered payload lengths p1 through pn, admit the entire bundle by
`C+max_j(sum(p_before_j)+2*p_j)<=L`. Here C includes actual, store reservations
and retained parent/failed-child floors. With k pending decisions also require
`N+E+k+3<=max_entries`. This accounts for roots and staging/final coexistence at each
write. The R/I-only special case is `C+max(2R,R+2I)<=L`. Use the general
formula when a decision is pending. Release H for this exact admitted bundle
only. The parent store must remain healthy, with no attempted failed parent
transport or unknown inventory/custody. A known stopped child failure and
unattempted queued decision do not themselves invalidate this eligibility.
No other write, next child or recomputation is allowed while finalizing.

Publish sequentially using the existing store transport. After payloads and
before index, rescan and require the exact prospective physical inventory
and directories. The already formed I must not change. Publish index last.
On any oversize, encoding, write, fsync, link, unlink, scan, timer or close
failure keep the latest complete in-memory report and every ordered error.
Never retry, shorten, omit fields/errors/partial IDs, switch encoding or write
a second report. Attempt the existing one-shot incomplete terminal while its
descriptor is available, then every remaining close. A failed terminal adds
its error and grants no receipt.

Return only if final publication and every owned close returned successfully.
After a close failure following index publication, retain the latest report
in `AssayArtifactError`, preserve the original close group and all earlier
errors, and do not reopen the terminal or rewrite bound bytes. The persisted
index cannot certify that close. Its claim remains payload publication only.

## Closed parent index v2 and inspection

Use a distinct index schema `emend-frozen-assay-index-v2`. Do not change SCHEMA,
the report, prepared manifest, decisions, attestation or scientific digests.
The exact top-level fields are `schema_version`, `publication_boundary`,
`accounting_scope`, `manifest`, `owned_roots`, `limits`, `baseline`,
`directories`, `files` and `coverage`.
`publication_boundary` is `payloads-and-index`; `accounting_scope` is
`declared-roots`. `limits` has exact keys `stored_bytes` and `max_entries`.

`baseline` has exact keys `files` and `directories`. Baseline file rows have
absolute lexical `path`, nonnegative builtin `bytes` and lowercase `sha256`.
Directories are sorted absolute paths. Current `files` retain the existing
relative Artifact row fields `path`, `bytes`, `sha256`, `role`, with raw
physical identities and unique roles/paths. They cover all current run files,
including the 1024-space terminal, and exclude the parent index. Current
`directories` include the new output and all descendant run directories.
Baseline/current paths are disjoint; roots themselves are excluded as dirs.
No inventory self identity is needed. The reader derives the parent index's
identity from its originally read raw bytes.

`coverage` has exact fields `original_manifest`, `execution_index`,
`prerequisites`, `snapshot_configuration`, `snapshot_tokenizer` and
`prior_index`. Each required file reference has `path`, `bytes`, `sha256` and
must match a baseline file. `prior_index` is null only when no prior exists.
Prerequisite rows also have unique `role` and match every execution artifact
by the original index-relative lexical path and identity. References may share
a physical path with another coverage role, but inventory charges that path
once. Distinct configuration/tokenizer copies remain distinct physical paths.

The new reader first makes only a lexical absolute index path and bounds its
raw read by `min(caller stored_limit,ARTIFACT_CAP)` using the existing
no-follow `_raw_bytes`. Reject duplicate JSON keys and malformed/recursive
structures. Dispatch by exact index schema before any referenced payload read.
Keep the legacy SCHEMA branch and old semantics compatible. A symlinked
supplied new-index ancestor must fail before `resolve` can erase it.

For v2 require positive builtin caller max_entries. Validate closed field sets,
root/path byte limits, lexical containment, disjoint inventory paths, exact
types/hashes, bounded cardinalities and directory/file uniqueness before
traversal. Caller limits cap index-declared limits. Complete metadata including
root count is bounded by max_entries. Require exactly
`N+baseline_file_count+current_file_count+baseline_directory_count+current_directory_count+1<=max_entries`.
The final 1 is the raw parent index. This is the same combined bound enforced
by writer admission; no root is counted twice as a directory. Reject symbolic links and special files
through actual no-follow traversal, not only path-string checks.

Use `inventory_roots` for a bounded read-only full-root scan. Compare its exact
union to baseline files plus current files plus the raw parent index identity,
and its directories to both recorded sets. Check unique physical-path bytes
against caller, declared, ARTIFACT_CAP and then the execution resource limit.
Never add selected prerequisite sizes a second time. Validate coverage by
actual original manifest/evidence paths and identities. Verify the terminal
contains exactly 1024 spaces. Preserve every existing child-reader, semantic,
provenance, memory, rows, counts, score, decision and integrity check.

The summary adds `proof_state="payloads-and-index-verified"`,
`accounting_scope="declared-roots"` and
`final_store_close="not-certified"` for v2. A full-root scan proves only the
observed union, not exclusive ownership over time or final close. Rehashed
semantic tampering must still fail through the unchanged semantic checks.

`_check_simplification` must reject this publication-only v2 proof immediately
after inspection, before consuming it as an operational completion witness.
Preserve the legacy quality-only negative branch unchanged. A new negative
report may inspect as negative yet cannot open task version two. A separately
reviewed trusted completion witness is required before changing that rule.
The original resource failure remains ineligible for simplification.

## Focused controls

Use the actual writer, inspector and parent/child entrypoints with existing
scalar doubles. Keep the scientific-import denial fixture. Cover these cases:

- Complete overlapping roots, hard links, duplicate copies, unrelated retained
  history/log files, empty directories, lexical aliases and all mandatory
  coverage paths. Reject undeclared original manifest, evidence, prerequisite,
  prior index and distinct snapshot config/tokenizer copies before optional work.
- Exact/one-below total bytes and combined root/physical entry bounds,
  including several empty roots where the writer's exact accepted limit also
  passes the new reader and one-below fails before optional work. Root/path
  metadata bounds, index
  limits, 32 child internal plus 1 root credits, 6 remaining parent credits and
  staging coexistence. Bound caller allowance before referenced file reads.
- Active child rejects ordinary write, mkdir, second child, finalization,
  terminal and close. Every child outcome reaches synchronous reconciliation.
  A successful child releases only unused credit; all failed outcomes retain
  full A/33 floor without actual+A double charge. No subsequent unsafe child.
- Every child failure position, including complete index then close failure,
  grouped interruptions, failed staging and failure before a local store
  returns. Preserve child_index null, actual rows, partial IDs/counts and all
  ordered failures. No unknown local reservation is reused.
- Changed/deleted baseline or earlier child, external additions outside the
  active subtree, symlink/FIFO/special entries, scan and root/traversal/file
  close faults. Unknown reconciliation permits held terminal and cleanup only.
- Queued decision plus R/I peak admission at exact bound and one below. Include
  complete repeated grouped errors and an oversized final report. No report
  can reference an unwritten decision or silently omit integrity evidence.
- Every parent final payload position, write/fsync/link/unlink failures,
  terminal plus multiple close failures and interruption order. Check retained
  partial/staging/final paths, unchanged old bytes and no retry/reopen/rewrite.
  Distinguish a pre-transport queued decision from attempted failed decision
  transport. Only the first may join the final bundle. After any attempted
  parent publication/mkdir failure assert no final/report/index transport,
  while terminal and all closes are attempted in order.
- Pre-tokenizer failure after store return preserves primary/terminal/close
  errors without inventing a report. Parent-close failure after successful
  index retains a failed in-memory report and no final-close certification.
- New v2 with both child index versions, bounded full-root inspection, omitted
  unrelated file/dir and later additions, raw index tamper, duplicate keys,
  rehashed semantic tamper, lower caller allowance and missing entry allowance.
- Explicit legacy parent fixtures preserve old reader and quality-only
  simplification behavior. New publication-only negative proof denies
  simplification. Do not grant a broader scientific gate from either reader.

Adapt only necessary assay helpers and call arguments. Preserve semantic
assertions and actual 224 scopes, 928 events and 640 questions. Narrow
`test_child_close_failure_keeps_parent_failed_and_index_unassigned` to inject
the intended child failure, then add a distinct parent-close case. Do not let
the new parent store accidentally broaden that old fault. Preserve the legacy
simplification test with an explicit legacy fixture and add new v2 rejection.
Do not weaken rehashed semantic tests to mere stale-hash failures.

## Verification and delivery

Use only `/home/qvost/Projects/emend/.cache/core-env/bin/python`. No install,
optional environment, tokenizer/model/config construction, backend import,
CUDA/driver/graph/stream call, server, scientific artifact mutation or release.
Core scalar fixtures are allowed under the existing import-denial guard.
Set an ignored absolute local TMPDIR because `/tmp` can fail with EDQUOT.
Set `PYTHONPATH=src`, `PYTHONDONTWRITEBYTECODE=1`,
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`. Disable pytest's cacheprovider and retain
the known cache_dir warning. Keep command output in the task's ignored logs.

Run strict mypy, Ruff and format for the five in-scope files first. Then run
`tests/test_artifact_store.py tests/test_assay.py` once on final changed bytes.
Run existing `tests/test_study_artifacts.py` once as a store-reader compatibility
control after the shared scanner changes. No unchanged backend or whole suite.
Finally inspect full-patch whitespace including any additions, exact scope,
source pins and every changed hunk. All required checks must pass on accepted
final bytes; a prior-source pass is not final evidence.

Deliver REPORT, HANDOFF, complete patch and changed-file SHA-256 identities,
all commands/arguments/environment/exits, wall costs, process PID and reaping,
before/after source pins and complete failure/correction history. Record
complete reads versus partial reads and each named control's actual evidence.
The worker stays terminal read-only, unstaged and uncommitted. Coordinator
reads whole final files and hunks, runs focused final checks, obtains fresh
independent acceptance, then makes one coherent scoped commit and normal push.
Passing tests alone never grant acceptance.

Stop for source drift, sixth file, missing ownership, unaccounted writer,
unknown child custody, weakened guards, altered scientific semantics, discarded
error occurrences, truncation, universal-fit claim, final-close inference,
tool failure or two verification failures after one focused correction.
Freeze the stopped candidate and preserve all history. Resumption needs a new
coordinator task. No broad cleanup, force push or terminal worker restart.

This unit supplies bounded declared-root accounting and truthful publication.
It does not prove future assay fit, universal durable retention, numerical
parity, resource admission, fresh prerequisites, task quality or learned repair.
FULL Emend remains incomplete.

## Independent design review

A fresh read-only reviewer read the complete draft, all five implementation
files, architecture, ownership, Plan009, Plan012 and `_study_artifacts.py`,
plus actual study admission, borrowed-weight, publication and close paths.
The final 481-line draft was approved at SHA-256
`4fe1e97faf5f3bea27058fede375ae5328b7392155254cc1c8c3300cc38aca55`.
All 11 source pins matched before and after review. Corrections unified the
root metadata and physical entry bound, and made attempted parent transport
failure terminal-only. The reviewer confirmed child credits and the queued
decision, report and index peak formula. No tests or runtime operations ran.
Implementation and scientific acceptance remain separate.
