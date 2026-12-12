# Accounting review at 29d943ed

Changes are required before this contribution passes review. The three findings
below concern retained accounting and inspection only.

Reviewed commit `29d943ed3767e719d32a59b84ee5ee1bf2b57a4b` against base
`0791675d2680c189595a92c9d272c8c8588ff72e` in
`/home/qvost/.t3/worktrees/emend/t3-68d199ca`. The initial uncommitted diff
and final committed diff have the same SHA-256:
`178cf81ff0463976b891edc12169da9db2d9e2774db0fe802156ad26cbe00b8d`.
The final diff contains only the four files allowed by Plan 005 and the v5
accounting decision, with 945 insertions and 24 deletions.

| File | Initial and final SHA-256 |
| --- | --- |
| `src/emend/study.py` | `067eb8dd2d91f1d65ce3a12260d70f3dcec37706c7960565060a0d611f0daa6d` |
| `src/emend/assay.py` | `71886f670ad504d2302bf7c6f41eef86935e85998f938639696efde7ef664f87` |
| `tests/test_study.py` | `96173487738036bbc6b9f9b16a850c312f4e101aab25f9f5137be6ad771c8e12` |
| `tests/test_assay.py` | `5b03c6530424a2774a3103af7b2894fbe7d4b007782a32d11e4b724459934093` |

Accounting source references below name that immutable commit. Backend references
name the separately reviewed producer at `4b69425`, read from the root checkout.
The review used correctness and test coverage sections of the improve audit
playbook. It did not execute tests, import application or model modules, install
packages, edit source, start model work, commit or push.

## Findings

### [BUG-01] Require preparation evidence after graph execution

- **Priority**: P1.
- **Evidence**: `src/emend/assay.py:1176` requires the 14 fields when graph
  provenance is declared, but does not require preparation to have happened.
  `src/emend/assay.py:1201` accepts zero preparation counters when all inputs
  are classified as logical. `src/emend/assay.py:1222` accepts an empty event
  prefix and `src/emend/assay.py:1240` accepts zero preparation and reset time.
  The producer at `src/emend/backend.py:661` completes three real warmups,
  capture recording and one real validation replay before setting `ready` at
  line 703. `src/emend/backend.py:712` rejects entering an unready workspace.
- **Trigger and proof**: In a complete graph scope, retain all 14 fields and
  the graph policy, classify its aggregate completed and attempted inputs as
  logical, and retain zero preparation counters, empty events and zero
  preparation/reset durations. Every local validation condition accepts those
  values, including a snapshot with positive workspace imports or exports.
  Applying the same coherent change to parent and child snapshots preserves
  their byte equality and leaves aggregate totals, exactness, closed ownership,
  question rows and gate arithmetic unchanged. The existing scalar sizing
  artifact provides a concrete complete scope with 712 aggregate inputs,
  708 logical inputs, four preparation inputs and positive workspace use.
- **Impact**: Inspection can accept graph evidence that omits all preparation
  observations. The aggregate cap remains charged in this example, but its
  logical/preparation breakdown and separate preparation timing are false.
- **Effort**: S, including focused semantic tampering cases.
- **Risk**: MED. The check must preserve empty or partial failed preparation,
  eager first-token-only scopes and intentional diagnostic scopes.
- **Confidence**: HIGH. This follows directly from all reader predicates and
  the producer's ready-before-enter contract. No modified report was executed.
- **Fix sketch**: Require all five completed events and four preparation inputs
  when retained evidence proves graph preparation completed, such as positive
  workspace imports/exports or successful graph processing beyond the eager
  first token. Apply the check to closed scopes using retained preparation and
  logical evidence. Keep legitimate failed prefixes and current-workspace
  counter resets valid.

### [BUG-02] Reject exactness that contradicts earlier scope observations

- **Priority**: P2.
- **Evidence**: `src/emend/assay.py:1244` validates snapshots independently.
  `src/emend/assay.py:3051` derives aggregate exactness only from each final
  teardown snapshot. The producer initializes `_partial_reason` at
  `src/emend/backend.py:802`, sets it on failed preparation at line 705 or
  failed forwards at line 1333, and never clears it. Its ledger at
  `src/emend/backend.py:901` therefore cannot return to exact accounting during
  the same scope. `tests/test_assay.py:1072` covers equal counts after reset
  failure, but its tampering case changes only the final exactness boolean.
- **Trigger and proof**: Use the equal-count reset failure with completed
  `warmup-1` and `warmup-2` events. A final ledger with exactness changed to true
  and `partial_reason` changed to null satisfies every individual check.
  Updating the assay exactness flag and the child copy then satisfies the
  aggregate check even while workload, attempt and combined snapshots retain
  inexact accounting. The worker's retained scalar case has 582 completed and
  attempted inputs, demonstrating the relevant equal-count condition.
- **Impact**: Inspection can certify aggregate exactness while retaining
  observations that prove the same scope's accounting was already inexact.
  This is a contradiction, even when all known input totals are equal.
- **Effort**: S, including one focused coherent rewrite case.
- **Risk**: LOW. The producer makes inexactness permanent within a scope.
- **Confidence**: HIGH. All assignments to the producer's partial reason were
  inspected. No runtime reproduction was executed.
- **Fix sketch**: Reconcile exactness across each scope's retained observations.
  A final exact ledger must not follow any retained inexact ledger from that
  scope. Preserve inexact equal-count reset and bookkeeping failures, and do
  not impose cumulative monotonicity on workspace imports or exports.

### [BUG-03] Derive no-ledger exactness consistently for opened children

- **Priority**: P2.
- **Evidence**: `src/emend/study.py:1749` calls the treatment inside an outer
  `BaseException` handler. At line 1766 that handler records an unexpected
  failure and fills the missing result with a skipped treatment, then publishes
  the child. `src/emend/assay.py:2582` sets aggregate exactness to false whenever
  an actual child has no final memory snapshot. The new inspector at
  `src/emend/assay.py:3044` instead exempts every skipped treatment, including
  one with an indexed child. Line 3164 rejects the writer's false flag.
- **Trigger**: An interruption before the child treatment enters its internal
  handler, such as during runtime construction, is caught by the study's outer
  handler. It produces an indexed failed child with a skipped treatment and
  no memory snapshot. Later unopened schedules are also skipped. The writer
  reports inexact accounting, while the reader derives exact accounting.
- **Impact**: A legitimate retained operational failure becomes unreadable
  with `aggregate token accounting is inconsistent`. This conflicts with the
  requirement to preserve readable partial evidence.
- **Effort**: S, including a focused interruption case.
- **Risk**: LOW. The change concerns distinguishing opened child execution
  from synthetic schedules that were never opened.
- **Confidence**: HIGH for the code path and differing predicates. The
  interruption was not injected during this read-only review.
- **Fix sketch**: Use the same evidence and rule for no-ledger exactness in
  report generation and inspection. At minimum, an indexed child with a
  skipped treatment must retain the writer's inexact result. Cover child
  publication failure as well, where an actual child may lack an index.

## Other reviewed behavior and limits

The 14 live fields have no runtime defaults. `_memory` maps them directly and
copies preparation event dictionaries. Aggregate input charging remains in the
existing attempted-input cap. The reader rejects partial extensions, booleans
and negative counter/duration values, reconciles individual snapshot sums and
event sums, keeps reset time inside whole preparation time, and checks explicit
workspace and graph ownership on claimed completed teardown and prerequisites.
Workspace import/export resets remain valid. No unrelated task, scoring, gate,
resource, fixture, kernel or dependency-pin change is present.

The inspected runtime and prerequisite report structures use `memory` and
`*_ledger` keys for ledger objects or null. No concrete nested-schema false
positive was found. Historical absence of the entire extension remains
supported when graph execution is not declared.

The worker receipt at
`/home/qvost/.t3/worktrees/emend/t3-68d199ca/.cache/plan005-accounting/validation.json`
reports 132 focused tests passing, Ruff and format checks passing, strict core
typing passing, and the original failed report remaining inspectable with model
imports blocked. Those are worker results, not checks rerun by this reviewer.
The sizing artifact estimates 38,547,404 bytes for 224 scalar scopes including
prerequisites against the unchanged 67,108,864-byte cap. It establishes no model
or GPU sizing result.

Independent read-only hashes of the original manifest, index and report still
equal the three values pinned in Plan 005. The review imported only standard
library JSON/path utilities to inspect selected scalar artifact fields. The
three findings use code proofs rather than executed reproductions. They need
focused verification after correction. This review establishes no numerical
parity, GPU cleanup, performance or assay-fit result.

## Resolution

The coordinator corrected the three findings in `fbcbc90`, integrated locally
as `c24b616`. The original contribution is integrated locally as `c65698e`.
The correction changes only `assay.py` and its focused tests.

Graph observations with positive workspace imports or exports now require all
five completed preparation events. The same requirement applies when the first
recorded setup replay processes more than one logical token. Repeated separate
one-token replays can remain eager and do not prove preparation. Final teardown
and combined observations cannot discard preparation counters, durations or
events retained earlier in that scope. The event sums require four preparation
inputs when preparation completes. Empty and failed prefixes remain readable.
The scalar preparation double processes the eager first token before
preparation, as the backend does, and records no workspace import until
preparation succeeds.

The reader reconciles each scope's exactness across its retained snapshots.
Teardown and combined snapshots cannot claim exactness after an inexact
observation. Workspace import and export counters may still reset on close.

An indexed child without a final ledger now makes aggregate counts inexact even
when its treatment is skipped. Child publication failure can leave an actual
child without an index, so its opening cannot always be reconstructed. A failed
report with a retained `child.publication` error and an unindexed skipped
no-ledger scope may conservatively retain false aggregate exactness. This
exception cannot establish exactness or admit a successful or negative report.

Five focused cases passed with model imports blocked. They include a coherent
rewrite of all preparation observations, equal-count reset failure with a
rewritten final exactness claim, and pre-treatment interruption with successful
or failed child publication. Commands, source hashes and raw output are under
`.cache/coordinator/accounting-v6-001/`.

At integrated root `c24b616625a3715886b06aea1bc6645c6c316ad0`, all 135 focused
study/assay CPU cases passed in 135.95 seconds with model imports blocked. All
49 backend CPU cases passed in 8.50 seconds with CUDA hidden. Ruff, formatting,
strict core typing, combined optional typing and whitespace checks passed.
AST inspection confirmed all 28 producer and consumer fields match in order.
The original failed assay remained readable and its three pinned hashes were
unchanged. Exact receipts are under `.cache/coordinator/integration-v6-001/`.
These checks establish no new model, GPU, task-quality or performance result.

The coordinator narrowed the preparation proof after checking repeated
one-token replays. The focused run exposed two interrupted-preparation reports
whose error rows share the replay stage name. The reader now applies the
operation check only to rows with a cost record. All 136 study/assay CPU cases
then passed in 173.82 seconds with model imports blocked. Ruff, formatting,
strict core and optional typing, whitespace checks and original-report
inspection passed. The three historical hashes remain unchanged. Receipts are
under `.cache/coordinator/integration-v6-003/`. Backend source and tests were
unchanged, so their 49-case receipt above still applies.
