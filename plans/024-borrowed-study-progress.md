# Plan 024. Preserve borrowed study results when evaluation stops

## Status and scope

Design dated 13 December 2026. Priority P1, effort M,
risk high for failure accounting. Planned at `9bfadd41226b6c63ea4cd0a8eb9a799d6cec228f`.
This is a prerequisite for correcting Plan 023. That implementation remains
on hold. Plan 022 can proceed independently on its disjoint files.

After separate coordinator dispatch, one isolated worker may change only
`src/emend/study.py` and `tests/test_study.py`. Read both files end to end
before editing. Keep the public API, existing report and ledger fields,
policies, manifests, artifact formats, treatment runtime, scoring rules and
store ownership unchanged. Leave assay, backend, snapshot code, examples,
exports, configuration, dependencies, existing tests and evidence intact.
The coordinator owns the index, review, integration and release decisions.
No worker delegation, staging, commits or pushes.

## Where evidence disappears

The private borrowed call validates the parent's attestation, reserves a
child store and executes the same treatments as `run_study`. The caller owns
shared weights. Each treatment owns its states, attempts cleanup and returns
frozen scalar evidence. See `docs/architecture.md:82-88` and
`docs/ownership.md:46-52`. The ownership rule is explicit. "Preserve the
primary error when cleanup also fails."

In `study.py:2023-2060` the runner appends each result, completes cleanup,
then runs these operations before assembling `StudyReport` at line 2081.

```python
mark, timing_errors = _safe_begin(None, "evaluation")
treatments, questions = _evaluate(tuple(results), plan)
evaluation, failures = _safe_finish(
    mark, "evaluation-after-all-treatment-scopes", None
)
```

`_evaluate` catches `Exception` around each `_score` and builds replacement
rows at lines 1642-1696. A `KeyboardInterrupt` escapes. The store owner at
lines 1914-1946 attempts the terminal and close, then propagates the failure.
Only local variables retain the answers, costs and any earlier timer errors.
The current parent at `assay.py:2655-2715` and the held candidate at
`assay.py:3039-3124` can therefore select a skipped treatment and leave the
aggregate at exact zero. Plan 023 lines 259-277 and 409-412 require the
actual rows and counts even when the child never returns an index.

## Check the source before editing

Use a clean, isolated checkout at the coordinator's recorded dispatch SHA.
Run the following in Bash at its root. Expect exit zero, empty status and
diff, and an OK for each hash. Keep these shell variables and the function
for the final checks. A later base may contain the reviewed plan,
index or disjoint Plan 022 integration. The coordinator must review that
delta and confirm these pins before dispatch. Never reset a checkout to
the historical commit. Also verify this plan against its independent review
digest supplied at dispatch. Set `dispatch_sha` and `plan_sha256` to those
two coordinator-supplied identities.

```bash
set -eu
base=$(git rev-parse HEAD)
test "$base" = "$dispatch_sha"
printf '%s  %s\n' "$plan_sha256" plans/024-borrowed-study-progress.md | sha256sum --check
planned=9bfadd41226b6c63ea4cd0a8eb9a799d6cec228f
git merge-base --is-ancestor "$planned" "$base"
test -z "$(git status --porcelain=v1 --untracked-files=all)"
files=(src/emend/study.py tests/test_study.py)
git diff --exit-code "$planned" "$base" -- "${files[@]}"
sha256sum --check <<'PINS'
bd308e6a9bac95a755c44d0c4a2a01367af5786bfb318527f23d6de15ad28423  src/emend/study.py
5c68917fa55d3eeef238ad31d14ba7470a7873d1e35d7ce6966420e1519aff1e  tests/test_study.py
PINS
check_dependencies() {
    sha256sum --check <<'PINS'
45e135e7fa257d064ccf1c95bbff6ef1a5be7426b5d17926889197c9485e6a98  src/emend/assay.py
896b13ece8230b9cea0c7954b77d36db77f2a20cf5ee1c08b819cecd7b2c48dc  src/emend/_artifact_store.py
8f399f854a95e8a746afc35e758356429b4bdfacdaf9174b7a14155d8f82b8d6  src/emend/_study_artifacts.py
5bc0f1a023445914eb53ec6002e8aa984e130efe237c99d1b1a4a1fa81a9d357  src/emend/_cpu_snapshot_runtime.py
1a5fb31455033a0dc15ce6a81d8bf6c8eefc3c3c157d5616920abe9489d6d09e  src/emend/__init__.py
96546e25fd202fddb8e014a99d4b1aa97ab86210039ac24e0b9d96245f11f82e  pyproject.toml
6a8ee2eed12c35a5f8ba6472c8479fe08d3f58e8102167b03ef30dd088c37113  docs/architecture.md
1a6c75aa5af06ea97fe007b82349e89d3ddc7d98b6cd8dae3373db3e8f146a64  docs/ownership.md
b1bfdc0060c2d76b65b3ae49f146a1ed835481063bf94f840eecc792eaae02b6  plans/023-declared-root-artifact-accounting.md
PINS
}
check_dependencies
```

Read the pinned architecture, ownership and Plan 023, and trace the cited
parent, store and study paths. The held candidate is separate evidence.
Its patch SHA-256 is
`c4550a0732d0e1e385510fb03382a5b1dc3af32609c86e753118f1d0b5523d17`.
Its `assay.py` SHA-256 is
`bef1c927997630b46400370e9044dad2e1ef2b3276d3ba11974261c2204acd5a`.
The coordinator retains the original five hashes and worktree path in
`.cache/coordinator/plan023-delivery-binding-v19.json` alongside
`plan023-hold-v19.md` and `study-recovery-direction-v19.md`. Leave that
worktree and those records untouched. No held source enters this checkout.

## Implementation

### 1. Give the borrowed caller one private record

Add an optional keyword-only `progress: _BorrowedStudyProgress | None = None`
to `_run_study_with_weights` and `_execute_study`. Forward it to
`_execute_reserved_study`. Keep `run_study` unchanged. Omitted progress
requires no new record. Reject progress on the unborrowed private path before
admission. Preserve the existing attestation and deadline checks.

Use a small slotted holder with no constructor arguments. Its defaults are
`claimed=False`, `entered=0` and `snapshot=None`. At the very start of
`_run_study_with_weights` require the exact private type and fresh fields,
then claim it before parsing the attestation. Raise `StudyAdmissionError` on
reuse, including reentry, a prior failed admission or prefilled evidence.
Never clear or repurpose an old record. The parent creates one per attempt
and cannot use old evidence after a rejected claim.

Increment `entered` immediately before each actual `_run_treatment` call,
after the blocked branch. This counts possible work even if setup fails
before the first boundary. A skipped suffix never advances it. If an
unexpected escape leaves fewer real results than entries, a synthesized
skip for an entered method cannot prove zero work. Keep any real prefix and
compare `entered` with the number of non-skipped results, never the length
after skip filling. An entry records possible work even before a backend
scope opens. Do not change the shared `_run_treatment`
contract, which also serves `_cpu_snapshot_runtime.py:690`.

### 2. Save the actual tuple before the first evaluation operation

Use the existing `@dataclass(frozen=True, slots=True)` pattern at
`study.py:454-470` for a private snapshot with the following fields.

| Field | Meaning |
| --- | --- |
| `treatments: tuple[_TreatmentResult, ...]` | The exact tuple passed into evaluation, then the exact tuple it returns. |
| `primary_error: _Error \| None` and `cleanup_errors: tuple[_Error, ...]` | Existing study summaries at the last completed boundary. |
| `errors: tuple[_Error, ...]` | Chronological scalar occurrences for the parent when no report exists. |
| `evaluated: bool` | True only after `_evaluate` returns, including ordinary unscorable answers. |
| `evaluation_overhead: RuntimeCost \| None` | The actual `_safe_finish` result when available. |

After the existing treatment loop and its ownership `finally` at lines
2004-2051, form `raw = tuple(results)` once. Store the raw snapshot before
`_safe_begin`. Pass `raw` to `_evaluate` once. Retain the original results,
including failed and blocked rows, accepted revisions, attempts, complete
or partial token IDs, output and stop status, memory and coverage. Preserve
`None` costs. The existing frozen records contain copied preparation event
dictionaries at line 381. Treat these as read-only. Do not claim recursive
immutability, retain live ledgers or add a second serialization path.

Replace the frozen snapshot as each of these boundaries succeeds.

1. After `_safe_begin(None, "evaluation")` returns, include its errors before
   entering `_evaluate`. If evaluation raises, keep the complete raw tuple
   with pending scores. A partially scored local list never escapes. Leave
   overhead absent and let the original failure propagate. Do not run finish,
   evaluation, scoring or decoding again.
2. On evaluator return immediately replace the tuple and set `evaluated=True`
   before calling `_safe_finish`. Preserve the ordinary `Exception` path and
   its unscorable reason and invalid aggregates. Evaluation returning does
   not imply valid scores.
3. After the existing safe finish, keep its cost, including partial or
   unmeasured coverage, and every returned error. Do this before totals,
   resolved manifest encoding or report construction. Retain the existing
   two finish attempts inside `_safe_finish` at lines 1539-1566. Add no new
   timer calls. A later assembly failure must leave the evaluated rows intact.

Keep progress synchronous and local. Store no exception, traceback, callback,
weights, runtime, state, store, plan or evaluator reference. Never include
progress in a report or manifest. A returned report or `StudyArtifactError.report`
always takes precedence, including a failed close after a complete index.

### 3. Preserve failures once per occurrence

Keep the existing primary and cleanup fields on every row and study. Derive
the separate ordered `errors` tuple from the points where failures arise.

- Capture any borrowed startup failure and its trailing leaves at lines
  1996-2002, before a treatment can set the study primary.
- Process real treatments in method order. Lines 1428-1450 set
  `workload_complete` only when no earlier primary exists. Lines 1486-1488
  promote the first finalization failure and also put it in cleanup. For a
  failed complete workload, emit the entire cleanup tuple once. Otherwise
  emit the treatment primary when present, then the entire cleanup tuple.
  Attempts and events already describe those same failures. Keep their
  details on the row and never flatten them again into this sequence.
- Append every `study.unexpected` leaf from the catch at lines 2030-2033.
  Do not append the study primary as an extra occurrence. For evaluation,
  append start errors then finish errors exactly as collected. For the
  snapshot summaries, preserve the earlier primary or take the first timing
  error and append all timing errors to the prior study cleanup, as at
  lines 2057-2060. Merge the start errors only once.

Collect these references only on the requested path. Use the existing
`_errors` leaf order and sanitized messages. Never deduplicate by equality,
identity, kind, stage or message. If a group contains the same exception
twice, keep both occurrences. The escaping exception and child terminal and
close failures travel through `_execute_study` alone. Keep its original
exception identity for a single failure and its ordered group for several.
Never synthesize `StudyArtifactError` without a report. The parent will append
that escaping sequence once after `snapshot.errors`.

### 4. Exercise the borrowed entry point

Append typed tests in `tests/test_study.py`. Use `source`, `plan_for`,
`Weights`, `Scope`, `PartialAnswer` and real temporary stores. Follow lines
1182-1250 for attestation and ownership, 1256-1400 for timer faults and
2067-2233 for terminal and close checks. Keep all original tests and the
scientific import guard unchanged. Count calls and compare ordered tuples.

| Control | Required observation |
| --- | --- |
| Interrupt the first or second `_score` after asks with distinct IDs, tokens `(3,)` and `(4,)`, bound 2 | At evaluation entry every scope has closed once. Both raw answers `(6, 2)` and `(7, 2)` remain pending, even after the first comparison returned. Attempted, completed and emitted counts are 10, 10 and 4. Assert the exact raw tuple and no retry. |
| Fail `answer:2` with `PartialAnswer`, then interrupt scoring the first answer | Retain `(6, 2)` and `(91,)`, failed second row, skipped dependent ask, counts 10, 9 and 3 with partial coverage. No comparison of partial IDs. |
| Use `answer-ledger` after a complete answer | Retain `(6, 2)` even though the event failed. Final memory and unavailable counters stay absent. Earlier attempt memory still proves six input tokens. A second unsafe treatment stays skipped. |
| Fail only method close, then combine an earlier answer failure with grouped teardown faults | The sole close primary appears once in the occurrence sequence. A distinct earlier primary precedes every cleanup leaf. Reuse one exception twice inside a nested group. Preserve both positions and all original row summaries. |
| Fail evaluation start, then interrupt. Separately fail one or both evaluation finish attempts, then fail resolved manifest encoding | Start errors precede the escape. No finish follows an interrupt. After evaluator return keep its scores, both actual finish errors when present, and partial or unmeasured cost. Inject the encoding fault only on the `resolved_plan` object. |
| Interrupt with a nested group, then fail terminal and close | Check original objects in order, including repeated leaves. Attempt terminal once and real close once, with no index or normal publication. Check the intact interrupted terminal separately when that write succeeds. |
| Fresh and stale calls | Reuse after admission failure, interruption and success and during a boundary callback fails before another output or scope. A fresh record on the same weights has independent evidence. Check pre-entry rejection and entered failure before a real result separately. |
| Normal return, ordinary evaluator `ValueError`, publication failure and post-index close failure | The report or attached failed report remains authoritative. Check the real encoded report on success, unchanged parent attestation reference and no new fields. For ordinary evaluator failure check the existing unscorable aggregates at line 907. |
| Standalone real answer and borrowed call without progress | The same single interrupt object escapes as at line 2207. Standalone closes its weights. Borrowed calls neither load nor close them. The owner closes once after all intended calls. |

Use separate controls where one fault prevents another. Check output paths,
released state, actual call counts and the absence of a child report on
interrupted evaluation. A test that injects a ready-made report cannot prove
recovery. Name new tests with `test_borrowed_progress_` for log inspection.

## Verification and stop conditions

These commands apply only to a future implementation dispatch. Use Bash in
the same isolated checkout. After step 1 run `git diff --check -- src/emend/study.py`.
After steps 2 and 3 inspect `git diff -- src/emend/study.py` against the
boundaries above. Expect only the private record, forwarding, entry count
and evidence capture. After step 4 run the checks below in order on the
final pair. Run the full study module once. No assay, backend or broad suite.
The existing autouse fixture installs a denying finder. Put the recording
finder back in front after that fixture starts so a caught import error
still fails the run. Keep both finders in place during each test.

```bash
set -eu
python=/home/qvost/Projects/emend/.cache/core-env/bin/python
test -x "$python"
mkdir -p .cache
out=$(mktemp -d "$PWD/.cache/plan024.XXXXXXXX")
mkdir "$out/tmp"
core=(env -i PATH=/usr/bin:/bin LANG=C.UTF-8 HOME="$out" TMPDIR="$out/tmp"
      PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
      MYPY_CACHE_DIR="$out/mypy" RUFF_CACHE_DIR="$out/ruff" "$python" -B)
check_dependencies
sha256sum "${files[@]}" > "$out/candidate.sha256"
"${core[@]}" -m mypy --strict "${files[@]}"
"${core[@]}" -m ruff check "${files[@]}"
"${core[@]}" -m ruff format --check "${files[@]}"
"${core[@]}" - <<'PY'
import importlib.abc
from pathlib import Path
import sys

blocked = {"torch", "fla", "triton", "tokenizers", "transformers", "safetensors", "numpy"}
attempts = []

def forbidden(name):
    return name == "emend.backend" or name.partition(".")[0] in blocked

class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if forbidden(fullname):
            attempts.append(fullname)
            raise AssertionError(fullname)

assert sys.version_info[:2] == (3, 11)
assert not any(map(forbidden, sys.modules))
guard = Guard()
sys.meta_path.insert(0, guard)
import pytest
from emend import study

class RecordAttempts:
    @pytest.hookimpl(wrapper=True)
    def pytest_fixture_setup(self, fixturedef):
        result = yield
        if fixturedef.argname == "block_scientific_imports":
            sys.meta_path.remove(guard)
            sys.meta_path.insert(0, guard)
        return result

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_call(self):
        assert sys.meta_path[0] is guard

assert Path(study.__file__).resolve() == Path("src/emend/study.py").resolve()
status = pytest.main(["-p", "no:cacheprovider", "-v", "tests/test_study.py"],
                     plugins=[RecordAttempts()])
assert not attempts, attempts
assert not any(map(forbidden, sys.modules))
raise SystemExit(status)
PY
sha256sum --check "$out/candidate.sha256"
check_dependencies
test "$(git rev-parse HEAD)" = "$base"
git diff --cached --exit-code
expected=$' M src/emend/study.py\n M tests/test_study.py'
test "$(git status --porcelain=v1 --untracked-files=all)" = "$expected"
git diff --check "$base"
git diff --binary "$base" -- "${files[@]}" > "$out/candidate.patch"
sha256sum "$out/candidate.patch"
```

Require zero exits, both files clean under strict typing, lint and formatting,
every existing and new case passed with no skips, both candidate hashes
unchanged, only the two unstaged files and clean patch whitespace. Retain the
known pytest `cache_dir` warning from disabling its cache provider. Record
exact commands, controlled environment, paths, exits, elapsed time, process
IDs and reaping, logs, before and after pins, complete patch, failure history
and the named control results in the task's ignored directory. Inspect every
hunk. Deliver the records and hashes for fresh independent review.

Stop on drift, missing ownership or tools, a third file, altered legacy tests,
lost occurrences, invented costs or scores, changed cleanup or propagation,
or a guard violation. Allow one focused correction for a failed check. If a
second check fails, freeze the candidate and report both attempts. Recheck
changed bytes and retain earlier failures. No installs, optional environment,
model, tokenizer, configuration or checkpoint construction, device, driver,
CUDA, graph, stream, experiment, paid compute or scientific release.

## Handoff to a separately reviewed Plan 023 correction

After independent acceptance and integration, record the new commit and
both file hashes. Rebind Plan 023's eleven source pins, replacing its old
study hash with the accepted one. Verify the held patch and all five original
candidate hashes before copying into a fresh task. Review the correction
against all three holds, including mixed legacy and v2 markers and filesystem
names that alias the same encoded path. Preserve distinct hard-link paths.

The later parent must use fresh progress for each schedule. Prefer a returned
report, then an attached report, then this call's trustworthy progress.
Consume the real treatment before either skip path at held `assay.py:3090`
and `:3216`. Only a known unentered schedule can be filled as skipped.
If entered work has no reliable result, stop without fabricating a report,
skipped work or exact zero. Preserve earlier evidence. On interrupted scoring
with a real row, retain the row and original IDs in a failed in-memory
`AssayArtifactError.report`. Keep `child_index=None`. Use the final ledger
once, or the observed lower bounds across retained ledgers with exactness
false when it is missing. Never sum overlapping windows.

Keep unavailable scores absent. Derive operational success from the event
outcome, treatment status and teardown, as required at held lines 3898-3908.
`_unscored_schedule` currently forces false. The reader at lines 3674-3683
requires a boolean token match for complete IDs. Skip normal parent
publication, preserve a failed in-memory result, attempt only the incomplete
terminal and all closes. Never rescore, decode, weaken inspection or open a
gate. Preserve earlier schedule results and fill only untouched later work.

Reconcile in the child lease's synchronous finally after child cleanup with
`returned=False` on an escape. Retain floors `max(actual_bytes, C_before+A)`
and `max(actual_entries, E_before+33)`. Never add the allowance to actual
bytes. Keep the original cause through a failing `finish_child`. Preserve
the scalar occurrences, child escape and cleanup, reconciliation failure,
shared cleanup, parent terminal and close errors in that order. No next
child. Test first and second schedule interruptions, entered and pre-entry
faults, normal publication and 224 schedules, 928 events and 640 questions
where a complete row set exists. Those checks belong to the later task.
This study change alone supplies no parent fix, durability, resource fit,
task quality or scientific acceptance.
