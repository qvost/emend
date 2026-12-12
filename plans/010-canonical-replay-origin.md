# Plan 010: Bind replayed state to canonical source provenance

> **Executor instructions**: Follow this plan in order. Run each verification
> command before moving on. Stop and report on any STOP condition.
>
> **Drift check**: `git diff --stat 4a7f0db22a6ddc4e29711f05fa5eb7a8210b4d2d..HEAD -- src/emend/backend.py src/emend/study.py src/emend/context.py tests/test_backend.py tests/test_study.py`

## Status

- **Priority**: P1
- **Effort**: M
- **Risk**: HIGH
- **Depends on**: Plan 008; Plan 009 for later artifact publication only
- **Category**: security
- **Planned at**: commit `4a7f0db22a6ddc4e29711f05fa5eb7a8210b4d2d`, 2026-12-12

## Why this matters

The study runtime replays retained source tokens into a backend state and later
uses that state for deletions and answers. The current `StateHandle` records an
owner, serial and cursor, while `StateBackend.replay(tokens)` retains no exact
token digest or source revision. A valid-looking state can therefore be passed
to a later scope without proof that it came from the canonical source and
execution pins required by the approved architecture. This plan adds provenance
as a checked value and deliberately stops before cache lookup, CUDA reuse,
assay policy, learned work or model release.

## Current state

The executor must read the complete files before editing. Relevant locations:

- `src/emend/backend.py` — backend state ownership and replay. The protocol
  currently declares `replay(tokens: Sequence[int]) -> _State` and
  `StateBackend._consume` allocates and validates a state, but does not attach
  source identity.
- `src/emend/context.py` — `SourceId`, `Revision`, retained-token resolution and
  canonical deletion revisions. `SealedSource.retained_tokens(revision)` is the
  only accepted token materialization path.
- `src/emend/study.py` — `_StateBackend` protocol and `_TreatmentRuntime.setup`.
  Setup calls `backend.replay(self.source.retained_tokens(self.source.base))`,
  then normal validation, and adopts the state. Deletion candidates are replayed
  and validated through the same runtime.
- `src/emend/assay.py` — assay accounting and treatment orchestration. It is
  out of scope for this plan.
- `tests/test_backend.py` and `tests/test_study.py` — use the existing fake
  backend and scope fixtures as test patterns. Some fake scopes implement only
  `replay(tokens)` and must be updated only if the typed protocol change requires
  it.

The target code currently has these shapes:

```python
# src/emend/backend.py:401-416
@dataclass(frozen=True)
class StateHandle:
    _owner: object = field(repr=False)
    _serial: int
    cursor: int

@dataclass
class _Allocation:
    handle: StateHandle
    cache: Cache | None = None
    partial: list[Tensor] = field(default_factory=list)
    logits: Tensor | None = None
    scratch: bool = False
```

`StateBackend.replay` at `backend.py:964-965` passes only the token tuple to
`_consume`. `_consume` runs tokens, performs structural validation and returns
the handle at `backend.py:972-990`. Structural `validate` is also called inside
replay, fork, token advancement, fingerprint and inventory. It must remain
valid for origin-free scratch states. `fork` clones state for scratch at
`backend.py:1017-1031`; `release` clears tensor references at
`backend.py:1398-1413`. None of those paths records source or revision identity.

```python
# src/emend/study.py:285-292
class _StateBackend(Protocol):
    def replay(self, tokens: Sequence[int]) -> _State: ...
    def validate(self, state: _State, *, retained_tokens: int) -> None: ...
    def bind_origin(
        self, state: _State, *, tokens: TokenIds, origin: ReplayOrigin
    ) -> None: ...
    def validate_origin(
        self, state: _State, *, expected: ReplayOrigin
    ) -> None: ...

# src/emend/study.py:950-962
def replay() -> None:
    self._original = self._own(
        backend.replay(self.source.retained_tokens(self.source.base))
    )

self.recorder.run("setup.validate", lambda: backend.validate(
    self._original_state(), retained_tokens=self.source.base.retained_tokens
))
```

Deletion replay follows the same pattern at `study.py:1000-1046`: resolve the
checked target through `source.retained_tokens(target)`, replay it, validate its
cursor, and adopt it only after validation. `_attest` at `study.py:1441-1470`
checks selected `ExecutionPin` values against live backend provenance, then
returns canonical encoded bytes containing backend provenance, environment,
environment digest and numerical-policy digest. Those exact bytes are the
attestation input. The full `ExecutionPin`, including every `TokenizationPin`
field, must also be bound separately because `_attest` checks only the
tokenization artifact digest. The pinned backend provenance includes
`execution_policy`, `execution_policy_detail` and `execution_source_sha256`.

The existing `ExecutionPin` in `study.py` contains model identity, weight and
FLA source revisions, configuration, the full tokenization pin, environment
and numerical-policy digests, EOS and vocabulary. Bind both the SHA-256 of
`_encode(execution_pin)` and the SHA-256 of the exact raw `_attest` bytes. In
`_execute_study`, carry the raw execution attestation separately from report
`provenance`: on the borrowed path, the raw bytes are the incoming `attestation`
argument, not the `parent_execution_evidence_sha256` wrapper; on the owned path,
they are the exact bytes returned by `_attest`. Pass those raw bytes into each
`_TreatmentRuntime`. The source exposes canonical `SourceId` and `Revision`.
Do not import the torch-backed backend into `context.py`.

## Commands

| Purpose | Command | Expected |
|---|---|---|
| Focused CPU tests | `CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src OMP_NUM_THREADS=1 /home/qvost/.t3/worktrees/emend/emend-pinned-backend/.venv/bin/python -m pytest -p no:cacheprovider tests/test_replay_origin.py tests/test_backend.py tests/test_study.py -k 'replay_origin or canonical_origin' -q` | exit 0; only origin tests selected |
| Strict typing | `CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src OMP_NUM_THREADS=1 /home/qvost/.t3/worktrees/emend/emend-pinned-backend/.venv/bin/python -m mypy --strict --follow-imports=silent --cache-dir=/dev/null src/emend/_replay_origin.py src/emend/backend.py src/emend/study.py tests/test_replay_origin.py tests/test_backend.py tests/test_study.py` | exit 0 |
| Lint | `PYTHONPATH=src /home/qvost/Projects/emend/.cache/core-env/bin/python -m ruff check src/emend/_replay_origin.py src/emend/backend.py src/emend/study.py tests/test_replay_origin.py tests/test_backend.py tests/test_study.py` | exit 0 |
| Format | `PYTHONPATH=src /home/qvost/Projects/emend/.cache/core-env/bin/python -m ruff format --check src/emend/_replay_origin.py src/emend/backend.py src/emend/study.py tests/test_replay_origin.py tests/test_backend.py tests/test_study.py` | exit 0 |

Use the existing pinned interpreter only for focused CPU tests and strict typing.
If collection reproduces Triton's zero-active-driver registration failure,
add a test-module registration guard to `tests/test_backend.py` following the
CPU-only pattern in `tests/test_snapshot_tensors.py`. Import actual FLA modules,
then deny every driver access except returning a benchmark callback that raises
if invoked. Assert zero benchmark callbacks and uninitialized CUDA; make no
availability or device-count queries. Do not patch production code for driver
registration. Run only tests selected by `replay_origin or canonical_origin`,
not the unchanged backend suite. No model command, scientific artifact write,
installation, commit or push belongs to the executor.

## Scope

**In scope**

- `src/emend/_replay_origin.py` — stdlib-only immutable canonical origin value
- `src/emend/backend.py`
- `src/emend/study.py`
- `tests/test_replay_origin.py`
- `tests/test_backend.py`
- `tests/test_study.py`
- `tests/test_assay.py` scalar backend double and focused origin controls,
  added after coordinator review reproduced a missing protocol implementation

**Out of scope**

- `src/emend/assay.py`, assay budgets, scoring, thresholds, role bundles or
  representation/learned gates
- `_snapshot_tensors.py`, CUDA copy/ordering, FLA cache internals or model
  constructors
- `_artifact_store.py`, codec format, retained artifacts and Plan 009 caller
  integration
- configuration, dependencies, lockfiles, exports, docs outside `plans/`,
  scientific evidence, model release, commit or push

## Required behavior

1. Define frozen, slotted `ReplayOrigin` with `source_id`, `revision_id`,
   `cursor`, `tokens_sha256`, `execution_pin_sha256` and
   `attestation_sha256`. Its canonical byte form is compact, sorted ASCII JSON
   with a version tag. Hash token IDs as a compact ASCII JSON array. Hash the
   exact `_encode(ExecutionPin)` bytes to bind all fields, and hash the exact
   raw `_attest` bytes separately. Validate exact types, positive cursor and
   lowercase SHA-256 fields.
2. Compute the digest from the exact tuple returned by
   `SealedSource.retained_tokens(revision)` immediately before replay. Keep the
   low-level `replay(tokens)` and structural `validate(state, retained_tokens)`
   contracts unchanged. After replay returns and structural validation passes,
   call `bind_origin(state, tokens=..., origin=...)`. The backend independently
   checks cursor and token digest, permits binding once only to a fresh,
   non-scratch replay allocation, then stores the stamp. A failed replay or
   validation must never leave a stamped state available to callers.
3. Store the stamp in the backend allocation/state ownership path without
   changing tensor storage or CUDA behavior. Add `validate_origin(state,
   expected=...)` as a separate origin guard. Do not add origin checks to
   structural `validate`, which runs inside replay/fork and on scratch paths.
   The study runtime calls `validate_origin` on the accepted state before
   deletion proposal/replay and before answer fork. A foreign scope, stale
   revision, changed source/execution origin, or token mismatch must fail
   before those operations.
4. Forked question scratch states inherit no canonical replay stamp. `consume`
   leaves its parent unchanged and returns fresh unstamped storage. Any
   in-place mutation clears that state's stamp before mutation. Release, failed
   cleanup and close clear the stamp and preserve current ownership errors.
   Scratch answer and token-advance paths remain structural-only.
5. Keep existing public study result shapes and arithmetic unchanged. This is a
   provenance guard, not a cache, reuse policy, or quality claim. Do not add a
   lookup path or silently accept legacy unstamped states.

## Steps

### Step 1: Confirm drift and settle the value shape

Read the complete in-scope files and existing digest/attestation helpers. Confirm
the excerpts above and identify the smallest import boundary. If a stdlib-only
module is needed, define it with frozen slots and no torch import. Do not edit
until the value fields and canonical byte representation are explicit in this
plan.

**Verify**: the drift command exits 0 with no unexpected in-scope changes.

### Step 2: Add provenance at replay and validation boundaries

Add a one-shot bindable marker for fresh `replay` allocations. `consume` and
`fork` allocations are not bindable. Study obtains exact retained tokens and
builds the expected origin immediately before replay, performs structural
validation, binds the origin, then checks it. Keep the runtime's expected origin
with the accepted state and rederive it from the current source revision,
execution pin and raw attestation before deletion proposal and answer fork.
Resolve `SealedSource.retained_tokens(current_revision)` again and recompute
the expected cursor and token digest for those checks.
Update fake backends to verify exact tokens and origin equality. Do not weaken
tests with `Any` or unchecked casts.

**Verify**: selected origin tests in backend and study pass. This is a focused
selection, not a run of the unchanged backend suite.

### Step 3: Add adversarial focused tests

Cover exact token digest mismatch, source/revision mismatch, execution-pin
mismatch, attestation mismatch, failed replay with no stamped state, forked
scratch rejection, mutation/consume invalidation, release/close clearing and a
valid canonical replay. Assert failures occur before answer/deletion work and
do not alter existing result arithmetic.

**Verify**: focused pytest command passes with the new tests counted in output.

### Step 4: Run static checks and review scope

Run the listed mypy, Ruff and format commands. Inspect the complete diff and
confirm no model, CUDA, artifact, assay or configuration path changed.

**Verify**: all commands exit 0 and `git diff --check` exits 0. Confirm the
seven in-scope source/test paths are the only implementation changes. The
coordinator-owned plan and any README status entry are permitted documentation
changes under `plans/`.

## Done criteria

- [x] Canonical replay provenance is immutable, typed and source-bound.
- [x] Failed or unvalidated replay never produces a usable stamp.
- [x] Foreign, stale, mutated and scratch states are rejected before work.
- [x] Focused tests cover valid and adversarial paths and pass.
- [x] Mypy, Ruff, format and diff checks pass.
- [x] No assay policy, scientific gate, CUDA copy path, artifact publication or
  model release changed.
- [x] No files outside Scope are modified.
- [x] `plans/README.md` status is updated by the coordinator after review.

## STOP conditions

- Any current-state excerpt or public signature differs materially from the
  live code.
- Correct validation requires changing assay policy, execution arithmetic,
  CUDA tensor ownership, artifact publication or a file outside Scope.
- A fake backend cannot represent the checked provenance without weakening the
  production contract.
- A test or static check fails twice after a focused correction.
- The implementation proposes cache lookup, state reuse across sources, model
  release, or a scientific eligibility claim.

## Maintenance notes

Future CUDA-safe snapshot work must prove ordering, storage ownership and
independent canonical recomputation separately. This plan's stamp is necessary
for source identity but is not evidence that a tensor copy is numerically or
physically safe to reuse. Reviewers should inspect every path that creates,
forks, consumes, validates, releases or closes state. Assay integration remains
blocked until full parity, fresh role prerequisites, measured resource fit and
the other documented scientific gates are independently met.

## Coordinator plan review

A read-only cold review found that the first draft did not define how source
and execution provenance reached backend allocations, and applying the origin
check to structural validation would reject origin-free scratch states. This
revision defines post-validation one-shot binding, a separate runtime origin
check before deletion proposal and answer fork, and exact handling of borrowed
execution attestation bytes. It also binds the full execution pin separately
from `_attest` and scopes the focused test selection. These changes keep the
unit within its existing backend and study source/test scope. A second review
confirmed the design is actionable; the coordinator clarified the two remaining
wording points about the plan's explicit value shape and token-digest recheck.

## Implementation review and verification

Coordinator v13 reviewed the six-file worker delivery and reproduced its 104
focused origin tests, with 158 cases deselected. Strict mypy on those six files,
Ruff, formatting, AST parsing and whitespace checks passed. Test collection uses
the plan's CPU-only Triton registration guard. It imports the real FLA modules,
rejects driver operations and asserts that CUDA remains uninitialized.

Independent review then reproduced a caller defect in the existing assay test
double. `ScalarScope` lacked the new origin methods, so the existing 224-scope
test failed during `setup.validate`. The coordinator expanded scope only to
`tests/test_assay.py`. The corrected double checks replay identity and binding,
leaves scratch unstamped and clears provenance on mutation and cleanup. Its
preparation subclass records the final replay tokens after preparation. No
production assay code, counters, scoring or thresholds changed.

The coordinator inspected that correction and reran these focused cases:

```sh
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
/home/qvost/Projects/emend/.cache/core-env/bin/python -m pytest -p no:cacheprovider \
tests/test_assay.py::test_lifetime_all_224_scopes_and_persisted_gate \
tests/test_assay.py::test_canonical_origin_assay_guard_rejects_drift_before_fork_and_cleans \
tests/test_assay.py::test_failure_closes_once_and_keeps_all_rows \
tests/test_assay.py::test_failure_publication_preserves_primary_and_cleanup \
tests/test_assay.py::test_partial_preparation_failure_is_inspectable_and_charged \
tests/test_assay.py::test_inspection_rejects_preparation_reclassified_as_logical_inputs -q
```

All 14 selected assay cases passed, including the 224-scope case and three drift
rejection cases. All 106 study tests also passed in the core environment.
Ruff, formatting, AST parsing and whitespace checks passed for the assay test
correction. Whole-file assay typing was not run. Pytest emitted the known
`cache_dir` configuration warning because the cache plugin was disabled.

SHA-256 checks confirmed that all seven integrated implementation files equal
the reviewed candidate. An AST comparison confirmed that study changes are
limited to `_StateBackend`, `_TreatmentRuntime`, `_run_treatment` and
`_execute_study`. Result schemas, scoring, admission, attestation and publication
helpers are unchanged. This milestone establishes replay provenance controls.
It establishes no CUDA snapshot result, scientific gate or model release.
