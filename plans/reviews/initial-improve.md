# Initial implementation improvement review

Reviewed at commit `dd64825` on 12 December 2026. This is an improve audit of the earliest replay implementation requirements. There is no runtime to diagnose. Findings describe missing executable contracts and verification requirements, not observed bugs.

## Scope and evidence

Read `README.md`, `GLOSSARY.md`, `docs/architecture.md`, `docs/ownership.md`, `docs/experiment-plan.md`, `docs/research/evaluation.md`, `sketch/contracts.pyi`, `sketch/run.example.json`, `plans/001-exact-source.md`, and `plans/README.md` in full. Also read the completed replay research artifact at `plans/research/replay-evaluation.md`. The committed file inventory contains documents, declarations and ignore rules, with no `src/`, tests, project configuration or dependency lock. `README.md:7` explicitly states that model compatibility, repair quality and performance are unverified.

The user accepted treatment fail-stop, explicit skipped remaining events, no first-milestone fallback or retry, and preservation of actual acceptance, partial work and primary plus cleanup errors. Source implementation is assigned separately in branch `emend/exact-source`. That worker owns `context.py`, the initial package exports, `py.typed`, source tests and minimal project tooling. This advisor changed only this review and `plans/002-replay-study.md`.

BLANK discovery was bounded. `blank registry-search 'replay state evaluation' --section backend` and `blank registry-search 'state machine replay' --section backend` returned no installables. `blank search 'recurrent state replay experiment'` reported unavailable reranking and returned unrelated local-database and visual-design references. No returned reference informed this plan. This read-only contract audit needs no UI component or backend installation. No external library documentation, installed verification command, model run or resource measurement was verified by this advisor.

## Priorities

| Finding | Category | Impact | Effort | Risk | Execution |
| --- | --- | --- | --- | --- | --- |
| DX-01 | Verification | Unblocks any executable claim | S | Low | Source/tooling worker, then replay checks |
| CORRECTNESS-01 | Results | Makes accepted state and lifecycle failure observable | M | Medium | Plan 002, result and fault checks |
| CORRECTNESS-02 | Failure policy | Prevents silent conditional workloads and unsafe continuation | S | Medium | Plan 002, accepted fail-stop policy |
| PERF-01 | Measurement | Prevents partial or incomplete work appearing cheap | M | Medium | Plan 002, accounting checks |
| CORRECTNESS-03 | Isolation | Establishes replay/query orchestration without broadening the API | M | Medium | Plan 002, state and query checks |

Effort estimates cover the focused change and its tests. They overlap within plan 002 and should not be added together.

### [DX-01] Establish a locked verification baseline before executable claims

- **Evidence**: `README.md:7` describes a declarations-only repository. `plans/README.md:39` records the absence of an importable implementation, lockfile and runnable verification command. `plans/001-exact-source.md:17` assigns minimal project configuration and locking to the source worker. `plans/001-exact-source.md:41` requires establishing and running locked pytest, Ruff lint/format and mypy commands.
- **Impact**: A source or replay executor cannot yet substantiate passing tests, lint or type checks. An unexecuted command must not become evidence that a milestone passed.
- **Effort**: S, hours, for the minimal source/tooling baseline and focused checks.
- **Risk**: LOW. Tooling is bounded, but dependency choices must remain reproducible.
- **Confidence**: HIGH. Confirmed against the committed inventory and the current source plan.
- **Fix sketch**: Use the assigned source worker's minimal project and lockfile. Run its established locked pytest, Ruff and mypy commands after integration. Plan 002 labels all proposed commands as planned until an executor records their actual results.

### [CORRECTNESS-01] Record adoption separately from event and teardown success

- **Evidence**: `docs/ownership.md:42` already requires preserving the new revision after post-adoption cleanup failure. `sketch/contracts.pyi:288` defines a failure with kind and detail only. `sketch/contracts.pyi:328` returns accepted-or-failure without explicit adoption evidence on failure. `sketch/contracts.pyi:191` gives the report artifact location and counts but no concrete event artifact schema.
- **Impact**: An executor must choose a representation before it can distinguish failed-before-adoption from adopted-then-failed, retain a completed answer after teardown failure, or report setup failures with no accepted state. Inferring rollback from an error would contradict the accepted contract.
- **Effort**: M, about a day including fault tests and serialized result checks.
- **Risk**: MED. Incorrect result design could hide the actual accepted revision or duplicate errors.
- **Confidence**: HIGH. The lifetime behavior is already specified; its executable result representation remains open.
- **Fix sketch**: Add private scalar treatment, event, attempt and error records in `study.py`. Persist actual revision before and after, explicit adoption, ordered attempts, primary and cleanup errors, and independent workload/teardown completion. Keep raw states private and retain the small public `StudyReport` with an artifact index.

### [CORRECTNESS-02] Resolve the accepted failure policy into executable rules

- **Evidence**: `sketch/contracts.pyi:167` stores measurement, failure and fallback policy digests without concrete resolvers. `sketch/contracts.pyi:203` requires skipped dependent events after failure. `docs/ownership.md:48` leaves later query execution to the declared failure policy. `docs/ownership.md:50` requires partial-setup cleanup and preservation of the primary error.
- **Impact**: Implementers could otherwise choose different event schedules after the same failure. An OOM, failed synchronization or uncertain release could also contaminate subsequent treatments while their results appear independent.
- **Effort**: S, hours, with the result records in place.
- **Risk**: MED. Overly broad continuation changes both safety and the scientific workload.
- **Confidence**: HIGH. These are unresolved policy choices in declarations, now resolved by explicit user acceptance.
- **Fix sketch**: Implement `abort-treatment-v1` and `no-fallback-v1` as inspectable, versioned policy values behind their digests. Stop on the first treatment failure, emit skipped rows for every remaining event, attempt full teardown, and preserve all attempted work. Abort the study's remaining treatments after OOM, device/synchronization failure or uncertain ownership; independent later treatments may start only after a clean, ordinary treatment failure and verified teardown.

### [PERF-01] Define measurement coverage and separate branch limits from total work

- **Evidence**: `docs/architecture.md:106` sets the original-read-through-final-answer boundary and includes overlapping storage. `sketch/contracts.pyi:174` defines costs and permits unmeasured GPU time, but has no coverage or window metadata. `sketch/contracts.pyi:159` names `max_total_consumed_tokens`, while `sketch/run.example.json:33` uses 2,048 as a source-plus-query-plus-answer context bound. `docs/research/evaluation.md:131` requires synchronization, pinned execution settings and distinct cold/warm measurements.
- **Impact**: A short failed attempt could appear faster than a completed workload. The context bound could incorrectly reject repeated replay or fail to cap aggregate work. Summed peaks or duplicated weight categories could misstate memory.
- **Effort**: M, about a day for bounded accounting and its deterministic checks, excluding real accelerator validation.
- **Risk**: MED. A plausible number with the wrong boundary invalidates a cost comparison.
- **Confidence**: HIGH. Confirmed field names and measurement requirements; no numerical defect was observed.
- **Fix sketch**: Pin initial-read-through-final-answer workload timing, separate teardown, startup and evaluation rows, and report workload plus teardown as another explicitly named total. Track attempted model-token consumption separately from emitted tokens and per-branch context length. Mark partial or unavailable measurements explicitly, count one actual shared immutable weights object, and measure simultaneous memory rather than summing maxima.

### [CORRECTNESS-03] Test lifecycle orchestration without expanding backend scope

- **Evidence**: `docs/ownership.md:3` permits shared immutable weights but forbids shared mutable treatment storage. `docs/ownership.md:13` makes the original state the initial accepted state without another allocation. `sketch/contracts.pyi:331` requires no-op storage reuse. `sketch/contracts.pyi:339` requires independent query forks and unconditional scratch release. `sketch/contracts.pyi:354` requires registration before fallible allocation work.
- **Impact**: Pure value tests cannot establish storage reuse, failed-query isolation or cleanup of an allocation whose construction never returned a handle. Waiting for real model compatibility would unnecessarily block these independent orchestration checks.
- **Effort**: M, about a day alongside the replay runtime implementation.
- **Risk**: MED. Tests must exercise the actual runtime path without pretending a deterministic state double establishes FLA correctness.
- **Confidence**: HIGH. All behaviors are explicit accepted requirements without implementation evidence.
- **Fix sketch**: Use a private structural operation seam and an allocation-tracking deterministic test double in `tests/test_study.py`. Exercise real `_TreatmentRuntime` and `run_study` orchestration, including both sides of adoption and partial setup. Keep real complete-state fields, no-alias and continuation checks as a separate blocked backend gate.

## Dependency order and executor handoff

1. The source worker establishes exact source admission and locked tooling under plan 001. No new baseline plan is needed.
2. The replay executor implements plan 002 in only `src/emend/study.py`, `src/emend/methods.py` and `tests/test_study.py`. Context and backend remain dependencies owned by others. Deterministic contract checks can complete independently of model loading.
3. Backend owners resolve weight/source semantics and supply strict compatibility, complete-state and resource evidence. The coordinator then runs one real replay study before the task assay.

`plans/003-pinned-backend.md:31` records a packed `mlp.gate_proj` header of `[5632, 1024]` against separate gate/up shapes of `[2816, 1024]`, plus 24 `attn.D` tensors of shape `[4]` absent in current source. `plans/003-pinned-backend.md:33` records coordinator-verified source evidence. Commit `b48ca31d947479e4b64ff13f0ee5dcd0550dee99` establishes the packed gate/up row order. Commit `834989cc5367049face0f5818659666b0b8c5f4a` removes only D initialization, and the parsed complete parent class at `be6f0015569f1a818e5ab7e31052242ee99abed1` uses `self.D` only there. These are reported upstream checks, not independently repeated by this advisor. The backend executor must split packed rows, explicitly account for and quarantine unused D payloads, strict-load with zero unexplained source/destination keys, and numerically verify a justified reference. Preserve conversion provenance and the unknown publisher training checkout. Model execution remains gated on that evidence; deterministic source and orchestration completion does not wait for it. Undocumented tensor omission, randomly initialized substitutes and permissive loading remain prohibited.

## Considered and rejected

- Python, original-state anchoring, complete state ownership, one model and no public serving APIs are accepted choices. None is an improvement finding.
- No generic backend registry, public dependency injection, server interface, learned method implementation or new training system is needed for replay orchestration.
- Existing no-op, query isolation, partial allocation and post-adoption cleanup rules are sound requirements. Their absence from executable code is not evidence of an observed defect.
- The completed replay research document already supplies extensive assay direction. This audit adds no competing assay or threshold plan.
- No security vulnerability, runtime performance regression, model fidelity or task result was established. Dependency advisories, upstream weight conversion semantics, real backend execution, training and numerical tolerances were outside this audit.

## Checks and closeout

The two assigned artifacts were checked for existence, source citations, scope and plain wording. No implementation test, lint, type check, model load or timing command ran during this read-only audit. Plan 002 names future commands explicitly as planned and separates deterministic orchestration evidence from FLA evidence. The coordinator owns the index, implementation, integration, commits and pushes.
