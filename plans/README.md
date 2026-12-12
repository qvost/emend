# Emend implementation

The user authorized implementation, focused verification, milestone commits and pushes to `qvost/emend` on 12 December 2026. The user waived Plannotator approval and asked the coordinator to choose the recommended approach. The architecture in `docs/architecture.md` and the ownership contract in `docs/ownership.md` remain the implementation constraints.

The coordinator reviews evidence, integrates separate contributions and pushes verified milestones. Workers own separate files or isolated worktrees. Only one worker may install or execute the model environment at a time. Workers report results and blockers to the coordinator before receiving another assignment.

## Execution order

| Milestone | Deliverable | Required evidence | Status |
| --- | --- | --- | --- |
| Research | Recheck pinned sources and specify the executable replay path | Primary source links, compatibility findings, failure policy and resource limits | Complete, see `research/README.md` |
| Source | Minimal Python project and exact sealed-source revisions | Focused source tests, reproducible dependency commands | Complete, reviewed and checked in main |
| Backend | Pinned model loading and complete state ownership | Real short forward pass, state inventory, independent cache copies and continuation checks | In progress in isolated worktree |
| Replay | One complete replay-only study | Answers, accepted revisions, failures, partial costs, skipped events and teardown evidence | Deterministic implementation reviewed and checked in main; real execution requires backend |
| Assay | Frozen-model task ability on the planned 32 contexts | All cases reported, separate calibration and evaluation contexts | Pending reliable replay |
| Representation | Oracle correction capacity and usable gradients | Recurrent and convolution corrections, query fidelity and measured resource use | Pending usable task ability |
| Learned comparison | Factual descriptors and joint, additive and pooled repairs | Matched observations and budgets, tuned replay comparison, complete workload costs | Pending representation and resource evidence |
| Closeout | Reproducible commands and supported research conclusions | Improvement review, prose review, clean checks and remote milestone commits | Continuous |

The research gates can reject a mechanism. A failed task, compatibility or capacity gate is a result to retain. It does not justify fabricating a successful model run or proceeding to an unsupported claim. Paid resources require a separate resource decision.

## Ownership

| Worker | Owned files or responsibility |
| --- | --- |
| Coordinator | `plans/README.md`, implementation plans, integration, milestone review and pushes |
| Backend researcher | `plans/research/backend.md` |
| Replay researcher | `plans/research/replay-evaluation.md` |
| Repair researcher | `plans/research/repair-baselines.md` |
| Source worker | Isolated branch `emend/exact-source`. Core package, source tests and initial project configuration. |
| Backend worker | Isolated branch `emend/pinned-backend`. `backend.py`, backend checks, preflight and execution documentation. Exclusive model environment and GPU ownership. Configuration transfers after source integration. |
| Replay worker | Isolated branch `emend/replay-study`. `study.py`, `methods.py` and `tests/test_study.py` under plan 002. No model environment or GPU work. |
| Improvement advisor | `plans/reviews/initial-improve.md` and `plans/002-replay-study.md`. Source remains read-only. |

Implementation workers receive isolated worktrees and explicit file ownership. Reviewers use the improve skill without modifying source. Documentation passes use unslop while preserving technical claims and evidence.

Before context exhaustion, the coordinator transfers reviewed state and worker links to a new thread named `coordinator emend v2`, then `v3` and so on. The successor receives the user's original execution and handoff instructions verbatim, the exact source session and worktree, outstanding tasks and next actions. Only one coordinator integrates or pushes at a time.

## Current verification baseline

The initial checkout at `dd6482595559b579de71734bed03b79a6a110476` contained documents and Python declarations. The source milestone adds an importable package, lockfile and focused verification commands.

The remote is `https://github.com/qvost/emend.git`, with `main` as its default branch. The repository is public. Generated weights, environments, caches and experiment artifacts remain outside source commits under the existing ignore rules.

The research milestone at `8b4fd74` contains inspected primary sources, compatibility findings and implementation plans. It establishes no CUDA, model quality or performance result. The backend report requires an inventoried packed-weight conversion and bounded numerical checks before accepting model loading.

The coordinator reviewed source worker commit `72d9ea5c0fb4c8525cbe1190e5b71eeaf1c26122`, integrated it and reran the required locked commands on Python 3.11.18. All 64 source tests passed. Ruff lint, Ruff format, strict mypy and whitespace checks passed. The worker also built and inspected the wheel and source archive and exercised the built wheel without site packages. These results establish the pure source and package milestone. They establish no model result. Configuration ownership now passes to the backend worker; package exports remain coordinator-owned.

The coordinator reviewed replay worker commit `a1c110a719769600e4cc0a71ae7d9671917f8648` and integrated it as `7ec9ab2`. The runner retains complete or partial answers, accepted revisions, primary and ordered cleanup errors, skipped events and separate workload/teardown costs. It publishes immutable scalar evidence with artifact hashes. Coordinator checks also enforce both allocated and reserved device peaks and expose the public study API. All 113 focused source/study tests, Ruff lint/format and strict mypy pass in the core environment. The package still imports without Torch. Token-reference scoring is distinct from decoded task correctness. Real model integration, KL, state fidelity and performance remain unverified.

Plan 004 specifies the frozen assay and its calibration decision. The private `_run_study_with_weights` operation reuses the existing transaction runner while leaving shared load and close to the parent assay. Child artifacts bind a compact reference to the parent's full execution attestation. Focused CPU checks verify separate scopes, continued use of the same weights and cleanup after child publication failure. The assay worker owns preparation, interpreter, scoring and orchestration. Real execution still requires the backend and replay gates.

## Findings considered and rejected

- A public serving API, UI and backend registry remain outside the accepted first research scope.
- Multiple edits alone do not establish originality. The comparison must test interaction-aware repair against simpler repairs and tuned replay.
- The historical low-disk warning is stale. Resource checks must use observations from the current execution host.
