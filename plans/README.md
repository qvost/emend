# Emend implementation

The user authorized implementation, focused verification, milestone commits and pushes to `qvost/emend` on 12 December 2026. The user waived Plannotator approval and asked the coordinator to choose the recommended approach. The architecture in `docs/architecture.md` and the ownership contract in `docs/ownership.md` remain the implementation constraints.

The coordinator reviews evidence, integrates separate contributions and pushes verified milestones. Workers own separate files or isolated worktrees. Only one worker may install or execute the model environment at a time. Workers report results and blockers to the coordinator before receiving another assignment.

## Execution order

| Milestone | Deliverable | Required evidence | Status |
| --- | --- | --- | --- |
| Research | Recheck pinned sources and specify the executable replay path | Primary source links, compatibility findings, failure policy and resource limits | Complete, see `research/README.md` |
| Source | Minimal Python project and exact sealed-source revisions | Focused source tests, reproducible dependency commands | Implemented in worker branch, pending integration review |
| Backend | Pinned model loading and complete state ownership | Real short forward pass, state inventory, independent cache copies and continuation checks | In progress in isolated worktree |
| Replay | One complete replay-only study | Answers, accepted revisions, failures, partial costs, skipped events and teardown evidence | Deterministic work follows source; real execution requires backend |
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
| Improvement advisor | `plans/reviews/initial-improve.md` and `plans/002-replay-study.md`. Source remains read-only. |

Implementation workers receive isolated worktrees and explicit file ownership. Reviewers use the improve skill without modifying source. Documentation passes use unslop while preserving technical claims and evidence.

Before context exhaustion, the coordinator transfers reviewed state and worker links to a new thread named `coordinator emend v2`, then `v3` and so on. The successor receives the user's original execution and handoff instructions verbatim, the exact source session and worktree, outstanding tasks and next actions. Only one coordinator integrates or pushes at a time.

## Current verification baseline

The initial checkout is commit `dd6482595559b579de71734bed03b79a6a110476`. It contains documents and Python declarations. No importable implementation, dependency lock or runnable verification command exists yet. The first implementation milestone must establish those commands.

The remote is `https://github.com/qvost/emend.git`, with `main` as its default branch. The repository is public. Generated weights, environments, caches and experiment artifacts remain outside source commits under the existing ignore rules.

The research milestone contains inspected primary sources, compatibility findings and implementation plans. It establishes no CUDA, model quality or performance result. The backend report requires an inventoried packed-weight conversion and bounded numerical checks before accepting model loading. The source worker has reported passing focused checks; integration verification remains pending.

## Findings considered and rejected

- A public serving API, UI and backend registry remain outside the accepted first research scope.
- Multiple edits alone do not establish originality. The comparison must test interaction-aware repair against simpler repairs and tuned replay.
- The historical low-disk warning is stale. Resource checks must use observations from the current execution host.
