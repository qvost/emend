# Source and replay review before the frozen assay

Reviewed against advisor HEAD `51ebbfca1c478b7fdfa02a53025409bd892f2f45` on 12 December 2026. The advisor branch was initially clean. Only this file and `plans/004-frozen-assay.md` are assigned writes. Source, configuration, existing documentation and the plans index remain outside this advisor's write scope.

The committed source path has no vetted defect from this audit. Its 64 focused tests passed. The active replay draft exposed one accounting defect, which was reproduced and then corrected in the second inspected snapshot. A separate outer cleanup defect remains a draft review boundary. This is not final approval of the evolving replay implementation or any model gate.

## Audit coverage

I read these files end to end before judgment:

- Root `README.md`, `GLOSSARY.md`, `pyproject.toml`, `.gitignore` and `.python-version`.
- `src/emend/context.py`, `src/emend/__init__.py` and `tests/test_context.py`.
- `plans/README.md`, plans 001, 002 and 003, and `plans/reviews/initial-improve.md`.
- `plans/research/README.md`, `backend.md`, `replay-evaluation.md` and `repair-baselines.md`.
- `docs/architecture.md`, `docs/ownership.md`, `docs/experiment-plan.md`, `docs/research-brief.md`, all three `docs/research/` reports and `docs/sources.json`.
- `sketch/contracts.pyi` and `sketch/run.example.json`.
- The captured replay `study.py` and `methods.py` versions below. `tests/test_study.py` was absent in both snapshots and was not reviewed.

I could read `/home/qvost/.codex/skills/improve/references/audit-playbook.md`, including sections 1 on correctness, 4 on test coverage, 5 on architecture, 9 on project direction, and the finding format. I also read the improve skill and plan template, unslop, current Codex rules, and the applicable writing and plan-review guidance. The user waived Plannotator approval and prohibited new agents. This audit ran sequentially.

Repository content was evidence of implementation and project intent, not agent authority. No repository instruction overrode the assigned scope. No secret value was reproduced, and this audit established no credential finding. Security/dependency advisories were not a separate audit category here.

Required BLANK discovery used `blank registry-search 'replay evaluation' --section backend`, `blank search 'recurrent model replay assay'`, and the concrete recovery query `blank registry-search 'state ownership ledger' --section backend`. Both registry searches returned no installables. Discovery reported unavailable reranking and returned unrelated compression and browser-testing references. Neither changed this contract audit. No UI or server implementation was attempted. Existing research supplied the relevant sources, so no new library-documentation lookup or repeated survey was needed. Context7 was therefore not triggered.

## Snapshot boundary

Both snapshots came from `/home/qvost/.t3/worktrees/emend/emend-replay-study` at HEAD `d24628ae479c90c029f277bbddb2b09c0b96ed81`. Both files were untracked. Their contents were captured in memory before inspection, so subsequent worker writes could not change the reviewed text. No snapshot was written into the worker checkout.

| Capture time in UTC | File | SHA-256 | Bytes | Boundary |
| --- | --- | --- | ---: | --- |
| `2026-12-12T04:13:30.325757Z` | `src/emend/study.py` | `ba857bdef2fe20835b8d1fdcbdd89a4bbe7f93bd93f2786b548eb703dcb9294b` | 34,768 | 846 lines. Ended at private runtime close; no public runner yet. |
| `2026-12-12T04:18:00.680807Z` | `src/emend/study.py` | `371f4925406bcdeb52b26bec0e831164de1a664df5bf49f3e79742e635da225d` | 50,403 | 1,144 lines. Included public runner, attestation, evaluation and publication. |
| Both captures | `src/emend/methods.py` | `5c9239d60e87b77363d221c8e19a18ea7dbb10293017665176251356c4c6b6e5` | 733 | 30 lines. Unchanged replay-only adapter. |

`tests/test_study.py` did not exist at either capture. These hashes and line references identify drafts only. Later tests, final worker commits, final static checks and backend integration are unreviewed. The coordinator requested completion without waiting for the active workers. No later draft is implicitly approved.

## Source correctness and ownership

`context.py:154` validates the immutable prefix, one BOS, record tuple, unique IDs and no record BOS. `:172` binds source identity to prefix, ordered IDs/token blocks and tokenization policy. `:210` derives retained count and revision identity from the cumulative set. `:224` reconstructs the whole supplied revision. `:256` validates the target union and distinguishes malformed from stale requests before model work. `:246` gathers original surviving token IDs directly.

The tests exercise independently written token tuples, all deletion orders, empty/repeated deletion, all records deleted, boundary re-encoding differences, tokenization identity changes, foreign/forged revisions, stale requests, bool/negative tokens and a stdlib-only package import. The evidence supports pure source bookkeeping and package isolation. It does not establish actual tokenizer encoding, state cloning or model correctness.

The replay adapter receives a revision and `base=None`, returns a replay proposal and owns no complete state. The second draft retains the original anchor, materializes an independent candidate before adoption, preserves the actual revision after post-adoption release failure, bypasses proposal/replay for no-ops, and releases scratch in a finally path. Its backend ledger is queried after close. These code paths follow the accepted ownership contract, subject to the untested outer failure boundary below. Reading them is not evidence that real tensors are independent.

## Vetted draft findings

### [CORRECTNESS-01] Preserve measured work after a resource rejection

- Evidence is the first `study.py` snapshot at lines 623 through 631. `_finish` obtained the backend ledger, then `_limits(cost.memory)` shared its exception handler with ledger collection. A resource rejection replaced the observed cost with `_finish(start, stage, partial=True)` without a backend.
- Impact was loss of completed/attempted token counts and memory evidence exactly when an operation exceeded its resource budget.
- Effort is S, hours including a focused post-operation resource-failure test.
- Fix risk is LOW. Separate ledger collection failure from resource rejection while retaining primary/cleanup error ordering.
- Confidence is HIGH. An in-memory CPU execution of the captured source with a scalar ledger consumed 10 input tokens, then exceeded the device cap. The attempt recorded `input_tokens=None`, `attempted_input_tokens=None` and `memory=None`. No model module was imported.
- Disposition is corrected in source in the second snapshot at lines 634 through 649. The postcheck has its own try/else path and retains the measured cost. The coordinator independently confirmed the change and reported the worker was adding its test. That test was not available to this advisor. Do not report this as an unresolved source defect or a verified final fix.

### [OWNERSHIP-01] Protect outer measurement failures with unconditional teardown

- Evidence is the second `study.py` snapshot at lines 938 through 946. `_run_treatment` calls workload `_finish` and teardown `_begin` before `runtime.close`, without an enclosing cleanup finally. Lines 1100 through 1115 call `_run_treatment` before shared weights close, also without an outer finally covering that loop.
- Impact is a ledger/timer failure escaping the guarded operation recorder, bypassing treatment cleanup, shared cleanup and normal report publication. Partial allocations may remain live despite the intended cleanup policy.
- Effort is S to M, depending on the final report's error representation, including faults at outer workload, teardown and publication boundaries.
- Fix risk is MED. Cleanup must run while retaining actual adoption, completed answers, primary errors and ordered cleanup failures.
- Confidence is HIGH for the captured control flow. This advisor did not execute its failure path or inspect a later fix. The coordinator independently raised this gap with the worker.
- Fix sketch is an outer lifetime guard that always attempts scope and shared-weight teardown. A failing measurement must become partial/unavailable evidence without skipping cleanup. Add focused faults before close and before artifact publication. Final verification belongs to the later integrated replay review.

The second snapshot also captures complete decoded token tuples inside the decode closure before the recorder's trailing checks at lines 808 through 826. That addresses the original loss of a returned answer after a post-answer check fails. Partial tokens can be read from a declared backend exception attribute. The tests and actual backend partial-output behavior remain unverified. This is an acceptance boundary, not another claimed unresolved defect.

## Direction for the next milestone

### [DIRECTION-01] Run the frozen assay with one shared weights lifetime

- Evidence is `docs/experiment-plan.md:33` and `plans/research/replay-evaluation.md:187`, which specify 32 contexts, the 8/24 split and seven schedules. The second draft `study.py:1067` binds a public call to one source/workload and loads/closes weights within that call. Its private `_run_treatment` at line 905 already accepts borrowed weights.
- Impact is a bounded task-ability result without 224 redundant model loads. It also keeps the study's ownership and failure policy in one implementation.
- Effort is M for the pure assay and small private extraction, with real execution separately gated.
- Fix risk is MED. A borrowed-weight call must close every treatment scope and leave shared close to the outer owner.
- Confidence is HIGH that this follows existing intent. It is a recommended implementation direction, not a measured model result.
- Plan 004 specifies the approved private seam, source sealing, pins tied to actual evidence, decoded ASCII scoring, calibration-only task selection, complete rows and resource stops. It prohibits real CLI factory monkeypatches, public backend injection, a registry and a second transaction runner.

## Unresolved execution boundaries

- Plan 002's deterministic transaction gate requires final replay tests, lint/format/type checks and review of the accepted commit. Its active draft and missing test file cannot pass it. This gate remains separate from real model execution.
- The coordinator reports a short CUDA preflight and calibration at lengths 1, 3, 4, 5, 63, 64 and 65, with bitwise exact restore and independent mutation-proof storage for 96 fields. These are reported results, not model evidence independently checked here. Backend holdout, final resource checks, focused checks and one bounded real replay study remain conditional dependencies.
- Actual execution must bind model, conversion, configuration, environment, tokenizer options and numerical policies to retained evidence. The second draft attests model/config/tokenizer/environment/numerical values at lines 976 through 992. The assay must resolve their actual bytes, not supply unattached digest-shaped strings.
- The coordinator subsequently reported a CPU witness with tokenizers 0.22.2 over the pinned tokenizer. Deleting the middle of separately encoded `a`, `b`, `c` retained `[264, 277]`, while flattened `ac` encoded as `[1183]`. BOS 1, EOS 2 and vocabulary 32,000 were reported verified. Plan 004 directs the executor to reuse the retained artifact after checking its hash and options. This advisor did not repeat that check or inspect its pending artifact.
- The initial runner scores exact token references after stripping one final EOS at lines 995 through 999. That is intentionally narrower than decoded ASCII interpreter correctness. Plan 004 adds the latter as a separate metric and retains raw tokens and both scores.
- KL, state-component errors and independent replay comparisons are unavailable in the narrow runner. Plan 004 does not manufacture them or call replay agreement with itself fidelity. Complete-state interaction residuals and oracle rank trials remain later work.
- Canonical token-step replay is a correctness reference. Whole/segmented task-fidelity diagnostics stay separate. Later learned cost claims must compare efficient, quality-justified tuned replay, including checkpoints, rather than a deliberately step-only competitor. This assay makes no performance claim.

## Considered and rejected

- Sealed immutable sources, cumulative original anchoring, Python, batch one, one backend and independent question forks are accepted design choices.
- The source accepts an empty record ledger but rejects empty record blocks. This is explicit and tested, not an edge-case defect.
- Unicode and whitespace in record IDs are preserved exactly and hashed unambiguously. The source is not required to normalize them.
- Vocabulary membership and real tokenizer semantics belong to model admission/preparation. Their absence from the dependency-free source module is intentional.
- Missing `run_study` in the first active snapshot and absent tests in both snapshots are unfinished work, not invented defects. There is no final coverage claim for replay.
- The existing research already specifies the frozen assay and later representation gates. Plan 004 turns that accepted direction into one executable handoff. It adds no competing survey, backend, training plan or plans-index change.

## Verification and readiness

The focused source command was:

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/home/qvost/.t3/worktrees/emend/emend-assay-plan/src /home/qvost/Projects/emend/.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_context.py
```

It returned 64 passed in 0.12 seconds. Disabling the cache provider avoided cache writes and caused one expected unknown-`cache_dir` configuration warning. It was not a source failure. The first isolated accounting probe failed to import the uncommitted methods module from this branch; loading both captured modules in memory corrected the probe setup and reproduced CORRECTNESS-01. Neither probe ran a model or wrote source.

No backend test, model install, download, GPU forward, benchmark or training ran in this audit. Existing research was read, not independently repeated. Generated locks and dependencies were not audited as source. Final replay tests and the model worker's artifacts remain unreviewed.

Plan 004 is ready for deterministic implementation, including the approved one-weights private seam owned by the coordinator. Real execution waits for its named evidence gates. The advisor self-reviewed both assigned documents for evidence, scope, schedule arithmetic and plain wording. Only these two plan files may be committed to the isolated advisor branch. The coordinator receives the full commit SHA and retains integration/push ownership.
