# Plan 004: Measure the frozen model before learning

Planned at `51ebbfca1c478b7fdfa02a53025409bd892f2f45` on 12 December 2026. Priority P1. Effort M for deterministic preparation, scoring and orchestration. Risk MED because split isolation, shared weights and treatment cleanup must agree. Real execution is conditional on plans 002 and 003. A failed task gate is a retained result.

The executor can implement the pure assay while replay checks finish. Only the backend worker may install model dependencies, download weights or run model forwards. The coordinator integrates exports and the private study change, reviews commits and pushes. No Plannotator approval is required. This plan adds the assay milestone without replacing plans 001, 002 or 003. The coordinator maintains `plans/README.md`.

## Outcome

Prepare 32 sealed contexts, run seven independent schedules per context through the existing replay transaction path, and score the frozen model against a record interpreter. Use eight calibration contexts to decide whether to continue before opening the 24 evaluation contexts. Retain every scheduled event, raw answer, failure, skip and cost. The assay establishes task usability for this checkpoint and protocol. It establishes no learned repair, speedup or originality result.

Use one actual frozen weights object across all 224 schedules of a complete assay attempt. Every schedule has fresh treatment storage. Do not call the current public `run_study` 224 times, reload the model per context, or monkeypatch its global factory in the real CLI.

## Current state and dependencies

`src/emend/context.py:191` implements sealing. Its checked deletion path is:

```python
def delete(self, prior: Revision, records: frozenset[RecordId]) -> DeletionRequest:
    self._check_revision(prior)
    self._check_known_ids(records)
    deleted = prior.deleted | records
    target = prior if deleted == prior.deleted else self._revision(deleted)
    return DeletionRequest(prior, target, records)
```

`src/emend/context.py:246` resolves the immutable prefix followed by surviving original token blocks. It never retokenizes text. `validate_request` at line 256 checks the supplied target and actual prior again. Reuse these operations. Frozen dataclasses, slots, typed IDs, integer tuples and explicit `ValueError` subclasses are the core conventions. `tests/test_context.py:57` and `:129` demonstrate independent expected token tuples and the boundary counterexample. All 64 source tests passed in this advisor's focused CPU check.

The replay dependency was read as an uncommitted snapshot at `2026-12-12T04:18:00.680807Z` in `/home/qvost/.t3/worktrees/emend/emend-replay-study`, HEAD `d24628ae479c90c029f277bbddb2b09c0b96ed81`. Its `study.py` SHA-256 was `371f4925406bcdeb52b26bec0e831164de1a664df5bf49f3e79742e635da225d`. These are draft observations, not an accepted implementation. At that snapshot:

```python
# study.py:905, private and already accepts borrowed weights
def _run_treatment(identity: str, method: FullReplay, source: SealedSource,
                   workload: Workload, plan: StudyPlan,
                   weights: _Weights) -> tuple[_TreatmentResult, bool]: ...

# study.py:1067, public and owns one source-bound call
def run_study(*, source: SealedSource, workload: Workload, plan: StudyPlan,
              methods: tuple[FullReplay, ...]) -> StudyReport: ...
```

The public call loads and closes weights. The private treatment path owns setup, edits, scratch answers and teardown. Its initial score is exact reference-token matching after removing one final EOS. It does not decode ASCII answers. KL, component state comparison and independent replay comparison are explicitly unavailable. Preserve those limits and add task scoring in the assay.

The agreed backend is `FrozenModel.load(Path)`. Weights expose `scope()`, `frozen_eval`, `eos_id`, `provenance`, `synchronize()` and `close()`. Each `StateBackend` exposes replay, complete validation with `retained_tokens`, deep fork, `answer(scratch, Query) -> TokenIds`, release, close and a scalar ledger readable after close. The ledger includes attempted/completed token counts, live/peak owned bytes, shared weights and CUDA allocated/reserved values and peaks with their measurement windows. Do not introduce a public backend argument or registry.

The pinned model is `linear-moe-hub/Gated-Deltanet-340M@c83bdada453cde56932f37be71338df22ca29b7d`, with FLA `fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5`. Require inventoried packed gate/up conversion, explicit disposition of the 24 unused legacy D tensors, strict destination loading and the backend's numerical evidence. Source-key coverage alone is insufficient.

The coordinator reports a successful short CUDA preflight and resource-gated calibration at lengths 1, 3, 4, 5, 63, 64 and 65. Restore was reported bitwise exact, with all 96 persistent tensor fields independent and mutation-proof. This advisor did not run or independently inspect those model artifacts. Holdout checks, final resource evidence, focused backend checks and real study integration remain execution dependencies. Canonical replay and answers now use fixed token steps. Whole and segmented execution remain explicit diagnostics.

## Scope and ownership

The assay executor owns only:

- `src/emend/assay.py`, for fixture preparation, interpreter, manifests, task scores, calibration decision and private assay orchestration.
- `examples/frozen_assay.py`, a small prepare/run/inspect CLI using the assay module.
- `tests/test_assay.py`, focused CPU checks with local scalar doubles and a toy tokenizer.

The coordinator owns the small extraction in `src/emend/study.py` and its lifetime checks in `tests/test_study.py`. The coordinator also owns `src/emend/__init__.py` exports and the plans index. Agree the private function signature before those edits. The assay worker must not edit them concurrently. If the seam is not integrated, finish and verify the pure preparation/scoring milestone and report the exact integration dependency.

Do not change context semantics, backend kernels/loading, configuration, lockfiles, existing research documents or unrelated examples. Do not implement descriptors, state injection, interaction residuals, KL, rank trials, learned methods, checkpoint tuning or training here. Those follow usable task evidence. Generated fixtures and results belong under ignored `artifacts/`, never in source commits.

## Drift and local commands

Run before implementation:

```sh
git rev-parse HEAD
git status --short
git diff --stat 51ebbfca1c478b7fdfa02a53025409bd892f2f45..HEAD -- src/emend/assay.py examples/frozen_assay.py tests/test_assay.py
git diff --stat 51ebbfca1c478b7fdfa02a53025409bd892f2f45..HEAD -- src/emend/context.py src/emend/study.py src/emend/methods.py src/emend/backend.py pyproject.toml uv.lock
```

The first file set was absent at planning. Stop on a competing assay implementation. Source and backend additions from plans 002/003 are expected dependencies. Read their accepted versions fully, compare the contracts above, and record their integrated SHAs. Stop on a semantic conflict or missing seam rather than copying a second study runner. Preserve pre-existing changes.

The source project uses Python 3.11, uv, pytest, Ruff and strict mypy. These established commands apply to the new files after they exist:

```sh
uv run --locked --no-sync pytest -q tests/test_context.py tests/test_assay.py
uv run --locked --no-sync ruff check src/emend/assay.py examples/frozen_assay.py tests/test_assay.py
uv run --locked --no-sync ruff format --check src/emend/assay.py examples/frozen_assay.py tests/test_assay.py
uv run --locked --no-sync mypy src/emend/assay.py examples/frozen_assay.py
git diff --check
git diff --name-only
```

Require exit zero, all selected tests passing, no lint/format/type/whitespace errors and only assigned files in the executor's diff. These are future assay checks, not results of this plan. Reuse the existing locked environment. Missing tools are a dependency report, not permission for ad hoc installs. The coordinator separately checks the study seam with its existing focused commands.

## Seal the task before model execution

Use schema `emend-frozen-assay-v1`. Generate four groups of eight base contexts. In each group, local indices 0 and 1 are calibration, and 2 through 7 are evaluation. Freeze this assignment before creating edits or questions. All variants of a base context stay in its split. Use split-specific nonce namespaces, seeded generation and content hashes. Reject duplicate semantic contexts and reused nonce keys, values or record IDs across splits. Record seed, generator version and every resolved fixture.

Use these groups:

| Group | Required record structure | Two questions |
| --- | --- | --- |
| Shared-key overwrites | An old value, overwrite A, then overwrite B for one key, with unrelated records between writes. | The overwritten key and an unaffected key. |
| Distinct-key controls | Separate old values for two keys. A and B are their respective newest writes. | The two separate keys. |
| Delayed repeated keys | The shared-key structure, with A and B separated by at least three unrelated records and a later unrelated suffix. | The repeated key and an unaffected key. |
| Retained restatements | The shared-key structure plus a later retained record that restates B's value. | The restated key and an unaffected key. |

Both questions must have a surviving answer in all four logical deletion sets. A and B are distinct, stable record IDs. Choose distinct values for actual overwrites. The restatement repeats its value intentionally. Deleting A and B there must retain the later repeated value. Never call that deletion failure. An independent interpreter walks retained structured records in order and overwrites a key's current value. It reads fixture fields and deletion IDs, not model output or the production retained-token gather helper.

Use 8 to 16 records. A concrete record-count sequence for each group's local indices is `(8, 16, 10, 12, 14, 16, 8, 12)`. Allocate the semantic records first, then unrelated-key filler records. Use deterministic neutral note text inside record blocks to reach 512 to 1,792 total source tokens, including BOS and prefix. Calibration must include both a short and long context. Freeze the padding recipe, resulting text and token lengths before any answers. Do not truncate encoded blocks or add answer-bearing filler. If the range cannot be met within 16 records, stop fixture preparation and report it.

Use lowercase ASCII nonce keys and values, generated from pinned consonant/vowel alphabets. Randomize their assignments within each topology. Opaque record IDs are provenance, not answer hints. Keep all targets as single unambiguous strings. Do not select contexts by whether the model answers correctly.

The primary readable format is:

```text
Read the records in order. For a key, the last retained record gives its value.
Answer later questions with the value only.
Records:
r0: dax = amber
r1: mip = ivory
r2: dax = cobalt
r3: por = silver
r4: dax = jade
r5: kip = coral
r6: mip = violet
r7: tez = bronze

Question: What is the current value of dax?
Answer:
```

This hand-authored example has A=`r2`, B=`r4`. Expected `dax` values are `jade`, `jade`, `cobalt`, `amber` for empty, A, B and union. `mip` stays `violet`. Use these literals in interpreter tests. Generated nonce fixtures use the same grammar, with each record owning its note text and trailing newline. The question is a separate branch input.

Load the backend-verified serialized tokenizer locally. Encode the immutable prefix and each complete record block separately with automatic special tokens disabled. Add the one declared BOS to the prefix, then seal those tuples using `piecewise-record-blocks-v1`. Store text, exact IDs, record order and original intervals. Query and reference-answer IDs are encoded once without BOS or EOS and retained. Check vocabulary bounds, one source BOS, no inserted query BOS, explicit separator ownership and all source/query limits before loading weights.

Replay must consume the sealed IDs forever. It must not join retained strings and encode again. Save a real-tokenizer boundary witness with original blocks, retained IDs and different flattened-text re-encoding IDs. The toy boundary test establishes bookkeeping only. If the real witness is absent, mark it unresolved and block model acceptance rather than claim tokenizer verification.

The coordinator reports a CPU witness using tokenizers 0.22.2 and tokenizer SHA-256 `a2699839c243202a04a90537576fc719283f638e90fe80feb469888275289575`. Blocks `a`, `b`, `c` encoded as `[264]`, `[287]`, `[277]`. Deleting the middle block retained `[264, 277]`, while flattened `ac` encoded as `[1183]`. A record-format witness was also reported. Reuse the retained smoke artifact after checking its hash, exact options and source blocks. This advisor did not independently execute it. BOS 1, EOS 2 and vocabulary 32,000 were reported verified in that CPU check.

Each query is nonempty and at most 128 tokens. Set `max_new_tokens=128`. Enforce `retained_source_tokens + query_tokens + 128 <= 2048` for every branch. The two questions never accumulate in the retained state. Pin batch one, greedy full-vocabulary decoding, no padding/sampling/beams, and first EOS or generation bound. Preserve the backend's actual EOS ID.

## Resolve execution pins to evidence

An arbitrary valid 64-character digest is not execution evidence. Prepare an artifact index whose entries contain relative path, byte count, SHA-256 and role. Every pin must resolve to retained bytes. Retain and validate:

- Original checkpoint/config hashes, source revision, conversion policy/code hash, source/destination tensor inventory and license records.
- Tokenizer file hashes, actual wrapper/backend choice, exact encode/decode options, special-token IDs and boundary-witness results. Hash the canonical options bytes into `TokenizationPin.options`.
- The actual environment record used by the accepted study attestation, its canonical encoding and digest. Include the dependency lock and exact Python, Torch, Triton, FLA, Transformers, tokenizers, safetensors, CUDA runtime/driver and device identity. Match the live process instead of merely hashing a desired package list.
- Canonical token-step numerical policy, dtypes, dispatch and relevant kernel settings. Link the backend calibration and independent holdout results and frozen tolerances. Unsupported KL/state scores remain unavailable, even if calibration has separate field comparisons.
- Generator, split, interpreter, decoding, scoring, resource and failure policy contents, with their digests.

Use the accepted study's canonical serializer and attestation definition for its execution fields. Do not hash the same data using a second incompatible encoding. Check every referenced file before model work and attest actual weights/environment before opening scopes. A stale config, changed tokenizer option, altered environment or numerical mismatch fails admission. Do not serialize credentials, environment variable contents or arbitrary exception messages.

## Run all schedules with one weights owner

`Q` below means the same two query definitions, each on a fresh complete fork. Build each request using the actual prior revision. Alternative orders have separate treatment scopes.

| Schedule | Events after its own factual read |
| --- | --- |
| No deletion | Q at base |
| Single A | Delete A, Q |
| Single B | Delete B, Q |
| Union | Delete A and B together, Q |
| A then B | Delete A, Q, Delete B, Q |
| B then A | Delete B, Q, Delete A, Q |
| Repeated deletion | Delete A, Q, Delete A again, Q |

Per context this is seven scopes, 20 questions and nine deletion events. Across 32 contexts it is 224 scopes, 640 questions, 288 deletion events and 928 event rows. Of the deletions, 32 are repeated no-ops. A complete run therefore has 480 replay operations, comprising 224 factual reads and 256 non-no-op target replays. These are expected counts, not measured results.

Execute calibration first, with 56 scopes, 160 questions and 72 deletion events. Publish its decision before any evaluation forward. Only a calibration pass permits the remaining 168 scopes, 480 questions and 216 deletion events. Preserve skipped rows for unopened evaluation schedules after a calibration stop, without calling them attempted model runs.

The coordinator extracts a private `_run_study_with_weights` operation in `study.py`, or an equivalently small named internal operation. It takes the existing source/workload/plan/methods values and borrowed `_Weights`. It reuses admission, `_run_treatment`, scoring and publication. It always closes treatment scopes and never closes borrowed weights. The public `run_study` retains its signature and owns load/attest/close around that shared operation. Avoid copying its protocol into `assay.py`.

The real assay entry point loads once through `FrozenModel.load(Path)`, attests once against the resolved execution evidence, and passes the same object to each private study call. Its outer `try/finally` closes shared weights once after all scope cleanup, including on calibration failure, event failure, interruption, scoring error or publication error. A scope's close cannot invalidate weights used by the next scope. Shared startup and shared teardown appear once in the assay report. Per-schedule reports reference those parent records and never claim separate loads. Report one inclusive shared-weight residency category, without adding it to an already inclusive peak.

Test this private seam with 224 small scalar schedules. Require one load, one close, identical weights identity, independent mutable scopes, scope closure before the next starts and no live owned bytes after each close. Check load/attestation failure and failures at outer timing/ledger/publication boundaries. All cleanup must run even if `_begin`, `_finish` or artifact serialization raises. Preserve primary and ordered cleanup errors. A test may replace the private factory; the real CLI must use the actual constructor.

## Preserve both answer metrics

Keep the replay runner's `exact-token-ids-terminal-eos-v1` result under a name such as `reference_token_match`. It compares IDs to the stored interpreter-answer encoding after stripping at most one final EOS. It is not decoded task correctness or independent replay fidelity.

Add `decoded-ascii-exact-v1` task scoring after each scope closes. Remove at most one terminal EOS ID from the raw generated tuple, decode using the pinned tokenizer with special-token skipping disabled, and strip only leading/trailing ASCII whitespace with `strip(" \t\r\n\v\f")`. Compare the result exactly with the interpreter's ASCII string. Do not lowercase, normalize Unicode, remove punctuation, extract a value from prose or discard other special tokens. Save raw IDs including EOS, raw decoded text, normalized text, target string, both scores, stop reason and decoder-policy hash. Different token encodings may have the same normalized task answer. Preserve that difference.

Partial output remains partial and cannot pass an answer gate. If the backend exposes partial IDs on an error, retain them without treating them as a complete answer. Retain a complete returned tuple even when a subsequent resource check, synchronization or scratch release fails. Its event and treatment still fail. Never infer operational success from a correct string.

Decoder/interpreter failure is evaluator-unscorable and invalidates the relevant aggregate. A wrong complete model answer is an ordinary incorrect answer. Do not conflate these. Report scheduled, attempted, complete-answer, failed, skipped, unscorable and correct counts, observed-answer accuracy and correct complete answers divided by all scheduled questions. Publish every row and all denominators. No replay-correct-only main table is allowed.

For task selection use only the canonical no-deletion, A, B and union schedules. Their two questions give eight unique `(source, revision, query)` pairs per context, 64 calibration pairs and 192 evaluation pairs. Do not increase accuracy by counting repeated easy questions or choosing the best alternate-order output. Compare transaction-order and repeat outputs separately against these canonical rows. Require identical logical union revision, cursor and greedy output under the fixed policy. No-op storage reuse needs operation/identity evidence from the treatment checks, not answer equality alone.

## Freeze the calibration decision before evaluation

The recommended rule is the inherited engineering continuation rule. Require all calibration schedules and teardown to complete, all scores to be available, and all source/ownership/repeat checks to pass. Then require at least 90 percent task correctness across the 64 unique pairs, at least 75 percent in each topology group, and at least 75 percent in the answer-changing slice. The slice contains pairs whose interpreter answer differs from the base answer for that query. It must be nonempty. For 64 pairs the aggregate threshold is at least 58 correct. Each group has 16 pairs and needs at least 12 correct. Always publish no-deletion and deletion scores separately.

Write `calibration-decision.json` with manifest hash, evidence hashes, all numerator/denominator counts, slice membership, thresholds, violations and `continue` or `stop`. Persist it before starting an evaluation scope. These thresholds are policy choices. They are not estimates of statistical power, literature results or a guarantee of downstream usefulness.

If only task quality fails, allow one predeclared simplification on calibration data. Version two removes the visible `record_id:` prefix from each record and uses the completion query `\nLatest {key} = `. Keep topology, splits, semantic records, nonce assignments, length limits, questions, budgets, scoring and thresholds. A shorter prefix states the same latest-retained-value rule. Create a new manifest and newly sealed sources. Keep the failed attempt and its costs. Do not run evaluation for the rejected version. No second simplification, model switch or filtering is allowed. Integrity, evaluator or resource failures require repair of that gate, not task simplification.

Once calibration passes, freeze the chosen task, policies and thresholds before evaluating the 24 contexts. Apply the same 90/75/75 rules to 192 unique evaluation pairs, at least 173 correct overall and 36 of 48 per group. Report the answer-changing denominator explicitly. An evaluation failure stops this task's progression. It does not authorize another prompt revision or selection of a favorable subset. Successful evaluation only makes a later representation-capacity plan eligible. It does not authorize learning before that plan's evidence passes.

The 24 evaluation contexts are exploratory. Report counts and context-level results. All edits and questions of a base context are dependent observations. Do not claim a powered two-percentage-point margin, a seed robustness result or precise tail latency.

## Bound resources and retain failures

Use serial batch-one streams with at most one treatment scope live. Each scope retains its original anchor and accepted state. Candidate construction can overlap original, prior and candidate. Querying can overlap original, accepted and scratch. Count those independent allocations and readouts/workspaces. Original/accepted aliases count once. No teacher states or descriptors are needed in this assay, and none enters an adapter.

Resolve positive host/device/artifact/time limits from the backend worker's current resource evidence before execution. Reserve at least 512 MiB of free device memory and 1 GiB of available host memory at admission. The device ceiling must also stay below 85 percent of physical VRAM. Persist actual byte limits and admission observations. If the minimum measured footprint cannot fit those bounds, stop and report the resource decision. A source-size estimate cannot establish fit.

The hard generated-artifact cap is 64 MiB per assay attempt, including child reports. Reserve space for a final failure index before execution. Use a 1,800-second elapsed deadline, checked at operation/schedule boundaries. A boundary check cannot preempt a hung kernel; report that limit honestly. Never recover by starting another GPU process or resetting the device.

Derive each schedule's conservative token requirement from its actual sealed lengths. Also maintain an assay-wide attempted/completed counter across scopes. With all sources at the maximum, `15 * 1792 + 20 * (128 + 128) = 32000` model-token allowance per context, or at most 1,024,000 per complete attempt. This includes factual reads, eight target replays and all question/decode allowances. The 2,048 limit is per branch, not the whole workload. Count emitted tokens separately from tokens actually fed back. Failed work remains charged. A second calibration version is a separate attempt with separate totals.

Keep startup, workload, teardown, scoring and publication windows distinct. Compilation on first use remains visible in its actual window. Record synchronized wall/CPU intervals and coverage. Unavailable GPU durations, isolated host peaks, KL and state errors are null with reasons. They are not zero. Preserve CUDA allocated/reserved baselines, absolute peaks, measurement/reset epochs and conservative overlap windows. Do not sum peaks or add weights twice. Do not call a current sample an isolated peak. Require the ledger after close to report zero treatment handles and bytes. Residual allocator reservations remain a separate value.

Preserve `abort-treatment-v1` and `no-fallback-v1`. Keep one row per scheduled event. Ordinary contained failures may proceed only as the accepted study policy allows after verified cleanup. Any OOM, synchronization/device failure, uncertain ownership or cleanup failure stops the whole assay. Emit explicit skipped/unattempted rows for the remainder, preserve partial costs, and attempt every safe cleanup. Never retry or silently substitute CPU/another model.

Canonical token steps are the correctness reference. Preserve whole and segmented task-fidelity measurements as separately labeled diagnostics with their own numerical-policy identity, raw outputs and comparison results. Do not mix their answers into the canonical task gate or widen tolerances after evaluation. This assay makes no performance claim. A later learned-cost comparison must use calibration-tuned efficient full/checkpoint replay under a justified quality and numerical policy. It must not obtain a speedup by forcing replay to use the slower correctness reference.

## Implementation steps and expected checks

| Step | Owned work | Verification and expected result |
| --- | --- | --- |
| 1 | Add immutable assay fixtures, independent interpreter, split assignment and schedule builder in `assay.py`. | `uv run --locked --no-sync pytest -q tests/test_assay.py -k 'fixture or interpreter or schedule'` passes. Literal example answers, all seven schedules, 224/640/288 counts and split isolation agree. |
| 2 | Add token sealing, artifact resolver and decoded ASCII scoring. Use a toy tokenizer in CPU tests. | `uv run --locked --no-sync pytest -q tests/test_assay.py -k 'token or pin or score'` passes. Retained original IDs, policy mismatches, special tokens, whitespace and unscorable rows behave as specified. |
| 3 | Coordinate the private borrowed-weights study seam. Add assay streaming, failure totals, decision publication and outer cleanup. | `uv run --locked --no-sync pytest -q tests/test_assay.py -k 'lifetime or failure or calibration or gate'` passes. One load/close across 224 scalar schedules; no evaluation call before persisted calibration pass; all outer faults retain cleanup evidence. Coordinator runs its study tests too. |
| 4 | Add CLI and bounded artifact inspection. | `uv run --locked --no-sync python examples/frozen_assay.py --help` exits zero without importing Torch or loading weights. `uv run --locked --no-sync pytest -q tests/test_assay.py -k 'artifact or cli'` passes, including refusal to overwrite and size/hash checks. |
| 5 | Run all focused checks above and inspect the diff. | Every command exits zero. Changed files match ownership. Report deterministic implementation as complete separately from model gates. |

Tests must also cover missing canonical answers, duplicated query definitions, altered evidence bytes behind a pin, an insufficient aggregate token cap, all-record delimiter ownership, stale/forged revisions, decoded non-ASCII/prose/punctuation failures, two token encodings with the same normalized ASCII answer, complete output followed by a resource failure, failed shared close and failed publication after an earlier operational error. A calibration fixture must show 57/64 stops, 58/64 alone cannot bypass a failing group/slice, and a failed evaluator cannot become an incorrect model answer. Repeated/order rows cannot inflate unique-pair accuracy. Use scalar fixtures to prove control flow, not model quality.

## Proposed CLI and later backend execution

Implement these commands as the CLI contract. They do not exist at the planning baseline. The backend worker supplies real local paths for the snapshot and resolved evidence. Do not invent a cache path or describe these commands as executed.

```sh
uv run --locked --no-sync python examples/frozen_assay.py prepare --snapshot "$EMEND_MODEL_SNAPSHOT" --evidence "$EMEND_EXECUTION_EVIDENCE" --output artifacts/frozen-assay-v1
uv run --locked --no-sync python examples/frozen_assay.py inspect --manifest artifacts/frozen-assay-v1/manifest.json
uv run --locked --no-sync python examples/frozen_assay.py run --manifest artifacts/frozen-assay-v1/manifest.json --output artifacts/frozen-assay-v1/run-001
uv run --locked --no-sync python examples/frozen_assay.py inspect --report artifacts/frozen-assay-v1/run-001/index.json
```

Preparation reads the local tokenizer and evidence only. It performs no model load or forward. Inspection performs no model operations. A valid prepared manifest reports exactly 32 contexts, an 8/24 split, four balanced groups, seven schedules per context, all length checks, complete reference coverage and verified artifact hashes. It refuses unresolved execution evidence for real execution.

`run` owns one model lifetime, runs calibration, writes its decision, and conditionally continues to evaluation in the same process with the same weights object. Do not implement separate real per-split commands that implicitly require 224 or even one-per-context model loads. Allow a preparation option for the one defined task simplification, with a new output directory and manifest version. Preserve the first run unchanged.

Use exit zero only for complete valid assay evidence with passed task gates. Use a distinct documented nonzero exit for a valid negative task result, and another for operational/evidence failure. Both publish bounded reports when storage remains usable. A publication error carries the in-memory partial report and primary error. `inspect` checks counts, hashes, pin resolution, gate order and decision arithmetic without claiming device correctness.

The backend worker runs these commands only after strict loading, continuation holdout, tokenizer witness, resource checks, deterministic study tests and one bounded real replay study pass. Record the actual invocation, environment and output paths. The advisor and assay implementation worker must not run them now.

## Done criteria and stop conditions

Deterministic implementation is done when the focused commands pass, the CLI imports without model dependencies, one-weights lifetime and outer cleanup checks pass, and no unowned file changed. The plan is ready for that implementation now. Missing model evidence does not block the pure milestone.

Real assay acceptance additionally requires all prerequisite evidence, resolved pins, the real-tokenizer witness, successful 224-scope execution, 928 event rows, independent scratch storage, complete teardown and both frozen task gates. A truthful negative or blocked report completes an attempted experiment without claiming its acceptance gate passed. A short preflight alone cannot satisfy assay acceptance.

Stop the affected milestone on a competing implementation, contract drift, an unowned edit requirement or a focused verification failure that remains after one bounded correction. Stop real execution on unresolved evidence, incompatible numerical policy, failed holdout, unsafe device/cleanup behavior, resource exhaustion, missing raw/failure rows or inability to enforce limits. Stop task expansion after failed calibration simplification or failed evaluation. Preserve exact commands and partial artifacts. Do not start learning to compensate for weak task performance.

Commit only the assigned implementation after focused review, using a coherent message such as `Add frozen-model assay preparation and scoring`. No worker push or PR. Give the coordinator the full SHA, checks, remaining seams and model-gate status. Future prompt, tokenizer, split, execution or scoring changes create a new manifest. Preserve earlier negative results and efficient-replay diagnostics for later comparisons.
