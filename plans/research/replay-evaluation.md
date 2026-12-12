# Replay study and frozen-model assay contracts

Prepared 2026-12-12. Research only. The first replay study needs canonical original-token revisions and an event report that preserves acceptance, failure, costs, and teardown separately. The later 32-context assay should establish replay correctness and frozen-model task ability before any learned-repair claim.

## Evidence and limits

I read `README.md`, `docs/architecture.md`, `docs/ownership.md`, `docs/experiment-plan.md`, `docs/research/evaluation.md`, `docs/research/model-backend.md`, `docs/research/prior-art.md`, `docs/research-brief.md`, `docs/sources.json`, `sketch/run.example.json`, and `sketch/contracts.pyi`. Repository HEAD at inspection was `dd6482595559b579de71734bed03b79a6a110476`. These files describe proposed behavior. They are not executed model evidence.

The substantive investigation used ten bounded actions. They were BLANK backend registry search, BLANK discovery, repository contract inspection, Context7 library resolution, Context7 documentation retrieval, a failed primary-source web access attempt, three direct primary-file reads, and one concrete BLANK backend search retry. Both registry searches returned no matching installable. Discovery reported unavailable reranking and returned no relevant recurrent-state backend. No registry item informed the recommendation. The web tool returned HTTP 400. Direct primary-source retrieval succeeded. No further search recovery was attempted.

Context7 resolved `/pytorch/pytorch` and returned the CUDA timing and allocator documentation before the direct PyTorch reads. The following are direct source inspections, with retrieved byte counts and SHA-256 values. No source code was imported or executed.

| Primary source | Inspected fact | Retrieval evidence |
| --- | --- | --- |
| [FLA cache source, pinned revision](https://github.com/fla-org/flash-linear-attention/blob/fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5/fla/models/cache_utils.py) | `FLALayer.update` increments its own token counter. Legacy conversion retains tensors, and recurrent cache cropping cannot undo a continuation. | 18,841 bytes. SHA-256 `1b1ddb125b419876aca70f22fb3332cf68df34c414cb40d1e9239898c07d739d`. This matches the repository source inventory. |
| [PyTorch CUDA notes](https://github.com/pytorch/pytorch/blob/main/docs/source/notes/cuda.md) | The asynchronous execution and memory management sections require synchronization for timing and distinguish tensor allocations from allocator reservations. | 98,080 bytes. SHA-256 `9438b0e660b102ba56108d49b0a446b5743c30f1881aed56437a92137c091747`. Only those relevant sections were inspected. |
| [PyTorch CUDA memory implementation](https://github.com/pytorch/pytorch/blob/main/torch/cuda/memory.py) | Inspected `reset_peak_memory_stats`, `memory_allocated`, `max_memory_allocated`, `memory_reserved`, `max_memory_reserved`, and `empty_cache`, including their docstrings and bodies. | 88,709 bytes. SHA-256 `2c96f2ffa481f75cf2e30834c39baa3585a529e6f8e95374982a2b4f330215ba`. Other functions were not audited. |

Decisive FLA excerpts are `layer.state = dict(state)` and `layer._seen_tokens = int(seen_tokens)`. The dictionary copy does not clone its tensor values. The cache also explicitly rejects recurrent rollback. These facts support deep query copies with explicit per-layer metadata. They do not prove the proposed backend implements those copies.

The PyTorch CUDA note states that "time measurements without synchronizations are not accurate". The memory implementation describes `max_memory_allocated` as the maximum memory occupied by tensors. The latter statistic covers allocations observed by that allocator. It is not total process GPU occupancy or a measurement of storage release to the operating system.

The PyTorch links use `main`, which is mutable. The hashes identify this inspection, not the eventual environment. Pin the runtime PyTorch version and retain its matching measurement definitions before execution. No weights were downloaded, no CUDA environment was installed, and no model, numerical, timing, memory, or task result was measured here.

## Source and revision contract

Keep the accepted module ownership. `context.py` seals original IDs and computes canonical cumulative revisions. `backend.py` implements the one pinned FLA backend. One private treatment runtime in `study.py` owns complete state, acceptance, query copies, evaluator isolation, accounting, and teardown. Adapters propose values or replay. Every later learned proposal uses the original state and full cumulative deletion set.

The coordinator selected one shared immutable weight object and independent treatment backend scopes. The study owns the weight object's lifetime. Treatment closure releases its scope's state and method resources without invalidating those weights. Resolve model device, dtype, frozen parameters, and evaluation mode before opening scopes. Treatment setup must not mutate shared model configuration or parameters. Count shared weight residency once in actual simultaneous memory, while showing the same required weight residency in each treatment's cost context.

`SealedSource` should retain the immutable prefix and ordered record ledger as tuples of original token IDs. The ledger owns half-open intervals in that original stream and explicitly assigns every delimiter. The prefix contains the one BOS. Each record owns its declared trailing delimiter. Deleting every record leaves the prefix, including BOS. Neither retained-token replay nor query construction inserts another BOS.

For the first fixture policy, tokenize the prefix and complete record blocks separately with pinned tokenizer files and options. Concatenate those ID blocks once. Replay gathers retained blocks in original order. It never joins strings and tokenizes again. The alternative `original-token-boundaries-v1` remains a distinct policy and aggregate. A text rendering is an inspection aid, not the replay input.

Choose these conservative identity rules:

- Use SHA-256 over a versioned, length-delimited encoding. Include the tokenization pin, BOS ID, prefix IDs, ordered UTF-8 record IDs, and each original record's token IDs. Include sequence lengths and field tags so different ledgers cannot share an ambiguous byte encoding. Preserve record IDs exactly. Do not silently normalize Unicode or whitespace.
- Derive `RevisionId` from the source ID, deletion-semantics version, and sorted cumulative deletion IDs. Sort by a specified UTF-8 byte order. Request order is absent from this identity. Keep execution identity separate because the same logical revision can run under different numerical pins.
- Reject duplicate or empty record IDs, unknown requested IDs, invalid ownership, negative token IDs, and booleans masquerading as integers. Check vocabulary membership against the pinned tokenizer/model at admission. Do not invent a vocabulary bound in `context.py`.
- Reconstruct every supplied `Revision` against the sealed ledger. Check source, deletion set, digest, and retained length. Public frozen dataclasses can still contain forged values. Matching only a caller-supplied digest is insufficient.
- At measured runtime admission, require the request's prior to equal the actual accepted revision. Recompute the target as the union of prior deletions and requested IDs. Require the whole supplied target to match it. Foreign sources, stale priors, missing deletions, and forged cursors fail before proposal or mutation.

Original record positions remain descriptor provenance. Model positions compact to the retained sequence. After replay, every layer counter and the backend cursor equal the retained token count, including the prefix. Descriptors never acquire edited-history provenance. Query and answer tokens consume only scratch state.

An empty or already-satisfied deletion returns `path="unchanged"`, the identical accepted storage, and the same revision ID. Charge validation and reporting. Require zero proposal, materialization, replay, fork, replacement, and release calls for that event. Tensor equality alone cannot establish the storage rule.

The existing `TokenizationPin` needs an inspectable artifact manifest behind its digest, including tokenizer files, options, special-token behavior, and the exact policy version. `ExecutionPin` also needs resolvable configuration, environment, and numerical-policy artifacts. A digest whose source bytes were discarded cannot reproduce a study.

## Acceptance and failure contract

The existing ownership document and `_TreatmentRuntime.delete` already state the correct policy for failure after adoption. Preserve it. The report must make it observable.

| Failure point | Accepted revision after failure | Required action |
| --- | --- | --- |
| Admission or proposal, before candidate exists | Prior | Preserve prior, record attempt cost, and stop under the initial failure policy. |
| Candidate construction or validation | Prior | Dispose of candidate and registered partial allocations. Preserve the primary error and disposal errors separately. |
| Candidate accepted, superseded-state release fails | Target | Keep the target revision recorded as accepted. Stop the treatment and attempt all teardown. Do not report rollback. |
| Question prefill or decoding | Unchanged | Release scratch in `finally`, preserve accepted state, and record partial output and cost. |
| Final adapter or backend close | Last actual accepted revision | Attempt every remaining cleanup. Retain completed event results, but mark the treatment failed. |

Candidate acceptance changes the accepted state and revision together after complete-state validation. Superseded-state release follows that change. Never release the original anchor when replacing an accepted state that aliases it. No adapter receives a complete-state release control.

The coordinator selected `abort-treatment-v1` for the first milestone. The first event failure stops subsequent events, which receive explicit skipped rows with the blocking event and last accepted revision. This includes later questions that might otherwise be safe. The selected policy permits no fallback and no retry. It retains primary errors, cleanup errors, and partial costs. Later continuation or fallback policies require new policy digests and fixtures.

A failed pre-adoption edit leaves the prior usable as a state invariant. Test that invariant through a controlled private-runtime failure fixture, even though the initial public study policy stops after failure. A post-adoption release failure leaves the new revision accepted but the runtime unusable. These are different outcomes.

`close` must attempt adapter closure and all tracked state releases even when one fails. Include allocations registered before a backend operation returns a handle. Repeat close and same-owner release safely. Reject use of foreign or released handles. Keep the original primary error plus ordered cleanup errors. Once a CUDA or cleanup failure makes allocation safety uncertain, stop work and report incomplete measurements rather than starting another treatment on that uncertain scope.

## Minimal report and private-result additions

The current `StudyReport` contains only `manifest`, `artifacts`, treatment counts, and `evaluation_overhead`. `_MethodFailure` contains only kind and detail. Together these cannot represent whether an edit was accepted before cleanup failed, which events were skipped, or whether a time is partial. The ambiguity is in result representation, not the chosen architecture.

Keep raw states private. Add immutable scalar result records at the existing study/runtime seam. The minimum checkable fields are:

| Record | Required contents |
| --- | --- |
| Treatment result | Stable method-instance ID, final actual revision or `None` before successful preparation, workload completion, teardown completion, primary error, cleanup errors, event rows, cost totals, and artifact references. |
| Event result | Schedule index and kind, requested/prior revision, target revision if any, actual revision before and after, outcome, `adopted` flag for edits, path, ordered attempts, and failure or skip reason. |
| Attempt result | Stage, attempt number, outcome, partial cost, measurement coverage, primary error, and cleanup errors. A fallback would be another attempt on the same event. |
| Question result | Event ID, revision ID, query ID and query digest, raw output token IDs, stop reason, observed/failed/skipped status, and evaluator score references. Preserve partial outputs on error. |
| Study report | Existing manifest/artifact fields, ordered treatment results, separate evaluation-overhead rows, actual evaluation peak evidence, and an overall complete/partial/failed status. Derive counts from treatment results. |

Use a concrete outcome enum such as `accepted`, `unchanged`, `answered`, `failed`, and `skipped`, with edit and question records carrying only their relevant fields. A failure result must carry `accepted_after`, even when it arose after a successful adoption. This can be an immutable private outcome returned by `delete`, or the runtime can record the before/after metadata in its event result before teardown. Do not infer adoption from the error kind.

A treatment is complete only when all scheduled events succeed and teardown succeeds. A treatment with all answers produced and failed teardown has a completed workload and a failed treatment. This distinction preserves useful answers without hiding a resource failure. Setup failure produces a treatment failure plus skipped event rows and partial setup cost. It must not disappear from the denominator.

Store one row per scheduled event, including skips, plus one row per attempted stage. A skip has no model execution cost and no invented measured zero. Use `None` and a reason. Charge the actual work of recording skips to study bookkeeping. Give duplicate method types distinct instance IDs. Reference and answer artifacts use event IDs so repeated questions at the same revision remain distinguishable.

Bind a query ID to one immutable query digest covering its token IDs, tokenization policy, maximum generation length, and decoding/stop rules. Reject the same ID with different contents. Reference answers remain keyed by revision and query ID, as the sketch already requires. Validate complete and nonconflicting evaluator coverage before running.

Choose deterministic greedy decoding over the full vocabulary, batch one, without padding, sampling, beams, or logits processors for the first assay. Use the pinned model's EOS set and stop on the first generated EOS or `max_new_tokens`. Keep raw output IDs including EOS and a `stop_reason`. Score exact answers after removing at most the one terminal EOS, decoding with pinned options, and stripping only leading/trailing ASCII whitespace. Do not lowercase, extract an answer from prose, or repair outputs. Pin any different scoring policy before evaluation. Encode questions without automatically adding BOS. Save exact query and reference-answer IDs rather than regenerating them from text during scoring.

Publish the resolved manifest, result-schema version, source ledger and exact retained-ID fixture expectations, workload schedule, raw result rows, errors, scoring policy, and content digests in `StudyReport.artifacts`. Avoid saving a full cache for every event. The report should link bounded diagnostic evidence and the artifact index digest.

## Independent queries and evaluator isolation

Fork all recurrent matrices, all three convolution buffers per layer, cache objects, and cursor/initialization metadata before each question. Restore and legacy conversion are not synonyms for cloning. For the selected checkpoint, the repository specifies 24 layers and a calculated 25,755,648 tensor bytes per complete state. That is an inherited shape calculation, not a measurement from this investigation.

The retained snapshot must have the same bytes and cursor before and after a question, including after question failure. Compare two questions in both orders on independent runs. Ask the same question twice from the same revision and compare its output and unchanged parent. Use storage-alias checks on every persistent field, not only tensor content checks. `crop` cannot undo a recurrent continuation.

Keep the evaluator plan, reference answers, replay teachers, and teacher logits inaccessible to adapters. Construct replay teachers independently from the ledger. Also check hand-authored expected retained-ID tuples so a shared deletion-builder bug cannot silently define the oracle. Teacher generation and content-fingerprint checks are evaluation work. Runtime structural validation remains treatment work.

Greedy generation and teacher-forced scoring use independent branches. Both candidate and teacher consume the same fixed reference answer prefix when computing `KL(p_replay || p_candidate)`. Do not compute it on different greedy continuations. Report raw generated IDs, replay agreement, interpreter correctness, and component errors separately. A model agreeing with replay can still answer the task incorrectly.

Report scheduled, attempted, answered, failed, skipped, and evaluator-unscorable questions. Include successful task answers divided by all scheduled questions as completion-adjusted utility, alongside correctness conditional on an observed answer. Missing model answers count against completion-adjusted utility. An evaluator failure is explicitly unscorable and invalidates the quality aggregate until resolved. It must not become an ordinary incorrect model answer or a silently omitted row.

## Cost and measurement contract

The existing cost fields need named windows and missing-value coverage. Preserve `gpu_ns=None` for unmeasured GPU time. Apply the same rule to unavailable host peaks or failed measurements. Add explicit status and measurement-method fields rather than using zero as a sentinel. Values after failed synchronization are partial or unknown.

Use these boundaries:

- `startup` includes model loading, device initialization, and compilation. Preserve its failures and costs separately.
- `workload` starts before the factual read and ends after the final scheduled answer and its scratch release. Include capture, admission, proposal, candidate creation, structural validation, superseded-state release, fallback, copies, transfers, questions, failed attempts, and event bookkeeping.
- `teardown` follows the workload or aborted workload and includes all final closure and release attempts. Report both workload cost and workload-plus-teardown cost. This makes the existing final-answer boundary explicit without dropping lifecycle work.
- `evaluation` includes independent teachers, fingerprints, offline numeric comparisons, and scoring. Evaluation work never decides an unpaid runtime fallback.

Time rows must be non-overlapping when summed. Parent workload totals and child phase totals are alternative views, not additive rows. Use monotonic wall-clock nanoseconds and process CPU nanoseconds. A process CPU interval is not elapsed wall time. A failure may retain a host interval while its GPU interval is unknown. Report coverage for each value.

On CUDA, warm each exact shape/path outside warm timing, reset treatment state, synchronize the selected device, then start the workload clock. Synchronize after work before ending its interval. Use device events only on a stream whose required work is joined. Record event duration as GPU elapsed time with its method and units. It can include gaps between queued operations, so do not label it summed kernel compute. Do not use `CUDA_LAUNCH_BLOCKING=1` as the performance configuration. Do not silently fall back to CPU when CUDA is absent.

For memory, synchronize and record the live allocated/reserved baseline with weights already loaded. Reset peak statistics once at the treatment measurement boundary, before factual reading. Read the absolute peak afterward. The peak already includes the baseline. Report `peak - baseline` only as an additional incremental statistic. Never add the baseline to the absolute peak again.

Do not reset a global peak counter for every nested event and then claim an uninterrupted study peak. Keep a whole-treatment window, and use optional per-phase evidence only with separate declared windows. A current-memory sample is not a peak measurement. Host process high-water marks also need a declared window; an old process-wide maximum cannot be presented as a new treatment peak. Mark unavailable isolated host peaks unmeasured.

Keep these byte quantities separate:

- Unique live owned tensor storage, grouped by original, accepted, candidate, query, teacher, and method allocations. Count an alias once. Count simultaneously live independent copies separately.
- Allocator allocated and reserved peaks, including their baselines, allocator implementation, and measurement window. Neither establishes total GPU occupancy outside that allocator.
- Descriptor payload and provenance bytes, exact encoded token bytes, checkpoint bytes, and retained artifact bytes. Python container overhead belongs in measured host occupancy and must not be presented as zero overhead.
- Frozen weights and repair weights. They are categories inside total live storage when resident, not extra quantities to add to an already inclusive peak.

Actual evaluation peak must include all simultaneously resident treatment and teacher storage. Aggregate simultaneous memory by actual measurement, not by adding per-treatment maxima. If teachers run later with treatment states already released, record that schedule. If a continuous evaluator peak cannot be measured, mark it unknown. A deployment-only estimate can exclude teachers with an explicit label.

After teardown, require zero live treatment-owned handles and bytes in the backend ledger, and report residual allocator allocations relative to the pre-treatment baseline. Reserved caching memory may remain. `empty_cache()` neither proves state ownership nor frees live tensors. Shared frozen weights can remain resident, but failed releases and retained references cannot be hidden as allocator cache.

Separate `max_branch_consumed_tokens` from a whole-workload model-token budget. The draft uses `max_total_consumed_tokens=2048` both like a context bound and like a resource limit. Choose 2,048 as the per-branch context bound. Add a separately named aggregate limit that counts factual reads, all replay attempts, question inputs, and tokens actually fed during decoding. Record generated tokens separately because the last emitted token need not have entered the cache. Keep evaluator token accounting separate and visible. No-op deletion consumes no model tokens.

For comparisons, publish incomplete runs and failure rates before any speedup. Compute a paired speedup only for complete, matched workloads with compatible measurement coverage and a common quality rule. A failed run's short elapsed interval is partial cost, not a fast successful study. Preserve all failure costs in resource totals.

## Small fixture and focused checks to run

These are proposed checks, not executed results.

First use a hand-authored token ledger such as prefix `(1,)`, record A `(10, 11)`, record B `(20,)`, and record C `(30, 31)`. Its original stream is `(1, 10, 11, 20, 30, 31)`. Deleting A and C must yield exactly `(1, 20)` and cursor 2. Repeating A or submitting an empty set must preserve revision and storage. Supply expected tuples directly rather than deriving them with the production gather helper. This checks bookkeeping without claiming those integers are valid IDs for the eventual model.

Add a tokenizer-specific boundary witness using the pinned tokenizer. Retain original blocks for which flattened retained-text retokenization yields a different ID sequence. Save both sequences. The replay oracle must consume the retained original sequence. The exact text witness remains unresolved until tokenizer inspection/execution is authorized.

Use this readable task fixture with two questions, one about `dax` and one about `mip`:

```text
r0: dax = amber
r1: mip = ivory
r2: dax = cobalt     deletion A
r3: por = silver
r4: dax = jade       deletion B
r5: kip = coral
r6: mip = violet
r7: tez = bronze
```

The interpreter selects the last retained record for each key. The task answers below are consequences of that grammar, not model predictions.

| Deletion set | dax | mip |
| --- | --- | --- |
| Empty | jade | violet |
| A | jade | violet |
| B | cobalt | violet |
| A and B | amber | violet |

A retained-restatement variant adds a later `dax = jade` record. Deleting A and B then leaves `jade` correct. Keep this negative control. Do not interpret retention of a literally repeated fact as deletion failure.

Run focused ownership fault fixtures before model quality evaluation. Reject a malformed candidate, fail construction before a handle returns, fail question decoding, fail adapter close, and fail superseded-state release after adoption. Require correct actual revisions, explicit skipped rows, preserved primary/cleanup errors, charged partial cost, and attempted full teardown. Count backend operations to prove no-op storage reuse. These can first use an allocation-tracking test double, followed by the real pinned backend for clone and continuation checks.

On the real model, verify every persistent field and compare token-step replay with segmentation around 1, 63, 64, and 65 tokens. Establish numerical tolerances using replay-to-replay calibration before examining repair error. Fixed execution must reproduce greedy outputs; unexplained nondeterminism blocks the correctness gate. A different chunk path needs separate measured tolerances and agreement evidence. Do not widen tolerance to pass a later learned method.

## Later 32-context assay and gates

The coordinator reported that the backend researcher found a packed MLP and `attn.D` checkpoint mismatch and is investigating strict conversion. I did not independently inspect that finding. Treat compatibility as a blocking gate, not a resolved loading detail. Retain the selected checkpoint `linear-moe-hub/Gated-Deltanet-340M@c83bdada453cde56932f37be71338df22ca29b7d` and FLA revision `fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5`.

Before a model study, require an explicit conversion manifest with input and output keys, shapes, dtypes, packing order, and the reason for every transformation. Require complete source-key disposition and strict destination-key coverage. Never silently discard `attn.D`, guess a packed MLP split, initialize a missing parameter randomly, or use permissive loading to hide the mismatch. Hash the converter, its policy, the original weight revision, and the resulting tensor manifest into execution provenance. A converted artifact remains derived from the pinned checkpoint; it does not become an unrecorded replacement checkpoint.

Strict key coverage alone does not establish functional equivalence. Require source-backed tensor mapping checks followed by a bounded forward comparison against a compatible original implementation or another justified reference, with tokenizer and precision fixed. Record that reference and the comparison tolerance. If no valid mapping or reference can be established, report compatibility unverified and stop the real-model assay. Pure bookkeeping and ownership fixtures can still run independently of weight loading. No compatibility or forward result is claimed here.

Use the existing 8 calibration and 24 exploratory evaluation split. Split base contexts before creating edit masks, orders, and questions. A practical balanced recipe has eight base contexts for each of shared-key overwrites, distinct-key controls, delayed repeated keys, and retained restatements. Put two per group in calibration and six in evaluation. Keep 8 to 16 records and 512 to 1,792 source tokens. Pin filler records, prompt prefix, nonce generation, tokenizer policy, and interpreter. Two independent questions per revision each receive at most 128 query and 128 generated tokens within the conservative 2,048-token branch bound.

Use seven separately owned schedules per context. In this table, `Q` means the two independent questions at the actual accepted revision. Each `Delete` request uses the previous accepted revision and cumulative target.

| Schedule | Events after factual preparation |
| --- | --- |
| No edit | Q |
| A | Delete A, Q |
| B | Delete B, Q |
| Union | Delete A and B together, Q |
| A then B | Delete A, Q, Delete B, Q |
| B then A | Delete B, Q, Delete A, Q |
| Repeated deletion | Delete A, Q, Delete A again, Q |

This proposed schedule has 20 question events and 9 deletion events per base context. For one method across 32 contexts, it has 224 independently owned treatment runs, 640 scheduled question events, and 288 deletion events. These are schedule counts, not observed results. Budget their full cost before starting. Intermediate and repeated questions are paired observations within a base context. They do not create additional statistical contexts. Reuse a query definition across the same logical revision when comparing orders, with fresh scratch storage every time.

Use the unique `(source, revision, query)` pairs for the task-ability gate, with no-op repetitions and alternate edit orders checked separately for agreement. For four logical deletion sets and two questions, there are at most eight such pairs per context. Missing executions remain visible in the schedule completion counts. Do not let repeated easy cases increase task-ability accuracy.

Before starting, freeze these gates:

1. All hand-authored retained-ID, revision, no-op, fault, ownership, cursor, and teardown checks pass. A single unexplained failure stops expansion.
2. Pinned model loading and the complete 24-layer schema pass on the chosen environment. Numerical tolerances and complete-state clone/restore checks are established. Missing environment or GPU capacity is a blocked execution gate, not permission to change model family.
3. As a proposed engineering continuation rule, require at least 90 percent interpreter correctness on unique calibration answer pairs, with at least 75 percent in each task group and in the answer-changing slice. Define that slice by an interpreter answer different from the base revision's answer. Also publish no-edit and deletion results separately. These thresholds are conservative policy choices, not literature results or evidence of statistical power. If the task fails, allow one documented prompt/grammar simplification using calibration data, create a new manifest, and freeze it before opening the 24 evaluation contexts. If it still fails, stop this task. Apply the same frozen thresholds to the evaluation set before proceeding to learned repair. An evaluation failure permits a negative result, not another test-informed prompt revision.
4. Publish all evaluation cases, including replay errors. Report replay-correct subsets only as labeled diagnostics. With 24 held-out base contexts, report counts and paired context-level uncertainty. Do not claim a powered two-percentage-point noninferiority result or precise tail latency.
5. Only after replay and task gates, measure complete-state interaction residuals and oracle correction capacity. Stream states rather than storing all deletion subsets. Rank trials and convolution corrections belong to that later evaluator-only stage. They cannot establish descriptor sufficiency or a trained method's success.

For later timing, choose a small fixed repeat count such as five warm trials per complete workload, preserve every trial, and report medians and dispersion. Cold loading/compilation and final teardown remain separately visible. A replay-only study can establish a usable oracle and costs. It cannot establish a repair speedup or novelty.

## Unresolved items

- Exact runtime dependencies, weight/tokenizer file integrity, packed MLP and `attn.D` conversion, loading compatibility, hardware fit, and the chosen model's task ability remain unexecuted. The mismatch is coordinator-reported, and strict conversion is still under investigation. Existing source metadata does not settle it.
- Tokenizer-specific boundary witness, the selected decoding/scoring policy's concrete artifact, exact query serialization, numeric tolerances, and manifest serialization need versioned artifacts before the first model assay.
- Actual host/device peaks, asynchronous failure behavior, and release recovery need runtime evidence. The recommended report supports unknown and partial measurements until that evidence exists.
- The study artifact schema and private failure result currently cannot express all required outcomes. Implement the minimal scalar records above without exposing complete states or adding a backend registry.
- The 90/75 percent task gate and five timing repeats are proposed defaults. They are not empirical findings. The small assay does not establish confirmatory sample size, trained repair quality, descriptor sufficiency, or a cost advantage.
