# Evaluation preparation for editable recurrent inference

Prepared 2026-12-11. This is a proposed protocol. No model implementation, weights download, model execution, training, timing experiment, or measured research result was produced for this document.

The first claim should be that a learned joint repair preserves a frozen recurrent model's behavior after interacting record deletions, while reducing the cost of a declared sequence of reads, edits, and questions. The experiment must establish an advantage over matched additive repair and tuned replay. Multiple edits alone do not establish novelty.

## Verified basis and limits

[Unwrite, Sections 3.1, 3.2, 4.3, and 4.5](https://arxiv.org/pdf/2612.04321v1) defines the reference by omitting a record and processing the same subsequent tokens. Its state includes every head and layer and the short-convolution caches. It explains why later tokens change their writes after an earlier deletion. Independent counterfactual rows omit different records in otherwise record-present histories, so their differences lose interactions when combined. Section 5.1 includes GLA 340M and Gated DeltaNet 340M, making a small real recurrent checkpoint a reasonable candidate for a later resource preflight. This does not verify any checkpoint's local availability or training feasibility.

[KVEraser, Sections 4.1 and 6](https://arxiv.org/pdf/2606.17034v3) learns a local steering block for an attention KV cache, reuses the suffix, and targets functional rather than exact cache equivalence. It considers one contiguous span. Its original eraser cannot be assumed to operate on a recurrent matrix state.

[PIE, Section 3.2](https://arxiv.org/pdf/2407.03157v2) explicitly separates semantic changes from positional changes. It repairs the latter by rotating cached keys and reports that semantic effects were relatively small in its code workloads. [Leyline, Section 3.1](https://arxiv.org/pdf/2606.01065v1) supports several non-overlapping directives. Its AMORTIZE mode preserves downstream historical influence. Its FORGET mode uses prefix-trimmed re-prefill. The paper calls this mode FORGET, even though earlier project notes called it SEMANTIC.

These are inspected primary papers. The protocol below is our proposed design, rather than a claim that these papers already validate it. Full methods for Exact Undo and Cache Repair in Hybrid LLMs Has a History remain prior-art gaps recorded in the [prior-art investigation](prior-art.md). No universal novelty claim follows from this review.

## The exact oracle contract

Freeze the model weights, tokenizer artifact, tokenizer options, model configuration, backend revision, precision, execution mode, and special-token policy in a manifest. Define one recurrent step as `F_theta(state, token_id, position)`.

Let `x` be the original token-ID sequence, `D` a set of stable record IDs, and `keep(x, D)` the subsequence obtained by deleting exactly their registered token intervals. The mathematical reference is:

`S_star(D) = fold(F_theta, initial_state, keep(x, D))`.

This follows Unwrite's retained-token reference. A token interval is half open. The manifest must assign each separator to a record or to an immutable prefix. Intervals cannot silently remove a neighboring record's delimiter. BOS appears once, and deletion cannot create another BOS. Reject overlapping record ownership and invalid intervals before producing an edited revision.

For generated fixtures, encode the immutable prefix and each complete record block using a declared piecewise policy, then concatenate those token IDs. Preserve those IDs forever. The original stream can differ from tokenizing the flattened text in one call, which is why the policy is part of the dataset. Natural text or code fixtures may instead use one original encoding, but their edit boundaries must be verified token boundaries. Mixing these policies within one aggregate is prohibited.

Do not concatenate retained strings and retokenize them for the primary oracle. Joining strings can change subword boundaries, whitespace tokens, or tokens spanning a deleted boundary. That would ask the repair to match a different token sequence. A secondary text-edit experiment may retokenize the final rendered text, but it needs its own oracle, token mapping, and result table. Include a boundary fixture where the two policies differ, to catch accidental substitution.

Replay uses the positions of the retained sequence, starting at the backend's declared initial position. Query positions continue from the retained length. If the model uses explicit positional embeddings, cache positions, offsets, or a recurrent time counter, include them in the state contract. Keeping holes at original positions is a separate experimental condition. PIE and Leyline show why positional agreement cannot be treated as informational agreement.

The state includes every recurrent matrix, every short-convolution buffer and cursor, token count, and any other persistent backend value that affects continuation. Repairing matrices while leaving old convolution buffers is an incomplete edit. A state clone must own independent storage, including nested buffers. Query execution, scratch buffers, and failed repairs must not mutate the original revision or a sibling query state.

The reference is exact relative to this frozen model and token sequence in mathematical arithmetic. The pretrained model's finite memory is already an approximation to unrestricted attention or to ideal document understanding. The reference does not make the model correct, undo its training, remove repeated facts, or guarantee privacy.

### Numeric execution reference

Floating-point implementations can differ between recurrent token steps and parallel or chunked prefill. Choose a canonical token-step reference first. Evaluate replay against itself through clone/restore and repeated runs. Separately quantify any chunked-versus-step difference at the planned precision. Record tolerances before evaluating a learned repair. Do not enlarge them to absorb a repair's error.

For performance comparisons, allow tuned replay to use a faster backend path only after checking its answer and distribution agreement with the canonical reference. Report this numeric discrepancy separately from repair error. Report component-wise normalized state error and absolute error near zero. A pooled Frobenius norm alone can hide a broken convolution buffer or a small but important layer.

### Fixed suffix and future generation

The first experiment uses externally supplied records. After deletion, every retained suffix token is teacher forced unchanged. If a retained record literally repeats a deleted value, that value remains in the reference. This is a required negative control.

For a later transcript containing model-generated downstream text, fixed-suffix repair means the observed downstream token IDs remain unchanged. Regenerating that text from the earlier edit creates a different counterfactual trajectory. It needs another task and cost model. Do not call fixed-suffix agreement evidence of regenerated-conversation correctness.

Each future question starts from a fresh owned clone of the repaired or replay state. Questions are not appended one after another to the shared benchmark state. Repair is query independent. The question and answer are unavailable when constructing its repair descriptors.

## Joint edits and repeated revisions

Use stable record IDs and an explicit set of already deleted IDs. An unknown record ID is an error; a known record that was already deleted is a no-op. Token offsets in an old revision are not valid offsets in a new revision without a checked mapping.

There are two evaluation tracks.

1. In the joint track, repair one immutable base state for a requested set `D`. All descriptors and the source state belong to that base revision. Compare with replay of the retained tokens.
2. In the repeated-revision track, start from a committed revision and process more edit transactions. A candidate must declare how it obtains valid information after an earlier edit. It may re-evaluate the cumulative deletion set against a pinned original state, counting the extra original state and its descriptors. Alternatively it may repair incrementally and refresh or invalidate descriptors whose states are now stale, counting that work. Silently using old entry/exit states as if they came from the current history is disallowed.

Re-evaluating a cumulative set from one pinned base makes order agreement easier by construction. Report it as that strategy, not as evidence of incremental compositional repair. A descriptor needs its source revision, record ID, tokenization policy, and capture status. Revision mismatches must fail before mutation. A descriptor generated from a record-free teacher state is not an admissible inference input.

The exact revision properties are:

- Empty edit sets preserve the state and token sequence.
- Repeating a deletion of an absent record is a no-op, including unchanged logical revision content. Charge validation cost, but do not apply the old correction twice.
- For deletion-only edits, retained content depends on `A union B`, not request order. Exact replay states for `A then B`, `B then A`, and the union agree within the established numeric tolerance.
- A learned incremental repair should approximately satisfy the same union property. Measure the disagreement and its growth across transactions. It is not an assumed theorem.
- Removing an irrelevant record need not preserve the entire state. Its answer should match replay. Removing a fact repeated in a retained record must preserve the retained evidence.
- Failed or rejected transactions leave the prior revision usable. Every alternative query and deletion order starts from an independently owned state.

## Data and generalization

Start with structured text records, not arbitrary scraped documents. Use nonce entity names and values, bounded record grammar, and a reference interpreter. The model sees readable records. The evaluator separately knows which records remain and what the declared lookup rules imply.

A useful first task is latest-surviving-value lookup. Several records overwrite one entity's attribute, with unrelated records between them. Deleting two overwrites changes which older value survives. Include distinct-key deletions, shared-key deletions, retained restatements, and delayed repeated keys. Unwrite's forcing-term analysis motivates delayed repeated-key cases. State interactions must be measured, rather than inferred from the task's labels.

For two deletions, measure the oracle interaction residual:

`I(A, B) = S_star(A union B) - S_star(A) - S_star(B) + S_star(empty)`.

This is a diagnostic of nonadditivity in this chosen state coordinate system. Report it by state component and alongside answer effects. A large norm does not by itself prove an additive learned method must fail. Build both compounding and cancelling examples. Independent-key controls establish whether joint training merely harms easy cases. An analytic control with `s_next = s + b(token)` and no position dependence must be exactly repairable by subtracting deleted writes. It has no interaction term and supplies no reason for a joint method to win. This control checks the evaluator and is not a substitute for a real LLM result.

Split by base context before creating any edited variants. Every rendering, edit path, and query of one base context belongs to one split. Hold out nonce values and record IDs. Keep a separate template holdout. Deduplicate source contexts before partitioning. Do not claim generalization from randomly splitting different masks of the same underlying sequence.

After the lookup pilot, use declared record-dependency topologies. Train on independent records and shared-key pairs. Hold out chains, fan-in, and combinations of repeated keys and aliases. Include edit-set cardinalities larger than training, longer suffixes, and different gap distributions. These are separate slices so that failure on one is visible. The lookup pilot alone does not establish arbitrary logical or code-editing capability.

Code is a later transfer set. Prefer small generated configuration records or lookup tables with known behavior, then limited real code with pinned provenance. Deleting arbitrary lines can create invalid syntax. Record validity separately and use execution only for a deliberately defined code task after further authorization. PIE's RepoBench multi-place task is evidence of existing code-editing work, not a novel benchmark claim.

### Leakage controls

Inference may access the original state, descriptors captured during the original read, the requested stable IDs, cumulative edit status, and declared metadata. It may not access replay states, target answers, teacher logits, or teacher-derived repair deltas. Teacher states are training targets and offline scoring references only.

Generate queries independently of the repair call, then fork the same repaired state for them. Ensure record position, mask cardinality, delimiter length, or ID prefix does not predict an answer across splits. Include arbitrary deletions, deletions that leave the answer unchanged, and cases where retaining a repeated value is correct. Randomize entity/value assignments while preserving topology. Use shuffled-record descriptors and a zero-correction control to detect an operator that ignores the permitted record information. Query-conditioned or teacher-informed repair may be reported only as an explicitly labeled diagnostic upper bound.

## Baselines and applicability

All trained baselines use the same frozen backbone, allowed inputs, descriptor budget, training contexts, oracle budget, calibration policy, and query independence. Match parameter count and report actual inference operations as well. If exact compute matching is impossible, show a budget curve. Do not handicap the additive method by giving it fewer descriptors or less tuning.

| Baseline | Pure recurrent first experiment | Requirement or limit |
| --- | --- | --- |
| Original state with no repair | Required negative control | Exposes whether edit-sensitive cases are actually sensitive. |
| Full replay | Required oracle and practical baseline | Replay exactly the retained IDs. Count initial reading and every later replay. |
| Checkpoint replay | Required tuned competitor | Sweep no checkpoints, every record, and spacings of 2, 4, and 8 records. Restore the last valid checkpoint before the earliest newly affected position. Include checkpoint capture, storage, invalidation, reconstruction, and copies. Select a Pareto frontier on calibration data. |
| Subtraction and transition propagation | Required if the selected backend exposes their needed values | Capture and later-update costs count. Unwrite shows why transition-only propagation omits changed later writes. |
| Independent Unwrite-style corrections | Required nearest mechanistic comparison if implementable | Track one counterfactual per editable record. Include every additional read row and stored convolution state. Report source-faithful limitations for multiple deletes. |
| Matched additive learned repair | Required | Sum independently predicted corrections using the same current-state and per-record information, with no cross-record interaction before summation. Use a shared per-record function and sufficient capacity. A nonlinear cross-record postprocessor would change this baseline's definition. |
| Simple learned multi-span repair | Required before a substantial novelty claim | Use a shallow sum-pooled set summary and one correction head, or a straightforward sequential single-span repair trained on the same edit paths. Tune both within the same training budget. This tests whether an elaborate interaction mechanism adds anything. |
| Published KVEraser | No direct recurrent implementation | It edits per-token K/V blocks. A recurrent adaptation is a new baseline, not a reproduced KVEraser result. For a later attention or hybrid target, compare sequential and joint multi-span extensions using compatible cache semantics. |
| PIE | No direct recurrent operation | RoPE key reindexing is relevant to a later attention or hybrid position baseline. It does not promise to undo semantic suffix contamination. |
| Leyline AMORTIZE | No direct recurrent operation | Multi-directive attention splice with positional guarantees and preserved historical influence. Useful later systems baseline with its weaker contract labeled. |
| Leyline FORGET | Replay strategy where applicable | Prefix-trimmed re-prefill. Compare its behavior and cost to checkpoint replay for the chosen backend. It is not a learned correction method. |

Calling a method incompatible is not a reason to omit its scientific lesson. Conversely, running KVEraser, PIE, or Leyline on a different transformer while the proposed method runs on a recurrent model cannot establish a controlled speed or quality advantage.

## Metrics, workload, and timing

Report two forms of quality. First, replay fidelity measures greedy-answer agreement, teacher-forced `KL(p_replay || p_repair)` in nats per token on fixed reference answers, and state-component errors. Both models consume the same reference answer prefix for this KL. Second, task utility measures exact answer correctness from the record interpreter. Report all test cases. A predeclared replay-correct subset may diagnose repair fidelity, but cannot replace the main table or hide a weak backbone.

A whole workload starts before reading the base context and ends after its declared edits and questions. Include:

`C_total = initial_read + descriptor_capture + checkpoint_capture + sum(repair + descriptor_refresh + validation + fallback_replay + state_forks + question_prefill + answer_decode)`.

Count CPU time, GPU time, wall time, host and device peak memory, persistent state bytes, descriptor bytes per record, stored text, and checkpoints. If original and edited states coexist, both count. Include records that were tracked but never edited. Include no-edit workloads so the overhead of preparing for edits is visible. Report training, teacher generation, compilation, and tuning separately, rather than hiding them inside or outside inference inconsistently.

Use at least a one-edit workload, a repeated-edit workload, and a no-edit workload. Fix their event schedules and query counts in advance. The repeated-edit workload should include separate questions from the same committed revision and further edits between revisions. Vary the number of editable records and the probability that a tracked record is actually deleted. Show the workload region where checkpoint replay wins. A selected break-even workload is not a universal speedup.

Runtime quality checks must be deployable without the oracle. Freeze any fallback threshold on calibration contexts. If a method compares its repaired state to replay to decide when to fall back, the replay and comparison are runtime costs. Offline oracle execution used only to score every method is evaluation overhead, and cannot be used as an unpaid runtime decision signal.

Unwrite Appendix F uses GPU synchronization, warm-up runs, and repeated synchronized wall-clock measurements. It excludes the common prefix in its operation timing. We will retain its synchronization discipline and report an additional whole-workload result that includes the prefix and descriptor recording. MLPerf's [quality and scenario discussion](https://arxiv.org/pdf/1911.02549) supports fixing the workload and quality requirement before comparing performance. This custom experiment is not an MLPerf-compliant submission.

Before timing, record hardware, power state, driver, backend and kernel revisions, precision, batch size, thread count, and compilation settings. Warm up each exact workload shape and backend path. Report cold startup and compilation separately. Reset states and allocators consistently. Alternate or randomize the order of paired methods on the same workload. Synchronize before starting and after completing timed accelerator work. Use device events for accelerator intervals and synchronized wall time for the complete path, including host descriptor work and transfers. Ensure all streams contributing work are joined. Do not compare an asynchronous launch time to a synchronized replay time.

Report medians and dispersion over repeated paired trials. Do not assert precise tail latency from the small pilot. Training throughput and repair latency are different measurements. If a faster result comes from different batching, kernels, precision, or omitted output projection, label it and provide a controlled comparison.

## Statistical plan and provisional success criteria

Use paired measurements on identical contexts, edit schedules, questions, and training seeds. [Accounting for Variance in Machine Learning Benchmarks, Appendix C.2](https://arxiv.org/pdf/2103.03098) explains why pairing reduces comparison noise and why training and data variation matter. Its Appendix C.3 discusses power. Its bootstrap is not itself a justification for treating every token as an independent observation.

For this protocol, resample complete base contexts, preserving all their edits, questions, and timing pairs. Use paired cluster bootstrap intervals for accuracy differences, mean KL, and the ratio of total replay time to total candidate time. For learned methods, propose three paired training seeds and publish every seed result. Use a crossed context/seed resampling analysis only as a sensitivity analysis, because three seeds provide little information about the population of training runs. Report context-bootstrap intervals conditional on each seed and per-seed ranges. Estimate the needed number of contexts and seeds from pilot variance before preregistering the confirmatory experiment. Do not claim the pilot is powered for a two-percentage-point margin.

The following are proposed continuation targets, not achieved results:

- At most two percentage points below replay on held-out task accuracy, using a one-sided paired confidence bound for a later noninferiority claim. Greedy replay agreement and KL must also be reported.
- At least twofold lower complete-workload GPU time than the best calibration-selected replay strategy at the declared repeated-edit workload, at the matched quality target. Wall time and no-edit overhead remain visible.
- Better held-out replay fidelity than both matched additive repair and the simple multi-span baseline at comparable storage and inference budgets. The pilot should estimate a practically meaningful margin; freeze it before the larger confirmatory experiment.
- No unexplained state ownership, stale-descriptor, repeat-deletion, or oracle-semantic failures. Larger edit sets and new topologies must be reported separately rather than averaged away.

Quality and cost are co-primary. Use a predeclared sequence of gates rather than searching many workloads until one passes. Diagnostics and topology slices are exploratory unless named before the test set is opened.

## Preregisterable first experiment

Record these fields before running a confirmatory test: checkpoint hash and license; complete backend state schema; tokenization and position policy; allowed descriptor inputs and revision policy; record grammar and dependency rules; split seeds and base-context hashes; train and test edit cardinalities; query schedule; all baseline and checkpoint budgets; training/tuning budget; fallback rule; numeric tolerances; primary quality endpoint and margin; runtime workload and cost boundary; paired sampling plan; failure handling; and stop conditions. Any change after inspecting the test set creates a new version of the protocol.

The first small real-model pilot should have two stages after separate implementation authorization.

1. Use one compatible approximately 340M-parameter frozen recurrent checkpoint if backend and license preflight succeeds. Prepare 32 base contexts, 8 for calibration and 24 for exploratory evaluation. Each has 8 to 16 records and 512 to 1,792 source tokens. For each context compare the empty set, deletion A, deletion B, the union, A then B, B then A, and a repeated deletion. Ask two independent questions per resulting revision. Verify oracle agreement, complete state ownership, boundary behavior, numeric variation, simple controls, and the magnitude of the oracle interaction residual. This is an assay of whether the task and runtime are usable, not evidence that a learned method works.
2. Only if that assay succeeds, plan a bounded learned pilot with 512 training, 64 calibration, and 128 exploratory test base contexts, sampling at most four edit plans per context rather than materializing every subset. Train on cardinalities one and two, hold out interaction topologies at cardinality two, and use cardinality four as a stress slice. Compare the joint operator, matched additive operator, simple multi-span operator, and replay frontier. Three seeds are proposed, subject to the measured resource budget. Generate teacher states in a bounded stream instead of saving every full state. Fix the later confirmatory sample size from the pilot's variance and effect estimates.

Resource fit remains unmeasured. The selected checkpoint is named 340M, but metadata records 399,531,296 parameters and a calculated BF16 tensor payload of 799,062,592 bytes. This excludes file overhead, activations, complete cache states, gradients through the frozen continuation, descriptors, and compiler caches. Before any model run, estimate the full working set and measure one authorized small forward/backward batch. Prefer streamed teachers and bounded retained artifacts. Reduce scope or obtain an explicit resource decision if it does not fit.

Python is appropriate for the later research runner because the inspected baseline methods use the existing tensor-model ecosystem and training requires gradients. Heavy tensor work should execute in compiled kernels, rather than a Python token loop being treated as the proposed research runtime. The proposed Python runner uses the inspected model implementation and gradient paths. Consider another runtime language later if a measured deployment need justifies it.

## Kill criteria and unresolved decisions

Stop before learning if the replay oracle or state clone cannot meet its declared contract, the frozen model cannot reliably answer the minimal task, or the source implementation hides required persistent state. Simplify the task transparently once on calibration data rather than filtering test failures.

Stop or narrow the research claim if measured interaction residuals have no consequential effect, matched additive repair or the simple multi-span baseline matches the joint method, required descriptors approach storing the full relevant history, repeated revisions accumulate unacceptable error, or tuned checkpoint replay dominates the quality-cost frontier. Also stop a broad generalization claim if performance disappears on held-out topology or larger deletion sets. A successful one-shot base-anchored correction does not establish sequential repair.

The backend investigation selects a licensed checkpoint and a source revision. Their loading compatibility remains unverified. The architecture selects cumulative deletion sets anchored to one original source. Remaining decisions are numeric tolerance from an authorized assay, descriptor sufficiency, training cost and memory, and confirmatory sample size. Full methods for the two previously inaccessible architectural threats still need review before a strong originality claim. No model result or speedup is verified at preparation time.
