# Prepare the first editable inference experiment

Establish a trustworthy replay and state interface before fitting a repair operator. Advance only when the preceding gate supplies evidence.

This document records the gate order. The source, replay runner and pinned backend are implemented. Bounded CUDA continuation, storage and replay smoke checks have passed. Frozen task ability, representation and learned comparisons remain unresolved. See [milestone status](../plans/README.md) and [execution evidence](execution.md) for actual results.

## Confirm the environment and model

Use the checkpoint and source revisions in [sources.json](sources.json). Resolve exact dependency versions in a fresh, separately authorized project environment. Preserve the resulting lockfile and record Python, PyTorch, Triton, Transformers, CUDA, tokenizer, and kernel versions. Upstream dependency ranges are not a tested environment.

The selected checkpoint's config records Transformers 4.47.1. The inspected FLA source requires Transformers at least 5.6.2 and below 6. Verify key loading and tokenizer behavior explicitly. Instantiate the pinned source class rather than executing unspecified remote model code.

Record available GPU memory, host memory, and disk space before downloads. Budget for the CUDA environment, compiler caches, weights, activations, state copies, gradients, and retained artifacts. A source-level size estimate does not establish that the experiment fits.

Start with one short forward pass after implementation is authorized. Measure peak memory and elapsed time before expanding contexts or allocating a cloud run. A 24 GB GPU is a planning option for later training, not a verified requirement or approved expenditure. Stream replay teachers instead of saving a combinatorial set of full states.

Advance when the pinned checkpoint loads, license records are retained, expected fields appear, and a complete compatible environment is recorded. Stop on unresolved loading or rights failures.

## Establish the state and replay contract

Implement the smallest replay-only path against one model. Verify all 24 layers, FP32 recurrent matrices, three convolution buffers per layer, cursors, finiteness, and fresh cache ownership. Unknown persistent fields must cause rejection.

Use one private runtime per treatment under the [ownership contract](ownership.md). Adapters borrow original observations and return replay requests or correction values. The runtime owns capture, candidate creation, adoption, replacement, query branches, and teardown. Exercise rejected candidates, partial allocation failures, failed questions, and cleanup after adapter errors. Repeated deletion must reuse accepted storage, while a successful repair releases the superseded state and retains the original anchor.

Check clone and restore, independent question branches, and continuation after restore. Include segmentation around lengths 1, 63, 64, and 65 because the inspected backend changes inference paths there. Establish numerical tolerances from replay behavior before measuring repair error.

Use retained original token IDs, one BOS, explicit separator ownership, and compacted retained positions. Include a fixture where joining strings and retokenizing would produce a different stream. Failed edits must leave the preceding revision usable. Empty and repeated deletions must be no-ops.

Advance when the oracle, cursor, and no-alias checks agree. These are planned checks, not results from this preparation.

## Validate the task and representation

The preparation proposal used 32 base contexts, with 8 reserved for calibration and 24 for evaluation, 8 to 16 structured records and 512 to 1,792 source tokens per context, and two independent questions per revision. It reserved up to 128 query tokens and 128 answer tokens within a total 2,048-token budget. [Plan 004](../plans/004-frozen-assay.md) now defines the fixed executable frozen assay.

Include no deletion, either single deletion, their union, both transaction orders, and a repeated deletion. Use latest-surviving-value tasks with overwritten keys, distinct-key controls, retained restatements, and delayed repeated keys. Score the frozen model itself. Do not hide weak-backbone cases by reporting only replay-correct examples.

Measure the interaction residual of paired deletions and its effect on future answers. Then project true replay deltas into the candidate low-rank representation, including convolution corrections. Sweep capacity before choosing training size. A failed output ceiling rejects that representation. A successful ceiling leaves the information content of descriptors unproven.

## Compare a bounded learned pilot

Only after the earlier gates, consider 512 training, 64 calibration, and 128 exploratory test base contexts. Sample at most four edit plans per context. Keep every variant of one base context in one split. Hold out interaction topology and use larger deletion sets as a separate stress slice.

Start with a bounded factual descriptor table. The design sketch proposes 4 KiB per record and recurrent ranks 1, 2, 4, and 8. Compare smaller and larger budgets if the capacity gate requires them. Changing the budget creates a new manifest. Count all descriptor reads, including summaries of retained records.

Train against complete replay states, with per-field normalization, then evaluate teacher-forced answer KL and task accuracy. A state loss alone can favor numerically small errors with large answer effects. When adding a differentiable question loss, freeze model parameters and retain the graph through injected state. Use the chunk gradient path. The inspected fused recurrent backward is unsupported. Verify gradients into both recurrent and convolution corrections before fitting.

Compare matched additive repair, a simple pooled-set repair, unchanged-state controls, full replay, and a calibration-selected checkpoint replay frontier. Include source-faithful Unwrite variants on the same checkpoint, or disclose a compatibility gap. Its extra counterfactual ingest work counts. KVEraser's released attention adapter is not a recurrent baseline. PIE and Leyline provide later attention comparisons with different semantic contracts.

Propose three paired training seeds after measuring cost. The pilot determines a confirmatory sample size. It does not establish statistical power for a two-point quality margin.

## Measure the complete workload

Count original reading, descriptor and checkpoint capture, validation, failed repairs, correction, fallback replay, state copies, question prefill, and answer decoding. Report synchronized wall time, GPU time, CPU time, persistent bytes, transfers, and peak memory. Include no-edit, one-edit, and repeated-edit workloads. Startup, compilation, teacher generation, training, and tuning get separate totals.

Pair methods on the same contexts, edit schedules, questions, precision, and numerical contract. Alternate their measurement order. Keep every failed run. Report replay fidelity, answer KL, task correctness, and component-wise state error separately. Freeze deployable fallback thresholds on calibration data. A comparison to an offline teacher cannot be a free runtime acceptance test.

Use base contexts as the statistical cluster. Preserve their edit and question pairs during resampling. Report each training seed and uncertainty conditional on those seeds. Select confirmatory endpoints and workload schedules before opening their test set.

Provisional continuation targets are at most two percentage points below replay accuracy, at least twice the complete-workload GPU efficiency of the best matched replay strategy on a declared repeated-edit workload, and better fidelity than the strongest simple learned comparator. These are research decisions to preregister after the pilot, not achieved results. Wall time, no-edit overhead, silent failures, and workload regions where replay wins remain visible.

## Stop or change direction

Stop the current mechanism if replay and ownership cannot be trusted, the frozen model cannot perform the task, or an oracle correction fails the capacity test. Stop a novelty claim if simple pooled or additive repair matches the joint method. Stop a cost claim if tuned checkpoint replay dominates after including preparation, memory, and fallback.

Do not expand into a serving platform, UI, multiple backends, hybrid attention, arbitrary code editing, or regenerated conversations before the recurrent experiment supports expansion. A successful fixed-snapshot repair does not establish any of those capabilities.

The [full evaluation protocol](research/evaluation.md) records the oracle, baselines, leakage controls, timing, statistics, and remaining research gaps.
