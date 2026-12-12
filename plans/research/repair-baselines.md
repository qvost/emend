# Repair representations and baselines

Research date 2026-12-12. After replay and frozen-model task ability pass, test oracle corrections, then a shared linear correction representation, then matched additive and pooled predictors. Add descriptor attention only if those simpler predictors leave a measured gap on interacting deletions.

This report is source research and a proposed experiment design. No model, GPU experiment, training, weights download, CUDA setup or performance test ran. The only executed calculation was integer byte and rank arithmetic from the recorded shapes. Source retrieval, PDF text extraction and that arithmetic are separate from model evidence.

## Scope and evidence

I read README.md, docs/architecture.md, docs/ownership.md, docs/experiment-plan.md, docs/research-brief.md, the three docs/research documents and sketch/contracts.pyi. The accepted architecture remains synchronous Python, batch one, one pinned FLA implementation and one private complete-state owner per treatment. Each learned proposal uses the original state and cumulative deletion set. Study owns acceptance, independent question copies, teachers, accounting and teardown. Adapters return correction values or replay requests.

BLANK registry searches for `recurrent state repair` and `machine learning benchmark` found no backend installables. Discovery for `linear attention state deletion research` returned unrelated UI references and reported unavailable reranking. These results supply no relevant implementation. Context7 had no Unwrite entry. Its FLA library and documentation lookup succeeded, but returned current documentation rather than the repository's pinned revision. Pinned source and project contracts take precedence for this report. The configured `~/dotfiles` rules command was absent on this host. The complete rules supplied by the hook were available and read.

The investigation used ten bounded research groups, including discovery and access recovery. It stopped without a broader novelty survey. No agents or other threads were started.

### Primary source availability

| Source checked directly | Observed result and inspection limit |
| --- | --- |
| [Unwrite repository](https://github.com/yihao-qiao/Unwrite) and [README](https://raw.githubusercontent.com/yihao-qiao/Unwrite/main/README.md) | GitHub API and raw README returned HTTP 200. Repository metadata identifies MIT licensing. README describes factual and record-free forward rows. |
| [Unwrite v1](https://arxiv.org/abs/2612.04321v1) and [PDF](https://arxiv.org/pdf/2612.04321v1) | Both returned HTTP 200. PDF retrieval returned 1,055,429 bytes. Text extraction exposed the methods, multi-record limitations and cost tables. The HTML rendition returned HTTP 404. That failure does not make the paper unavailable. |
| [Pinned method mapping](https://github.com/yihao-qiao/Unwrite/blob/7690c408844eb132aae460dfd0c65280f2156b21/docs/method_to_code.md), [reproduction instructions](https://github.com/yihao-qiao/Unwrite/blob/7690c408844eb132aae460dfd0c65280f2156b21/docs/reproducing.md) and [data instructions](https://github.com/yihao-qiao/Unwrite/blob/7690c408844eb132aae460dfd0c65280f2156b21/docs/data.md) | Raw files returned HTTP 200. Inspected the documents, truncation functions and sequential tracker. Other runner files received targeted inspection, not a complete audit. No reproduction command ran. |
| [KVEraser v3](https://arxiv.org/abs/2606.17034v3), [PIE v2](https://arxiv.org/abs/2407.03157v2), [Leyline v1](https://arxiv.org/abs/2606.01065v1) | All abstract pages returned HTTP 200 and titles matching prior-art.md. This pass checked their identities and abstract-level mechanisms, not their full methods or all prior license and artifact claims. |
| [How Linear Attention Remembers](https://arxiv.org/abs/2609.33093), [Exact Record Omission in Delta Attention](https://arxiv.org/abs/2609.06872), [Subtract or Replay?](https://arxiv.org/abs/2607.27539v1) | References followed from Unwrite source and bibliography. All abstract pages returned HTTP 200 with matching titles. Full methods remain outside this pass. |
| [Exact Undo forum](https://openreview.net/forum?id=HnnGHnLbdU), [PDF](https://openreview.net/pdf?id=HnnGHnLbdU), [Cache Repair in Hybrid LLMs Has a History forum](https://openreview.net/forum?id=WCJL6grPLU), [PDF](https://openreview.net/pdf?id=WCJL6grPLU) | Forum requests returned HTTP 200 containing a browser verification page. Both PDF requests returned HTTP 403. The responses do not verify the claimed paper titles, authors or mechanisms. Keep these as unresolved prior-art leads, not excluded competitors or verified full papers. |

None of the four named arXiv works in prior-art.md proved invalid or hallucinated in this check. The two OpenReview identities remain unverified. Leyline's official code availability also remains unverified. The guessed checkpoint `fla-hub/gated-deltanet-1.3B-100B` is already marked unvalidated in model-backend.md and must not enter launch instructions. A failed retrieval alone does not prove a source is fabricated.

### Decisive Unwrite findings

The [pinned README](https://github.com/yihao-qiao/Unwrite/blob/7690c408844eb132aae460dfd0c65280f2156b21/README.md) says it keeps a second batch row that never read the tracked record. Its later forward computations therefore receive the counterfactual hidden states. A factual entry/exit difference cannot be substituted for that computation.

Sections 4.2 and 4.3 of the [paper](https://arxiv.org/pdf/2612.04321v1) state, "Short-convolution caches are kept as they are" and "Several records are tracked independently, one counterfactual row each." Section 4.5 limits untruncated exactness to a single deletion when other tracked records remain present. The [sequential tracker, lines 7 to 12 and 79 to 89](https://github.com/yihao-qiao/Unwrite/blob/7690c408844eb132aae460dfd0c65280f2156b21/unwrite/run_sequential_deletion.py#L7) explicitly describes interaction error and shifts the remaining rows by the same correction after a deletion. Multiple deletion and sequential baselines already exist.

The [truncation implementation](https://github.com/yihao-qiao/Unwrite/blob/7690c408844eb132aae460dfd0c65280f2156b21/unwrite/evaluate_linear_attention_tofu.py#L68) recognizes recurrent matrices, leaving convolution tensors untruncated. It uses eight oversampling columns and two power iterations, then truncates inside the captured subspace. This differs from exact per-matrix SVD and from one terminal projection of the true replay delta. Those three procedures need separate labels.

Published numbers below are from the paper's Table 27 on one H200, rank 32. They are not Emend measurements, do not use Emend's licensed checkpoint, and do not predict a 6 GB GPU result.

| Published model | Checkpoint MiB | Unwrite MiB per record between reads | Extra read ms/token at interval 64 / 256 | Delete after 1K tokens, replay / Unwrite ms | Delete after 16K tokens, replay / Unwrite ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| GDN 340M | 25.12 | 7.12 | 0.78 / 0.25 | 60.6 / 1.41 | 310.1 / 1.42 |
| GDN 1.3B | 50.25 | 14.25 | 0.90 / 0.24 | 68.5 / 1.42 | 1055.6 / 1.43 |

The advertised deletion speed excludes the earlier tracking work. Table 7 and Appendix F count additional forward rows, truncation and dense reading workspace. Compare total workloads, not the 739-fold deletion-latency headline. The [reproduction document](https://github.com/yihao-qiao/Unwrite/blob/7690c408844eb132aae460dfd0c65280f2156b21/docs/reproducing.md) specifies float32 runs. Its hybrid editor training requires at least 80 GB. That training is outside this assignment and the recurrent pilot.

## Output capacity before prediction

Use `delta(D) = teacher(D) - original`. The runtime injects a correction into fresh storage and sets every cursor to the exact retained-token length. Cursor values are derived metadata, never learned outputs. All 24 recurrent matrices and all 72 convolution buffers remain in the state schema.

Run these diagnostics on the accepted 32-context assay. Use eight contexts for calibration and retain the other 24 as exploratory evaluation. Questions use separate copies. At first use 512 source tokens, eight records and short questions. Expand toward the accepted 1,792-token source cap only after memory and task checks pass.

1. Inject the complete exact teacher delta once. This must recover teacher continuation within the replay tolerance and tests correction materialization independently of prediction. Compare every persistent field and cursor.
2. For each of the 96 recurrent head matrices, compute an exact terminal SVD of the true delta, one matrix at a time on CPU. Test ranks 1, 2, 4 and 8 with exact dense convolution deltas. Keep full teacher state as the reference. Measure absolute and normalized field errors, answer agreement, answer KL and interpreter accuracy.
3. Run recurrent-only and convolution-only corrections as explicitly incomplete diagnostic treatments. They identify sensitivity and cannot establish complete-state repair. Include deletion near the end of the source, where stale convolution buffers may matter most.
4. Measure `I(A,B) = delta(A union B) - delta(A) - delta(B)` by recurrent head and convolution buffer. Compare behavior from summed exact single-deletion deltas with behavior from the union teacher. A large matrix norm alone does not establish a useful interaction task.

Exact SVD is optimal for Frobenius error at a given rank. It is not an upper bound on answer quality among every possible rank-r repair. If these projections fail behaviorally, stop the proposed Frobenius-distillation mechanism at that rank. Do not claim a mathematical impossibility result. A successful terminal oracle also says nothing about factual descriptor sufficiency or Unwrite's repeated truncation trajectory.

### Try fixed bases for the smallest learned output

Before a network predicts arbitrary left and right factors, try fixed orthonormal bases per layer and head. Stream training deltas on CPU and accumulate `sum(delta @ delta.T)` and `sum(delta.T @ delta)`. Their leading eigenvectors define `Q[l,h]` and `P[l,h]`. The recurrent correction is `Q[l,h] @ A[l,h,D] @ P[l,h].T`, with `A` of shape `[r,r]`. The oracle coefficient is `Q[l,h].T @ delta(D) @ P[l,h]`. Convolution outputs remain dense residuals. Charge basis construction to training and its serialized tensors to the repair artifact.

First project true teacher deltas into those fixed bases. This is a second, stricter capacity test. It tests a shared directional subspace in addition to rank. Never select bases from calibration or test teachers. A small designated training prefix can supply bases before the learned pilot. Do not fit a separate basis to each evaluation example.

This representation makes the decoder linear in predicted coefficients. Summed additive coefficients stay inside exactly the same rank-r output space as pooled or joint coefficients. With arbitrary factors, summing two rank-r matrices can reach rank 2r. Summing factor arrays instead creates cross terms and is not additive repair. Neither shortcut is a controlled comparison.

If fixed bases fail while per-example SVD succeeds, identify shared directional capacity as the unresolved issue. One later alternative is a fixed left basis with unrestricted right coefficients. Another is freely predicted factors with a disclosed output-budget curve. Do not train a large set encoder to address a failed output representation.

The following arithmetic uses the [pinned config](https://huggingface.co/linear-moe-hub/Gated-Deltanet-340M/blob/c83bdada453cde56932f37be71338df22ca29b7d/config.json) and accepted FP32 recurrent/BF16 convolution schema. These are calculated payloads, not measured allocation peaks.

| Quantity | Calculated bytes |
| --- | ---: |
| All recurrent matrices | 25,165,824 |
| All convolution buffers | 589,824 |
| One complete state tensor payload | 25,755,648 |
| Three simultaneous complete states | 77,266,944 |
| Rank 1 / 2 / 4 / 8 FP32 factor pairs across all heads | 196,608 / 393,216 / 786,432 / 1,572,864 |
| Four 256-wide BF16 descriptor vectors | 2,048 per record, before metadata |
| Sixteen descriptors at the full 4 KiB cap | 65,536 |

Fixed basis storage has the same scalar count as the factor pairs. Add the coefficient array, dense convolution proposals, decoder weights and temporaries. At rank four the coefficient array has 1,536 scalars. Low-rank proposals do not shrink the full candidate state or eliminate original, prior and candidate overlap.

## One factual descriptor trial

Keep the current 4 KiB cap, including metadata. Capture four 256-wide BF16 vectors in the single factual read:

- A fixed linear sketch of all recurrent matrices immediately before the record.
- The same sketch immediately after the record.
- A fixed projection of mean final-layer factual hidden outputs over the record.
- A fixed linear sketch of the change in all convolution buffers across the record.

Use deterministic signed bucket projections with pinned seeds, dimensions, normalization and accumulation dtype. Compute projections in FP32 and store BF16 values. Freeze capture projections before teacher-based fitting. Compute boundary sketches while those states are live. Keep only bounded running sums for pooled hidden outputs. Do not retain a hidden-state stack or full vocabulary logits for every source token. Capture segmentation and reduction work count as preparation cost.

A concrete serialization trial uses little-endian integers, two 32-byte digests for source and capture policy, a version field, a bounded UTF-8 record ID, original ordinal and original half-open token span. With a two-byte version, two-byte ID length, at most 128 ID bytes, a four-byte ordinal and two eight-byte offsets, metadata occupies at most 216 bytes. Four vectors then use at most 2,264 serialized bytes. Reject longer IDs for this trial rather than truncate them. Account for the actual host representation too. A Python object's memory use is not its serialized byte count.

The network reads positions, lengths and deletion flags, not opaque record-ID strings or source hashes. The hashes validate provenance. Normalize positions against the original source length. All ordered rows remain available, including retained records. A projection over 96 matrices into 256 numbers is deliberately lossy. No source evidence establishes that this trial is sufficient.

Use the same capture path in training and inference. No raw tokens after capture, question text, answers, teacher deltas, counterfactual features or target-dependent capture enter the adapter. Teacher-derived fixed decoder bases are training artifacts, not per-example inference observations.

Cheap descriptor checks are zero vectors, shuffled descriptor-to-position assignments and a base-state-only predictor. Freeze each ablation's meaning before evaluation. If the model succeeds equally with shuffled rows, investigate whether the task or observation path bypasses the descriptors. Permit at most one declared descriptor revision after a failed pilot. Enlarging descriptors or adding layers creates a new observation manifest and requires recapture cost.

## Matched learned predictors

Use the same original-state features, descriptor table, output bases, convolution decoder, data, supervision and resource limits. Start with a 64-wide hidden representation. A shared head decoder receives layer/head identity and a bounded sketch of that original head. A shared convolution decoder predicts every buffer entry, grouped by layer and head. Measure its output capacity with the oracle before training. Avoid an independent large output network per layer.

| Predictor | Proposed computation and interpretation |
| --- | --- |
| Additive | Predict independent coefficient and convolution contributions for each deleted record, then sum them. A shared per-record network reads that record, original-state features and the same fixed factual summary of all rows. The factual summary is independent of the deletion mask. Other deletion flags never enter an individual contribution. There is no nonlinear decoder after the sum. |
| Pooled | Encode every row independently with its position and deletion flag. Sum the rows, include cardinality, then use a small nonlinear network to predict one joint coefficient array and dense convolution correction. This already models set interactions and is the first useful joint baseline. |
| Attention joint | Replace independent pooling with one 64-wide, four-head self-attention block over at most 16 descriptor rows. Use positions and deletion flags, then the same readout and output representation. Add this only after the pooled pilot. |

All three have permission to read the whole factual table. The additive decomposition restricts how deletion effects combine. Report that restriction rather than claiming identical information processing. Match trainable parameter counts within a declared tolerance, for example ten percent, by adjusting MLP width. Report actual parameters, preparation bytes and operation counts. Equal parameters do not imply equal compute.

For a stronger additive diagnostic, sum the pooled model's separately requested singleton outputs. It uses the same full factual input but no multi-deletion conditioning. Label its repeated calls and extra cost. Do not replace the primary additive training baseline with this diagnostic.

Do not train or evaluate an incrementally applied learned repair on the previously repaired state. Both transaction orders recompute from the original and union mask. Their agreement follows from this implementation and does not demonstrate learned incremental composition. Empty and repeated deletions bypass proposal under the existing runtime contract.

Begin with field-normalized state regression. Fix normalization and near-zero floors using training data only. Compute recurrent errors after reconstructing the matrices, not between nonunique factor coordinates. Report convolution loss separately. Add question KL only after usable, finite gradients into recurrent and convolution proposals have been demonstrated through the pinned chunk path. Freeze backbone parameters and keep eval behavior, with autograd enabled through student continuation. State-only training is an honest first result if question training exceeds local memory.

## Replay and Unwrite comparison

Full replay and checkpoint replay use the exact sealed retained token IDs and compacted cursor. Sweep checkpoint spacings of none, one, two, four and eight records on calibration data under the same total auxiliary-memory cap. For a cumulative edit, a checkpoint is valid only when its consumed retained prefix matches the target prefix. An original checkpoint after the earliest deletion is invalid even if the newest request is later. Count storing tokens, capture, invalidation, restoration and reconstructing later checkpoints.

The original-state control is required. Subtraction and transition propagation are optional mechanistic diagnostics when the pinned backend exposes the needed values. Do not add a large transition log or a new kernel solely to include them before the nearest baselines work.

Unwrite requires an explicit different observation permission. The accepted factual `_BaseObservation` and one-row factual capture cannot secretly contain record-free rows. Add only the baseline-specific preparation and borrowed observations needed for this one method. The private study runtime still owns every shadow state. The adapter still returns corrections. Teachers remain evaluator-only. Do not create a generic backend registry or let the adapter manage complete caches.

For this batch-one runner, advance each counterfactual row through the same pinned FLA model serially, skipping its tracked record and consuming the same later IDs. Charge every forward, transfer, truncation and stored row. This preserves the mechanism but changes released batched execution. Call it a batch-one Unwrite adaptation and make no claim to reproduce published timings. If this adaptation cannot be represented without violating ownership or observation isolation, retain a named compatibility gap rather than report a weak substitute as Unwrite.

Start with one tracked deletion, then a pair, then four. Once resource fit passes, track all eight pilot records, including records never deleted. A baseline that tracks only the future requested records has advance knowledge. It may be a labeled diagnostic, not the main workload competitor.

Use three distinct Unwrite tests:

1. Untruncated single-record tracking must agree with retained-token replay, including convolution buffers and metadata, within the numerical contract. This is the implementation gate.
2. Source-style independent and sequential compositions reuse single-record differences. Test both deletion orders, against the exact union teacher. Preserve the known multi-delete interaction limitation. Do not call the second deletion exact at full rank.
3. Truncated tracking uses the source's randomized projection and periodic recurrence, initially rank 32 and interval 64, with interval 256 as a bounded calibration alternative. Lower ranks 1, 2, 4 and 8 can form a matched-budget slice. Do not force rank four as its strongest baseline merely because the learned pilot starts there.

Keep counterfactual convolution buffers in full. For the independent fixed-snapshot diagnostic, summing complete singleton tensor differences from the original is well defined but may fail for joint deletions. The source sequential tracker also shifts remaining rows. Do not silently equate these procedures, especially after periodic truncation. Cursors are derived from each target, never formed by tensor subtraction.

KVEraser, PIE and Leyline require no implementation in this recurrent-only milestone. Their attention-cache mechanisms do not supply a compatible recurrent comparison. Unwrite's method mapping already includes a hybrid KVEraser pairing. Neither that pairing nor support for multiple deletion requests is a new contribution here.

## Gated execution order on a 6 GB GPU

These are future authorized implementation and experiment steps, not commands executed by this report. The run manifest should make each stage independently executable and retain failures. Do not invent a CLI before the coordinator's runner exists.

| Gate | Bounded run | Advance or stop condition |
| --- | --- | --- |
| Existing prerequisites | Loading, complete-state replay, numerical parity, task ability and cleanup evidence from the coordinator. | Stop if any required evidence is absent. Do not begin learning to compensate for a weak task or incorrect oracle. |
| Output representation | The 32-context assay, exact injection, SVD ranks 1/2/4/8, convolution diagnostics, union and singleton sums. Stream one teacher target at a time. | Advance only with behavioral headroom over unchanged state at a declared rank. If SVD succeeds but shared bases fail, change output capacity before predictors. |
| Descriptor and training plumbing | Eight training contexts, at most four masks each, one short question at a time. Overfit additive and pooled predictors for at most 200 updates each with the same budget. | Stop on broken gradients, graph retention, nonfinite states or failure to fit the tiny set. Fitting it establishes plumbing only. |
| Small learned comparison | First 64 training, 16 calibration and 32 exploratory test base contexts. At most four masks per context, cardinalities one and two. Limit each family to 1,000 updates and two predeclared learning-rate choices. Use one common seed initially. | Compare additive and pooled. Attention receives the same tuning budget only after their results and resource measurements justify it. Do not call this confirmatory evidence. |
| Planned larger pilot | Only after the small comparison passes, use the existing 512/64/128 proposal, at most four masks per base context. Add three paired seeds if measured time fits. | Hold out interaction topology and report cardinality four separately. Fix any later confirmatory sample size from measured variance. |
| Workload comparison | No-edit, one-edit and repeated cumulative-edit schedules. Two independent questions per selected revision. Include tuned replay and the bounded Unwrite adaptation. | Stop a cost claim if the best quality-matched replay dominates after preparation and fallback. Stop an attention-specific claim if pooled or additive matches it. |

Keep total source, question and answer length within 2,048 tokens. Start questions and answers at 32 tokens each, then increase only if the task requires it. The larger source budget remains at most 1,792 tokens with the reserved question and answer limits in experiment-plan.md.

Use one frozen model on device. Generate teachers under no-grad, detach, then release their device state before student backward. Keep at most one current teacher and a bounded host record. Replay teacher answers or logits in short chunks rather than retaining every vocabulary distribution. Reuse teacher targets across matched methods only through evaluator/training storage, never inference observations. No powerset of teachers is saved. Teacher work and actual evaluation peak remain reported.

Choose a device allocation ceiling before execution, below both available memory and 85 percent of physical VRAM, with at least 512 MiB left unused at admission. This is a proposed safety margin, not evidence of fit. Account for allocator reserve, compiler workspace, base/prior/candidate overlap, repair parameters, optimizer state, query graphs and teacher overlap. If a minimum forward or backward exceeds the cap, record the failure and stop that stage. Do not download another model, quantize the backbone, install a CUDA stack or allocate cloud hardware as an implicit recovery.

The [checkpoint metadata](https://huggingface.co/api/models/linear-moe-hub/Gated-Deltanet-340M/revision/c83bdada453cde56932f37be71338df22ca29b7d) directly reports 399,531,296 BF16 parameters. The calculated tensor payload is 799,062,592 bytes, about 0.744 GiB. This supports a preflight, not a training-fit claim. The [pinned FLA layer](https://github.com/fla-org/flash-linear-attention/blob/fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5/fla/layers/gated_deltanet.py) selects chunk mode with autograd enabled and updates all three convolution states. Its compatibility and gradients still need executed evidence.

## Required checks and claim limits

Before reporting a learned result, verify that proposal calls cannot access teachers, source tokens or questions. Verify original tensor fingerprints before and after descriptor capture, repairs, failed candidates and questions. Release all candidates, branches and partial allocations on error. Empty and repeated deletions must reuse accepted storage. Both edit orders use independent treatment scopes and the same cumulative-set identity.

Report all cases, including replay failures. Use interpreter accuracy, greedy replay agreement, teacher-forced KL in nats per answer token and field errors. Freeze the answer prefixes used for KL before comparison. Both continuations consume the same prefixes. Separate error caused by chunk versus step execution from repair error. Do not raise numerical tolerances after seeing repair failures.

Measure synchronized complete-workload wall and GPU time, CPU time, persistent bytes, transfers and actual peak memory. Count initial reading, descriptor capture, checkpoint capture, unsuccessful proposals, validation, correction materialization, query copies and fallback replay. Warm-up, compilation, teacher generation, training and tuning receive separate totals. Use matched event schedules, alternate treatment order and resample complete base contexts for paired uncertainty. One training seed cannot establish seed robustness.

The existing two-percentage-point quality and twofold GPU-efficiency targets are proposed continuation criteria. These small pilots cannot prove either threshold with adequate power. Choose later margins and sample sizes before opening confirmatory test data. A fallback calibrated without teachers can reduce failure cost, but it cannot certify semantic correctness. Comparing to a replay teacher at runtime makes that replay a runtime expense.

Stop the current descriptor mechanism if it cannot fit the small training set after output capacity passes, or if success needs counterfactual capture approaching Unwrite's computation. Stop a descriptor-storage advantage claim if stored information approaches replay's useful history. Stop a broad interaction claim if only independent-key controls succeed. Report failures on retained restatements, delayed repeated keys, larger deletion sets and held-out topology separately.

Any positive result is limited to approximate fixed-source deletion repair for this checkpoint, tokenization, observation budget, output representation and workload. It does not establish privacy erasure, semantic removal from retained repetitions, incremental composition, regenerated conversation correctness, new model-family compatibility or a serving system.

## Unresolved

- The permitted factual sketches may not determine a useful correction. Passing an output oracle does not resolve this.
- Shared bases may restrict directions too strongly even at an adequate per-example rank. The capacity tests must separate these causes.
- The pinned checkpoint and current FLA source have not been loaded together in this report. Local memory, latency and useful gradients remain unmeasured.
- A batch-one Unwrite adaptation needs explicit counterfactual observation and capture support within the private runtime. It cannot be hidden in the factual descriptor policy.
- Unwrite's published m-a-p checkpoints differ from Emend's licensed checkpoint. Same-checkpoint adaptation establishes a controlled new experiment, not reproduction of the published table.
- Both named OpenReview leads remain inaccessible and their identities remain unverified in this pass. Official Leyline source availability and a complete originality review are also open.
- The coordinator must set measured training time limits, exact fallback policy and numeric tolerances before expanding beyond the bounded pilot.
