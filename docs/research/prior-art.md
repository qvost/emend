# Editable LLM inference. Prior art and claim boundaries

Research cutoff 2026-12-11. Prepared from primary papers, selected source files, repository metadata and one adapter metadata endpoint. No model downloads, execution, training or implementation took place. Public source revisions are retained in [the source inventory](../sources.json). Paper PDFs, upstream source copies, and model weights are not redistributed in this package.

## Recommendation

Study **approximate, interaction-aware repair of frozen recurrent model state after several interior context deletions, using bounded descriptors instead of one counterfactual forward row per deletable record**. The initial result must include total ingest, storage, repair and continuation cost at matched answer quality against replay and Unwrite.

The defensible contribution would be a representation and operator that generalize to unseen combinations of interacting deletions. Multiple edits, low-rank corrections, frozen-model editing and combined recurrent plus attention repair already have close precedents. None alone establishes novelty.

Start with a purely recurrent model. A hybrid extension must repair recurrent matrices, short convolution buffers, attention slots and positional metadata. Correcting only the recurrent matrices does not establish equivalence to an edited-prompt replay.

## Exact semantic target

Let `x` be the already consumed token sequence, `D` a set of disjoint record intervals, `edit_D(x)` the concatenation of retained tokens, and `F_theta` the complete inference-state transition of a frozen model. The reference is:

`S_ref = F_theta(S_empty, edit_D(x))`

The repair returns an approximation to this state, followed by ordinary continuation from the same model. Later retained tokens are fixed, even when their meaning depends on deleted material. Their hidden states are recomputed in the reference. Generated messages already present in `x` remain literal retained tokens. This target does not regenerate the historical trajectory, reverse external actions, remove meaning copied into retained text or claim privacy erasure.

Token positions must follow the retained sequence. Define edits at token boundaries first. Retokenizing a concatenated text string can change tokens at a deletion boundary and produces a different reference. Report state error, held-out continuation distribution error and task behavior separately. Kernel scheduling and floating-point differences mean a numerically matched replay is the appropriate oracle, rather than a universal bitwise equality requirement.

## Verified primary-source record

The research pass inspected the Atom API response and recorded its publication and update timestamps below. Publication and version-update timestamps are metadata, not inferred from identifier prefixes.

| Work and inspected version | Published | Version updated | Inspection depth |
|---|---|---|---|
| [Unwrite: Deleting Records from Linear Attention Memory without Replay, v1](https://arxiv.org/abs/2612.04321v1) | 2026-12-02 | 2026-12-02 | Full methods, experiments and relevant appendices; selected public implementation and reproduction docs |
| [KVEraser: Learning to Steer KV Cache for Efficient Localized Context Erasing, v3](https://arxiv.org/abs/2606.17034v3) | 2026-06-15 | 2026-09-29 | Full methods and limitations; selected cache, model and runtime implementation; adapter metadata |
| [Let the Code LLM Edit Itself When You Edit the Code, v2, PIE](https://arxiv.org/abs/2407.03157v2) | 2024-07-03 | 2025-03-04 | Paper methods and experiments; public release README and attention splice implementation |
| [Leyline: KV Cache Directives for Agentic Inference, v1](https://arxiv.org/abs/2606.01065v1) | 2026-05-31 | 2026-05-31 | Paper methods, mode contracts and artifact statements; no public implementation verified |

All four inspected versions precede the cutoff. Leyline's May 31 metadata is consistent with its PDF header despite the `2606` identifier.

## Capability and reference matrix

| Method | Native operation and state | Suffix treatment and reference | Exactness boundary | Work and retained information |
|---|---|---|---|---|
| Unwrite | Record deletion in recurrent models; hybrid variants; independent and sequential multi-record experiments already exist | Counterfactual model rows skip one record, then consume the same later tokens through the model's complete forward computation | Untruncated single-record recurrent state matches replay. Rank truncation approximates it. Independently tracked deletions drop interactions. Borrowing factual hybrid suffix KV leaves contamination; tracking counterfactual KV costs more | Each tracked record adds a forward row during reading. Stored differences are truncated. Count this continuing ingest work and hybrid KV storage |
| KVEraser | One contiguous erased span, replaced by a learned length-preserving KV steering block | Original suffix KV is retained. Clean edited-prompt answers supervise a teacher-forced continuation loss | Functional answer approximation. It does not reconstruct the complete clean suffix cache or prove deletion from retained information | Eraser reads prefix cache and erased-span tokens. Local steering construction avoids suffix reconstruction; erased slots remain as surrogate slots |
| PIE | Insertion, deletion and replacement in RoPE attention caches | Encode changed content, reuse later cached states and correct their key positions | Positional correction does not undo old content's influence on retained suffix values and hidden states | Keeps ordinary per-token KV. Work includes changed-token computation and downstream key rotation; it is not a recurrent-state repair method |
| Leyline AMORTIZE | Multiple non-overlapping span directives, including replacement; MLA-focused implementation | Reindex and rotate positional key component, preserve downstream content components and values | Contract preserves prior attention influence. It does not match informationally clean edited-prompt replay | Reuses suffix cache, plus replacement prefill and positional updates |
| Leyline FORGET | Same directive abstraction with stronger semantics | Prefix-trimmed re-prefill after edit | Its replay route is the relevant clean-reference mode | Pays recomputation after the earliest invalidated prefix boundary |

Sources are Unwrite Sections 3, 4, 5.2, 5.3 and Appendix C; KVEraser Sections 4 and 6; PIE Section 3; Leyline Sections 3.1 to 3.4 and mode-routing appendices. The suffix is a fixed token sequence in these cache comparisons. KVEraser's teacher forcing refers to training on the clean answer, not to regenerating historical suffix messages.

Decisive limits appear explicitly in the papers:

- Unwrite Section 6: "records are tracked independently, and deleting several of them drops their interaction."
- KVEraser Section 6: "We consider only a single contiguous span; repeated erasing for multiple disjoint spans remains unstudied."
- Leyline Section 3.1: "The AMORTIZE-mode contract is positional, not informational".

Unwrite Section 5.3 already evaluates several deletions. Its explicit future-work statement concerns joint tracking that captures interactions. We must describe a new mechanism and result beyond that stated follow-up.

## Code, checkpoints and licensing evidence

Licenses below describe inspected files or model metadata. Source-code licenses do not establish the licenses of every dependency, dataset or backbone checkpoint.

### Unwrite

[Public code at inspected commit `7690c408844eb132aae460dfd0c65280f2156b21`](https://github.com/yihao-qiao/Unwrite/tree/7690c408844eb132aae460dfd0c65280f2156b21), MIT LICENSE. The README and [`docs/method_to_code.md`](https://github.com/yihao-qiao/Unwrite/blob/7690c408844eb132aae460dfd0c65280f2156b21/docs/method_to_code.md) identify truncation and deletion functions in `evaluate_linear_attention_tofu.py`. `run_multi_record.py` constructs replay references and evaluates retained and deleted records. The release includes sequential-deletion runners.

Important overlap. That mapping also identifies an existing **Qwen3.5 KVEraser editor and its pairing with Unwrite** through `hybrid_kveraser.py`, `train_hybrid_kveraser.py` and `run_hybrid_kveraser_unwrite.py`. Those three implementation files were not read here. Their documented existence and the paper's Section 5.2 result are sufficient to rule out claiming the pairing itself as new.

Pinned backbone IDs and revisions are available in [`docs/data.md`](https://github.com/yihao-qiao/Unwrite/blob/7690c408844eb132aae460dfd0c65280f2156b21/docs/data.md):

| Backbone ID | Pinned revision |
|---|---|
| `m-a-p/340M-20B-GLA-pure-baseline` | `c59b1ec11520f15c69c8db04b596bd1ec9ed32ae` |
| `m-a-p/340M-20B-GatedDeltaNet-pure-baseline` | `14661a98768e1f5d5493ff7b18f2d6809717a4c8` |
| `m-a-p/1.3B-100B-GatedDeltaNet-pure` | `930ed6ae4ac629c86cb9855bb3dcb0a0974a29aa` |
| `Qwen/Qwen3.5-4B-Base` | `57370f0ea82c3cca33558a95212e032c344e5fd5` |
| `Qwen/Qwen3.5-4B` | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |
| `Qwen/Qwen3.5-9B-Base` | `68c46c4b3498877f3ef123c856ecfde50c39f404` |

These are verified reproduction-document identifiers. Their remote weight files and individual weight licenses were not independently inspected or downloaded. Unwrite is an inference procedure, so an additional trained Unwrite checkpoint is not necessary for its recurrent baseline.

### KVEraser

[Code at `f6209d4d7a34a05c738d2ed9d005ee08808ddfdc`](https://github.com/Graph-COM/KVEraser/tree/f6209d4d7a34a05c738d2ed9d005ee08808ddfdc). The complete LICENSE file contains Apache License 2.0 terms. GitHub's license classifier returns `NOASSERTION`, so that classifier is not the basis for the license description.

The [released adapter](https://huggingface.co/Graph-COM/KVEraser) exists. The [model metadata endpoint](https://huggingface.co/api/models/Graph-COM/KVEraser) reports revision `4eefcba83a8956e257e8253d891c1a3fe29dbd2c`, creation and last modification on 2026-10-23, base model `Qwen/Qwen3-8B`, adapter relation and `apache-2.0` card metadata. Its file list contains `adapter_model.safetensors`. We verified metadata availability, not weight validity or reproduced performance.

The paper additionally evaluates Llama-3.1-8B-Instruct. The public release inspected here is centered on Qwen3-8B. In [`cache.py`](https://github.com/Graph-COM/KVEraser/blob/f6209d4d7a34a05c738d2ed9d005ee08808ddfdc/kveraser/cache.py), the in-place fast path explicitly requires native Qwen3 dynamic caches. It is not a drop-in recurrent baseline. `runtime.py` shares one backbone during evaluation, while its training path loads a frozen generator and an eraser backbone. Account for the actual chosen path.

### PIE

[Code at `b1cd08eb494c51905c6f34797458adf7f78289c6`](https://github.com/zhenyuhe00/PIE/tree/b1cd08eb494c51905c6f34797458adf7f78289c6), MIT LICENSE. The release describes itself as minimal insertion-experiment reproduction code. In [`my_modeling_llama_recomputedynamic.py`, lines 513 to 514](https://github.com/zhenyuhe00/PIE/blob/b1cd08eb494c51905c6f34797458adf7f78289c6/my_modeling_llama_recomputedynamic.py#L513), new keys are concatenated with rotated old suffix keys, and suffix values are reused. The paper evaluates DeepSeek-Coder 1.3B, 6.7B and 33B with additional CodeLlama experiments. No trained editor checkpoint is required, but the release does not establish a complete production implementation of every paper operation.

### Leyline

The paper evaluates DeepSeek-V2-Lite, JoyAI-LLM Flash, GLM-4.7-Flash and Moonlight-16B-A3B. Appendix T says code will be released on de-anonymization. An artifact statement also describes an Apache-2.0 patch. No concrete public source repository was verified. Treat code availability and deployability as unresolved, and use the described AMORTIZE algorithm as a positional comparator rather than claim a reproduced official baseline.

## Descriptor information is a hard constraint

An operator receiving only the current state, edit identifiers and compact descriptors can recover the exact reference only if those inputs determine it. If two histories yield identical operator inputs but different edited-reference states, the operator receives the same input for both and cannot return both correct states. This is a necessary sufficiency condition, not a new impossibility theorem proved for every named model.

Lossy sketches and noninvertible recurrent updates make that condition a concern. Later hidden states and gates depend on the original record. A record's entry and exit state difference does not generally determine its later counterfactual effect. Unwrite addresses this by continuing full counterfactual forward computation.

The architecture must declare exactly which information the repair sees. Does it read only descriptors for deleted records, all ordered retained-record summaries, retained token text, or checkpoints? Consuming all summaries makes repair cost depend on total records. Reading suffix tokens is partial replay. Both may be useful, but their cost must be included. Storing a descriptor that encodes an entire record is not constant information independent of record length.

A learned repair therefore needs an approximation contract and a replay fallback. A confidence score is not a correctness certificate. Calibrate it on held-out families and report silent failures, unnecessary fallbacks and effective workload cost.

## Mandatory baselines and fair comparison

1. **Exact edited-token replay from the latest valid checkpoint.** Share the unchanged prefix. Tune checkpoint spacing under the same total memory budget. Include checkpoint capture, storage and transfer. Compare against fresh replay too, but do not make it the sole exact baseline.
2. **Unwrite on the same recurrent checkpoint.** Include its published independent multi-deletion and sequential variants, plus an untruncated diagnostic. Count every extra forward row during ingest, truncation and descriptor storage, repair and subsequent decoding. Its deletion latency alone is not the cost comparison.
3. **Matched additive learned repair.** Same observations, capacity budget, supervision and training data as the proposed set method. Compare joint correction with summed single-edit corrections and sequential applications. This isolates interaction modeling from better data or a larger repair network.
4. **KVEraser where applicable.** Use the released Qwen3-8B adapter for its native single-span track. For a hybrid extension, include the documented Unwrite pairing and an explicitly labeled adaptation to repeated spans. Adaptation quality and compute must be reported. Do not present the Qwen3 fast path as supporting a recurrent cache.
5. **Cheap structural edits.** PIE-style deletion and key-position correction, and Leyline's AMORTIZE semantics, are useful attention diagnostics. Keep the semantic difference visible. Neither is a clean-state oracle. Recurrent-only subtraction and propagation are inexpensive diagnostics from Unwrite.

Report a quality versus total-cost curve, with the same checkpoint, prompts, tokenization, hardware, precision, batching and allowed auxiliary memory. Include ingest with zero future edits, occasional edits and repeated edit sessions. Count state copies, synchronization, calibration probes, replay fallbacks and descriptor refresh after an edit. Report prefill, incremental reading, edit latency, post-edit first token and continuation separately as well as the total.

## Falsification before training

First establish whether the chosen state representation can express useful repair at the proposed memory budget. Compute full replay teachers, then oracle state-difference approximations at several correction budgets. Include short convolution buffers. If an oracle correction cannot preserve held-out behavior, fitting a network to the same representation will not fix its representational limit.

Next compare observations of increasing information content, such as deleted-record summaries, summaries of the whole ordered context, and checkpoint plus suffix replay. This distinguishes missing information from poor learning. Residual matrix rank by itself is not enough. Test unseen queries that probe retained facts, overwritten facts and relations among records.

Training and evaluation splits should separate content templates and interaction structures. Hold out deletion cardinalities, order, spacing, dependency depth and context length. Include later records that quote or override earlier ones, repeated keys, disjoint records, dependent tool outputs and multiple edit rounds. Preserve later literal text in the oracle.

Reject the proposed descriptor mechanism if it only succeeds on independent records, cannot beat matched additive repair on interacting sets, requires shadow forwards approaching Unwrite's cost, needs descriptors approaching replay storage, or loses its cost advantage once quality-matched fallbacks are included. The project remains viable only if the full workload comparison supports a useful advantage.

## Remaining novelty and reproduction gaps

- A successful set-conditioned mechanism would address a stated Unwrite limitation. That relationship must be explicit. Batching deletions or training on larger spans alone is insufficient.
- Exact Undo and Cache Repair in Hybrid LLMs Has a History were discovered in the earlier research. Their full OpenReview papers were inaccessible with HTTP 403. They remain abstract-level novelty threats, not fully checked baselines. Do not claim their mechanisms have been excluded.
- Broader recurrent editing and linear-attention architecture literature still needs a final novelty search around the exact proposed mechanism after its inputs and operator are specified.
- Backbone weight licenses, runtime compatibility, hardware memory requirements and performance reproduction remain unverified. Public source and metadata establish a starting point, not a working installation.

No numerical success thresholds or empirical repair gains in this document are claimed as achieved by Shaligram Labs.
