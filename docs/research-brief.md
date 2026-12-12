# Emend research brief

Prepare an experiment that tests whether a frozen recurrent LLM can revise its memory after several interacting record deletions at lower total cost than replay. Start with a small, licensed model and a replay oracle before training a repair operator.

This research plan was prepared on 11 December 2026. Emend now implements the Python source, replay runner, pinned inference backend and frozen assay under the [ownership contract](ownership.md). Bounded CUDA compatibility, continuation, storage and replay checks pass. Frozen task ability is under evaluation. Representation and learned repair remain gated on that result. See the [execution record](execution.md) for measured evidence.

## The first claim

For one immutable source snapshot, learn a joint correction from the original factual state, bounded record descriptors, and a cumulative deletion set. Match the behavior of the same frozen model rereading precisely the retained token IDs. Compare against tuned checkpoint replay, Unwrite, matched additive repair, and a simple pooled-set repair.

The proposed advantage is interaction-aware correction without maintaining a separate counterfactual forward execution for every editable record. Multiple deletions, learned cache erasure, and hybrid repair already have close precedents. [Unwrite's implementation](https://github.com/yihao-qiao/Unwrite/blob/7690c408844eb132aae460dfd0c65280f2156b21/docs/method_to_code.md) already includes multi-record, sequential, and hybrid experiments.

This is approximate state repair. A retained record that repeats removed information remains in the reference. The first experiment does not regenerate earlier conversation, undo tool actions, edit weights, or establish privacy erasure. Insertions, replacements, appending after repair, and hybrid attention are later research decisions.

## Proposed method

During the original read, capture compact projections at record boundaries and pooled factual features. Account for their computation and exact stored bytes. Descriptors carry their original source identity and never claim to describe an edited history.

A joint encoder reads the ordered descriptor table, deletion flags, and features of the original state. It predicts low-rank residuals for the recurrent matrices and dense residuals for the smaller convolution buffers. The rank, descriptor format, and byte budget are experimental choices. The initial sketch proposes a 4 KiB descriptor cap per record and ranks 1, 2, 4, and 8. These values need a representation-capacity check, not an assumption that they are sufficient.

Each later deletion is evaluated from that same original state using the complete cumulative deletion set. Questions run on independent state copies. This keeps descriptors valid and avoids accumulating corrected states in the first experiment. Order agreement follows from the shared input by construction. It is not evidence that an incremental repair operator learned compositionality.

First measure how well an oracle low-rank correction can preserve behavior. If that representation fails even with the true replay delta, stop or change it before learning. An adequate output representation still does not establish that the permitted descriptors contain enough information to predict it.

## Starting backend

| Selection | Status |
| --- | --- |
| Python research core | Accepted by the user. |
| `linear-moe-hub/Gated-Deltanet-340M` | Model card declares Apache 2.0. Pinned to `c83bdada453cde56932f37be71338df22ca29b7d`. |
| FLA implementation | MIT source pinned to `fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5`. |
| Model loading and dependency compatibility | Bounded CUDA loading and numerical checks pass with the resolved environment and inventoried conversion. |
| State ownership and gradients | Complete state cloning, continuation and storage checks pass. Gradient checks remain pending. |
| Repair quality, speed, training fit, and originality | Unestablished. |

The checkpoint name says 340M. Its metadata records 399,531,296 parameters. Calculated BF16 weight storage is 799,062,592 bytes. Its complete batch-one cache has approximately 24.56 MiB of tensors. Neither number measures runtime peak memory. See the [backend investigation](research/model-backend.md) for evidence, exact layouts, mutation hazards, and dependency constraints.

Python gives the experiment access to the inspected model implementation, state tensors, gradients, and baseline code. Compiled kernels perform the tensor computation. A separate TypeScript or Rust runtime adds work before the scientific result exists. Revisit deployment languages only when a measured integration need appears.

## Read the package

| Document | Decision it supports |
| --- | --- |
| [Architecture](architecture.md) | Module ownership, two designs, caller usage, state flow, and synthesis. |
| [State ownership](ownership.md) | Original-state borrowing, candidate adoption, rollback, question cleanup, and teardown. |
| [Experiment and implementation plan](experiment-plan.md) | Ordered gates, resource preflight, measurements, and stop conditions. |
| [Domain glossary](../GLOSSARY.md) | Stable names for records, revisions, descriptors, and replay. |
| [Typed contract sketch](../sketch/contracts.pyi) | Proposed Python interface. Declarations only, with no implementation. |
| [Example run manifest](../sketch/run.example.json) | Proposed choices and unresolved fields. This is not an executable configuration. |
| [Source inventory](sources.json) | Model, source, and paper revisions, inspection scope, and unresolved compatibility. |
| [Prior-art investigation](research/prior-art.md) | Method comparisons, licenses, novelty threats, and baseline applicability. |
| [Backend investigation](research/model-backend.md) | Persistent state, cloning, kernel dispatch, and gradient paths. |
| [Evaluation protocol](research/evaluation.md) | Token semantics, leakage controls, workloads, statistics, and a proposed pilot. |

The interface sketch includes later descriptor and learned-method contracts. The implemented package supports sealed source revisions, `FullReplay` studies and the frozen assay. The [implementation status](../plans/README.md) records the tested scope.

## Unresolved

The selected checkpoint is a base language model. Its record-task ability remains an open gate. The locked environment and bounded inference checks establish the tested backend path. Descriptor sufficiency, useful gradients and training fit remain unresolved. Full methods for two previously discovered OpenReview threats remain inaccessible, as recorded in the prior-art investigation. No claim of universal originality is supported.
