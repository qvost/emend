# Emend architecture

Use an experiment-first runner for the first scientific result. Keep tensor ownership and edit acceptance inside a private runtime rather than exposing an interactive session to callers yet.

The source, replay runner and pinned inference backend are implemented. Bounded CUDA checks and a replay smoke have passed. Frozen task ability remains unresolved. Learned repair and training below remain proposals. See [execution evidence](execution.md) and [milestone status](../plans/README.md) for the tested scope. The [contract sketch](../sketch/contracts.pyi) records the broader intended interface.

## Problem

The experiment must distinguish useful state repair from replay, stronger observations, extra computation, and evaluator leakage. Its hardest invariants are complete state ownership, valid descriptors after repeated edits, independent questions, and identical retained-token semantics. A small interface should make those rules apply to every treatment.

Emend implements one recurrent-model experiment. Representation and learned-method gates depend on usable frozen task quality.

## Usage first

This example includes the proposed `LearnedJoint` method, which is not implemented. The existing package supports `FullReplay` through the same source and workload interface. Token records and questions are already tokenized fixtures.

```python
from emend import (
    Ask, Delete, FullReplay, LearnedJoint, RecordId,
    SealedSource, StudyPlan, Workload, run_study,
)

source = SealedSource.seal(
    prefix=prefix_with_one_bos,
    records=records_with_owned_separators,
    tokenization=tokenization_pin,
)
first = source.delete(source.base, frozenset({RecordId("overwrite-a")}))
second = source.delete(first.target, frozenset({RecordId("overwrite-b")}))
workload = Workload(events=(
    Delete(first), Ask(first.target, latest_value_query),
    Delete(second), Ask(second.target, retained_fact_query),
))
report = run_study(
    source=source,
    workload=workload,
    plan=study_plan,
    methods=(FullReplay(), LearnedJoint(artifact=repair_pin)),
)
```

A no-edit workload uses `Ask(source.base, query)` and measures preparation overhead. A repeated deletion creates a request whose prior and target identities are equal. Runtime validation still runs and is charged. Separate edit orders use independently owned treatment runs.

Expected answers and replay teachers belong to `StudyPlan.evaluation`, which is visible to the runner only. Method adapters receive a restricted factual observation. Passing a whole study plan to a learned adapter would violate this design.

## Module map

`context.py`, replay methods, inference state storage and the study runner are implemented. The table also records later descriptor, correction and training responsibilities.

| Module | Knowledge it owns | Interface and depth |
| --- | --- | --- |
| `context.py` | Token records, separator ownership, sealing, canonical revisions, deletion validation. | `seal` and `delete` hide token and revision bookkeeping. No tensor dependency. |
| `methods.py` | Observation policy, descriptor encoding, learned correction, and method artifacts. | A private `propose` seam accepts borrowed factual observations and returns a replay request or correction values. Adapters never own complete states. |
| `backend.py` | The selected FLA model, storage allocation and release, complete tensors and metadata, cloning, injection, kernel dispatch, and gradient-preserving readouts. | A treatment-scoped implementation registers allocations and performs storage operations for its runtime owner. One model does not justify a general backend registry. |
| `study.py` | Workload execution, one private runtime per treatment, state lifetimes, transactional acceptance, query branches, measurement, independent teachers, scoring, and reporting. | `run_study` concentrates the scientific protocol. The private runtime owns every complete state; teachers never enter an adapter. |
| `learning.py`, later | Bounded teacher streaming, optimizer and training objectives. | Added after replay and representation gates. It consumes the same inference observation definition rather than inventing another descriptor path. |

The study runtime calls a method adapter for a proposal and the backend for state operations. It supplies adapters with borrowed factual observations, never the backend or its allocation controls. Shared context types contain revision knowledge and do not add a forwarding stage. Dependencies point toward `context`; it never imports the runner or adapters.

```mermaid
flowchart TD
    Context[Sealed source and workload] --> Study[Study runner and private runtime]
    Study --> Method[Adapter proposes values]
    Study --> Backend[Backend state operations]
    Study --> Oracle[Independent replay and scoring]
```

## Current backend path

The [pinned GatedDeltaNet layer](https://github.com/fla-org/flash-linear-attention/blob/fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5/fla/layers/gated_deltanet.py) reads a layer cache, computes query, key, and value convolution outputs, advances the recurrent matrix, and updates the cache. Bounded runtime continuation checks cover the implemented inference path.

The chosen checkpoint has 24 layers. Every layer needs its FP32 recurrent matrix, three convolution buffers, and token count. The [cache implementation](https://github.com/fla-org/flash-linear-attention/blob/fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5/fla/models/cache_utils.py) does not make legacy conversion a deep copy. Single-token convolution inference can mutate its input buffer. The backend must allocate fresh cache objects and recursively clone all tensor fields for a query branch. A frozen dataclass around tensor references does not make those tensors immutable.

Grad-enabled execution selects the chunk path. The [fused recurrent backward](https://github.com/fla-org/flash-linear-attention/blob/fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5/fla/ops/gated_delta_rule/fused_recurrent.py) is unsupported. Freeze model parameters, keep evaluation behavior, and preserve gradients through injected state when training with question losses. Do not apply `no_grad` or `inference_mode` to that student continuation. PyTorch's [autograd notes](https://github.com/pytorch/pytorch/blob/main/docs/source/notes/autograd.md) explain why freezing parameters and disabling autograd are different operations.

## Revision and ownership rules

The sealed source preserves original token IDs, an immutable prefix, ordered stable IDs, and explicit delimiter ownership. Source identity binds those values and tokenization policy. An execution identity adds model, source-code, environment, and numerical pins.

A revision identity derives from source identity, semantics version, and sorted cumulative deletion IDs. Its retained length derives from the record ledger. Request order does not affect logical identity. A planned revision does not mean its candidate state passed runtime acceptance.

One private runtime owns each treatment. That private runtime owns the original state, descriptors, accepted state, candidates, question copies, and evaluator states. Each adapter borrows the original factual observation only during proposal. It returns a replay request or correction values, not a complete state. Its close operation cannot invalidate runtime-owned storage. See the [state ownership contract](ownership.md) for lifetimes and failure paths.

A learned proposal reads the unchanged original state and the full target deletion set. It never treats a previous corrected state or an old descriptor as the current history. The initial scope seals the source permanently. Appending after repair requires a later contract.

The runtime validates the expected prior revision, creates a separate candidate through the backend, checks its complete state and cursor, then adopts it. Rejection disposes of the candidate while preserving the prior accepted state. Successful adoption releases the superseded state unless it is the original anchor. Empty and repeated deletions retain the same state. Failed events retain their partial cost, and dependent events are marked skipped.

Every question uses a deep scratch copy that is released in a finally path, including after errors. Its question and answer tokens never enter the retained source. Treatment shutdown releases every remaining owned allocation and drops borrowed observations. The backend tracks partial allocations so failures before a handle returns can also be cleaned up. Durable inference snapshots detach their tensors. A training state preserves the graph through repaired fields. Python conventions do not enforce tensor immutability or ownership.

## Observation and correction contract

The first observation proposal contains the original full state and all ordered factual record descriptors. Each descriptor has a 4 KiB cap, including metadata. It records source identity, original span, capture policy, and bounded projections. A concrete encoding trial uses four 256-wide BF16 vectors for boundary-state projections, pooled factual outputs, and convolution changes, leaving room for metadata. Pin exact projections and layer aggregation before training.

The operator sees deletion flags and original positions. It does not read raw source text after capture, future questions, target answers, record-free teachers, or replay deltas. For a replay proposal, the runtime resolves retained original token IDs and charges their processing to the replay treatment. Different observation permissions are explicit. Learned comparators receive the same permissions and budgets.

A proposed joint network encodes descriptor rows with cross-record attention, combines that summary with projected base-state features, and uses shared per-head decoders to predict low-rank recurrent residuals. A shared per-layer decoder predicts dense convolution residuals. Sharing decoders avoids a separate large output network for every layer. Exact dimensions and parameter count remain design choices to measure. A nonlinear pooled-set comparator tests whether attention is necessary.

The byte budget for observations is distinct from correction capacity. Oracle low-rank projections test output capacity only. They cannot show that a compact factual descriptor determines the counterfactual correction. Approximation is part of the contract.

## Teachers, fallback, and cost

For a later learned comparison, the runner must create replay teachers in an evaluator-only type. Adapters must not receive that type, answer labels, or the evaluation plan. The reference must independently replay the exact retained tokens. Shared token fixtures need independent boundary checks so a single edit-construction bug cannot silently define both prediction and answer. The current frozen assay scores interpreter references; this teacher comparison remains uncollected.

A deployable fallback uses declared structural checks or a calibration-frozen score. Neither certifies semantic correctness. Runtime replay, including failed proposals before it, is charged. A teacher comparison may score results offline, but cannot secretly decide when the inference method falls back.

Measure each treatment from original reading to its final answer. Count original and accepted states, candidate states during transactions, descriptors, stored tokens, checkpoints, repair parameters, scratch queries, transfers, and kernel workspaces. Teacher storage also contributes to actual evaluation peak memory. Separate it only in a clearly labeled deployment estimate. Startup and warm workload results remain distinct.

## Design decision

An experiment-first runner owns the study protocol because the immediate consumer is a controlled comparison. An interactive session design contributes transactional candidate adoption and independent query storage. The 4 KiB descriptor cap is a provisional encoding trial that still needs a capacity check.

Shared domain types and validation belong in `context.py` to avoid cyclic imports. The public interface accepts pinned study configuration and keeps backend construction private. Method adapters share the measured execution path without owning complete states or seeing evaluator-only information.

One runtime concentrates acceptance, query isolation, measurement, and oracle separation. A general backend registry adds no required capability for the first model. A public interactive session can follow if the experiment establishes a useful repair method.

## Tradeoffs and next step

Keep the original state and descriptors to maintain valid cumulative inputs, accepting their memory cost. Accept approximate corrections and explicit fallback. Keep the first runner synchronous and batch one. Defer public sessions, server protocols, SDKs, concurrency, and additional model families.

The replay path and bounded ownership checks are complete. Establish frozen task quality before representation or learning work. Descriptor sufficiency, useful gradients, training resource fit, and an advantage over simple baselines remain experimental questions.
