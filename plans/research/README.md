# Implementation research

Use the approved architecture and begin with exact replay and complete state ownership. The source investigation found a checkpoint conversion requirement that must be checked before the first real-model study.

## Decisions

The Python core will seal original token blocks and derive revisions from cumulative deletion IDs. Runtime admission reconstructs supplied revisions and requests. Empty or repeated deletion preserves the accepted storage. Each question uses independent complete state. The [replay report](replay-evaluation.md) specifies the checks and scalar evidence needed to observe these rules.

The first replay study stops a treatment on its first failure. It performs no fallback or retry. It preserves actual accepted revisions, partial costs, primary and cleanup errors, and explicit skipped event rows. Workload, teardown and evaluation cost remain distinct. Unmeasured values do not become zero.

The pinned checkpoint uses a packed MLP projection. [FLA's split-projection change](https://github.com/fla-org/flash-linear-attention/commit/b48ca31d947479e4b64ff13f0ee5dcd0550dee99) provides the row mapping. Its extra `attn.D` parameters correspond to an [upstream removal of an unused parameter](https://github.com/fla-org/flash-linear-attention/commit/834989cc5367049face0f5818659666b0b8c5f4a). The coordinator independently inspected both patches and parsed the preceding complete layer class. The [backend report](backend.md) records the header hash, all 24 D payloads, proposed environment and cache semantics. A converter must account for every key and record these transformations. Packed-versus-split numerical checks and real forward execution remain required.

After replay works, the 32-context assay measures the frozen model's task ability. Correction injection and oracle rank trials follow a usable assay. Then test matched additive and pooled predictors before expanding the joint predictor. The [repair report](repair-baselines.md) explains why output capacity, descriptor sufficiency and learned prediction need separate evidence.

Unwrite's counterfactual read rows need an explicit baseline observation policy and full cost accounting. They cannot enter factual descriptors without disclosure. Compare complete workloads against tuned replay. Keep the source-reported published numbers separate from Emend measurements.

## Unresolved

No real model, CUDA environment or training result exists at this research milestone. Strict checkpoint conversion, dependency compatibility, complete-state behavior, numerical tolerance, local resource fit and task ability require execution. The checkpoint publisher's precise training checkout is not recorded.

The two OpenReview leads remain inaccessible. Their titles and mechanisms remain unverified in this pass. A later positive experiment still needs a final originality review. Support for multiple deletions alone does not establish a new contribution.
