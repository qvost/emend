# Editable inference glossary

| Term | Meaning |
| --- | --- |
| Token record | A stable record ID and its original token IDs. Its declared separator belongs to that record. |
| Sealed source | An immutable prefix and ordered token records under a pinned tokenization policy. |
| Source identity | Content identity that binds source tokens, ordering, record IDs, tokenization, and source semantics. |
| Execution identity | Identity that also binds model, backend, environment, and numerical policies for an execution. |
| Base observation | The original factual state and descriptors captured during its read. It contains no record-free teacher state. |
| Deletion set | Stable IDs omitted from the original source. The first experiment permits cumulative deletions only. |
| Revision | A sealed source plus its canonical cumulative deletion set. Logical identity is independent of request order. |
| Complete state | All persistent recurrent matrices, convolution buffers, and cursor metadata needed for continuation. |
| Snapshot | An owned, immutable complete state. A shallow cache conversion is not a snapshot. |
| Treatment | One method's independently executed workload, with its own states and measured costs. |
| Query branch | An independent state copy consumed by one question and its generated answer. |
| Descriptor | A bounded factual summary of an original record and its surrounding computation, bound to its source. |
| Repair | An approximate mapping from a base observation and deletion set to a complete edited state. |
| Repair proposal | A proposed correction for a revision that has not been accepted. |
| Candidate state | A separately materialized complete state awaiting validation and adoption. |
| Replay | Reading the exact retained token IDs again under the same frozen model and declared numerical policy. |
| Replay oracle | Offline replay used for targets and scoring. It cannot silently guide the inference method. |
| Runtime fallback | Replay triggered by a declared deployable policy. Its full work counts toward inference cost. |
| Representation ceiling | An offline diagnostic that compresses the true replay correction into the proposed correction format. It does not measure descriptor sufficiency. |
| Whole workload | Original reading, preparation, all edit attempts, fallbacks, state copies, questions, and decoding. |

Architecture uses the terms module, interface, depth, seam, adapter, leverage, and locality. An adapter changes behavior at an interface. The initial method adapters are replay and learned repair. A single selected model does not justify a general multi-backend framework.
