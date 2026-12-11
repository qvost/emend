# Frozen model and state backend

Prepared 2026-12-11. Source inspection only. No models were loaded, weights downloaded, dependencies installed, training run, or tests executed.

## Recommendation and execution gate

Start with **`linear-moe-hub/Gated-Deltanet-340M`** at revision **`c83bdada453cde56932f37be71338df22ca29b7d`**. Despite its name, Hugging Face records 399,531,296 parameters, all stored as BF16. The model card declares Apache 2.0 and says it trained on 15B SlimPajama tokens. It is a base language model. Its ability to answer the proposed memory tasks remains unmeasured.

Use FLA source at **`fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5`**, committed 2026-12-10. The code is MIT licensed. This is a reproducible source selection, not a verified model loading environment. The checkpoint config records Transformers 4.47.1, whereas current source requires Transformers >=5.6.2,<6. Checkpoint loading, key compatibility, tokenizer behavior, kernel execution on the target GPU, and numerical parity must pass before research measurements. Do not interpret an old `transformers_version` config field as a dependency pin.

Primary evidence:

- [Pinned checkpoint config](https://huggingface.co/linear-moe-hub/Gated-Deltanet-340M/blob/c83bdada453cde56932f37be71338df22ca29b7d/config.json).
- [Pinned model card and declared license](https://huggingface.co/linear-moe-hub/Gated-Deltanet-340M/blob/c83bdada453cde56932f37be71338df22ca29b7d/README.md).
- [HF metadata](https://huggingface.co/api/models/linear-moe-hub/Gated-Deltanet-340M), captured locally with revision, dates, file list and safetensors parameter metadata. Last modified 2025-03-18.
- [Pinned source commit](https://github.com/fla-org/flash-linear-attention/commit/fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5).
- [Source license](https://github.com/fla-org/flash-linear-attention/blob/fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5/LICENSE).

## Why this checkpoint is purely recurrent

The pinned config has `model_type="gated_deltanet"`, `architectures=["GatedDeltaNetForCausalLM"]`, `attn=null`, 24 layers, hidden size 1024, four heads, head dimension 256, `expand_v=1`, and `use_short_conv=true`. There are no configured standard attention layers. The model constructor calls `get_attention` for each layer and uses GatedDeltaNet when it returns None. No growing attention KV cache is required. MLPs and normalization add no persistent cache tensors for this configuration.

Relevant implementation was inspected end to end for the GatedDeltaNet layer and model classes, cache classes, generation mixin, configuration class and state helper functions. For the 46 KB convolution kernel file, inspection covered the full `ShortConvolution` class, forward/backward wrappers and initial-state gradient path. Individual Triton kernels were not audited in full. The generic model forward and logits path were inspected. The [source inventory](../sources.json) retains public revisions and hashes of selected inspected files.

## Exact state contract

After nonempty input, each of the 24 layers must contain:

| State | Shape for batch one | Required dtype | Meaning |
| --- | --- | --- | --- |
| `recurrent_state` | `[1,4,256,256]` | FP32 | Value-first `[batch,head,V,K]` recurrent matrix |
| `conv_state[0]` | `[1,1024,4]` | Input activation dtype, initially BF16 | Query projection history |
| `conv_state[1]` | `[1,1024,4]` | Input activation dtype, initially BF16 | Key projection history |
| `conv_state[2]` | `[1,1024,4]` | Input activation dtype, initially BF16 | Value projection history |
| Per-layer token count | Integer | Integer | Number of consumed input tokens |

`attn_state` and `ffn_state` must be absent or None for this checkpoint. A fresh empty cache may have no layers. After initial consumption it must have exactly 24 initialized layers. Reject unrecognized nonempty state fields rather than silently discarding them.

The layer passes `state_v_first=True` to both recurrence kernels. The fused recurrent kernel explicitly allocates FP32 final state. The chunk implementation delegates to `chunk_gated_delta_rule_fwd_h`, which also explicitly allocates FP32 final state in either layout. Its intermediate per-chunk `h` buffer uses key dtype and is not interchangeable with the final FP32 recurrent cache. Preserve the dtype of every persistent field when cloning or serializing. Do not cast the whole cache to the model weight dtype.

The convolution state includes kernel width four, not width three. `ShortConvolution.forward` documents `[N,D,W]`, and the state update allocation uses exactly `W`. State represents pre-activation projected inputs needed by the next convolution. Keep the full returned buffer rather than reconstructing it from hidden outputs.

The complete cache occupies 25,755,648 tensor bytes, approximately 24.56 MiB, under the shapes and BF16 activation assumption above. This is a calculation, not a runtime measurement. It excludes allocator overhead, scratch tensors, descriptors, repair parameters and saved activations.

Sources:

- [Layer forward, state retrieval, kernel dispatch and cache update](https://github.com/fla-org/flash-linear-attention/blob/fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5/fla/layers/gated_deltanet.py).
- [FP32 chunk final state allocation](https://github.com/fla-org/flash-linear-attention/blob/fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5/fla/ops/common/chunk_delta_h.py#L649).
- [FP32 fused recurrent allocation](https://github.com/fla-org/flash-linear-attention/blob/fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5/fla/ops/gated_delta_rule/fused_recurrent.py#L226).
- [Convolution state and autograd implementation](https://github.com/fla-org/flash-linear-attention/blob/fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5/fla/modules/causal_conv1d/ops.py#L1119).

## Update timing, mutation and positions

For an input segment of length T, every layer computes convolution outputs and final convolution buffers, applies the recurrent kernel, then updates that layer's cache with `offset=T`. That cache represents all T input tokens already consumed. The LM head produces logits predicting subsequent tokens. The cache update happens before output normalization and projection, but those operations introduce no additional persistent state.

The new `FLACache` tracks tokens separately per layer. A correct restore must reconstruct every layer's `_seen_tokens`, state dictionary and initialization metadata, not only the cache's top-level counter. Once a segment finishes, all layer lengths must equal the adapter cursor. After exact replay with records removed, set the cursor to the number of retained tokens consumed. Do not leave the original length while replacing tensors with the shorter replay state.

The selected pure recurrent layer has no positional embedding or RoPE branch. Nevertheless, cursor and tokenizer consistency remain part of the experiment. `max_position_embeddings=2048` is in config; it does not establish validated quality beyond that length. Start within that context size. Use a single, pinned tokenization policy, add BOS once and retain exact token boundaries for record edits. Separately tokenizing and concatenating records can differ from tokenizing the whole text, especially with `add_prefix_space=true`. The oracle and repair evaluation must use identical token IDs.

Two source facts make naive snapshots unsafe:

1. `ShortConvolution` states that single-token calls without autograd update the input cache in place. Consequently, even a query that only reads memory can overwrite convolution buffers if it shares cache tensors with the retained state.
2. `FLACache.from_legacy_cache` constructs a new dictionary using `dict(state)` but retains the existing tensors. `to_legacy_cache` returns existing state dictionaries. Neither is a deep snapshot.

Create fresh cache objects and recursively clone every tensor. Copy primitive metadata explicitly. Use `detach().clone()` for durable inference snapshots, while a training fork must preserve the graph through any repaired tensor. Fork before question consumption or autoregressive generation. The question branch must never replace or mutate the retained memory handle. Do not rely on `crop` to undo queries. Cache source explicitly rejects rollback when recurrent or convolution state exists.

[Cache implementation](https://github.com/fla-org/flash-linear-attention/blob/fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5/fla/models/cache_utils.py), [layer helper functions](https://github.com/fla-org/flash-linear-attention/blob/fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5/fla/layers/utils.py), [generation integration](https://github.com/fla-org/flash-linear-attention/blob/fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5/fla/models/generation_utils.py).

## Differentiating through an injected state

The fused recurrent autograd class raises `NotImplementedError` in backward. Its decisive excerpt is "Backward pass is not implemented yet". It is suitable for inference, not the question KL training graph.

The chunk autograd function saves `initial_state`, calls the chunk backward implementation, receives `dh0`, and returns it in the initial-state input slot. The convolution autograd function likewise receives and returns `dh0` for its initial state. Thus source supports gradients from question outputs into both injected recurrent and convolution states through the chunk and Triton convolution paths. This has not been executed or numerically checked.

The selected layer chooses chunk mode whenever `torch.is_grad_enabled()` is true, regardless of sequence length. With autograd disabled, evaluation calls of 64 or fewer tokens choose fused recurrent mode; longer inputs use configured chunk mode. Therefore:

- Detached reference prefill and teacher readouts may use no-grad execution.
- Later repair training should freeze base parameters, keep the base in eval mode, and enable autograd for the repaired-state question forward. Do not wrap that forward in `no_grad` or `inference_mode`.
- The repair output and injected-state construction must retain the graph. Freezing base parameters alone does not block gradients into state inputs.
- Keep the default Triton convolution route for the first experiment. Avoid context parallelism, graph mode and intermediate-state return mode. Those have explicit restrictions on initial state or backward.
- If reference states originate inside `inference_mode`, create ordinary detached clones outside that mode before using them in a later training graph. Plain no-grad reference generation avoids this extra distinction.

The chunk and recurrent implementations represent the same intended recurrence, but finite precision and chunk regrouping can produce different results. Establish equivalence within measured tolerances, never assume bitwise equality. Compare full-prefill, segmentation around lengths 1, 63, 64 and 65, and token-by-token recurrence before attributing any difference to state repair.

[Chunk backward returning initial-state gradient](https://github.com/fla-org/flash-linear-attention/blob/fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5/fla/ops/gated_delta_rule/chunk.py#L133), [fused recurrent backward rejection](https://github.com/fla-org/flash-linear-attention/blob/fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5/fla/ops/gated_delta_rule/fused_recurrent.py#L320), [convolution backward](https://github.com/fla-org/flash-linear-attention/blob/fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5/fla/modules/causal_conv1d/ops.py#L977).

## Conceptual adapter operations

The backend owns tensors, FLA cache dictionaries, private counters, tensor layout and graph-preserving injection. Experiment code sees opaque handles and structured metadata. Suggested conceptual operations, not implemented APIs:

```text
open(model_pin, execution_policy) -> Backend
new_state(backend) -> StateHandle
consume(state, token_ids) -> Transition(next_state, next_token_logits)
fork(state, purpose) -> StateHandle
snapshot(state) -> SnapshotHandle
restore(snapshot) -> StateHandle
apply_repair(state, repair_handle) -> StateHandle
spec(state) -> StateSpec
fingerprint(state) -> StateFingerprint
release(handle) -> None
```

`consume` has functional semantics at this boundary. The backend may mutate a uniquely owned working cache internally. Its input handle must remain valid and unchanged. A training fork records graph ownership explicitly. `apply_repair` takes an opaque backend-owned repair handle rather than arbitrary public dictionaries of FLA tensors. Training integration can live behind this boundary and return differentiable scalar losses without exposing raw state storage to unrelated evaluation code.

`StateSpec` includes model ID and revision, code revision, config digest, tokenizer digest, layer count, batch size, cursor, field names, shapes, dtypes, device and layout. `StateFingerprint` additionally hashes immutable snapshot tensor bytes for diagnostics. Computing a content hash may synchronize the GPU and copy data, so exclude it from measured edit latency. A descriptor of shapes is not a content fingerprint. Never treat similar byte hashes across different dtypes or model pins as compatible states.

Required later invariants:

- Batch size one, no padding, no packed sequences, beam search, speculative decoding or automatic batch expansion in the pilot.
- Exactly 24 layers, required four tensor fields per layer, all lengths equal to cursor, finite values and expected dtypes.
- Snapshot, fork and restore have independent tensor storage for inference. Mutating each child must leave the parent fingerprint unchanged.
- Restore plus continuation agrees with uninterrupted continuation within calibrated tolerances.
- Query or generation branches leave the retained memory fingerprint and cursor unchanged.
- A fresh cache and reset cache agree on identical tokens. A restored state belongs to the same model, tokenizer, code revision and numerical policy.
- Exact replay supplies the authoritative retained-token cursor and full convolution buffers. Zeroing only a recurrent matrix is not a deletion oracle.
- A later finite-difference or autograd check must show nonzero, finite gradients into both recurrent and convolution repair outputs. Source inspection alone does not establish usable gradients.

## Dependencies and hardware

Pinned source declares Python >=3.10, Transformers >=5.6.2,<6, unpinned einops and packaging. Its CUDA extra declares torch >=2.7.0 and Triton >=3.3. Torch and Triton are absent from base dependencies. Causal-conv1d >=1.7.0 is optional. The selected Triton convolution path does not require that optional CUDA package.

No resolved lockfile appeared in the inspected upstream tree. These are source constraints, not exact compatible runtime pins. Do not invent package versions. The first authorized execution stage must resolve an environment, record exact Python, torch, CUDA runtime/driver, Triton, Transformers, tokenizer and FLA versions, then pass the loading and state checks. Directly instantiate the selected pinned FLA class rather than relying on unknown remote checkpoint code. No `trust_remote_code` execution is needed for the research preparation.

Calculated BF16 weight payload is 799,062,592 bytes, about 0.744 GiB. One complete state adds about 24.56 MiB. Those numbers make a small inference experiment plausible on a 6 GB RTX 4050, but they do not establish runtime fit. Kernel compilation, activations, logits, the repair module and graph storage remain unmeasured. The current 3.3 GB free disk is too small to promise space for model caching plus a new CUDA environment. Use an existing compatible environment or provision more scratch space before later downloads. Do not start that work during preparation.

A single 24 GB GPU is an unmeasured planning assumption for later training exploration, not a minimum or benchmark result. No cloud price or total training cost is established. Begin with short contexts and one question per state; measure memory and elapsed time before setting training budgets.

## Larger alternatives and rejected assumptions

`linear-moe-hub/Gated-Deltanet-1.3B@871079371adab842ea82efc56d9c303c45460eee` exists, declares Apache 2.0, has 1,213,702,432 BF16 parameters, and has `attn=null`. Its config has `use_short_conv=false`. Current code supports that branch with a warning. It is a later scale comparison with different state contents, not a direct scale-only comparison to the small checkpoint. Its tensor weight payload is about 2.43 GB.

`m-a-p/1.3B-100B-GatedDeltaNet-pure@930ed6ae4ac629c86cb9855bb3dcb0a0974a29aa` exists and uses convolution, but metadata has no model card/license and stores 1,466,344,000 FP32 parameters. Do not call it openly licensed based on code licensing alone. `m-a-p/340M-20B-GatedDeltaNet-pure-baseline@14661a98768e1f5d5493ff7b18f2d6809717a4c8` has the same licensing gap.

`fla-hub/delta_net-1.3B-100B@b4dcbbafd4fde802717bdec3008d4aba9cb3a1f8` exists and is purely recurrent with convolution, but its model card literally lists the license as "[More Information Needed]". That is a rights gap, not an alternative solved by the source MIT license. No attention-based Pythia fallback is needed because a licensable purely recurrent small checkpoint exists.

The guessed ID `fla-hub/gated-deltanet-1.3B-100B` returned HTTP 401 and was not validated. Do not place it in launch instructions.
