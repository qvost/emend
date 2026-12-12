# Pinned Gated DeltaNet backend

Both requested revisions resolve, and the RTX 4050 has a suitable CUDA architecture for the proposed BF16 inference path. The checkpoint requires an explicit weight conversion before loading into pinned FLA. Its packed MLP weights and unused legacy `D` parameters are incompatible with a direct strict load.

Research date is 2026-12-12 UTC. This report contains source inspection, HTTP metadata and bounded byte-range inspection, and read-only host observations. No model forward, CUDA compilation, dependency installation, full weight download, conversion execution, or memory benchmark ran. The publisher's exact training checkout remains unknown.

## Pins and inspected artifacts

The [GitHub commit API](https://api.github.com/repos/fla-org/flash-linear-attention/commits/fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5) returned `sha=fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5`, committed `2026-12-10T11:20:26Z`. The pinned package declares version `0.6.1` in [fla/__init__.py](https://github.com/fla-org/flash-linear-attention/blob/fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5/fla/__init__.py).

The [Hugging Face revision API](https://huggingface.co/api/models/linear-moe-hub/Gated-Deltanet-340M/revision/c83bdada453cde56932f37be71338df22ca29b7d?blobs=true) returned `sha=c83bdada453cde56932f37be71338df22ca29b7d`. Its metadata reports 399,531,296 BF16 tensor elements. The model name is not its stored parameter count. The [pinned model card](https://huggingface.co/linear-moe-hub/Gated-Deltanet-340M/blob/c83bdada453cde56932f37be71338df22ca29b7d/README.md) declares Apache 2.0 and training on 15B SlimPajama tokens. FLA's package metadata declares MIT.

Raw artifact metadata:

```text
model.safetensors bytes: 799109000
Hugging Face LFS SHA256: f599714aff09f07efce88afc4c327806c8d7082ccc4469ff4d1d1a2e707bf4f9
safetensors header bytes: 46400
tensor keys: 435
metadata: {"format": "pt"}
tensor payload bytes, calculated: 799062592
raw header SHA256, observed:
bda97213c88d4e2fc6627f01068c1dc5ebcacf0c7f1e9379d7ed169f2d362476
bytes 0..46407 SHA256, observed:
4aac27ab08cf94884963ece383e42f2c2b4c2cd62e3f795a19f8f1b6e0873883
```

The file hash above is API metadata, not a locally verified full-file digest. The header hashes were calculated from bytes fetched here. Requests to the [pinned safetensors artifact](https://huggingface.co/linear-moe-hub/Gated-Deltanet-340M/resolve/c83bdada453cde56932f37be71338df22ca29b7d/model.safetensors) returned HTTP 206 with `Content-Range: bytes 0-7/799109000` and `bytes 8-46407/799109000`. The reader rejected any HTTP 200 full-file response. Only the header and subsequently authorized 192 bytes of `D` payload were inspected.

The [config](https://huggingface.co/linear-moe-hub/Gated-Deltanet-340M/blob/c83bdada453cde56932f37be71338df22ca29b7d/config.json) specifies `attn=null`, `attn_mode="chunk"`, 24 layers, hidden size 1024, four heads, head dimension 256, `expand_v=1`, `conv_size=4`, `use_short_conv=true`, tied embeddings, vocabulary 32000, BF16, and maximum position setting 2048. It records Transformers `4.47.1`. Current pinned FLA requires Transformers `>=5.6.2,<6`, so the old config version does not define a compatible execution environment.

## Strict weight conversion

Exact header excerpts, repeated with the same shapes in every layer:

```json
{
  "model.layers.0.attn.D": {
    "dtype": "BF16", "shape": [4],
    "data_offsets": [131072008, 131072016]
  },
  "model.layers.0.mlp.gate_proj.weight": {
    "dtype": "BF16", "shape": [5632, 1024],
    "data_offsets": [147368472, 158902808]
  },
  "model.layers.0.mlp.down_proj.weight": {
    "dtype": "BF16", "shape": [1024, 2816],
    "data_offsets": [141601304, 147368472]
  }
}
```

There are zero `up_proj` keys and exactly 24 `attn.D` keys. Both `lm_head.weight` and `model.embeddings.weight` are stored separately as BF16 `[32000,1024]`. Their equality has not been checked. Other per-layer fields match the current constructor by inspected name and shape. They include `A_log` and `dt_bias` `[4]`, `a_proj` and `b_proj` `[4,1024]`, q/k/v/g/o projections `[1024,1024]`, three convolution weights `[1024,1,4]`, output norm `[256]`, and two block norms `[1024]`.

The pinned [GatedMLP constructor and forward](https://github.com/fla-org/flash-linear-attention/blob/fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5/fla/modules/mlp.py#L30) require separate gate and up weights `[2816,1024]`. The historical [separation commit b48ca31](https://github.com/fla-org/flash-linear-attention/commit/b48ca31d947479e4b64ff13f0ee5dcd0550dee99) supplies direct provenance:

```diff
- gate, y = self.gate_proj(x).chunk(2, -1)
+ gate, y = self.gate_proj(x), self.up_proj(x)
```

The complete [parent MLP source](https://github.com/fla-org/flash-linear-attention/blob/9cf5402dafe9501086ac30482479d4cf22f05c9a/fla/modules/mlp.py#L41) creates a projection with twice the intermediate width and chunks its output in that order. Therefore, for each layer, copy packed rows `0:2816` into gate and rows `2816:5632` into up. Preserve row order, BF16 values, and every other weight. This is a source-supported representation conversion.

The historical [D removal commit 834989c](https://github.com/fla-org/flash-linear-attention/commit/834989cc5367049face0f5818659666b0b8c5f4a) removes only these lines:

```diff
- self.D = nn.Parameter(torch.ones(self.num_heads))
- self.D._no_weight_decay = True
```

The complete [parent GatedDeltaNet class](https://github.com/fla-org/flash-linear-attention/blob/be6f0015569f1a818e5ab7e31052242ee99abed1/fla/layers/gated_deltanet.py) has exactly those two `self.D` references, both in initialization. Its complete forward never reads `D`, adds a `D * v` skip, or passes `D` into a kernel. The [earlier layer at the packed-MLP parent revision](https://github.com/fla-org/flash-linear-attention/blob/9cf5402dafe9501086ac30482479d4cf22f05c9a/fla/layers/gated_deltanet.py) also has only those two initialization references. This supports classifying `D` as unused in that upstream implementation. It does not recover the publisher's unrecorded training checkout.

All 24 checkpoint `D` tensors were inspected with eight-byte HTTP ranges. All 96 BF16 values are exactly `0.94921875`, with little-endian BF16 bits `0x3f73`. Values alone do not establish semantics. Retain them in conversion provenance as explicitly excluded legacy source parameters, citing the complete old forward and removal patch. Do not add a skip term to current FLA or silently ignore unexpected keys.

Recommended loader procedure in `backend.py`:

1. Fetch the exact revision later, verify the complete file SHA256, and preserve the original artifact unchanged. Read safetensors on CPU without pickle or remote model code.
2. Check the full 435-key source schema, all shapes and dtypes, the 24 packed weights, and the exact 24 excluded `D` keys. Reject missing, extra, or changed fields. Record every source key as copied, split, or explicitly excluded.
3. Split the packed rows. Require exact equality when concatenating the two converted halves back together. Do not accept `ignore_mismatched_sizes=True`, permissive loading, or newly initialized missing parameters.
4. Compare the stored embedding and LM-head tensors exactly before tying. If they differ, stop and report the config/checkpoint contradiction. Do not let a loading-order decision choose the output head.
5. Instantiate `GatedDeltaNetConfig` and `GatedDeltaNetForCausalLM` directly from the pinned FLA modules. A meta-device constructor followed by `load_state_dict(converted, strict=True, assign=True)` avoids a redundant FP32 model allocation. Verify that the resulting state dictionary has zero unexplained missing, unexpected, or mismatched fields. Then restore and check the configured embedding tie, move the loaded model to CUDA, call `eval()`, and freeze parameters. This loading sequence is proposed, not executed.
6. Record original artifact hash, source/config/tokenizer pins, excluded keys and values, conversion rule and code hash, converted tensor digest, exact dependency lock, dtype policy, and tie result in the execution manifest. A derived cache file must have its own digest and must not replace the original revision's file.

Removing 96 unused scalar elements leaves 399,531,200 stored elements before deduplicating equal tied weights. This is arithmetic, not an observed loaded-model size. Strict key reconciliation must run against the actual instantiated class.

Bound the remaining conversion parity check to two deterministic activation probes, lengths 1 and 65, in each of the 24 MLPs. Compare the historical packed projection/chunk/SwiGLU formula with current separate projections using the same original weights. Require exact row reconstruction; report output maximum absolute and RMS differences for FP32 reference and BF16 execution under a numerical tolerance fixed before the run. Do not run an old training stack. On one isolated old-layer reference formula, perturb `D` between its stored values and zero and confirm that output is unchanged because the formula has no `D` input. Preserve the old source hashes with the result. These checks have not run. Full historical-kernel parity remains a distinct gap.

## Tokenizer

The [tokenizer config](https://huggingface.co/linear-moe-hub/Gated-Deltanet-340M/blob/c83bdada453cde56932f37be71338df22ca29b7d/tokenizer_config.json) specifies `LlamaTokenizer`, `legacy=true`, prefix space enabled, BOS enabled, EOS disabled, BOS 1, EOS 2, unknown 0, and padding equal to EOS. The enormous tokenizer maximum length is a sentinel, not evidence for long-context quality.

The complete [tokenizer.json](https://huggingface.co/linear-moe-hub/Gated-Deltanet-340M/blob/c83bdada453cde56932f37be71338df22ca29b7d/tokenizer.json) was inspected. It is 3,505,751 bytes, SHA256 `a2699839c243202a04a90537576fc719283f638e90fe80feb469888275289575`. It contains a BPE model with 32,000 vocabulary entries and 58,980 merges. Its normalizer prepends the SentencePiece space symbol and replaces ordinary spaces with that symbol. Its postprocessor prepends BOS. No padding or truncation is configured.

Prefer loading the pinned serialized tokenizer directly with `tokenizers.Tokenizer.from_file` for the sealed-ID fixture path. Use `encode(..., add_special_tokens=False)` and let `context.py` own one BOS and each record's separator. Pin this choice as `piecewise-record-blocks-v1` if records are encoded separately. Replay must use retained original IDs. Do not join retained strings and retokenize.

The [Transformers 5.6.2 LlamaTokenizer source](https://github.com/huggingface/transformers/blob/v5.6.2/src/transformers/models/llama/tokenization_llama.py) is a `TokenizersBackend` implementation and aliases `LlamaTokenizerFast` to it. Do not assume that selecting `use_fast=False` recreates the checkpoint's Transformers 4.47.1 tokenizer behavior. Before accepting a wrapper, compare token IDs for leading spaces, repeated spaces, newlines, special-token strings, empty input, and Unicode against the pinned serialized tokenizer. No encoding execution ran here. A separate training-era tokenizer equivalence check remains open.

## Complete state and exact cache API

Use `fla.models.cache_utils.Cache`, the subclass consumed by the [model forward](https://github.com/fla-org/flash-linear-attention/blob/fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5/fla/models/modeling_utils.py#L155). Passing a plain `FLACache` instead can enter the conversion branch because the model checks `isinstance(past_key_values, Cache)`. Avoid relying on generic Transformers cache construction.

Call the model explicitly with batch-one integer IDs, a private `Cache`, `use_cache=True`, `return_dict=True`, and `logits_to_keep=1` for inference. Keep padding, packed inputs, beams, cache offloading, and graph mode out of the first runner. Manual greedy decoding makes consumed tokens and scratch ownership explicit. No `trust_remote_code` execution is needed.

Per nonempty snapshot, validated from the [layer](https://github.com/fla-org/flash-linear-attention/blob/fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5/fla/layers/gated_deltanet.py) and [cache source](https://github.com/fla-org/flash-linear-attention/blob/fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5/fla/models/cache_utils.py):

| Field in each of 24 layers | Batch-one shape | Dtype |
| --- | --- | --- |
| `recurrent_state` | `[1,4,256,256]`, value dimension first | FP32 |
| `conv_state`, q, k, v tuple | Three tensors `[1,1024,4]` | BF16 under the proposed activation policy |
| `_seen_tokens` | Integer cursor | Python integer |
| `attn_state`, `ffn_state` | Both `None` | No tensors |

Both [chunk final-state allocation](https://github.com/fla-org/flash-linear-attention/blob/fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5/fla/ops/common/chunk_delta_h.py#L679) and [fused recurrent allocation](https://github.com/fla-org/flash-linear-attention/blob/fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5/fla/ops/gated_delta_rule/fused_recurrent.py) use FP32 final recurrent state. Never cast the whole cache to BF16. Calculated state tensor bytes are `24 * (4*256*256*4 + 3*1024*4*2) = 25,755,648`, or 24.5625 MiB. Exclude allocator overhead and workspaces from this estimate.

The cache source returns existing dictionaries in `to_legacy_cache`. `from_legacy_cache` makes `dict(state)` and retains tensor references. If handed an instance of its own class, it returns that same instance. Neither operation clones state. The [short-convolution source](https://github.com/fla-org/flash-linear-attention/blob/fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5/fla/modules/causal_conv1d/ops.py#L1206) explicitly says single-token calls without autograd update cache in place. Query isolation therefore requires real tensor copies.

Use this implementation choice, owned privately by `backend.py`:

1. Validate the exact layer schema and equal per-layer cursors. Recursively create fresh dictionaries and tuples and apply `tensor.detach().clone()` to every inference tensor. Reject an unknown state object or persistent field.
2. Pass the cloned sequence of state dictionaries to `Cache.from_legacy_cache(..., seen_tokens=cursor)`. This creates fresh `FLALayer` objects, initializes device metadata through `layer.update`, sets `is_initialized`, and restores each layer's counter. Check `window_size=None`, `is_sliding=False`, device, and all shapes/dtypes. This is narrower and safer than copying an arbitrary cache object's `__dict__`.
3. Treat each layer's `get_seq_length()` as authoritative. Top-level `_seen_tokens` is initialized but is not advanced by `FLACache.update`. Do not derive an accepted cursor from that top-level member alone. Verify all 24 layer counters against the retained-ID length.
4. Keep original, accepted, candidate, teacher, and query allocations registered in the treatment's scope. Fork before any query token. A failed query releases only its branch. `crop` explicitly rejects recurrent rollback.
5. For learned injection later, clone from the unchanged original, add cumulative-deletion corrections to every declared field, and set all counters to the retained length. Training clones must preserve the correction graph. Do not detach repaired fields or wrap their continuation in `no_grad` or `inference_mode`.

This preserves the accepted design. `study.py` owns acceptance, lifetimes, accounting, independent questions and teachers. Adapters return correction values or replay requests. `context.py` owns sealed IDs and canonical cumulative revisions. There is one FLA implementation and no backend registry.

## Host and minimum managed environment

Read-only observations at approximately 03:47 UTC:

```text
uv 0.13.10
system Python 3.14.10 at /usr/bin/python
installed uv-managed CPython: 3.11.18 and 3.13.18
GPU: NVIDIA GeForce RTX 4050 Laptop GPU
compute capability: 8.9
driver: 620.70.06
VRAM total/free: 6141 / 5811 MiB
host memory available: about 4.9 GiB
swap: 4.0 GiB, almost entirely used
project filesystem: 36 GiB available
/tmp tmpfs: 2.0 GiB available
system torch, triton, transformers, fla, safetensors: absent
nvcc: absent; gcc and git: present
project .venv: absent at inspection
```

The old 3.3 GB free-disk statement in `docs/research/model-backend.md` is stale. Host RAM and tmpfs space remain tighter constraints than the project disk. Free VRAM can change while the desktop runs.

Pinned [pyproject.toml](https://github.com/fla-org/flash-linear-attention/blob/fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5/pyproject.toml) requires Python `>=3.10`, Transformers `>=5.6.2,<6`, einops and packaging. Its CUDA extra requires torch `>=2.7.0` and Triton `>=3.3`. `causal-conv1d>=1.7.0` is optional. The default Triton convolution path does not need that extension. Avoid its source build and a CUDA toolkit installation for this first execution.

Use the already installed managed CPython 3.11.18 rather than Arch's Python 3.14.10. A concrete starting dependency set is torch `2.7.1+cu128`, its required Triton `3.3.1`, Transformers `5.6.2`, and FLA at the exact Git revision. This is a metadata-compatible candidate, not a resolved or tested environment.

The official [PyTorch previous-version instructions](https://pytorch.org/get-started/previous-versions/#v271) list torch 2.7.1 with the cu128 index. Direct inspection of the [CPython 3.11 wheel metadata](https://download-r2.pytorch.org/whl/cu128/torch-2.7.1%2Bcu128-cp311-cp311-manylinux_2_28_x86_64.whl.metadata) returned `Version: 2.7.1+cu128` and `Requires-Dist: triton==3.3.1`. Its dependencies include CUDA runtime `12.8.57`, NVRTC `12.8.61`, cuDNN `9.7.1.26`, and cuBLAS `12.8.3.14`. Thus CUDA user-space libraries come from wheels. A local nvcc installation is not part of the proposed route. Actual driver/runtime/kernel compilation must still pass a smoke check.

The [Transformers 5.6.2 metadata](https://pypi.org/pypi/transformers/5.6.2/json) requires tokenizers `>=0.22.0,<=0.23.0`, safetensors `>=0.4.3`, and huggingface-hub `>=1.5.0,<2.0`. Do not independently upgrade Triton beyond the torch requirement. Current FLA source can have unexpressed compatibility assumptions; a successful resolver is insufficient evidence.

Proposed project environment configuration, for the executor to create and lock:

```toml
[project]
name = "emend"
version = "0.1.0"
requires-python = ">=3.11,<3.12"
dependencies = [
  "torch==2.7.1+cu128",
  "triton==3.3.1",
  "transformers==5.6.2",
  "flash-linear-attention[cuda]",
]

[tool.uv.sources]
torch = { index = "pytorch-cu128" }
flash-linear-attention = { git = "https://github.com/fla-org/flash-linear-attention.git", rev = "fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5" }

[[tool.uv.index]]
name = "pytorch-cu128"
url = "https://download.pytorch.org/whl/cu128"
explicit = true
```

Use `.python-version` with `3.11.18`, run `uv lock`, inspect the complete lock, then `uv sync --locked`. Run through `uv run --locked`. These commands were not executed. Merge the fragment with the executor's actual package configuration. Preserve the resulting exact transitive versions and Git revision in the execution manifest. The [uv PyTorch guide](https://docs.astral.sh/uv/guides/integration/pytorch/) documents explicit package indexes; installed `uv` help confirmed managed Python and no-download interpreter selection.

Set task-specific caches on the project filesystem before environment creation, downloads, or JIT work:

```sh
export UV_CACHE_DIR=/home/qvost/Projects/emend/.cache/uv
export TMPDIR=/home/qvost/Projects/emend/.cache/tmp
export HF_HOME=/home/qvost/Projects/emend/.cache/huggingface
export HF_HUB_CACHE=/home/qvost/Projects/emend/.cache/huggingface/hub
export TRITON_CACHE_DIR=/home/qvost/Projects/emend/.cache/triton
export TORCHINDUCTOR_CACHE_DIR=/home/qvost/Projects/emend/.cache/torchinductor
export FLA_CONV_BACKEND=triton
export FLA_USE_TMA=0
```

The executor should create and ignore those directories before use. Reuse the existing managed 3.11.18 interpreter by its discovered absolute path. If another managed interpreter is necessary, place it under `.cache/python` with `UV_PYTHON_INSTALL_DIR` and record its exact version. Do not send wheel extraction, model cache, or compiler workspaces to the 2 GB `/tmp` tmpfs. Do not run concurrent model loads or auto-device placement. Do not install torchvision, torchaudio, flash-attn, a serving stack, or training extras for this milestone.

The [FLA hardware gates](https://github.com/fla-org/flash-linear-attention/blob/fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5/fla/utils/hardware.py#L115) enable TF32 capability for NVIDIA major compute capability at least eight. Ada 8.9 meets that source condition. TMA requires capability at least nine and is unnecessary here. Actual BF16 support, shared-memory limits for 256-wide heads, Triton imports and launches remain runtime checks. Weight bytes of about 0.744 GiB plus 24.56 MiB per snapshot make short inference plausible, but say nothing conclusive about peak activation, JIT, query, or training memory.

## Focused checks for the executor

Run these serially and stop at the first unexplained failure. Record cold startup and warm execution separately.

1. Resolve and lock the candidate environment without altering system Python. Record Python, torch, CUDA runtime, Triton, Transformers, tokenizers, safetensors, FLA Git revision, driver, GPU capability, BF16 support, free disk/RAM/VRAM, and actual shared-memory limits. Check the pinned class import before downloading weights. A dependency import failure is an environment failure, not model evidence.
2. Verify the full weight hash and exact source schema. Run the bounded packed/split parity check above. Enforce zero unexplained keys and exact tie equality before accepting the converted model. Preserve conversion provenance. No permissive retries.
3. Run one short batch-one prefill with no autograd, `use_cache=True`, and `logits_to_keep=1`. Synchronize and record wall time and allocated/reserved peak bytes. Check finite logits and all 24 complete states. Expand to 65 tokens only after the first pass succeeds.
4. Compare identical token streams consumed whole, one token at a time, and in segments around lengths `1,3,4,5,63,64,65`. Convolution width four and recurrence dispatch at 64 both need coverage. Retain all per-field state errors and next-token-logit differences. Establish tolerances from replay before using them to score repair. Do not claim bitwise equivalence across kernels.
5. For each state, create two deep query branches. Verify different tensor storage for all 96 persistent tensors and fresh cache/layer objects. Consume a one-token query to exercise in-place convolution. Confirm the parent's bytes and cursor are unchanged. Compare clone/restore continuation with uninterrupted continuation under the fixed replay tolerance.
6. Validate retained-ID replay with one BOS, owned separators, a deletion, repeated deletion, and both deletion orders. Check compacted retained cursor in all layers. Fault a query and a candidate allocation and verify parent usability and cleanup through `study.py`. Include overlapping teacher and scratch storage in peak accounting.

The [layer dispatch](https://github.com/fla-org/flash-linear-attention/blob/fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5/fla/layers/gated_deltanet.py#L226) uses chunk mode whenever autograd is enabled. With autograd disabled, eval calls of at most 64 tokens use fused recurrence. The [fused backward](https://github.com/fla-org/flash-linear-attention/blob/fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5/fla/ops/gated_delta_rule/fused_recurrent.py) raises `NotImplementedError`. The [chunk backward](https://github.com/fla-org/flash-linear-attention/blob/fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5/fla/ops/gated_delta_rule/chunk.py#L160) returns an initial-state gradient; the [convolution backward](https://github.com/fla-org/flash-linear-attention/blob/fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5/fla/modules/causal_conv1d/ops.py#L977) does too. Later training must verify finite nonzero gradients into recurrent and all convolution corrections with frozen model weights and autograd enabled. None of these gradient checks ran here.

## Unresolved items and limits

- The exact training checkout used by the publisher is not recorded. Historical upstream sources explain packed MLP and unused `D`, but do not prove the publisher had no private changes. Preserve that gap in the manifest and avoid a historical-runtime-equivalence claim.
- Packed/split numerical parity, full checkpoint hash, embedding/head equality, strict constructor load, tokenizer encoding parity, dependency resolution, CUDA forward, clone continuation, kernel tolerances, and resource peaks are not executed evidence.
- The minimum declared torch/Triton pair may expose an undeclared API or kernel issue in the December 2026 FLA pin. Stop and retain the error. A dependency version change requires a new lock and numerical manifest, not a source or model-family substitution.
- BF16 weights and one snapshot fit the arithmetic budget, but the host has limited available RAM and nearly full swap. No inference or learned-repair fit is established. Start short, load once, and measure before larger contexts.
- BLANK registry and discovery searches returned unrelated service/auth blocks and no relevant recurrent-inference block after a focused recovery query. None was installed. Context7 library resolution and docs ran before named-library documentation inspection. A web tool open failed with an HTTP 400 service rejection; decisive inspection used direct primary source/API responses instead.

Repository preparation read for this assignment included README, architecture, ownership, experiment plan, existing backend research, and the complete contract sketch. Research stopped after the bounded compatibility investigation. Only this report was written.
