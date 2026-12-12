# Execute the pinned model and complete-state backend

Planned at commit `dd64825` on 12 December 2026. This plan follows `docs/architecture.md` and `docs/ownership.md`. The backend research report must resolve or explicitly bound the checkpoint conversion before execution expands beyond compatibility checks.

## Goal

Load the selected checkpoint with complete weight accounting, run one short batch-one CUDA forward pass, and establish complete, independently owned inference states. A permissive weight load or an invented model result cannot satisfy this milestone.

## Accepted constraints

Use `linear-moe-hub/Gated-Deltanet-340M` at `c83bdada453cde56932f37be71338df22ca29b7d` and FLA source at `fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5`. The model has 24 layers, four 256-wide heads, convolution width four and no configured attention layers. These facts were inspected in the pinned config. Runtime compatibility remains unverified.

Keep one frozen weight object and separate treatment storage scopes. Each private runtime owns its original, accepted, candidate and scratch states. The backend performs storage operations and tracks allocations. Adapters never receive allocation or release controls. The backend's closure must release its scope without invalidating the shared weights.

The source worker owns the initial package configuration and exports until its commit is complete. Do not modify those files concurrently. After integration, extend the resolved configuration with an optional model environment. Importing the core source module must remain possible without Torch or CUDA.

## Scope

Own `src/emend/backend.py`, `tests/test_backend.py`, a small executable model preflight under `examples/`, and `docs/execution.md`. Extend `pyproject.toml` and `uv.lock` only after the source worker releases them. Coordinate new exports separately. Keep model downloads, caches and generated reports under ignored paths. Do not implement the study runner, learned methods, descriptors, model training or a general backend registry.

Use the assigned T3 worktree. Commit verified, coherent backend work there. The coordinator reviews, integrates and pushes milestones. Do not push or create a PR from the worker.

## Environment

Reuse managed Python 3.11, uv and the installed NVIDIA driver. Resolve exact compatible Torch, Triton, Transformers, FLA, tokenizer and safetensors dependencies rather than inventing versions. Record the resolver output and lockfile. Pin the FLA Git revision in dependency provenance. Retain its MIT license and the model's Apache 2.0 record.

Before installation, inspect GPU availability, available host memory, disk and existing caches. The coordinator observed 6,141 MiB total VRAM, about 5 GiB available host RAM and 36 GiB free project storage. These values can change. Use project-filesystem storage for package, model and compiler caches. `/tmp` is memory-backed and unsuitable for large downloads here. Bound parallel build and download work. Do not replace system Python, update the driver or allocate paid resources.

## Compatibility gate

The researcher found packed `mlp.gate_proj.weight` tensors shaped `[5632,1024]` without separate `up_proj`, while current FLA expects two `[2816,1024]` projections. The checkpoint also has 24 `attn.D` tensors shaped `[4]` absent in the current layer. Recheck the report's exact source and header evidence before implementing a conversion.

Upstream commit `b48ca31d947479e4b64ff13f0ee5dcd0550dee99` changes `gate_proj(x).chunk(2, -1)` into the separate gate and up projections. The first 2,816 packed rows map to gate, and the next 2,816 to up. Commit `834989cc5367049face0f5818659666b0b8c5f4a` removes only the initialization of `D`. Its parent `be6f0015569f1a818e5ab7e31052242ee99abed1` references `self.D` only in initialization. The coordinator checked both patches and parsed that complete original class. These sources support an explicit unused-key exclusion in the converter. Preserve its provenance and payload inventory. The publisher's exact training checkout remains unknown.

Account for every source tensor and every destination parameter. Explain packing order using the original forward implementation. Establish whether `attn.D` affected that model's output. Never discard it merely because the current source lacks it. Never initialize missing learned parameters randomly. Reject any unexpected key or shape after the documented transformation. Bind the conversion policy, original checkpoint identity and resulting tensor inventory into execution provenance.

Require source-backed mapping tests and a bounded functional comparison against a compatible reference. A packed-versus-split MLP calculation can check that transformation. If a layer semantic change exists, compare its affected forward path with a justified original implementation. Strict key coverage alone is insufficient. If no faithful mapping can be established, stop the real-model execution and report the concrete compatibility gap. Preserve independently verified source work.

## Complete state

After nonempty reading, validate all 24 FP32 recurrent matrices shaped `[1,4,256,256]`, the three BF16 convolution buffers per layer shaped `[1,1024,4]`, and every per-layer token count. Reject unknown nonempty persistent fields. Recheck observed dtypes and the chosen numerical policy instead of casting an entire state to BF16.

The pinned `Cache.from_legacy_cache` copies dictionaries while retaining tensor storage. Construct fresh cache objects and explicitly clone all persistent tensors and metadata. Durable inference snapshots detach their graphs. A question branch must never alias its parent's mutable storage. Recurrent cropping cannot undo a question.

Register state and partial allocations before fallible work. Release and close must be idempotent for same-scope released resources. Reject foreign and released handles. Close must attempt every tracked release and preserve failures. The ledger distinguishes uniquely owned live tensor bytes from allocator reservations and shared frozen weights.

## Focused evidence

First run a short preflight, with synchronized elapsed time and allocated/reserved peak memory recorded separately from cold loading and compilation. Retain exact environment, model, tokenizer, converter and execution pins; complete key accounting; token IDs; logits finiteness; complete-state inventory and teardown results. Report unmeasured metrics as unmeasured.

Then verify replay and continuation around input lengths 1, 63, 64 and 65. Compare fixed token-step execution and segmented execution before choosing tolerances. Do not widen tolerances to hide a semantic conversion error. Make copies of every persistent field, mutate or continue each child, and require the parent's fingerprint and cursor to remain unchanged. Ask twice from independent copies and release both.

Run focused project tests, Ruff checks and strict type checks using the locked commands established by the source milestone. Add a bounded opt-in real-model command. Test doubles can verify allocation lifetime failures, but they cannot establish FLA kernel correctness. Keep these evidence classes separate.

## Stop conditions

Stop expansion on unresolved rights, incompatible dependencies, unexplained key mapping, changed layer semantics without a faithful reference, missing CUDA, out-of-memory, unknown persistent state or unexplained continuation drift. Report the exact failed command and evidence. Do not silently select another model, drop tensors, run on CPU or claim the model loaded because construction succeeded.
