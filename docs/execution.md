# Pinned model execution

The optional backend loads `linear-moe-hub/Gated-Deltanet-340M` revision
`c83bdada453cde56932f37be71338df22ca29b7d` with FLA revision
`fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5`. It runs batch one on CUDA.
The core `emend` import uses only the standard library. Import `emend.backend`
explicitly when the model extra is installed.

## Environment and commands

The resolved model environment is Linux x86_64, CPython 3.11.18, Torch
2.7.1+cu128, Triton 3.3.1, Transformers 5.6.2, tokenizers 0.22.2 and
safetensors 0.8.0. `uv.lock` records all transitive versions and the FLA Git
source. The verification host has an NVIDIA RTX 4050 Laptop GPU with 6,141 MiB
physical VRAM and driver 620.70.06. The scoped CUDA 12.8 Python wheels use the
installed driver.

Use project disk for caches and temporary compiler files. On the verification
host the shared cache root is `/home/qvost/Projects/emend/.cache`. Set
`UV_CACHE_DIR` there before installation. Do not use the memory backed `/tmp`
for packages or model downloads. The preflight sets Hugging Face, Triton,
Torch compiler and temporary directories under its `--cache-root`, and bounds
download and build workers to one.

```sh
UV_CACHE_DIR=/home/qvost/Projects/emend/.cache/uv uv sync --locked
uv run --locked pytest
uv run --locked ruff check .
uv run --locked mypy src

UV_CACHE_DIR=/home/qvost/Projects/emend/.cache/uv uv sync --locked --extra model
uv run --locked --extra model pytest
uv run --locked --extra model mypy src src/emend/backend.py tests/test_backend.py examples/model_preflight.py examples/replay_smoke.py
uv run --locked --extra model python examples/model_preflight.py \
  --download --output artifacts/backend/preflight.json
```

The default type check discovers core code. The model command explicitly adds
the optional backend and its tests so their Torch types are checked with the
resolved runtime installed. The default test run skips backend tests if Torch
or FLA is absent.

For an existing snapshot, the complete bounded check is:

```sh
uv run --locked --extra model python examples/model_preflight.py \
  --snapshot /home/qvost/Projects/emend/.cache/huggingface/hub/models--linear-moe-hub--Gated-Deltanet-340M/snapshots/c83bdada453cde56932f37be71338df22ca29b7d \
  --continuation --output artifacts/backend/continuation-final.json
```

Download is explicit and limited to the pinned model. The executable records
its actual command, resolved arguments, package versions, driver, artifact
hashes, lockfile hash, conversion inventory and token IDs. It fails rather than
select another model, use CPU inference or accept an unexplained tensor.

## Strict checkpoint conversion

The full safetensors SHA-256 is
`f599714aff09f07efce88afc4c327806c8d7082ccc4469ff4d1d1a2e707bf4f9`.
The loader also verifies the exact config and tokenizer JSON hashes. Its
source schema accounts for all 435 BF16 tensors and 799,062,592 payload bytes.
It requires exact destination keys and shapes and calls
`load_state_dict(strict=True, assign=True)` on a model constructed on the meta
device. No missing learned parameter receives a random value.

The policy `packed-gate-up-rows-and-unused-D-v1` has two transformations:

- Each `[5632,1024]` packed MLP projection maps rows `0:2816` to gate and
  `2816:5632` to up. The original forward computes
  `gate, y = gate_proj(x).chunk(2, -1)`. The row order follows that operation
  and the [upstream split patch](https://github.com/fla-org/flash-linear-attention/commit/b48ca31d947479e4b64ff13f0ee5dcd0550dee99).
- Each of the 24 `attn.D` tensors stays in the provenance inventory with its
  hash, shape, dtype and values, under `quarantined-unused`. The complete
  [parent class](https://github.com/fla-org/flash-linear-attention/blob/be6f0015569f1a818e5ab7e31052242ee99abed1/fla/layers/gated_deltanet.py)
  references `self.D` only in initialization. The
  [removal patch](https://github.com/fla-org/flash-linear-attention/commit/834989cc5367049face0f5818659666b0b8c5f4a)
  deletes those initializers. The numerical probe executes that original
  forward with the stored D values and with zero D and requires exact equality.

The stored embedding and LM head must be exactly equal before the loader
restores their configured tie. The converted inventory has 435 destination
entries and a digest. Shared unique frozen weight storage is 733,526,400 bytes.
The vocabulary has 32,000 IDs and EOS is 2. Both appear in provenance.

The publisher did not record its exact training checkout. These checks
establish this converted runtime. They do not establish bitwise parity with
the training runtime. The FLA MIT license remains in the installed distribution
and retained evidence. The pinned model card records Apache 2.0.

## Numerical execution and claim limits

`weights.scope()` uses `fixed-token-step-v1`. Replay and question tokens each
advance the same fused recurrent path one token at a time, regardless of the
caller's input grouping. The numerical policy records BF16 weights and
activations, FP32 recurrent matrices, detached snapshots and no autograd.
Weights stay frozen and in evaluation mode.

`weights.scope(token_step=False)` preserves efficient whole input and
segmented FLA fused/chunk execution as distinct diagnostic policies. Their
different BF16 arithmetic can produce different states and logits. Their
results and next token IDs are recorded separately. They are not the canonical
correctness reference.

The executable checks all 24 packed/split MLPs at lengths 1 and 65 in FP32 and
BF16. It executes the original packed forward extracted from the pinned
source. FP32 must have relative RMS error at most `2e-5` and maximum absolute
error at most `2e-5 + 2e-5 * reference_max_abs`. BF16 MLPs and the affected
layer forward must have relative RMS error at most `0.02` and maximum absolute
error at most `0.002 + 0.02 * reference_max_abs`. These reference bounds were
fixed before the first probe. The historical layer comparison uses the
current pinned kernels with the original forward formula and documented
layout adaptation. It does not reproduce the historical compiler or kernels.

Continuation checks cover lengths 1, 3, 4, 5, 63, 64 and 65. They retain
component errors for all 96 persistent tensors and logit errors for whole,
token step and segmented execution. Canonical grouping and restored
continuation require exact complete state and logit fingerprints.

The initial grouped calibration had maximum field relative RMS error
`0.013091` and maximum logit relative RMS error `0.006138`. Its artifact digest
is `f407845890377a24d9c5213d2fd0b75826f1ea5ca151ced4b95397f755923287`.
The later heldout check freezes the grouped diagnostic bounds at relative RMS
`0.02` and maximum absolute error `0.002 + 0.02 * reference_max_abs`. Each
field and logits must satisfy both. It also reports next token agreement
separately. Merely logging an error is not a passing numerical gate.

These small fixtures do not certify arbitrary assay prompts or answer
quality. A future learned speedup must first establish quality agreement and
compare with tuned efficient replay, including suitable whole and segmented
policies. Comparing only with the slow canonical token step reference cannot
support that speedup claim.

Cold loading, compatibility references and the model forward use separate
wall time and CUDA memory windows. Reference work and the first forward can
include compilation. A single warm forward is one validation sample and
supports no throughput, latency comparison or speedup claim. GPU duration,
isolated host peak and historical runtime parity remain unmeasured.

## Complete state ownership

Every nonempty state has 24 FP32 recurrent matrices `[1,4,256,256]` and three
BF16 convolution buffers `[1,1024,4]` per layer. The 96 tensors occupy
25,755,648 bytes. Readout logits have a separate ledger entry. Every layer
must have the retained token count. The backend rejects unexpected persistent
fields, nonfinite values, wrong layouts, tensor aliasing and unknown nonempty
cache metadata.

The exact pinned `Cache` and `FLALayer` classes are required. FLA's unused
cache-wide `_seen_tokens` does not advance with its per-layer counters. The
backend normalizes it to the checked per-layer cursor after each forward and
clone. It creates fresh cache objects, layer objects and dictionaries and
detaches and clones every persistent tensor. It never uses recurrent cropping
to undo a question or relies on `Cache.from_legacy_cache` for ownership.

Each private runtime obtains a separate scope from one `FrozenModel`:

```python
weights = FrozenModel.load(snapshot)
scope = weights.scope()
original = scope.replay(retained_ids)
scope.validate(original, retained_tokens=len(retained_ids))
scratch = scope.fork(original)
try:
    answer_ids = scope.answer(scratch, query)
finally:
    scope.release(scratch)
scope.close()
weights.close()
```

Only the runtime owns scopes and handles. Adapters receive neither allocation
nor release controls. `consume` returns independent continuation storage.
`answer` mutates a fork and admits up to 128 emitted tokens within the 2,048
consumed token bound. `AnswerError.partial_tokens` preserves output before a
later failure. Backend errors expose `kind` for OOM, device, synchronization
and contained execution errors.

The scope registers allocations before fallible work and tracks partial
clones. Release and close are idempotent for same-scope released resources.
Foreign handles and use after release fail. Close attempts every release even
when accounting or another release fails and preserves the failures together.
Closing a scope retains the shared frozen weights. Shared weight closure
requires all scopes to close first, and failed loading cleans partial weights
before raising or reports both execution and cleanup failures.

The real ownership check holds the parent and two branches alive together.
It records all 288 storage pointers and requires pairwise disjoint sets of 96.
It asks from both branches, mutates all 96 fields of one branch, and requires
the parent's fingerprint and cursor and the other branch to stay unchanged.

## Resource accounting and evidence

The preflight freezes positive ceilings before loading. The host ceiling is
the smaller of 3 GiB and available RAM minus 512 MiB, with at least 2.5 GiB
required for admission. The CUDA ceiling is the smaller of free bytes and
85% of total bytes, minus 512 MiB. At least 2 GiB of that ceiling and 4 GiB
free disk are required. It enforces the ceilings after each phase, before
continuation expansion, at every checked length and at teardown. Host use is
Linux process lifetime `ru_maxrss` in bytes, a conservative absolute limit.

`scope.ledger()` distinguishes unique live state bytes, live readout bytes,
owned peak bytes, shared weights and CUDA allocated/reserved samples and
peaks. CUDA peaks include workspaces. A scope resets the global allocator
window only when there are no live sibling scopes. Overlapping scopes share
that process allocator window, so the CUDA values do not attribute workspace
to an individual scope. Closed ledgers freeze their window and cannot absorb
later scopes' peaks. Live bytes must be zero after closure even when the
allocator retains reserved memory.

Input, attempted input and emitted token counters accumulate across the scope
and survive close. A failed forward preserves completed input as a lower
bound, marks exactness false and records a partial reason. `synchronize()`
supports completed wall time windows. The runner must not reset CUDA peaks
inside a scope.

Generated evidence stays ignored under `artifacts/backend/`. The execution
worker's retained directory is
`/home/qvost/.t3/worktrees/emend/emend-pinned-backend/artifacts/backend/`.
It contains the environment resolver/install records, source patches and
licenses, `short-preflight.json`, `continuation-calibration.json`,
`continuation-heldout.json`, `continuation-final.json` and focused static/test outputs. CPU storage
doubles establish allocation lifetime and failure behavior. The separate
CUDA report establishes the bounded model and kernel results.

The earlier completed heldout report `continuation-final.json` has SHA-256
`f4f49317d24d53b1ef893448c25db8c02f35aa7bd29ff8341be9b941c14fcb65`.
All 14 length/fixture cases passed canonical exactness and the two branch
storage checks. All 50 whole/segmented comparisons passed the frozen bounds
and agreed on the next token ID. The largest heldout field relative RMS error
was `0.012403`, and the largest heldout logit relative RMS error was `0.016671`.
These observations do not change the fixed 2% diagnostic bounds.

That run stayed below its frozen 3,221,225,472 byte host ceiling and
4,652,050,022 byte CUDA ceiling. The observed host lifetime high water mark was
1,832,173,568 bytes. CUDA peak allocated and reserved memory were respectively
1,085,623,808 and 1,281,359,872 bytes. Both closed scope ledgers had zero live
states and zero state/readout bytes. `weight-lifetime.json` separately checks
real replay after a sibling scope closes, shared weight closure and the frozen
closed allocator window.

That historical report's converter SHA-256 is
`105ab5864ccd51dfd39bc6f94d92cd451cb848c34b159f811af9f385bfc81c3e`,
which identifies the backend before the interruption-output fix. The reports
remain retained. The current source binding follows below.

## Refreshed source-bound evidence

The interruption-output fix changed the backend file hash without changing
its numerical forward code. The execution worker reran the numerical preflight
and replay smoke against backend SHA-256
`c14f91e441245da4dcbeac68f5f010324d95f909eb312348d58ef5033e84701d`.
The refreshed report is `continuation-refresh-d3cb1cc.json` in the worker's
retained backend directory. Its SHA-256 is
`6469d0f04e1fc13069fa15387dcfccbb921389c930feda313da524057137264b`.

All 98 source probes, 14 continuation cases and 50 grouped comparisons passed.
Canonical and restored continuation were exact, all 288 branch storages were
disjoint, and both closed ledgers reported zero live storage. Maximum grouped
field relative RMS error was `0.01251441768403878`. Maximum logit relative RMS
error was `0.017154024962340916`. The original calibration and the frozen
relative and absolute bounds stayed unchanged. Host lifetime high water mark
was 1,846,976,512 bytes. CUDA allocated and reserved peaks were 1,085,623,808
and 1,281,359,872 bytes.

The refreshed replay retained
`artifacts/replay-smoke-refresh-d3cb1cc/smoke.json`, with SHA-256
`0590d7f12f9c803b269b51b1ba33d51504497ea3d0bc841fdfb746ac23603a18`.
Both scopes answered all 16 questions. All five operational checks passed,
including repeat output, no-op deletion and zero closed private storage.
The token-reference score remained 0/16. This check does not establish decoded
task ability.

The assay prerequisite index is
`assay-execution-evidence-refresh-d3cb1cc/index.json` in the worker's backend
directory. Its SHA-256 is
`4c81a115065f4563382da9299db917089953e51c2bfa402b4c81de730d50b958`.
It binds 18 artifact roles and 7,303,134 artifact bytes. The committed assay
reader verified every path, size and hash without importing Torch, FLA,
Triton, tokenizers or the backend. Exact refresh commands, environments and
exit codes remain under `evidence-refresh-d3cb1cc/` beside the index directory.
Earlier reports remain unchanged.

The actual frozen assay uses Plan 004, the real local tokenizer and one shared
model lifetime. Its fixed ceilings are 2,723,803,136 host bytes,
4,652,050,022 device bytes, 64 MiB of retained artifacts including prerequisites,
1,024,000 consumed tokens and 1,800 seconds checked at operation boundaries.
Admission requires current host and device reserves. Evaluation requires a
persisted passed calibration decision. Neither the refreshed preflight nor
the replay smoke satisfies that task gate.

## Real replay integration

After the backend checks, run the bounded study integration command against
the retained report. Use a fresh output directory for each attempt:

```sh
uv run --locked --extra model python examples/replay_smoke.py \
  --snapshot /home/qvost/Projects/emend/.cache/huggingface/hub/models--linear-moe-hub--Gated-Deltanet-340M/snapshots/c83bdada453cde56932f37be71338df22ca29b7d \
  --evidence /home/qvost/.t3/worktrees/emend/emend-pinned-backend/artifacts/backend/continuation-final.json \
  --output artifacts/replay-smoke-v1 \
  --cache-root /home/qvost/Projects/emend/.cache
```

The completed run retained `artifacts/replay-smoke-v1/smoke.json`,
`fixture.json` and `study/index.json`. Its two treatments answered all 16
questions without operational errors, repeated outputs agreed, repeated
deletion preserved the accepted state, and both scopes closed with zero live
state/readout storage. All five operational checks passed. The token-reference
score was 0/16. Decoded task ability remains unverified and requires Plan 004.

The fixture SHA-256 is
`fbfb4fa4f1dfa83577cd66250de2fe3ced656234f5469c869bc335871adadc5e`.
The smoke report SHA-256 is
`dd0ec96a9a8ce005e0913fd835ce5cce5beea2e2ad7753ad3e7d82f05f93b653`.
Host lifetime high water mark was 1,829,507,072 bytes. CUDA allocated/reserved
peaks were 844,826,112 and 1,130,364,928 bytes, below the frozen ceilings.
The retained fixture includes an actual tokenizer boundary witness and the
study index binds raw answers, costs and execution provenance. This run
establishes bounded integration and supports no performance claim.

## Frozen assay outcome

The original Plan 004 assay completed its run and final frozen CLI inspection
on 12 December 2026. It reached the 1,800-second deadline during calibration
and exited 3. All 928 scheduled event rows remain retained, with 31 complete
calibration scopes, one failed scope and evaluation unopened. Every opened
scope closed with zero live owned state, and the model process exited.

This is an operational resource failure. Task quality remains unresolved, and
the attempt permits neither version two nor representation or learned gates.
The [assay closeout](frozen-assay-v1.md) records commands, environment, partial
observations, resource limits, teardown and artifact hashes. The reviewed
reader fix integrated after original inspection and process teardown preserves
the failed report and rejects an unsupported negative status.
