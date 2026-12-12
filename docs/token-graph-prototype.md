# Exact token graph pilot

The single synthetic CUDA graph pilot passed on 12 December 2026. It completed
in `51.411475255` seconds with launcher and model-child exit codes zero. All
23 exact comparisons passed. This permits production implementation and its
further verification. It establishes no frozen-assay result or learned speedup.

The tested root was `f95ce7408ed3653c1a0d30ac2ff56ebbff026b35`. Its backend
remained the eager implementation with SHA-256
`c14f91e441245da4dcbeac68f5f010324d95f909eb312348d58ef5033e84701d`.
The candidate was an ignored prototype imported by the validation child. It was
not part of the package. The [original failed assay](frozen-assay-v1.md) remains
unchanged. [Plan 005](../plans/005-exact-token-execution-recovery.md) governs
recovery and the later task gates.

## Execution and mechanism

The environment was Torch 2.7.1+cu128, Triton 3.3.1 and FLA commit
`fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5` on the existing RTX 4050 Laptop GPU.
Weights, precision, kernels and the initialized single-token model call stayed
unchanged. The first token of an empty cache remained eager.

Each graph scope owned its own static input, complete cache and allocator pools.
The graph copied all 24 new FP32 recurrent outputs back into its stable inputs.
The 72 BF16 convolution buffers retained their storage addresses. The prototype
restored values and Python cache references after preparation, then advanced
all 25 cache cursors explicitly on each actual continuation. It cloned durable
readouts before workspace reuse. A separate captured state-finiteness reduction
ran at the existing answer validation boundaries.

The backend owner ran this exact argument array from the project root:

```json
[
  "/home/qvost/.t3/worktrees/emend/emend-pinned-backend/.venv/bin/python",
  "/home/qvost/.t3/worktrees/emend/emend-pinned-backend/artifacts/backend/token-graph-prototype-v1/validate.py",
  "--execute",
  "--snapshot",
  "/home/qvost/Projects/emend/.cache/huggingface/hub/models--linear-moe-hub--Gated-Deltanet-340M/snapshots/c83bdada453cde56932f37be71338df22ca29b7d",
  "--output",
  "/home/qvost/.t3/worktrees/emend/emend-pinned-backend/artifacts/backend/token-graph-prototype-v1/run-001"
]
```

The binding and closeout retain the full controlled environment. They record
offline local weights, project disk caches, one thread, disabled TF32,
`FLA_CONV_BACKEND=triton` and `FLA_USE_TMA=0`. One launcher started one model
child. There was no retry, fallback, tokenizer execution or assay invocation.

The attempt had a 230-second child operation check, a 235-second termination
boundary and a 240-second total limit. Its host ceiling was 2,723,803,136 bytes,
device ceiling 4,652,050,022 bytes and artifact cap 67,108,864 bytes. Admission
required at least 1 GiB available host reserve and 512 MiB free device reserve.
The input allowance remained 1,024,000. The attempt consumed 2,529 inputs,
including preparation, and emitted 86 tokens.

## Exactness and ownership evidence

Two previously declared synthetic streams covered lengths 1, 3, 4, 5, 63, 64
and 65. Each of the 14 prefix cases matched every one of the 96 persistent
tensors, all logits, 25 cache cursors and the state-handle cursor using exact
equality. Matching next-token IDs alone was insufficient.

The other comparisons covered two answer branches, eager/graph answer equality,
interleaved scopes and five bare timing pairs. The parent and two branches had
288 distinct persistent storages. Questions left their parent unchanged. Two
scopes had disjoint static fields and independent model/state-validation graph
pools. All three scope ledgers closed with zero owned state and readout bytes.
Both workspaces reset their graphs and released their explicit tensor storage.
Shared close succeeded, with no cleanup errors.

All 17 bound source files and 203 prior files matched their original sizes and
hashes. The child PID was absent after collection and the final compute-process
query returned no applications. Stderr was empty.

## Resources and timing limits

Across 91 resource observations, host lifetime high-water memory was
1,780,162,560 bytes. The maximum measured CUDA peak was 1,035,064,320 allocated
and 1,201,668,096 reserved bytes. Minimum observed available host memory was
2,929,344,512 bytes and free CUDA memory was 4,746,903,552 bytes.

After shared close, the allocator retained 26,476,544 allocated and
1,069,547,520 reserved bytes. These residuals are separate from the zero-owned
scope and workspace ledgers. The process exited. CUDA duration and an isolated
host peak remain unmeasured. Prototype files and closeout totaled 530,214 bytes.

Five paired runs retained synchronized wall measurements for each declared
region. The report keeps all 30 rows and their summaries. Every pair ran eager
before graph, so order effects were not balanced. Replay wrappers used 65 input
tokens. Answer wrappers used three query tokens and an eight-token generation
bound. Bare regions excluded workspace import and export. These regions cannot
establish full-assay time, full-answer performance or a production speed claim.

Preparation retained eight attempted and eight completed inputs, plus its
timings. Scope ledgers counted 2,196 inputs. Direct eager bare calls added 325
inputs and preparation added eight, giving 2,529 total without double counting.
Restoring logical cursors did not remove preparation work.

## Retained artifacts and next gate

Artifacts stay local under
`/home/qvost/.t3/worktrees/emend/emend-pinned-backend/artifacts/backend/`.
The `token-graph-prototype-v1/` directory contains the binding, scripts, probes,
construction checks and `run-001` output. Its sibling closeout records the
command, environment, hashes, process checks and complete scalar summary.

| Artifact | SHA-256 |
| --- | --- |
| `token-graph-prototype-v1/binding.json` | `b8cc17443cf911b33ac719675552849116ea086236a8905c8429a7aeeb0a11bc` |
| `token-graph-prototype-v1/prototype.py` | `ae2f7521a8e67ac5cc47468187b5b06f6dc04e5166072adf4d92a915e04de7fe` |
| `token-graph-prototype-v1/validate.py` | `b66a6fced26c71d7cd389f3763f58527206aa02329e6060d93642e12bd44cab2` |
| `token-graph-prototype-v1/run-001/report.json` | `4db9994d3d985d1b1da9abca881c02e812d8ad3c3a023a95b02a5a5f6088bd57` |
| `token-graph-prototype-v1/run-001/receipt.json` | `340482239652f1420fe0361d46785c7500d1a84ba6a1a7195bc9f0cb20340e6b` |
| `token-graph-prototype-v1-closeout.json` | `908b58416ec4e9d0c9094b0418af75882232a81e62c39a9547b60809a66ea0dc` |

The coordinator independently inspected the scalar report, all exact comparison
rows, timing arithmetic, source guards, retained artifacts and closeout digest.
The production backend remains under implementation. Longer representative
streams, 128-token decoding, injected failures, repeated graph lifecycle and
source-bound numerical/replay refreshes must pass before a fresh assay.
