# Boundary validation graph review

The coordinator reviewed `6307237c692548d38a5ff8ef6f833fb7758de994` against
`8378c64b8c68266010b028026aece0ed0111aac1`, then corrected the independent
review finding in `fb09a466a35557138d9ef1add191fc2537412201`. Both commits
are integrated. Only `src/emend/backend.py` and `tests/test_backend.py` changed.
This is a reviewed implementation candidate. CUDA parity and assay admission
remain pending under [Plan 005](../005-exact-token-execution-recovery.md).

## Mechanism

The original model graph reduced all 96 persistent state tensors on every
token. The caller rejected invalid state only at replay, query ingestion and
feedback boundaries. The change captures that reduction in a second private
graph and invokes it at those same boundaries. Per-token finite-logit checks
and model arithmetic remain in the model graph.

Both graphs register before capture. The ledger counts both graphs and the
validation output. Cleanup attempts model reset followed by validation reset.
A failed reset retains its graph, pool and all workspace buffers. Buffers are
released only after neither graph remains live.

Preparation still has five events and four real model inputs. Validation
initialization and both captures occur inside the zero-input recording event.
Enclosed reset time is removed from that event because it has its own reset
window. Cursor restoration does not remove preparation input costs.

## Independent finding and correction

The installed PyTorch graph context can finish capture, then fail while
restoring its inner stream. The original candidate registered the exposed
pool only after normal context exit. A later failed graph reset could then
retain a live graph without its available pool token. Existing tests covered
outer stream restoration only.

The correction attempts pool registration after either normal or exceptional
graph-context exit, before outer stream restoration. It preserves body,
context, pool-query and outer restoration failures in order. Focused tests
cover both graphs, inner and combined stream failures, failed reset with
retained pools and buffers, and successful cleanup on retry.

## Verification

The coordinator read both original files, the complete candidate diff and the
correction. A fresh independent review found the issue above. The coordinator
confirmed it against the installed PyTorch context and fixed it directly.

All 91 focused backend CPU tests pass on the corrected bytes. Strict typing
of the four requested model files, Ruff, formatting and whitespace checks
also pass. The check uses the pinned Python and installed FLA Cache, hides
CUDA, denies GPU benchmark execution and asserts CUDA remains uninitialized.
FLA platform warnings and one pytest warning remain in the raw streams.

The integrated source hashes match the tested worktree exactly:

| File | SHA-256 |
| --- | --- |
| `src/emend/backend.py` | `ed8fcb8ac4c36ef835cf767d975e51b4873e6d90121cc459ed928bb27c640223` |
| `tests/test_backend.py` | `1ef0c891ea0ba7dd2b195a6cd339c824310fb6bfccba67d7c1b0a31439d7a1fb` |

Exact commands, source bindings, raw stdout/stderr hashes and review receipts
are retained locally under `.cache/coordinator/boundary-review-v8-001/`.
`resolution.json` has SHA-256
`38b1e76963a473f3117546832dad4caeb8d3fa575a5c938228ef9eef90a9b6e6`.

These CPU checks establish no CUDA exactness, capture cleanup, throughput,
task quality or assay fit. The earlier long parity and efficient-policy
diagnostic used the preceding source. Their bindings remain immutable.
Further CUDA work needs fresh scripts, bindings and readers that inventory
both graphs and their pools. The [execution investigation](../../docs/execution-recovery.md)
records the retained outcomes and remaining gates.
