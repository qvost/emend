# Backend source review v6

Reviewed commit `0b5c96948824a21b17f59cbee127908469e5c527` against
`f95ce7408ed3653c1a0d30ac2ff56ebbff026b35` in
`/home/qvost/.t3/worktrees/emend/t3-005a2a1c`.

Read both changed files end to end and the full diff. The review followed
Plan 005, the preparation-accounting decision, and the architecture and
ownership contracts. It inspected installed pinned FLA cache, layer,
convolution and recurrent-output code, plus the installed PyTorch graph
context. No tests, model imports, tokenizer calls, installs or GPU commands
ran. Only this review artifact was written.

## Finding

P1. Capture context failure can replace the primary error and leave the capture
stream current.

- Location is `src/emend/backend.py:585`, the `torch.cuda.graph` context around
  `_body`. Related test location is `tests/test_backend.py:1234`.
- Trigger is a failure from `capture_begin`, or a body exception followed by a
  failure from `capture_end` or the graph context's stream restoration. A
  capture-invalidating CUDA operation can raise in the body and make
  `capture_end` fail. The body exception can also be `KeyboardInterrupt`.
- The installed
  `/home/qvost/.t3/worktrees/emend/emend-pinned-backend/.venv/lib/python3.11/site-packages/torch/cuda/graphs.py:179`
  enters its stream context before `capture_begin`. If `capture_begin` raises,
  Python never calls that context manager's `__exit__`. At line 185, its
  `__exit__` calls `capture_end` before stream restoration, without `finally`.
  A failing `capture_end` therefore skips restoration and replaces the body
  exception through ordinary exception-context chaining.
- Impact is loss of the ordered primary and cleanup error contract. In
  particular, an interrupt can be reduced to a classified device error in
  retained study evidence because `study._errors` does not traverse implicit
  exception context. The later preparation reset, graph cleanup and caller
  also run after an un-restored stream selection. `_lease` cannot repair this
  because it receives only the context manager's replacement error.
- Minimal fix is to enclose graph construction, entry and exit in an explicit
  outer `torch.cuda.stream` context. Retain body `BaseException` inside the
  graph block until graph exit finishes. Retain capture-entry/exit and outer
  stream-restoration failures separately, then raise the original failure or
  a `BaseExceptionGroup` in body, capture, restoration order. Keep the graph
  registered until reset succeeds and keep existing cleanup failures ordered
  afterward. Preserve PyTorch's capture preparation behavior.
- Add a CPU scheduling double that uses the actual installed
  `torch.cuda.graph` context and covers failed begin, body plus failed end,
  interruption plus failed end, and failed stream restoration. The current
  capture-body test replaces `torch.cuda.graph` with `nullcontext`, so it
  proves graph registration but cannot expose this context failure.

No additional high-confidence defect was found in the two-file change.
The separate study/assay persistence contribution remains outside this review.

## Checked mechanism and limits

Pinned FLA selects the same fused recurrent kernel for initialized one-token
eval calls under `no_grad`. It returns fresh FP32 recurrent outputs and updates
single-token convolution caches in place. The backend copies the 24 outputs
back into static inputs, maintains all layer and cache cursors explicitly,
checks finite logits per token, and accepts state at the original replay,
query-ingestion and feedback boundaries. Durable fields and cloned readouts
remain separate from the workspace. Failed leases poison the workspace, and
scope teardown retains ownership when graph reset fails.

Preparation includes three real warmups and one validation replay in aggregate
and separate input counts. Capture recording charges zero model inputs.
Preparation and reset durations are retained, with reset time inside whole
preparation time. Explicit workspace tensors contribute to owned memory,
while unknown graph intermediates remain `null` with allocator peaks retained.

The supplied prior CPU check results were not rerun. The retained short pilot
tested a separate prototype on the eager baseline. It does not verify this
integrated commit. Exact complete-field and readout parity over representative
577-to-1,673-token streams, full 128-token decoding, actual CUDA capture failure
cleanup, repeated graph lifetime allocation, and source-bound prerequisite
refreshes remain unverified by this source review. Those gates still control
GPU execution and fresh assay admission.

The coordinator proposed the narrow capture fix described above during review.
That approach resolves this finding if the outer stream context encloses graph
construction, entry and exit, and every primary, capture and restoration error
is retained in order. This report remains bound to the baseline commit and
does not certify an implementation of that fix.

## Resolution

The coordinator corrected `_capture` in `4b69425`, integrated locally as
`f04a0c8`. An outer stream context now restores the caller's stream after
capture-entry or capture-exit failure. The method retains body, capture and
restoration errors in that order, including interrupts. It keeps the installed
PyTorch capture preparation and the captured model body unchanged.

A separate read-only review found no blocker in that correction. Four focused
CPU cases use the installed PyTorch graph context with stream and graph
scheduling doubles. They cover failed capture entry, body plus capture-exit
failure, interrupt plus capture-exit failure, and stream-restoration failure.
All 49 backend CPU cases passed in 8.41 seconds. Ruff, formatting, strict
optional backend typing and whitespace checks passed. Exact commands, source
hashes and raw output are retained under
`.cache/coordinator/backend-v6-001/`.

These checks hide CUDA devices and deny Triton's unused benchmark callback.
They use the installed FLA Cache, but execute no model or GPU kernels. Actual
CUDA capture cleanup and the longer parity checks remain unverified. The new
tests also do not cover successful capture followed by an inner stream
restoration failure.
