# Implement sealed sources and cumulative revisions

Planned at commit `dd64825` on 12 December 2026. This plan implements the accepted `context.py` responsibility. The coordinator will incorporate the replay research findings before dispatch.

## Goal

Create a small importable Python package whose sealed source preserves exact original token IDs. Deletions must derive canonical cumulative revisions without touching a model or retokenizing text.

## Current state

`sketch/contracts.pyi` contains declarations only. Its `TokenRecord` owns its separator. `SealedSource.seal` validates stable IDs, BOS and token ownership. `SealedSource.delete` is pure planning. It rejects unknown records and foreign revisions. Repeated deletion preserves logical revision identity. No source package, project configuration or runnable checks exist.

`docs/architecture.md` assigns token and revision bookkeeping to `context.py`, without tensor dependencies. `docs/ownership.md` requires runtime admission to validate requests again under measurement. The study layer needs a checked way to obtain retained original token IDs and distinguish empty or repeated deletion requests.

## Scope and ownership

Own `src/emend/context.py`, its source exports in `src/emend/__init__.py`, `src/emend/py.typed`, and `tests/test_context.py`. Establish minimal `pyproject.toml`, `uv.lock` and `.python-version` for the pure package and focused development checks. The later backend worker may extend the configuration with the resolved CUDA environment. Coordinate the package export file explicitly before another worker edits it. Do not implement the backend, study runner, method adapters, training or a serving API.

Use an isolated worker checkout. Commit the coherent source feature after focused checks. Do not push or integrate it into the user's branch. The coordinator reviews and integrates milestone commits.

## Required behavior

Use immutable value types matching the existing vocabulary for tokenization pins, records, revisions, deletion requests, questions and workload events. Keep token IDs as immutable integer tuples and stable record IDs as distinct typed values. Reject booleans where token integers are required. Reject negative token IDs, duplicate or empty record IDs, malformed tokenization pins and invalid special-token use.

Seal one immutable prefix with one declared BOS and ordered original record blocks. The implementation must define and test whether empty record blocks are admitted. Prefer rejecting them because every deletable record should own a nonempty token interval. A prefix may contain ordinary immutable instructions after BOS. Reject another BOS in record blocks. All retained tokens come from the sealed ledger.

Use a deterministic, documented encoding when hashing source identity. Bind ordered IDs, exact original token blocks, prefix, tokenization artifact and options, policy and BOS. Revision identity binds source identity, a versioned deletion semantic policy and sorted cumulative deletion IDs. Do not depend on process-randomized Python hashing or dictionary string representations.

Validate the complete supplied prior revision against the source ledger. Checking its source ID alone is insufficient. Reject forged IDs, deletion sets and retained lengths. Compute a deletion request from the union of already deleted records and requested records. Request order must not affect its target identity. Empty and repeated requests preserve the prior revision value.

Provide a small checked source operation for resolving a revision's retained token IDs. Return the immutable prefix and surviving original token blocks in order. Expose only information needed by the runner. No replay or model method belongs in this module.

Validate externally constructed deletion requests again before model operations. The runtime must be able to distinguish a stale expected prior revision from a malformed request. This boundary may use a checked context operation. Keep its failure behavior explicit and independent of any tensor library.

Use concise comments where encoding, validation or token ownership needs explanation. Do not add placeholder future APIs or implement every declaration automatically.

## Focused checks

Reuse the installed managed Python 3.11 interpreter. Keep the core package free of third-party runtime dependencies. Resolve and lock focused development tools for tests, formatting, lint and strict type checks. Use ignored project storage for caches. Do not install Torch, FLA or model weights. Preserve a small public package API and include its type marker.

Establish and run `uv run --locked pytest tests/test_context.py`, `uv run --locked ruff check src/emend/context.py src/emend/__init__.py tests/test_context.py`, `uv run --locked ruff format --check src/emend/context.py src/emend/__init__.py tests/test_context.py` and `uv run --locked mypy src/emend/context.py src/emend/__init__.py`. Record the exact commands actually run and their output. These are required new project commands, not checks that existed in the preparation checkout.

The tests must independently establish expected retained token tuples. Cover one BOS and owned separators, canonical union across both deletion orders, empty and repeated requests, all records deleted, altered tokenization identity, unknown and duplicate IDs, foreign and forged revisions, stale requests and malformed token inputs. Include a token-boundary fixture that would fail if deletion reconstructed strings instead of preserving IDs. Do not assert hash literals that merely duplicate the implementation's encoding.

Done means all focused checks pass, imports require no Torch dependency, and no files outside the assigned scope changed. Report checks that were skipped or blocked. A pure source test does not establish model correctness.

## Stop conditions

Report a conflict if the current contract would require changing the sealed-source or cumulative-deletion architecture. Report any required edit outside scope before changing it. A missing model dependency does not block this pure module.
