# Emend

Editable LLM inference research by Shaligram Labs.

Emend investigates whether a frozen recurrent LLM can revise its memory after interacting context deletions at lower total cost than replaying the retained context.

The exact source module, deterministic replay runner and frozen assay are implemented. They preserve original token blocks, check cumulative deletions, isolate question storage and retain failure and cost evidence. The pinned CUDA backend passes bounded compatibility, continuation, storage ownership and real replay integration checks. Real frozen-model task ability, repair quality and performance remain unverified.

## Research question

Can a joint repair operator use the original model state, compact record descriptors, and a cumulative deletion set to approximate the same model reading only the retained tokens?

The proposed method captures descriptors during one factual read and predicts corrections to the complete recurrent state, including convolution buffers. Each edit starts from the original state. Independent question copies keep later queries from changing it.

Compare the complete workload against tuned checkpoint replay, Unwrite, matched additive repair, and a simple pooled-set repair. Count descriptor capture, persistent storage, failed attempts, fallback replay, and questions. Multiple deletions and learned cache editing already have prior art. The proposed advantage still needs an experiment.

## Preparation

| Document | Contents |
| --- | --- |
| [Research brief](docs/research-brief.md) | Proposed method, scope, starting backend, and unresolved questions. |
| [Architecture](docs/architecture.md) | Python modules, study runner, adapters, and state flow. |
| [Ownership contract](docs/ownership.md) | One runtime per treatment, candidate acceptance, query copies, and cleanup. |
| [Experiment plan](docs/experiment-plan.md) | Ordered implementation gates and stop conditions. |
| [Evaluation protocol](docs/research/evaluation.md) | Retained-token oracle, data splits, baselines, cost, and statistics. |
| [Prior art](docs/research/prior-art.md) | Existing work, overlap, and remaining novelty gaps. |
| [Backend investigation](docs/research/model-backend.md) | Selected checkpoint, complete state, source constraints, and gradient paths. |
| [Source inventory](docs/sources.json) | Pinned upstream revisions and inspection limits. |
| [Interface sketch](sketch/contracts.pyi) | Declarations for the proposed API. |
| [Example manifest](sketch/run.example.json) | Draft experiment choices and unresolved fields. |
| [Glossary](GLOSSARY.md) | Domain terms used throughout the project. |
| [Implementation status](plans/README.md) | Milestone evidence, ownership and current gates. |

## Development

The core package requires Python 3.11 or later and has no third-party runtime dependencies. Use the locked development environment for its focused checks:

```sh
uv sync --locked --python 3.11
uv run --locked pytest tests/test_context.py tests/test_study.py tests/test_assay.py
uv run --locked ruff check src/emend tests examples
uv run --locked ruff format --check src/emend tests examples
uv run --locked mypy src/emend
```

All 64 source tests, 62 study tests and 57 assay tests pass on Python 3.11.18, with Ruff and strict mypy checks. The [source tests](tests/test_context.py) cover retained token examples, cumulative deletion orders, invalid revisions and a token-boundary counterexample. The [study tests](tests/test_study.py) use scalar CPU doubles to check adoption, independent questions, partial outputs, resource failures, cleanup and bounded artifacts. The [assay tests](tests/test_assay.py) check one shared model lifetime across 224 scopes, calibration gating, decoded scoring, evidence inspection and failure retention. These deterministic checks establish no model quality or timing result.

## Next milestone

Run the frozen assay on separate calibration and evaluation contexts. The refreshed source-bound evidence passes numerical, ownership and replay checks. The real replay smoke completed 16 questions with no operational errors, but its token-reference score was 0/16. Timer, interruption and cleanup fault checks pass. Correction capacity and learned repair depend on a usable decoded task result. The [execution record](docs/execution.md) gives the model environment, commands and bounded evidence.

The initial scope is deletion of records from a sealed source. Insertions, replacements, appending after repair, and serving APIs require later work. Approximate state repair does not establish privacy erasure or undo external actions.
