# Plan 018: Compare CPU snapshots with independent recomputation

## Status and authority

Planned against `d4e96ddaeed2f95e4e0d802fea4a51517875e184` on 13 December
2026. The coordinator owns this plan, its index, review, integration and pushes.
The user authorized implementation and focused verification and waived routine
approval. The executor receives an isolated worktree and owns only the new
`tests/test_cpu_snapshot_recompute.py`. It makes no commits or pushes.

Plans 013 and 014 implement the CPU snapshot path. Plan 015 persists its
explicitly ineligible diagnostics. Plan 017 is a disjoint ordinary preflight
reader and is not a dependency of these controls. No real-model, configuration,
tokenizer, checkpoint, CUDA, driver, graph or workspace operation is authorized.

## Missing evidence

Plan 006 requires independent canonical recomputation with reuse disabled.
Current CPU fixtures advance fields by token count and return a constant
preferred-token readout. They compare imported storage with its saved source.
Those controls prove copy integrity and ownership, but cannot detect a wrong
retained stream of equal length or establish independent continuation equality.
The read-only execution readiness audit recommends this bounded control unit
before designing CUDA snapshot support. It found an unfinished requirement,
not a defect in the accepted CPU milestones.

Exercise the existing backend and causal context with a deterministic synthetic
writer whose state and readout depend on token values, token order, field and
layer. Compare actual miss and hit states against fresh replay without any
snapshot operation. Continue independent imports and compare their complete
state, readout and query behavior against independently replayed references.

This establishes synthetic CPU reference evidence only. Full canonical model
parity, CUDA completion, graph/workspace isolation, resource fit and scientific
eligibility remain separate gates. The full objective remains incomplete.

## Source binding and ownership

Read the complete new plan, fixture module and relevant runtime/backend/copier
implementations before writing. These source pins must remain unchanged:

| File | SHA-256 |
| --- | --- |
| `src/emend/backend.py` | `1eefb8949fee04b3fd673990c33c9cc254f096244f7bec7c947b44d6b8b3a8c1` |
| `src/emend/_snapshot_tensors.py` | `a88b1d589e50610790e158b6da4ac4e9abbab70324df037647fa06ece0f13da2` |
| `src/emend/_cpu_snapshot_runtime.py` | `5bc0f1a023445914eb53ec6002e8aa984e130efe237c99d1b1a4a1fa81a9d357` |
| `src/emend/context.py` | `2c1a9359da8702531ec2c03368ee2c601e906cd2def1953d990d882ac48f28a7` |
| `src/emend/study.py` | `bd308e6a9bac95a755c44d0c4a2a01367af5786bfb318527f23d6de15ad28423` |
| `tests/test_cpu_snapshot_runtime.py` | `2f2fc70df93a655e039edfbd256f131cda063b334c249ccbb55a7c2e9a410eb9` |
| `tests/test_cpu_snapshot_artifacts_runtime.py` | `dd2ae6a924ab080bde18f2336f5396b56cdd11619c92e000c862a8e0a0f25578` |

Read Plans 006, 008, 013 and 014 and the architecture and ownership contracts.
The worker may add only the named test module. Production source, existing
tests, plans, package exports, dependencies, environment, historical scientific
artifacts and frozen protocol remain read-only. A production defect requires
an honest stopped delivery and a separately reviewed correction unit.

BLANK registry searches for `recurrent state verification` and `tensor snapshot
continuation` found no matching backend blocks. Discovery for `independent
snapshot recomputation` returned an ASCII game engine. It does not implement
recurrent snapshot validation. Use the inspected existing CPU fixture guards
and production path without adding a dependency.

## Guarded deterministic writer

Reuse the existing optional fixture import and guards as Plan 015's runtime
module does. The new module runs alone in its process. Preserve all CUDA,
driver, Triton runtime, real-model and loading denials, uninitialized-CUDA
assertions and frozen eval storage placeholders. Provide a separate writer
rather than inheriting the token-count behavior unchanged.

Its arithmetic must remain finite and exactly representable in FP32 recurrent
fields and BF16 convolution fields and logits. Use small bounded integer
recurrences or another explicit exact construction. The transition must depend
on previous state, each token value and order, layer and field identity. Keep
all 24 layers, 96 fields, full BF16 `(1, 1, 32000)` readout and 26 cursors.
Include signed zero and check its raw bits. Avoid random or tolerance-based
comparisons. Document the fixture's transition and manually check at least one
short history, so a second call to the same writer is not its only oracle.

Show that changing a token and permuting equal-length tokens change the
reference state or readout. Check field and layer discrimination. These are
controls on the writer, not scientific observations. Query readout must depend
on history rather than always preferring the same token. Include both EOS and
answer-bound stopping examples under the unchanged EOS and answer semantics.

## Independent reference and complete comparison

For each of the four canonical revisions used by the existing forward,
reverse and union schedules, obtain retained IDs through
`SealedSource.retained_tokens`. Independently check the small fixture's exact
expected token tuple from its literal prefix and record ledger. An equal-length
wrong tuple must fail a complete comparison. Do not derive reference tensors
from a saved payload, imported allocation, captured miss clone or fingerprint.

Use a separately constructed guarded storage placeholder and a fresh backend
scope for each reference. Call ordinary replay with reuse disabled. Reference
weights never acquire a SnapshotOwner or use save/materialize. Keep reference
forward inputs and counts separate from the diagnostic weights and workload
counters. Close every reference scope and placeholder in a finally path.
Additional reference storage is test instrumentation and is not a whole-process
resource claim or part of the diagnostic's observed ownership total.

Compare the actual result of the causal context demand before question mutation
for every first miss and later hit against that independent reference. Retain
the existing event loop and publication ordering; use a typed test observation
wrapper around the existing demand seam. Assert actual hit/miss classifications
and earlier successful same-origin publication, not expected counts alone.

One complete comparison covers all raw bytes of the 96 tensor fields and full
readout, dtypes, shapes, device, required metadata, signed zero, cache/layer
cursors and handle cursor. Check fresh cache/layer/state/conv containers and
nonoverlapping full storage intervals while compared objects are live. Pointer
inequality and fingerprint equality alone are insufficient.

## Continuation, branches and failures

Materialize two independent scope states from one saved canonical origin.
Continue them with distinct fixed suffixes through `StateBackend.consume` and
compare with fresh ordinary replay of that origin's retained IDs followed by
the same suffix. Also compare against replay of the complete concatenated
stream, so segmentation does not define the reference. Confirm that consume
returns fresh storage and leaves the parent unchanged and unstamped continuations
cannot acquire a canonical replay origin.

Fork independent question scratch states, compare emitted IDs, EOS or bound
stopping and complete resulting scratch payloads against fresh reference
branches. Interleave two backend scopes and branches. Release one scope, then
rematerialize and confirm the saved snapshot and other live branches remain
unchanged. Compare bytes and storage independence before and after mutation,
continuation, answer and release. Do not add a second copier or treatment loop.

Include a repeated deletion control showing no new demand, lookup, copy or
forward, with unchanged accepted identity and bytes. Include a failed first miss
and a failed later hit at a real existing copy or observation seam. Preserve
failed attempted classifications, no fallback or retry, skipped later rows with
null lookup and safe final physical closure when accounting is available.
These controls must use the new token-sensitive fixture. Existing failure
semantics and scientific eligibility false remain unchanged.

## Focused verification and delivery

Create an ignored `.cache/tmp-plan018` directory. Use its absolute path for
TMPDIR because `/tmp` previously returned EDQUOT. No installation or dependency
resolution is permitted. Run only the new optional test module:

```sh
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
PYTHONPATH=src OMP_NUM_THREADS=1 \
/home/qvost/.t3/worktrees/emend/emend-pinned-backend/.venv/bin/python \
-m pytest -p no:cacheprovider tests/test_cpu_snapshot_recompute.py -q
```

Use the same guarded optional interpreter for strict typing:

```sh
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src OMP_NUM_THREADS=1 \
/home/qvost/.t3/worktrees/emend/emend-pinned-backend/.venv/bin/python \
-m mypy --strict --follow-imports=silent --cache-dir=/dev/null \
tests/test_cpu_snapshot_recompute.py
```

Use the existing core interpreter for Ruff and formatting, then check whitespace:

```sh
/home/qvost/Projects/emend/.cache/core-env/bin/python -m ruff check \
tests/test_cpu_snapshot_recompute.py
/home/qvost/Projects/emend/.cache/core-env/bin/python -m ruff format --check \
tests/test_cpu_snapshot_recompute.py
git diff --check
```

Retain exact argv, environment, exit codes, counts, warnings, every failed check
and every correction under `.cache/tmp-plan018`. Deliver REPORT, HANDOFF, source
and plan bindings, final test hash and the full new-file patch uncommitted.
The worker becomes read-only at its terminal result. The coordinator reads the
whole file and every hunk, obtains independent review, runs focused final-byte
checks and integrates one coherent reviewed milestone by a normal push.

## Stop conditions and claim limits

Stop for source drift, a second editable implementation file, a real-model or
CUDA requirement, weaker comparison or guard semantics, unknown storage custody,
missing tools, or two failures after one focused correction. Report the original
failure and concrete cause where known. Do not adjust production behavior or
scientific policy to make the fixture pass.

Acceptance requires independent reference construction, token/order sensitivity,
complete comparisons, continuation and branch isolation, honest causal failures
and the focused checks. No implementation has run under this plan yet.

The failed full-parity report remains 33/40 pairs and 41/48 comparisons, with
lifecycle and mutation unreached. Fresh numerical preflight and replay, a fresh
18-role bundle, simultaneous resource and complete-attempt output fit, reviewed
CUDA execution and frozen task gates remain unresolved. Plan 015's exact
reservation covers already formed finite bytes only. Original resource failure
does not admit v2. Representation and learned work remain gated. Future learned
cost claims require tuned replay and justified quality and numerical policy.
