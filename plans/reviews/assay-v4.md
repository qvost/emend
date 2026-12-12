# Frozen assay status and simplification review

Read-only review on 12 December 2026 at `322bafe70b62d1db097d16880d21749f4d5d759a`.
The improve skill and its audit playbook were readable. This pass applied
correctness, security, test coverage, docs and finding-format guidance. It
examined the assay, CLI, relevant borrowed-weights study path and CPU fixtures
against Plan 004, the architecture and ownership contract. Only this review
and ignored scalar reproduction artifacts were written. No source or model
environment changed.

## Verified finding

### Derive negative status from retained gate evidence

Impact P1. Effort S, including focused inspection and simplification checks.
Fix risk MED because truthful failed and negative reports must remain readable.
Confidence HIGH from an executed scalar reproduction.

The live runner classifies the demonstrated integrity failure correctly. A
report rewrite with valid hashes can bypass the same distinction during
inspection and version-two preparation.

Evidence:

- `src/emend/assay.py:2512` classifies a run as failed when a gate has any
  non-accuracy violation. An order or repeat output mismatch therefore cannot
  become a valid quality-only negative in the original runtime.
- `src/emend/assay.py:2964` recomputes retained integrity and decisions during
  inspection. `src/emend/assay.py:3013` checks shared device windows and outer
  operational errors for a stored negative. It does not require that the
  recomputed stopped decision contains only quality violations. A negative
  status can therefore contradict the integrity failure that inspection just
  verified.
- `src/emend/assay.py:3065` relies on inspection, the stored negative status,
  stopped calibration and unopened evaluation to permit the declared
  simplification. The missing status check admits version two after the
  demonstrated integrity failure.
- `tests/test_assay.py:860` covers hash-valid changes to retained treatment
  facts while leaving decisions unchanged. It does not cover a report whose
  original failed decision remains valid but whose top-level status changes.

Source SHA-256 values used for the reproduction:

| File | SHA-256 |
| --- | --- |
| `src/emend/assay.py` | `8f867a2d7151ff1eaeb11802b3393553dc311bd1ad5abd6e29cbf61b880413d6` |
| `src/emend/study.py` | `f0bfb0cf966f36bb9e691ed6ae1af028197501539c93e0a5ccb085f44f8233a1` |
| `tests/test_assay.py` | `38f79dbe4ae0d92b9d12e6db0641223051f7f6eea95e3f2ebefdc6be0d0e6d1d` |

The focused command used the existing core interpreter:

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/home/qvost/Projects/emend/src .venv/bin/python .cache/assay-v4-review-jq_j6_vi/reproduce.py
```

The executed command passed this script body through `python -c`. The retained
script above reproduces that invocation with a fresh ignored directory.
The reproduction loaded `tests/test_assay.py` with `runpy.run_path`, created
its normal `prepared_run` fixture and enabled wrong answers. A wrapper around
`ScalarScope.answer` returned a different wrong complete answer only while
the fifth scope was active. That scope is the first alternate-order schedule.
All operations and cleanup completed, while its output differed from the
canonical answer. No prerequisite validator was bypassed.

The original run returned `failed`, opened 56 calibration scopes, retained
unopened evaluation and had no primary or cleanup error. Its calibration
violations included `order or repeat greedy output differs from canonical
output` and the three quality thresholds. Inspection returned `failed`.

Changing only the retained report's top-level status to `negative` and
refreshing its index sizes and hashes produced these observed results:

```text
ORIGINAL failed 56 None ()
ORIGINAL_INSPECT failed
FORGED_INSPECT negative
V2_ACCEPTED
```

Expected behavior is refusal to accept that report as a valid negative and
refusal to prepare version two from it. The retained reproduction directory is
`.cache/assay-v4-review-jq_j6_vi/`. Its `run/report.json` contains the rewritten
status and unchanged integrity violation. Its `run/index.json` binds those
bytes. Its `v2/manifest.json` is the accepted version-two output. These are
synthetic CPU artifacts, independent of the real assay output directories.

The fix should derive or validate status against the recomputed decisions and
integrity before allowing a valid negative. The simplification gate should
require quality-only failure explicitly. Focused CPU checks should retain the
valid quality-only negative path and reject this status-only rewrite. This
finding permits no model retry or change to the frozen task policy.

## Verification limits

One scalar reproduction ran and exited zero. It establishes the inspection
and preparation control-flow gap only. It does not show an honest runtime
misclassification, a hardware failure or a defect in the actual running assay.
No broad test suite was repeated. `git diff --check` passed before and after
this review file was written.

BLANK registry and discovery searches returned no matching assay reference.
No external source changed the finding. The earlier startup ceiling,
interruption output and chronological cleanup findings were treated as resolved.
Canonical token steps, exploratory task thresholds and the documented timing
limits are accepted choices. Efficient replay remains required for future
learned-cost claims.

This pass did not run a model, tokenizer, CUDA kernel, dependency audit,
representation trial, learned method or exhaustive fault combination search.
It did not inspect the live real-assay outputs. No broader security or
performance verdict follows from this review.

## Resolution

The assay worker committed the two-file fix as
`81d4b08f69b6f917726cdcb48f3a8292c616cfb5`. Coordinator v5 read both files
and the complete diff. An independent reviewer found no blocking issue and
confirmed that the prerequisite fixture bytes did not change.

The runner and reader now share an exact set of three quality violations.
The reader rejects unsupported statuses and passed or negative statuses that
contradict recomputed gate decisions. Simplification explicitly requires a
quality-only calibration failure with evaluation unopened. Failed partial
reports remain readable.

Integration waited until the original real assay, its final frozen CLI
inspection and model teardown completed. The real run exited 3 after its
deadline. Inspection exited zero with unchanged execution source. The fix
changes no backend, task, numerical bound, resource limit or CLI byte.

The tightened root reader accepted the retained failed report and produced
the same scalar inspection receipt as the original reader. It rejected the
retained synthetic negative with `report status differs from recomputed gate
decisions`. It also rejected simplification from the real resource failure.
All three checks blocked model runtime and tokenizer imports. The root
receipt is `.cache/coordinator/status-review-v5-root.json`.

Focused verification passed in the existing core environment. All 59 assay
tests passed in 79.44 seconds. Ruff, formatting, strict typing and the staged
diff check passed with these commands:

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src .venv/bin/python -m pytest -q --basetemp=.cache/assay-v5-root-tests tests/test_assay.py
.venv/bin/ruff check src/emend/assay.py tests/test_assay.py
.venv/bin/ruff format --check src/emend/assay.py tests/test_assay.py
PYTHONPATH=src .venv/bin/mypy --strict src/emend/assay.py tests/test_assay.py examples/frozen_assay.py
git diff --cached --check
```
