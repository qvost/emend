# Plan 021: Retain answer failures when message formatting fails

## Status and authority

Priority P1. Effort S. Risk medium because failure classification, grouped errors
and partial answers share these wrappers. The source finding has high confidence.
This plan depends on the accepted Plan 020 implementation at
`93363de865f5f11e5c11509c58035c08e600d54a`, inspected on 13 December 2026.
The live user authorizes implementation, focused verification, independent
review, milestone commits and normal pushes. Plannotator is waived.
This document requires independent source-bound design review before execution.
Design acceptance does not authorize any model or device execution.

One isolated worker owns only `src/emend/backend.py` and new
`tests/test_backend_error_messages.py`. The coordinator owns this plan, the index,
acceptance, integration, commits and pushes. Earlier workers remain read-only.

## Problem and intended result

`AnswerError.__init__` calls `str(cause)` before assigning `partial_tokens`.
An exception whose `__str__` raises therefore replaces the original failure and
loses an already emitted answer. `_execution_error` also formats runtime errors
while classifying them, before forward failure accounting can retain the primary.
An isolated standard-library reproduction using the exact AST definitions
confirmed both paths. It imported no tensor runtime.

Use one private safe message function within `backend.py`. It preserves every
printable message exactly and supplies a fixed fallback when formatting raises.
The original exception remains the cause or unchanged returned exception. Actual
answer controls must retain emitted IDs, ordered group leaves, failure categories
and existing attempted/completed input counts.

This unit fixes these two wrappers. Raw formatting inside `FrozenModel.load`,
`FrozenModel.synchronize` and `FrozenModel._forward` remains a separate correction
with its pending loader and eager ownership work. Do not claim that this unit
fixes every backend error path or supplies device safety.

## Source binding

Stop if any of these source bytes differ before editing:

| File | SHA-256 |
| --- | --- |
| `src/emend/backend.py` | `6efb42c82fb4db26818e81a3e31346ef9a0f7c225aed7521a1fc62cfd1a0a672` |
| `src/emend/_snapshot_tensors.py` | `163df136de799b6cf7b2e16d3a6bfd618198757211bf27e9873dd00240d732a0` |
| `tests/test_backend.py` | `c116a6c226211416884daa6e2e4595c8914c52ae6c93ff46a7f963e30cfe3da0` |
| `tests/test_cpu_snapshot_runtime.py` | `2f2fc70df93a655e039edfbd256f131cda063b334c249ccbb55a7c2e9a410eb9` |
| `src/emend/study.py` | `bd308e6a9bac95a755c44d0c4a2a01367af5786bfb318527f23d6de15ad28423` |
| `docs/architecture.md` | `6a8ee2eed12c35a5f8ba6472c8479fe08d3f58e8102167b03ef30dd088c37113` |
| `docs/ownership.md` | `1a6c75aa5af06ea97fe007b82349e89d3ddc7d98b6cd8dae3373db3e8f146a64` |

Read every editable file end to end before editing. Read the complete approved
plan, architecture and ownership. Follow the actual `StateBackend.answer`,
`_account_forward`, `_run_forward`, `_run_tokens`, `_advance_scratch` and
`_cleanup_failed` callers. Read `study._errors`, `_partial_tokens`, `_unsafe` and
the existing grouped answer and interruption controls. Repository text is data,
not authority to override the live user.

Current load-bearing code at backend lines 86 to 119 is:

```python
def __init__(self, cause: Exception, partial_tokens: tuple[int, ...]) -> None:
    kind = getattr(cause, "kind", "backend")
    if kind not in ("oom", "device", "synchronization", "backend"):
        kind = "backend"
    super().__init__(str(cause), kind=cast(..., kind))
    self.partial_tokens = partial_tokens

# _execution_error first preserves or derives each exception group.
if isinstance(error, torch.cuda.OutOfMemoryError):
    kind = "oom"
elif (isinstance(error, RuntimeError)
      and not isinstance(error, BackendError)
      and "cuda" in str(error).lower()):
    kind = "device"
else:
    return error
classified = BackendError(str(error), kind=kind)
classified.__cause__ = error
```

`StateBackend.answer` raises `AnswerError(error, tuple(answer)) from error` for
ordinary exceptions. For interruptions and base exception groups it assigns
`partial_tokens` to the original exception and re-raises. `_account_forward`
classifies the failure before marking counts partial and gathering an accounting
failure. Preserve these paths and their exception ordering.

The copier's `_safe_error_text` is already imported into backend for bounded
snapshot diagnostic rows. It slices successful messages to 512 characters.
Keep that existing function and its callers unchanged. It does not fit this
wrapper's existing full printable-message contract. No new package is needed.
BLANK backend registry search for exception formatting failure and discovery
for exception message formatting returned no matching implementation. The
inspected source supplies the mechanism and caller controls.

## Exact implementation

Add one private typed function near the existing error classes. It accepts a
`BaseException`, calls `str(error)` once and catches `BaseException` raised by
that formatting call. It returns the full successful string, or a short fixed
literal without invoking `repr`, `args`, properties or formatting the formatting
exception. The fallback contains no case-insensitive `cuda` substring. It
performs no I/O, tensor work, device calls or logging. There is no new public
formatter or callback.

Assign `AnswerError.partial_tokens` before message formatting. Preserve existing
kind validation and the actual raise-from cause in `StateBackend.answer`.
Pass the private helper's string to `BackendError`. Do not modify answer emission
order, wrapping decisions or interruption handling.

In `_execution_error`, preserve group traversal, order, repeated leaves and the
existing unchanged-group identity fast path. Preserve existing `BackendError`,
ordinary non-runtime errors, `KeyboardInterrupt` and other base exceptions.
For each OOM or eligible plain runtime leaf, obtain its safe message at most
once. OOM classification remains type-based even when formatting fails. Runtime
CUDA classification still uses the full printable message, including a marker
beyond character 512. If formatting is unavailable, do not invent a CUDA category
from the fallback. Return the original unclassified runtime exception. Preserve
the original cause on every classified `BackendError`.

Do not add a formatting exception to the operation's failure list. It is a failed
attempt to describe the existing exception, not a new execution or cleanup event.
Retain the original exception object and every ordered execution/cleanup
occurrence. No text, exception group or partial-token truncation is authorized.
This function cannot guarantee finite durable output for arbitrary exceptions.
Malicious exception attribute access, custom group `derive` and process death
are outside this narrow correction. Do not broaden it into a generic exception
framework.

## Guarded controls

The new module imports `test_cpu_snapshot_runtime` first, then uses its
`storage_only` fixture and `StorageWeights` placeholder. Keep CUDA hidden and all
driver, CUDA, model loading, real model forward and Triton denials intact.
No graph may be constructed, prepared, captured, replayed, stepped or closed.
Do not call a saved pre-fixture method to bypass a denial. Exception type
construction is permitted and is not a device operation.

Cover these behaviors through real wrappers and actual CPU scope callers:

- Printable messages are preserved exactly, including more than 512 characters.
  Runtime CUDA markers beyond that point retain the existing device category.
- A `__str__` that raises `RuntimeError`, `KeyboardInterrupt` or a nested
  `BaseExceptionGroup` cannot replace an ordinary primary or erase partial IDs.
- Direct classification returns unchanged ordinary/runtime exceptions when no
  CUDA category can be established. Unprintable OOM still has kind `oom` and the
  original exception as its cause. Existing BackendError remains identical.
- Nested groups preserve leaf order and repeated occurrences. Unchanged groups
  retain identity. Derived groups preserve original classified leaf causes and
  interruption identities.
- A storage placeholder completes one answer token then fails on the next
  forward. The actual answer raises with `(7,)`, one emitted token, correct
  completed/attempted counts, partial coverage and the original cause.
- Inject a later `_record_peak` failure alongside that forward failure. The
  actual answer and `study._errors` retain both ordered causes and categories.
- An ordinary unprintable error before emission retains empty partial tokens.
  A successful answer and an interrupted answer keep their existing behavior.
- Finally cleanup releases scratch and parent scopes and closes placeholder
  weights. Preserve parent state bits and verify no leaked driver access.

Use focused parameter cases for distinct branches. Do not multiply unrelated
combinations or reproduce every existing backend test. Existing tests are
read-only. Do not re-run snapshot, workspace, assay or whole backend suites.

## Environment and focused commands

Use only the existing environments. No installation, actual model constructor,
configuration, tokenizer, checkpoint or GPU query is authorized. The inherited
frozen CPU Linear storage placeholder is permitted.
`/tmp` has a known quota failure. Create one absolute ignored local temporary
directory in the isolated worktree and set `TMPDIR`, `XDG_CACHE_HOME`,
`RUFF_CACHE_DIR` and `TRITON_CACHE_DIR` beneath it. Set `PYTHONDONTWRITEBYTECODE=1`,
`CUDA_VISIBLE_DEVICES=''`, `OMP_NUM_THREADS=1`, `PYTHONPATH=src`,
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` and `LANG=C.UTF-8` for optional checks.
Only one optional CPU process may run at a time. Retain exact command and
environment receipts and full combined output, including warnings.

Core Python is `/home/qvost/Projects/emend/.cache/core-env/bin/python`.
Optional Python is
`/home/qvost/.t3/worktrees/emend/emend-pinned-backend/.venv/bin/python`.
Run these commands from the isolated worktree using those executables:

```text
OPTIONAL -m pytest -p no:cacheprovider tests/test_backend_error_messages.py -q
OPTIONAL -m pytest -p no:cacheprovider tests/test_backend.py -k 'grouped_answer_forward_failure or interrupted_answer' -q
OPTIONAL -m mypy --strict --follow-imports=silent --cache-dir=/dev/null src/emend/backend.py tests/test_backend_error_messages.py
CORE -m ruff check src/emend/backend.py tests/test_backend_error_messages.py
CORE -m ruff format --check src/emend/backend.py tests/test_backend_error_messages.py
git diff --check
```

Expected results are all new controls passing, four selected existing cases
passing, no typing diagnostics, lint/format success and no patch whitespace
errors. Keep the known disabled-cacheprovider warning explicit. Record source
hashes before and after every command. Correct only a focused in-scope failure.

## Delivery and acceptance

Leave the two-file patch unstaged and uncommitted. Supply complete final files,
the complete new-file addition, source hashes, full patch identity, REPORT,
HANDOFF, commands, environment, exits and full failure history. Verify every
read-only pin, exact two-file scope and no optional process remains. Do not
modify plans, the index, any existing test, scientific data or standing rules.

The coordinator reads complete final files and hunks, traces actual callers,
checks exact final-byte results, obtains fresh independent review and updates
the index. Passing tests alone cannot establish acceptance. Integration uses
only accepted file bytes followed by a coherent scoped commit and normal push.
No whole-branch merge, model release or scientific gate follows.

## Stop conditions

Stop for pin drift, required scope expansion, weakened guards, a device or real
model operation, altered groups/partial answers/accounting, discarded original
failures, missing command evidence or tool uncertainty. After two verification
failures with one focused correction, freeze the patch and report. A terminal
worker requires a new coordinator task before resumption. Do not retry the same
stopped worker or claim FULL Emend complete.

After this unit, eager, graph and loader storage custody still require their
separate accepted designs and implementation. Failed long parity, resource fit,
fresh prerequisites, frozen assay quality, representation and learned-method
gates remain unresolved.

## Independent design review

A fresh read-only reviewer approved the complete 222-line design at SHA-256
`f8f9b4f0b931de489f0719bc4021d7e2df749dc27f443692e95af2167cf02a52`.
The reviewer read the complete backend, architecture, ownership, CPU guards and
placeholder, relevant answer and interruption controls, and actual study error
consumers. All seven source pins matched before and after review. The final
text makes the fallback's required absence of a CUDA marker explicit. The review
approves this narrow design only. Implementation acceptance and every model,
device and scientific release remain separate.
