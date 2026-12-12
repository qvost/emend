# Retain graph preparation in assay evidence

The backend's graph ledger records preparation separately, but
`study._memory` copies only the earlier ledger fields. An assay would charge
preparation to its aggregate input cap while discarding the separate counts,
timings and graph ownership evidence required by Plan 005.

The coordinator traced the cap through `assay._schedule_plan` and
`study._Recorder._limits`. Each child receives the unchanged global allowance
minus prior attempted work. There is no smaller schedule token ceiling to raise.
An independent read-only review confirmed the persistence gap and the following
scope. The review ran no tests or model processes.

## Implementation decision

Allow changes only in `src/emend/study.py`, `src/emend/assay.py`,
`tests/test_study.py` and `tests/test_assay.py` for this accounting change.
The backend implementation remains a separate two-file contribution.

Append the backend's 14 required fields to `_Ledger` and `_Memory`, and map
them directly in `_memory`. Copy each preparation event dictionary. The fields
are execution policy, live workspace bytes, live graphs, intermediate bytes and
their accounting description, logical completed and attempted inputs,
preparation completed and attempted inputs, whole preparation time, reset time,
preparation events, and workspace imports and exports. All timings use
nanoseconds. Reset time is part of whole preparation time.

Update the two scalar test-ledger constructors with truthful eager accounting.
Runtime defaults must not conceal missing fields. Existing aggregate completed
and attempted input counts include preparation. Keep the separate breakdown in
each child ledger. No new top-level assay counters are needed.

Require zero live workspace bytes and graphs at runtime teardown, prerequisite
cleanup, retained integrity checks and final inspection. Existing state and
readout totals already include explicit workspace storage. Keep unmeasured
graph intermediate bytes explicit and retain the absolute allocator peaks.

## Retained evidence validation

Historical JSON may omit the entire extension. If one extension field appears,
require all 14. Graph execution declared in provenance requires the extension.
Absent historical fields are unavailable observations, not measured zeros.
Validate every retained nonnull memory snapshot, including failed scopes,
attempt and combined costs, and fallback token-count evidence.

Require strict nonnegative integers for counters and durations. Reject booleans.
Logical and preparation counts must sum to the existing aggregate counts.
Completed inputs cannot exceed attempted inputs. Exact accounting requires
equality. Inexact accounting may retain equal counts after a failed reset or
bookkeeping operation.

Preparation events must follow the declared prefix of three warmups, capture
recording and capture validation. Each real forward charges one input. Capture
recording charges zero. Reconcile attempted and completed event inputs with the
preparation counters. Event durations and cumulative reset duration must fit
within whole preparation time. Do not add reset time again.

Workspace import and export counts describe the current workspace and may
return to zero after close. Do not impose cumulative monotonicity on them.

## Focused verification

Check persistence and aggregate charging, readable partial preparation failure,
and rejection of workspace or graph ownership after claimed complete teardown.
Rehash synthetic reports after removing fields, changing counts, changing
events, falsely claiming exactness or changing closed ownership. Inspection
must reject those reports. Keep a historical report compatibility case.

Run the focused study and assay CPU tests, Ruff, formatting, strict typing and
whitespace checks. Inspect the unchanged original resource-failed report without
model imports. Measure report growth against the existing 64 MiB cap.

This change does not alter task construction, scoring, splits, thresholds,
resource limits, kernel code or dependency pins. It admits no new model command
and makes no task-quality or performance claim. Implementation and its checks
remain pending.
