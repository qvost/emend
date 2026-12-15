"""Serial replay transactions, allocation lifetimes and bounded scalar evidence.

Only the private model factory imports the optional CUDA backend. Test doubles
belong in tests and enter through that factory or the private runtime constructor.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import inspect
import json
import platform
import re
import resource
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields, is_dataclass, replace
from pathlib import Path
from typing import Literal, Protocol, TypeVar, cast

from ._artifact_store import ArtifactStore, ArtifactStoreError, TerminalReason
from ._replay_origin import ReplayOrigin, token_digest
from ._study_artifacts import (
    STUDY_DECODED_LIMIT,
    STUDY_INDEX_LIMIT,
    STUDY_INDEX_SCHEMA,
    STUDY_MAX_ENTRIES,
    STUDY_TERMINAL_BYTES,
)
from .context import (
    Delete,
    DeletionRequest,
    Digest,
    InvalidDeletionRequestError,
    InvalidRevisionError,
    Query,
    Revision,
    RevisionId,
    SealedSource,
    StaleRevisionError,
    TokenIds,
    TokenizationPin,
    Workload,
)
from .methods import FullReplay, _BoundReplay

_SCHEMA = "emend-replay-study-v1"
_MEASUREMENT = "initial-read-through-final-answer-v1"
_FAILURE = "abort-treatment-v1"
_FALLBACK = "no-fallback-v1"
_SCORING = "exact-token-ids-terminal-eos-v1"
_MAX_BRANCH = 2048
_MODEL = "linear-moe-hub/Gated-Deltanet-340M"
_WEIGHTS = "c83bdada453cde56932f37be71338df22ca29b7d"
_SOURCE = "fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5"
_POLICIES = {
    _MEASUREMENT: {
        "window": "before factual replay through final scratch release or failure disposal",
        "time": "synchronized monotonic wall ns and process CPU ns; GPU duration unavailable",
        "aggregation": "sum disjoint phases; parent windows are alternative totals",
        "memory": "scope peaks include weights and workspace; Linux process lifetime host HWM",
        "startup": "cold, no warmup; compilation on first use remains charged",
    },
    _FAILURE: {
        "event": "stop treatment on first failure and record all remaining events as skipped",
        "study": "stop on OOM, device, synchronization, ownership or uncertain cleanup",
    },
    _FALLBACK: {"attempts": 1, "fallback": False, "retry": False},
    _SCORING: {
        "comparison": "exact reference token IDs after removing one terminal EOS",
        "decoded_text": "unavailable; this policy does not claim decoded interpreter correctness",
    },
    "execution-v1": {
        "max_branch_consumed_tokens": _MAX_BRANCH,
        "forward_schedule": "fixed-token-step-v1 for factual, replay, query and decode",
        "decode": "batch-one greedy full vocabulary, first EOS or finite bound",
        "evaluation": "after all treatment scopes close; no teachers or model scoring",
        "token_storage": "compact ASCII JSON token tuple; excludes Python object overhead",
    },
}
_Coverage = Literal["complete", "partial", "unmeasured"]


def _scalar(value: object) -> object:
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _scalar(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        return {str(k): _scalar(v) for k, v in value.items()}
    if isinstance(value, tuple | list):
        return [_scalar(v) for v in value]
    if isinstance(value, frozenset):
        return [_scalar(v) for v in sorted(value)]
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, str | bool | int | float):
        return value
    raise TypeError("artifact contains a non-scalar value")


def _encode(value: object) -> bytes:
    return json.dumps(
        _scalar(value),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("ascii")


def _digest(value: object) -> Digest:
    return Digest(hashlib.sha256(_encode(value)).hexdigest())


def policy_digest(name: str) -> Digest:
    """Resolve one of this runner's fixed policies, with no policy engine."""
    return _digest(_POLICIES[name])


@dataclass(frozen=True, slots=True)
class ExecutionPin:
    model_id: str
    weight_revision: str
    source_revision: str
    configuration: Digest
    tokenization: TokenizationPin
    resolved_environment: Digest
    numerical_policy: Digest
    eos_id: int
    vocabulary_size: int


@dataclass(frozen=True, slots=True)
class ReferenceAnswer:
    revision: RevisionId
    query_id: str
    tokens: TokenIds
    interpreter_answer: str


@dataclass(frozen=True, slots=True)
class EvaluationPlan:
    references: tuple[ReferenceAnswer, ...]
    split_manifest: Digest
    interpreter_policy: Digest
    numeric_tolerances: Digest
    scoring_policy: Digest = policy_digest(_SCORING)


@dataclass(frozen=True, slots=True)
class ResourceLimits:
    host_peak_bytes: int
    device_peak_bytes: int
    retained_artifact_bytes: int
    max_total_consumed_tokens: int


@dataclass(frozen=True, slots=True)
class StudyPlan:
    execution: ExecutionPin
    evaluation: EvaluationPlan
    resources: ResourceLimits
    measurement_policy: Digest
    failure_policy: Digest
    fallback_policy: Digest
    output: Path
    artifact_root: Path = Path("artifacts")
    model_snapshot: Path | None = None


@dataclass(frozen=True, slots=True)
class _Error:
    kind: str
    stage: str
    error_type: str
    message: str


class _Failure(Exception):
    def __init__(self, kind: str, message: str) -> None:
        self.kind = kind
        super().__init__(message)


def _error(error: Exception, stage: str) -> _Error:
    if isinstance(error, StaleRevisionError):
        kind = "stale"
    elif isinstance(error, InvalidDeletionRequestError | InvalidRevisionError):
        kind = "malformed"
    elif isinstance(error, MemoryError):
        kind = "oom"
    else:
        kind = str(getattr(error, "kind", "backend"))[:48]
    # Backend exception messages may include local paths, env values or secrets.
    # Only runner-generated constant messages and source error categories persist.
    message = (
        str(error)[:240]
        if isinstance(error, _Failure)
        else "operation raised an exception; raw message omitted"
    )
    return _Error(kind, stage, type(error).__name__[:80], message)


def _errors(error: BaseException, stage: str) -> tuple[_Error, ...]:
    if isinstance(error, BaseExceptionGroup):
        return tuple(
            leaf for child in error.exceptions for leaf in _errors(child, stage)
        )
    if isinstance(error.__cause__, BaseExceptionGroup):
        return _errors(error.__cause__, stage)
    if isinstance(error, Exception):
        return (_error(error, stage),)
    return (
        _Error("interrupted", stage, type(error).__name__, "operation interrupted"),
    )


def _partial_tokens(error: BaseException) -> TokenIds | None:
    # The backend writes directly to the exception dictionary. A property can
    # hide that entry from static lookup, even on a group with stale children.
    attributes: dict[str, object] = vars(BaseException)["__dict__"].__get__(error)
    if "partial_tokens" in attributes:
        partial = attributes["partial_tokens"]
    else:
        partial = inspect.getattr_static(error, "partial_tokens", None)
    if type(partial) is tuple and all(type(token) is int for token in partial):
        return partial
    if isinstance(error, BaseExceptionGroup):
        for child in error.exceptions:
            nested = _partial_tokens(child)
            if nested is not None:
                return nested
    return None


class _State(Protocol):
    @property
    def cursor(self) -> int: ...


class _Ledger(Protocol):
    @property
    def live_states(self) -> int: ...
    @property
    def live_state_bytes(self) -> int: ...
    @property
    def live_readout_bytes(self) -> int: ...
    @property
    def peak_owned_bytes(self) -> int: ...
    @property
    def shared_weight_bytes(self) -> int: ...
    @property
    def cuda_allocated_bytes(self) -> int | None: ...
    @property
    def cuda_reserved_bytes(self) -> int | None: ...
    @property
    def cuda_peak_allocated_bytes(self) -> int | None: ...
    @property
    def cuda_peak_reserved_bytes(self) -> int | None: ...
    @property
    def input_tokens(self) -> int: ...
    @property
    def emitted_tokens(self) -> int: ...
    @property
    def attempted_input_tokens(self) -> int: ...
    @property
    def token_counts_exact(self) -> bool: ...
    @property
    def partial_reason(self) -> str | None: ...
    @property
    def live_workspace_bytes(self) -> int: ...
    @property
    def live_graphs(self) -> int: ...
    @property
    def graph_intermediate_bytes(self) -> int | None: ...
    @property
    def graph_intermediate_accounting(self) -> str: ...
    @property
    def logical_input_tokens(self) -> int: ...
    @property
    def logical_attempted_input_tokens(self) -> int: ...
    @property
    def preparation_input_tokens(self) -> int: ...
    @property
    def preparation_attempted_input_tokens(self) -> int: ...
    @property
    def preparation_wall_ns(self) -> int: ...
    @property
    def preparation_reset_wall_ns(self) -> int: ...
    @property
    def preparation_events(self) -> tuple[dict[str, object], ...]: ...
    @property
    def workspace_imports(self) -> int: ...
    @property
    def workspace_exports(self) -> int: ...
    @property
    def execution_policy(self) -> str: ...


class _StateBackend(Protocol):
    def replay(self, tokens: Sequence[int]) -> _State: ...
    def validate(self, state: _State, *, retained_tokens: int) -> None: ...
    def bind_origin(
        self, state: _State, *, tokens: TokenIds, origin: ReplayOrigin
    ) -> None: ...
    def validate_origin(self, state: _State, *, expected: ReplayOrigin) -> None: ...
    def fork(self, state: _State) -> _State: ...
    def answer(self, scratch: _State, query: Query) -> TokenIds: ...
    def release(self, state: _State) -> None: ...
    def close(self) -> None: ...
    def ledger(self) -> _Ledger: ...


class _Weights(Protocol):
    @property
    def frozen_eval(self) -> bool: ...
    @property
    def eos_id(self) -> int: ...
    @property
    def provenance(self) -> dict[str, object]: ...
    def scope(self) -> _StateBackend: ...
    def synchronize(self) -> None: ...
    def close(self) -> None: ...


@dataclass(frozen=True, slots=True)
class _Memory:
    live_states: int
    live_state_bytes: int
    live_readout_bytes: int
    peak_owned_bytes: int
    shared_weight_bytes: int
    cuda_allocated_bytes: int | None
    cuda_reserved_bytes: int | None
    cuda_peak_allocated_bytes: int | None
    cuda_peak_reserved_bytes: int | None
    input_tokens: int
    emitted_tokens: int
    attempted_input_tokens: int
    token_counts_exact: bool
    partial_reason: str | None
    live_workspace_bytes: int
    live_graphs: int
    graph_intermediate_bytes: int | None
    graph_intermediate_accounting: str
    logical_input_tokens: int
    logical_attempted_input_tokens: int
    preparation_input_tokens: int
    preparation_attempted_input_tokens: int
    preparation_wall_ns: int
    preparation_reset_wall_ns: int
    preparation_events: tuple[dict[str, object], ...]
    workspace_imports: int
    workspace_exports: int
    execution_policy: str


def _memory(backend: _StateBackend) -> _Memory:
    ledger = backend.ledger()
    return _Memory(
        ledger.live_states,
        ledger.live_state_bytes,
        ledger.live_readout_bytes,
        ledger.peak_owned_bytes,
        ledger.shared_weight_bytes,
        ledger.cuda_allocated_bytes,
        ledger.cuda_reserved_bytes,
        ledger.cuda_peak_allocated_bytes,
        ledger.cuda_peak_reserved_bytes,
        ledger.input_tokens,
        ledger.emitted_tokens,
        ledger.attempted_input_tokens,
        ledger.token_counts_exact,
        "backend reports incomplete token accounting"
        if ledger.partial_reason
        else None,
        ledger.live_workspace_bytes,
        ledger.live_graphs,
        ledger.graph_intermediate_bytes,
        ledger.graph_intermediate_accounting,
        ledger.logical_input_tokens,
        ledger.logical_attempted_input_tokens,
        ledger.preparation_input_tokens,
        ledger.preparation_attempted_input_tokens,
        ledger.preparation_wall_ns,
        ledger.preparation_reset_wall_ns,
        tuple(dict(event) for event in ledger.preparation_events),
        ledger.workspace_imports,
        ledger.workspace_exports,
        ledger.execution_policy,
    )


@dataclass(frozen=True, slots=True)
class RuntimeCost:
    window: str
    wall_ns: int | None
    cpu_ns: int | None
    coverage: _Coverage
    reason: str | None
    gpu_ns: int | None = None
    gpu_reason: str = "GPU elapsed timing hook unavailable"
    memory: _Memory | None = None
    memory_reason: str | None = "no allocation scope"
    input_tokens: int | None = None
    emitted_tokens: int | None = None
    attempted_input_tokens: int | None = None
    token_coverage: _Coverage = "unmeasured"
    token_reason: str | None = "no allocation scope"
    host_process_hwm_bytes: int | None = None
    isolated_host_peak_bytes: int | None = None
    isolated_host_reason: str = (
        "isolated host peak unavailable; process lifetime HWM is a conservative bound"
    )
    descriptor_bytes: int = 0
    checkpoint_bytes: int = 0
    repair_weight_bytes: int = 0


@dataclass(frozen=True, slots=True)
class _Attempt:
    stage: str
    ordinal: int
    outcome: Literal["succeeded", "failed"]
    cost: RuntimeCost
    error: _Error | None = None
    cleanup_errors: tuple[_Error, ...] = ()


@dataclass(frozen=True, slots=True)
class _Answer:
    event_index: int
    query_id: str
    query_digest: Digest
    revision: RevisionId
    tokens: TokenIds | None
    stop_reason: str
    output_status: Literal["complete", "partial", "unavailable"]
    score: bool | None = None
    unscorable_reason: str | None = "evaluation pending"


@dataclass(frozen=True, slots=True)
class _EventResult:
    index: int
    kind: Literal["delete", "ask"]
    requested_prior: RevisionId
    requested_target: RevisionId
    accepted_before: RevisionId | None
    accepted_after: RevisionId | None
    adopted: bool
    path: str
    outcome: Literal["accepted", "unchanged", "answered", "failed", "skipped"]
    attempts: tuple[_Attempt, ...]
    error: _Error | None = None
    cleanup_errors: tuple[_Error, ...] = ()
    skip_reason: str | None = None
    answer: _Answer | None = None


@dataclass(frozen=True, slots=True)
class _TreatmentResult:
    id: str
    setup_status: str
    final_revision: RevisionId | None
    workload_complete: bool
    teardown_complete: bool
    status: Literal["complete", "failed", "skipped"]
    setup_attempts: tuple[_Attempt, ...]
    teardown_attempts: tuple[_Attempt, ...]
    events: tuple[_EventResult, ...]
    primary_error: _Error | None
    cleanup_errors: tuple[_Error, ...]
    workload_cost: RuntimeCost
    teardown_cost: RuntimeCost
    workload_plus_teardown: RuntimeCost


@dataclass(frozen=True, slots=True)
class _BorrowedStudySnapshot:
    treatments: tuple[_TreatmentResult, ...]
    primary_error: _Error | None
    cleanup_errors: tuple[_Error, ...]
    errors: tuple[_Error, ...]
    evaluated: bool = False
    evaluation_overhead: RuntimeCost | None = None


class _BorrowedStudyProgress:
    """One borrowed call's evidence if it exits without a report."""

    __slots__ = ("claimed", "entered", "snapshot")

    def __init__(self) -> None:
        self.claimed = False
        self.entered = 0
        self.snapshot: _BorrowedStudySnapshot | None = None

    def record_timing(
        self, errors: tuple[_Error, ...], cost: RuntimeCost | None = None
    ) -> None:
        snapshot = self.snapshot
        assert snapshot is not None
        self.snapshot = replace(
            snapshot,
            primary_error=snapshot.primary_error or (errors[0] if errors else None),
            cleanup_errors=snapshot.cleanup_errors + errors,
            errors=snapshot.errors + errors,
            evaluation_overhead=cost,
        )


@dataclass(frozen=True, slots=True)
class _QuestionCounts:
    scheduled: int
    attempted: int
    answered: int
    failed: int
    skipped: int
    unscorable: int
    correct: int
    observed_accuracy: float | None
    completion_adjusted_utility: float | None
    aggregate_reason: str | None


@dataclass(frozen=True, slots=True)
class StudyReport:
    manifest: Digest
    artifacts: Path
    complete_treatments: int
    failed_treatments: int
    skipped_treatments: int
    status: Literal["complete", "partial", "failed"]
    treatments: tuple[_TreatmentResult, ...]
    startup_attempts: tuple[_Attempt, ...]
    shared_teardown_attempts: tuple[_Attempt, ...]
    evaluation_overhead: RuntimeCost
    publication_cost: RuntimeCost
    questions: _QuestionCounts
    primary_error: _Error | None
    cleanup_errors: tuple[_Error, ...]
    shared_weight_bytes: int | None
    stored_token_bytes: int
    actual_evaluation_peak_bytes: int | None = None
    evaluation_peak_reason: str = "continuous whole-study allocator peak unavailable; scope peaks retained separately"
    fidelity_reason: str = (
        "KL, state errors and independent replay comparison not collected"
    )
    schema_version: str = _SCHEMA


class StudyAdmissionError(ValueError):
    """Configuration, destination or schedule rejected before model operations."""


class StudyArtifactError(RuntimeError):
    """Publication failed. The immutable partial report preserves runtime evidence."""

    def __init__(self, report: StudyReport, original: BaseException) -> None:
        self.report = report
        self.original = original
        super().__init__("study artifact publication failed")


def _integer(value: int, name: str, minimum: int = 1) -> None:
    if type(value) is not int or value < minimum:
        raise StudyAdmissionError(f"{name} must be an integer >= {minimum}")


def _tokens(tokens: TokenIds, vocabulary_size: int, *, empty: bool = False) -> None:
    if not isinstance(tokens, tuple) or (not empty and not tokens):
        raise StudyAdmissionError("invalid token tuple")
    if any(
        type(token) is not int or not 0 <= token < vocabulary_size for token in tokens
    ):
        raise StudyAdmissionError("token outside pinned vocabulary")


def _check_digest(value: str) -> None:
    if not isinstance(value, str) or re.fullmatch("[0-9a-f]{64}", value) is None:
        raise StudyAdmissionError("invalid digest pin")


def _admit(
    source: SealedSource,
    workload: Workload,
    plan: StudyPlan,
    methods: tuple[FullReplay, ...],
) -> tuple[Path, bytes]:
    if (
        not isinstance(methods, tuple)
        or not methods
        or any(type(m) is not FullReplay for m in methods)
    ):
        raise StudyAdmissionError("only nonempty tuples of FullReplay are supported")
    for supplied, name in (
        (plan.measurement_policy, _MEASUREMENT),
        (plan.failure_policy, _FAILURE),
        (plan.fallback_policy, _FALLBACK),
        (plan.evaluation.scoring_policy, _SCORING),
    ):
        if supplied != policy_digest(name):
            raise StudyAdmissionError("unsupported policy digest")
    execution = plan.execution
    if (execution.model_id, execution.weight_revision, execution.source_revision) != (
        _MODEL,
        _WEIGHTS,
        _SOURCE,
    ):
        raise StudyAdmissionError(
            "execution does not pin the selected model and source"
        )
    if execution.tokenization != source._tokenization:
        raise StudyAdmissionError("source and execution tokenization differ")
    for digest in (
        execution.configuration,
        execution.resolved_environment,
        execution.numerical_policy,
        plan.evaluation.split_manifest,
        plan.evaluation.interpreter_policy,
        plan.evaluation.numeric_tolerances,
    ):
        _check_digest(digest)
    _integer(execution.vocabulary_size, "vocabulary size")
    _integer(execution.eos_id, "EOS ID", 0)
    if execution.eos_id >= execution.vocabulary_size:
        raise StudyAdmissionError("EOS ID outside vocabulary")
    for f in fields(plan.resources):
        _integer(getattr(plan.resources, f.name), f.name)
    factual = source.retained_tokens(source.base)
    _tokens(factual, execution.vocabulary_size)
    if len(factual) > _MAX_BRANCH:
        raise StudyAdmissionError("source exceeds branch context bound")
    queries: dict[str, Query] = {}
    required: set[tuple[RevisionId, str]] = set()
    revision = source.base
    upper = len(factual)
    try:
        for event in workload.events:
            if isinstance(event, Delete):
                target = source.validate_request(event.request, expected_prior=revision)
                if target != revision:
                    upper += len(source.retained_tokens(target))
                revision = target
            else:
                source.retained_tokens(event.revision)
                if event.revision != revision:
                    raise StudyAdmissionError("query expects a stale revision")
                query = event.query
                _tokens(query.tokens, execution.vocabulary_size)
                _integer(query.max_new_tokens, "generation bound")
                if query.max_new_tokens > 128:
                    raise StudyAdmissionError(
                        "generation bound exceeds selected backend cap"
                    )
                if (
                    revision.retained_tokens + len(query.tokens) + query.max_new_tokens
                    > _MAX_BRANCH
                ):
                    raise StudyAdmissionError("query exceeds branch context bound")
                if query.id in queries and queries[query.id] != query:
                    raise StudyAdmissionError("query ID has conflicting definitions")
                queries[query.id] = query
                required.add((revision.id, query.id))
                upper += len(query.tokens) + query.max_new_tokens
    except (
        InvalidRevisionError,
        InvalidDeletionRequestError,
        StaleRevisionError,
    ) as error:
        raise StudyAdmissionError("invalid canonical workload schedule") from error
    if upper * len(methods) > plan.resources.max_total_consumed_tokens:
        raise StudyAdmissionError(
            "aggregate token budget below conservative required work"
        )
    references: dict[tuple[RevisionId, str], ReferenceAnswer] = {}
    for reference in plan.evaluation.references:
        _tokens(reference.tokens, execution.vocabulary_size, empty=True)
        key = (reference.revision, reference.query_id)
        if key in references and reference != references[key]:
            raise StudyAdmissionError("conflicting reference answers")
        references[key] = reference
    if not required <= references.keys():
        raise StudyAdmissionError("missing reference coverage")
    root = plan.artifact_root.resolve()
    output = plan.output.resolve()
    if output == root or not output.is_relative_to(root) or output.exists():
        raise StudyAdmissionError("output must be a new run below artifact_root")
    manifest = _encode(
        {
            "schema_version": _SCHEMA,
            "source": source,
            "source_id": source.id,
            "workload": workload,
            "workload_id": _digest(workload),
            "plan": plan,
            "policies": {
                name: {"contents": value, "digest": _digest(value)}
                for name, value in _POLICIES.items()
            },
            "treatments": tuple(f"full-replay-{i:04d}" for i in range(len(methods))),
            "required_token_upper_bound": upper * len(methods),
        }
    )
    if len(manifest) > plan.resources.retained_artifact_bytes:
        raise StudyAdmissionError("manifest alone exceeds artifact bound")
    return output, manifest


def _load_weights(plan: StudyPlan) -> _Weights:
    if plan.model_snapshot is None:
        raise _Failure("incompatible", "a pinned local model snapshot is required")
    module = importlib.import_module("emend.backend")
    return cast(_Weights, module.FrozenModel.load(plan.model_snapshot))


def _host_hwm() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


@dataclass(frozen=True, slots=True)
class _Mark:
    wall: int
    cpu: int
    memory: _Memory | None


def _begin(backend: _StateBackend | None = None) -> _Mark:
    memory = _memory(backend) if backend is not None else None
    return _Mark(time.perf_counter_ns(), time.process_time_ns(), memory)


def _finish(
    mark: _Mark,
    window: str,
    backend: _StateBackend | None = None,
    *,
    partial: bool = False,
) -> RuntimeCost:
    wall, cpu = time.perf_counter_ns() - mark.wall, time.process_time_ns() - mark.cpu
    after = _memory(backend) if backend is not None else None
    before = mark.memory
    counts = before is not None and after is not None
    exact = (
        counts
        and after is not None
        and after.token_counts_exact
        and before is not None
        and before.token_counts_exact
    )
    return RuntimeCost(
        window=window,
        wall_ns=wall,
        cpu_ns=cpu,
        coverage="partial" if partial else "complete",
        reason="failed or interrupted window" if partial else None,
        memory=after,
        memory_reason=None if after else "no allocation scope",
        input_tokens=after.input_tokens - before.input_tokens
        if after and before
        else None,
        emitted_tokens=after.emitted_tokens - before.emitted_tokens
        if after and before
        else None,
        attempted_input_tokens=after.attempted_input_tokens
        - before.attempted_input_tokens
        if after and before
        else None,
        token_coverage="complete" if exact else "partial" if counts else "unmeasured",
        token_reason=None
        if exact
        else "backend completion is unknown; counters are lower bounds"
        if counts
        else "initial token counters unavailable"
        if after is not None
        else "no allocation scope",
        host_process_hwm_bytes=_host_hwm(),
    )


def _unmeasured(window: str, reason: str) -> RuntimeCost:
    return RuntimeCost(window, None, None, "unmeasured", reason)


def _combine(workload: RuntimeCost, teardown: RuntimeCost) -> RuntimeCost:
    def add(a: int | None, b: int | None) -> int | None:
        return None if a is None or b is None else a + b

    return replace(
        workload,
        window="workload-plus-teardown",
        wall_ns=add(workload.wall_ns, teardown.wall_ns),
        cpu_ns=add(workload.cpu_ns, teardown.cpu_ns),
        coverage="complete"
        if workload.coverage == teardown.coverage == "complete"
        else "partial",
        reason=None
        if workload.coverage == teardown.coverage == "complete"
        else "one component window is incomplete",
        memory=teardown.memory or workload.memory,
        input_tokens=add(workload.input_tokens, teardown.input_tokens),
        emitted_tokens=add(workload.emitted_tokens, teardown.emitted_tokens),
        attempted_input_tokens=add(
            workload.attempted_input_tokens, teardown.attempted_input_tokens
        ),
        token_coverage="complete"
        if workload.token_coverage == teardown.token_coverage == "complete"
        else "partial",
        token_reason=None
        if workload.token_coverage == teardown.token_coverage == "complete"
        else "one component token count is incomplete",
        host_process_hwm_bytes=teardown.host_process_hwm_bytes
        or workload.host_process_hwm_bytes,
    )


class _StepFailed(Exception):
    def __init__(self, error: _Error, cleanup: tuple[_Error, ...] = ()) -> None:
        self.error = error
        self.cleanup_errors = cleanup
        super().__init__(error.message)


_T = TypeVar("_T")


class _Recorder:
    def __init__(
        self,
        plan: StudyPlan,
        weights: _Weights | None = None,
        check_boundary: Callable[[], None] | None = None,
    ) -> None:
        self.plan = plan
        self.weights = weights
        self.check_boundary = check_boundary
        self.backend: _StateBackend | None = None
        self.token_offset = 0
        self.attempts: list[_Attempt] = []

    def _synchronize(self) -> None:
        if self.weights is not None:
            self.weights.synchronize()

    def _device_limits(self, memory: _Memory) -> None:
        allocated = memory.cuda_peak_allocated_bytes
        reserved = memory.cuda_peak_reserved_bytes
        if allocated is None or reserved is None:
            raise _Failure(
                "incompatible",
                "device peak hook unavailable; real expansion is blocked",
            )
        if max(allocated, reserved) > self.plan.resources.device_peak_bytes:
            raise _Failure("budget", "absolute device allocator peak exceeds limit")

    def _observe(self, stage: str) -> None:
        pass

    def _caught(self, error: BaseException, stage: str) -> None:
        pass

    def _begin(
        self, backend: _StateBackend | None, stage: str
    ) -> tuple[_Mark | None, tuple[_Error, ...]]:
        return _safe_begin(backend, stage)

    def _finish(
        self,
        mark: _Mark | None,
        window: str,
        backend: _StateBackend | None,
        *,
        partial: bool = False,
    ) -> tuple[RuntimeCost, tuple[_Error, ...]]:
        return _safe_finish(mark, window, backend, partial=partial)

    def _limits(self, memory: _Memory | None) -> None:
        if _host_hwm() > self.plan.resources.host_peak_bytes:
            raise _Failure(
                "budget", "process lifetime host high-water mark exceeds limit"
            )
        if memory is not None:
            self._device_limits(memory)
            if (
                self.token_offset + memory.attempted_input_tokens
                > self.plan.resources.max_total_consumed_tokens
            ):
                raise _Failure("budget", "aggregate model token budget exceeded")

    def run(
        self, stage: str, operation: Callable[[], _T], *, cleanup: bool = False
    ) -> _T:
        start, timing_errors = self._begin(None, stage)
        errors = list(timing_errors)
        before: _Memory | None = None
        value: _T | None = None
        try:
            if self.check_boundary is not None and not cleanup:
                self.check_boundary()
        except BaseException as error:
            self._caught(error, stage + ".before")
            errors.extend(_errors(error, stage + ".before"))
        else:
            try:
                self._synchronize()
            except BaseException as error:
                self._caught(error, stage + ".synchronize")
                errors.extend(_errors(error, stage + ".synchronize"))
            else:
                try:
                    before = _memory(self.backend) if self.backend is not None else None
                    self._observe(stage + ".before")
                    if not cleanup:
                        self._limits(before)
                except BaseException as error:
                    self._caught(error, stage + ".before")
                    errors.extend(_errors(error, stage + ".before"))
        if not errors or cleanup:
            try:
                value = operation()
            except BaseException as error:
                self._caught(error, stage)
                errors.extend(_errors(error, stage))
        try:
            self._synchronize()
        except BaseException as error:
            self._caught(error, stage + ".synchronize")
            errors.extend(_errors(error, stage + ".synchronize"))
        if self.check_boundary is not None and not cleanup:
            try:
                self.check_boundary()
            except BaseException as error:
                self._caught(error, stage + ".boundary")
                errors.extend(_errors(error, stage + ".boundary"))
        cost, failures = self._finish(
            replace(start, memory=before) if start is not None else None,
            stage,
            self.backend,
            partial=bool(errors),
        )
        errors.extend(failures)
        try:
            self._observe(stage + ".after")
        except BaseException as error:
            self._caught(error, stage + ".after")
            errors.extend(_errors(error, stage + ".after"))
        if not failures:
            if not cleanup:
                try:
                    self._limits(cost.memory)
                except BaseException as error:
                    self._caught(error, stage + ".resource")
                    errors.extend(_errors(error, stage + ".resource"))
        if errors and cost.coverage == "complete":
            cost = replace(
                cost, coverage="partial", reason="failed operation or resource gate"
            )
        self.attempts.append(
            _Attempt(
                stage,
                len(self.attempts) + 1,
                "failed" if errors else "succeeded",
                cost,
                errors[0] if errors else None,
                tuple(errors[1:]),
            )
        )
        if errors:
            raise _StepFailed(errors[0], tuple(errors[1:]))
        return cast(_T, value)


def _query_digest(query: Query, execution: ExecutionPin) -> Digest:
    return _digest(
        (query, execution.tokenization, "greedy-full-vocab-v1", execution.eos_id)
    )


def _bind_method(method: FullReplay) -> _BoundReplay:
    return _BoundReplay()


class _CanonicalDemand(Protocol):
    def __call__(
        self,
        runtime: _TreatmentRuntime,
        revision: Revision,
        tokens: TokenIds,
        stage: Literal["setup", "delete"],
        event_index: int | None,
    ) -> tuple[_State, ReplayOrigin]:
        """Return a registered runtime-owned state with its checked origin."""
        ...


class _TreatmentRuntime:
    """Own one original anchor and independent accepted, candidate and query states."""

    def __init__(
        self,
        source: SealedSource,
        plan: StudyPlan,
        weights: _Weights,
        check_boundary: Callable[[], None] | None = None,
        *,
        attestation: bytes,
        _canonical_demand: _CanonicalDemand | None = None,
    ) -> None:
        self.source, self.plan, self.weights = source, plan, weights
        self._attestation = attestation
        self._canonical_demand = _canonical_demand
        self.recorder = _Recorder(plan, weights, check_boundary)
        self._backend: _StateBackend | None = None
        self._method: _BoundReplay | None = None
        self._owned: list[_State] = []
        self._original: _State | None = None
        self._accepted: _State | None = None
        self._accepted_origin: ReplayOrigin | None = None
        self._revision: Revision | None = None
        self._closed = False
        self._unsafe = False
        self.workload_mark: _Mark | None = None
        self.close_errors: tuple[_Error, ...] = ()

    @property
    def revision(self) -> Revision | None:
        return self._revision

    def _ready(self) -> tuple[_StateBackend, _BoundReplay, _State, Revision]:
        if self._closed:
            raise _Failure("closed", "runtime is closed")
        if self._unsafe:
            raise _Failure("ownership", "runtime storage cleanup is uncertain")
        if (
            self._backend is None
            or self._method is None
            or self._accepted is None
            or self._revision is None
        ):
            raise _Failure("closed", "runtime setup has not completed")
        return self._backend, self._method, self._accepted, self._revision

    def _own(self, state: _State) -> _State:
        if any(state is owned for owned in self._owned):
            raise _Failure(
                "ownership", "backend returned an existing state for a fresh allocation"
            )
        self._owned.append(state)
        return state

    def _origin(self, revision: Revision, tokens: TokenIds) -> ReplayOrigin:
        return ReplayOrigin(
            self.source.id,
            revision.id,
            len(tokens),
            token_digest(tokens),
            hashlib.sha256(_encode(self.plan.execution)).hexdigest(),
            hashlib.sha256(self._attestation).hexdigest(),
        )

    def _validate_origin(self, state: _State, revision: Revision) -> None:
        assert self._backend is not None
        tokens = self.source.retained_tokens(revision)
        expected = self._origin(revision, tokens)
        self._backend.validate_origin(state, expected=expected)
        if expected != self._accepted_origin:
            raise _Failure("incompatible", "accepted replay origin changed")

    def setup(self, method: FullReplay) -> None:
        if self._closed or self._backend is not None:
            raise _Failure("closed", "runtime setup may run only once")

        def bind() -> None:
            self._method = _bind_method(method)

        def scope() -> None:
            self._backend = self.weights.scope()
            self.recorder.backend = self._backend

        self.recorder.run("setup.method", bind)
        self.recorder.run("setup.scope", scope)
        backend = self._backend
        assert backend is not None
        self.workload_mark, failures = self.recorder._begin(backend, "workload")
        if failures:
            raise _StepFailed(failures[0], failures[1:])

        tokens: TokenIds = ()
        origin: ReplayOrigin | None = None

        def replay() -> None:
            nonlocal tokens, origin
            tokens = self.source.retained_tokens(self.source.base)
            if self._canonical_demand is None:
                origin = self._origin(self.source.base, tokens)
                self._original = self._own(backend.replay(tokens))
            else:
                self._original, origin = self._canonical_demand(
                    self, self.source.base, tokens, "setup", None
                )

        self.recorder.run("setup.replay", replay)
        assert self._original is not None
        assert origin is not None
        expected = origin

        def validate() -> None:
            state = self._original_state()
            backend.validate(state, retained_tokens=self.source.base.retained_tokens)
            if self._canonical_demand is None:
                backend.bind_origin(state, tokens=tokens, origin=expected)
            backend.validate_origin(state, expected=expected)

        self.recorder.run("setup.validate", validate)
        self._accepted = self._original
        self._accepted_origin = expected
        self._revision = self.source.base

    def _original_state(self) -> _State:
        assert self._original is not None
        return self._original

    def _release(self, state: _State) -> None:
        assert self._backend is not None
        self._backend.release(state)
        self._owned = [owned for owned in self._owned if owned is not state]

    def _dispose(self, state: _State, stage: str) -> tuple[_Error, ...]:
        try:
            self.recorder.run(stage, lambda: self._release(state), cleanup=True)
            return ()
        except _StepFailed as error:
            self._unsafe = True
            return (error.error, *error.cleanup_errors)

    def delete(self, request: DeletionRequest, index: int = 0) -> _EventResult:
        backend, method, prior, revision = self._ready()
        start = len(self.recorder.attempts)
        adopted = False
        path = "admission"
        candidate: _State | None = None
        error: _Error | None = None
        cleanup: tuple[_Error, ...] = ()
        outcome: Literal["accepted", "unchanged", "failed"] = "failed"
        try:
            target = self.recorder.run(
                "delete.admission",
                lambda: self.source.validate_request(request, expected_prior=revision),
            )
            if target == revision:
                path, outcome = "unchanged", "unchanged"
            else:
                path = "replay"
                self.recorder.run(
                    "delete.origin", lambda: self._validate_origin(prior, revision)
                )
                proposal = self.recorder.run(
                    "delete.proposal", lambda: method.propose(target, base=None)
                )
                if proposal.revision != target:
                    failure = _Failure(
                        "malformed", "proposal changed the checked target"
                    )
                    self.recorder._caught(failure, "delete.proposal")
                    raise _StepFailed(_error(failure, "delete.proposal"))
                tokens = self.recorder.run(
                    "delete.resolve", lambda: self.source.retained_tokens(target)
                )
                origin: ReplayOrigin | None = None

                def materialize() -> None:
                    nonlocal candidate, origin
                    if self._canonical_demand is None:
                        origin = self._origin(target, tokens)
                        candidate = self._own(backend.replay(tokens))
                    else:
                        candidate, origin = self._canonical_demand(
                            self, target, tokens, "delete", index
                        )

                self.recorder.run("delete.replay", materialize)
                assert candidate is not None
                checked = candidate
                assert origin is not None
                expected = origin

                def validate() -> None:
                    backend.validate(checked, retained_tokens=target.retained_tokens)
                    if self._canonical_demand is None:
                        backend.bind_origin(checked, tokens=tokens, origin=expected)
                    backend.validate_origin(checked, expected=expected)

                self.recorder.run("delete.validate", validate)
                self._accepted, self._revision = candidate, target
                self._accepted_origin = expected
                adopted = True
                if prior is not self._original:
                    disposal = self._dispose(prior, "delete.release-superseded")
                    if disposal:
                        raise _StepFailed(disposal[0], disposal[1:])
                outcome = "accepted"
        except _StepFailed as failed:
            error, cleanup = failed.error, failed.cleanup_errors
            if candidate is not None and not adopted:
                cleanup += self._dispose(candidate, "delete.dispose-candidate")
        return _EventResult(
            index,
            "delete",
            request.prior.id,
            request.target.id,
            revision.id,
            self._revision.id if self._revision else None,
            adopted,
            path,
            outcome,
            tuple(self.recorder.attempts[start:]),
            error,
            cleanup,
        )

    def answer(self, revision: Revision, query: Query, index: int = 0) -> _EventResult:
        backend, _, accepted, actual = self._ready()
        start = len(self.recorder.attempts)
        scratch: _State | None = None
        tokens: TokenIds | None = None
        output_complete = False
        error: _Error | None = None
        cleanup: tuple[_Error, ...] = ()

        def admit() -> None:
            self.source.retained_tokens(revision)
            if revision != actual:
                raise StaleRevisionError("query prior differs from accepted revision")
            _tokens(query.tokens, self.plan.execution.vocabulary_size)
            _integer(query.max_new_tokens, "generation bound")
            if query.max_new_tokens > 128:
                raise _Failure(
                    "budget", "generation bound exceeds selected backend cap"
                )
            if (
                actual.retained_tokens + len(query.tokens) + query.max_new_tokens
                > _MAX_BRANCH
            ):
                raise _Failure("budget", "query exceeds branch context bound")

        try:
            self.recorder.run("ask.admission", admit)
            self.recorder.run(
                "ask.origin", lambda: self._validate_origin(accepted, actual)
            )

            def fork() -> None:
                nonlocal scratch
                scratch = self._own(backend.fork(accepted))

            self.recorder.run("ask.fork", fork)
            assert scratch is not None
            branch = scratch

            def decode() -> TokenIds:
                nonlocal tokens, output_complete
                try:
                    output = backend.answer(branch, query)
                except BaseException as failure:
                    partial = _partial_tokens(failure)
                    if partial is not None and all(
                        0 <= token < self.plan.execution.vocabulary_size
                        for token in partial
                    ):
                        tokens = partial[: query.max_new_tokens]
                    raise
                _tokens(output, self.plan.execution.vocabulary_size)
                eos = self.plan.execution.eos_id
                if len(output) > query.max_new_tokens or eos in output[:-1]:
                    raise _Failure("backend", "decoder violated pinned stop policy")
                if len(output) < query.max_new_tokens and output[-1] != eos:
                    raise _Failure(
                        "backend", "decoder stopped without EOS or generation bound"
                    )
                tokens, output_complete = output, True
                return output

            tokens = self.recorder.run("ask.answer", decode)
        except _StepFailed as failed:
            error, cleanup = failed.error, failed.cleanup_errors
        finally:
            if scratch is not None:
                release_errors = self._dispose(scratch, "ask.release-scratch")
                if error is None and release_errors:
                    error, release_errors = release_errors[0], release_errors[1:]
                cleanup += release_errors
        answer = _Answer(
            index,
            query.id,
            _query_digest(query, self.plan.execution),
            revision.id,
            tokens,
            "eos"
            if output_complete and tokens and tokens[-1] == self.plan.execution.eos_id
            else "generation-bound"
            if output_complete
            else "decode-failed"
            if tokens is not None
            else "unavailable",
            "complete"
            if output_complete
            else "partial"
            if tokens is not None
            else "unavailable",
            unscorable_reason="evaluation pending"
            if output_complete
            else "complete model output unavailable",
        )
        return _EventResult(
            index,
            "ask",
            revision.id,
            revision.id,
            actual.id,
            actual.id,
            False,
            "query",
            "failed" if error else "answered",
            tuple(self.recorder.attempts[start:]),
            error,
            cleanup,
            answer=answer,
        )

    def _close_scope(self) -> None:
        if self._backend is not None:
            self._backend.close()

    def close(self) -> tuple[_Error, ...]:
        if self._closed:
            return self.close_errors
        self._closed = True
        errors: list[_Error] = []

        def attempt(stage: str, operation: Callable[[], None]) -> None:
            try:
                self.recorder.run(stage, operation, cleanup=True)
            except _StepFailed as failed:
                errors.extend((failed.error, *failed.cleanup_errors))

        if self._method is not None:
            attempt("teardown.method", self._method.close)
        for state in tuple(reversed(self._owned)):

            def release(owned: _State = state) -> None:
                self._release(owned)

            attempt("teardown.release", release)
        if self._backend is not None:
            attempt("teardown.scope", self._close_scope)

            def check_empty() -> None:
                assert self._backend is not None
                memory = _memory(self._backend)
                if (
                    memory.live_states
                    or memory.live_state_bytes
                    or memory.live_readout_bytes
                    or memory.live_workspace_bytes
                    or memory.live_graphs
                ):
                    raise _Failure(
                        "ownership", "live treatment allocations remain after close"
                    )

            attempt("teardown.ledger", check_empty)
        self._original = self._accepted = None
        self._accepted_origin = None
        self._owned.clear()
        self.close_errors = tuple(errors)
        return self.close_errors


def _skip_events(
    workload: Workload, actual: RevisionId | None, reason: str, start: int = 0
) -> tuple[_EventResult, ...]:
    return tuple(
        _EventResult(
            i,
            "delete" if isinstance(event, Delete) else "ask",
            event.request.prior.id if isinstance(event, Delete) else event.revision.id,
            event.request.target.id if isinstance(event, Delete) else event.revision.id,
            actual,
            actual,
            False,
            "unattempted",
            "skipped",
            (),
            skip_reason=reason,
        )
        for i, event in enumerate(workload.events)
        if i >= start
    )


def _skipped_treatment(
    identity: str, workload: Workload, reason: str
) -> _TreatmentResult:
    unknown = _unmeasured("workload", reason)
    return _TreatmentResult(
        identity,
        "skipped",
        None,
        False,
        False,
        "skipped",
        (),
        (),
        _skip_events(workload, None, reason),
        None,
        (),
        unknown,
        _unmeasured("teardown", reason),
        _unmeasured("workload-plus-teardown", reason),
    )


def _unsafe(errors: Sequence[_Error]) -> bool:
    return any(
        e.kind
        in {
            "oom",
            "device",
            "synchronization",
            "ownership",
            "interrupted",
            "incompatible",
        }
        or e.stage.endswith((".accounting", ".synchronize"))
        for e in errors
    )


class _RuntimeFactory(Protocol):
    def __call__(
        self,
        source: SealedSource,
        plan: StudyPlan,
        weights: _Weights,
        check_boundary: Callable[[], None] | None = None,
        *,
        attestation: bytes,
    ) -> _TreatmentRuntime: ...


def _run_treatment(
    identity: str,
    method: FullReplay,
    source: SealedSource,
    workload: Workload,
    plan: StudyPlan,
    weights: _Weights,
    token_offset: int = 0,
    check_boundary: Callable[[], None] | None = None,
    *,
    attestation: bytes,
    _runtime_factory: _RuntimeFactory = _TreatmentRuntime,
) -> tuple[_TreatmentResult, bool]:
    runtime = _runtime_factory(
        source, plan, weights, check_boundary, attestation=attestation
    )
    runtime.recorder.token_offset = token_offset
    events: list[_EventResult] = []
    row: _EventResult | None = None
    primary: _Error | None = None
    cleanup: tuple[_Error, ...] = ()
    setup_ok = False
    setup_attempts: tuple[_Attempt, ...] = ()
    final_errors: list[_Error] = []
    workload_cost = _unmeasured("workload", "factual read was not reached")
    teardown = _unmeasured("teardown", "teardown not reached")
    close_errors: tuple[_Error, ...] = ()
    before_close = 0
    workload_complete = False
    try:
        try:
            runtime.setup(method)
            setup_ok = True
        finally:
            setup_attempts = tuple(runtime.recorder.attempts)
        for i, event in enumerate(workload.events):
            row = (
                runtime.delete(event.request, i)
                if isinstance(event, Delete)
                else runtime.answer(event.revision, event.query, i)
            )
            events.append(row)
            if row.error is not None:
                primary = row.error
                cleanup = row.cleanup_errors
                break
            row = None
        workload_complete = primary is None
    except _StepFailed as failed:
        primary, cleanup = failed.error, failed.cleanup_errors
    except BaseException as failed:
        runtime.recorder._caught(failed, "treatment")
        errors = _errors(failed, "treatment")
        # A returned row may still be awaiting append or either error assignment.
        if row is not None and row.index == len(events):
            events.append(row)
        if row is not None and row.error is not None:
            primary = row.error
            cleanup = row.cleanup_errors + errors
        else:
            primary, cleanup = errors[0], errors[1:]
    finally:
        actual = runtime.revision.id if runtime.revision else None
        if not setup_ok:
            reason = "blocked by setup failure"
        elif row is not None and row.error is not None:
            reason = f"blocked by event {row.index}"
        else:
            reason = "blocked by treatment failure"
        events.extend(_skip_events(workload, actual, reason, len(events)))
        backend = runtime._backend
        if runtime.workload_mark is not None:
            workload_cost, failures = runtime.recorder._finish(
                runtime.workload_mark, "workload", backend, partial=primary is not None
            )
            final_errors.extend(failures)
        mark, failures = runtime.recorder._begin(backend, "teardown")
        final_errors.extend(failures)
        before_close = len(runtime.recorder.attempts)
        try:
            close_errors = runtime.close()
        except BaseException as failure:
            runtime.recorder._caught(failure, "teardown.unexpected")
            close_errors = _errors(failure, "teardown.unexpected")
            # close normally contains individual errors. This protects the
            # storage scope even from an unexpected runtime bookkeeping error.
            if backend is not None:
                try:
                    runtime._close_scope()
                except BaseException as secondary:
                    runtime.recorder._caught(secondary, "teardown.emergency-scope")
                    close_errors += _errors(secondary, "teardown.emergency-scope")
        final_errors.extend(close_errors)
        teardown, failures = runtime.recorder._finish(
            mark, "teardown", backend, partial=bool(close_errors)
        )
        final_errors.extend(failures)
    if final_errors and primary is None:
        primary = final_errors[0]
    cleanup += tuple(final_errors)
    attempts = tuple(runtime.recorder.attempts[before_close:])
    result = _TreatmentResult(
        identity,
        "succeeded" if setup_ok else "failed",
        runtime.revision.id if runtime.revision else None,
        workload_complete,
        not close_errors
        and not any(e.stage.startswith("teardown") for e in final_errors),
        "failed" if primary else "complete",
        setup_attempts,
        attempts,
        tuple(events),
        primary,
        cleanup,
        workload_cost,
        teardown,
        _combine(workload_cost, teardown),
    )
    all_errors = [
        e
        for attempt in runtime.recorder.attempts
        for e in (attempt.error, *attempt.cleanup_errors)
        if e
    ]
    # A cleanup operation that raised remains an unsafe boundary even when a later
    # scope.close reports zero live storage. No new treatment follows it.
    unsafe_cleanup = bool(close_errors or cleanup or runtime._unsafe)
    return result, unsafe_cleanup or _unsafe(
        (*all_errors, *((primary,) if primary is not None else ()))
    )


def _safe_begin(
    backend: _StateBackend | None,
    stage: str,
    *,
    on_error: Callable[[BaseException, str], None] | None = None,
) -> tuple[_Mark | None, tuple[_Error, ...]]:
    mark: _Mark | None = None
    try:
        mark = _begin()
        return replace(
            mark, memory=_memory(backend) if backend is not None else None
        ), ()
    except BaseException as error:
        if on_error is not None:
            on_error(error, stage + ".accounting")
        return mark, _errors(error, stage + ".accounting")


def _safe_finish(
    mark: _Mark | None,
    window: str,
    backend: _StateBackend | None,
    *,
    partial: bool = False,
    on_error: Callable[[BaseException, str], None] | None = None,
) -> tuple[RuntimeCost, tuple[_Error, ...]]:
    if mark is None:
        return _unmeasured(window, "measurement start failed"), ()
    try:
        return _finish(mark, window, backend, partial=partial), ()
    except BaseException as error:
        if on_error is not None:
            on_error(error, window + ".accounting")
        failures = _errors(error, window + ".accounting")
    try:
        cost = _finish(mark, window, partial=True)
    except BaseException as error:
        if on_error is not None:
            on_error(error, window + ".accounting")
        failures += _errors(error, window + ".accounting")
        cost = _unmeasured(window, "measurement finish failed")
    return replace(
        cost,
        memory_reason="measurement failed; live allocation safety is unknown",
    ), failures


def _environment() -> dict[str, object]:
    packages: dict[str, str | None] = {}
    for name in (
        "emend",
        "torch",
        "triton",
        "flash-linear-attention",
        "transformers",
        "causal-conv1d",
        "safetensors",
        "tokenizers",
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "system": platform.system(),
        "kernel": platform.release(),
        "packages": packages,
    }


def _attest(weights: _Weights, execution: ExecutionPin) -> bytes:
    if not weights.frozen_eval or weights.eos_id != execution.eos_id:
        raise _Failure("incompatible", "backend frozen/eval or EOS attestation differs")
    provenance = weights.provenance
    for name, expected in (
        ("model_id", execution.model_id),
        ("model_revision", execution.weight_revision),
        ("fla_revision", execution.source_revision),
        ("config_sha256", execution.configuration),
        ("tokenizer_sha256", execution.tokenization.artifact),
        ("vocabulary_size", execution.vocabulary_size),
    ):
        if provenance.get(name) != expected:
            raise _Failure(
                "incompatible", "backend provenance differs from execution pin"
            )
    environment = _environment()
    if _digest(environment) != execution.resolved_environment:
        raise _Failure("incompatible", "actual environment differs from execution pin")
    if _digest(provenance.get("numerical_policy")) != execution.numerical_policy:
        raise _Failure(
            "incompatible", "backend numerical policy differs from execution pin"
        )
    # Serialize while the shared object is live, then keep only immutable bytes.
    return _encode(
        {
            "backend_provenance": provenance,
            "environment": environment,
            "environment_digest": _digest(environment),
            "numerical_policy_digest": execution.numerical_policy,
        }
    )


def _score(answer: _Answer, reference: ReferenceAnswer, eos: int) -> bool:
    assert answer.tokens is not None
    actual = (
        answer.tokens[:-1]
        if answer.tokens and answer.tokens[-1] == eos
        else answer.tokens
    )
    expected = (
        reference.tokens[:-1]
        if reference.tokens and reference.tokens[-1] == eos
        else reference.tokens
    )
    return actual == expected


def _evaluate(
    treatments: tuple[_TreatmentResult, ...], plan: StudyPlan
) -> tuple[tuple[_TreatmentResult, ...], _QuestionCounts]:
    references = {(r.revision, r.query_id): r for r in plan.evaluation.references}
    updated: list[_TreatmentResult] = []
    evaluator_failed = False
    for treatment in treatments:
        events: list[_EventResult] = []
        for event in treatment.events:
            answer = event.answer
            if answer is not None and answer.output_status == "complete":
                try:
                    score = _score(
                        answer,
                        references[(answer.revision, answer.query_id)],
                        plan.execution.eos_id,
                    )
                    answer = replace(answer, score=score, unscorable_reason=None)
                except Exception:
                    evaluator_failed = True
                    answer = replace(
                        answer,
                        score=None,
                        unscorable_reason="evaluator failed; aggregate invalid",
                    )
            events.append(replace(event, answer=answer))
        updated.append(replace(treatment, events=tuple(events)))
    questions = [event for t in updated for event in t.events if event.kind == "ask"]
    answered = sum(
        e.answer is not None and e.answer.output_status == "complete" for e in questions
    )
    correct = sum(e.answer is not None and e.answer.score is True for e in questions)
    unscorable = sum(
        e.answer is not None
        and e.answer.output_status == "complete"
        and e.answer.score is None
        for e in questions
    )
    counts = _QuestionCounts(
        len(questions),
        sum(e.outcome != "skipped" for e in questions),
        answered,
        sum(e.outcome == "failed" for e in questions),
        sum(e.outcome == "skipped" for e in questions),
        unscorable,
        correct,
        correct / answered if answered and not evaluator_failed else None,
        correct / len(questions) if questions and not evaluator_failed else None,
        "evaluator failed"
        if evaluator_failed
        else "no scheduled questions"
        if not questions
        else None,
    )
    return tuple(updated), counts


def _publication_failure(report: StudyReport, failure: BaseException) -> StudyReport:
    errors = _errors(failure, "publication")
    return replace(
        report,
        status="failed",
        primary_error=report.primary_error or errors[0],
        cleanup_errors=(*report.cleanup_errors, *errors),
    )


def _publish(
    store: ArtifactStore,
    manifest: bytes,
    provenance: bytes | None,
    report: StudyReport,
    limit: int,
) -> StudyReport:
    try:
        mark, timing_errors = _safe_begin(None, "publication")
        # Keep timer failures even if static publication fails before _safe_finish.
        report = replace(
            report,
            status="failed" if timing_errors else report.status,
            primary_error=report.primary_error
            or (timing_errors[0] if timing_errors else None),
            cleanup_errors=(*report.cleanup_errors, *timing_errors),
        )
        static = [store.publish_raw("manifest.json", manifest, stored_limit=limit)]
        if provenance is not None:
            static.append(
                store.publish_raw("execution.json", provenance, stored_limit=limit)
            )
        cost, failures = _safe_finish(
            mark, "publication-through-static-artifacts", None
        )
        report = replace(
            report,
            status="failed" if failures else report.status,
            primary_error=report.primary_error or (failures[0] if failures else None),
            cleanup_errors=(*report.cleanup_errors, *failures),
            publication_cost=replace(
                cost,
                coverage="partial",
                reason="final report/index publication and store closure excluded",
            )
            if cost.coverage != "unmeasured"
            else cost,
        )
        payload = _encode(report)
        if len(payload) > STUDY_DECODED_LIMIT:
            raise _Failure("artifact", "scalar report exceeds decoded report limit")
        receipt = store.publish(
            "report.emend",
            payload,
            stored_limit=limit,
            decoded_limit=STUDY_DECODED_LIMIT,
        )
        inventory = store.inventory()
        expected = {file.path: file.stored for file in static}
        expected[receipt.path] = receipt.stored
        terminal_path = str(Path(receipt.path).parent / ".emend-terminal.json")
        expected[terminal_path] = next(
            file.stored for file in inventory.files if file.path == terminal_path
        )
        if (
            {file.path: file.stored for file in inventory.files} != expected
            or expected[terminal_path].bytes != STUDY_TERMINAL_BYTES
            or expected[terminal_path].sha256
            != hashlib.sha256(b" " * STUDY_TERMINAL_BYTES).hexdigest()
        ):
            raise _Failure(
                "artifact", "study inventory differs from published payloads"
            )
        entries: list[dict[str, object]] = []
        for file in inventory.files:
            entry: dict[str, object] = {
                "path": Path(file.path).name,
                "encoding": receipt.encoding if file.path == receipt.path else "raw",
                "bytes": file.stored.bytes,
                "sha256": file.stored.sha256,
            }
            if file.path == receipt.path:
                entry["decoded"] = {
                    "bytes": receipt.decoded.bytes,
                    "sha256": receipt.decoded.sha256,
                }
            entries.append(entry)
        index = _encode(
            {
                "schema_version": STUDY_INDEX_SCHEMA,
                "publication_boundary": "payloads-and-index",
                "files": entries,
            }
        )
        if len(index) > STUDY_INDEX_LIMIT:
            raise _Failure("artifact", "study index exceeds index limit")
        store.publish_raw("index.json", index, stored_limit=STUDY_INDEX_LIMIT)
        return report
    except BaseException as error:
        raise StudyArtifactError(_publication_failure(report, error), error) from error


def _terminal_reason(error: BaseException) -> TerminalReason:
    if not isinstance(error, Exception):
        return TerminalReason.interrupted
    if isinstance(error, ArtifactStoreError):
        try:
            return TerminalReason(error.reason_code)
        except ValueError:
            pass
    return TerminalReason.publication_failed


def run_study(
    *,
    source: SealedSource,
    workload: Workload,
    plan: StudyPlan,
    methods: tuple[FullReplay, ...],
) -> StudyReport:
    """Execute the fixed replay policy and publish scalar evidence for every event.

    Admission failures perform no model work. Operational failures return an
    explicitly failed/partial report after cleanup and publication. Artifact
    failures raise StudyArtifactError with that in-memory report attached.
    """
    return _execute_study(source=source, workload=workload, plan=plan, methods=methods)


def _run_study_with_weights(
    *,
    source: SealedSource,
    workload: Workload,
    plan: StudyPlan,
    methods: tuple[FullReplay, ...],
    weights: _Weights,
    attestation: bytes,
    check_boundary: Callable[[], None] | None = None,
    progress: _BorrowedStudyProgress | None = None,
) -> StudyReport:
    """Run fresh treatment scopes under an assay's attested shared weights.

    The assay retains the full attestation once and owns shared load and close.
    Child execution artifacts reference its SHA-256 instead of copying it.
    """
    if progress is not None:
        if (
            type(progress) is not _BorrowedStudyProgress
            or progress.claimed is not False
            or type(progress.entered) is not int
            or progress.entered != 0
            or progress.snapshot is not None
        ):
            raise StudyAdmissionError("borrowed study requires fresh progress")
        progress.claimed = True
    try:
        parent = json.loads(attestation)
        provenance = parent["backend_provenance"]
        expected = plan.execution
        matches = (
            _encode(parent) == attestation
            and parent["environment_digest"] == expected.resolved_environment
            and _digest(parent["environment"]) == expected.resolved_environment
            and parent["numerical_policy_digest"] == expected.numerical_policy
            and _digest(provenance["numerical_policy"]) == expected.numerical_policy
            and provenance["model_id"] == expected.model_id
            and provenance["model_revision"] == expected.weight_revision
            and provenance["fla_revision"] == expected.source_revision
            and provenance["config_sha256"] == expected.configuration
            and provenance["tokenizer_sha256"] == expected.tokenization.artifact
            and provenance["vocabulary_size"] == expected.vocabulary_size
            and weights.eos_id == expected.eos_id
            and weights.frozen_eval
        )
    except (ValueError, TypeError, KeyError) as error:
        raise StudyAdmissionError("invalid shared execution attestation") from error
    if not matches:
        raise StudyAdmissionError("shared execution attestation differs from plan")
    return _execute_study(
        source=source,
        workload=workload,
        plan=plan,
        methods=methods,
        borrowed=weights,
        attestation=attestation,
        check_boundary=check_boundary,
        progress=progress,
    )


def _execute_study(
    *,
    source: SealedSource,
    workload: Workload,
    plan: StudyPlan,
    methods: tuple[FullReplay, ...],
    borrowed: _Weights | None = None,
    attestation: bytes | None = None,
    check_boundary: Callable[[], None] | None = None,
    progress: _BorrowedStudyProgress | None = None,
) -> StudyReport:
    if progress is not None and borrowed is None:
        raise StudyAdmissionError("study progress requires borrowed weights")
    output, manifest = _admit(source, workload, plan, methods)
    try:
        if ".." in plan.output.parts:
            raise StudyAdmissionError("output must not contain '..'")
        lexical = plan.output if plan.output.is_absolute() else Path.cwd() / plan.output
        lexical.parent.mkdir(parents=True, exist_ok=True)
        store = ArtifactStore.create_output(
            output=lexical,
            total_limit=plan.resources.retained_artifact_bytes,
            terminal_bytes=STUDY_TERMINAL_BYTES,
            max_entries=STUDY_MAX_ENTRIES,
        )
    except (OSError, ArtifactStoreError) as error:
        raise StudyAdmissionError("cannot reserve a new artifact directory") from error
    try:
        report = _execute_reserved_study(
            source=source,
            workload=workload,
            plan=plan,
            methods=methods,
            output=output,
            manifest=manifest,
            store=store,
            borrowed=borrowed,
            attestation=attestation,
            check_boundary=check_boundary,
            progress=progress,
        )
    except BaseException as error:
        original = error.original if isinstance(error, StudyArtifactError) else error
        failures: list[BaseException] = [original]
        terminal_error: BaseException | None = None
        try:
            store.terminal(_terminal_reason(original))
        except BaseException as failure:
            terminal_error = failure
            failures.append(failure)
        close_error: BaseException | None = None
        try:
            store.close()
        except BaseException as failure:
            close_error = failure
            failures.append(failure)
        cause = (
            BaseExceptionGroup("ordered publication and cleanup failures", failures)
            if len(failures) > 1
            else original
        )
        if isinstance(error, StudyArtifactError):
            report = error.report
            for cleanup_failure in (terminal_error, close_error):
                if cleanup_failure is not None:
                    report = _publication_failure(report, cleanup_failure)
            raise StudyArtifactError(report, cause) from cause
        raise cause from None
    try:
        store.close()
    except BaseException as error:
        # Closure already attempted every descriptor. No terminal reopen is safe.
        raise StudyArtifactError(_publication_failure(report, error), error) from error
    return report


def _execute_reserved_study(
    *,
    source: SealedSource,
    workload: Workload,
    plan: StudyPlan,
    methods: tuple[FullReplay, ...],
    output: Path,
    manifest: bytes,
    store: ArtifactStore,
    borrowed: _Weights | None,
    attestation: bytes | None,
    check_boundary: Callable[[], None] | None,
    progress: _BorrowedStudyProgress | None = None,
) -> StudyReport:
    startup = _Recorder(plan)
    weights = borrowed
    provenance: bytes | None = None
    execution_attestation: bytes | None = None
    primary: _Error | None = None
    cleanup: tuple[_Error, ...] = ()
    results: list[_TreatmentResult] = []
    shared_close: tuple[_Attempt, ...] = ()
    blocked: str | None = None
    try:
        if borrowed is not None:
            assert attestation is not None
            execution_attestation = attestation
            provenance = _encode(
                {
                    "parent_execution_evidence_sha256": hashlib.sha256(
                        attestation
                    ).hexdigest(),
                    "shared_weights_lifetime": "owned by parent assay",
                }
            )
        else:

            def load() -> None:
                nonlocal weights
                weights = _load_weights(plan)
                startup.weights = weights

            startup.run("startup.load", load)
            assert weights is not None
            execution_attestation = startup.run(
                "startup.attest", lambda: _attest(weights, plan.execution)
            )
            provenance = execution_attestation
    except _StepFailed as failed:
        primary, cleanup = failed.error, failed.cleanup_errors
        blocked = "blocked by shared-weight startup failure"
    except BaseException as error:
        failures = _errors(error, "startup.unexpected")
        primary, cleanup = failures[0], failures[1:]
        blocked = "blocked by shared-weight startup failure"
    if progress is not None:
        occurrences: list[_Error] = []
        if primary is not None:
            occurrences.extend((primary, *cleanup))
    attempted_total = 0
    try:
        for i, method in enumerate(methods):
            identity = f"full-replay-{i:04d}"
            if blocked:
                results.append(_skipped_treatment(identity, workload, blocked))
                continue
            assert weights is not None
            assert execution_attestation is not None
            if progress is not None:
                progress.entered += 1
            result, unsafe = _run_treatment(
                identity,
                method,
                source,
                workload,
                plan,
                weights,
                attempted_total,
                check_boundary,
                attestation=execution_attestation,
            )
            results.append(result)
            if progress is not None:
                # After a complete workload, the primary is already in cleanup.
                if not result.workload_complete and result.primary_error is not None:
                    occurrences.append(result.primary_error)
                occurrences.extend(result.cleanup_errors)
            if result.teardown_cost.memory is not None:
                attempted_total += result.teardown_cost.memory.attempted_input_tokens
            if primary is None and result.primary_error:
                primary = result.primary_error
            if unsafe:
                blocked = f"blocked by unsafe failure in {identity}"
    except BaseException as error:
        errors = _errors(error, "study.unexpected")
        if progress is not None:
            occurrences.extend(errors)
        primary = primary or errors[0]
        cleanup += errors
        for i in range(len(results), len(methods)):
            results.append(
                _skipped_treatment(
                    f"full-replay-{i:04d}",
                    workload,
                    "blocked by unexpected study failure",
                )
            )
    finally:
        if weights is not None and borrowed is None:
            recorder = _Recorder(plan, weights)
            try:
                recorder.run("shared-teardown", weights.close, cleanup=True)
            except _StepFailed as failed:
                if primary is None:
                    primary = failed.error
                cleanup += (failed.error, *failed.cleanup_errors)
            shared_close = tuple(recorder.attempts)
    raw = tuple(results)
    if progress is not None:
        progress.snapshot = _BorrowedStudySnapshot(
            raw, primary, cleanup, tuple(occurrences)
        )
    mark, timing_errors = _safe_begin(None, "evaluation")
    if progress is not None:
        progress.record_timing(timing_errors)
    treatments, questions = _evaluate(raw, plan)
    if progress is not None:
        assert progress.snapshot is not None
        progress.snapshot = replace(
            progress.snapshot, treatments=treatments, evaluated=True
        )
    evaluation, failures = _safe_finish(
        mark, "evaluation-after-all-treatment-scopes", None
    )
    if progress is not None:
        progress.record_timing(failures, evaluation)
    timing_errors += failures
    if timing_errors:
        primary = primary or timing_errors[0]
        cleanup += timing_errors
    complete = sum(t.status == "complete" for t in treatments)
    failed_count = sum(t.status == "failed" for t in treatments)
    skipped = sum(t.status == "skipped" for t in treatments)
    shared_weight_bytes = max(
        (
            a.cost.memory.shared_weight_bytes
            for t in treatments
            for a in t.setup_attempts
            if a.cost.memory
        ),
        default=None,
    )
    resolved = _encode(
        {
            "resolved_plan": json.loads(manifest),
            "execution_evidence_digest": hashlib.sha256(provenance).hexdigest()
            if provenance
            else None,
        }
    )
    report = StudyReport(
        Digest(hashlib.sha256(resolved).hexdigest()),
        output / "index.json",
        complete,
        failed_count,
        skipped,
        "complete"
        if complete == len(methods) and primary is None
        else "partial"
        if complete
        else "failed",
        treatments,
        tuple(startup.attempts),
        shared_close,
        evaluation,
        _unmeasured("publication", "not yet published"),
        questions,
        primary,
        cleanup,
        shared_weight_bytes,
        len(_encode(source.retained_tokens(source.base))),
    )
    try:
        return _publish(
            store, resolved, provenance, report, plan.resources.retained_artifact_bytes
        )
    except StudyArtifactError:
        raise
    except BaseException as error:
        raise StudyArtifactError(_publication_failure(report, error), error) from error
