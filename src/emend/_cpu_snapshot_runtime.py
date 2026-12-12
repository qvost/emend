"""Private in-memory CPU storage diagnostic. This is not a scientific assay.

Borrow already constructed weights, reuse the treatment loop, and publish a
canonical snapshot only after the enclosing recorder observations succeed.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal, cast

import torch

from . import study as s
from ._replay_origin import ReplayOrigin, token_digest
from ._snapshot_tensors import ByteCounts
from .backend import (
    CompatibilityError,
    FrozenModel,
    SnapshotHandle,
    SnapshotImportLedger,
    SnapshotLedger,
    SnapshotOwner,
    StateBackend,
    StateOwnershipError,
    _storage_bytes,
)
from .context import (
    Delete,
    Digest,
    Revision,
    SealedSource,
    SourceId,
    TokenIds,
    Workload,
)
from .methods import FullReplay

_MECHANISM = "cpu-causal-snapshots-v1"


@dataclass(frozen=True)
class _CpuRequest:
    workload: str
    stage: Literal["setup", "delete"]
    event_index: int | None
    origin: ReplayOrigin
    represented_tokens: int
    status: Literal["complete", "failed", "skipped", "unattempted"] = "unattempted"
    lookup: Literal["hit", "miss"] | None = None
    saved_by: int | None = None


@dataclass(frozen=True)
class _CpuException:
    stage: str
    original: BaseException
    errors: tuple[s._Error, ...]
    partial_tokens: TokenIds | None


@dataclass(frozen=True)
class _CpuScopeObservation:
    workload: str
    memory: s._Memory
    imports: SnapshotImportLedger


@dataclass(frozen=True)
class _CpuObservation:
    stage: str
    scopes: tuple[_CpuScopeObservation, ...]
    context_bytes: ByteCounts
    context_partial_bytes: ByteCounts
    source_leases: int
    lent_copies: int
    scope_state_bytes: int
    scope_readout_bytes: int
    shared_weight_bytes: int
    mutable_payload_bytes: int
    total_owned_bytes: int


@dataclass(frozen=True)
class _CpuScopeLedger:
    workload: str
    imports: SnapshotImportLedger | None
    final_memory: s._Memory | None
    token_offset: int
    final_attempted_input_tokens: int | None


@dataclass(frozen=True)
class _CpuContextResult:
    mechanism: str
    mechanism_identity: Digest
    scientific_eligible: Literal[False]
    source_id: SourceId
    execution_pin_sha256: str
    attestation_sha256: str
    workload_digests: tuple[tuple[str, Digest], ...]
    manifest_digests: tuple[tuple[str, str], ...]
    treatments: tuple[s._TreatmentResult, ...]
    requests: tuple[_CpuRequest, ...]
    context_ledger: SnapshotLedger | None
    scope_ledgers: tuple[_CpuScopeLedger, ...]
    observations: tuple[_CpuObservation, ...]
    observed_peak_owned_bytes: int | None
    published_origins: tuple[ReplayOrigin, ...]
    physical_closed: bool
    status: Literal["complete", "failed"]
    primary_error: s._Error | None
    cleanup_errors: tuple[s._Error, ...]
    exceptions: tuple[_CpuException, ...]
    context_cost: s.RuntimeCost
    context_close_cost: s.RuntimeCost
    attempted_input_tokens: int | None
    observed_attempted_input_lower_bound: int


class _CpuAdmissionError(ValueError):
    """Preflight failed without a treatment scope; retain clocks and raw causes."""

    def __init__(
        self,
        original: BaseException,
        cost: s.RuntimeCost,
        close_cost: s.RuntimeCost,
        exceptions: tuple[_CpuException, ...],
    ) -> None:
        super().__init__("CPU snapshot diagnostic admission failed")
        self.original = original
        self.context_cost = cost
        self.context_close_cost = close_cost
        self.exceptions = exceptions
        self.errors = tuple(error for item in exceptions for error in item.errors)


def _origin(
    source: SealedSource, revision: Revision, execution: str, attestation: str
) -> ReplayOrigin:
    tokens = source.retained_tokens(revision)
    return ReplayOrigin(
        source.id,
        revision.id,
        len(tokens),
        token_digest(tokens),
        execution,
        attestation,
    )


@dataclass(frozen=True)
class _Admission:
    identity: Digest
    execution: str
    attestation: str
    workloads: tuple[tuple[str, Digest], ...]
    manifests: tuple[tuple[str, str], ...]
    requests: tuple[_CpuRequest, ...]


def _admit(
    source: SealedSource,
    workloads: tuple[tuple[str, Workload], ...],
    plan: s.StudyPlan,
    attestation: bytes,
) -> _Admission:
    if plan.model_snapshot is not None:
        raise s.StudyAdmissionError("CPU diagnostic accepts constructed weights only")
    if type(attestation) is not bytes or not attestation:
        raise s.StudyAdmissionError("CPU diagnostic requires nonempty raw bytes")
    if type(workloads) is not tuple or not 1 <= len(workloads) <= 7:
        raise s.StudyAdmissionError("CPU diagnostic requires one to seven workloads")
    names: set[str] = set()
    events = 0
    for entry in workloads:
        if (
            type(entry) is not tuple
            or len(entry) != 2
            or type(entry[0]) is not str
            or not entry[0].strip()
            or type(entry[1]) is not Workload
        ):
            raise s.StudyAdmissionError("invalid named workload tuple")
        name, workload = entry
        if name in names:
            raise s.StudyAdmissionError("conflicting workload names")
        names.add(name)
        events += len(workload.events)
    if events > 64:
        raise s.StudyAdmissionError("CPU diagnostic exceeds 64 total events")
    execution = hashlib.sha256(s._encode(plan.execution)).hexdigest()
    raw = hashlib.sha256(attestation).hexdigest()
    manifests: list[tuple[str, str]] = []
    requests: list[_CpuRequest] = []
    upper = 0
    for name, workload in workloads:
        _, manifest = s._admit(source, workload, plan, (FullReplay(),))
        manifests.append((name, hashlib.sha256(manifest).hexdigest()))
        upper += int(json.loads(manifest)["required_token_upper_bound"])
        revision = source.base
        requests.append(
            _CpuRequest(
                name,
                "setup",
                None,
                _origin(source, revision, execution, raw),
                revision.retained_tokens,
            )
        )
        for index, event in enumerate(workload.events):
            if isinstance(event, Delete):
                target = source.validate_request(event.request, expected_prior=revision)
                if target != revision:
                    requests.append(
                        _CpuRequest(
                            name,
                            "delete",
                            index,
                            _origin(source, target, execution, raw),
                            target.retained_tokens,
                        )
                    )
                revision = target
    if len({request.origin for request in requests}) > 4:
        raise s.StudyAdmissionError("CPU diagnostic exceeds four canonical revisions")
    if upper > plan.resources.max_total_consumed_tokens:
        raise s.StudyAdmissionError(
            "CPU aggregate conservative input work exceeds limit"
        )
    workload_digests = tuple(
        (name, s._digest(workload)) for name, workload in workloads
    )
    manifest_digests = tuple(manifests)
    identity = s._digest(
        (_MECHANISM, source.id, execution, raw, workload_digests, manifest_digests)
    )
    return _Admission(
        identity, execution, raw, workload_digests, manifest_digests, tuple(requests)
    )


@dataclass(frozen=True)
class _PendingDemand:
    request: int
    handle: SnapshotHandle | None


class _CpuContext:
    def __init__(
        self,
        source: SealedSource,
        plan: s.StudyPlan,
        weights: FrozenModel,
        attestation: bytes,
        admission: _Admission,
        capture: Callable[[BaseException, str], None],
    ) -> None:
        self.source, self.plan, self.weights = source, plan, weights
        self.attestation, self.admission = attestation, admission
        self.capture = capture
        self.model = weights._model
        self.owner: SnapshotOwner | None = None
        self.requests = list(admission.requests)
        self.handles: dict[ReplayOrigin, tuple[SnapshotHandle, int]] = {}
        self.pending: _PendingDemand | None = None
        self.active_request: int | None = None
        self.failed = False
        self.current_workload = ""
        self.runtimes: list[tuple[str, s._TreatmentRuntime]] = []
        self.observations: list[_CpuObservation] = []

    def open(self) -> None:
        self.owner = self.weights._cpu_snapshot_owner(
            self.source, base_origin=self.requests[0].origin
        )

    def check_weights(self, scope: StateBackend | None = None) -> None:
        model = self.weights._model
        if (
            model is None
            or model is not self.model
            or self.weights.device != torch.device("cpu")
            or not self.weights.frozen_eval
            or any(module.training for module in model.modules())
            or any(
                tensor.device.type != "cpu" or tensor.requires_grad
                for tensor in (*model.parameters(), *model.buffers())
            )
        ):
            raise CompatibilityError(
                "Admitted weights changed or left frozen CPU storage"
            )
        owner = self.owner
        if owner is None or owner._weights is not self.weights:
            raise StateOwnershipError("CPU context lost its exact weights binding")
        expected_owners = set() if owner._closed else {owner}
        if self.weights._snapshot_owners != expected_owners:
            raise StateOwnershipError("CPU context no longer has exclusive ownership")
        if scope is not None and scope._weights is not self.weights:
            raise StateOwnershipError("CPU scope belongs to foreign weights")
        known = {runtime._backend for _, runtime in self.runtimes}
        if not self.weights._scopes <= known:
            raise StateOwnershipError("Unowned scope entered the CPU context")

    def boundary(self) -> None:
        self.check_weights()
        assert self.owner is not None
        self.owner._check_available()
        if self.failed or self.weights._scopes:
            raise StateOwnershipError(
                "Failed context or preceding live scope blocks work"
            )

    def caught(self, error: BaseException, stage: str) -> None:
        self.capture(error, stage)
        self.failed = True
        if self.active_request is not None:
            row = self.requests[self.active_request]
            self.requests[self.active_request] = replace(row, status="failed")
        self.pending = None

    def sample(self, stage: str) -> _CpuObservation:
        self.check_weights()
        assert self.owner is not None and self.model is not None
        context = self.owner.ledger()
        scopes: list[_CpuScopeObservation] = []
        for name, runtime in self.runtimes:
            scope = runtime._backend
            if scope is None:
                continue
            if not isinstance(scope, StateBackend):
                raise StateOwnershipError(
                    "CPU context requires the real storage backend"
                )
            self.check_weights(scope)
            memory = s._memory(cast(s._StateBackend, scope))
            _cpu_device_limits(memory)
            scopes.append(_CpuScopeObservation(name, memory, scope.snapshot_ledger()))
        state = sum(item.memory.live_state_bytes for item in scopes)
        readout = sum(item.memory.live_readout_bytes for item in scopes)
        shared = _storage_bytes(iter((*self.model.parameters(), *self.model.buffers())))
        mutable = state + readout + context.live_bytes.total
        observation = _CpuObservation(
            stage,
            tuple(scopes),
            context.live_bytes,
            context.partial_bytes,
            context.source_leases,
            context.lent_copies,
            state,
            readout,
            shared,
            mutable,
            mutable + shared,
        )
        self.observations.append(observation)
        return observation

    def demand(
        self,
        runtime: s._TreatmentRuntime,
        revision: Revision,
        tokens: TokenIds,
        stage: Literal["setup", "delete"],
        event_index: int | None,
    ) -> tuple[s._State, ReplayOrigin]:
        index = next(
            i
            for i, row in enumerate(self.requests)
            if (row.workload, row.stage, row.event_index)
            == (self.current_workload, stage, event_index)
        )
        self.active_request = index
        if self.failed or self.pending is not None:
            raise StateOwnershipError("CPU demand is blocked or already pending")
        scope = runtime._backend
        if not isinstance(scope, StateBackend) or runtime.weights is not self.weights:
            raise StateOwnershipError("CPU demand requires its exact scope weights")
        self.check_weights(scope)
        expected = _origin(
            self.source, revision, self.admission.execution, self.admission.attestation
        )
        row = self.requests[index]
        if (
            runtime.source != self.source
            or runtime._attestation != self.attestation
            or tokens != self.source.retained_tokens(revision)
            or runtime._origin(revision, tokens) != expected
            or row.origin != expected
        ):
            raise CompatibilityError("Demand differs from its admitted complete origin")
        assert self.owner is not None
        # Validate all six origin fields and exact scope weights before lookup.
        self.owner._check_available()
        self.owner._expected(revision, expected)
        saved = self.handles.get(expected)
        self.requests[index] = replace(row, lookup="hit" if saved else "miss")
        recorder = runtime.recorder

        def post_observation() -> None:
            recorder._observe(stage + ".copy-post-observation")
            recorder._limits(s._memory(cast(s._StateBackend, scope)))

        provisional: SnapshotHandle | None = None
        if saved is None:
            state = scope.replay(tokens)
            runtime._own(state)
            scope.validate(state, retained_tokens=revision.retained_tokens)
            scope.bind_origin(state, tokens=tokens, origin=expected)
            scope.validate_origin(state, expected=expected)
            provisional = scope.save_snapshot(
                state,
                snapshots=self.owner,
                revision=revision,
                expected=expected,
                post_observation=post_observation,
            )
        else:
            handle, previous = saved
            prior = self.requests[previous]
            if (
                previous >= index
                or prior.status != "complete"
                or prior.lookup != "miss"
            ):
                raise StateOwnershipError(
                    "Hit lacks an earlier successful context miss"
                )
            self.requests[index] = replace(self.requests[index], saved_by=previous)
            state = scope.materialize_snapshot(
                handle,
                snapshots=self.owner,
                revision=revision,
                expected=expected,
                post_observation=post_observation,
            )
            runtime._own(state)
            scope.validate(state, retained_tokens=revision.retained_tokens)
            scope.validate_origin(state, expected=expected)
        self.pending = _PendingDemand(index, provisional)
        return state, expected

    def publish(self) -> None:
        pending = self.pending
        if pending is None or self.failed:
            raise StateOwnershipError("No successful provisional demand to publish")
        row = self.requests[pending.request]
        if pending.handle is not None:
            self.handles[row.origin] = pending.handle, pending.request
        self.requests[pending.request] = replace(row, status="complete")
        self.pending = None
        self.active_request = None

    def finish_requests(self, result: s._TreatmentResult) -> None:
        for index, row in enumerate(self.requests):
            if row.workload != result.id or row.status in ("complete", "failed"):
                continue
            failed = (
                result.setup_status == "failed"
                if row.stage == "setup"
                else result.events[cast(int, row.event_index)].outcome == "failed"
            )
            self.requests[index] = replace(
                row, status="failed" if failed else "skipped"
            )
        self.active_request = None
        self.pending = None

    def physical_closed(self, ledger: SnapshotLedger) -> bool:
        return (
            ledger.closed
            and ledger.live_bytes.total == ledger.partial_bytes.total == 0
            and ledger.source_leases == ledger.lent_copies == 0
            and all(
                operation.copy.live_bytes.total
                == operation.copy.partial_bytes.total
                == operation.copy.borrowed_sources
                == operation.copy.lent_copies
                == 0
                for operation in ledger.operations
            )
            and not self.weights._scopes
            and self.owner not in self.weights._snapshot_owners
            and all(
                isinstance(runtime._backend, StateBackend)
                and runtime._backend._closed
                and not runtime._backend._live
                and runtime._backend.snapshot_ledger().live_bytes.total == 0
                and all(
                    operation.copy.live_bytes.total
                    == operation.copy.partial_bytes.total
                    == operation.copy.borrowed_sources
                    == operation.copy.lent_copies
                    == 0
                    for operation in runtime._backend.snapshot_ledger().operations
                )
                for _, runtime in self.runtimes
                if runtime._backend is not None
            )
        )


def _cpu_device_limits(memory: s._Memory) -> None:
    if (
        any(
            value is not None
            for value in (
                memory.cuda_allocated_bytes,
                memory.cuda_reserved_bytes,
                memory.cuda_peak_allocated_bytes,
                memory.cuda_peak_reserved_bytes,
            )
        )
        or memory.live_graphs
        or memory.live_workspace_bytes
    ):
        raise CompatibilityError(
            "CPU observations forbid CUDA peaks, graphs and workspace"
        )


class _CpuRecorder(s._Recorder):
    def __init__(
        self, context: _CpuContext, check_boundary: Callable[[], None] | None
    ) -> None:
        super().__init__(
            context.plan, cast(s._Weights, context.weights), check_boundary
        )
        self.context = context

    def _synchronize(self) -> None:
        self.context.check_weights()

    def _device_limits(self, memory: s._Memory) -> None:
        _cpu_device_limits(memory)

    def _observe(self, stage: str) -> None:
        self.context.sample(stage)

    def _caught(self, error: BaseException, stage: str) -> None:
        self.context.caught(error, stage)

    def _begin(
        self, backend: s._StateBackend | None, stage: str
    ) -> tuple[s._Mark | None, tuple[s._Error, ...]]:
        if backend is not None:
            try:
                self.context.check_weights()
            except BaseException as error:
                self._caught(error, stage + ".accounting")
                mark, failures = s._safe_begin(None, stage, on_error=self._caught)
                return mark, (*s._errors(error, stage + ".accounting"), *failures)
        return s._safe_begin(backend, stage, on_error=self._caught)

    def _finish(
        self,
        mark: s._Mark | None,
        window: str,
        backend: s._StateBackend | None,
        *,
        partial: bool = False,
    ) -> tuple[s.RuntimeCost, tuple[s._Error, ...]]:
        if backend is not None:
            try:
                self.context.check_weights()
            except BaseException as error:
                self._caught(error, window + ".accounting")
                cost, failures = s._safe_finish(
                    mark, window, None, partial=True, on_error=self._caught
                )
                return replace(
                    cost, memory_reason="CPU capability changed; scope was not queried"
                ), (*s._errors(error, window + ".accounting"), *failures)
        return s._safe_finish(
            mark, window, backend, partial=partial, on_error=self._caught
        )

    def run(
        self, stage: str, operation: Callable[[], s._T], *, cleanup: bool = False
    ) -> s._T:
        def checked() -> s._T:
            if (
                cleanup
                and stage == "teardown.ledger"
                and self.context.weights.device != torch.device("cpu")
            ):
                raise CompatibilityError(
                    "Scope cleanup accounting requires its configured CPU device"
                )
            return operation()

        value = super().run(stage, checked, cleanup=cleanup)
        if stage in ("setup.validate", "delete.validate"):
            self.context.publish()
        return value


class _CpuRuntime(s._TreatmentRuntime):
    def _close_scope(self) -> None:
        if self._backend is None:
            return
        assert isinstance(self.recorder, _CpuRecorder)
        context = self.recorder.context
        scope = self._backend
        if not isinstance(scope, StateBackend) or scope._weights is not context.weights:
            raise StateOwnershipError("CPU cleanup requires its exact scope weights")
        if context.weights.device == torch.device("cpu"):
            super()._close_scope()
        else:
            assert context.owner is not None
            scope._cpu_snapshot_close(context.owner)


def _run_cpu_snapshot_context(
    *,
    source: SealedSource,
    workloads: tuple[tuple[str, Workload], ...],
    plan: s.StudyPlan,
    weights: FrozenModel,
    attestation: bytes,
    check_boundary: Callable[[], None] | None = None,
) -> _CpuContextResult:
    exceptions: list[_CpuException] = []

    def capture(error: BaseException, stage: str) -> None:
        exceptions.append(
            _CpuException(
                stage, error, s._errors(error, stage), s._partial_tokens(error)
            )
        )

    # These parent windows are alternatives to their nested operation windows.
    mark, timing_errors = s._safe_begin(None, "cpu-context", on_error=capture)
    context: _CpuContext | None = None
    admission: _Admission | None = None
    admitted = False
    admission_failure: BaseException | None = None
    results: list[s._TreatmentResult] = []
    scope_ledgers: list[_CpuScopeLedger] = []
    total = 0
    exact_total = True
    close_cost = s._unmeasured("cpu-context-close", "owner was not opened")
    ledger: SnapshotLedger | None = None
    closed = False
    try:
        if timing_errors:
            raise exceptions[0].original
        admission = _admit(source, workloads, plan, attestation)
        context = _CpuContext(source, plan, weights, attestation, admission, capture)
        context.open()
        admitted = True
        results = [
            s._skipped_treatment(name, workload, "blocked by CPU context failure")
            for name, workload in workloads
        ]
        for position, (name, workload) in enumerate(workloads):
            if context.failed:
                context.finish_requests(results[position])
                continue
            context.current_workload = name

            def factory(
                source: SealedSource,
                plan: s.StudyPlan,
                weights: s._Weights,
                check_boundary: Callable[[], None] | None = None,
                *,
                attestation: bytes,
            ) -> s._TreatmentRuntime:
                assert context is not None
                context.boundary()
                runtime = _CpuRuntime(
                    source,
                    plan,
                    weights,
                    check_boundary,
                    attestation=attestation,
                    _canonical_demand=context.demand,
                )
                runtime.recorder = _CpuRecorder(context, check_boundary)
                context.runtimes.append((context.current_workload, runtime))
                return runtime

            offset = total
            result, unsafe = s._run_treatment(
                name,
                FullReplay(),
                source,
                workload,
                plan,
                cast(s._Weights, weights),
                offset,
                check_boundary,
                attestation=attestation,
                _runtime_factory=factory,
            )
            results[position] = result
            context.finish_requests(result)
            context.failed |= unsafe or result.status != "complete"
            final_memory: s._Memory | None = None
            imports: SnapshotImportLedger | None = None
            attempted: int | None = None
            scope = context.runtimes[-1][1]._backend
            if isinstance(scope, StateBackend):
                try:
                    imports = scope.snapshot_ledger()
                except BaseException as error:
                    context.caught(error, "scope.final-import-ledger")
            try:
                final = context.sample("scope.final")
                observed = next(item for item in final.scopes if item.workload == name)
                final_memory, imports = observed.memory, observed.imports
                attempted = final_memory.attempted_input_tokens
                if type(attempted) is not int or attempted < 0:
                    attempted = None
                    raise StateOwnershipError("Invalid final attempted input counter")
                total += attempted
                if not final_memory.token_counts_exact:
                    exact_total = False
                    raise StateOwnershipError("Final scope input accounting is inexact")
                if not context.failed:
                    context.boundary()
            except BaseException as error:
                exact_total = False
                context.caught(error, "scope.final-accounting")
            scope_ledgers.append(
                _CpuScopeLedger(name, imports, final_memory, offset, attempted)
            )
    except BaseException as error:
        if not admitted:
            admission_failure = error
            if not exceptions or exceptions[-1].original is not error:
                capture(error, "cpu-context.admission")
        else:
            assert context is not None
            exact_total = False
            context.caught(error, "cpu-context.unexpected")
            # Protect scope cleanup before context close even if the loop itself failed.
            for _, runtime in context.runtimes:
                if not runtime._closed:
                    try:
                        runtime.close()
                    except BaseException as cleanup:
                        context.caught(cleanup, "scope.emergency-close")
                        backend = runtime._backend
                        if backend is not None:
                            try:
                                runtime._close_scope()
                            except BaseException as secondary:
                                context.caught(
                                    secondary, "scope.emergency-backend-close"
                                )
            for result in results:
                if result.status == "skipped":
                    context.finish_requests(result)
    finally:
        if context is not None and context.owner is not None:
            close_mark, _ = s._safe_begin(
                None, "cpu-context-close", on_error=context.caught
            )
            try:
                context.owner.close()
            except BaseException as error:
                context.caught(error, "cpu-context.close")
            observed_close = False
            try:
                context.sample("cpu-context.closed")
                observed_close = True
            except BaseException as error:
                context.caught(error, "cpu-context.final-observation")
            # A failed simultaneous observation must not discard copy history.
            try:
                ledger = context.owner.ledger()
                closed = observed_close and context.physical_closed(ledger)
                if not closed:
                    raise StateOwnershipError(
                        "CPU context physical closure is unverified"
                    )
            except BaseException as error:
                context.caught(error, "cpu-context.final-ledger")
            close_cost, _ = s._safe_finish(
                close_mark,
                "cpu-context-close",
                None,
                partial=context.failed,
                on_error=context.caught,
            )
        cost, _ = s._safe_finish(
            mark,
            "cpu-context",
            None,
            partial=bool(exceptions) or bool(context and context.failed),
            on_error=capture,
        )
    if admission_failure is not None:
        raise _CpuAdmissionError(
            admission_failure, cost, close_cost, tuple(exceptions)
        ) from admission_failure
    assert context is not None and admission is not None
    errors = [error for item in exceptions for error in item.errors]
    for result in results:
        for diagnostic in (result.primary_error, *result.cleanup_errors):
            if diagnostic is not None and diagnostic not in errors:
                errors.append(diagnostic)
    return _CpuContextResult(
        _MECHANISM,
        admission.identity,
        False,
        source.id,
        admission.execution,
        admission.attestation,
        admission.workloads,
        admission.manifests,
        tuple(results),
        tuple(context.requests),
        ledger,
        tuple(scope_ledgers),
        tuple(context.observations),
        max((item.total_owned_bytes for item in context.observations), default=None),
        tuple(context.handles),
        closed,
        "failed" if errors or context.failed or not closed else "complete",
        errors[0] if errors else None,
        tuple(errors[1:]),
        tuple(exceptions),
        cost,
        close_cost,
        total if exact_total else None,
        total,
    )
