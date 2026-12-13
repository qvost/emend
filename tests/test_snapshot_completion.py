"""Bound CPU completion and source custody. No device or model execution."""

from __future__ import annotations

import test_cpu_snapshot_runtime as rt  # isort: skip

import gc
import hashlib
import weakref
from collections.abc import Callable, Iterator
from dataclasses import dataclass, fields, replace
from typing import Literal

import pytest
import torch
from torch import Tensor

from emend import _snapshot_tensors as copies
from emend._replay_origin import ReplayOrigin, token_digest
from emend._snapshot_tensors import (
    READOUT_BYTES,
    STATE_BYTES,
    ByteCounts,
    CopyOwner,
    CopyOwnershipError,
    CopyState,
    SourceView,
    _validate,
)
from emend.backend import (
    CompatibilityError,
    SnapshotHandle,
    SnapshotOperationLedger,
    SnapshotOwner,
    StateBackend,
    StateHandle,
    StateOwnershipError,
    _Allocation,
    _operation_storage,
    _snapshot_leaves,
    _SnapshotOperation,
)
from emend.context import SealedSource

storage_only = rt.storage_only
source = rt.source
_PAYLOAD = ByteCounts(STATE_BYTES, READOUT_BYTES)


def _view(scope: StateBackend, state: StateHandle) -> SourceView:
    allocation = scope._get(state)
    assert allocation.cache is not None and allocation.logits is not None
    return SourceView(allocation.cache, allocation.logits, state.cursor)


def _bits(view: SourceView) -> tuple[str, ...]:
    return tuple(
        hashlib.sha256(tensor.view(torch.uint8).numpy().tobytes()).hexdigest()
        for tensor in _validate(view)
    )


def _counts(scope: StateBackend) -> tuple[int, ...]:
    return (
        scope._input_tokens,
        scope._attempted_input_tokens,
        scope._emitted_tokens,
        scope._preparation_attempted,
        scope._preparation_completed,
        scope._preparation_ns,
        scope._preparation_reset_ns,
    )


@dataclass
class _Case:
    weights: rt.StorageWeights
    scope: StateBackend
    state: StateHandle
    owner: SnapshotOwner
    source: SealedSource
    origin: ReplayOrigin

    def save(self, observe: Callable[[], None] = lambda: None) -> SnapshotHandle:
        return self.scope.save_snapshot(
            self.state,
            snapshots=self.owner,
            revision=self.source.base,
            expected=self.origin,
            post_observation=observe,
        )

    def load(
        self,
        scope: StateBackend,
        saved: SnapshotHandle,
        observe: Callable[[], None] = lambda: None,
    ) -> StateHandle:
        return scope.materialize_snapshot(
            saved,
            snapshots=self.owner,
            revision=self.source.base,
            expected=self.origin,
            post_observation=observe,
        )


@pytest.fixture
def case(source: SealedSource) -> Iterator[_Case]:
    tokens = source.retained_tokens(source.base)
    origin = ReplayOrigin(
        source.id, source.base.id, len(tokens), token_digest(tokens), "c" * 64, "d" * 64
    )
    weights = rt.StorageWeights()
    owner = weights._cpu_snapshot_owner(source, base_origin=origin)
    scope = weights.scope()
    state = scope.replay(tokens)
    scope.bind_origin(state, tokens=tokens, origin=origin)
    try:
        yield _Case(weights, scope, state, owner, source, origin)
    finally:
        # Faults use monkeypatch.context so the real safety path is restored here.
        owner.close()
        for item in tuple(weights._scopes):
            assert item._graph is None
            item.close()
        assert owner._closed and not weights._snapshot_owners and not weights._scopes
        assert owner.ledger().source_leases == owner.ledger().lent_copies == 0
        weights.close()


def test_full_payload_order_two_imports_fork_and_binding_retirement(
    case: _Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[tuple[str, str]] = []
    complete = _SnapshotOperation._complete_phase

    def completing(operation: _SnapshotOperation, phase: str) -> None:
        assert phase in operation._unresolved
        assert operation._binding is not None
        if operation.kind == "import":
            outer = operation._binding.outer
            assert outer is not None and outer.active and outer.record.borrowers >= 1
        events.append((operation.kind, phase))
        complete(operation, phase)

    monkeypatch.setattr(_SnapshotOperation, "_complete_phase", completing)
    original = _view(case.scope, case.state)
    frozen = _bits(original)
    counts = _counts(case.scope), case.weights.forward_calls
    saved = case.save()
    saved_op = case.owner._get(saved)
    assert saved_op._binding is not None and saved_op.ready is not None
    payload = saved_op.copier._get(saved_op.ready).payload
    assert payload is not None
    targets = [case.weights.scope(), case.weights.scope()]
    imported = [case.load(scope, saved) for scope in targets]
    fork = targets[0].fork(imported[0])
    views = [
        original,
        payload,
        *(_view(scope, state) for scope, state in zip(targets, imported, strict=True)),
        _view(targets[0], fork),
    ]
    pointers: set[int] = set()
    containers: set[int] = set()
    for view in views:
        values = _validate(view)
        assert len(values) == 97
        assert sum(t.dtype == torch.float32 for t in values) == 24
        assert sum(t.dtype == torch.bfloat16 for t in values) == 73
        assert _bits(view) == frozen
        assert [
            view.cursor,
            view.cache._seen_tokens,
            *(layer._seen_tokens for layer in view.cache.layers),
        ] == [case.origin.cursor] * 26
        assert all(bool(torch.signbit(t.flatten()[0])) for t in values)
        current = {t.untyped_storage().data_ptr() for t in values}
        assert len(current) == 97 and pointers.isdisjoint(current)
        pointers.update(current)
        current_containers = {
            id(view.cache),
            id(view.cache.layers),
            *(
                id(item)
                for layer in view.cache.layers
                for item in (layer, layer.state, layer.state["conv_state"])
            ),
        }
        assert containers.isdisjoint(current_containers)
        containers.update(current_containers)
    for scope, state in zip(targets, imported, strict=True):
        scope.validate_origin(state, expected=case.origin)
        operation = scope._snapshot_operations[-1]
        assert operation.status == "moved" and operation._binding is None
        assert operation.transferred_bytes == _PAYLOAD and _counts(scope) == (0,) * 7
    assert events == [
        ("save", phase)
        for phase in (
            "producer",
            "source-value",
            "stage-source",
            "copy-validation",
            "observation",
            "final-save",
        )
    ] + [
        ("import", phase)
        for _ in range(2)
        for phase in (
            "stage-source",
            "copy-validation",
            "observation",
            "move-values",
            "handoff-copier",
            "handoff-allocation",
            "final-import",
        )
    ]
    assert (_counts(case.scope), case.weights.forward_calls) == counts
    assert [item.name for item in fields(SnapshotOperationLedger)] == [
        "serial",
        "kind",
        "origin",
        "status",
        "copy",
        "transferred_bytes",
        "windows_ns",
        "errors",
    ]
    assert all(
        name
        in {
            "save",
            "import",
            "stage",
            "validation",
            "post-observation",
            "transfer",
            "release",
        }
        for op in case.owner._operations
        for name, _ in op.windows_ns
    )
    case.owner.close()
    assert saved_op._binding is None
    targets[0]._advance_scratch(targets[0]._get(fork), (10,))
    targets[1].validate_origin(imported[1], expected=case.origin)


@pytest.mark.parametrize("phase", ["producer", "source-value"])
def test_zero_record_completion_failure_retains_source_and_never_retries_values(
    case: _Case, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    primary, cleanup = RuntimeError("phase uncertain"), RuntimeError("safety uncertain")
    calls: list[str] = []
    validations = 0
    validate = case.scope.validate
    completing = _SnapshotOperation._complete_phase
    unavailable = True

    def validation(state: StateHandle, *, retained_tokens: int) -> None:
        nonlocal validations
        validations += 1
        validate(state, retained_tokens=retained_tokens)

    def complete(operation: _SnapshotOperation, name: str) -> None:
        if name == phase:
            calls.append(name)
            if unavailable:
                raise primary if len(calls) == 1 else cleanup
        completing(operation, name)

    with monkeypatch.context() as patch:
        patch.setattr(_SnapshotOperation, "_complete_phase", complete)
        patch.setattr(case.scope, "validate", validation)
        with pytest.raises(BaseExceptionGroup) as caught:
            case.save()
        assert tuple(_snapshot_leaves(caught.value)) == (primary, cleanup)
        operation = case.owner._operations[-1]
        assert operation._unresolved == [phase] and operation.status == "failed"
        assert operation._binding is not None and operation.handle is None
        assert operation.copier.ledger().allocation_attempts == 0
        assert operation.copier.ledger().live_records == 0
        assert case.owner.ledger().source_leases == 1
        actions: tuple[Callable[[], None], ...] = (
            lambda: case.scope.release(case.state),
            case.scope.close,
            case.owner.close,
            case.weights.close,
        )
        for action in actions:
            with pytest.raises((StateOwnershipError, BaseExceptionGroup, RuntimeError)):
                action()
        assert not case.scope._closed and not case.owner._closed
        assert (
            case.scope in case.weights._scopes
            and case.owner in case.weights._snapshot_owners
        )
        observed = validations
        unavailable = False
        case.owner.close()
        assert validations == observed == int(phase == "source-value")
        assert not operation._unresolved and operation._binding is None
        assert operation.status == "failed" and operation.handle is None
        assert case.owner.ledger().source_leases == 0
        completed = len(calls)
        case.owner.close()
        assert len(calls) == completed
        with pytest.raises(StateOwnershipError):
            case.scope.replay((1,))


def test_value_exception_is_an_obligation_and_structural_rejection_is_inert(
    case: _Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(CompatibilityError):
        case.scope.save_snapshot(
            case.state,
            snapshots=case.owner,
            revision=case.source.base,
            expected=replace(case.origin, tokens_sha256="f" * 64),
            post_observation=lambda: None,
        )
    assert not case.owner._operations
    primary, safety = (
        ValueError("finite read failed"),
        RuntimeError("value read uncertain"),
    )
    attempts = 0
    complete = _SnapshotOperation._complete_phase

    def validate(state: StateHandle, *, retained_tokens: int) -> None:
        nonlocal attempts
        attempts += 1
        raise primary

    def uncertain(operation: _SnapshotOperation, phase: str) -> None:
        if phase == "source-value":
            raise safety
        complete(operation, phase)

    with monkeypatch.context() as patch:
        patch.setattr(case.scope, "validate", validate)
        patch.setattr(_SnapshotOperation, "_complete_phase", uncertain)
        with pytest.raises(BaseExceptionGroup) as caught:
            case.save()
        assert tuple(_snapshot_leaves(caught.value)) == (primary, safety)
        operation = case.owner._operations[-1]
        assert operation._unresolved == ["source-value"]
        assert case.owner.ledger().source_leases == 1
        assert operation.copier.ledger().allocation_attempts == 0
    case.owner.close()
    assert attempts == 1 and operation.status == "failed"


def test_partial_copy_confirms_returned_slots_once_with_original_hook(
    case: _Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    copy = CopyOwner._copy
    primary, safety = RuntimeError("partial copy"), RuntimeError("copy safety")
    calls = confirmations = releases = 0
    unavailable = True

    def completion() -> None:
        nonlocal confirmations
        confirmations += 1
        if unavailable:
            raise safety

    def copying(copier: CopyOwner, destination: Tensor, value: Tensor) -> None:
        nonlocal calls
        calls += 1
        copier._completion = completion
        if calls == 3:
            raise primary
        copy(copier, destination, value)

    def release(copier: CopyOwner, tensor: Tensor) -> None:
        nonlocal releases
        releases += 1

    with monkeypatch.context() as patch:
        patch.setattr(CopyOwner, "_copy", copying)
        patch.setattr(CopyOwner, "_release_tensor", release)
        with pytest.raises(BaseExceptionGroup) as caught:
            case.save()
        assert tuple(_snapshot_leaves(caught.value)) == (primary, safety)
        operation = case.owner._operations[-1]
        ledger = operation.copier.ledger()
        assert (
            ledger.allocated_bytes
            == ledger.copy_attempted_bytes
            == ByteCounts(1048576 + 16384, 0)
        )
        assert ledger.copy_unknown_bytes == ledger.copy_attempted_bytes
        assert ledger.copy_confirmed_bytes.total == 0 and releases == 0
        unavailable = False
        case.owner.close()
        final = operation.copier.ledger()
        assert final.copy_confirmed_bytes == ByteCounts(1048576 + 8192, 0)
        assert final.copy_unknown_bytes == ByteCounts(8192, 0)
        assert final.live_bytes.total == 0 and releases == 3 and confirmations == 2
        case.owner.close()
        assert releases == 3 and confirmations == 2 and calls == 3


@pytest.mark.parametrize("kind", ["save", "import"])
@pytest.mark.parametrize("phase", ["stage-source", "copy-validation"])
def test_validation_completion_is_separate_from_confirmed_copy_bytes(
    case: _Case, monkeypatch: pytest.MonkeyPatch, kind: str, phase: str
) -> None:
    saved = case.save() if kind == "import" else None
    target = case.weights.scope() if saved is not None else case.scope
    complete = _SnapshotOperation._complete_phase
    validate = copies._validate
    primary, safety = (
        RuntimeError("validation completion"),
        RuntimeError("validation safety"),
    )
    unavailable = True
    completions = reads = observations = 0

    def completing(operation: _SnapshotOperation, name: str) -> None:
        nonlocal completions
        if name == phase:
            completions += 1
            if unavailable:
                raise primary if completions == 1 else safety
        complete(operation, name)

    def validating(view: SourceView) -> tuple[Tensor, ...]:
        nonlocal reads
        reads += 1
        return validate(view)

    def observe() -> None:
        nonlocal observations
        observations += 1

    with monkeypatch.context() as patch:
        patch.setattr(_SnapshotOperation, "_complete_phase", completing)
        patch.setattr(copies, "_validate", validating)
        with pytest.raises(BaseExceptionGroup):
            case.save(observe) if saved is None else case.load(target, saved, observe)
        operation = case.owner._operations[-1]
        record = next(iter(operation.copier._records.values()))
        assert record.receipt is None and record.ready is None
        assert operation.handle is None
        assert record.source is not None and record.state is CopyState.FAILED_UNCERTAIN
        assert operation._unresolved == [phase]
        ledger = operation.copier.ledger()
        assert ledger.copy_confirmed_bytes == (
            _PAYLOAD if phase == "copy-validation" else ByteCounts(0, 0)
        )
        assert ledger.copy_unknown_bytes.total == 0
        assert ledger.allocation_attempts == (97 if phase == "copy-validation" else 0)
        assert case.owner.ledger().lent_copies == (2 if kind == "import" else 0)
        assert observations == 0
        before = reads
        unavailable = False
        case.owner.close()
        assert reads == before and not operation._unresolved
        assert operation.status == "failed" and operation._binding is None
        assert (
            operation.copier.ledger().copy_confirmed_bytes
            == ledger.copy_confirmed_bytes
        )
        assert case.owner.ledger().lent_copies == 0


@pytest.mark.parametrize(
    "boundary", ["observation", "origin", "copier", "allocation", "post-move"]
)
def test_outer_borrow_survives_every_failure_boundary_until_safe_disposal(
    case: _Case, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    saved = case.save()
    target = case.weights.scope()
    primary, safety = (
        RuntimeError("boundary failure"),
        RuntimeError("boundary uncertain"),
    )
    completing = _SnapshotOperation._complete_phase
    check = target._check_snapshot_handoff
    validate = target.validate
    visits: list[str] = []
    blocked = False
    observations = 0

    def completing_phase(operation: _SnapshotOperation, phase: str) -> None:
        if blocked:
            raise safety
        completing(operation, phase)

    def fail() -> None:
        nonlocal blocked
        blocked = True
        raise primary

    def observe() -> None:
        nonlocal observations
        observations += 1
        operation = case.owner._operations[-1]
        assert case.owner.ledger().lent_copies == 1
        assert operation.copier.ledger().borrowed_sources == 0
        if boundary == "observation":
            fail()
        elif boundary == "origin":
            case.owner._operations[0].origin = replace(
                case.origin, tokens_sha256="f" * 64
            )

    def checking(
        allocation: _Allocation, *, custody: Literal["copier", "allocation"]
    ) -> None:
        visits.append(custody)
        assert case.owner.ledger().lent_copies == 1
        check(allocation, custody=custody)
        if custody == boundary:
            fail()

    def validating(state: StateHandle, *, retained_tokens: int) -> None:
        validate(state, retained_tokens=retained_tokens)
        if boundary == "post-move":
            fail()

    with monkeypatch.context() as patch:
        patch.setattr(_SnapshotOperation, "_complete_phase", completing_phase)
        patch.setattr(target, "_check_snapshot_handoff", checking)
        patch.setattr(target, "validate", validating)
        if boundary == "origin":
            # The final origin exception has no tensor work. Retain its actual
            # allocation using disposal uncertainty to inspect the outer borrow.
            def dispose(allocation: _Allocation) -> None:
                raise safety

            patch.setattr(target, "_dispose", dispose)
        with pytest.raises((BaseExceptionGroup, CompatibilityError)):
            case.load(target, saved, observe)
        operation = case.owner._operations[-1]
        binding = operation._binding
        assert operation.status == "failed" and binding is not None
        assert binding.outer is not None and binding.outer.active
        assert case.owner.ledger().lent_copies == 1 and observations == 1
        assert operation.allocation is binding.allocation
        if boundary in ("allocation", "post-move"):
            assert not operation.copier._records and not operation.copier._issued
            assert operation.transferred_bytes == _PAYLOAD
            assert operation.allocation.handoff is not None
            assert operation.allocation.handoff.custody == "allocation"
        else:
            assert operation.transferred_bytes.total == 0
        with pytest.raises((CopyOwnershipError, StateOwnershipError)):
            case.owner.release(saved)
        blocked = False
    case.owner._operations[0].origin = case.origin
    target._cleanup_snapshot_operation(operation)
    assert operation._binding is None and operation.allocation is None
    assert case.owner.ledger().lent_copies == 0 and not target._live
    ledger = operation.copier.ledger()
    target._cleanup_snapshot_operation(operation)
    assert operation.copier.ledger() == ledger and observations == 1


@pytest.mark.parametrize("index", [0, 1, 96])
@pytest.mark.parametrize("boundary", ["observation", "copier", "allocation"])
def test_final_raw_bits_reject_observation_and_handoff_mutation(
    case: _Case, monkeypatch: pytest.MonkeyPatch, index: int, boundary: str
) -> None:
    saved = case.save()
    source_op = case.owner._get(saved)
    assert source_op.ready is not None
    source_payload = source_op.copier._get(source_op.ready).payload
    assert source_payload is not None
    frozen = _bits(source_payload)
    target = case.weights.scope()
    check = target._check_snapshot_handoff
    visits: list[str] = []

    def mutate(payload: SourceView) -> None:
        # Signed zero differs in raw bits while numeric equality remains true.
        _validate(payload)[index].flatten()[0] = 0.0

    def observe() -> None:
        if boundary == "observation":
            record = next(iter(case.owner._operations[-1].copier._records.values()))
            assert record.payload is not None
            mutate(record.payload)

    def checking(
        allocation: _Allocation, *, custody: Literal["copier", "allocation"]
    ) -> None:
        visits.append(custody)
        assert allocation.handoff is not None
        if custody == boundary:
            mutate(allocation.handoff.payload)
        check(allocation, custody=custody)

    with monkeypatch.context() as patch:
        patch.setattr(target, "_check_snapshot_handoff", checking)
        with pytest.raises(CompatibilityError, match="Imported bytes"):
            case.load(target, saved, observe)
    operation = case.owner._operations[-1]
    assert operation.status == "failed" and operation.allocation is None
    assert operation.transferred_bytes == (
        _PAYLOAD if boundary == "allocation" else ByteCounts(0, 0)
    )
    assert visits == (
        ["copier", "allocation"] if boundary == "allocation" else ["copier"]
    )
    assert _bits(source_payload) == frozen and case.owner.ledger().lent_copies == 0


@pytest.mark.parametrize(
    "mutation",
    [
        "device",
        "model",
        "weights",
        "scope",
        "context",
        "copier",
        "pointer",
        "scope-registry",
        "context-registry",
    ],
)
def test_admitted_identity_rejects_mutation_and_cleanup_reaches_captured_owners(
    case: _Case, monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    saved = case.save()
    target = case.weights.scope()
    foreign = case.weights.scope()
    original_model = case.weights._model
    captured: list[_SnapshotOperation] = []
    copier: list[CopyOwner] = []

    def observe() -> None:
        operation = case.owner._operations[-1]
        captured.append(operation)
        copier.append(operation.copier)
        assert operation._binding is not None
        if mutation == "device":
            case.weights.device = torch.device("cuda:0")
        elif mutation == "model":
            case.weights._model = torch.nn.Linear(1, 1).eval().requires_grad_(False)
        elif mutation == "weights":
            target._weights = rt.StorageWeights()
        elif mutation == "scope":
            operation.scope = foreign
        elif mutation == "context":
            operation.snapshots = None
        elif mutation == "copier":
            operation.copier = CopyOwner()
        elif mutation == "pointer":
            operation.copier._runtime_operation = replace(operation)
        elif mutation == "scope-registry":
            target._snapshot_operations[-1] = replace(operation)
        else:
            case.owner._operations[-1] = replace(operation)

    try:
        with pytest.raises((StateOwnershipError, CompatibilityError)):
            case.load(target, saved, observe)
        operation = captured[0]
        assert operation.status == "failed" and operation._binding is None
        assert operation.allocation is None and not target._live
        assert copier[0].ledger().live_bytes.total == 0
        assert case.owner.ledger().lent_copies == 0
        assert target._snapshot_failed and case.owner._failed
    finally:
        target._weights = case.weights
        case.weights._model = original_model
        case.weights.device = torch.device("cpu")
        if captured:
            target._snapshot_operations[-1] = captured[0]
            case.owner._operations[-1] = captured[0]


def test_old_model_save_cannot_be_imported_and_ready_save_outlives_scope(
    case: _Case,
) -> None:
    saved = case.save()
    case.scope.close()
    target = case.weights.scope()
    original = case.weights._model
    case.weights._model = torch.nn.Linear(1, 1).eval().requires_grad_(False)
    try:
        with pytest.raises(StateOwnershipError, match="registration differs"):
            case.load(target, saved)
        assert not target._live and not target._snapshot_operations
    finally:
        case.weights._model = original
    imported = case.load(target, saved)
    target.validate_origin(imported, expected=case.origin)
    case.owner.close()
    target.validate(imported, retained_tokens=case.origin.cursor)


@pytest.mark.parametrize("mutation", ["device", "weights"])
@pytest.mark.parametrize("context_first", [False, True])
def test_retired_binding_keeps_cpu_cleanup_and_original_scope_registration(
    case: _Case, mutation: str, context_first: bool
) -> None:
    saved = case.save()
    target = case.weights.scope()
    replacement = rt.StorageWeights() if mutation == "weights" else None

    def observe() -> None:
        if replacement is None:
            case.weights.device = torch.device("cuda:0")
        else:
            target._weights = replacement

    try:
        with pytest.raises((StateOwnershipError, CompatibilityError)):
            case.load(target, saved, observe)
        operation = target._snapshot_operations[-1]
        assert operation._binding is None and operation.status == "failed"
        assert not target._live and target in case.weights._scopes
        before = target.ledger()
        assert before.cuda_allocated_bytes is None
        if context_first:
            case.owner.close()
        target.close()
        target.close()
        assert target._closed and target not in case.weights._scopes
        assert target._snapshot_cpu_weights is None
        assert target.ledger().cuda_allocated_bytes is None
        assert target.ledger().cuda_reserved_bytes is None
        if not context_first:
            case.owner.close()
    finally:
        case.weights.device = torch.device("cpu")
        target._weights = case.weights
        if replacement is not None:
            replacement.close()


def test_changed_context_weights_cleanup_retires_original_registration(
    case: _Case,
) -> None:
    saved = case.save()
    target = case.weights.scope()
    replacement = rt.StorageWeights()

    def observe() -> None:
        case.owner._weights = replacement

    try:
        with pytest.raises(StateOwnershipError, match="registration differs"):
            case.load(target, saved, observe)
        assert target._snapshot_operations[-1]._binding is None
        case.owner.close()
        assert case.owner._closed and not case.weights._snapshot_owners
        assert case.owner._registered_weights is None
        target.close()
        assert target not in case.weights._scopes
    finally:
        case.owner._weights = case.weights
        replacement.close()


def test_captured_allocation_cleanup_preserves_replacement_registry_owner(
    case: _Case,
) -> None:
    saved = case.save()
    target = case.weights.scope()
    retained: list[_Allocation] = []
    tensor = torch.ones(1)

    def observe() -> None:
        operation = target._snapshot_operations[-1]
        allocation = operation.allocation
        assert allocation is not None
        replacement = _Allocation(allocation.handle, partial=[tensor])
        target._live[allocation.handle._serial] = replacement
        retained.extend((allocation, replacement))

    with pytest.raises(StateOwnershipError, match="destination registration"):
        case.load(target, saved, observe)
    original, replacement = retained
    operation = target._snapshot_operations[-1]
    assert operation._binding is None and operation.allocation is None
    assert original.cache is None and original.logits is None
    assert target._live[replacement.handle._serial] is replacement
    assert replacement.partial == [tensor]
    assert replacement.handle._serial not in target._released
    assert target.ledger().live_state_bytes == tensor.untyped_storage().nbytes()
    target.release(replacement.handle)
    assert not replacement.partial and not target._live
    target.close()


def test_captured_source_lease_is_counted_after_mutable_reference_changes(
    case: _Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    complete = _SnapshotOperation._complete_phase
    uncertain = False

    def observe() -> None:
        nonlocal uncertain
        operation = case.owner._operations[-1]
        operation.source_lease = None
        uncertain = True

    def completing(operation: _SnapshotOperation, phase: str) -> None:
        if uncertain:
            raise RuntimeError("Retain captured source lease")
        complete(operation, phase)

    with monkeypatch.context() as patch:
        patch.setattr(_SnapshotOperation, "_complete_phase", completing)
        with pytest.raises(BaseExceptionGroup):
            case.save(observe)
        operation = case.owner._operations[-1]
        assert operation.source_lease is None and operation._binding is not None
        assert operation._binding.source_lease is not None
        assert operation._binding.source_lease.active
        assert case.owner.ledger().source_leases == 1
        with pytest.raises(StateOwnershipError):
            case.scope.release(case.state)
    case.owner.close()
    assert case.owner.ledger().source_leases == 0 and operation._binding is None


@pytest.mark.parametrize("boundary", ["copier", "allocation"])
def test_unknown_handoff_custody_retains_every_owner_until_corrected(
    case: _Case, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    saved = case.save()
    target = case.weights.scope()
    check = target._check_snapshot_handoff
    releases = 0
    release = CopyOwner._release_tensor

    def checking(
        allocation: _Allocation, *, custody: Literal["copier", "allocation"]
    ) -> None:
        check(allocation, custody=custody)
        if custody == boundary:
            assert allocation.handoff is not None
            object.__setattr__(allocation.handoff, "custody", "unknown")
            raise RuntimeError("Corrupted handoff custody")

    def releasing(copier: CopyOwner, tensor: Tensor) -> None:
        nonlocal releases
        releases += 1
        release(copier, tensor)

    with monkeypatch.context() as patch:
        patch.setattr(target, "_check_snapshot_handoff", checking)
        patch.setattr(CopyOwner, "_release_tensor", releasing)
        with pytest.raises(BaseExceptionGroup) as caught:
            case.load(target, saved)
        assert [str(error) for error in _snapshot_leaves(caught.value)] == [
            "Corrupted handoff custody",
            "Unknown snapshot transfer custody",
        ]
        operation = target._snapshot_operations[-1]
        allocation = operation.allocation
        assert allocation is not None and allocation.handoff is not None
        assert operation._binding is not None and operation._binding.outer is not None
        assert operation._binding.outer.active and case.owner.ledger().lent_copies == 1
        assert allocation.cache is not None and allocation.logits is not None
        assert operation.copier.ledger().live_bytes == (
            _PAYLOAD if boundary == "copier" else ByteCounts(0, 0)
        )
        assert operation.transferred_bytes == (
            ByteCounts(0, 0) if boundary == "copier" else _PAYLOAD
        )
        with pytest.raises(StateOwnershipError, match="Unknown snapshot transfer"):
            target._cleanup_snapshot_operation(operation)
        if boundary == "copier":
            record = next(iter(operation.copier._records.values()))
            assert record.pending is not None
            with pytest.raises(StateOwnershipError, match="Unknown snapshot transfer"):
                operation.copier.release(record.pending)
        assert releases == 0 and operation.allocation is allocation
        object.__setattr__(allocation.handoff, "custody", boundary)
        target._cleanup_snapshot_operation(operation)
        assert releases == (97 if boundary == "copier" else 0)
        assert operation._binding is None and operation.allocation is None
        assert not target._live and case.owner.ledger().lent_copies == 0
        target._cleanup_snapshot_operation(operation)
        assert releases == (97 if boundary == "copier" else 0)


@pytest.mark.parametrize("kind", ["save", "import"])
@pytest.mark.parametrize("replace_live", [False, True])
def test_captured_allocation_remains_visible_and_charged_without_live_registry(
    case: _Case, monkeypatch: pytest.MonkeyPatch, kind: str, replace_live: bool
) -> None:
    saved = case.save() if kind == "import" else None
    target = case.weights.scope() if saved is not None else case.scope
    other = case.weights.scope()
    complete = _SnapshotOperation._complete_phase
    check = target._check_snapshot_handoff
    uncertain = False
    retained: list[_Allocation] = []

    def detach() -> None:
        nonlocal uncertain
        operation = case.owner._operations[-1]
        assert operation._binding is not None
        allocation = operation._binding.allocation
        retained.append(allocation)
        if replace_live:
            replacement = _Allocation(allocation.handle, partial=[torch.ones(1)])
            target._live[allocation.handle._serial] = replacement
        else:
            del target._live[allocation.handle._serial]
        if kind == "import":
            operation.allocation = None
        uncertain = True

    def checking(
        allocation: _Allocation, *, custody: Literal["copier", "allocation"]
    ) -> None:
        check(allocation, custody=custody)
        if custody == "allocation":
            detach()

    def completing(operation: _SnapshotOperation, phase: str) -> None:
        if uncertain:
            raise RuntimeError("Captured allocation remains uncertain")
        complete(operation, phase)

    with monkeypatch.context() as patch:
        patch.setattr(_SnapshotOperation, "_complete_phase", completing)
        if saved is not None:
            patch.setattr(target, "_check_snapshot_handoff", checking)
        with pytest.raises(BaseExceptionGroup):
            case.save(detach) if saved is None else case.load(target, saved)
        allocation = retained[0]
        operation = case.owner._operations[-1]
        assert allocation.cache is not None and allocation.logits is not None
        original = _bits(
            SourceView(allocation.cache, allocation.logits, allocation.handle.cursor)
        )
        assert len(original) == 97 and operation._binding is not None
        assert any(
            tensor is allocation.logits for tensor in _operation_storage(operation)
        )
        with pytest.raises(StateOwnershipError, match="unrelated live owner"):
            other._check_storage_disjoint((allocation.logits,))
        assert target.ledger().live_state_bytes == STATE_BYTES + (
            4 if replace_live else 0
        )
        assert target.ledger().live_readout_bytes == READOUT_BYTES
        if saved is not None:
            assert not operation.copier._records
            assert target.snapshot_ledger().live_bytes == _PAYLOAD
            assert case.owner.ledger().lent_copies == 1
        else:
            assert case.owner.ledger().source_leases == 1
        with pytest.raises((RuntimeError, BaseExceptionGroup)):
            target._cleanup_snapshot_operation(operation)
        assert (
            _bits(
                SourceView(
                    allocation.cache, allocation.logits, allocation.handle.cursor
                )
            )
            == original
        )
        uncertain = False
    target._cleanup_snapshot_operation(operation)
    assert operation._binding is None and operation.allocation is None
    assert allocation.cache is None and allocation.logits is None
    assert case.owner.ledger().source_leases == case.owner.ledger().lent_copies == 0
    if replace_live:
        replacement = target._live[allocation.handle._serial]
        assert replacement is not allocation and replacement.partial
        target.release(replacement.handle)
    assert not target._live
    target.close()


@pytest.mark.parametrize("retain", ["copier", "outer-payload", "outer-record"])
@pytest.mark.parametrize("index", [0, 96])
def test_captured_storage_enumeration_survives_mutable_owner_changes(
    case: _Case, monkeypatch: pytest.MonkeyPatch, retain: str, index: int
) -> None:
    saved = case.save()
    saved_op = case.owner._get(saved)
    assert saved_op.ready is not None
    saved_record = saved_op.copier._get(saved_op.ready)
    assert saved_record.payload is not None
    saved_payload = saved_record.payload
    target = case.weights.scope()
    occupied: list[bool] = []

    def observe() -> None:
        operation = case.owner._operations[-1]
        binding = operation._binding
        assert binding is not None and binding.outer is not None
        assert operation.copier.ledger().borrowed_sources == 0
        destination = next(iter(operation.copier._records.values())).payload
        assert destination is not None
        victim = _validate(destination if retain == "copier" else saved_payload)[index]
        operation.copier = CopyOwner()
        saved_op.copier = CopyOwner()
        case.owner._revisions.clear()
        case.owner._operations[0] = replace(saved_op)
        if retain == "outer-record":
            binding.outer.record.payload = None
        try:
            assert any(tensor is victim for tensor in _operation_storage(operation))
            with pytest.raises(StateOwnershipError, match="unrelated live owner"):
                target._check_storage_disjoint(
                    (victim,), operation=operation if retain != "copier" else None
                )
            occupied.append(True)
        finally:
            saved_record.payload = saved_payload
        raise RuntimeError("end retained storage inspection")

    original_copier = saved_op.copier
    try:
        with pytest.raises(RuntimeError, match="end retained"):
            case.load(target, saved, observe)
        assert occupied == [True]
        operation = case.owner._operations[-1]
        assert operation._owned_copier().ledger().live_bytes.total == 0
        assert operation._binding is None
    finally:
        case.owner._operations[0] = saved_op
        case.owner._revisions[case.origin.revision_id] = saved_op
        saved_op.copier = original_copier


def test_inert_registration_is_visible_without_runtime_admission(case: _Case) -> None:
    copier = CopyOwner()
    pending = copier.stage(_view(case.scope, case.state))
    operation = case.owner._register("import", case.origin)
    operation.scope, operation.copier = case.scope, copier
    copier._runtime_operation = operation
    case.scope._snapshot_operations.append(operation)
    record = copier._get(pending)
    assert record.payload is not None
    victim = record.payload.logits
    assert not operation._admitted and operation._binding is None
    with pytest.raises(StateOwnershipError, match="unrelated live owner"):
        case.scope._check_storage_disjoint((victim,))
    with pytest.raises(StateOwnershipError):
        operation._check_work(copier)
    copier.close()


def test_retired_history_does_not_keep_replaced_model_alive(case: _Case) -> None:
    saved = case.save()
    target = case.weights.scope()
    imported = case.load(target, saved)
    model = case.weights._model
    assert model is not None
    reference = weakref.ref(model)
    saved_op = case.owner._get(saved)
    import_op = target._snapshot_operations[-1]
    assert import_op._binding is None and saved_op._binding is not None
    case.owner.release(saved)
    assert saved_op._binding is None
    case.owner.close()
    target.validate_origin(imported, expected=case.origin)
    case.scope.close()
    target.close()
    case.weights.close()
    del model
    gc.collect()
    assert reference() is None


def test_nested_repeated_completion_errors_keep_occurrences_and_failure_latches(
    case: _Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, repeated = ValueError("first"), RuntimeError("repeated")
    interrupt = KeyboardInterrupt("interrupt")
    primary = BaseExceptionGroup(
        "primary",
        [first, BaseExceptionGroup("nested", [interrupt, repeated, repeated])],
    )
    cleanup = ExceptionGroup(
        "cleanup", [repeated, ExceptionGroup("nested cleanup", [first, repeated])]
    )
    completing = _SnapshotOperation._complete_phase
    attempts = 0

    def complete(operation: _SnapshotOperation, phase: str) -> None:
        nonlocal attempts
        if phase == "producer":
            attempts += 1
            raise primary if attempts == 1 else cleanup
        completing(operation, phase)

    with monkeypatch.context() as patch:
        patch.setattr(_SnapshotOperation, "_complete_phase", complete)
        with pytest.raises(BaseExceptionGroup) as caught:
            case.save()
        assert tuple(_snapshot_leaves(caught.value)) == (
            first,
            interrupt,
            repeated,
            repeated,
            repeated,
            first,
            repeated,
        )
        operation = case.owner._operations[-1]
        with pytest.raises(BaseExceptionGroup) as closing:
            case.owner.close()
        assert tuple(_snapshot_leaves(closing.value)) == (repeated, first, repeated)
        assert [error.message for error in operation.errors] == [
            "first",
            "interrupt",
            "repeated",
            "repeated",
            "repeated",
            "first",
            "repeated",
            "repeated",
            "first",
            "repeated",
        ]
    case.owner.close()
    assert (
        operation.status == "failed"
        and case.scope._snapshot_failed
        and case.owner._failed
    )
    assert attempts == 3 and operation._binding is None
    with pytest.raises(StateOwnershipError):
        case.scope.replay((1,))


@pytest.mark.parametrize("nested", [False, True])
def test_primary_object_reused_during_disposal_keeps_each_occurrence(
    case: _Case, monkeypatch: pytest.MonkeyPatch, nested: bool
) -> None:
    primary, other = RuntimeError("Primary reused"), ValueError("Cleanup tail")
    cleanup = ExceptionGroup("Cleanup group", [primary, other]) if nested else primary
    calls = 0

    def observe() -> None:
        raise primary

    def release(copier: CopyOwner, tensor: Tensor) -> None:
        nonlocal calls
        calls += 1
        if calls in (1, 97):
            raise cleanup

    with monkeypatch.context() as patch:
        patch.setattr(CopyOwner, "_release_tensor", release)
        with pytest.raises(BaseExceptionGroup) as caught:
            case.save(observe)
        expected = (
            (primary, primary, other, primary, other) if nested else (primary,) * 3
        )
        assert tuple(_snapshot_leaves(caught.value)) == expected
        assert [error.message for error in case.owner.ledger().errors] == [
            str(error) for error in expected
        ]
    case.owner.close()


def test_safety_group_reusing_producer_primary_has_no_prefix_deduplication(
    case: _Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    primary, other = RuntimeError("Producer reused"), ValueError("Safety tail")
    attempts = 0
    complete = _SnapshotOperation._complete_phase

    def completing(operation: _SnapshotOperation, phase: str) -> None:
        nonlocal attempts
        if phase == "producer":
            attempts += 1
            if attempts == 1:
                raise primary
            raise ExceptionGroup("Safety group", [primary, other])
        complete(operation, phase)

    with monkeypatch.context() as patch:
        patch.setattr(_SnapshotOperation, "_complete_phase", completing)
        with pytest.raises(BaseExceptionGroup) as caught:
            case.save()
        assert tuple(_snapshot_leaves(caught.value)) == (primary, primary, other)
        assert [error.message for error in case.owner.ledger().errors] == [
            "Producer reused",
            "Producer reused",
            "Safety tail",
        ]
    case.owner.close()
