"""Guarded CPU storage ownership controls. No graph or scientific execution."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from typing import Literal

import pytest
import test_cpu_snapshot_runtime as rt
import torch
from fla.models.cache_utils import Cache, FLALayer
from torch import Tensor

from emend._replay_origin import ReplayOrigin, token_digest
from emend._snapshot_tensors import (
    READOUT_BYTES,
    STATE_BYTES,
    ByteCounts,
    CopyLedger,
    CopyOwner,
    CopyOwnershipError,
    CopyState,
    SourceView,
    _validate,
)
from emend.backend import (
    SnapshotHandle,
    SnapshotOwner,
    StateBackend,
    StateHandle,
    StateOwnershipError,
    _Allocation,
    _SnapshotHandoff,
    _SnapshotOperation,
    _storage_interval,
    _storage_overlap,
    _TokenGraph,
)
from emend.context import SealedSource

storage_only = rt.storage_only
source = rt.source
_PAYLOAD = STATE_BYTES + READOUT_BYTES
_WORKSPACE_FIELDS = (
    "static",
    "cache",
    "partial",
    "recurrences",
    "ids",
    "finite",
    "state_finite",
    "logits",
)
_OWNERS = (
    "parameter",
    "buffer",
    "allocation",
    "partial",
    "readout",
    "handoff-state",
    "handoff-readout",
    "pending-save",
    "pending-import",
    "retained-payload",
    "workspace",
)


def _view(scope: StateBackend, state: StateHandle) -> SourceView:
    allocation = scope._get(state)
    assert allocation.cache is not None and allocation.logits is not None
    assert type(allocation.cache) is Cache
    assert all(type(layer) is FLALayer for layer in allocation.cache.layers)
    return SourceView(allocation.cache, allocation.logits, state.cursor)


def _bits(view: SourceView) -> tuple[str, ...]:
    return tuple(_raw(tensor) for tensor in _validate(view))


def _raw(tensor: Tensor) -> str:
    return hashlib.sha256(
        tensor.detach().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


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
    source: SealedSource
    origin: ReplayOrigin
    owner: SnapshotOwner
    scope: StateBackend
    state: StateHandle

    def save(self, observe: Callable[[], None] = lambda: None) -> SnapshotHandle:
        return self.scope.save_snapshot(
            self.state,
            snapshots=self.owner,
            revision=self.source.base,
            expected=self.origin,
            post_observation=observe,
        )

    def materialize(
        self,
        scope: StateBackend,
        snapshot: SnapshotHandle,
        observe: Callable[[], None] = lambda: None,
    ) -> StateHandle:
        return scope.materialize_snapshot(
            snapshot,
            snapshots=self.owner,
            revision=self.source.base,
            expected=self.origin,
            post_observation=observe,
        )


def _detach(scope: StateBackend) -> None:
    workspace = scope._graph
    if workspace is None:
        return
    assert workspace.graph is None and workspace.state_graph is None
    assert workspace.stream is None
    scope._graph = None
    workspace.cache = None
    workspace.static = ()
    workspace.partial.clear()
    workspace.recurrences.clear()
    workspace.ids = workspace.finite = workspace.state_finite = workspace.logits = None


@pytest.fixture
def case(source: SealedSource) -> Iterator[_Case]:
    tokens = source.retained_tokens(source.base)
    origin = ReplayOrigin(
        source.id, source.base.id, len(tokens), token_digest(tokens), "c" * 64, "d" * 64
    )
    weights = rt.StorageWeights()
    owner = weights._cpu_snapshot_owner(source, base_origin=origin)
    try:
        scope = weights.scope()
        state = scope.replay(tokens)
        scope.bind_origin(state, tokens=tokens, origin=origin)
        yield _Case(weights, source, origin, owner, scope, state)
    finally:
        for item in tuple(weights._scopes):
            _detach(item)
            item.close()
            assert not item._live
        for saved_owner in tuple(weights._snapshot_owners):
            saved_owner.close()
            ledger = saved_owner.ledger()
            assert (
                ledger.live_bytes.total
                == ledger.source_leases
                == ledger.lent_copies
                == 0
            )
        weights.close()


def _workspace(scope: StateBackend) -> _TokenGraph:
    assert scope._graph is None
    workspace = _TokenGraph(scope)
    scope._graph = workspace
    return workspace


def _put(workspace: _TokenGraph, field: str, tensor: Tensor) -> None:
    if field == "static":
        workspace.static = (tensor,)
    elif field == "cache":
        workspace.cache = Cache()
        workspace.cache.update(recurrent_state=tensor, layer_idx=0, offset=1)
    elif field == "partial":
        workspace.partial.append(tensor)
    elif field == "recurrences":
        workspace.recurrences.append(tensor)
    elif field == "ids":
        workspace.ids = tensor
    elif field == "finite":
        workspace.finite = tensor
    elif field == "state_finite":
        workspace.state_finite = tensor
    else:
        assert field == "logits"
        workspace.logits = tensor


def _occupy(case: _Case, kind: str, tensor: Tensor, *, serial: int = 0) -> None:
    """Register a reference in an actual owner without running its operations."""
    scope = case.weights.scope()
    if kind in ("parameter", "buffer"):
        model = case.weights._model
        assert model is not None
        if kind == "parameter":
            model.register_parameter(
                "occupied", torch.nn.Parameter(tensor, requires_grad=False)
            )
            model.register_parameter("tied", model.get_parameter("occupied"))
        else:
            model.register_buffer("occupied", tensor)
    elif kind == "workspace":
        _put(_workspace(scope), "static", tensor)
    elif kind.startswith("pending-") or kind == "retained-payload":
        copier = CopyOwner()
        pending = copier.stage(_view(case.scope, case.state))
        owner = SnapshotOwner(case.source, base_origin=case.origin)
        owner._bind_weights(case.weights)
        for _ in range(serial):
            owner._register("import", case.origin)
        operation = owner._register(
            "import" if kind == "pending-import" else "save", case.origin
        )
        operation.copier = copier
        copier._runtime_operation = operation
        operation.scope = scope
        scope._snapshot_operations.append(operation)
        record = copier._get(pending)
        if kind == "retained-payload":
            assert record.payload is not None
            record.payload = replace(record.payload, logits=tensor)
            scope.close()
        else:
            record.slots[0].tensor = tensor
            operation.status = "failed"
    else:
        allocation = scope._register(case.state.cursor)
        if kind == "partial":
            allocation.partial.append(tensor)
        elif kind == "readout":
            allocation.logits = tensor
        elif kind == "allocation":
            allocation.cache = Cache()
            allocation.cache.update(recurrent_state=tensor, layer_idx=0, offset=1)
        else:
            assert kind in ("handoff-state", "handoff-readout")
            cache = Cache()
            cache.update(recurrent_state=tensor, layer_idx=0, offset=1)
            allocation.handoff = _SnapshotHandoff(
                CopyOwner(), SourceView(cache, tensor, case.state.cursor)
            )
            if kind == "handoff-readout":
                cache.layers.clear()


def _full_workspace(case: _Case, scope: StateBackend) -> _TokenGraph:
    fork = case.scope.fork(case.state)
    payload = _view(case.scope, fork)
    case.scope.release(fork)
    workspace = _workspace(scope)
    workspace.cache = payload.cache
    workspace.static = _validate(payload)[:-1]
    workspace.logits = payload.logits
    workspace.cursor = payload.cursor
    workspace.ready = True
    return workspace


@pytest.mark.parametrize("field", _WORKSPACE_FIELDS)
@pytest.mark.parametrize("owner", _OWNERS)
def test_workspace_checks_every_reference_against_every_owner(
    case: _Case, field: str, owner: str
) -> None:
    target = case.weights.scope()
    workspace = _workspace(target)
    private = torch.arange(16, dtype=torch.float32)
    _put(workspace, field, private)
    before = _counts(target), case.weights.forward_calls
    target._check_workspace_storage(workspace)
    _occupy(case, owner, private.view(-1))
    with pytest.raises(StateOwnershipError, match="unrelated live owner"):
        target._check_workspace_storage(workspace)
    assert (_counts(target), case.weights.forward_calls) == before


@pytest.mark.parametrize("field", _WORKSPACE_FIELDS)
def test_workspace_checks_context_snapshot_after_source_scope_closes(
    case: _Case, field: str
) -> None:
    saved = case.owner._get(case.save())
    assert saved.ready is not None
    payload = saved.copier._get(saved.ready).payload
    assert payload is not None
    frozen = _bits(payload)
    case.scope.close()
    assert case.scope not in case.weights._scopes
    target = case.weights.scope()
    workspace = _workspace(target)
    _put(workspace, field, _validate(payload)[0])
    with pytest.raises(StateOwnershipError, match="unrelated live owner"):
        target._check_workspace_storage(workspace)
    assert _bits(payload) == frozen


def test_workspace_intervals_cover_distinct_bases_full_storage_and_adjacent_ranges(
    case: _Case,
) -> None:
    backing = bytearray(128)
    first = torch.frombuffer(backing, dtype=torch.float32, count=16, offset=0)
    overlap = torch.frombuffer(backing, dtype=torch.float32, count=16, offset=4)
    adjacent = torch.frombuffer(backing, dtype=torch.float32, count=16, offset=64)
    assert first.untyped_storage().data_ptr() != overlap.untyped_storage().data_ptr()
    assert _storage_overlap(_storage_interval(first), _storage_interval(overlap))
    assert not _storage_overlap(_storage_interval(first), _storage_interval(adjacent))
    _occupy(case, "partial", first[:1])
    target = case.weights.scope()
    workspace = _workspace(target)
    workspace.static = (adjacent, adjacent)
    target._check_workspace_storage(workspace)
    workspace.static = (overlap[-1:],)
    with pytest.raises(StateOwnershipError):
        target._check_workspace_storage(workspace)
    assert backing == bytearray(128)


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        (("cpu", 10, 20), ("cpu", 15, 25), True),
        (("cpu", 10, 20), ("cuda:0", 10, 20), False),
        (("cuda:0", 10, 20), ("cuda:1", 10, 20), False),
        (("cpu", 10, 20), ("cpu", 20, 30), False),
        (("cpu", 15, 15), ("cpu", 10, 20), False),
        (("cpu", 10, 20), ("cpu", 15, 15), False),
        (("cpu", 20, 10), ("cpu", 10, 30), False),
    ],
)
def test_qualified_nonempty_intervals_without_device_operations(
    first: tuple[str, int, int], second: tuple[str, int, int], expected: bool
) -> None:
    assert _storage_overlap(first, second) is expected


def test_distinct_workspace_in_same_scope_is_not_excluded(case: _Case) -> None:
    registered = _workspace(case.scope)
    registered.partial = [torch.zeros(4)]
    candidate = _TokenGraph(case.scope)
    candidate.static = (registered.partial[0],)
    with pytest.raises(StateOwnershipError):
        case.scope._check_workspace_storage(candidate)
    candidate.static = ()


@pytest.mark.parametrize("retained", ["source", "source-record"])
@pytest.mark.parametrize("index", [0, 96])
def test_retained_copy_sources_remain_occupied_without_an_ordinary_allocation(
    case: _Case, retained: str, index: int
) -> None:
    original = _view(case.scope, case.state)
    donor = CopyOwner()
    pending = donor.stage(original)
    ready = donor.acknowledge(
        pending, donor.complete(pending), post_observation=lambda: None
    )
    copier = CopyOwner()
    payload = donor._get(ready).payload
    assert payload is not None
    copied = copier.stage(ready if retained == "source-record" else payload)
    target = case.weights.scope()
    operation = case.owner._register("import", case.origin)
    operation.scope = target
    operation.copier = copier
    copier._runtime_operation = operation
    target._snapshot_operations.append(operation)
    record = copier._get(copied)
    if retained == "source-record":
        record.source = None
        assert record.source_record is donor._get(ready)
    else:
        assert record.source is payload and record.source_record is None
    workspace = _workspace(case.weights.scope())
    victim = _validate(payload)[index]
    workspace.static = (victim,)
    frozen = _raw(victim)
    try:
        with pytest.raises(StateOwnershipError, match="unrelated live owner"):
            workspace.scope._check_workspace_storage(workspace)
        assert _raw(victim) == frozen
    finally:
        copier.close()
        donor.close()


@pytest.mark.parametrize("kind", ["save", "import"])
@pytest.mark.parametrize("index", [0, 1, 96])
@pytest.mark.parametrize("owner", _OWNERS)
def test_registered_destination_is_charged_and_rejected_before_copy(
    case: _Case, monkeypatch: pytest.MonkeyPatch, kind: str, index: int, owner: str
) -> None:
    snapshot = case.save() if kind == "import" else None
    target = case.weights.scope() if snapshot is not None else case.scope
    fields = _validate(_view(case.scope, case.state))
    source_tensor = fields[index]
    forbidden = torch.full_like(source_tensor, 123)
    _occupy(case, owner, forbidden)
    frozen = _raw(forbidden)
    source_bits = _bits(_view(case.scope, case.state))
    allocate, copy = CopyOwner._allocate, CopyOwner._copy
    attempts: list[Tensor] = []
    before = _counts(target), case.weights.forward_calls
    evidence: list[CopyLedger] = []

    def returned(copier: CopyOwner, tensor: Tensor) -> Tensor:
        operation = copier._runtime_operation
        assert operation is not None and operation.scope is target
        if copier._allocation_attempts == index + 1:
            return forbidden
        return allocate(copier, tensor)

    def copying(copier: CopyOwner, destination: Tensor, tensor: Tensor) -> None:
        assert destination is not forbidden
        attempts.append(destination)
        copy(copier, destination, tensor)

    def retain(scope: StateBackend, operation: _SnapshotOperation) -> None:
        evidence.append(operation.copier.ledger())
        cleanup(scope, operation)

    cleanup = StateBackend._cleanup_snapshot_operation
    monkeypatch.setattr(CopyOwner, "_allocate", returned)
    monkeypatch.setattr(CopyOwner, "_copy", copying)
    monkeypatch.setattr(StateBackend, "_cleanup_snapshot_operation", retain)
    with pytest.raises(StateOwnershipError, match="unrelated live owner"):
        if snapshot is None:
            case.save()
        else:
            case.materialize(target, snapshot)
    operation = case.owner._operations[-1]
    assert operation.status == "failed" and operation.handle is None
    assert target._snapshot_failed and case.owner._failed
    assert operation.source_lease is None
    assert len(attempts) == index and evidence
    attempted = ByteCounts(sum(t.untyped_storage().nbytes() for t in fields[:index]), 0)
    size = source_tensor.untyped_storage().nbytes()
    allocated = ByteCounts(
        attempted.state + (size if index != 96 else 0), size if index == 96 else 0
    )
    initial, final = evidence[0], operation.copier.ledger()
    assert initial.allocated_bytes == final.allocated_bytes == allocated
    assert initial.copy_attempted_bytes == final.copy_attempted_bytes == attempted
    assert initial.copy_confirmed_bytes.total == 0
    assert initial.copy_unknown_bytes == attempted
    assert (
        final.copy_confirmed_bytes == attempted and final.copy_unknown_bytes.total == 0
    )
    assert final.live_bytes.total == 0 and not operation.copier._records
    assert _raw(forbidden) == frozen
    assert _bits(_view(case.scope, case.state)) == source_bits
    assert (_counts(target), case.weights.forward_calls) == before
    with pytest.raises(StateOwnershipError):
        if snapshot is None:
            case.save()
        else:
            case.materialize(target, snapshot)


@pytest.mark.parametrize("kind", ["save", "import"])
@pytest.mark.parametrize("index", [0, 96])
def test_new_destination_cannot_alias_retained_snapshot_from_closed_scope(
    case: _Case, monkeypatch: pytest.MonkeyPatch, kind: str, index: int
) -> None:
    saved = case.save()
    saved_operation = case.owner._get(saved)
    assert saved_operation.ready is not None
    payload = saved_operation.copier._get(saved_operation.ready).payload
    assert payload is not None
    forbidden = _validate(payload)[index]
    frozen = _bits(payload)
    case.scope.close()
    target = case.weights.scope()
    tokens = case.source.retained_tokens(case.source.base)
    state = target.replay(tokens)
    target.bind_origin(state, tokens=tokens, origin=case.origin)
    other = SnapshotOwner(case.source, base_origin=case.origin)
    other._bind_weights(case.weights)
    imported_source = (
        target.save_snapshot(
            state,
            snapshots=other,
            revision=case.source.base,
            expected=case.origin,
            post_observation=lambda: None,
        )
        if kind == "import"
        else None
    )
    allocate = CopyOwner._allocate

    def alias(copier: CopyOwner, tensor: Tensor) -> Tensor:
        if copier._allocation_attempts == index + 1:
            return forbidden
        return allocate(copier, tensor)

    monkeypatch.setattr(CopyOwner, "_allocate", alias)
    with pytest.raises(StateOwnershipError, match="unrelated live owner"):
        if kind == "save":
            target.save_snapshot(
                state,
                snapshots=other,
                revision=case.source.base,
                expected=case.origin,
                post_observation=lambda: None,
            )
        else:
            assert imported_source is not None
            target.materialize_snapshot(
                imported_source,
                snapshots=other,
                revision=case.source.base,
                expected=case.origin,
                post_observation=lambda: None,
            )
    assert _bits(payload) == frozen
    if kind == "save":
        assert saved_operation.serial == other._operations[0].serial == 0


@pytest.mark.parametrize(
    "drift", ["scope", "scope-registry", "owner-registry", "copier", "foreign-scope"]
)
def test_bound_runtime_registration_fails_closed_before_first_write(
    case: _Case, monkeypatch: pytest.MonkeyPatch, drift: str
) -> None:
    allocate = CopyOwner._allocate
    copied: list[Tensor] = []
    actual: list[CopyOwner] = []
    foreign = case.weights.scope()

    def corrupt(copier: CopyOwner, tensor: Tensor) -> Tensor:
        operation = copier._runtime_operation
        assert operation is not None
        actual.append(copier)
        if drift == "scope":
            operation.scope = None
        elif drift == "scope-registry":
            case.scope._snapshot_operations.remove(operation)
        elif drift == "owner-registry":
            case.owner._operations.remove(operation)
        elif drift == "copier":
            operation.copier = CopyOwner()
        else:
            operation.scope = foreign
        return allocate(copier, tensor)

    def copying(copier: CopyOwner, destination: Tensor, tensor: Tensor) -> None:
        copied.append(destination)
        raise AssertionError("registration failure must precede a write")

    registered: list[_SnapshotOperation] = []
    register = SnapshotOwner._register

    def keep(
        owner: SnapshotOwner, kind: Literal["save", "import"], origin: ReplayOrigin
    ) -> _SnapshotOperation:
        operation = register(owner, kind, origin)
        registered.append(operation)
        return operation

    monkeypatch.setattr(SnapshotOwner, "_register", keep)
    monkeypatch.setattr(CopyOwner, "_allocate", corrupt)
    monkeypatch.setattr(CopyOwner, "_copy", copying)
    try:
        with pytest.raises((StateOwnershipError, CopyOwnershipError)):
            case.save()
        assert not copied and registered[0].status == "failed"
        assert actual[0].ledger().allocated_bytes == ByteCounts(1048576, 0)
        assert actual[0].ledger().copy_attempted_bytes.total == 0
    finally:
        operation = registered[0]
        operation.scope = case.scope
        operation.copier = actual[0]
        if not any(operation is item for item in case.owner._operations):
            case.owner._operations.append(operation)
        if not any(operation is item for item in case.scope._snapshot_operations):
            case.scope._snapshot_operations.append(operation)
        case.scope._cleanup_snapshot_operation(operation)
        assert actual[0].ledger().live_bytes.total == 0


@pytest.mark.parametrize("kind", ["save", "import"])
@pytest.mark.parametrize("index", [0, 96])
@pytest.mark.parametrize("drift", ["cleared", "replaced", "both-bindings"])
def test_allocator_cannot_drop_runtime_binding_and_write_into_occupied_storage(
    case: _Case,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    index: int,
    drift: str,
) -> None:
    snapshot = case.save() if kind == "import" else None
    target = case.weights.scope() if snapshot is not None else case.scope
    fields = _validate(_view(case.scope, case.state))
    forbidden = torch.full_like(fields[index], 123)
    _occupy(case, "partial", forbidden)
    frozen = _raw(forbidden)
    original = _bits(_view(case.scope, case.state))
    allocate, copy = CopyOwner._allocate, CopyOwner._copy
    current: list[_SnapshotOperation] = []
    copied: list[Tensor] = []

    def corrupt(copier: CopyOwner, tensor: Tensor) -> Tensor:
        if copier._allocation_attempts != index + 1:
            return allocate(copier, tensor)
        operation = copier._runtime_operation
        assert operation is not None
        current.append(operation)
        copier._runtime_operation = (
            _SnapshotOperation(0, "save", case.origin) if drift == "replaced" else None
        )
        if drift == "both-bindings":
            operation.snapshots = None
        return forbidden

    def copying(copier: CopyOwner, destination: Tensor, tensor: Tensor) -> None:
        assert destination is not forbidden
        copied.append(destination)
        copy(copier, destination, tensor)

    monkeypatch.setattr(CopyOwner, "_allocate", corrupt)
    monkeypatch.setattr(CopyOwner, "_copy", copying)
    try:
        with pytest.raises(CopyOwnershipError, match="runtime registration differs"):
            if snapshot is None:
                case.save()
            else:
                case.materialize(target, snapshot)
        operation = current[0]
        ledger = operation.copier.ledger()
        assert operation.status == "failed" and operation.handle is None
        assert len(copied) == index
        assert ledger.copy_attempted_bytes.total == sum(
            tensor.untyped_storage().nbytes() for tensor in fields[:index]
        )
        assert ledger.allocated_bytes.total == (
            ledger.copy_attempted_bytes.total + forbidden.untyped_storage().nbytes()
        )
        assert _raw(forbidden) == frozen
        assert _bits(_view(case.scope, case.state)) == original
    finally:
        operation = current[0]
        operation.snapshots = case.owner
        operation.copier._runtime_operation = operation
        target._cleanup_snapshot_operation(operation)
        assert operation.copier.ledger().live_bytes.total == 0


@pytest.mark.parametrize("index", [0, 96])
@pytest.mark.parametrize("change", ["payload-only", "payload-and-slot", "source"])
def test_save_post_observation_rechecks_complete_payload_slots_and_other_owners(
    case: _Case, index: int, change: str
) -> None:
    source = _view(case.scope, case.state)
    frozen = _bits(source)
    unrelated = _validate(source)[index].clone()
    _occupy(case, "partial", unrelated)

    def observe() -> None:
        operation = case.owner._operations[-1]
        record = next(iter(operation.copier._records.values()))
        assert record.payload is not None
        tensor = _validate(source)[index] if change == "source" else unrelated
        if index == 96:
            record.payload = replace(record.payload, logits=tensor)
        else:
            record.payload.cache.layers[0].state["recurrent_state"] = tensor
        if change != "payload-only":
            record.slots[index].tensor = tensor

    with pytest.raises(StateOwnershipError):
        case.save(observe)
    operation = case.owner._operations[-1]
    assert operation.status == "failed" and operation.handle is None
    assert operation.copier.ledger().copy_confirmed_bytes.total == _PAYLOAD
    assert operation.copier.ledger().live_bytes.total == 0
    assert _bits(source) == frozen


@pytest.mark.parametrize("index", [0, 96])
def test_import_post_observation_cannot_replace_payload_and_slots_with_source_snapshot(
    case: _Case, index: int
) -> None:
    snapshot = case.save()
    operation = case.owner._get(snapshot)
    assert operation.ready is not None
    source = operation.copier._get(operation.ready).payload
    assert source is not None
    frozen = _bits(source)
    target = case.weights.scope()

    def observe() -> None:
        current = case.owner._operations[-1]
        record = next(iter(current.copier._records.values()))
        assert record.payload is not None
        tensor = _validate(source)[index]
        if index == 96:
            record.payload = replace(record.payload, logits=tensor)
        else:
            record.payload.cache.layers[0].state["recurrent_state"] = tensor
        record.slots[index].tensor = tensor

    with pytest.raises(StateOwnershipError, match="unrelated live owner"):
        case.materialize(target, snapshot, observe)
    failed = case.owner._operations[-1]
    assert failed.status == "failed" and failed.allocation is None
    assert failed.copier.ledger().copy_confirmed_bytes.total == _PAYLOAD
    assert failed.copier.ledger().live_bytes.total == 0
    assert _bits(source) == frozen


@pytest.mark.parametrize(
    "drift",
    [
        "scope-registry",
        "owner-registry",
        "weights-registry",
        "runtime-pointer",
        "both-bindings",
    ],
)
@pytest.mark.parametrize("boundary", ["observation", "copier", "allocation"])
def test_import_rechecks_registration_after_observation_and_at_both_custodies(
    case: _Case,
    monkeypatch: pytest.MonkeyPatch,
    drift: str,
    boundary: str,
) -> None:
    saved = case.save()
    saved_operation = case.owner._get(saved)
    assert saved_operation.ready is not None
    source = saved_operation.copier._get(saved_operation.ready).payload
    assert source is not None
    frozen = _bits(source)
    case.scope.close()
    target = case.weights.scope()
    current: list[_SnapshotOperation] = []
    transfer_checks: list[str] = []
    check = target._check_snapshot_handoff

    def corrupt() -> None:
        operation = case.owner._operations[-1]
        current.append(operation)
        if drift == "scope-registry":
            target._snapshot_operations.remove(operation)
        elif drift == "owner-registry":
            case.owner._operations.remove(operation)
        elif drift == "weights-registry":
            case.weights._snapshot_owners.remove(case.owner)
        elif drift == "runtime-pointer":
            operation.copier._runtime_operation = None
        else:
            operation.snapshots = None
            operation.copier._runtime_operation = None

    def observe() -> None:
        if boundary == "observation":
            operation = case.owner._operations[-1]
            record = next(iter(operation.copier._records.values()))
            assert record.payload is not None
            alias = _validate(source)[0]
            record.payload.cache.layers[0].state["recurrent_state"] = alias
            record.slots[0].tensor = alias
            corrupt()

    def checking(
        allocation: _Allocation, *, custody: Literal["copier", "allocation"]
    ) -> None:
        transfer_checks.append(custody)
        if boundary == custody:
            corrupt()
        check(allocation, custody=custody)

    monkeypatch.setattr(target, "_check_snapshot_handoff", checking)
    try:
        with pytest.raises(StateOwnershipError, match="registration differs"):
            case.materialize(target, saved, observe)
        assert current and current[0].status == "failed"
        assert current[0].handle is None
        assert transfer_checks == (
            []
            if boundary == "observation"
            else ["copier"]
            if boundary == "copier"
            else ["copier", "allocation"]
        )
        assert _bits(source) == frozen
    finally:
        operation = current[0]
        operation.scope = target
        operation.snapshots = case.owner
        operation.copier._runtime_operation = operation
        case.weights._snapshot_owners.add(case.owner)
        if not any(item is operation for item in case.owner._operations):
            case.owner._operations.append(operation)
        if not any(item is operation for item in target._snapshot_operations):
            target._snapshot_operations.append(operation)
        target._cleanup_snapshot_operation(operation)
        assert operation.copier.ledger().live_bytes.total == 0
        assert operation.allocation is None


@pytest.mark.parametrize("boundary", ["observation", "copier", "allocation"])
@pytest.mark.parametrize("index", [0, 96])
def test_import_cannot_hide_source_snapshot_retained_by_revision_registry(
    case: _Case,
    monkeypatch: pytest.MonkeyPatch,
    boundary: str,
    index: int,
) -> None:
    saved = case.save()
    source_operation = case.owner._get(saved)
    assert source_operation.ready is not None
    payload = source_operation.copier._get(source_operation.ready).payload
    assert payload is not None
    frozen = _bits(payload)
    case.scope.close()
    target = case.weights.scope()
    check = target._check_snapshot_handoff
    current: list[_SnapshotOperation] = []

    def corrupt() -> None:
        operation = case.owner._operations[-1]
        current.append(operation)
        case.owner._operations.remove(source_operation)
        assert case.owner._revisions[case.origin.revision_id] is source_operation
        alias = _validate(payload)[index]
        allocation = operation.allocation
        handoff = allocation.handoff if allocation is not None else None
        record = next(iter(operation.copier._records.values()), None)
        if handoff is not None:
            destination = handoff.payload
        else:
            assert record is not None and record.payload is not None
            destination = record.payload
        if record is not None:
            record.slots[index].tensor = alias
        if index == 96:
            destination = replace(destination, logits=alias)
            if handoff is not None:
                assert allocation is not None
                handoff.payload = destination
                allocation.logits = alias
            if record is not None:
                record.payload = destination
        else:
            destination.cache.layers[0].state["recurrent_state"] = alias

    def observe() -> None:
        if boundary == "observation":
            corrupt()

    def checking(
        allocation: _Allocation, *, custody: Literal["copier", "allocation"]
    ) -> None:
        if boundary == custody:
            corrupt()
        check(allocation, custody=custody)

    monkeypatch.setattr(target, "_check_snapshot_handoff", checking)
    try:
        with pytest.raises(StateOwnershipError):
            case.materialize(target, saved, observe)
        assert current and current[0].status == "failed"
        assert current[0].handle is None
        assert _bits(payload) == frozen
    finally:
        if not any(item is source_operation for item in case.owner._operations):
            case.owner._operations.insert(0, source_operation)
        target._cleanup_snapshot_operation(current[0])
        assert current[0].copier.ledger().live_bytes.total == 0
        assert current[0].allocation is None


@pytest.mark.parametrize("kind", ["save", "import"])
@pytest.mark.parametrize("index", [0, 96])
@pytest.mark.parametrize("overlap", [True, False])
def test_destination_uses_full_intervals_with_distinct_base_pointers(
    case: _Case, monkeypatch: pytest.MonkeyPatch, kind: str, index: int, overlap: bool
) -> None:
    snapshot = case.save() if kind == "import" else None
    target = case.weights.scope() if snapshot is not None else case.scope
    template = _validate(_view(case.scope, case.state))[index]
    size = template.numel() * template.element_size()
    backing = bytearray(2 * size)
    occupied = torch.frombuffer(
        backing, dtype=template.dtype, count=template.numel()
    ).reshape(template.shape)
    destination = torch.frombuffer(
        backing,
        dtype=template.dtype,
        count=template.numel(),
        offset=4 if overlap else size,
    ).reshape(template.shape)
    assert (
        occupied.untyped_storage().data_ptr()
        != destination.untyped_storage().data_ptr()
    )
    assert (
        _storage_overlap(_storage_interval(occupied), _storage_interval(destination))
        is overlap
    )
    _occupy(case, "partial", occupied)
    frozen = _raw(occupied)
    allocate, copy = CopyOwner._allocate, CopyOwner._copy
    copied: list[Tensor] = []

    def returned(copier: CopyOwner, tensor: Tensor) -> Tensor:
        return (
            destination
            if copier._allocation_attempts == index + 1
            else allocate(copier, tensor)
        )

    def copying(copier: CopyOwner, tensor: Tensor, value: Tensor) -> None:
        copied.append(tensor)
        copy(copier, tensor, value)

    monkeypatch.setattr(CopyOwner, "_allocate", returned)
    monkeypatch.setattr(CopyOwner, "_copy", copying)

    def perform() -> SnapshotHandle | StateHandle:
        return case.save() if snapshot is None else case.materialize(target, snapshot)

    if overlap:
        with pytest.raises(StateOwnershipError, match="unrelated live owner"):
            perform()
        assert all(tensor is not destination for tensor in copied)
    else:
        perform()
        assert any(tensor is destination for tensor in copied)
    assert _raw(occupied) == frozen


def test_rejected_later_slot_retains_unknown_work_and_lease_until_safe_completion(
    case: _Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    forbidden = torch.full((1, 1024, 4), 123, dtype=torch.bfloat16)
    _occupy(case, "partial", forbidden)
    frozen = _raw(forbidden)
    allocate = CopyOwner._allocate
    actual: list[CopyOwner] = []
    completion = RuntimeError("CPU completion remains unknown")

    def uncertain() -> None:
        raise completion

    def returned(copier: CopyOwner, tensor: Tensor) -> Tensor:
        if not actual:
            actual.append(copier)
            copier._completion = uncertain
        return (
            forbidden if copier._allocation_attempts == 2 else allocate(copier, tensor)
        )

    monkeypatch.setattr(CopyOwner, "_allocate", returned)
    try:
        with pytest.raises(BaseExceptionGroup) as caught:
            case.save()
        leaves = tuple(_leaves(caught.value))
        assert isinstance(leaves[0], StateOwnershipError) and leaves[1] is completion
        operation = case.owner._operations[-1]
        ledger = operation.copier.ledger()
        assert ledger.states == (CopyState.FAILED_UNCERTAIN,)
        assert ledger.allocated_bytes == ByteCounts(1048576 + 8192, 0)
        assert (
            ledger.copy_attempted_bytes
            == ledger.copy_unknown_bytes
            == ByteCounts(1048576, 0)
        )
        assert ledger.copy_confirmed_bytes.total == 0
        assert ledger.live_bytes == ledger.allocated_bytes
        assert operation.source_lease is not None and operation.source_lease.active
        assert case.owner.ledger().source_leases == 1
        assert _raw(forbidden) == frozen
        with pytest.raises(StateOwnershipError):
            case.scope.release(case.state)
    finally:
        actual[0]._completion = lambda: None
        case.owner.close()
    ledger = actual[0].ledger()
    assert ledger.copy_confirmed_bytes == ByteCounts(1048576, 0)
    assert ledger.live_bytes.total == ledger.copy_unknown_bytes.total == 0
    assert case.owner.ledger().source_leases == 0


def _leaves(error: BaseException) -> Iterator[BaseException]:
    if isinstance(error, BaseExceptionGroup):
        for child in error.exceptions:
            yield from _leaves(child)
    else:
        yield error


@pytest.mark.parametrize("custody", ["copier", "allocation"])
@pytest.mark.parametrize(
    "owner", ["snapshot", "parameter", "buffer", "pending-import", "workspace"]
)
def test_both_handoff_boundaries_reject_new_aliases_and_preserve_custody(
    case: _Case,
    monkeypatch: pytest.MonkeyPatch,
    custody: Literal["copier", "allocation"],
    owner: str,
) -> None:
    saved = case.save()
    source_operation = case.owner._get(saved)
    assert source_operation.ready is not None
    saved_payload = source_operation.copier._get(source_operation.ready).payload
    assert saved_payload is not None
    frozen = _bits(saved_payload)
    target = case.weights.scope()
    check = target._check_snapshot_handoff
    evidence: list[tuple[str, int, int]] = []

    def overlap(
        allocation: _Allocation, *, custody: Literal["copier", "allocation"]
    ) -> None:
        assert allocation.handoff is not None
        if custody == selected:
            fields = _validate(allocation.handoff.payload)
            if owner == "snapshot":
                alias = _validate(saved_payload)[0]
                allocation.handoff.payload.cache.layers[0].state["recurrent_state"] = (
                    alias
                )
                if custody == "copier":
                    assert allocation.import_operation is not None
                    record = next(
                        iter(allocation.import_operation.copier._records.values())
                    )
                    record.slots[0].tensor = alias
            else:
                assert allocation.import_operation is not None
                _occupy(
                    case, owner, fields[0], serial=allocation.import_operation.serial
                )
            assert allocation.import_operation is not None
            evidence.append(
                (
                    custody,
                    allocation.import_operation.copier.ledger().live_bytes.total,
                    allocation.import_operation.transferred_bytes.total,
                )
            )
        check(allocation, custody=custody)

    selected = custody
    monkeypatch.setattr(target, "_check_snapshot_handoff", overlap)
    before = _counts(target), case.weights.forward_calls
    with pytest.raises(StateOwnershipError, match="unrelated live owner"):
        case.materialize(target, saved)
    operation = case.owner._operations[-1]
    assert operation.status == "failed" and operation.allocation is None
    assert evidence == [
        (
            custody,
            _PAYLOAD if custody == "copier" else 0,
            _PAYLOAD if custody == "allocation" else 0,
        )
    ]
    assert not target._live and not operation.copier._records
    assert operation.copier.ledger().copy_confirmed_bytes.total == _PAYLOAD
    assert _bits(saved_payload) == frozen
    assert (_counts(target), case.weights.forward_calls) == before


@pytest.mark.parametrize("boundary", ["enter", "restore", "export"])
def test_workspace_rejects_alias_before_any_restore_or_export_write(
    case: _Case, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    target = case.weights.scope()
    workspace = _full_workspace(case, target)
    allocation = case.scope._get(case.state)
    assert allocation.cache is not None
    victim = _validate(_view(case.scope, case.state))[0]
    frozen = _raw(victim)
    workspace.static = (victim, *workspace.static[1:])
    assert workspace.cache is not None
    workspace.cache.layers[0].state["recurrent_state"] = victim
    source = _view(case.scope, case.state).cache
    source.layers[0].state["recurrent_state"] = victim.clone().fill_(234)
    # Keep the original victim independently occupied while source bytes differ.
    allocation.partial.append(victim)
    restored: list[Cache] = []
    restore = _TokenGraph._restore

    def restoring(graph: _TokenGraph, cache: Cache) -> None:
        restored.append(cache)
        restore(graph, cache)

    monkeypatch.setattr(_TokenGraph, "_restore", restoring)
    before = _counts(target), case.weights.forward_calls
    readout = allocation.logits
    with pytest.raises(StateOwnershipError, match="unrelated live owner"):
        if boundary == "enter":
            workspace.enter(source)
        elif boundary == "restore":
            workspace._restore(source)
        else:
            workspace.export(allocation)
    if boundary == "enter":
        assert not restored
    assert workspace.imports == workspace.exports == 0
    assert _raw(victim) == frozen
    assert (_counts(target), case.weights.forward_calls) == before
    assert allocation.logits is readout


def test_disjoint_cpu_restore_export_and_repeated_workspace_references(
    case: _Case,
) -> None:
    target = case.weights.scope()
    workspace = _full_workspace(case, target)
    allocation = case.scope._get(case.state)
    assert allocation.cache is not None and workspace.logits is not None
    before = _counts(target), case.weights.forward_calls
    expected = _bits(_view(case.scope, case.state))
    workspace.partial.extend(workspace.static)
    workspace.recurrences.extend(workspace.static)
    workspace.enter(allocation.cache)
    assert workspace.imports == 1
    workspace.logits.fill_(7)
    workspace.static[0].fill_(33)
    exported = workspace.export(allocation)
    assert workspace.exports == 1 and exported is allocation.logits
    assert exported is not workspace.logits
    assert torch.equal(exported.view(torch.uint8), workspace.logits.view(torch.uint8))
    assert bool((_validate(_view(case.scope, case.state))[0] == 33).all())
    assert _bits(_view(case.scope, case.state)) != expected
    assert (_counts(target), case.weights.forward_calls) == before


def test_save_two_imports_fork_and_safe_close_preserve_source_snapshot_and_counters(
    case: _Case,
) -> None:
    original = _view(case.scope, case.state)
    frozen = _bits(original)
    before = _counts(case.scope), case.weights.forward_calls
    snapshot = case.save()
    saved = case.owner._get(snapshot)
    assert saved.ready is not None
    payload = saved.copier._get(saved.ready).payload
    assert payload is not None
    first, second = case.weights.scope(), case.weights.scope()
    a, b = case.materialize(first, snapshot), case.materialize(second, snapshot)
    fork = first.fork(a)
    views = [original, payload, _view(first, a), _view(second, b), _view(first, fork)]
    intervals: list[tuple[str, int, int]] = []
    for view in views:
        assert _bits(view) == frozen
        assert [
            view.cursor,
            view.cache._seen_tokens,
            *(layer._seen_tokens for layer in view.cache.layers),
        ] == [case.state.cursor] * 26
        for tensor in _validate(view):
            interval = _storage_interval(tensor)
            assert all(
                not _storage_overlap(interval, previous) for previous in intervals
            )
            intervals.append(interval)
    _validate(_view(first, fork))[0].add_(1)
    assert _bits(original) == _bits(payload) == _bits(_view(second, b)) == frozen
    assert (_counts(case.scope), case.weights.forward_calls) == before
    assert _counts(first) == _counts(second) == (0,) * 7
    first.validate_origin(a, expected=case.origin)
    second.validate_origin(b, expected=case.origin)
    assert first._get(fork).origin is None
    first.close()
    second.close()
    assert _bits(original) == _bits(payload) == frozen
