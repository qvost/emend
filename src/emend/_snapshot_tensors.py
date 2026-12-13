"""Private CPU payload copies. Payload validity proves no canonical origin.

Ready storage stays inside its owner. A later runtime must establish origin,
retained IDs and acceptance separately. This module performs no model work.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, cast

import torch
from fla.models.cache_utils import Cache, FLALayer
from torch import Tensor

if TYPE_CHECKING:
    from .backend import StateBackend, StateHandle, _SnapshotOperation

STATE_BYTES = 25_755_648
READOUT_BYTES = 64_000
FIELD_COUNT = 97


class PayloadError(ValueError):
    """The complete CPU payload differs from the pinned layout."""


class CopyOwnershipError(ValueError):
    """A reference is foreign, forged, released or unavailable."""


class CopyState(StrEnum):
    COPYING = "copying"
    COMPLETED = "completed"
    VALIDATED = "validated"
    READY = "ready"
    FAILED_SAFE = "failed-safe"
    FAILED_UNCERTAIN = "failed-uncertain"


@dataclass(frozen=True)
class SourceView:
    """Caller-owned storage, with no assertion about the producing execution."""

    cache: Cache
    logits: Tensor
    cursor: int


@dataclass(frozen=True)
class PendingCopy:
    _owner: CopyOwner = field(repr=False)
    _serial: int


@dataclass(frozen=True)
class CopyReceipt:
    _owner: CopyOwner = field(repr=False)
    _serial: int


@dataclass(frozen=True)
class ReadyCopy:
    _owner: CopyOwner = field(repr=False)
    _serial: int


@dataclass(frozen=True)
class ByteCounts:
    state: int
    readout: int

    @property
    def total(self) -> int:
        return self.state + self.readout


@dataclass(frozen=True)
class CopyFailure:
    stage: str
    kind: str
    message: str


@dataclass(frozen=True)
class CopyLedger:
    live_records: int
    states: tuple[CopyState, ...]
    allocation_attempts: int
    allocation_attempted_bytes: ByteCounts
    allocated_bytes: ByteCounts
    copy_attempted_bytes: ByteCounts
    copy_confirmed_bytes: ByteCounts
    copy_unknown_bytes: ByteCounts
    live_bytes: ByteCounts
    partial_bytes: ByteCounts
    peak_owned_bytes: int
    borrowed_sources: int
    lent_copies: int
    closed: bool
    errors: tuple[CopyFailure, ...]
    model_inputs: int = 0


@dataclass
class _Slot:
    tensor: Tensor | None = None
    attempted: int = 0
    returned: bool = False
    confirmed: bool = False


@dataclass
class _Record:
    pending: PendingCopy | None
    slots: list[_Slot] = field(
        default_factory=lambda: [_Slot() for _ in range(FIELD_COUNT)]
    )
    state: CopyState = CopyState.COPYING
    source: SourceView | None = None
    payload: SourceView | None = None
    source_owner: CopyOwner | None = None
    source_record: _Record | None = None
    borrowers: int = 0
    safe: bool = True
    receipt: CopyReceipt | None = None
    ready: ReadyCopy | None = None
    observing: bool = False
    primary: BaseException | None = None
    runtime_operation: _SnapshotOperation | None = None


def _safe_error_text(error: BaseException) -> str:
    try:
        return str(error)[:512]
    except BaseException as formatting_error:
        return f"<unprintable {type(error).__name__}; formatting raised {type(formatting_error).__name__}>"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PayloadError(message)


def _tensor(
    value: object, shape: tuple[int, ...], dtype: torch.dtype, *, finite: bool = True
) -> Tensor:
    _require(type(value) is Tensor, "Expected an ordinary tensor")
    tensor = cast(Tensor, value)
    _require(
        tensor.device == torch.device("cpu")
        and tensor.layout == torch.strided
        and tuple(tensor.shape) == shape
        and tensor.dtype == dtype
        and tensor.is_contiguous()
        and not tensor.requires_grad
        and tensor.grad_fn is None,
        "Invalid CPU tensor layout or graph attachment",
    )
    _require(
        tensor.storage_offset() == 0
        and tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size(),
        "Tensor view conceals storage outside the payload",
    )
    if finite:
        _require(bool(torch.isfinite(tensor).all()), "Nonfinite payload")
    return tensor


def _interval(tensor: Tensor) -> tuple[int, int]:
    storage = tensor.untyped_storage()
    start = storage.data_ptr()
    return start, start + storage.nbytes()


def _overlap(first: tuple[int, int], second: tuple[int, int]) -> bool:
    return first[0] < second[1] and second[0] < first[1]


def _storage_counts(tensors: Iterable[tuple[int, Tensor]]) -> ByteCounts:
    """Count resident byte intervals, including distinct overlapping storages."""
    intervals: dict[str, list[tuple[int, int, int]]] = {}
    for kind, tensor in tensors:
        start, end = _interval(tensor)
        intervals.setdefault(str(tensor.device), []).append((start, end, kind))
    counts = [0, 0]
    for spans in intervals.values():
        events: dict[int, list[int]] = {}
        for start, end, kind in spans:
            events.setdefault(start, [0, 0])[kind] += 1
            events.setdefault(end, [0, 0])[kind] -= 1
        active = [0, 0]
        previous = 0
        for position, changes in sorted(events.items()):
            if active[0] or active[1]:
                counts[int(active[0] == 0)] += position - previous
            active[0] += changes[0]
            active[1] += changes[1]
            previous = position
    return ByteCounts(*counts)


def _validate(view: SourceView) -> tuple[Tensor, ...]:
    _require(
        type(view.cursor) is int and 0 < view.cursor <= 2048, "Invalid payload cursor"
    )
    cache = view.cache
    _require(type(cache) is Cache, "Expected the exact pinned Cache")
    _require(
        set(vars(cache))
        == {"layers", "layer_class_to_replicate", "offloading", "_seen_tokens"}
        and type(cache.layers) is list
        and len(cache.layers) == 24
        and cache.layer_class_to_replicate is FLALayer
        and cache.offloading is False
        and type(cache._seen_tokens) is int
        and cache._seen_tokens == view.cursor,
        "Invalid cache metadata or global cursor",
    )
    tensors: list[Tensor] = []
    containers: set[int] = {id(cache), id(cache.layers)}
    for layer in cache.layers:
        _require(type(layer) is FLALayer, "Expected the exact pinned FLALayer")
        _require(
            set(vars(layer))
            == {
                "keys",
                "values",
                "is_initialized",
                "state",
                "_seen_tokens",
                "window_size",
                "is_sliding",
                "device",
            }
            and type(layer._seen_tokens) is int
            and layer._seen_tokens == view.cursor
            and layer.is_initialized is True
            and layer.window_size is None
            and layer.is_sliding is False
            and layer.keys is None
            and layer.values is None
            and torch.device(layer.device) == torch.device("cpu"),
            "Invalid layer metadata, device or cursor",
        )
        state = layer.state
        _require(
            type(state) is dict
            and set(state)
            == {"recurrent_state", "conv_state", "attn_state", "ffn_state"},
            "Unknown persistent fields",
        )
        fields = cast(dict[str, object], state)
        _require(
            fields["attn_state"] is None and fields["ffn_state"] is None,
            "Unexpected attention or auxiliary state",
        )
        conv = fields["conv_state"]
        _require(
            type(conv) is tuple and len(cast(tuple[object, ...], conv)) == 3,
            "Expected three convolution buffers",
        )
        for container in (layer, state, conv):
            _require(id(container) not in containers, "Aliased cache containers")
            containers.add(id(container))
        tensors.append(
            _tensor(fields["recurrent_state"], (1, 4, 256, 256), torch.float32)
        )
        tensors.extend(
            _tensor(value, (1, 1024, 4), torch.bfloat16)
            for value in cast(tuple[object, ...], conv)
        )
    tensors.append(_tensor(view.logits, (1, 1, 32000), torch.bfloat16))
    intervals = sorted(_interval(tensor) for tensor in tensors)
    _require(
        all(
            first[1] <= second[0]
            for first, second in zip(intervals, intervals[1:], strict=False)
        ),
        "Payload storage byte ranges overlap",
    )
    return tuple(tensors)


def _cpu_complete() -> None:
    """Ordinary CPU copies return synchronously. This is no CUDA guarantee."""


def _raise(failures: list[BaseException], message: str) -> None:
    if len(failures) == 1:
        raise failures[0]
    if failures:
        raise BaseExceptionGroup(message, failures)


class CopyOwner:
    """One CPU storage owner with explicit completion and publication boundaries.

    The completion hook exists to test uncertain completion on CPU. It must
    establish safety for every attempted copy before returning successfully.
    """

    def __init__(self, *, completion: Callable[[], None] = _cpu_complete) -> None:
        self._completion = completion
        self._records: dict[int, _Record] = {}
        self._issued: dict[int, tuple[PendingCopy, ReadyCopy | None]] = {}
        self._next = 0
        self._closing = False
        self._closed = False
        self._observing = False
        self._moving = False
        self._allocation_attempts = 0
        self._allocation_attempted = [0, 0]
        self._allocated = [0, 0]
        self._attempted = [0, 0]
        self._confirmed = [0, 0]
        self._peak = 0
        self._errors: list[CopyFailure] = []
        self._runtime_operation: _SnapshotOperation | None = None

    def _failure(
        self, record: _Record | None, stage: str, error: BaseException
    ) -> None:
        operation = (
            record.runtime_operation if record is not None else self._runtime_operation
        )
        if operation is not None:
            operation.latch()
        if record is not None:
            if record.primary is None:
                record.primary = error
            record.state = (
                CopyState.FAILED_SAFE
                if record.safe and not (operation is not None and operation._unresolved)
                else CopyState.FAILED_UNCERTAIN
            )

        def record_error(error: BaseException) -> None:
            if isinstance(error, BaseExceptionGroup):
                for child in error.exceptions:
                    record_error(child)
            else:
                self._errors.append(
                    CopyFailure(stage, type(error).__name__, _safe_error_text(error))
                )

        record_error(error)

    def _get(
        self, handle: PendingCopy | ReadyCopy, *, releasing: bool = False
    ) -> _Record:
        if type(handle) not in (PendingCopy, ReadyCopy) or handle._owner is not self:
            raise CopyOwnershipError("Foreign or forged copy reference")
        pair = self._issued.get(handle._serial)
        if pair is None or all(handle is not token for token in pair):
            raise CopyOwnershipError("Unregistered reference identity")
        record = self._records.get(handle._serial)
        if (
            record is None
            or self._closed
            or self._observing
            or self._moving
            or (self._closing and not releasing)
        ):
            raise CopyOwnershipError("Released reference or closing owner")
        return record

    def _borrow(self, handle: ReadyCopy) -> tuple[SourceView, _Record]:
        record = self._get(handle)
        if record.state is not CopyState.READY or record.payload is None:
            raise CopyOwnershipError("Source is not ready")
        record.borrowers += 1
        return record.payload, record

    def _settle_lease(self, record: _Record) -> None:
        source = record.source_record
        if source is not None:
            source.borrowers -= 1
            record.source_record = None
            record.source_owner = None

    def _owned(self, *, partial: bool = False) -> ByteCounts:
        return _storage_counts(
            (int(index == 96), slot.tensor)
            for record in self._records.values()
            if not partial or record.state is not CopyState.READY
            for index, slot in enumerate(record.slots)
            if slot.tensor is not None
        )

    def ledger(self) -> CopyLedger:
        live = self._owned()
        self._peak = max(self._peak, live.total)
        return CopyLedger(
            len(self._records),
            tuple(record.state for record in self._records.values()),
            self._allocation_attempts,
            ByteCounts(*self._allocation_attempted),
            ByteCounts(*self._allocated),
            ByteCounts(*self._attempted),
            ByteCounts(*self._confirmed),
            ByteCounts(
                *(a - b for a, b in zip(self._attempted, self._confirmed, strict=True))
            ),
            live,
            self._owned(partial=True),
            self._peak,
            sum(record.source_record is not None for record in self._records.values()),
            sum(record.borrowers for record in self._records.values()),
            self._closed,
            tuple(self._errors),
        )

    def _allocate(self, source: Tensor) -> Tensor:
        return torch.empty_like(source, memory_format=torch.contiguous_format)

    def _copy(self, destination: Tensor, source: Tensor) -> None:
        destination.copy_(source)

    def _assemble(self, record: _Record, cursor: int) -> None:
        cache = Cache()
        logits = record.slots[-1].tensor
        assert logits is not None
        record.payload = SourceView(cache, logits, cursor)
        for index in range(24):
            fields = tuple(
                slot.tensor for slot in record.slots[4 * index : 4 * index + 4]
            )
            cache.update(
                recurrent_state=fields[0],
                conv_state=tuple(fields[1:]),
                layer_idx=index,
                offset=cursor,
            )
        cache._seen_tokens = cursor

    def stage(self, source: SourceView | ReadyCopy) -> PendingCopy:
        operation = self._runtime_operation
        if (
            self._closing
            or self._closed
            or self._observing
            or self._moving
            or any(
                record.state is CopyState.FAILED_UNCERTAIN
                for record in self._records.values()
            )
        ):
            raise CopyOwnershipError("Owner is closed or has uncertain work")
        pending = PendingCopy(self, self._next)
        self._next += 1
        record = _Record(pending, runtime_operation=operation)
        self._records[pending._serial] = record
        self._issued[pending._serial] = (pending, None)
        try:
            if type(source) is ReadyCopy:
                record.source, record.source_record = source._owner._borrow(source)
                record.source_owner = source._owner
            elif type(source) is SourceView:
                record.source = source
            else:
                raise CopyOwnershipError("Expected a source view or ready reference")
            assert record.source is not None
            if operation is not None:
                operation._begin_phase("stage-source", self)
            tensors = _validate(record.source)
            if operation is not None:
                operation._finish_phase("stage-source", self)
            occupied = [_interval(tensor) for tensor in tensors]
            occupied.extend(
                _interval(slot.tensor)
                for item in self._records.values()
                for slot in item.slots
                if slot.tensor is not None
            )
            for index, (slot, tensor) in enumerate(
                zip(record.slots, tensors, strict=True)
            ):
                kind = int(index == 96)
                size = tensor.numel() * tensor.element_size()
                self._allocation_attempts += 1
                self._allocation_attempted[kind] += size
                # Assignment registers returned storage before accounting or copy.
                slot.tensor = self._allocate(tensor)
                self._allocated[kind] += slot.tensor.untyped_storage().nbytes()
                self._peak = max(self._peak, self._owned().total)
                _tensor(slot.tensor, tuple(tensor.shape), tensor.dtype, finite=False)
                interval = _interval(slot.tensor)
                _require(
                    not any(_overlap(interval, previous) for previous in occupied),
                    "Allocation overlaps source or destination storage",
                )
                if self._runtime_operation is not operation:
                    raise CopyOwnershipError("Bound copy runtime registration differs")
                if operation is not None:
                    from .backend import StateBackend

                    scope = operation.scope
                    if type(scope) is not StateBackend:
                        raise CopyOwnershipError(
                            "Bound copy requires its registered runtime scope"
                        )
                    scope._check_snapshot_destination(operation, self, slot.tensor)
                occupied.append(interval)
                record.safe = False
                slot.attempted = size
                self._attempted[kind] += size
                self._copy(slot.tensor, tensor)
                slot.returned = True
            self._assemble(record, record.source.cursor)
            return pending
        except BaseException as error:
            self._failure(record, "stage", error)
            if record.safe and not (operation is not None and operation._unresolved):
                record.source = None
                self._settle_lease(record)
            raise

    def _settle(self, record: _Record) -> None:
        if not record.safe:
            self._completion()
            record.safe = True
            record.state = (
                CopyState.FAILED_SAFE
                if record.primary is not None
                else CopyState.COMPLETED
            )
            for index, slot in enumerate(record.slots):
                if slot.returned and not slot.confirmed:
                    self._confirmed[int(index == 96)] += slot.attempted
                    slot.confirmed = True

    def complete(self, pending: PendingCopy) -> CopyReceipt:
        record = self._get(pending)
        operation = record.runtime_operation
        if type(pending) is not PendingCopy:
            raise CopyOwnershipError(
                "Completion requires the original pending reference"
            )
        if record.state in (CopyState.FAILED_SAFE, CopyState.FAILED_UNCERTAIN):
            raise CopyOwnershipError("A failed copy cannot become ready")
        if operation is not None:
            operation._check_work(self)
        if record.receipt is not None:
            return record.receipt
        try:
            if operation is not None:
                operation._check_work(self)
            self._settle(record)
            record.state = CopyState.COMPLETED
            assert record.payload is not None and record.source is not None
            if operation is not None:
                operation._begin_phase("copy-validation", self)
            copied, source = _validate(record.payload), _validate(record.source)
            _require(
                all(
                    torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                    for a, b in zip(copied, source, strict=True)
                ),
                "Copied bytes differ",
            )
            if operation is not None:
                operation._finish_phase("copy-validation", self)
            record.state = CopyState.VALIDATED
            record.receipt = CopyReceipt(self, pending._serial)
            del source
            record.source = None
            self._settle_lease(record)
            return record.receipt
        except BaseException as error:
            self._failure(record, "complete", error)
            raise

    def acknowledge(
        self,
        pending: PendingCopy,
        receipt: CopyReceipt,
        *,
        post_observation: Callable[[], None],
    ) -> ReadyCopy:
        record = self._get(pending)
        operation = record.runtime_operation
        if (
            type(pending) is not PendingCopy
            or type(receipt) is not CopyReceipt
            or record.receipt is not receipt
        ):
            raise CopyOwnershipError("Foreign, forged or mismatched completion receipt")
        if record.state is CopyState.READY:
            if operation is not None:
                operation._check_work(self)
            assert record.ready is not None
            return record.ready
        if record.state is not CopyState.VALIDATED or record.observing:
            raise CopyOwnershipError("Only a validated copy can be acknowledged")
        record.observing = True
        self._observing = True
        try:
            if operation is not None:
                operation._begin_phase("observation", self)
            post_observation()
            if operation is not None:
                operation._finish_phase("observation", self)
        except BaseException as error:
            self._failure(record, "post-observation", error)
            raise
        finally:
            record.observing = False
            self._observing = False
        record.ready = ReadyCopy(self, pending._serial)
        self._issued[pending._serial] = (pending, record.ready)
        record.state = CopyState.READY
        return record.ready

    def _move_ready(
        self, ready: ReadyCopy, *, scope: StateBackend, state: StateHandle
    ) -> None:
        """Move one acknowledged copy into its registered CPU import allocation."""
        from .backend import StateBackend, _SnapshotHandoff

        if type(scope) is not StateBackend:
            raise CopyOwnershipError("Move requires a StateBackend destination")

        record = self._get(ready)
        if (
            type(ready) is not ReadyCopy
            or record.state is not CopyState.READY
            or record.payload is None
            or record.borrowers
            or record.source_record is not None
            or record.source_owner is not None
            or record.source is not None
            or not record.safe
        ):
            raise CopyOwnershipError("Only an unleased ready copy can move")
        allocation = scope._snapshot_move_target(self, state)
        payload = record.payload
        operation = record.runtime_operation
        if operation is not None:
            operation._begin_phase("move-values", self)
        fields = _validate(payload)
        if any(
            slot.tensor is not tensor
            for slot, tensor in zip(record.slots, fields, strict=True)
        ):
            raise CopyOwnershipError("Ready slots differ from the validated payload")
        if operation is not None:
            operation._finish_phase("move-values", self)
        handoff = _SnapshotHandoff(
            self, payload, runtime_operation=self._runtime_operation
        )
        allocation.handoff = handoff
        self._moving = True
        try:
            allocation.cache, allocation.logits = payload.cache, payload.logits
            if operation is not None:
                operation._begin_phase("handoff-copier", self)
            scope._check_snapshot_handoff(allocation, custody="copier")
            if operation is not None:
                operation._finish_phase("handoff-copier", self)
            transferred = _storage_counts(
                (int(index == 96), tensor) for index, tensor in enumerate(fields)
            )
            # This assignment commits custody. The finally path retires all donor
            # references even if validation after invalidation is interrupted.
            try:
                handoff.custody = "allocation"
            finally:
                if handoff.custody == "allocation":
                    record.payload = record.source = None
                    record.source_record = record.source_owner = None
                    record.pending = record.receipt = record.ready = None
                    for slot in record.slots:
                        slot.tensor = None
                    self._issued.pop(ready._serial, None)
                    self._records.pop(ready._serial, None)
            assert allocation.import_operation is not None
            allocation.import_operation.transferred_bytes = transferred
            if operation is not None:
                operation._begin_phase("handoff-allocation", self)
            scope._check_snapshot_handoff(allocation, custody="allocation")
            if operation is not None:
                operation._finish_phase("handoff-allocation", self)
        except BaseException:
            if handoff.custody == "copier":
                allocation.cache = allocation.logits = None
                allocation.handoff = None
            raise
        finally:
            self._moving = False

    def _release_tensor(self, tensor: Tensor) -> None:
        """CPU disposal needs no device call. The registered slot is cleared next."""

    def release(self, copy: PendingCopy | ReadyCopy) -> None:
        if type(copy) not in (PendingCopy, ReadyCopy) or copy._owner is not self:
            raise CopyOwnershipError("Cannot release a foreign reference")
        issued = self._issued.get(copy._serial)
        if issued is None or all(copy is not token for token in issued):
            raise CopyOwnershipError("Cannot release a forged reference")
        if copy._serial not in self._records:
            return
        record = self._get(copy, releasing=True)
        if record.observing:
            raise CopyOwnershipError("Cannot release during acknowledgment")
        if record.borrowers:
            raise CopyOwnershipError("Source storage is leased by an unfinished copy")
        try:
            if record.runtime_operation is not None:
                record.runtime_operation._resolve_completion()
            self._settle(record)
        except BaseException as cleanup:
            primary = record.primary
            self._failure(record, "release-completion", cleanup)
            _raise(
                [primary, cleanup]
                if primary is not None and record.runtime_operation is None
                else [cleanup],
                "Copy and completion cleanup failed",
            )
        record.payload = None
        record.source = None
        self._settle_lease(record)
        failures: list[BaseException] = []
        for slot in record.slots:
            if slot.tensor is None:
                continue
            try:
                self._release_tensor(slot.tensor)
                slot.tensor = None
            except BaseException as error:
                self._failure(record, "release", error)
                failures.append(error)
        if failures:
            _raise(
                (
                    [record.primary]
                    if record.runtime_operation is None
                    and record.primary is not None
                    and record.primary not in failures
                    else []
                )
                + failures,
                "Copy and storage cleanup failed",
            )
        del self._records[copy._serial]

    def close(self, *, post_observation: Callable[[], None] | None = None) -> None:
        if self._observing or self._moving:
            raise CopyOwnershipError("Cannot close during acknowledgment")
        if self._closed:
            return
        self._closing = True
        failures: list[BaseException] = []
        for record in tuple(self._records.values()):
            assert record.pending is not None
            recorded = len(self._errors)
            try:
                self.release(record.pending)
            except BaseException as error:
                if len(self._errors) == recorded:
                    self._failure(None, "close", error)
                failures.append(error)
        self._closed = not self._records
        if post_observation is not None:
            try:
                post_observation()
            except BaseException as error:
                self._failure(None, "post-close-observation", error)
                failures.append(error)
        _raise(failures, "Snapshot owner cleanup failed")
