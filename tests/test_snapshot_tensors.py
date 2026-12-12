"""Actual CPU payload copies and ownership failures, without a model or CUDA."""

from __future__ import annotations

import os
import weakref
from collections.abc import Callable, Iterator
from dataclasses import replace
from typing import Literal, Never, cast

import pytest

pytest.importorskip("torch")
pytest.importorskip("triton")

import torch
from torch import Tensor
from triton.runtime import driver  # type: ignore[import-untyped]


class _NoGpuDriver:
    """Permit import-time benchmark registration, but deny every execution."""

    benchmark_calls = 0

    def get_benchmarker(self) -> Callable[..., Never]:
        def denied(*args: object, **kwargs: object) -> Never:
            self.benchmark_calls += 1
            raise RuntimeError("GPU benchmarking is forbidden in CPU snapshot tests")

        return denied

    def __getattr__(self, name: str) -> Never:
        raise RuntimeError(f"GPU driver access is forbidden: {name}")


assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
_denied_driver = _NoGpuDriver()
driver.active = _denied_driver

from fla.models.cache_utils import Cache, FLALayer  # noqa: E402

from emend._replay_origin import ReplayOrigin, token_digest  # noqa: E402
from emend._snapshot_tensors import (  # noqa: E402
    READOUT_BYTES,
    STATE_BYTES,
    CopyOwner,
    CopyOwnershipError,
    CopyReceipt,
    CopyState,
    PayloadError,
    PendingCopy,
    ReadyCopy,
    SourceView,
    _storage_counts,
)
from emend.backend import (  # noqa: E402
    FrozenModel,
    StateBackend,
    StateHandle,
    StateOwnershipError,
    _Allocation,
    _SnapshotOperation,
)
from emend.context import RevisionId, SourceId  # noqa: E402


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    torch.set_num_threads(1)

    def forbid_cuda() -> None:
        pytest.fail("CPU snapshot verification must not initialize CUDA")

    monkeypatch.setattr(torch.cuda, "_lazy_init", forbid_cuda)
    assert not torch.cuda.is_initialized()  # type: ignore[no-untyped-call]
    yield
    assert not torch.cuda.is_initialized()  # type: ignore[no-untyped-call]
    assert _denied_driver.benchmark_calls == 0


@pytest.fixture
def source() -> SourceView:
    cache = Cache()
    for index in range(24):
        recurrent = torch.full((1, 4, 256, 256), float(index), dtype=torch.float32)
        conv = tuple(
            torch.full((1, 1024, 4), float(index + i), dtype=torch.bfloat16)
            for i in range(3)
        )
        recurrent.flatten()[0] = -0.0
        for tensor in conv:
            tensor.flatten()[0] = -0.0
        cache.update(
            recurrent_state=recurrent, conv_state=conv, layer_idx=index, offset=65
        )
    cache._seen_tokens = 65
    logits = torch.arange(32000, dtype=torch.bfloat16).reshape(1, 1, 32000).contiguous()
    logits.flatten()[0] = -0.0
    return SourceView(cache, logits, 65)


def tensors(view: SourceView) -> tuple[Tensor, ...]:
    result: list[Tensor] = []
    for layer in view.cache.layers:
        result.extend((layer.state["recurrent_state"], *layer.state["conv_state"]))
    return (*result, view.logits)


def payload(owner: CopyOwner, handle: PendingCopy | ReadyCopy) -> SourceView:
    # Test inspection never becomes a payload accessor in the private API.
    result = owner._get(handle).payload
    assert result is not None
    return result


def ready(owner: CopyOwner, source: SourceView | ReadyCopy) -> ReadyCopy:
    pending = owner.stage(source)
    receipt = owner.complete(pending)
    assert owner.complete(pending) is receipt
    return owner.acknowledge(pending, receipt, post_observation=lambda: None)


def exact(first: SourceView, second: SourceView) -> None:
    assert first.cursor == second.cursor
    assert [
        first.cursor,
        first.cache._seen_tokens,
        *(layer._seen_tokens for layer in first.cache.layers),
    ] == [65] * 26
    assert [
        second.cursor,
        second.cache._seen_tokens,
        *(layer._seen_tokens for layer in second.cache.layers),
    ] == [65] * 26
    assert all(
        torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        for a, b in zip(tensors(first), tensors(second), strict=True)
    )


def storage(view: SourceView) -> set[int]:
    result = {tensor.untyped_storage().data_ptr() for tensor in tensors(view)}
    assert len(result) == 97
    return result


def containers(view: SourceView) -> set[int]:
    return {
        id(view.cache),
        id(view.cache.layers),
        *(
            id(item)
            for layer in view.cache.layers
            for item in (layer, layer.state, layer.state["conv_state"])
        ),
    }


def leaves(error: BaseException) -> tuple[BaseException, ...]:
    if isinstance(error, BaseExceptionGroup):
        return tuple(child for group in error.exceptions for child in leaves(group))
    return (error,)


def test_full_copy_two_destinations_preserve_all_bytes_cursors_and_storage(
    source: SourceView,
) -> None:
    snapshots, first, second = CopyOwner(), CopyOwner(), CopyOwner()
    snapshot = ready(snapshots, source)
    a, b = ready(first, snapshot), ready(second, snapshot)
    views = (
        source,
        payload(snapshots, snapshot),
        payload(first, a),
        payload(second, b),
    )
    pointers: set[int] = set()
    metadata: set[int] = set()
    for view in views:
        exact(source, view)
        assert pointers.isdisjoint(storage(view))
        assert metadata.isdisjoint(containers(view))
        pointers.update(storage(view))
        metadata.update(containers(view))
        assert all(bool(torch.signbit(tensor.flatten()[0])) for tensor in tensors(view))
        assert type(view.cache) is Cache
        assert all(type(layer) is FLALayer for layer in view.cache.layers)
    for tensor in tensors(views[2]):
        tensor.add_(1)
    for tensor in tensors(views[3]):
        tensor.neg_()
    views[2].cache.layers[0]._seen_tokens = 99
    exact(source, views[1])
    third = ready(first, snapshot)
    exact(source, payload(first, third))
    assert storage(payload(first, third)).isdisjoint(pointers)
    ledger = snapshots.ledger()
    assert (
        ledger.allocated_bytes.state == ledger.copy_confirmed_bytes.state == STATE_BYTES
    )
    assert (
        ledger.allocated_bytes.readout
        == ledger.copy_confirmed_bytes.readout
        == READOUT_BYTES
    )
    assert ledger.copy_unknown_bytes.total == ledger.partial_bytes.total == 0
    assert ledger.model_inputs == 0 and ledger.lent_copies == 0
    for owner in (first, second, snapshots):
        owner.close()
        owner.close()
        assert owner.ledger().closed and owner.ledger().live_bytes.total == 0


def test_pending_and_receipts_grant_no_payload_or_early_readiness(
    source: SourceView,
) -> None:
    owner, other = CopyOwner(), CopyOwner()
    pending = owner.stage(source)
    assert not hasattr(pending, "cache") and not hasattr(pending, "logits")
    before = owner.ledger()
    assert before.states == (CopyState.COPYING,)
    assert before.copy_attempted_bytes.total == STATE_BYTES + READOUT_BYTES
    assert before.copy_confirmed_bytes.total == 0
    with pytest.raises(CopyOwnershipError):
        owner.acknowledge(
            pending, CopyReceipt(owner, pending._serial), post_observation=lambda: None
        )
    with pytest.raises(CopyOwnershipError):
        other.complete(pending)
    with pytest.raises(CopyOwnershipError):
        owner.complete(replace(pending))
    receipt = owner.complete(pending)
    assert not hasattr(receipt, "cache")
    assert owner.complete(pending) is receipt
    calls: list[str] = []
    copy = owner.acknowledge(
        pending, receipt, post_observation=lambda: calls.append("observed")
    )
    assert (
        owner.acknowledge(
            pending, receipt, post_observation=lambda: calls.append("again")
        )
        is copy
    )
    assert calls == ["observed"]
    assert owner.ledger().copy_confirmed_bytes == before.copy_attempted_bytes
    with pytest.raises(CopyOwnershipError):
        other.stage(replace(copy))
    with pytest.raises(CopyOwnershipError):
        owner.release(replace(copy))
    owner.release(copy)
    owner.release(copy)
    with pytest.raises(CopyOwnershipError):
        owner.complete(pending)
    with pytest.raises(CopyOwnershipError):
        other.stage(copy)
    owner.close()
    other.close()


@pytest.mark.parametrize(
    "field",
    [
        "cursor",
        "cache-cursor",
        "layer-cursor",
        "cache-class",
        "layer-class",
        "metadata",
        "cache-metadata",
        "uninitialized",
        "window",
        "offload",
        "kv",
        "aux",
        "missing",
        "conv-container",
        "alias",
        "dtype",
        "shape",
        "device",
        "noncontiguous",
        "gradient",
        "nan",
        "logits-nan",
        "logits-dtype",
        "logits-shape",
        "hidden-storage",
        "logits-hidden-storage",
    ],
)
def test_rejects_corrupt_complete_payload(source: SourceView, field: str) -> None:
    cache, layer = source.cache, source.cache.layers[0]
    if field == "cursor":
        source = replace(source, cursor=64)
    elif field == "cache-cursor":
        cache._seen_tokens = 1
    elif field == "layer-cursor":
        cache.layers[-1]._seen_tokens = 1
    elif field == "cache-class":

        class OtherCache(Cache):  # type: ignore[misc]
            pass

        cache.__class__ = OtherCache
    elif field == "layer-class":

        class OtherLayer(FLALayer):  # type: ignore[misc]
            pass

        layer.__class__ = OtherLayer
    elif field == "metadata":
        layer.unexpected = None
    elif field == "cache-metadata":
        cache.unexpected = None
    elif field == "uninitialized":
        layer.is_initialized = False
    elif field == "window":
        layer.window_size = 4
    elif field == "offload":
        cache.offloading = True
    elif field == "kv":
        layer.keys = torch.zeros(1)
    elif field == "aux":
        layer.state["ffn_state"] = torch.zeros(1)
    elif field == "missing":
        del layer.state["recurrent_state"]
    elif field == "conv-container":
        layer.state["conv_state"] = list(layer.state["conv_state"])
    elif field == "alias":
        layer.state["conv_state"] = (layer.state["conv_state"][0],) * 3
    elif field == "dtype":
        layer.state["recurrent_state"] = layer.state["recurrent_state"].bfloat16()
    elif field == "shape":
        layer.state["recurrent_state"] = torch.zeros(1)
    elif field == "device":
        layer.state["recurrent_state"] = torch.empty((1, 4, 256, 256), device="meta")
    elif field == "noncontiguous":
        layer.state["recurrent_state"] = layer.state["recurrent_state"].transpose(
            -1, -2
        )
    elif field == "gradient":
        layer.state["recurrent_state"].requires_grad_(True)
    elif field == "nan":
        layer.state["recurrent_state"].flatten()[-1] = float("nan")
    elif field == "logits-nan":
        source.logits.flatten()[-1] = float("inf")
    elif field == "logits-dtype":
        source = replace(source, logits=source.logits.float())
    elif field == "logits-shape":
        source = replace(source, logits=torch.zeros(32000, dtype=torch.bfloat16))
    elif field == "hidden-storage":
        layer.state["recurrent_state"] = torch.zeros(262145)[:262144].reshape(
            1, 4, 256, 256
        )
    else:
        source = replace(
            source,
            logits=torch.zeros(32001, dtype=torch.bfloat16)[:32000].reshape(
                1, 1, 32000
            ),
        )
    owner = CopyOwner()
    with pytest.raises(PayloadError):
        owner.stage(source)
    assert owner.ledger().allocation_attempts == owner.ledger().live_bytes.total == 0
    owner.close()


@pytest.mark.parametrize("index", [0, 1, 96])
def test_allocation_failure_registers_prior_storage_without_invented_copy(
    source: SourceView, monkeypatch: pytest.MonkeyPatch, index: int
) -> None:
    owner = CopyOwner()
    allocate = owner._allocate
    calls = 0
    failure = RuntimeError("Allocation")

    def fail(tensor: Tensor) -> Tensor:
        nonlocal calls
        calls += 1
        assert owner.ledger().live_records == 1
        assert len(owner._records[0].slots) == 97
        if calls == index + 1:
            raise failure
        return allocate(tensor)

    monkeypatch.setattr(owner, "_allocate", fail)
    with pytest.raises(RuntimeError) as caught:
        owner.stage(source)
    assert caught.value is failure
    ledger = owner.ledger()
    assert ledger.allocation_attempts == index + 1
    assert ledger.allocation_attempted_bytes.total > ledger.allocated_bytes.total
    assert ledger.live_bytes == ledger.allocated_bytes
    assert ledger.copy_attempted_bytes == ledger.allocated_bytes
    assert ledger.copy_confirmed_bytes.total == 0
    owner.close()
    assert owner.ledger().live_bytes.total == 0


def test_returned_storage_attaches_before_fallible_accounting_and_copy(
    source: SourceView, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner = CopyOwner()
    original = owner._owned
    failure = RuntimeError("After returned allocation")

    def fail(*, partial: bool = False) -> object:
        assert owner._records[0].slots[0].tensor is not None
        raise failure

    monkeypatch.setattr(owner, "_owned", fail)
    with pytest.raises(RuntimeError) as caught:
        owner.stage(source)
    assert caught.value is failure
    monkeypatch.setattr(owner, "_owned", original)
    ledger = owner.ledger()
    assert ledger.live_bytes.total == ledger.allocated_bytes.total == 1048576
    assert ledger.peak_owned_bytes == 1048576
    assert ledger.copy_attempted_bytes.total == 0
    assert ledger.states == (CopyState.FAILED_SAFE,)
    owner.close()


@pytest.mark.parametrize("index", [0, 1, 96])
def test_failed_copy_retains_attempted_unknown_and_all_returned_buffers(
    source: SourceView, monkeypatch: pytest.MonkeyPatch, index: int
) -> None:
    owner = CopyOwner()
    copy = owner._copy
    calls = 0
    failure = KeyboardInterrupt("Copy")

    def fail(destination: Tensor, value: Tensor) -> None:
        nonlocal calls
        calls += 1
        ledger = owner.ledger()
        assert ledger.live_bytes == ledger.allocated_bytes
        assert ledger.copy_attempted_bytes == ledger.allocated_bytes
        if calls == index + 1:
            raise failure
        copy(destination, value)

    monkeypatch.setattr(owner, "_copy", fail)
    with pytest.raises(KeyboardInterrupt) as caught:
        owner.stage(source)
    assert caught.value is failure
    before = owner.ledger()
    assert before.states == (CopyState.FAILED_UNCERTAIN,)
    assert before.copy_confirmed_bytes.total == 0
    with pytest.raises(CopyOwnershipError):
        owner.stage(source)
    owner.close()
    after = owner.ledger()
    expected_unknown = 64000 if index == 96 else (1048576 if index == 0 else 8192)
    assert after.copy_unknown_bytes.total == expected_unknown
    assert (
        after.copy_confirmed_bytes.total
        == before.copy_attempted_bytes.total - expected_unknown
    )
    assert after.closed and after.live_bytes.total == 0


def test_uncertain_destination_keeps_source_owner_lease_until_safely_settled(
    source: SourceView,
) -> None:
    snapshots = CopyOwner()
    snapshot = ready(snapshots, source)
    primary = RuntimeError("Completion unknown")
    unavailable = True
    completed = 0

    def completion() -> None:
        nonlocal completed
        completed += 1
        if unavailable:
            raise primary

    destination = CopyOwner(completion=completion)
    pending = destination.stage(snapshot)
    assert snapshots.ledger().lent_copies == destination.ledger().borrowed_sources == 1
    with pytest.raises(RuntimeError) as caught:
        destination.complete(pending)
    assert caught.value is primary
    with pytest.raises(CopyOwnershipError):
        snapshots.release(snapshot)
    with pytest.raises(CopyOwnershipError):
        snapshots.close()
    assert snapshots.ledger().live_bytes.total == STATE_BYTES + READOUT_BYTES
    with pytest.raises(BaseExceptionGroup) as caught_cleanup:
        destination.close()
    assert leaves(caught_cleanup.value) == (primary, primary)
    assert destination.ledger().live_bytes.total == STATE_BYTES + READOUT_BYTES
    assert destination.ledger().copy_confirmed_bytes.total == 0
    assert snapshots.ledger().lent_copies == 1
    unavailable = False
    destination.close()
    count = completed
    destination.close()
    assert completed == count
    assert snapshots.ledger().lent_copies == destination.ledger().borrowed_sources == 0
    assert (
        destination.ledger().copy_confirmed_bytes.total == STATE_BYTES + READOUT_BYTES
    )
    snapshots.close()
    assert (
        snapshots.ledger().live_bytes.total
        == destination.ledger().live_bytes.total
        == 0
    )


@pytest.mark.parametrize(
    "failure", ["assembly", "validation", "bytes", "post-observation"]
)
def test_failure_after_complete_copies_never_publishes_ready(
    source: SourceView, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    owner, consumer = CopyOwner(), CopyOwner()
    primary = RuntimeError(failure)

    def fail_observation() -> None:
        raise primary

    if failure == "assembly":
        update = Cache.update

        def fail_assembly(cache: Cache, **kwargs: object) -> object:
            result = update(cache, **kwargs)
            if kwargs["layer_idx"] == 2:
                raise primary
            return cast(object, result)

        monkeypatch.setattr(Cache, "update", fail_assembly)
        with pytest.raises(RuntimeError):
            owner.stage(source)
        pending = owner._records[0].pending
    else:
        pending = owner.stage(source)
        if failure in ("validation", "bytes"):
            payload(owner, pending).logits.flatten()[0] = (
                float("nan") if failure == "validation" else 0.0
            )
            with pytest.raises(PayloadError):
                owner.complete(pending)
        else:
            receipt = owner.complete(pending)
            with pytest.raises(RuntimeError) as caught:
                owner.acknowledge(pending, receipt, post_observation=fail_observation)
            assert caught.value is primary
            with pytest.raises(CopyOwnershipError):
                owner.acknowledge(pending, receipt, post_observation=lambda: None)
    assert pending is not None
    with pytest.raises(CopyOwnershipError):
        owner.complete(pending)
    with pytest.raises(CopyOwnershipError):
        consumer.stage(ReadyCopy(owner, pending._serial))
    if failure != "assembly":
        assert owner.ledger().copy_confirmed_bytes.total == STATE_BYTES + READOUT_BYTES
    owner.close()
    consumer.close()
    assert owner.ledger().copy_confirmed_bytes.total == STATE_BYTES + READOUT_BYTES
    assert owner.ledger().live_bytes.total == 0


def test_release_attempts_all_slots_and_preserves_primary_cleanup_order(
    source: SourceView, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner = CopyOwner()
    pending = owner.stage(source)
    receipt = owner.complete(pending)
    primary = RuntimeError("Observation")
    first, last = RuntimeError("First release"), RuntimeError("Last release")

    def fail_observation() -> None:
        raise primary

    with pytest.raises(RuntimeError):
        owner.acknowledge(pending, receipt, post_observation=fail_observation)
    pointers = [tensor.data_ptr() for tensor in tensors(payload(owner, pending))]
    attempted: list[int] = []

    def release(tensor: Tensor) -> None:
        attempted.append(tensor.data_ptr())
        if tensor.data_ptr() == pointers[0]:
            raise first
        if tensor.data_ptr() == pointers[-1]:
            raise last

    monkeypatch.setattr(owner, "_release_tensor", release)
    with pytest.raises(BaseExceptionGroup) as caught:
        owner.close()
    assert leaves(caught.value) == (primary, first, last)
    assert attempted == pointers
    assert owner.ledger().live_bytes.total == 1048576 + READOUT_BYTES
    assert [failure.stage for failure in owner.ledger().errors] == [
        "post-observation",
        "release",
        "release",
    ]
    monkeypatch.setattr(owner, "_release_tensor", lambda tensor: None)
    owner.close()
    assert owner.ledger().live_bytes.total == 0


def test_post_close_observation_failure_coexists_with_zero_owned_storage(
    source: SourceView,
) -> None:
    owner = CopyOwner()
    ready(owner, source)
    failure = RuntimeError("Post-close observation")

    def observe() -> None:
        raise failure

    with pytest.raises(RuntimeError) as caught:
        owner.close(post_observation=observe)
    assert caught.value is failure
    assert owner.ledger().closed and owner.ledger().live_bytes.total == 0
    assert owner.ledger().errors[-1].stage == "post-close-observation"
    owner.close(post_observation=observe)


def test_caller_source_reference_retained_until_uncertain_completion_settles(
    source: SourceView,
) -> None:
    external = replace(source)
    borrowed = weakref.ref(external)
    unavailable = True

    def completion() -> None:
        if unavailable:
            raise RuntimeError("Unknown completion")

    owner = CopyOwner(completion=completion)
    pending = owner.stage(external)
    del external
    with pytest.raises(RuntimeError):
        owner.complete(pending)
    assert borrowed() is not None
    unavailable = False
    owner.close()
    assert borrowed() is None


def test_acknowledgment_blocks_release_and_reentrant_observation(
    source: SourceView,
) -> None:
    owner = CopyOwner()
    pending = owner.stage(source)
    receipt = owner.complete(pending)

    def observe() -> None:
        with pytest.raises(CopyOwnershipError):
            owner.release(pending)
        with pytest.raises(CopyOwnershipError):
            owner.acknowledge(pending, receipt, post_observation=lambda: None)
        with pytest.raises(CopyOwnershipError):
            owner.complete(pending)
        with pytest.raises(CopyOwnershipError):
            owner.stage(source)
        with pytest.raises(CopyOwnershipError):
            owner.close()

    copy = owner.acknowledge(pending, receipt, post_observation=observe)
    exact(source, payload(owner, copy))
    owner.close()


def test_validation_failure_retains_ready_source_lease_until_source_is_dropped(
    source: SourceView,
) -> None:
    snapshots, destination = CopyOwner(), CopyOwner()
    snapshot = ready(snapshots, source)
    pending = destination.stage(snapshot)
    payload(destination, pending).logits.flatten()[-1] = float("nan")
    with pytest.raises(PayloadError):
        destination.complete(pending)
    assert (
        destination.ledger().copy_confirmed_bytes.total == STATE_BYTES + READOUT_BYTES
    )
    assert destination.ledger().states == (CopyState.FAILED_SAFE,)
    assert snapshots.ledger().lent_copies == destination.ledger().borrowed_sources == 1
    with pytest.raises(CopyOwnershipError):
        snapshots.release(snapshot)
    with pytest.raises(CopyOwnershipError):
        snapshots.close()
    assert snapshots.ledger().live_bytes.total == STATE_BYTES + READOUT_BYTES
    destination.release(pending)
    destination.release(pending)
    assert snapshots.ledger().lent_copies == destination.ledger().borrowed_sources == 0
    snapshots.close()
    destination.close()


def test_failed_outer_observation_cannot_publish_through_recursive_acknowledgment(
    source: SourceView,
) -> None:
    owner, consumer = CopyOwner(), CopyOwner()
    pending = owner.stage(source)
    receipt = owner.complete(pending)
    primary = RuntimeError("Outer observation failed")

    def observe() -> None:
        with pytest.raises(CopyOwnershipError):
            owner.acknowledge(pending, receipt, post_observation=lambda: None)
        raise primary

    with pytest.raises(RuntimeError) as caught:
        owner.acknowledge(pending, receipt, post_observation=observe)
    assert caught.value is primary
    assert owner.ledger().states == (CopyState.FAILED_SAFE,)
    with pytest.raises(CopyOwnershipError):
        owner.acknowledge(pending, receipt, post_observation=lambda: None)
    with pytest.raises(CopyOwnershipError):
        consumer.stage(ReadyCopy(owner, pending._serial))
    owner.close()
    consumer.close()


def test_unprintable_post_observation_error_is_latched_before_error_rendering(
    source: SourceView,
) -> None:
    class UnprintableFailure(RuntimeError):
        def __str__(self) -> str:
            raise RuntimeError("exception formatting failed")

    owner = CopyOwner()
    pending = owner.stage(source)
    receipt = owner.complete(pending)
    primary = UnprintableFailure("original observation failure")

    def observe() -> None:
        raise primary

    try:
        owner.acknowledge(pending, receipt, post_observation=observe)
    except BaseException as caught:
        assert caught is primary
    else:
        pytest.fail("Failed post-observation published a ready copy")
    assert owner.ledger().states == (CopyState.FAILED_SAFE,)
    assert owner.ledger().errors[-1].message
    with pytest.raises(CopyOwnershipError):
        owner.acknowledge(pending, receipt, post_observation=lambda: None)
    with pytest.raises(CopyOwnershipError):
        owner.complete(pending)
    with pytest.raises(CopyOwnershipError):
        CopyOwner().stage(ReadyCopy(owner, pending._serial))
    owner.close()


def test_unprintable_primary_survives_ordered_cleanup_failures(
    source: SourceView, monkeypatch: pytest.MonkeyPatch
) -> None:
    class UnprintableFailure(RuntimeError):
        def __str__(self) -> str:
            raise RuntimeError("exception formatting failed")

    owner = CopyOwner()
    pending = owner.stage(source)
    receipt = owner.complete(pending)
    primary = UnprintableFailure("primary observation")
    cleanup_first = RuntimeError("first cleanup")
    cleanup_last = RuntimeError("last cleanup")

    def observe() -> None:
        raise primary

    with pytest.raises(UnprintableFailure) as caught:
        owner.acknowledge(pending, receipt, post_observation=observe)
    assert caught.value is primary
    pointers = [tensor.data_ptr() for tensor in tensors(payload(owner, pending))]

    def fail_release(tensor: Tensor) -> None:
        if tensor.data_ptr() == pointers[0]:
            raise cleanup_first
        if tensor.data_ptr() == pointers[-1]:
            raise cleanup_last

    monkeypatch.setattr(owner, "_release_tensor", fail_release)
    with pytest.raises(BaseExceptionGroup) as errors:
        owner.close()
    assert leaves(errors.value) == (primary, cleanup_first, cleanup_last)
    assert owner.ledger().states == (CopyState.FAILED_SAFE,)
    assert [failure.stage for failure in owner.ledger().errors] == [
        "post-observation",
        "release",
        "release",
    ]
    monkeypatch.setattr(owner, "_release_tensor", lambda tensor: None)
    owner.close()
    assert owner.ledger().live_bytes.total == 0


@pytest.mark.parametrize("overlap", ["convolution", "readout"])
def test_rejects_distinct_frombuffer_storages_with_overlapping_byte_ranges(
    source: SourceView,
    overlap: str,
) -> None:
    layer = source.cache.layers[0]
    if overlap == "convolution":
        backing = bytearray(16384)
        first = torch.frombuffer(
            backing, dtype=torch.bfloat16, count=4096, offset=0
        ).reshape(1, 1024, 4)
        second = torch.frombuffer(
            backing, dtype=torch.bfloat16, count=4096, offset=2
        ).reshape(1, 1024, 4)
        layer.state["conv_state"] = (first, second, layer.state["conv_state"][2])
    else:
        backing = bytearray(1048576 + 64000)
        first = torch.frombuffer(
            backing, dtype=torch.float32, count=262144, offset=0
        ).reshape(1, 4, 256, 256)
        second = torch.frombuffer(
            backing, dtype=torch.bfloat16, count=32000, offset=2
        ).reshape(1, 1, 32000)
        layer.state["recurrent_state"] = first
        source = replace(source, logits=second)
    assert first.untyped_storage().data_ptr() != second.untyped_storage().data_ptr()
    assert first.storage_offset() == second.storage_offset() == 0
    assert all(
        t.untyped_storage().nbytes() == t.numel() * t.element_size()
        for t in (first, second)
    )
    owner = CopyOwner()
    with pytest.raises(PayloadError, match="ranges overlap"):
        owner.stage(source)
    assert owner.ledger().allocation_attempts == 0
    owner.close()


def _move_scope(
    copier: CopyOwner, cursor: int = 65
) -> tuple[FrozenModel, StateBackend, _Allocation, _SnapshotOperation]:
    weights = FrozenModel(
        torch.nn.Linear(1, 1).eval().requires_grad_(False), {"test_double": True}
    )
    scope = weights.scope()
    allocation = scope._register(cursor)
    origin = ReplayOrigin(
        SourceId("a" * 64),
        RevisionId("b" * 64),
        cursor,
        token_digest((1,) * cursor),
        "c" * 64,
        "d" * 64,
    )
    operation = _SnapshotOperation(0, "import", origin, copier=copier)
    operation.scope, operation.allocation = scope, allocation
    allocation.import_operation = operation
    scope._snapshot_operations.append(operation)
    scope._snapshot_active = True
    return weights, scope, allocation, operation


def test_move_uses_exact_registered_destination_and_invalidates_all_donor_aliases(
    source: SourceView,
) -> None:
    snapshots, donor = CopyOwner(), CopyOwner()
    snapshot = ready(snapshots, source)
    pending = donor.stage(snapshot)
    receipt = donor.complete(pending)
    assert snapshots.ledger().lent_copies == 0
    copy = donor.acknowledge(pending, receipt, post_observation=lambda: None)
    record = donor._get(copy)
    original = payload(donor, copy)
    before = donor.ledger()
    weights, scope, allocation, operation = _move_scope(donor)
    donor._move_ready(copy, scope=scope, state=allocation.handle)
    assert allocation.cache is original.cache and allocation.logits is original.logits
    assert allocation.handoff is not None and allocation.handoff.custody == "allocation"
    assert record.payload is None and record.source is None
    assert record.source_owner is None and record.source_record is None
    assert record.pending is None and record.receipt is None and record.ready is None
    assert all(slot.tensor is None for slot in record.slots)
    assert not donor._records and not donor._issued
    after = donor.ledger()
    for name in (
        "allocation_attempts",
        "allocation_attempted_bytes",
        "allocated_bytes",
        "copy_attempted_bytes",
        "copy_confirmed_bytes",
        "copy_unknown_bytes",
        "peak_owned_bytes",
    ):
        assert getattr(before, name) == getattr(after, name)
    assert after.live_records == after.live_bytes.total == 0
    assert operation.transferred_bytes.total == STATE_BYTES + READOUT_BYTES
    for issued in (copy, pending):
        with pytest.raises(CopyOwnershipError):
            donor.release(issued)
    with pytest.raises(CopyOwnershipError):
        donor.complete(pending)
    with pytest.raises(CopyOwnershipError):
        donor.acknowledge(pending, receipt, post_observation=lambda: None)
    with pytest.raises(CopyOwnershipError):
        donor._move_ready(copy, scope=scope, state=allocation.handle)
    exact(
        source,
        SourceView(allocation.cache, allocation.logits, allocation.handle.cursor),
    )
    operation.status = "moved"
    allocation.handoff = None
    scope._snapshot_active = False
    snapshots.close()
    allocation.logits.add_(1)
    scope.release(allocation.handle)
    assert scope.ledger().live_state_bytes == scope.ledger().live_readout_bytes == 0
    assert donor.ledger().copy_confirmed_bytes == before.copy_confirmed_bytes
    scope.close()
    weights.close()


@pytest.mark.parametrize(
    "invalid",
    [
        "forged-ready",
        "foreign-state",
        "forged-state",
        "unregistered",
        "wrong-copier",
        "nonempty",
        "inactive",
        "borrowed",
        "cpu",
    ],
)
def test_move_rejects_unregistered_or_leased_custody(
    source: SourceView, invalid: str
) -> None:
    donor, consumer = CopyOwner(), CopyOwner()
    copy = ready(donor, source)
    weights, scope, allocation, operation = _move_scope(donor)
    selected = copy
    state = allocation.handle
    if invalid == "forged-ready":
        selected = replace(copy)
    elif invalid == "foreign-state":
        state = StateHandle(object(), 0, 65)
    elif invalid == "forged-state":
        state = replace(state)
    elif invalid == "unregistered":
        scope._snapshot_operations.clear()
    elif invalid == "wrong-copier":
        operation.copier = consumer
    elif invalid == "nonempty":
        allocation.partial.append(torch.zeros(1))
    elif invalid == "inactive":
        scope._snapshot_active = False
    elif invalid == "borrowed":
        consumer.stage(copy)
    else:
        weights.device = torch.device("cuda:0")
    with pytest.raises((CopyOwnershipError, StateOwnershipError)):
        donor._move_ready(selected, scope=scope, state=state)
    assert allocation.cache is None and allocation.logits is None
    assert allocation.handoff is None
    assert donor.ledger().live_bytes.total == STATE_BYTES + READOUT_BYTES
    scope._snapshot_active = False
    weights.device = torch.device("cpu")
    allocation.import_operation = None
    scope._snapshot_operations.clear()
    consumer.close()
    donor.close()
    scope.close()
    weights.close()


@pytest.mark.parametrize("custody", ["copier", "allocation"])
def test_move_interruption_keeps_one_explicit_owner(
    source: SourceView,
    monkeypatch: pytest.MonkeyPatch,
    custody: Literal["copier", "allocation"],
) -> None:
    donor = CopyOwner()
    copy = ready(donor, source)
    record = donor._get(copy)
    weights, scope, allocation, operation = _move_scope(donor)
    check = scope._check_snapshot_handoff
    primary = KeyboardInterrupt("Move boundary")
    selected = custody

    def interrupt(
        owned: _Allocation, *, custody: Literal["copier", "allocation"]
    ) -> None:
        check(owned, custody=custody)
        assert scope.ledger().live_state_bytes == STATE_BYTES
        assert scope.ledger().live_readout_bytes == READOUT_BYTES
        for action in (
            scope.close,
            lambda: scope.release(allocation.handle),
            lambda: scope.replay((1,)),
            lambda: donor.release(copy),
            donor.close,
        ):
            with pytest.raises((StateOwnershipError, CopyOwnershipError)):
                action()
        if custody == selected:
            raise primary

    monkeypatch.setattr(scope, "_check_snapshot_handoff", interrupt)
    with pytest.raises(KeyboardInterrupt) as caught:
        donor._move_ready(copy, scope=scope, state=allocation.handle)
    assert caught.value is primary
    if custody == "copier":
        assert allocation.cache is None and allocation.logits is None
        assert allocation.handoff is None
        assert donor._get(copy) is record
        assert donor.ledger().live_bytes.total == STATE_BYTES + READOUT_BYTES
    else:
        assert (
            allocation.handoff is not None
            and allocation.handoff.custody == "allocation"
        )
        assert allocation.cache is not None and allocation.logits is not None
        assert record.payload is None and record.source is None
        assert record.source_owner is None and record.source_record is None
        assert (
            record.pending is None and record.receipt is None and record.ready is None
        )
        assert all(slot.tensor is None for slot in record.slots)
        assert donor.ledger().live_bytes.total == 0
        assert not donor._records and not donor._issued
    assert scope.ledger().live_state_bytes == STATE_BYTES
    assert scope.ledger().live_readout_bytes == READOUT_BYTES
    scope._snapshot_active = False
    operation.status = "failed"
    scope.close()
    assert (
        scope.ledger().live_state_bytes == scope.snapshot_ledger().live_bytes.total == 0
    )
    weights.close()


def test_storage_counts_merges_distinct_overlapping_intervals() -> None:
    backing = bytearray(64)
    first = torch.frombuffer(backing, dtype=torch.bfloat16, count=16)
    second = torch.frombuffer(backing, dtype=torch.bfloat16, count=16, offset=2)
    assert first.untyped_storage().data_ptr() != second.untyped_storage().data_ptr()
    assert _storage_counts(((0, first), (0, second), (0, first))).state == 34
