"""Storage and conversion contracts. These doubles do not test CUDA kernels."""

from __future__ import annotations

import importlib.metadata
import json
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Literal, Never

import pytest

pytest.importorskip("torch")
pytest.importorskip("triton")

import torch
from triton.runtime import driver  # type: ignore[import-untyped]


class _NoGpuDriver:
    """Allow import registration and deny every GPU execution request."""

    benchmark_calls = 0

    def get_benchmarker(self) -> Callable[..., Never]:
        def denied(*args: object, **kwargs: object) -> Never:
            self.benchmark_calls += 1
            raise RuntimeError("GPU benchmarking is forbidden in CPU origin tests")

        return denied

    def __getattr__(self, name: str) -> Never:
        raise RuntimeError(f"GPU driver access is forbidden: {name}")


_denied_driver: _NoGpuDriver | None = None
if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
    _denied_driver = _NoGpuDriver()
    driver.active = _denied_driver

pytest.importorskip("fla")

from fla.models.cache_utils import Cache  # noqa: E402

from emend._replay_origin import ReplayOrigin, token_digest  # noqa: E402
from emend._snapshot_tensors import (  # noqa: E402
    READOUT_BYTES,
    ByteCounts,
    CopyOwner,
    CopyOwnershipError,
    PayloadError,
    PendingCopy,
    SourceView,
    _storage_counts,
)
from emend._snapshot_tensors import _validate as _validate_payload  # noqa: E402
from emend.backend import (  # noqa: E402
    STATE_BYTES,
    CompatibilityError,
    FrozenModel,
    SnapshotHandle,
    SnapshotOwner,
    StateBackend,
    StateHandle,
    StateOwnershipError,
    _Allocation,
    _TokenGraph,
    convert_checkpoint,
    source_schema,
    split_packed_mlp,
)
from emend.context import (  # noqa: E402
    Digest,
    InvalidRevisionError,
    Query,
    RecordId,
    Revision,
    RevisionId,
    SealedSource,
    SourceId,
    TokenizationPin,
    TokenRecord,
)

if TYPE_CHECKING:
    from torch import Tensor


@pytest.fixture(autouse=True)
def cpu_origin_only(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    if _denied_driver is None:
        yield
        return

    def forbid_cuda() -> Never:
        pytest.fail("CPU origin verification must not initialize CUDA")

    monkeypatch.setattr(torch.cuda, "_lazy_init", forbid_cuda)
    assert not torch.cuda.is_initialized()  # type: ignore[no-untyped-call]
    yield
    assert not torch.cuda.is_initialized()  # type: ignore[no-untyped-call]
    assert _denied_driver.benchmark_calls == 0


class _HostStream:
    def wait_stream(self, other: _HostStream) -> None:
        pass

    def synchronize(self) -> None:
        pass


@pytest.fixture
def graph_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise real workspace ownership while replacing CUDA scheduling only."""
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: _HostStream())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args: _HostStream())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(FrozenModel, "synchronize", lambda self: None)

    class HostGraph:
        def __init__(self, workspace: _TokenGraph, *, validation: bool) -> None:
            self.workspace = workspace
            self.validation = validation

        def replay(self) -> None:
            if self.validation:
                self.workspace._finite_body()
                return
            cursor = self.workspace.cursor
            with torch.no_grad():
                self.workspace._body()
            self.workspace._bind(cursor)

        def reset(self) -> None:
            pass

    def capture(workspace: _TokenGraph, *, validation: bool = False) -> None:
        # Capture records kernels without executing a model token. HostGraph
        # executes the body only on explicit validation/logical replay.
        if validation:
            workspace.state_graph = HostGraph(workspace, validation=True)  # type: ignore[assignment]
            workspace.state_pool = (id(workspace), 1)
            workspace._finite_body()
        else:
            workspace.graph = HostGraph(workspace, validation=False)  # type: ignore[assignment]
            workspace.pool = (id(workspace), 0)

    monkeypatch.setattr(_TokenGraph, "_capture", capture)


class GraphWeights(FrozenModel):
    """CPU graph-plumbing model with new recurrence outputs and in-place convs."""

    def __init__(self) -> None:
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1), requires_grad=False)
                self.calls = 0
                self.bad_state: set[int] = set()
                self.bad_conv: set[int] = set()
                self.bad_logits: set[int] = set()
                self.fail_at: int | None = None
                self.failure: BaseException = RuntimeError("Injected graph execution")

            def forward(
                self,
                *,
                input_ids: Tensor,
                past_key_values: Cache,
                use_cache: bool,
                return_dict: bool,
                logits_to_keep: int,
            ) -> SimpleNamespace:
                assert use_cache and return_dict and logits_to_keep == 1
                assert not torch.is_grad_enabled() and not self.training
                self.calls += 1
                if self.calls == self.fail_at:
                    raise self.failure
                for index in range(24):
                    if index < len(past_key_values.layers):
                        state = past_key_values.layers[index].state
                        recurrent = state["recurrent_state"] + 1
                        # A later finite state lets tests distinguish query
                        # ingestion boundaries from per-token rejection.
                        recurrent = recurrent.nan_to_num(nan=1.0)
                        conv = state["conv_state"]
                        for tensor in conv:
                            tensor.add_(1)
                    else:
                        recurrent = torch.ones(1, 4, 256, 256)
                        conv = tuple(
                            torch.ones(1, 1024, 4, dtype=torch.bfloat16)
                            for _ in range(3)
                        )
                    if self.calls in self.bad_state:
                        recurrent[0, 0, 0, 0] = float("nan")
                    if self.calls in self.bad_conv:
                        conv[-1][0, 0, 0] = float("nan")
                    past_key_values.update(
                        recurrent_state=recurrent,
                        conv_state=conv,
                        layer_idx=index,
                        offset=1,
                    )
                logits = torch.zeros(1, 1, 32000)
                logits[..., 7] = input_ids[0, 0].float() + 1
                if self.calls in self.bad_logits:
                    logits[..., 0] = float("nan")
                return SimpleNamespace(logits=logits, past_key_values=past_key_values)

        self.model = Model().eval()
        super().__init__(self.model, {"test_double": True})


def _graph_scope(weights: FrozenModel) -> StateBackend:
    scope = weights.scope()
    scope._use_graph = True
    return scope


def _state_pointers(scope: StateBackend) -> set[int]:
    result: set[int] = set()
    for allocation in scope._live.values():
        assert allocation.cache is not None
        for layer in allocation.cache.layers:
            for tensor in (layer.state["recurrent_state"], *layer.state["conv_state"]):
                pointer = tensor.untyped_storage().data_ptr()
                assert pointer not in result
                result.add(pointer)
    return result


def _leaves(error: BaseException) -> Iterator[BaseException]:
    if isinstance(error, BaseExceptionGroup):
        for child in error.exceptions:
            yield from _leaves(child)
    else:
        yield error


class StorageWeights(FrozenModel):
    """CPU-only cache writer for allocation failures and ownership contracts."""

    def __init__(self) -> None:
        model = torch.nn.Linear(1, 1).eval().requires_grad_(False)
        super().__init__(model, {"test_double": True})
        self.fail_at_layer: int | None = None

    def _forward(self, cache: Cache, tokens: tuple[int, ...]) -> Tensor:
        for layer in range(24):
            if layer < len(cache.layers):
                state = cache.layers[layer].state
                recurrent = state["recurrent_state"]
                conv = state["conv_state"]
                recurrent.add_(len(tokens))
                for value in conv:
                    value.add_(len(tokens))
            else:
                recurrent = torch.full((1, 4, 256, 256), float(len(tokens)))
                conv = tuple(
                    torch.full((1, 1024, 4), float(len(tokens)), dtype=torch.bfloat16)
                    for _ in range(3)
                )
            cache.update(
                recurrent_state=recurrent,
                conv_state=conv,
                layer_idx=layer,
                offset=len(tokens),
            )
            if self.fail_at_layer == layer:
                raise RuntimeError("Injected partial forward failure")
        logits = torch.zeros(1, 1, 32000)
        logits[..., 7] = 1
        return logits


def test_packed_projection_order_has_observable_gate_semantics() -> None:
    packed = torch.zeros(5632, 1024, dtype=torch.bfloat16)
    packed[0, 0], packed[2816, 0] = 2, 3
    gate, up = split_packed_mlp(packed)
    x = torch.zeros(1, 1024, dtype=torch.bfloat16)
    x[0, 0] = 1
    actual = torch.nn.functional.silu(x @ gate.T) * (x @ up.T)
    assert (
        actual[0, 0]
        == torch.nn.functional.silu(torch.tensor(2, dtype=torch.bfloat16)) * 3
    )
    assert torch.count_nonzero(actual) == 1
    with pytest.raises(CompatibilityError):
        split_packed_mlp(packed.float())


def test_converter_rejects_unknown_or_missing_learned_weights() -> None:
    with pytest.raises(CompatibilityError):
        convert_checkpoint({})
    source = {
        name: torch.empty(shape, dtype=torch.bfloat16, device="meta")
        for name, shape in source_schema().items()
    }
    source["unknown.weight"] = torch.empty(1, device="meta")
    with pytest.raises(CompatibilityError):
        convert_checkpoint(source)


def test_two_question_branches_leave_parent_and_all_fields_independent() -> None:
    weights = StorageWeights()
    scope = weights.scope()
    original = scope.replay((1, 5))
    fingerprint = scope.fingerprint(original)
    baseline = scope.ledger()
    assert baseline.live_state_bytes == STATE_BYTES
    for _ in range(2):
        scratch = scope.fork(original)
        assert scope.ledger().live_state_bytes == 2 * STATE_BYTES
        assert scope.answer(scratch, Query("q", (6,), 2)) == (7, 7)
        assert scratch.cursor == 4
        scope.release(scratch)
        scope.release(scratch)
        assert scope.fingerprint(original) == fingerprint
        assert original.cursor == 2
    assert scope.ledger().input_tokens == 6
    assert scope.ledger().emitted_tokens == 4
    scope.close()
    scope.close()
    assert scope.ledger().live_states == 0
    assert scope.ledger().live_state_bytes == 0
    assert scope.ledger().input_tokens == 6
    assert weights.frozen_eval
    weights.close()
    weights.close()


def _replay_origin(tokens: tuple[int, ...]) -> ReplayOrigin:
    return ReplayOrigin(
        SourceId("a" * 64),
        RevisionId("b" * 64),
        len(tokens),
        token_digest(tokens),
        "c" * 64,
        "d" * 64,
    )


def test_canonical_origin_valid_replay_binds_once_and_rejects_foreign_scope() -> None:
    weights = StorageWeights()
    scope, other = weights.scope(), weights.scope()
    tokens = (1, 5)
    origin = _replay_origin(tokens)
    state = scope.replay(tokens)
    with pytest.raises(CompatibilityError):
        scope.validate_origin(state, expected=origin)
    scope.validate(state, retained_tokens=2)
    scope.bind_origin(state, tokens=tokens, origin=origin)
    scope.validate_origin(state, expected=origin)
    with pytest.raises(CompatibilityError):
        scope.bind_origin(state, tokens=tokens, origin=origin)
    scope.validate_origin(state, expected=origin)
    with pytest.raises(StateOwnershipError):
        other.validate_origin(state, expected=origin)
    with pytest.raises(StateOwnershipError):
        other.bind_origin(state, tokens=tokens, origin=origin)
    scope.close()
    other.close()
    weights.close()


@pytest.mark.parametrize(
    "field",
    [
        "source_id",
        "revision_id",
        "tokens_sha256",
        "execution_pin_sha256",
        "attestation_sha256",
        "cursor",
    ],
)
def test_canonical_origin_rejects_changed_expected_origin(field: str) -> None:
    weights = StorageWeights()
    scope = weights.scope()
    tokens = (1, 5)
    origin = _replay_origin(tokens)
    state = scope.replay(tokens)
    scope.bind_origin(state, tokens=tokens, origin=origin)
    changed = {
        "source_id": replace(origin, source_id=SourceId("f" * 64)),
        "revision_id": replace(origin, revision_id=RevisionId("f" * 64)),
        "tokens_sha256": replace(origin, tokens_sha256="f" * 64),
        "execution_pin_sha256": replace(origin, execution_pin_sha256="f" * 64),
        "attestation_sha256": replace(origin, attestation_sha256="f" * 64),
        "cursor": replace(origin, cursor=3),
    }[field]
    with pytest.raises(CompatibilityError):
        scope.validate_origin(state, expected=changed)
    scope.validate_origin(state, expected=origin)
    scope.close()
    weights.close()


@pytest.mark.parametrize("mismatch", ["tokens", "replayed", "cursor"])
def test_canonical_origin_binding_checks_actual_replay_and_consumes_attempt(
    mismatch: str,
) -> None:
    weights = StorageWeights()
    scope = weights.scope()
    tokens = (1, 5)
    state = scope.replay(tokens)
    origin = _replay_origin(tokens)
    supplied = (1, 6) if mismatch != "cursor" else tokens
    claimed = (
        _replay_origin(supplied)
        if mismatch == "replayed"
        else replace(origin, cursor=3)
        if mismatch == "cursor"
        else origin
    )
    with pytest.raises(CompatibilityError):
        scope.bind_origin(state, tokens=supplied, origin=claimed)
    assert scope._get(state).origin is None
    with pytest.raises(CompatibilityError):
        scope.bind_origin(state, tokens=tokens, origin=origin)
    scope.close()
    weights.close()


@pytest.mark.parametrize("failure", ["replay", "validation", "stamped-validation"])
def test_canonical_origin_failed_replay_or_validation_cannot_bind(failure: str) -> None:
    weights = StorageWeights()
    scope = weights.scope()
    tokens = (1, 5)
    if failure == "replay":
        weights.fail_at_layer = 5
        with pytest.raises(RuntimeError):
            scope.replay(tokens)
        assert not scope._live
    else:
        state = scope.replay(tokens)
        if failure == "stamped-validation":
            scope.bind_origin(state, tokens=tokens, origin=_replay_origin(tokens))
        with pytest.raises(CompatibilityError):
            scope.validate(state, retained_tokens=3)
        scope.validate(state, retained_tokens=2)
        with pytest.raises(CompatibilityError):
            scope.bind_origin(state, tokens=tokens, origin=_replay_origin(tokens))
        assert scope._get(state).origin is None
    scope.close()
    weights.close()


def test_canonical_origin_unvalidated_allocation_has_no_binding_opportunity() -> None:
    weights = StorageWeights()
    scope = weights.scope()
    allocation = scope._register(2)
    with pytest.raises(CompatibilityError):
        scope.bind_origin(
            allocation.handle, tokens=(1, 5), origin=_replay_origin((1, 5))
        )
    assert allocation.origin is None
    scope.close()
    weights.close()


def test_canonical_origin_fork_and_consume_are_unstamped_and_preserve_parent() -> None:
    weights = StorageWeights()
    scope = weights.scope()
    tokens = (1, 5)
    state = scope.replay(tokens)
    origin = _replay_origin(tokens)
    scope.bind_origin(state, tokens=tokens, origin=origin)
    before = scope.fingerprint(state)
    scratch = scope.fork(state)
    consumed = scope.consume(state, (6,))
    for child, ids in ((scratch, tokens), (consumed, (*tokens, 6))):
        scope.validate(child, retained_tokens=len(ids))
        assert scope._get(child).origin is None
        with pytest.raises(CompatibilityError):
            scope.validate_origin(child, expected=_replay_origin(ids))
        with pytest.raises(CompatibilityError):
            scope.bind_origin(child, tokens=ids, origin=_replay_origin(ids))
    assert scope.answer(scratch, Query("scratch", (6,), 2)) == (7, 7)
    weights.fail_at_layer = 5
    with pytest.raises(RuntimeError):
        scope.consume(state, (7,))
    scope.validate_origin(state, expected=origin)
    assert scope.fingerprint(state) == before
    scope.close()
    weights.close()


@pytest.mark.parametrize("failed", [False, True])
def test_canonical_origin_in_place_mutation_clears_before_forward(
    monkeypatch: pytest.MonkeyPatch, failed: bool
) -> None:
    weights = StorageWeights()
    scope = weights.scope()
    tokens = (1, 5)
    state = scope.replay(tokens)
    origin = _replay_origin(tokens)
    scope.bind_origin(state, tokens=tokens, origin=origin)
    allocation = scope._get(state)
    forward = weights._forward

    def inspect(cache: Cache, ids: tuple[int, ...]) -> Tensor:
        assert allocation.origin is None
        assert allocation.replay_tokens_sha256 is None
        if failed:
            raise RuntimeError("Injected mutation failure")
        return forward(cache, ids)

    monkeypatch.setattr(weights, "_forward", inspect)
    if failed:
        with pytest.raises(RuntimeError):
            scope._advance_scratch(allocation, (6,))
    else:
        scope._advance_scratch(allocation, (6,))
    with pytest.raises(CompatibilityError):
        scope.validate_origin(state, expected=origin)
    with pytest.raises(CompatibilityError):
        scope.bind_origin(state, tokens=tokens, origin=origin)
    scope.close()
    weights.close()


@pytest.mark.parametrize("operation", ["release", "close", "failed-release", "cleanup"])
def test_canonical_origin_cleanup_clears_stamp_even_when_disposal_fails(
    monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    weights = StorageWeights()
    scope = weights.scope()
    tokens = (1, 5)
    state = scope.replay(tokens)
    origin = _replay_origin(tokens)
    scope.bind_origin(state, tokens=tokens, origin=origin)
    allocation = scope._get(state)
    dispose = scope._dispose

    def fail_dispose(owned: _Allocation) -> Never:
        assert owned.origin is None and owned.replay_tokens_sha256 is None
        raise RuntimeError("Injected origin disposal failure")

    if operation in ("failed-release", "cleanup"):
        monkeypatch.setattr(scope, "_dispose", fail_dispose)
        if operation == "cleanup":
            with pytest.raises(BaseExceptionGroup):
                scope._cleanup_failed(allocation, RuntimeError("Primary"))
        else:
            with pytest.raises(RuntimeError):
                scope.release(state)
        with pytest.raises(CompatibilityError):
            scope.validate_origin(state, expected=origin)
        monkeypatch.setattr(scope, "_dispose", dispose)
    elif operation == "close":
        scope.close()
    else:
        scope.release(state)
    assert allocation.origin is None and allocation.replay_tokens_sha256 is None
    scope.close()
    with pytest.raises(StateOwnershipError):
        scope.validate_origin(state, expected=origin)
    weights.close()


def test_scopes_reject_foreign_released_and_forged_handles() -> None:
    weights = StorageWeights()
    first, second = weights.scope(), weights.scope()
    original = first.replay((1,))
    with pytest.raises(StateOwnershipError):
        second.release(original)
    with pytest.raises(StateOwnershipError):
        second.fork(original)
    with pytest.raises(StateOwnershipError):
        weights.close()
    first.release(original)
    with pytest.raises(StateOwnershipError):
        first.consume(original, (5,))
    first.close()
    kept = second.replay((1,))
    second.validate(kept, retained_tokens=1)
    second.close()
    weights.close()


def test_failed_partial_forward_cleans_candidate_and_preserves_parent() -> None:
    weights = StorageWeights()
    scope = weights.scope()
    original = scope.replay((1,))
    fingerprint = scope.fingerprint(original)
    weights.fail_at_layer = 5
    with pytest.raises(RuntimeError):
        scope.consume(original, (7,))
    ledger = scope.ledger()
    assert ledger.live_states == 1
    assert ledger.live_state_bytes == STATE_BYTES
    assert ledger.input_tokens == 1 and ledger.attempted_input_tokens == 2
    assert not ledger.token_counts_exact and ledger.partial_reason
    assert scope.fingerprint(original) == fingerprint
    weights.fail_at_layer = None
    child = scope.consume(original, (7,))
    scope.validate(child, retained_tokens=2)
    scope.close()
    assert scope.ledger().live_state_bytes == 0
    weights.close()


def test_fallible_clone_is_registered_and_cleanup_attempts_every_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    weights = StorageWeights()
    scope = weights.scope()
    original = scope.replay((1,))
    before = scope.fingerprint(original)
    clone = torch.Tensor.clone
    count = 0

    def fail_clone(tensor: Tensor, *args: object, **kwargs: object) -> Tensor:
        nonlocal count
        count += 1
        if count == 3:
            raise RuntimeError("Injected clone allocation failure")
        return clone(tensor)

    monkeypatch.setattr(torch.Tensor, "clone", fail_clone)
    with pytest.raises(RuntimeError):
        scope.fork(original)
    assert scope.ledger().live_states == 1
    assert scope.ledger().live_state_bytes == STATE_BYTES
    monkeypatch.undo()
    assert scope.fingerprint(original) == before
    child = scope.fork(original)
    dispose = scope._dispose
    attempted: list[int] = []

    def fail_first(allocation: object) -> None:
        # Fault injection is confined to storage teardown, not model execution.
        serial = allocation.handle._serial  # type: ignore[attr-defined]
        attempted.append(serial)
        if serial == original._serial:
            raise RuntimeError("Injected release failure")
        dispose(allocation)  # type: ignore[arg-type]

    monkeypatch.setattr(scope, "_dispose", fail_first)
    with pytest.raises(BaseExceptionGroup) as errors:
        scope.close()
    assert len(errors.value.exceptions) == 1
    assert attempted == [original._serial, child._serial]
    assert scope.ledger().live_states == 1
    monkeypatch.undo()
    scope.close()
    scope.close()
    assert scope.ledger().live_states == 0
    weights.close()


def test_rejects_unknown_nonfinite_or_wrong_cursor_state() -> None:
    weights = StorageWeights()
    scope = weights.scope()
    state = scope.replay((1,))
    with pytest.raises(CompatibilityError):
        scope.validate(state, retained_tokens=2)
    cache = scope._get(state).cache
    assert cache is not None
    cache.layers[0].state["new_persistent_field"] = torch.zeros(1)
    with pytest.raises(CompatibilityError):
        scope.fork(state)
    del cache.layers[0].state["new_persistent_field"]
    cache.layers[0].state["recurrent_state"][0, 0, 0, 0] = float("nan")
    with pytest.raises(CompatibilityError):
        scope.validate(state, retained_tokens=1)
    scope.close()
    weights.close()


def test_close_preserves_accounting_failure_and_attempts_every_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    weights = StorageWeights()
    scope = weights.scope()
    scope.replay((1,))
    scope.replay((1, 5))
    owned_bytes = scope._owned_bytes

    def fail_accounting() -> tuple[int, int]:
        raise RuntimeError("Injected accounting failure")

    monkeypatch.setattr(scope, "_owned_bytes", fail_accounting)
    with pytest.raises(BaseExceptionGroup):
        scope.close()
    monkeypatch.setattr(scope, "_owned_bytes", owned_bytes)
    assert scope.ledger().live_states == 0
    assert scope.ledger().live_state_bytes == 0
    scope.close()
    weights.close()


def test_closed_scope_keeps_allocator_window_when_later_scope_resets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    weights = StorageWeights()
    scope = weights.scope()
    state = scope.replay((1,))
    # Device counters can be checked without executing any CUDA kernels.
    weights.device = torch.device("cuda:0")
    for name in (
        "memory_allocated",
        "memory_reserved",
        "max_memory_allocated",
        "max_memory_reserved",
    ):
        monkeypatch.setattr(torch.cuda, name, lambda *args: 1234)
    scope.close()
    frozen = scope.ledger()
    for name in (
        "memory_allocated",
        "memory_reserved",
        "max_memory_allocated",
        "max_memory_reserved",
    ):
        monkeypatch.setattr(torch.cuda, name, lambda *args: 9999)
    assert scope.ledger() == frozen
    scope.release(state)
    weights.device = torch.device("cpu")
    weights.close()


def test_failed_answer_exposes_partial_ids_and_can_release_scratch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from emend.backend import AnswerError

    weights = StorageWeights()
    scope = weights.scope()
    original = scope.replay((1,))
    before = scope.fingerprint(original)
    scratch = scope.fork(original)
    advance = scope._advance_scratch
    calls = 0

    def fail_second(allocation: object, tokens: tuple[int, ...]) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("Injected answer continuation failure")
        advance(allocation, tokens)  # type: ignore[arg-type]

    monkeypatch.setattr(scope, "_advance_scratch", fail_second)
    with pytest.raises(AnswerError) as error:
        scope.answer(scratch, Query("partial", (6,), 128))
    assert error.value.partial_tokens == (7,)
    assert scope.ledger().emitted_tokens == 1
    scope.release(scratch)
    assert scope.fingerprint(original) == before
    scope.close()
    weights.close()


def test_input_allocation_failure_has_backend_error_kind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from emend.backend import BackendError

    weights = StorageWeights()

    def oom(*args: object, **kwargs: object) -> Tensor:
        raise torch.cuda.OutOfMemoryError("Injected input allocation failure")

    monkeypatch.setattr(torch, "tensor", oom)
    with pytest.raises(BackendError) as error:
        FrozenModel._forward(weights, Cache(), (1,))
    assert error.value.kind == "oom"
    assert isinstance(error.value.__cause__, torch.cuda.OutOfMemoryError)
    weights.close()


def test_failed_forward_preserves_a_second_accounting_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    weights = StorageWeights()
    scope = weights.scope()
    primary, accounting = RuntimeError("Forward"), RuntimeError("Accounting")

    def fail_forward(cache: Cache, tokens: tuple[int, ...]) -> Never:
        raise primary

    def fail_accounting() -> Never:
        raise accounting

    monkeypatch.setattr(weights, "_forward", fail_forward)
    monkeypatch.setattr(scope, "_record_peak", fail_accounting)
    with pytest.raises(BaseExceptionGroup) as errors:
        scope.replay((1,))
    assert errors.value.exceptions == (primary, accounting)
    monkeypatch.undo()
    assert scope.ledger().live_states == 0
    scope.close()
    weights.close()


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_load_failure_retains_primary_and_any_cleanup_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cleanup_fails: bool
) -> None:
    import fla.models.gated_deltanet.modeling_gated_deltanet as modeling
    import safetensors.torch

    import emend.backend as backend

    class Body(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embeddings = torch.nn.Embedding(1, 1)

    class TinyModel(torch.nn.Module):
        def __init__(self, config: object) -> None:
            super().__init__()
            self.model = Body()
            self.lm_head = torch.nn.Linear(1, 1, bias=False)

        def tie_weights(self) -> None:
            self.lm_head.weight = self.model.embeddings.weight

    primary = torch.cuda.OutOfMemoryError("Injected load failure")
    cleanup = RuntimeError("Injected cleanup failure")
    cleaned: list[bool] = []

    def fail_move(*args: object, **kwargs: object) -> Never:
        raise primary

    def dispose(*args: object, **kwargs: object) -> None:
        cleaned.append(True)
        if cleanup_fails:
            raise cleanup

    (tmp_path / "config.json").write_text("{}")
    converted = {
        name: torch.ones(1, 1, dtype=torch.bfloat16)
        for name in ("model.embeddings.weight", "lm_head.weight")
    }
    digests = {
        "model.safetensors": backend.WEIGHTS_SHA256,
        "config.json": backend.CONFIG_SHA256,
        "tokenizer.json": backend.TOKENIZER_SHA256,
    }
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(
        importlib.metadata,
        "distribution",
        lambda name: SimpleNamespace(
            read_text=lambda filename: json.dumps(
                {"vcs_info": {"commit_id": backend.FLA_REVISION}}
            )
        ),
    )
    monkeypatch.setattr(
        backend, "file_digest", lambda path: digests.get(path.name, "test")
    )
    monkeypatch.setattr(safetensors.torch, "load_file", lambda *args, **kwargs: {})
    monkeypatch.setattr(backend, "convert_checkpoint", lambda source: (converted, []))
    monkeypatch.setattr(modeling, "GatedDeltaNetForCausalLM", TinyModel)
    monkeypatch.setattr(TinyModel, "to", fail_move)
    monkeypatch.setattr(TinyModel, "to_empty", dispose)
    if cleanup_fails:
        with pytest.raises(BaseExceptionGroup) as errors:
            FrozenModel.load(tmp_path)
        assert errors.value.exceptions == (primary, cleanup)
    else:
        with pytest.raises(backend.BackendError) as error:
            FrozenModel.load(tmp_path)
        assert error.value.kind == "oom" and error.value.__cause__ is primary
    assert cleaned == [True]


@pytest.mark.parametrize("kind", ["oom", "device"])
def test_grouped_answer_forward_failure_keeps_partial_ids_and_unsafe_kind(
    monkeypatch: pytest.MonkeyPatch, kind: Literal["oom", "device"]
) -> None:
    from emend import study
    from emend.backend import AnswerError, BackendError

    weights = StorageWeights()
    scope = weights.scope()
    original = scope.replay((1,))
    before = scope.fingerprint(original)
    scratch = scope.fork(original)
    forward = weights._forward
    calls = 0
    primary = BackendError("Injected unsafe forward", kind=kind)
    accounting = RuntimeError("Injected accounting failure")

    def fail_second(cache: Cache, tokens: tuple[int, ...]) -> Tensor:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise primary
        return forward(cache, tokens)

    peak = scope._record_peak

    def fail_peak() -> None:
        if calls == 2:
            raise accounting
        peak()

    monkeypatch.setattr(weights, "_forward", fail_second)
    monkeypatch.setattr(scope, "_record_peak", fail_peak)
    with pytest.raises(AnswerError) as caught:
        scope.answer(scratch, Query("grouped", (6,), 128))
    assert caught.value.partial_tokens == (7,)
    cause = caught.value.__cause__
    assert isinstance(cause, BaseExceptionGroup)
    assert cause.exceptions == (primary, accounting)
    errors = study._errors(caught.value, "ask.answer")
    assert [error.kind for error in errors] == [kind, "backend"]
    assert study._unsafe(errors)
    monkeypatch.undo()
    scope.release(scratch)
    assert scope.fingerprint(original) == before
    scope.close()
    assert scope.ledger().live_state_bytes == 0
    weights.close()


@pytest.mark.parametrize("grouped", [False, True])
def test_interrupted_answer_retains_emitted_ids_and_original_interrupt(
    monkeypatch: pytest.MonkeyPatch, grouped: bool
) -> None:
    from emend import study

    weights = StorageWeights()
    scope = weights.scope()
    original = scope.replay((1,))
    before = scope.fingerprint(original)
    scratch = scope.fork(original)
    forward = weights._forward
    calls = 0
    interrupt = KeyboardInterrupt()
    accounting = RuntimeError("Injected interruption accounting failure")

    def fail_second(cache: Cache, tokens: tuple[int, ...]) -> Tensor:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise interrupt
        return forward(cache, tokens)

    peak = scope._record_peak

    def fail_peak() -> None:
        if grouped and calls == 2:
            raise accounting
        peak()

    monkeypatch.setattr(weights, "_forward", fail_second)
    monkeypatch.setattr(scope, "_record_peak", fail_peak)
    with pytest.raises(BaseExceptionGroup if grouped else KeyboardInterrupt) as caught:
        scope.answer(scratch, Query("interrupted", (6,), 128))
    if grouped:
        assert isinstance(caught.value, BaseExceptionGroup)
        assert caught.value.exceptions == (interrupt, accounting)
    else:
        assert caught.value is interrupt
    assert study._partial_tokens(caught.value) == (7,)
    errors = study._errors(caught.value, "ask.answer")
    assert [error.kind for error in errors] == (
        ["interrupted", "backend"] if grouped else ["interrupted"]
    )
    assert study._unsafe(errors)
    monkeypatch.undo()
    assert scope.ledger().emitted_tokens == 1
    scope.release(scratch)
    assert scope.fingerprint(original) == before
    scope.close()
    assert scope.ledger().live_state_bytes == 0
    weights.close()


def test_graph_leases_keep_snapshots_readouts_and_other_scopes_independent(
    graph_host: None,
) -> None:
    weights = GraphWeights()
    scope, other = _graph_scope(weights), _graph_scope(weights)
    eager = weights._eager_token_scope()
    original = scope.replay((1,))
    reference = eager.replay((1,))
    before = scope.fingerprint(original)
    readout = scope.read_logits(original)
    assert scope._graph is None and scope.ledger().preparation_input_tokens == 0
    branch = scope.consume(original, (3, 4, 5))
    expected = eager.consume(reference, (3, 4, 5))
    assert scope.fingerprint(branch) == eager.fingerprint(expected)
    branch_before = scope.fingerprint(branch)
    branch_readout = scope._get(branch).logits
    assert branch_readout is not None
    kept_readout = branch_readout.clone()
    scratch = scope.fork(original)
    eager_scratch = eager.fork(reference)
    query = Query("graph", (8, 9), 4)
    assert scope.answer(scratch, query) == eager.answer(eager_scratch, query)
    assert scope.fingerprint(scratch) == eager.fingerprint(eager_scratch)
    assert scope.fingerprint(original) == before
    assert scope.fingerprint(branch) == branch_before
    assert torch.equal(readout, scope.read_logits(original))
    assert torch.equal(branch_readout, kept_readout)
    other_state = other.replay((1, 8, 9))
    assert other_state.cursor == 3
    assert scope.fingerprint(branch) == branch_before
    assert len(_state_pointers(scope)) == 288
    assert _state_pointers(scope).isdisjoint(_state_pointers(other))
    assert scope._graph is not None and other._graph is not None
    assert scope._graph.pool != other._graph.pool
    assert scope._graph.state_pool != other._graph.state_pool
    assert scope._graph.pool != scope._graph.state_pool
    assert {t.data_ptr() for t in scope._graph.static}.isdisjoint(
        _state_pointers(scope)
    )
    ledger = scope.ledger()
    assert ledger.workspace_imports == ledger.workspace_exports == 2
    assert ledger.logical_input_tokens == ledger.logical_attempted_input_tokens == 9
    assert (
        ledger.preparation_input_tokens
        == ledger.preparation_attempted_input_tokens
        == 4
    )
    assert ledger.input_tokens == ledger.attempted_input_tokens == 13
    assert ledger.token_counts_exact
    assert ledger.preparation_wall_ns >= ledger.preparation_reset_wall_ns > 0
    assert [
        (row["stage"], row["input_tokens"], row["status"])
        for row in ledger.preparation_events
    ] == [
        ("warmup-1", 1, "completed"),
        ("warmup-2", 1, "completed"),
        ("warmup-3", 1, "completed"),
        ("capture-recording", 0, "completed"),
        ("capture-validation", 1, "completed"),
    ]
    assert ledger.live_workspace_bytes > STATE_BYTES
    assert ledger.live_graphs == 2 and ledger.graph_intermediate_bytes is None
    event_wall = 0
    for row in ledger.preparation_events:
        wall = row["wall_ns"]
        assert isinstance(wall, int) and wall >= 0
        event_wall += wall
    assert event_wall + ledger.preparation_reset_wall_ns <= ledger.preparation_wall_ns
    assert ledger.live_state_bytes >= 4 * STATE_BYTES
    assert ledger.live_readout_bytes == 4 * kept_readout.untyped_storage().nbytes()
    for current in (scope, other, eager):
        current.close()
        current.close()
        closed = current.ledger()
        assert (
            closed.live_states
            == closed.live_state_bytes
            == closed.live_readout_bytes
            == 0
        )
        assert closed.live_workspace_bytes == closed.live_graphs == 0
        if current._graph is not None:
            assert current._graph.closed and current._graph.pool is None
            assert current._graph.state_pool is current._graph.state_graph is None
            assert current._graph.cache is current._graph.graph is None
            assert not tuple(current._graph.tensors())
    weights.close()


@pytest.mark.parametrize("stage", ["capture", "import", "export", "clone"])
def test_graph_failures_register_storage_preserve_parents_and_poison_workspace(
    graph_host: None,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
) -> None:
    weights = GraphWeights()
    scope = _graph_scope(weights)
    original = scope.replay((1,))
    before = scope.fingerprint(original)
    if stage == "import":
        scope.consume(original, (4,))
    failure = RuntimeError(f"Injected graph {stage}")
    method = {"capture": "_capture", "import": "enter", "export": "export"}.get(stage)
    observed: list[int] = []

    def fail(workspace: _TokenGraph, *args: object) -> Never:
        assert scope._graph is workspace and scope._leased
        observed.append(scope.ledger().live_workspace_bytes)
        raise failure

    if method is not None:
        monkeypatch.setattr(_TokenGraph, method, fail)
    else:
        clone = torch.Tensor.clone

        def fail_clone(tensor: Tensor, *args: object, **kwargs: object) -> Tensor:
            workspace = scope._graph
            if workspace is not None and len(workspace.partial) == 2:
                assert scope._leased
                observed.append(scope.ledger().live_workspace_bytes)
                raise failure
            return clone(tensor)

        monkeypatch.setattr(torch.Tensor, "clone", fail_clone)
    with pytest.raises(RuntimeError) as caught:
        scope.consume(original, (5, 6))
    assert caught.value is failure and observed[0] > 0
    assert scope.fingerprint(original) == before
    ledger = scope.ledger()
    assert ledger.live_states == (2 if stage == "import" else 1)
    assert ledger.live_workspace_bytes == ledger.live_graphs == 0
    assert scope._graph is not None and scope._graph.failed and scope._graph.closed
    with pytest.raises(StateOwnershipError):
        scope.consume(original, (7,))
    if stage in ("capture", "clone"):
        assert not ledger.token_counts_exact and ledger.partial_reason
    if stage == "capture":
        assert (
            ledger.preparation_input_tokens
            == ledger.preparation_attempted_input_tokens
            == 3
        )
        assert ledger.input_tokens == ledger.attempted_input_tokens == 4
    monkeypatch.undo()
    # Restore the CPU synchronization hook after removing fault injection.
    monkeypatch.setattr(weights, "synchronize", lambda: None)
    scope.close()
    assert scope.ledger().live_state_bytes == scope.ledger().live_readout_bytes == 0
    weights.close()


def test_graph_lease_rejects_overlap_foreign_and_released_handles(
    graph_host: None,
) -> None:
    weights = GraphWeights()
    scope, other = _graph_scope(weights), _graph_scope(weights)
    original = scope.replay((1,))
    foreign = other.replay((1,))
    with pytest.raises(StateOwnershipError):
        with scope._lease(other._get(foreign), 5):
            pytest.fail("A foreign allocation entered the workspace")
    with scope._lease(scope._get(original), 5):
        with pytest.raises(StateOwnershipError):
            with scope._lease(scope._get(original), 6):
                pytest.fail("An overlapping lease was accepted")
        with pytest.raises(StateOwnershipError):
            scope.fork(original)
        with pytest.raises(StateOwnershipError):
            scope.release(original)
        with pytest.raises(StateOwnershipError):
            scope.close()
        with pytest.raises(StateOwnershipError):
            weights.close()
    scope.release(original)
    with pytest.raises(StateOwnershipError):
        scope.consume(original, (6,))
    scope.close()
    other.close()
    weights.close()


@pytest.mark.parametrize("field", ["shape", "dtype", "alias", "metadata"])
def test_graph_boundary_keeps_complete_layout_and_ownership_checks(
    graph_host: None,
    field: str,
) -> None:
    weights = GraphWeights()
    scope = _graph_scope(weights)
    original = scope.replay((1, 5))
    workspace = scope._graph
    assert workspace is not None and workspace.cache is not None
    layer = workspace.cache.layers[0]
    if field == "shape":
        layer.state["recurrent_state"] = torch.zeros(1)
    elif field == "dtype":
        layer.state["recurrent_state"] = layer.state["recurrent_state"].to(
            torch.bfloat16
        )
    elif field == "metadata":
        layer.extra_persistent_value = 1
    else:
        source = scope._get(original).cache
        assert source is not None
        layer.state["recurrent_state"] = source.layers[0].state["recurrent_state"]
    with pytest.raises(CompatibilityError if field != "alias" else StateOwnershipError):
        workspace.validate_boundary()
    scope.close()
    weights.close()


def test_graph_query_state_rejection_waits_for_existing_ingestion_boundary(
    graph_host: None,
) -> None:
    weights = GraphWeights()
    scope = _graph_scope(weights)
    original = scope.replay((1, 5))
    scratch = scope.fork(original)
    # The first query token is nonfinite, then the second restores finite state.
    weights.model.bad_state.add(weights.model.calls + 1)
    before = scope.ledger()
    assert scope.answer(scratch, Query("boundary", (8, 9), 1)) == (7,)
    after = scope.ledger()
    assert after.input_tokens - before.input_tokens == 2
    assert after.attempted_input_tokens - before.attempted_input_tokens == 2
    assert after.token_counts_exact and scratch.cursor == 4
    scope.close()
    weights.close()


def test_graph_state_reductions_run_only_during_preparation_and_at_boundaries(
    graph_host: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    weights = GraphWeights()
    scope = _graph_scope(weights)
    finite = torch.isfinite
    checks: list[int] = []
    captures: list[bool] = []
    capture = _TokenGraph._capture

    def record_finite(tensor: Tensor) -> Tensor:
        workspace = scope._graph
        if workspace is not None and any(tensor is field for field in workspace.static):
            checks.append(weights.model.calls)
        return finite(tensor)

    def record_capture(workspace: _TokenGraph, *, validation: bool = False) -> None:
        captures.append(validation)
        assert workspace.scope._preparation_events[-1] == {
            "stage": "capture-recording",
            "input_tokens": 0,
            "status": "attempted",
        }
        capture(workspace, validation=validation)

    monkeypatch.setattr(torch, "isfinite", record_finite)
    monkeypatch.setattr(_TokenGraph, "_capture", record_capture)
    original = scope.replay((1, 5, 6, 7))
    # Warmup, capture and initialization read restored state without model input.
    # The next reduction observes the final logical replay token.
    assert captures == [False, True]
    assert checks == [4] * (3 * 96) + [8] * 96
    workspace = scope._graph
    assert workspace is not None
    assert all(
        tensor is not None
        for tensor in (
            workspace.ids,
            workspace.logits,
            workspace.finite,
            workspace.state_finite,
        )
    )
    assert scope.ledger().live_workspace_bytes == STATE_BYTES + sum(
        tensor.untyped_storage().nbytes()
        for tensor in (
            *workspace.recurrences,
            workspace.ids,
            workspace.logits,
            workspace.finite,
            workspace.state_finite,
        )
        if tensor is not None
    )
    checks.clear()
    scope.consume(original, (8, 9))
    assert checks == [10] * 96
    checks.clear()
    scratch = scope.fork(original)
    assert scope.answer(scratch, Query("boundaries", (8, 9), 3)) == (7, 7, 7)
    assert checks == [12] * 96 + [13] * 96 + [14] * 96
    assert scope.ledger().preparation_input_tokens == 4
    scope.close()
    weights.close()


@pytest.mark.parametrize("boundary", ["replay", "query", "feedback"])
@pytest.mark.parametrize("field", ["recurrent", "convolution"])
def test_graph_terminal_state_nan_rejects_at_existing_boundary_with_input_credit(
    graph_host: None,
    boundary: str,
    field: str,
) -> None:
    from emend.backend import AnswerError

    weights = GraphWeights()
    scope = _graph_scope(weights)
    original = scope.replay((1, 5))
    before = scope.fingerprint(original)
    bad = weights.model.bad_state if field == "recurrent" else weights.model.bad_conv
    bad.add(weights.model.calls + 2)
    scratch = scope.fork(original) if boundary != "replay" else None
    baseline = scope.ledger()
    if boundary == "replay":
        with pytest.raises(CompatibilityError, match="Nonfinite persistent state"):
            scope.consume(original, (8, 9))
    else:
        assert scratch is not None
        with pytest.raises(AnswerError) as caught:
            scope.answer(
                scratch,
                Query("terminal", (8, 9) if boundary == "query" else (8,), 128),
            )
        assert caught.value.partial_tokens == (() if boundary == "query" else (7,))
        assert isinstance(caught.value.__cause__, CompatibilityError)
    after = scope.ledger()
    assert after.input_tokens - baseline.input_tokens == 2
    assert after.attempted_input_tokens - baseline.attempted_input_tokens == 2
    assert after.token_counts_exact
    assert after.live_workspace_bytes == after.live_graphs == 0
    assert scope._graph is not None and scope._graph.failed
    assert scope.fingerprint(original) == before
    scope.close()
    weights.close()


def test_graph_query_invalid_logits_reject_before_input_credit(
    graph_host: None,
) -> None:
    from emend.backend import AnswerError

    weights = GraphWeights()
    scope = _graph_scope(weights)
    original = scope.replay((1, 5))
    before = scope.fingerprint(original)
    scratch = scope.fork(original)
    weights.model.bad_logits.add(weights.model.calls + 1)
    baseline = scope.ledger()
    with pytest.raises(AnswerError) as caught:
        scope.answer(scratch, Query("invalid-logits", (8, 9), 1))
    assert caught.value.partial_tokens == ()
    assert isinstance(caught.value.__cause__, CompatibilityError)
    after = scope.ledger()
    assert after.input_tokens == baseline.input_tokens
    assert after.attempted_input_tokens - baseline.attempted_input_tokens == 1
    assert not after.token_counts_exact
    assert after.live_workspace_bytes == after.live_graphs == 0
    assert scope.fingerprint(original) == before
    scope.close()
    weights.close()


@pytest.mark.parametrize("boundary", ["replay", "query", "feedback"])
@pytest.mark.parametrize("kind", ["oom", "device", "synchronization", "interrupt"])
def test_graph_validation_replay_failure_keeps_completed_inputs_and_unsafe_kind(
    graph_host: None,
    monkeypatch: pytest.MonkeyPatch,
    boundary: str,
    kind: str,
) -> None:
    from emend import study
    from emend.backend import AnswerError, BackendError

    weights = GraphWeights()
    scope = _graph_scope(weights)
    original = scope.replay((1, 5))
    before = scope.fingerprint(original)
    workspace = scope._graph
    assert workspace is not None and workspace.state_graph is not None
    primary: BaseException
    if kind == "oom":
        primary = torch.cuda.OutOfMemoryError("Injected validation OOM")
    elif kind == "device":
        primary = RuntimeError("Injected CUDA validation failure")
    elif kind == "synchronization":
        primary = BackendError(
            "Injected validation synchronization", kind="synchronization"
        )
    else:
        primary = KeyboardInterrupt()
    replay = workspace.state_graph.replay
    calls = 0

    def fail_validation() -> None:
        nonlocal calls
        calls += 1
        if calls == (2 if boundary == "feedback" else 1):
            raise primary
        replay()  # type: ignore[no-untyped-call]

    monkeypatch.setattr(workspace.state_graph, "replay", fail_validation)
    scratch = scope.fork(original) if boundary != "replay" else None
    baseline = scope.ledger()
    expected_error = (
        KeyboardInterrupt
        if kind == "interrupt"
        else (BackendError if boundary == "replay" else AnswerError)
    )
    with pytest.raises(expected_error) as caught:
        if boundary == "replay":
            scope.consume(original, (8, 9))
        else:
            assert scratch is not None
            scope.answer(
                scratch,
                Query(
                    "validation-failure", (8, 9) if boundary == "query" else (8,), 128
                ),
            )
    if kind == "interrupt":
        assert caught.value is primary
    if boundary != "replay":
        assert study._partial_tokens(caught.value) == (
            (7,) if boundary == "feedback" else ()
        )
    errors = study._errors(caught.value, "validation")
    assert [error.kind for error in errors] == [
        "interrupted" if kind == "interrupt" else kind
    ]
    assert study._unsafe(errors)
    classified = (
        caught.value.__cause__
        if isinstance(caught.value, AnswerError)
        else caught.value
    )
    if kind in ("oom", "device"):
        assert isinstance(classified, BackendError)
        assert classified.kind == kind and classified.__cause__ is primary
    after = scope.ledger()
    assert after.input_tokens - baseline.input_tokens == 2
    assert after.attempted_input_tokens - baseline.attempted_input_tokens == 2
    assert after.token_counts_exact and after.partial_reason is None
    assert workspace.failed and workspace.closed
    assert after.live_workspace_bytes == after.live_graphs == 0
    assert scope.fingerprint(original) == before
    with pytest.raises(StateOwnershipError):
        scope.consume(original, (6,))
    scope.close()
    weights.close()


@pytest.mark.parametrize("stage", ["warmup", "capture", "initialization"])
def test_graph_validation_preparation_failure_adds_no_model_inputs(
    graph_host: None,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
) -> None:
    weights = GraphWeights()
    scope = _graph_scope(weights)
    original = scope.replay((1,))
    before = scope.fingerprint(original)
    primary = RuntimeError(f"Injected validation {stage}")
    finite_body = _TokenGraph._finite_body
    capture = _TokenGraph._capture
    reductions = 0
    resets: list[bool] = []

    def fail_initialization() -> Never:
        raise primary

    def fail_reduction(workspace: _TokenGraph) -> None:
        nonlocal reductions
        reductions += 1
        if reductions == (1 if stage == "warmup" else 2) and stage != "initialization":
            raise primary
        finite_body(workspace)

    def record_capture(workspace: _TokenGraph, *, validation: bool = False) -> None:
        try:
            capture(workspace, validation=validation)
        finally:
            graph = workspace.state_graph if validation else workspace.graph
            assert graph is not None
            reset = graph.reset

            def record_reset() -> None:
                resets.append(validation)
                reset()  # type: ignore[no-untyped-call]

            monkeypatch.setattr(graph, "reset", record_reset)
        if validation and stage == "initialization":
            monkeypatch.setattr(graph, "replay", fail_initialization)

    monkeypatch.setattr(_TokenGraph, "_finite_body", fail_reduction)
    monkeypatch.setattr(_TokenGraph, "_capture", record_capture)
    with pytest.raises(RuntimeError) as caught:
        scope.consume(original, (5,))
    assert caught.value is primary
    assert weights.model.calls == 4
    assert resets == ([False] if stage == "warmup" else [False, True])
    assert scope.fingerprint(original) == before
    ledger = scope.ledger()
    assert ledger.input_tokens == ledger.attempted_input_tokens == 4
    assert (
        ledger.preparation_input_tokens
        == ledger.preparation_attempted_input_tokens
        == 3
    )
    assert ledger.logical_input_tokens == ledger.logical_attempted_input_tokens == 1
    assert not ledger.token_counts_exact and ledger.partial_reason
    assert ledger.preparation_events[-1]["stage"] == "capture-recording"
    assert ledger.preparation_events[-1]["status"] == "attempted"
    assert ledger.preparation_events[-1]["input_tokens"] == 0
    assert ledger.live_graphs == ledger.live_workspace_bytes == 0
    scope.close()
    weights.close()


@pytest.mark.parametrize("failed_graphs", ["model", "validation", "both"])
def test_graph_close_attempts_both_resets_and_retains_buffers_until_retry(
    graph_host: None,
    monkeypatch: pytest.MonkeyPatch,
    failed_graphs: str,
) -> None:
    weights = GraphWeights()
    scope = _graph_scope(weights)
    scope.replay((1, 5))
    workspace = scope._graph
    assert workspace is not None
    assert workspace.graph is not None and workspace.state_graph is not None
    graphs = (workspace.graph, workspace.state_graph)
    pools = (workspace.pool, workspace.state_pool)
    tensors = tuple(workspace.tensors())
    readouts = tuple(workspace.tensors(readout=True))
    cache, stream = workspace.cache, workspace.stream
    baseline = scope.ledger().live_workspace_bytes
    failures = (RuntimeError("Model reset"), RuntimeError("Validation reset"))
    selected = (
        failed_graphs in ("model", "both"),
        failed_graphs in ("validation", "both"),
    )
    attempted: list[int] = []

    def reset_model() -> None:
        attempted.append(0)
        if selected[0]:
            raise failures[0]

    def reset_validation() -> None:
        attempted.append(1)
        if selected[1]:
            raise failures[1]

    monkeypatch.setattr(graphs[0], "reset", reset_model)
    monkeypatch.setattr(graphs[1], "reset", reset_validation)
    with pytest.raises(BaseExceptionGroup) as caught:
        scope.close()
    assert tuple(_leaves(caught.value)) == tuple(
        failure for failure, failed in zip(failures, selected, strict=True) if failed
    )
    assert attempted == [0, 1]
    assert scope in weights._scopes and not scope._closed and not workspace.closed
    assert workspace.cache is cache and workspace.stream is stream
    assert all(a is b for a, b in zip(workspace.tensors(), tensors, strict=True))
    assert all(
        a is b for a, b in zip(workspace.tensors(readout=True), readouts, strict=True)
    )
    assert workspace.graph is (graphs[0] if selected[0] else None)
    assert workspace.state_graph is (graphs[1] if selected[1] else None)
    assert workspace.pool == (pools[0] if selected[0] else None)
    assert workspace.state_pool == (pools[1] if selected[1] else None)
    assert scope.ledger().live_workspace_bytes == baseline
    assert scope.ledger().live_graphs == sum(selected)
    with pytest.raises(StateOwnershipError):
        weights.close()
    monkeypatch.setattr(graphs[0], "reset", lambda: attempted.append(0))
    monkeypatch.setattr(graphs[1], "reset", lambda: attempted.append(1))
    scope.close()
    assert attempted[2:] == [index for index, failed in enumerate(selected) if failed]
    assert scope._closed and scope not in weights._scopes
    assert workspace.closed and workspace.graph is workspace.state_graph is None
    assert workspace.pool is workspace.state_pool is None
    assert not tuple(workspace.tensors()) and not tuple(workspace.tensors(readout=True))
    assert workspace.cache is workspace.stream is None
    assert scope.ledger().live_graphs == scope.ledger().live_workspace_bytes == 0
    weights.close()


def test_graph_validation_failure_preserves_ordered_cleanup_errors_and_partial_ids(
    graph_host: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from emend import study
    from emend.backend import AnswerError

    weights = GraphWeights()
    scope = _graph_scope(weights)
    original = scope.replay((1, 5))
    before = scope.fingerprint(original)
    scratch = scope.fork(original)
    workspace = scope._graph
    assert workspace is not None
    assert workspace.graph is not None and workspace.state_graph is not None
    replay = workspace.state_graph.replay
    primary = RuntimeError("Injected CUDA validation replay")
    sync = RuntimeError("Cleanup synchronize")
    model_reset = RuntimeError("Cleanup model reset")
    state_reset = RuntimeError("Cleanup validation reset")
    calls = 0

    def fail_feedback() -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise primary
        replay()  # type: ignore[no-untyped-call]

    def fail_sync() -> Never:
        raise sync

    def fail_model_reset() -> Never:
        raise model_reset

    def fail_state_reset() -> Never:
        raise state_reset

    monkeypatch.setattr(workspace.state_graph, "replay", fail_feedback)
    monkeypatch.setattr(workspace.graph, "reset", fail_model_reset)
    monkeypatch.setattr(workspace.state_graph, "reset", fail_state_reset)
    monkeypatch.setattr(weights, "synchronize", fail_sync)
    baseline = scope.ledger()
    with pytest.raises(AnswerError) as caught:
        scope.answer(scratch, Query("ordered-validation", (8,), 128))
    assert caught.value.partial_tokens == (7,)
    assert caught.value.__cause__ is not None
    leaves = tuple(_leaves(caught.value.__cause__))
    assert leaves[0].__cause__ is primary
    assert leaves[1:] == (sync, model_reset, state_reset)
    errors = study._errors(caught.value, "validation")
    assert [error.kind for error in errors] == [
        "device",
        "backend",
        "backend",
        "backend",
    ]
    assert study._unsafe(errors)
    after = scope.ledger()
    assert after.input_tokens - baseline.input_tokens == 2
    assert after.attempted_input_tokens - baseline.attempted_input_tokens == 2
    assert after.token_counts_exact and after.live_graphs == 2
    assert workspace.failed and not workspace.closed
    assert scope.fingerprint(original) == before
    monkeypatch.undo()
    monkeypatch.setattr(weights, "synchronize", lambda: None)
    scope.close()
    assert scope.ledger().live_workspace_bytes == scope.ledger().live_graphs == 0
    weights.close()


@pytest.mark.parametrize("failure", ["state", "logits", "interrupt", "forward"])
def test_graph_feedback_failures_preserve_partial_ids_and_input_counts(
    graph_host: None,
    failure: str,
) -> None:
    from emend import study
    from emend.backend import AnswerError

    weights = GraphWeights()
    scope = _graph_scope(weights)
    original = scope.replay((1, 5))
    before = scope.fingerprint(original)
    scratch = scope.fork(original)
    fail_at = weights.model.calls + 2
    interrupt = KeyboardInterrupt()
    if failure == "state":
        weights.model.bad_state.add(fail_at)
    elif failure == "logits":
        weights.model.bad_logits.add(fail_at)
    else:
        weights.model.fail_at = fail_at
        if failure == "interrupt":
            weights.model.failure = interrupt
    baseline = scope.ledger()
    with pytest.raises(
        KeyboardInterrupt if failure == "interrupt" else AnswerError
    ) as caught:
        scope.answer(scratch, Query("feedback", (8,), 128))
    assert study._partial_tokens(caught.value) == (7,)
    if failure == "interrupt":
        assert caught.value is interrupt
    after = scope.ledger()
    assert after.emitted_tokens - baseline.emitted_tokens == 1
    assert after.attempted_input_tokens - baseline.attempted_input_tokens == 2
    assert after.input_tokens - baseline.input_tokens == (
        2 if failure == "state" else 1
    )
    assert after.token_counts_exact == (failure == "state")
    assert scope.fingerprint(original) == before
    assert after.live_workspace_bytes == after.live_graphs == 0
    with pytest.raises(StateOwnershipError):
        scope.consume(original, (5,))
    scope.release(scratch)
    scope.close()
    weights.close()


def test_graph_failed_warmup_counts_unknown_completion_and_restores_before_cleanup(
    graph_host: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    weights = GraphWeights()
    scope = _graph_scope(weights)
    original = scope.replay((1,))
    before = scope.fingerprint(original)
    weights.model.fail_at = weights.model.calls + 2
    restored: list[bool] = []
    close = _TokenGraph.close

    def inspect_close(workspace: _TokenGraph) -> None:
        assert workspace.cache is not None
        restored.append(
            workspace.cursor == original.cursor
            and all(
                layer.get_seq_length() == original.cursor
                for layer in workspace.cache.layers
            )
        )
        assert all(
            torch.equal(tensor, torch.ones_like(tensor)) for tensor in workspace.static
        )
        close(workspace)

    monkeypatch.setattr(_TokenGraph, "close", inspect_close)
    with pytest.raises(RuntimeError):
        scope.consume(original, (5,))
    ledger = scope.ledger()
    assert restored == [True]
    assert (
        ledger.preparation_attempted_input_tokens == 2
        and ledger.preparation_input_tokens == 1
    )
    assert ledger.attempted_input_tokens == 3 and ledger.input_tokens == 2
    assert not ledger.token_counts_exact and ledger.partial_reason
    assert scope.fingerprint(original) == before
    monkeypatch.setattr(_TokenGraph, "close", close)
    scope.close()
    weights.close()


def test_graph_preparation_reset_failure_retains_known_forward_counts(
    graph_host: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    weights = GraphWeights()
    scope = _graph_scope(weights)
    original = scope.replay((1,))
    reset = _TokenGraph._reset_preparation
    calls = 0

    def fail_final(workspace: _TokenGraph, source: Cache) -> None:
        nonlocal calls
        calls += 1
        reset(workspace, source)
        if calls == 5:
            raise RuntimeError("Injected final restoration bookkeeping")

    monkeypatch.setattr(_TokenGraph, "_reset_preparation", fail_final)
    with pytest.raises(RuntimeError):
        scope.consume(original, (5,))
    ledger = scope.ledger()
    assert (
        ledger.preparation_attempted_input_tokens
        == ledger.preparation_input_tokens
        == 4
    )
    assert ledger.attempted_input_tokens == ledger.input_tokens == 5
    assert ledger.logical_input_tokens == ledger.logical_attempted_input_tokens == 1
    assert not ledger.token_counts_exact and ledger.partial_reason
    assert ledger.live_workspace_bytes == ledger.live_graphs == 0
    scope.close()
    weights.close()


def test_graph_execution_and_ordered_cleanup_failures_keep_live_workspace_owned(
    graph_host: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    weights = GraphWeights()
    scope = _graph_scope(weights)
    original = scope.replay((1, 5))
    workspace = scope._graph
    assert workspace is not None and workspace.graph is not None
    primary = RuntimeError("Injected execution failure")
    synchronization = RuntimeError("Injected synchronization cleanup failure")
    reset_failure = RuntimeError("Injected graph reset failure")
    release_failure = RuntimeError("Injected candidate release failure")

    def fail_replay() -> Never:
        raise primary

    def fail_synchronize() -> Never:
        raise synchronization

    def fail_reset() -> Never:
        raise reset_failure

    dispose = scope._dispose

    def fail_candidate(allocation: object) -> None:
        if allocation.handle is not original:  # type: ignore[attr-defined]
            raise release_failure
        dispose(allocation)  # type: ignore[arg-type]

    monkeypatch.setattr(workspace.graph, "replay", fail_replay)
    monkeypatch.setattr(workspace.graph, "reset", fail_reset)
    monkeypatch.setattr(weights, "synchronize", fail_synchronize)
    monkeypatch.setattr(scope, "_dispose", fail_candidate)
    with pytest.raises(BaseExceptionGroup) as caught:
        scope.consume(original, (6,))
    assert tuple(_leaves(caught.value)) == (
        primary,
        synchronization,
        reset_failure,
        release_failure,
    )
    assert scope in weights._scopes and scope.ledger().live_workspace_bytes > 0
    with pytest.raises(BaseExceptionGroup) as closing:
        scope.close()
    assert tuple(_leaves(closing.value)) == (
        synchronization,
        reset_failure,
        release_failure,
    )
    assert original._serial not in scope._live
    assert not scope._closed and scope in weights._scopes
    with pytest.raises(StateOwnershipError):
        weights.close()
    monkeypatch.undo()
    monkeypatch.setattr(weights, "synchronize", lambda: None)
    scope.close()
    assert scope._closed and scope not in weights._scopes
    assert scope.ledger().live_workspace_bytes == scope.ledger().live_states == 0
    weights.close()


def test_private_eager_reference_and_whole_input_diagnostics_keep_distinct_policies() -> (
    None
):
    weights = StorageWeights()
    default, eager, whole = (
        weights.scope(),
        weights._eager_token_scope(),
        weights.scope(token_step=False),
    )
    for scope in (default, eager):
        assert scope.token_step and not scope._use_graph
        assert (
            scope.execution_policy
            == scope.ledger().execution_policy
            == "eager-fixed-token-step-v1"
        )
        scope.replay((1, 5))
        assert scope._graph is None and scope.ledger().preparation_input_tokens == 0
    assert whole.execution_policy == "whole-or-segmented-fla-diagnostic-v1"
    whole.replay((1, 5))
    assert whole._graph is None and whole.ledger().preparation_input_tokens == 0
    for scope in (default, eager, whole):
        scope.close()
    weights.close()


@pytest.mark.parametrize("stage", ["capture", "feedback"])
@pytest.mark.parametrize("kind", ["oom", "device"])
def test_graph_cuda_failures_keep_unsafe_category_without_gpu_work(
    graph_host: None,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
    kind: str,
) -> None:
    from emend import study
    from emend.backend import AnswerError, BackendError

    weights = GraphWeights()
    scope = _graph_scope(weights)
    original = scope.replay((1,))
    primary = (
        torch.cuda.OutOfMemoryError("Injected graph OOM")
        if kind == "oom"
        else RuntimeError("Injected CUDA device failure")
    )
    if stage == "capture":

        def fail_capture(workspace: _TokenGraph) -> Never:
            raise primary

        monkeypatch.setattr(_TokenGraph, "_capture", fail_capture)
        with pytest.raises(BackendError) as caught:
            scope.consume(original, (5,))
        assert caught.value.kind == kind and caught.value.__cause__ is primary
    else:
        scope.consume(original, (5,))
        scratch = scope.fork(original)
        weights.model.fail_at = weights.model.calls + 2
        weights.model.failure = primary
        with pytest.raises(AnswerError) as answer:
            scope.answer(scratch, Query("unsafe", (8,), 128))
        assert answer.value.partial_tokens == (7,)
        assert [error.kind for error in study._errors(answer.value, "graph")] == [kind]
        assert study._unsafe(study._errors(answer.value, "graph"))
    assert scope.ledger().live_workspace_bytes == 0
    scope.close()
    weights.close()


def test_graph_refuses_weights_that_left_eval_without_preparation(
    graph_host: None,
) -> None:
    weights = GraphWeights()
    scope = _graph_scope(weights)
    original = scope.replay((1,))
    calls = weights.model.calls
    weights.model.train()
    with pytest.raises(CompatibilityError):
        scope.consume(original, (5,))
    assert weights.model.calls == calls and scope._graph is None
    assert scope.ledger().live_states == 1
    weights.model.eval()
    scope.close()
    weights.close()


@pytest.mark.parametrize("stage", ["import", "export"])
def test_graph_partial_transfers_keep_every_allocation_registered(
    graph_host: None,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
) -> None:
    weights = GraphWeights()
    scope = _graph_scope(weights)
    original = scope.replay((1, 5))
    before = scope.fingerprint(original)
    workspace = scope._graph
    assert workspace is not None
    static_pointers = {tensor.data_ptr() for tensor in workspace.static}
    copy = torch.Tensor.copy_
    transfers = 0
    primary = RuntimeError(f"Injected partial {stage}")

    def fail_copy(
        destination: Tensor, source: Tensor, *args: object, **kwargs: object
    ) -> Tensor:
        nonlocal transfers
        selected = (
            destination.data_ptr() in static_pointers
            if stage == "import"
            else source.data_ptr() in static_pointers
            and destination.data_ptr() not in static_pointers
        )
        if selected:
            transfers += 1
            if transfers == 3:
                ledger = scope.ledger()
                assert ledger.live_states == 2 and ledger.live_workspace_bytes > 0
                if stage == "export":
                    candidate = next(
                        allocation
                        for allocation in scope._live.values()
                        if allocation.handle is not original
                    )
                    assert candidate.logits is not None and workspace.logits is not None
                    assert candidate.logits.data_ptr() != workspace.logits.data_ptr()
                    assert torch.equal(candidate.logits, workspace.logits)
                raise primary
        return copy(destination, source)

    monkeypatch.setattr(torch.Tensor, "copy_", fail_copy)
    with pytest.raises(RuntimeError) as caught:
        scope.consume(original, (8, 9))
    assert caught.value is primary and transfers == 3
    assert scope.fingerprint(original) == before
    ledger = scope.ledger()
    assert (
        ledger.live_states == 1
        and ledger.live_workspace_bytes == ledger.live_graphs == 0
    )
    assert ledger.workspace_exports == 1
    assert ledger.logical_input_tokens == (2 if stage == "import" else 4)
    assert ledger.attempted_input_tokens == ledger.input_tokens
    assert ledger.token_counts_exact
    assert workspace.failed and workspace.closed
    scope.close()
    assert scope.ledger().live_state_bytes == scope.ledger().live_readout_bytes == 0
    weights.close()


@pytest.mark.parametrize("validation", [False, True])
def test_actual_capture_body_failure_keeps_graph_registered_until_reset(
    monkeypatch: pytest.MonkeyPatch,
    validation: bool,
) -> None:
    weights = GraphWeights()
    monkeypatch.setattr(weights, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: _HostStream())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args: _HostStream())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "graph", lambda graph, **kwargs: nullcontext())
    scope = _graph_scope(weights)
    original = scope.replay((1,))
    before = scope.fingerprint(original)
    primary = RuntimeError("Injected capture-body failure")
    if validation:
        finite_body = _TokenGraph._finite_body
        reductions = 0

        def fail_state_capture(workspace: _TokenGraph) -> None:
            nonlocal reductions
            reductions += 1
            if reductions == 2:
                raise primary
            finite_body(workspace)

        monkeypatch.setattr(_TokenGraph, "_finite_body", fail_state_capture)
    else:
        weights.model.fail_at = weights.model.calls + 4
        weights.model.failure = primary
    registered: list[bool] = []

    class CaptureGraph:
        def pool(self) -> tuple[int, int]:
            return (id(self), 0)

        def reset(self) -> None:
            workspace = scope._graph
            assert workspace is not None
            state_graph = id(workspace.state_graph) == id(self)
            assert state_graph or id(workspace.graph) == id(self)
            assert (workspace.state_pool if state_graph else workspace.pool) == (
                id(self),
                0,
            )
            assert scope.ledger().live_workspace_bytes > 0
            registered.append(state_graph)

    monkeypatch.setattr(torch.cuda, "CUDAGraph", CaptureGraph)
    with pytest.raises(RuntimeError) as caught:
        scope.consume(original, (5,))
    assert caught.value is primary and registered == (
        [False, True] if validation else [False]
    )
    assert scope.fingerprint(original) == before
    ledger = scope.ledger()
    assert (
        ledger.preparation_input_tokens
        == ledger.preparation_attempted_input_tokens
        == 3
    )
    assert ledger.input_tokens == ledger.attempted_input_tokens == 4
    assert ledger.preparation_events[-1]["stage"] == "capture-recording"
    assert ledger.preparation_events[-1]["input_tokens"] == 0
    assert ledger.preparation_events[-1]["status"] == "attempted"
    assert not ledger.token_counts_exact and ledger.partial_reason
    assert ledger.live_workspace_bytes == ledger.live_graphs == 0
    scope.close()
    weights.close()


@pytest.mark.parametrize("failure", ["begin", "body", "interrupt", "restore", "pool"])
@pytest.mark.parametrize("validation", [False, True])
def test_actual_graph_context_preserves_capture_errors_and_restores_stream(
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
    validation: bool,
) -> None:
    weights = GraphWeights()
    scope = _graph_scope(weights)
    workspace = _TokenGraph(scope)
    capture_stream, original_stream = _HostStream(), _HostStream()
    workspace.stream = capture_stream  # type: ignore[assignment]
    current = original_stream
    primary: BaseException = (
        KeyboardInterrupt() if failure == "interrupt" else RuntimeError("Capture body")
    )
    begin_error = RuntimeError("Capture begin")
    end_error = RuntimeError("Capture end")
    restore_error = RuntimeError("Stream restore")
    pool_error = RuntimeError("Pool query")
    calls: list[str] = []

    @contextmanager
    def select_stream(selected: _HostStream) -> Iterator[None]:
        nonlocal current
        previous = current
        current = selected
        try:
            yield
        finally:
            current = previous
            calls.append("restore")
            if failure == "restore" and previous is original_stream:
                raise restore_error

    class CaptureGraph:
        def capture_begin(self, **kwargs: object) -> None:
            assert id(workspace.state_graph if validation else workspace.graph) == id(
                self
            )
            calls.append("begin")
            if failure == "begin":
                raise begin_error

        def capture_end(self) -> None:
            calls.append("end")
            raise end_error

        def pool(self) -> tuple[int, int]:
            if failure == "pool":
                raise pool_error
            return (id(self), 0)

    def fail_body() -> Never:
        calls.append("body")
        raise primary

    monkeypatch.setattr(torch.cuda.graph, "default_capture_stream", capture_stream)
    monkeypatch.setattr(torch.cuda, "stream", select_stream)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", CaptureGraph)
    monkeypatch.setattr(workspace, "_finite_body" if validation else "_body", fail_body)
    with pytest.raises(
        RuntimeError if failure == "begin" else BaseExceptionGroup
    ) as caught:
        workspace._capture(validation=validation)
    expected = (
        (begin_error,)
        if failure == "begin"
        else (primary, end_error, restore_error)
        if failure == "restore"
        else (primary, end_error, pool_error)
        if failure == "pool"
        else (primary, end_error)
    )
    assert tuple(_leaves(caught.value)) == expected
    assert current is original_stream
    assert calls == (
        ["begin", "restore"]
        if failure == "begin"
        else ["begin", "body", "end", "restore"]
    )
    scope.close()
    weights.close()


@pytest.mark.parametrize("validation", [False, True])
@pytest.mark.parametrize(
    "failure", ["inner-restore", "inner-and-outer", "restore", "synchronize"]
)
def test_capture_registers_pool_before_fallible_stream_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    validation: bool,
    failure: str,
) -> None:
    weights = GraphWeights()
    monkeypatch.setattr(weights, "synchronize", lambda: None)
    scope = _graph_scope(weights)
    workspace = scope._graph = _TokenGraph(scope)
    original_stream = _HostStream()
    current = original_stream
    primary = RuntimeError(f"Injected capture stream {failure}")
    outer_error = RuntimeError("Injected outer stream restore")
    reset_error = RuntimeError("Injected graph reset")
    pool = (id(workspace), int(validation))
    resets: list[bool] = []
    workspace.ids = torch.ones(1, dtype=torch.long)
    workspace.static = (torch.ones(1),)
    buffers = tuple(workspace.tensors())

    def check_registration() -> None:
        assert (workspace.state_graph if validation else workspace.graph) is not None
        assert (workspace.state_pool if validation else workspace.pool) == pool
        assert scope.ledger().live_graphs == 1

    class CaptureStream(_HostStream):
        def synchronize(self) -> None:
            check_registration()
            if failure == "synchronize":
                raise primary

    capture_stream = CaptureStream()
    workspace.stream = capture_stream  # type: ignore[assignment]

    @contextmanager
    def select_stream(selected: _HostStream) -> Iterator[None]:
        nonlocal current
        previous = current
        current = selected
        try:
            yield
        finally:
            current = previous
            if previous is capture_stream and failure in (
                "inner-restore",
                "inner-and-outer",
            ):
                raise primary
            if previous is original_stream:
                check_registration()
                if failure == "restore":
                    raise primary
                if failure == "inner-and-outer":
                    raise outer_error

    class CaptureGraph:
        def capture_begin(self, **kwargs: object) -> None:
            assert id(workspace.state_graph if validation else workspace.graph) == id(
                self
            )

        def capture_end(self) -> None:
            pass

        def pool(self) -> tuple[int, int]:
            return pool

        def reset(self) -> None:
            check_registration()
            resets.append(True)
            if failure in ("inner-restore", "inner-and-outer") and len(resets) == 1:
                raise reset_error

    monkeypatch.setattr(torch.cuda.graph, "default_capture_stream", capture_stream)
    monkeypatch.setattr(torch.cuda, "stream", select_stream)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", CaptureGraph)
    monkeypatch.setattr(workspace, "_body", lambda: torch.zeros(1))
    monkeypatch.setattr(workspace, "_finite_body", lambda: None)
    with pytest.raises(
        BaseExceptionGroup if failure == "inner-and-outer" else RuntimeError
    ) as caught:
        workspace._capture(validation=validation)
    assert tuple(_leaves(caught.value)) == (
        (primary, outer_error) if failure == "inner-and-outer" else (primary,)
    )
    assert current is original_stream
    check_registration()
    if failure in ("inner-restore", "inner-and-outer"):
        with pytest.raises(BaseExceptionGroup) as cleanup:
            scope.close()
        assert tuple(_leaves(cleanup.value)) == (reset_error,)
        check_registration()
        assert not workspace.closed and scope in weights._scopes
        assert all(a is b for a, b in zip(workspace.tensors(), buffers, strict=True))
    scope.close()
    assert resets == [True] * (
        2 if failure in ("inner-restore", "inner-and-outer") else 1
    )
    assert scope.ledger().live_graphs == 0
    assert workspace.pool is workspace.state_pool is None
    weights.close()


class CpuSnapshotWeights(FrozenModel):
    """Full CPU storage writer with the snapshot contract's BF16 readout."""

    def __init__(self) -> None:
        super().__init__(
            torch.nn.Linear(1, 1).eval().requires_grad_(False), {"test_double": True}
        )

    def _forward(self, cache: Cache, tokens: tuple[int, ...]) -> Tensor:
        for index in range(24):
            if index < len(cache.layers):
                fields = cache.layers[index].state
                recurrent, conv = fields["recurrent_state"], fields["conv_state"]
                for tensor in (recurrent, *conv):
                    tensor.add_(len(tokens))
            else:
                recurrent = torch.full((1, 4, 256, 256), float(index))
                conv = tuple(
                    torch.full((1, 1024, 4), float(index + i), dtype=torch.bfloat16)
                    for i in range(3)
                )
            for tensor in (recurrent, *conv):
                tensor.flatten()[0] = -0.0
            cache.update(
                recurrent_state=recurrent,
                conv_state=conv,
                layer_idx=index,
                offset=len(tokens),
            )
        logits = torch.zeros(1, 1, 32000, dtype=torch.bfloat16)
        logits[..., 7] = 1
        logits.flatten()[0] = -0.0
        return logits


def _cpu_snapshot_source() -> SealedSource:
    return SealedSource.seal(
        prefix=(1,),
        records=tuple(TokenRecord(RecordId(str(i)), (i + 5,)) for i in range(4)),
        tokenization=TokenizationPin(
            Digest("a" * 64), Digest("b" * 64), "piecewise-record-blocks-v1", 1
        ),
    )


def _cpu_snapshot_origin(source: SealedSource, revision: Revision) -> ReplayOrigin:
    tokens = source.retained_tokens(revision)
    return ReplayOrigin(
        source.id, revision.id, len(tokens), token_digest(tokens), "c" * 64, "d" * 64
    )


def _cpu_snapshot_setup() -> tuple[
    CpuSnapshotWeights,
    StateBackend,
    SealedSource,
    ReplayOrigin,
    StateHandle,
    SnapshotOwner,
]:
    weights = CpuSnapshotWeights()
    scope, source = weights.scope(), _cpu_snapshot_source()
    origin = _cpu_snapshot_origin(source, source.base)
    tokens = source.retained_tokens(source.base)
    state = scope.replay(tokens)
    scope.bind_origin(state, tokens=tokens, origin=origin)
    return (
        weights,
        scope,
        source,
        origin,
        state,
        SnapshotOwner(source, base_origin=origin),
    )


def _cpu_snapshot_save(
    scope: StateBackend,
    source: SealedSource,
    origin: ReplayOrigin,
    state: StateHandle,
    snapshots: SnapshotOwner,
    observe: Callable[[], None] = lambda: None,
) -> SnapshotHandle:
    return scope.save_snapshot(
        state,
        snapshots=snapshots,
        revision=source.base,
        expected=origin,
        post_observation=observe,
    )


def _cpu_snapshot_import(
    scope: StateBackend,
    source: SealedSource,
    origin: ReplayOrigin,
    snapshot: SnapshotHandle,
    snapshots: SnapshotOwner,
    observe: Callable[[], None] = lambda: None,
) -> StateHandle:
    return scope.materialize_snapshot(
        snapshot,
        snapshots=snapshots,
        revision=source.base,
        expected=origin,
        post_observation=observe,
    )


def _cpu_snapshot_view(scope: StateBackend, state: StateHandle) -> SourceView:
    allocation = scope._get(state)
    assert allocation.cache is not None and allocation.logits is not None
    return SourceView(allocation.cache, allocation.logits, state.cursor)


def _cpu_snapshot_counts(scope: StateBackend) -> tuple[int, ...]:
    ledger = scope.ledger()
    return (
        ledger.input_tokens,
        ledger.attempted_input_tokens,
        ledger.emitted_tokens,
        ledger.preparation_input_tokens,
        ledger.preparation_attempted_input_tokens,
        ledger.preparation_wall_ns,
        ledger.preparation_reset_wall_ns,
        ledger.workspace_imports,
        ledger.workspace_exports,
    )


def test_cpu_snapshot_runtime_exact_independent_imports_and_costs() -> None:
    weights, scope, source, origin, state, snapshots = _cpu_snapshot_setup()
    first, second = weights.scope(), weights.scope()
    source_view = _cpu_snapshot_view(scope, state)
    before = _cpu_snapshot_counts(scope)
    saved = _cpu_snapshot_save(scope, source, origin, state, snapshots)
    assert not hasattr(saved, "cache") and not hasattr(saved, "logits")
    snapshot_operation = snapshots._get(saved)
    assert snapshot_operation.ready is not None
    snapshot_view = snapshot_operation.copier._get(snapshot_operation.ready).payload
    assert snapshot_view is not None
    imported = [
        _cpu_snapshot_import(target, source, origin, saved, snapshots)
        for target in (first, second)
    ]
    assert _cpu_snapshot_counts(scope) == before
    views = [
        source_view,
        snapshot_view,
        *(
            _cpu_snapshot_view(target, item)
            for target, item in zip((first, second), imported, strict=True)
        ),
    ]
    intervals: list[tuple[int, int]] = []
    containers: set[int] = set()
    expected_fields = _validate_payload(source_view)
    for view in views:
        fields = _validate_payload(view)
        assert len(fields) == 97
        assert [
            view.cursor,
            view.cache._seen_tokens,
            *(layer._seen_tokens for layer in view.cache.layers),
        ] == [origin.cursor] * 26
        assert all(
            torch.equal(a.view(torch.uint8), b.view(torch.uint8))
            for a, b in zip(expected_fields, fields, strict=True)
        )
        assert all(bool(torch.signbit(tensor.flatten()[0])) for tensor in fields)
        identities = {
            id(view.cache),
            id(view.cache.layers),
            *(
                id(item)
                for layer in view.cache.layers
                for item in (layer, layer.state, layer.state["conv_state"])
            ),
        }
        assert containers.isdisjoint(identities)
        containers.update(identities)
        for tensor in fields:
            storage = tensor.untyped_storage()
            span = (storage.data_ptr(), storage.data_ptr() + storage.nbytes())
            assert all(
                span[1] <= previous[0] or previous[1] <= span[0]
                for previous in intervals
            )
            intervals.append(span)
    for target, item in zip((first, second), imported, strict=True):
        target.validate_origin(item, expected=origin)
        assert target._get(item).replay_tokens_sha256 is None
        assert _cpu_snapshot_counts(target) == (0,) * 9
        ledger = target.snapshot_ledger()
        assert ledger.transferred_bytes == ByteCounts(STATE_BYTES, READOUT_BYTES)
        assert (
            ledger.live_bytes.total == 0
            and ledger.peak_owned_bytes == STATE_BYTES + READOUT_BYTES
        )
        operation = ledger.operations[-1]
        assert operation.status == "moved" and operation.copy.live_records == 0
        assert (
            operation.copy.copy_confirmed_bytes
            == operation.copy.allocated_bytes
            == ledger.transferred_bytes
        )
        assert {name for name, ns in operation.windows_ns if ns > 0} >= {
            "stage",
            "validation",
            "post-observation",
            "transfer",
            "import",
        }
    scratch = first.fork(imported[0])
    consumed = first.consume(imported[0], (9,))
    for child in (scratch, consumed):
        assert first._get(child).origin is None
        with pytest.raises(CompatibilityError):
            first.bind_origin(
                child, tokens=source.retained_tokens(source.base), origin=origin
            )
    assert first.answer(scratch, Query("scratch", (9,), 2)) == (7, 7)
    first.close()
    assert first.snapshot_ledger().transferred_bytes == ByteCounts(
        STATE_BYTES, READOUT_BYTES
    )
    assert (
        first.snapshot_ledger().operations[-1].copy.copy_confirmed_bytes.total
        == STATE_BYTES + READOUT_BYTES
    )
    later = weights.scope()
    again = _cpu_snapshot_import(later, source, origin, saved, snapshots)
    assert later.fingerprint(again) == scope.fingerprint(state)
    scope.close()
    second.close()
    snapshots.close()
    assert snapshots.ledger().closed and snapshots.ledger().live_bytes.total == 0
    assert (
        snapshots.ledger().operations[0].copy.copy_confirmed_bytes.total
        == STATE_BYTES + READOUT_BYTES
    )
    later.validate_origin(again, expected=origin)
    later.close()
    weights.close()


def test_cpu_snapshot_runtime_guards_survive_complete_and_overlap_is_counted() -> None:
    weights, scope, source, origin, state, snapshots = _cpu_snapshot_setup()
    saved_handles: list[SnapshotHandle] = []

    def save_observe() -> None:
        assert snapshots.ledger().source_leases == 1
        for action in (
            lambda: scope.release(state),
            scope.close,
            lambda: scope.replay((1,)),
            lambda: scope.consume(state, (9,)),
            lambda: scope.fork(state),
            lambda: scope._advance_scratch(scope._get(state), (9,)),
            snapshots.close,
            lambda: _cpu_snapshot_save(scope, source, origin, state, snapshots),
        ):
            with pytest.raises(StateOwnershipError):
                action()

    saved = _cpu_snapshot_save(scope, source, origin, state, snapshots, save_observe)
    saved_handles.append(saved)
    target, other = weights.scope(), weights.scope()
    prior = target.replay((1,))
    prior_bytes = target.ledger().live_state_bytes + target.ledger().live_readout_bytes
    before = _cpu_snapshot_counts(target)

    def import_observe() -> None:
        context, scope_ledger = snapshots.ledger(), target.ledger()
        assert context.lent_copies == 1
        assert target.snapshot_ledger().operations[-1].copy.borrowed_sources == 0
        assert (
            context.live_bytes.total
            + scope_ledger.live_state_bytes
            + scope_ledger.live_readout_bytes
            == prior_bytes + 2 * (STATE_BYTES + READOUT_BYTES)
        )
        assert target.snapshot_ledger().live_bytes.total == STATE_BYTES + READOUT_BYTES
        for action in (
            lambda: snapshots.release(saved),
            snapshots.close,
            target.close,
            lambda: target.release(prior),
            lambda: _cpu_snapshot_import(other, source, origin, saved, snapshots),
            lambda: target.replay((1,)),
            lambda: target.fork(prior),
        ):
            with pytest.raises(StateOwnershipError):
                action()

    result = _cpu_snapshot_import(
        target, source, origin, saved, snapshots, import_observe
    )
    assert _cpu_snapshot_counts(target) == before
    assert target.ledger().peak_owned_bytes == prior_bytes + STATE_BYTES + READOUT_BYTES
    assert snapshots.ledger().source_leases == 0
    target.release(result)
    target.close()
    other.close()
    scope.close()
    with pytest.raises(StateOwnershipError):
        weights.close()
    snapshots.release(saved)
    snapshots.release(saved)
    assert snapshots.ledger().live_bytes.total == 0
    with pytest.raises(StateOwnershipError):
        weights.close()
    snapshots.close()
    weights.close()


@pytest.mark.parametrize(
    "field",
    [
        "source_id",
        "revision_id",
        "cursor",
        "tokens_sha256",
        "execution_pin_sha256",
        "attestation_sha256",
    ],
)
def test_cpu_snapshot_runtime_rejects_changed_origins_before_copy(field: str) -> None:
    weights, scope, source, origin, state, snapshots = _cpu_snapshot_setup()
    changed = {
        "source_id": replace(origin, source_id=SourceId("f" * 64)),
        "revision_id": replace(origin, revision_id=RevisionId("f" * 64)),
        "cursor": replace(origin, cursor=origin.cursor + 1),
        "tokens_sha256": replace(origin, tokens_sha256="f" * 64),
        "execution_pin_sha256": replace(origin, execution_pin_sha256="f" * 64),
        "attestation_sha256": replace(origin, attestation_sha256="f" * 64),
    }[field]
    with pytest.raises(CompatibilityError):
        SnapshotOwner(source, base_origin=changed) if field not in (
            "execution_pin_sha256",
            "attestation_sha256",
        ) else _cpu_snapshot_save(scope, source, changed, state, snapshots)
    assert snapshots.ledger().operations == ()
    saved = _cpu_snapshot_save(scope, source, origin, state, snapshots)
    target = weights.scope()
    with pytest.raises(CompatibilityError):
        _cpu_snapshot_import(target, source, changed, saved, snapshots)
    assert target.snapshot_ledger().operations == ()
    target.close()
    scope.close()
    snapshots.close()
    weights.close()


@pytest.mark.parametrize(
    "failure", ["forged", "foreign", "released", "weights", "revision"]
)
def test_cpu_snapshot_runtime_rejects_snapshot_identity_and_bindings(
    failure: str,
) -> None:
    weights, scope, source, origin, state, snapshots = _cpu_snapshot_setup()
    saved = _cpu_snapshot_save(scope, source, origin, state, snapshots)
    target = weights.scope()
    other_owner = SnapshotOwner(source, base_origin=origin)
    other_weights = CpuSnapshotWeights()
    alternate = other_weights.scope()
    if failure == "released":
        snapshots.release(saved)
    with pytest.raises((StateOwnershipError, InvalidRevisionError)):
        if failure == "forged":
            _cpu_snapshot_import(target, source, origin, replace(saved), snapshots)
        elif failure == "foreign":
            _cpu_snapshot_import(target, source, origin, saved, other_owner)
        elif failure == "weights":
            _cpu_snapshot_import(alternate, source, origin, saved, snapshots)
        elif failure == "revision":
            target.materialize_snapshot(
                saved,
                snapshots=snapshots,
                revision=replace(source.base, retained_tokens=99),
                expected=origin,
                post_observation=lambda: None,
            )
        else:
            _cpu_snapshot_import(target, source, origin, saved, snapshots)
    assert not target._live and not alternate._live
    for current in (scope, target, alternate):
        current.close()
    snapshots.close()
    other_owner.close()
    weights.close()
    other_weights.close()


def test_cpu_snapshot_runtime_duplicate_and_fifth_revision_are_rejected() -> None:
    weights, scope, source, origin, state, snapshots = _cpu_snapshot_setup()
    saved = _cpu_snapshot_save(scope, source, origin, state, snapshots)
    with pytest.raises(StateOwnershipError):
        _cpu_snapshot_save(scope, source, origin, state, snapshots)
    for index in range(4):
        revision = source.delete(
            source.base, frozenset(RecordId(str(i)) for i in range(index + 1))
        ).target
        expected = _cpu_snapshot_origin(source, revision)
        tokens = source.retained_tokens(revision)
        candidate = scope.replay(tokens)
        scope.bind_origin(candidate, tokens=tokens, origin=expected)
        if index == 3:
            with pytest.raises(StateOwnershipError):
                scope.save_snapshot(
                    candidate,
                    snapshots=snapshots,
                    revision=revision,
                    expected=expected,
                    post_observation=lambda: None,
                )
        else:
            scope.save_snapshot(
                candidate,
                snapshots=snapshots,
                revision=revision,
                expected=expected,
                post_observation=lambda: None,
            )
        scope.release(candidate)
    assert (
        len(snapshots.ledger().operations)
        == len(snapshots.ledger().live_revisions)
        == 4
    )
    assert snapshots.ledger().live_bytes.total == 103278592
    snapshots.release(saved)
    with pytest.raises(StateOwnershipError):
        _cpu_snapshot_save(scope, source, origin, state, snapshots)
    scope.close()
    snapshots.close()
    weights.close()


@pytest.mark.parametrize(
    "failure",
    [
        "missing-readout",
        "scratch",
        "unstamped",
        "logits-dtype",
        "metadata",
        "alias",
        "foreign-state",
        "released-state",
        "forged-state",
        "hidden-storage",
    ],
)
def test_cpu_snapshot_runtime_invalid_save_never_publishes(failure: str) -> None:
    weights, scope, source, origin, state, snapshots = _cpu_snapshot_setup()
    allocation = scope._get(state)
    assert allocation.cache is not None and allocation.logits is not None
    other = weights.scope()
    candidate = state
    if failure == "missing-readout":
        allocation.logits = None
    elif failure == "scratch":
        candidate = scope.fork(state)
    elif failure == "unstamped":
        allocation.clear_origin()
    elif failure == "logits-dtype":
        allocation.logits = allocation.logits.float()
    elif failure == "metadata":
        allocation.cache.extra = None
    elif failure == "alias":
        fields = allocation.cache.layers[0].state
        fields["conv_state"] = (fields["conv_state"][0],) * 3
    elif failure == "foreign-state":
        candidate = other.replay(source.retained_tokens(source.base))
    elif failure == "released-state":
        scope.release(state)
    elif failure == "forged-state":
        candidate = replace(state)
    else:
        allocation.logits = torch.zeros(32001, dtype=torch.bfloat16)[:32000].reshape(
            1, 1, 32000
        )
    with pytest.raises((CompatibilityError, StateOwnershipError, PayloadError)):
        _cpu_snapshot_save(scope, source, origin, candidate, snapshots)
    assert all(
        operation.status == "failed" for operation in snapshots.ledger().operations
    )
    assert all(
        operation.copy.allocation_attempts == 0
        for operation in snapshots.ledger().operations
    )
    scope.close()
    other.close()
    snapshots.close()
    weights.close()


@pytest.mark.parametrize("kind", ["save", "import"])
@pytest.mark.parametrize(
    "failure", ["allocation", "copy", "completion", "validation", "post-observation"]
)
def test_cpu_snapshot_runtime_failed_operations_preserve_costs_and_prior_state(
    monkeypatch: pytest.MonkeyPatch, kind: str, failure: str
) -> None:
    weights, scope, source, origin, state, snapshots = _cpu_snapshot_setup()
    saved = (
        _cpu_snapshot_save(scope, source, origin, state, snapshots)
        if kind == "import"
        else None
    )
    target = weights.scope() if kind == "import" else scope
    prior = target.replay((1,)) if kind == "import" else state
    fingerprint = target.fingerprint(prior)
    before = _cpu_snapshot_counts(target)
    observed: list[CopyOwner] = []
    allocation_calls = 0
    copy_calls = 0
    completion_calls = 0
    primary = RuntimeError(f"Injected {kind} {failure}")
    allocate, copy, complete = CopyOwner._allocate, CopyOwner._copy, CopyOwner.complete

    def fail_allocate(copier: CopyOwner, tensor: Tensor) -> Tensor:
        nonlocal allocation_calls
        if not observed:
            observed.append(copier)
        operation = snapshots._operations[-1]
        assert (
            operation.copier is copier and target._snapshot_operations[-1] is operation
        )
        if kind == "import":
            assert operation.allocation is not None
            assert target._get(operation.allocation.handle).cache is None
        allocation_calls += 1
        if failure == "allocation" and allocation_calls == 3:
            raise primary
        return allocate(copier, tensor)

    def fail_copy(copier: CopyOwner, destination: Tensor, value: Tensor) -> None:
        nonlocal copy_calls
        copy_calls += 1
        if failure == "copy" and copy_calls == 3:
            raise primary
        copy(copier, destination, value)

    def completion() -> None:
        nonlocal completion_calls
        completion_calls += 1
        if completion_calls == 1:
            raise primary

    def fail_complete(copier: CopyOwner, pending: PendingCopy) -> object:
        if failure == "completion":
            copier._completion = completion
        if failure == "validation":
            payload = copier._get(pending).payload
            assert payload is not None
            payload.logits.flatten()[-1] = float("nan")
        return complete(copier, pending)

    def observe() -> None:
        assert failure == "post-observation"
        raise primary

    monkeypatch.setattr(CopyOwner, "_allocate", fail_allocate)
    monkeypatch.setattr(CopyOwner, "_copy", fail_copy)
    monkeypatch.setattr(CopyOwner, "complete", fail_complete)
    with pytest.raises(PayloadError if failure == "validation" else RuntimeError):
        if saved is None:
            _cpu_snapshot_save(
                scope,
                source,
                origin,
                state,
                snapshots,
                observe if failure == "post-observation" else lambda: None,
            )
        else:
            _cpu_snapshot_import(
                target,
                source,
                origin,
                saved,
                snapshots,
                observe if failure == "post-observation" else lambda: None,
            )
    assert observed
    operation = snapshots.ledger().operations[-1]
    assert operation.status == "failed" and operation.errors
    assert operation.copy.allocation_attempts == (
        3 if failure in ("allocation", "copy") else 97
    )
    assert operation.copy.live_bytes.total == 0
    assert operation.copy.allocated_bytes.total == (
        1048576 + 8192
        if failure == "allocation"
        else 1048576 + 2 * 8192
        if failure == "copy"
        else STATE_BYTES + READOUT_BYTES
    )
    assert operation.copy.copy_unknown_bytes.total == (8192 if failure == "copy" else 0)
    assert (
        operation.copy.copy_confirmed_bytes.total
        == operation.copy.copy_attempted_bytes.total
        - operation.copy.copy_unknown_bytes.total
    )
    assert target.fingerprint(prior) == fingerprint
    assert _cpu_snapshot_counts(target) == before
    assert snapshots.ledger().source_leases == snapshots.ledger().lent_copies == 0
    with pytest.raises(StateOwnershipError):
        target.replay((1,))
    with pytest.raises(StateOwnershipError):
        _cpu_snapshot_save(scope, source, origin, state, snapshots)
    monkeypatch.undo()
    target.close()
    scope.close()
    snapshots.close()
    weights.close()


@pytest.mark.parametrize("kind", ["save", "import"])
def test_cpu_snapshot_runtime_uncertain_stage_is_discoverable_after_scope_close(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    weights, scope, source, origin, state, snapshots = _cpu_snapshot_setup()
    saved = (
        _cpu_snapshot_save(scope, source, origin, state, snapshots)
        if kind == "import"
        else None
    )
    target = weights.scope() if kind == "import" else scope
    copy = CopyOwner._copy
    primary, cleanup = (
        RuntimeError("Copy interrupted"),
        RuntimeError("Completion remains unknown"),
    )
    unavailable = True
    calls = 0

    def completion() -> None:
        if unavailable:
            raise cleanup

    def fail_copy(copier: CopyOwner, destination: Tensor, value: Tensor) -> None:
        nonlocal calls
        copier._completion = completion
        calls += 1
        if calls == 3:
            raise primary
        copy(copier, destination, value)

    monkeypatch.setattr(CopyOwner, "_copy", fail_copy)
    with pytest.raises(BaseExceptionGroup) as failed:
        if saved is None:
            _cpu_snapshot_save(scope, source, origin, state, snapshots)
        else:
            _cpu_snapshot_import(target, source, origin, saved, snapshots)
    assert tuple(_leaves(failed.value)) == (primary, cleanup)
    operation = snapshots._operations[-1]
    assert operation.ready is None and operation.copier.ledger().live_records == 1
    live = operation.copier.ledger().live_bytes.total
    assert live == 1048576 + 2 * 8192
    if kind == "save":
        assert snapshots.ledger().source_leases == 1
        assert operation.source_lease is not None
        with pytest.raises(StateOwnershipError):
            scope.release(state)
        with pytest.raises(StateOwnershipError):
            scope._advance_scratch(scope._get(state), (9,))
    else:
        assert snapshots.ledger().lent_copies == 2
        assert saved is not None
        with pytest.raises(CopyOwnershipError):
            snapshots.release(saved)
    with pytest.raises(BaseExceptionGroup):
        target.close()
    assert not target._closed and target in weights._scopes
    assert target.snapshot_ledger().operations[-1].copy.live_bytes.total == live
    if kind == "save":
        assert snapshots.ledger().partial_bytes.total == live
        assert snapshots.ledger().source_leases == 1
        assert target.ledger().live_state_bytes == STATE_BYTES
    else:
        assert target.snapshot_ledger().partial_bytes.total == live
        assert target.ledger().live_state_bytes == live
    with pytest.raises(BaseExceptionGroup):
        snapshots.close()
    assert snapshots in weights._snapshot_owners and not snapshots.ledger().closed
    unavailable = False
    snapshots.close()
    settled = operation.copier.ledger()
    snapshots.close()
    assert operation.copier.ledger() == settled
    assert snapshots.ledger().source_leases == snapshots.ledger().lent_copies == 0
    assert settled.copy_unknown_bytes.total == 8192 and settled.live_bytes.total == 0
    assert operation.source_lease is None
    target.close()
    scope.close()
    weights.close()


@pytest.mark.parametrize("custody", ["copier", "allocation"])
def test_cpu_snapshot_runtime_transfer_failure_has_one_storage_owner(
    monkeypatch: pytest.MonkeyPatch, custody: Literal["copier", "allocation"]
) -> None:
    weights, scope, source, origin, state, snapshots = _cpu_snapshot_setup()
    saved = _cpu_snapshot_save(scope, source, origin, state, snapshots)
    target = weights.scope()
    previous = target.replay((1,))
    previous_fingerprint = target.fingerprint(previous)
    check = target._check_snapshot_handoff
    dispose = target._dispose
    primary = KeyboardInterrupt("Transfer interrupted")
    retained: list[_Allocation] = []

    def fail_check(
        allocation: _Allocation, *, custody: Literal["copier", "allocation"]
    ) -> None:
        check(allocation, custody=custody)
        if custody == selected:
            retained.append(allocation)
            assert (
                target.snapshot_ledger().live_bytes.total == STATE_BYTES + READOUT_BYTES
            )
            assert target.ledger().live_state_bytes == 2 * STATE_BYTES
            raise primary

    selected = custody

    def fail_dispose(allocation: _Allocation) -> None:
        if allocation.handle is not previous:
            raise RuntimeError("Keep adopted storage registered")
        dispose(allocation)

    def fail_release(copier: CopyOwner, tensor: Tensor) -> Never:
        raise RuntimeError("Keep donor storage registered")

    monkeypatch.setattr(target, "_check_snapshot_handoff", fail_check)
    if custody == "allocation":
        monkeypatch.setattr(target, "_dispose", fail_dispose)
    else:
        monkeypatch.setattr(CopyOwner, "_release_tensor", fail_release)
    with pytest.raises(BaseExceptionGroup) as caught:
        _cpu_snapshot_import(target, source, origin, saved, snapshots)
    assert tuple(_leaves(caught.value))[0] is primary
    operation = snapshots._operations[-1]
    allocation = retained[0]
    if custody == "copier":
        assert allocation.cache is None and allocation.logits is None
        assert allocation.handoff is None
        assert operation.copier.ledger().live_bytes.total == STATE_BYTES + READOUT_BYTES
        assert operation.transferred_bytes.total == 0
    else:
        assert (
            allocation.handoff is not None
            and allocation.handoff.custody == "allocation"
        )
        assert allocation.cache is not None and allocation.logits is not None
        assert allocation.origin is None
        assert operation.copier.ledger().live_bytes.total == 0
        assert not operation.copier._issued and not operation.copier._records
        assert operation.transferred_bytes.total == STATE_BYTES + READOUT_BYTES
    assert target.ledger().live_state_bytes == 2 * STATE_BYTES
    assert target.ledger().live_readout_bytes == 2 * READOUT_BYTES
    assert target.fingerprint(previous) == previous_fingerprint
    monkeypatch.undo()
    target.close()
    assert (
        target.ledger().live_state_bytes
        == target.snapshot_ledger().live_bytes.total
        == 0
    )
    scope.close()
    snapshots.close()
    weights.close()


def test_cpu_snapshot_runtime_unprintable_primary_and_ordered_cleanup_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    formatted_latches: list[bool] = []

    class UnprintableFailure(RuntimeError):
        def __str__(self) -> str:
            formatted_latches.append(scope._snapshot_failed and snapshots._failed)
            raise RuntimeError("Formatting failed")

    weights, scope, source, origin, state, snapshots = _cpu_snapshot_setup()
    primary = UnprintableFailure("Observation")
    first, last = RuntimeError("First disposal"), RuntimeError("Last disposal")
    calls = 0
    observed_latches: list[bool] = []

    def observation() -> Never:
        raise primary

    def release(copier: CopyOwner, tensor: Tensor) -> None:
        nonlocal calls
        calls += 1
        observed_latches.append(scope._snapshot_failed and snapshots._failed)
        if calls == 1:
            raise first
        if calls == 97:
            raise last

    monkeypatch.setattr(CopyOwner, "_release_tensor", release)
    with pytest.raises(BaseExceptionGroup) as caught:
        _cpu_snapshot_save(scope, source, origin, state, snapshots, observation)
    assert tuple(_leaves(caught.value)) == (primary, first, last)
    assert calls == 97 and all(observed_latches)
    assert formatted_latches and all(formatted_latches)
    ledger = snapshots.ledger()
    assert [error.kind for error in ledger.errors] == [
        "UnprintableFailure",
        "RuntimeError",
        "RuntimeError",
    ]
    assert [error.stage for error in ledger.errors] == [
        "post-observation",
        "release",
        "release",
    ]
    assert ledger.live_bytes.total == 1048576 + READOUT_BYTES
    assert ledger.source_leases == 0
    monkeypatch.undo()
    scope.close()
    assert snapshots.ledger().live_bytes.total > 0
    snapshots.close()
    assert snapshots.ledger().closed
    weights.close()


@pytest.mark.parametrize("kind", ["save", "import"])
def test_cpu_snapshot_runtime_post_observation_drift_rejected(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    weights, scope, source, origin, state, snapshots = _cpu_snapshot_setup()
    saved = (
        _cpu_snapshot_save(scope, source, origin, state, snapshots)
        if kind == "import"
        else None
    )
    target = weights.scope() if kind == "import" else scope
    retained = SealedSource.retained_tokens
    drifted = False

    def changed(value: SealedSource, revision: Revision) -> tuple[int, ...]:
        result = retained(value, revision)
        return (*result[:-1], 17) if drifted else result

    def observe() -> None:
        nonlocal drifted
        drifted = True

    monkeypatch.setattr(SealedSource, "retained_tokens", changed)
    with pytest.raises(CompatibilityError):
        if saved is None:
            _cpu_snapshot_save(scope, source, origin, state, snapshots, observe)
        else:
            _cpu_snapshot_import(target, source, origin, saved, snapshots, observe)
    assert snapshots.ledger().operations[-1].status == "failed"
    assert snapshots.ledger().operations[-1].copy.live_bytes.total == 0
    assert target.ledger().live_states == (1 if kind == "save" else 0)
    target.close()
    scope.close()
    snapshots.close()
    weights.close()


def test_cpu_snapshot_runtime_cpu_guard_uses_no_cuda_queries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    weights, scope, source, origin, state, snapshots = _cpu_snapshot_setup()
    saved = _cpu_snapshot_save(scope, source, origin, state, snapshots)
    target = weights.scope()

    def denied(*args: object, **kwargs: object) -> Never:
        pytest.fail("CPU guard queried CUDA")

    for name in (
        "is_available",
        "device_count",
        "current_device",
        "synchronize",
        "memory_allocated",
        "memory_reserved",
        "max_memory_allocated",
        "max_memory_reserved",
        "get_device_properties",
    ):
        monkeypatch.setattr(torch.cuda, name, denied)
    weights.device = torch.device("cuda:0")
    with pytest.raises(CompatibilityError):
        _cpu_snapshot_import(target, source, origin, saved, snapshots)
    with pytest.raises(CompatibilityError):
        _cpu_snapshot_save(scope, source, origin, state, snapshots)
    assert not target._live and not target.snapshot_ledger().operations
    weights.device = torch.device("cpu")
    target.close()
    scope.close()
    snapshots.close()
    weights.close()


def test_cpu_snapshot_runtime_independent_storage_intervals_do_not_double_count() -> (
    None
):
    backing = bytearray(48)
    state = torch.frombuffer(backing, dtype=torch.float32, count=8)
    readout = torch.frombuffer(backing, dtype=torch.bfloat16, count=16, offset=16)
    assert state.untyped_storage().data_ptr() != readout.untyped_storage().data_ptr()
    assert _storage_counts(((0, state), (0, state), (1, readout))) == ByteCounts(32, 16)


def test_cpu_snapshot_runtime_safe_zero_byte_cleanup_failure_is_retained(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    weights, scope, source, origin, state, snapshots = _cpu_snapshot_setup()
    saved = _cpu_snapshot_save(scope, source, origin, state, snapshots)
    target = weights.scope()
    primary = RuntimeError("Observation failed")
    cleanup = RuntimeError("Cleanup failed after zero bytes")
    close = CopyOwner.close

    def observe() -> Never:
        raise primary

    def fail_close(
        copier: CopyOwner, *, post_observation: Callable[[], None] | None = None
    ) -> None:
        close(copier, post_observation=post_observation)
        assert copier.ledger().live_bytes.total == 0
        raise cleanup

    monkeypatch.setattr(CopyOwner, "close", fail_close)
    with pytest.raises(BaseExceptionGroup) as caught:
        _cpu_snapshot_import(target, source, origin, saved, snapshots, observe)
    assert tuple(_leaves(caught.value)) == (primary, cleanup)
    assert target.snapshot_ledger().live_bytes.total == 0
    assert [error.message for error in snapshots.ledger().errors] == [
        "Observation failed",
        "Cleanup failed after zero bytes",
    ]
    assert snapshots._failed and target._snapshot_failed
    monkeypatch.undo()
    target.close()
    scope.close()
    snapshots.close()
    weights.close()


def test_cpu_snapshot_runtime_reused_exception_preserves_each_cleanup_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    weights, scope, source, origin, state, snapshots = _cpu_snapshot_setup()
    saved = _cpu_snapshot_save(scope, source, origin, state, snapshots)
    target = weights.scope()
    primary = RuntimeError("Primary observation")
    cleanup = RuntimeError("Repeated disposal failure")
    calls = 0

    def observe() -> Never:
        raise primary

    def release(copier: CopyOwner, tensor: Tensor) -> None:
        nonlocal calls
        calls += 1
        if calls in (1, 97):
            raise cleanup

    monkeypatch.setattr(CopyOwner, "_release_tensor", release)
    with pytest.raises(BaseExceptionGroup) as caught:
        _cpu_snapshot_import(target, source, origin, saved, snapshots, observe)
    assert tuple(_leaves(caught.value)) == (primary, cleanup, cleanup)
    assert [error.message for error in target.snapshot_ledger().errors] == [
        "Primary observation",
        "Repeated disposal failure",
        "Repeated disposal failure",
    ]
    monkeypatch.undo()
    target.close()
    scope.close()
    snapshots.close()
    weights.close()


def test_cpu_snapshot_runtime_import_remains_independent_after_context_closes() -> None:
    weights, scope, source, origin, state, snapshots = _cpu_snapshot_setup()
    saved = _cpu_snapshot_save(scope, source, origin, state, snapshots)
    target = weights.scope()
    imported = _cpu_snapshot_import(target, source, origin, saved, snapshots)
    snapshots.close()
    assert snapshots not in weights._snapshot_owners
    target._advance_scratch(target._get(imported), (9,))
    assert target._get(imported).origin is None
    target.release(imported)
    scope.close()
    target.close()
    weights.close()


@pytest.mark.parametrize("kind", ["save", "import"])
@pytest.mark.parametrize("phase", ["completion", "post-observation"])
def test_cpu_snapshot_runtime_nested_failure_leaves_survive_in_ledgers(
    monkeypatch: pytest.MonkeyPatch, kind: str, phase: str
) -> None:
    weights, scope, source, origin, state, snapshots = _cpu_snapshot_setup()
    saved = (
        _cpu_snapshot_save(scope, source, origin, state, snapshots)
        if kind == "import"
        else None
    )
    target = weights.scope() if kind == "import" else scope
    first, second = RuntimeError("First primary"), KeyboardInterrupt("Second primary")
    repeated = RuntimeError("Repeated primary leaf")
    primary = BaseExceptionGroup(
        "Primary group",
        [first, BaseExceptionGroup("Nested", [second, repeated, repeated])],
    )
    cleanup_first, cleanup_last = (
        ValueError("First cleanup"),
        RuntimeError("Last cleanup"),
    )
    cleanup = ExceptionGroup(
        "Cleanup group",
        [cleanup_first, ExceptionGroup("Nested cleanup", [cleanup_last])],
    )
    completion_calls = release_calls = 0
    complete = CopyOwner.complete

    def completion() -> None:
        nonlocal completion_calls
        completion_calls += 1
        if completion_calls == 1:
            raise primary

    def finish(copier: CopyOwner, pending: PendingCopy) -> object:
        if phase == "completion":
            copier._completion = completion
        return complete(copier, pending)

    def observe() -> None:
        if phase == "post-observation":
            raise primary

    def release(copier: CopyOwner, tensor: Tensor) -> None:
        nonlocal release_calls
        release_calls += 1
        if release_calls in (1, 97):
            raise cleanup

    monkeypatch.setattr(CopyOwner, "complete", finish)
    monkeypatch.setattr(CopyOwner, "_release_tensor", release)
    with pytest.raises(BaseExceptionGroup) as caught:
        if saved is None:
            _cpu_snapshot_save(scope, source, origin, state, snapshots, observe)
        else:
            _cpu_snapshot_import(target, source, origin, saved, snapshots, observe)
    primary_leaves = [first, second, repeated, repeated]
    cleanup_leaves = [cleanup_first, cleanup_last] * 2
    assert list(_leaves(caught.value)) == primary_leaves + cleanup_leaves
    expected_errors = [
        (
            "complete" if phase == "completion" else phase,
            type(error).__name__,
            str(error),
        )
        for error in primary_leaves
    ] + [("release", type(error).__name__, str(error)) for error in cleanup_leaves]
    operation = snapshots.ledger().operations[-1]
    for errors in (
        operation.copy.errors,
        operation.errors,
        snapshots.ledger().errors,
        target.snapshot_ledger().errors,
    ):
        assert [
            (error.stage, error.kind, error.message) for error in errors
        ] == expected_errors
    assert snapshots._failed and target._snapshot_failed
    assert release_calls == 97
    monkeypatch.undo()
    target.close()
    scope.close()
    snapshots.close()
    weights.close()
