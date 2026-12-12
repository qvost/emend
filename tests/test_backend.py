"""Storage and conversion contracts. These doubles do not test CUDA kernels."""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Literal, Never

import pytest

pytest.importorskip("torch")
pytest.importorskip("fla")

import torch
from fla.models.cache_utils import Cache

from emend.backend import (
    STATE_BYTES,
    CompatibilityError,
    FrozenModel,
    StateOwnershipError,
    convert_checkpoint,
    source_schema,
    split_packed_mlp,
)
from emend.context import Query

if TYPE_CHECKING:
    from torch import Tensor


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
