"""Retain answer failures under the inherited CPU storage denials."""

from __future__ import annotations

import test_cpu_snapshot_runtime as rt  # isort: skip

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

import pytest
import torch

from emend import study
from emend.backend import (
    AnswerError,
    BackendError,
    StateBackend,
    StateHandle,
    _execution_error,
)
from emend.context import Query

storage_only = rt.storage_only


class _Message:
    def __init__(self, text: str | BaseException) -> None:
        self.text = text
        self.format_calls = 0

    def __str__(self) -> str:
        self.format_calls += 1
        if isinstance(self.text, BaseException):
            raise self.text
        return self.text

    def __repr__(self) -> str:
        raise AssertionError("Error retention must not call repr")


class _MessageError(_Message, ValueError):
    pass


class _MessageRuntime(_Message, RuntimeError):
    pass


class _MessageOom(_Message, torch.cuda.OutOfMemoryError):
    pass


@pytest.fixture(params=("runtime", "interrupt", "group"))
def formatting_error(request: pytest.FixtureRequest) -> BaseException:
    if request.param == "runtime":
        return RuntimeError("message formatting failed")
    if request.param == "interrupt":
        return KeyboardInterrupt("message formatting interrupted")
    return BaseExceptionGroup(
        "message formatting failed",
        [ValueError("format"), BaseExceptionGroup("nested", [KeyboardInterrupt()])],
    )


@pytest.mark.parametrize(
    "kind", ["oom", "device", "synchronization", "backend", "ownership"]
)
def test_answer_error_preserves_full_printable_text_and_validates_kind(
    kind: str,
) -> None:
    message = "printable " + "x" * 600 + " CuDa marker after 512 " + "z" * 80
    primary = _MessageError(message)
    primary.__dict__["kind"] = kind
    error = AnswerError(primary, (7, 8))
    assert str(error) == message and error.partial_tokens == (7, 8)
    assert error.kind == ("backend" if kind == "ownership" else kind)
    assert primary.format_calls == 1


def test_answer_error_retains_partial_ids_when_formatting_raises(
    formatting_error: BaseException,
) -> None:
    primary = _MessageError(formatting_error)
    error = AnswerError(primary, (7,))
    assert error.partial_tokens == (7,) and error.kind == "backend"
    assert str(error) == "<unprintable exception>"
    assert "cuda" not in str(error).lower()
    assert primary.format_calls == 1


def test_execution_error_leaves_unclassified_and_existing_errors_identical() -> None:
    ordinary = _MessageError(KeyboardInterrupt("must not be formatted"))
    runtime = _MessageRuntime(RuntimeError("format failed"))
    printable = _MessageRuntime("ordinary runtime")
    existing = BackendError("CUDA already classified", kind="synchronization")
    interrupt = KeyboardInterrupt("operation interrupted")
    for error in (ordinary, runtime, printable, existing, interrupt):
        assert _execution_error(error) is error
    assert ordinary.format_calls == 0
    assert runtime.format_calls == printable.format_calls == 1


@pytest.mark.parametrize("kind", ["oom", "device"])
def test_execution_error_classifies_full_printable_text_once(
    kind: Literal["oom", "device"],
) -> None:
    message = "x" * 600 + " CuDa failure " + "y" * 80
    primary = _MessageOom(message) if kind == "oom" else _MessageRuntime(message)
    error = _execution_error(primary)
    assert isinstance(error, BackendError)
    assert str(error) == message and error.kind == kind
    assert error.__cause__ is primary and primary.format_calls == 1


def test_execution_error_keeps_unprintable_oom_category_and_cause() -> None:
    primary = _MessageOom(KeyboardInterrupt("format interrupted"))
    error = _execution_error(primary)
    assert isinstance(error, BackendError)
    assert error.kind == "oom" and error.__cause__ is primary
    assert str(error) == "<unprintable exception>" and primary.format_calls == 1


def _leaves(error: BaseException) -> Iterator[BaseException]:
    if isinstance(error, BaseExceptionGroup):
        for child in error.exceptions:
            yield from _leaves(child)
    else:
        yield error


def test_execution_error_keeps_unchanged_groups_and_repeated_leaf_order() -> None:
    ordinary = _MessageError(RuntimeError("not formatted"))
    runtime = _MessageRuntime(KeyboardInterrupt("format interrupted"))
    interrupt = KeyboardInterrupt("operation interrupted")
    unchanged = BaseExceptionGroup(
        "unchanged", [ordinary, BaseExceptionGroup("inner", [runtime, interrupt])]
    )
    assert _execution_error(unchanged) is unchanged
    oom = _MessageOom(RuntimeError("format failed"))
    device = _MessageRuntime("x" * 600 + " CUDA failure")
    existing = BackendError("already classified", kind="device")
    group = BaseExceptionGroup(
        "outer",
        [
            unchanged,
            ExceptionGroup("classify", [oom, device, oom]),
            existing,
            interrupt,
        ],
    )
    error = _execution_error(group)
    assert isinstance(error, BaseExceptionGroup) and error is not group
    assert error.exceptions[0] is unchanged
    leaves = tuple(_leaves(error))
    assert leaves[:3] == (ordinary, runtime, interrupt)
    assert leaves[-2:] == (existing, interrupt)
    classified = leaves[3:6]
    assert all(isinstance(leaf, BackendError) for leaf in classified)
    assert tuple(leaf.__cause__ for leaf in classified) == (oom, device, oom)
    assert [row.kind for row in study._errors(error, "ask.answer")] == [
        "backend",
        "backend",
        "interrupted",
        "oom",
        "device",
        "oom",
        "device",
        "interrupted",
    ]
    assert ordinary.format_calls == 0 and oom.format_calls == 2
    assert device.format_calls == 1
    assert study._unsafe(study._errors(error, "ask.answer"))


@dataclass
class _Case:
    weights: rt.StorageWeights
    scope: StateBackend
    scratch: StateHandle


@pytest.fixture
def case() -> Iterator[_Case]:
    weights = rt.StorageWeights()
    scope = weights.scope()
    try:
        parent = scope.replay((1,))
        before = scope.fingerprint(parent)
        scratch = scope.fork(parent)
        try:
            yield _Case(weights, scope, scratch)
        finally:
            scope.release(scratch)
            assert scope.fingerprint(parent) == before
    finally:
        assert scope._graph is None and not scope._use_graph
        scope.close()
        ledger = scope.ledger()
        assert (
            ledger.live_states
            == ledger.live_state_bytes
            == ledger.live_readout_bytes
            == 0
        )
        assert not weights._scopes and not weights._snapshot_owners
        weights.close()
        assert weights._model is None and weights.weight_bytes == 0


def _assert_failed_counts(case: _Case, *, emitted: bool) -> None:
    ledger = case.scope.ledger()
    assert ledger.input_tokens == (2 if emitted else 1)
    assert ledger.attempted_input_tokens == (3 if emitted else 2)
    assert ledger.logical_input_tokens == ledger.input_tokens
    assert ledger.logical_attempted_input_tokens == ledger.attempted_input_tokens
    assert ledger.emitted_tokens == int(emitted)
    assert not ledger.token_counts_exact and ledger.partial_reason is not None
    assert (
        ledger.preparation_input_tokens
        == ledger.preparation_attempted_input_tokens
        == 0
    )
    assert ledger.live_graphs == ledger.live_workspace_bytes == 0
    assert ledger.cuda_allocated_bytes is ledger.cuda_reserved_bytes is None


def test_answer_keeps_primary_partial_ids_and_counts_when_formatting_raises(
    case: _Case, formatting_error: BaseException
) -> None:
    primary = _MessageRuntime(formatting_error)
    case.weights.failure = primary
    case.weights.fail_at = case.weights.forward_calls + 2
    with pytest.raises(AnswerError) as caught:
        case.scope.answer(case.scratch, Query("partial", (6,), 3))
    error = caught.value
    assert error.__cause__ is primary and error.kind == "backend"
    assert error.partial_tokens == study._partial_tokens(error) == (7,)
    assert str(error) == "<unprintable exception>" and primary.format_calls == 2
    assert [row.kind for row in study._errors(error, "ask.answer")] == ["backend"]
    _assert_failed_counts(case, emitted=True)


@pytest.mark.parametrize("kind", ["backend", "oom", "device"])
def test_answer_retains_ordered_forward_and_later_accounting_failures(
    case: _Case,
    monkeypatch: pytest.MonkeyPatch,
    kind: Literal["backend", "oom", "device"],
) -> None:
    primary: _MessageRuntime | _MessageOom
    if kind == "oom":
        primary = _MessageOom(KeyboardInterrupt("format interrupted"))
    elif kind == "device":
        primary = _MessageRuntime("x" * 600 + " CuDa failure")
    else:
        primary = _MessageRuntime(RuntimeError("format failed"))
    accounting = RuntimeError("later failure accounting")
    case.weights.failure = primary
    case.weights.fail_at = case.weights.forward_calls + 2
    peak = case.scope._record_peak

    def fail_peak() -> None:
        if case.weights.forward_calls == case.weights.fail_at:
            raise accounting
        peak()

    with monkeypatch.context() as patch:
        patch.setattr(case.scope, "_record_peak", fail_peak)
        with pytest.raises(AnswerError) as caught:
            case.scope.answer(case.scratch, Query("grouped", (6,), 3))
    error = caught.value
    group = error.__cause__
    assert isinstance(group, ExceptionGroup) and len(group.exceptions) == 2
    first, second = group.exceptions
    assert second is accounting
    if kind == "backend":
        assert first is primary
    else:
        assert isinstance(first, BackendError) and first.__cause__ is primary
        assert first.kind == kind
    assert primary.format_calls == 1
    assert error.partial_tokens == study._partial_tokens(error) == (7,)
    rows = study._errors(error, "ask.answer")
    assert [row.kind for row in rows] == [kind, "backend"]
    assert [row.error_type for row in rows] == [type(first).__name__, "RuntimeError"]
    assert study._unsafe(rows) == (kind != "backend")
    _assert_failed_counts(case, emitted=True)


def test_answer_keeps_empty_partial_ids_for_unprintable_pre_emission_failure(
    case: _Case,
) -> None:
    primary = _MessageError(RuntimeError("format failed"))
    case.weights.failure = primary
    case.weights.fail_at = case.weights.forward_calls + 1
    with pytest.raises(AnswerError) as caught:
        case.scope.answer(case.scratch, Query("empty", (6,), 2))
    assert caught.value.__cause__ is primary and caught.value.partial_tokens == ()
    assert study._partial_tokens(caught.value) == () and primary.format_calls == 1
    assert str(caught.value) == "<unprintable exception>"
    _assert_failed_counts(case, emitted=False)


def test_successful_answer_preserves_tokens_and_exact_counts(case: _Case) -> None:
    assert case.scope.answer(case.scratch, Query("success", (6,), 2)) == (7, 7)
    ledger = case.scope.ledger()
    assert ledger.input_tokens == ledger.attempted_input_tokens == 3
    assert ledger.emitted_tokens == 2 and ledger.token_counts_exact
    assert ledger.partial_reason is None and ledger.live_graphs == 0


def test_interrupted_answer_preserves_original_interrupt_and_partial_ids(
    case: _Case,
) -> None:
    primary = KeyboardInterrupt("answer interrupted")
    case.weights.failure = primary
    case.weights.fail_at = case.weights.forward_calls + 2
    with pytest.raises(KeyboardInterrupt) as caught:
        case.scope.answer(case.scratch, Query("interrupted", (6,), 3))
    assert caught.value is primary and study._partial_tokens(primary) == (7,)
    rows = study._errors(primary, "ask.answer")
    assert [row.kind for row in rows] == ["interrupted"] and study._unsafe(rows)
    _assert_failed_counts(case, emitted=True)
