"""Independent synthetic CPU replay controls. No scientific eligibility follows."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import pytest
import test_cpu_snapshot_runtime as rt
import torch
from fla.models.cache_utils import Cache, FLALayer
from torch import Tensor

from emend import _cpu_snapshot_runtime as cpu
from emend import study as s
from emend._replay_origin import ReplayOrigin
from emend._snapshot_tensors import READOUT_BYTES, STATE_BYTES
from emend.backend import (
    CompatibilityError,
    SnapshotHandle,
    SnapshotOwner,
    StateBackend,
    StateHandle,
)
from emend.context import (
    Delete,
    DeletionRequest,
    Query,
    RecordId,
    Revision,
    SealedSource,
    TokenIds,
    Workload,
)

storage_only = rt.storage_only
source = rt.source
_PAYLOAD_BYTES = STATE_BYTES + READOUT_BYTES
_EXPECTED: dict[frozenset[RecordId], TokenIds] = {
    frozenset(): (1, 5, 6, 7, 8),
    frozenset({RecordId("0")}): (1, 6, 7, 8),
    frozenset({RecordId("1")}): (1, 5, 7, 8),
    frozenset({RecordId("0"), RecordId("1")}): (1, 7, 8),
}


def _retained(source: SealedSource, revision: Revision) -> TokenIds:
    """Check the resolved stream against a literal prefix and record ledger."""
    assert source._prefix == (1,)
    assert tuple((record.id, record.tokens) for record in source._records) == (
        ("0", (5,)),
        ("1", (6,)),
        ("2", (7,)),
        ("3", (8,)),
    )
    tokens = source.retained_tokens(revision)
    assert tokens == _EXPECTED[revision.deleted]
    assert len(tokens) == revision.retained_tokens
    return tokens


def _layer_fields(layer: FLALayer) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    recurrent = cast(Tensor, layer.state["recurrent_state"])
    conv = cast(tuple[Tensor, Tensor, Tensor], layer.state["conv_state"])
    return recurrent, *conv


class TokenWeights(rt.StorageWeights):
    """Reuse the frozen placeholder with a separate bounded integer writer.

    For layer l, field f and each token t, every cell advances by
    x' = (3*x + (f+1)*(t % 127) + l+1) % 127. Initial cells are their index
    modulo 127, with history cell 1 initialized to zero. Cells 0, 2 and 3
    retain negative zero, field identity and positive zero respectively.
    Products and sums are integers below 1024, exactly represented in FP32.
    BF16 fields compute in FP32 and receive integers 0..126 without rounding.
    """

    def __init__(self) -> None:
        super().__init__()
        assert self._model is not None
        with torch.no_grad():
            for parameter in self._model.parameters():
                parameter.zero_()
        self.inputs: list[TokenIds] = []

    def _forward(self, cache: Cache, tokens: TokenIds) -> Tensor:
        self.forward_calls += 1
        self.inputs.append(tokens)
        assert self.frozen_eval and self.device == torch.device("cpu")
        assert tokens and all(
            type(token) is int and 0 <= token < 32000 for token in tokens
        )
        for token in tokens:
            for layer in range(24):
                fields: tuple[Tensor, ...]
                if layer < len(cache.layers):
                    fields = _layer_fields(cache.layers[layer])
                else:
                    fields = tuple(
                        self._initial(
                            (1, 4, 256, 256) if field == 0 else (1, 1024, 4),
                            torch.float32 if field == 0 else torch.bfloat16,
                        )
                        for field in range(4)
                    )
                for field, tensor in enumerate(fields):
                    increment = (field + 1) * (token % 127) + layer + 1
                    if tensor.dtype == torch.float32:
                        tensor.mul_(3).add_(increment).remainder_(127)
                    else:
                        tensor.copy_(
                            tensor.float().mul_(3).add_(increment).remainder_(127)
                        )
                    flat = tensor.flatten()
                    flat[0], flat[2], flat[3] = -0.0, 4 * layer + field + 1, 0.0
                cache.update(
                    recurrent_state=fields[0],
                    conv_state=(fields[1], fields[2], fields[3]),
                    layer_idx=layer,
                    offset=1,
                )
        history = int(_layer_fields(cache.layers[0])[0].flatten()[1].item())
        # Every readout cell depends on history. Only the chosen ID is positive.
        logits = (
            torch.arange(32000, dtype=torch.int32)
            .add_(history)
            .remainder_(31)
            .add_(1)
            .neg_()
            .to(torch.bfloat16)
            .reshape(1, 1, 32000)
        )
        preferred = 2 if history % 7 == 0 else 7 + history % 11
        logits.flatten()[0], logits.flatten()[1] = -0.0, 0.0
        logits[..., preferred] = 127
        return logits

    @staticmethod
    def _initial(shape: tuple[int, ...], dtype: torch.dtype) -> Tensor:
        count = 1
        for dimension in shape:
            count *= dimension
        tensor = (
            torch.arange(count, dtype=torch.int32)
            .remainder_(127)
            .to(dtype)
            .reshape(shape)
        )
        tensor.flatten()[1] = 0
        return tensor


@dataclass(frozen=True)
class _Payload:
    cache: Cache
    logits: Tensor
    cursor: int


def _payload(scope: StateBackend, state: StateHandle) -> _Payload:
    allocation = scope._get(state)
    assert allocation.cache is not None and allocation.logits is not None
    return _Payload(allocation.cache, allocation.logits, state.cursor)


def _saved(owner: SnapshotOwner, snapshot: SnapshotHandle) -> _Payload:
    operation = owner._get(snapshot)
    assert operation.ready is not None
    payload = operation.copier._get(operation.ready).payload
    assert payload is not None
    return _Payload(payload.cache, payload.logits, payload.cursor)


def _containers(payload: _Payload) -> tuple[object, ...]:
    return (
        payload.cache,
        payload.cache.layers,
        *(
            container
            for layer in payload.cache.layers
            for container in (layer, layer.state, layer.state["conv_state"])
        ),
    )


def _interval(tensor: Tensor) -> tuple[int, int]:
    storage = tensor.untyped_storage()
    return storage.data_ptr(), storage.data_ptr() + storage.nbytes()


def _checked_fields(payload: _Payload) -> tuple[Tensor, ...]:
    """Check all required metadata and all 26 cursors independently of the copier."""
    cache, cursor = payload.cache, payload.cursor
    assert type(cursor) is int and 0 < cursor <= 2048
    assert type(cache) is Cache
    assert set(vars(cache)) == {
        "layers",
        "layer_class_to_replicate",
        "offloading",
        "_seen_tokens",
    }
    assert type(cache.layers) is list and len(cache.layers) == 24
    assert cache.layer_class_to_replicate is FLALayer and cache.offloading is False
    assert type(cache._seen_tokens) is int and cache._seen_tokens == cursor
    fields: list[Tensor] = []
    for layer in cache.layers:
        assert type(layer) is FLALayer
        assert set(vars(layer)) == {
            "keys",
            "values",
            "is_initialized",
            "state",
            "_seen_tokens",
            "window_size",
            "is_sliding",
            "device",
        }
        assert type(layer._seen_tokens) is int and layer._seen_tokens == cursor
        assert layer.is_initialized is True and layer.window_size is None
        assert layer.is_sliding is False and layer.keys is None and layer.values is None
        assert torch.device(layer.device) == torch.device("cpu")
        assert type(layer.state) is dict
        assert set(layer.state) == {
            "recurrent_state",
            "conv_state",
            "attn_state",
            "ffn_state",
        }
        assert layer.state["attn_state"] is None and layer.state["ffn_state"] is None
        assert (
            type(layer.state["conv_state"]) is tuple
            and len(layer.state["conv_state"]) == 3
        )
        fields.extend(_layer_fields(layer))
    fields.append(payload.logits)
    assert len(fields) == 97
    for index, tensor in enumerate(fields):
        shape = (
            (1, 1, 32000)
            if index == 96
            else (1, 4, 256, 256)
            if index % 4 == 0
            else (1, 1024, 4)
        )
        dtype = torch.float32 if index < 96 and index % 4 == 0 else torch.bfloat16
        assert type(tensor) is Tensor and tuple(tensor.shape) == shape
        assert tensor.dtype == dtype and tensor.device == torch.device("cpu")
        assert tensor.layout == torch.strided and tensor.is_contiguous()
        assert not tensor.requires_grad and tensor.grad_fn is None
        assert tensor.storage_offset() == 0
        assert (
            tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()
        )
        assert bool(torch.isfinite(tensor).all())
        bits = tensor.flatten().view(
            torch.int32 if dtype == torch.float32 else torch.int16
        )
        assert bits[0].item() == (-2147483648 if dtype == torch.float32 else -32768), (
            "negative-zero bits"
        )
        assert bits[1 if index == 96 else 3].item() == 0, "positive-zero bits"
    assert (
        sum(tensor.numel() * tensor.element_size() for tensor in fields[:96])
        == STATE_BYTES
    )
    assert fields[-1].numel() * fields[-1].element_size() == READOUT_BYTES
    containers = _containers(payload)
    assert len(containers) == len({id(container) for container in containers}) == 74
    return tuple(fields)


def _assert_disjoint(*payloads: _Payload) -> None:
    """Compare full intervals and fresh containers while every payload is live."""
    fields = tuple(
        tensor for payload in payloads for tensor in _checked_fields(payload)
    )
    containers = tuple(
        container for payload in payloads for container in _containers(payload)
    )
    assert len({id(container) for container in containers}) == len(containers)
    assert len({id(tensor) for tensor in fields}) == len(fields)
    spans = sorted(_interval(tensor) for tensor in fields)
    assert all(
        left[1] <= right[0] for left, right in zip(spans, spans[1:], strict=False)
    )


def _assert_complete(actual: _Payload, reference: _Payload) -> None:
    first, second = _checked_fields(actual), _checked_fields(reference)
    assert actual.cursor == reference.cursor
    _assert_disjoint(actual, reference)
    for index, (left, right) in enumerate(zip(first, second, strict=True)):
        assert torch.equal(left.view(torch.uint8), right.view(torch.uint8)), (
            f"raw field {index}"
        )


@dataclass(frozen=True)
class _Frozen:
    cursor: int
    cursors: tuple[int, ...]
    containers: tuple[int, ...]
    intervals: tuple[tuple[int, int], ...]
    raw: tuple[bytes, ...]


def _freeze(payload: _Payload) -> _Frozen:
    fields = _checked_fields(payload)
    return _Frozen(
        payload.cursor,
        (
            payload.cache._seen_tokens,
            *(layer._seen_tokens for layer in payload.cache.layers),
        ),
        tuple(id(container) for container in _containers(payload)),
        tuple(_interval(tensor) for tensor in fields),
        tuple(tensor.view(torch.uint8).numpy().tobytes() for tensor in fields),
    )


def _assert_frozen(payload: _Payload, frozen: _Frozen) -> None:
    # Keep complete bytes, rather than accepting a fingerprint as the comparison.
    assert _freeze(payload) == frozen


def _close_weights(weights: TokenWeights) -> None:
    failures: list[BaseException] = []
    for resource in (
        *tuple(weights._scopes),
        *tuple(weights._snapshot_owners),
        weights,
    ):
        try:
            resource.close()
        except BaseException as error:
            failures.append(error)
    if failures:
        raise BaseExceptionGroup("Synthetic storage cleanup failed", failures)
    assert (
        not weights._scopes and not weights._snapshot_owners and weights._model is None
    )


@dataclass(frozen=True)
class _Replay:
    weights: TokenWeights
    scope: StateBackend
    state: StateHandle


@contextmanager
def _ordinary(tokens: TokenIds, *, suffix: TokenIds = ()) -> Iterator[_Replay]:
    """Fresh weights and ordinary replay only. Snapshot reuse is absent."""
    weights = TokenWeights()
    scope: StateBackend | None = None
    try:
        scope = weights.scope()
        assert scope.token_step and not scope._use_graph and scope._graph is None
        assert not weights._snapshot_owners
        state = scope.replay(tokens)
        if suffix:
            state = scope.consume(state, suffix)
        assert (
            tuple(token for call in weights.inputs for token in call) == tokens + suffix
        )
        assert all(len(call) == 1 for call in weights.inputs)
        assert (
            scope.ledger().input_tokens == weights.forward_calls == len(tokens + suffix)
        )
        yield _Replay(weights, scope, state)
    finally:
        try:
            assert not weights._snapshot_owners
            if scope is not None:
                assert not scope.snapshot_ledger().operations
        finally:
            _close_weights(weights)


def _compare_ordinary(
    scope: StateBackend, state: StateHandle, tokens: TokenIds
) -> None:
    weights = scope._weights
    assert isinstance(weights, TokenWeights)
    before = tuple(weights.inputs)
    with _ordinary(tokens) as reference:
        assert (
            reference.weights is not weights
            and reference.weights._model is not weights._model
        )
        _assert_complete(
            _payload(scope, state), _payload(reference.scope, reference.state)
        )
        assert not reference.weights._snapshot_owners
    assert tuple(weights.inputs) == before


def _compare_answer(
    scope: StateBackend,
    scratch: StateHandle,
    history: TokenIds,
    query: Query,
    emitted: TokenIds,
) -> None:
    """Compare a fresh reference branch and a complete unsegmented replay."""
    weights = scope._weights
    assert isinstance(weights, TokenWeights)
    before = tuple(weights.inputs)
    with _ordinary(history) as reference:
        branch = reference.scope.fork(reference.state)
        output = reference.scope.answer(branch, query)
        assert output == emitted
        _assert_complete(_payload(scope, scratch), _payload(reference.scope, branch))
        complete = history + query.tokens + emitted[:-1]
        assert (
            tuple(token for call in reference.weights.inputs for token in call)
            == complete
        )
        with _ordinary(complete) as concatenated:
            _assert_complete(
                _payload(scope, scratch),
                _payload(concatenated.scope, concatenated.state),
            )
            _assert_complete(
                _payload(reference.scope, branch),
                _payload(concatenated.scope, concatenated.state),
            )
        assert scratch.cursor == branch.cursor == len(complete)
    assert tuple(weights.inputs) == before
    assert scope._get(scratch).origin is None and scope._get(scratch).scratch


def test_writer_has_a_manually_checked_history_and_field_layer_discrimination() -> None:
    # (1,5): layer 0 recurrent 0 -> 2 -> 12; conv 0: 0 -> 3 -> 20.
    # Layer 1 recurrent: 0 -> 3 -> 16. Layer 23 conv 2: 0 -> 28 -> 1.
    with _ordinary((1, 5)) as reference:
        fields = _checked_fields(_payload(reference.scope, reference.state))
        assert [int(fields[index].flatten()[1].item()) for index in (0, 1, 4, 95)] == [
            12,
            20,
            16,
            1,
        ]
        assert [int(fields[index].flatten()[4].item()) for index in (0, 1, 4, 95)] == [
            48,
            56,
            52,
            37,
        ]
        assert [int(tensor.flatten()[2].item()) for tensor in fields[:96]] == list(
            range(1, 97)
        )
        assert (
            len({int(fields[index].flatten()[1].item()) for index in range(0, 96, 4)})
            == 24
        )
        for index in range(0, 96, 4):
            assert (
                len(
                    {
                        int(tensor.flatten()[1].item())
                        for tensor in fields[index : index + 4]
                    }
                )
                == 4
            )
        logits = fields[-1].flatten()
        assert int(logits.argmax().item()) == 8
        assert [int(logits[index].item()) for index in (2, 8, 31999)] == [-15, 127, -20]
        assert all(bool((tensor == tensor.trunc()).all()) for tensor in fields)
        with _ordinary((1, 5)) as other:
            _assert_complete(
                _payload(reference.scope, reference.state),
                _payload(other.scope, other.state),
            )


@pytest.mark.parametrize("wrong", [(1, 5, 9), (1, 6, 5)])
def test_writer_detects_token_values_and_equal_length_permutations(
    wrong: TokenIds,
) -> None:
    with _ordinary((1, 5, 6)) as reference, _ordinary(wrong) as changed:
        first, second = (
            _payload(reference.scope, reference.state),
            _payload(changed.scope, changed.state),
        )
        assert first.cursor == second.cursor == 3
        assert not torch.equal(
            first.logits.view(torch.uint8), second.logits.view(torch.uint8)
        )
        with pytest.raises(AssertionError, match="raw field"):
            _assert_complete(first, second)


@pytest.mark.parametrize("field", [0, 95, 96])
def test_complete_comparison_rejects_signed_zero_bit_changes(field: int) -> None:
    with _ordinary((1, 5)) as reference, _ordinary((1, 5)) as changed:
        first, second = (
            _payload(reference.scope, reference.state),
            _payload(changed.scope, changed.state),
        )
        _assert_complete(first, second)
        original = _checked_fields(first)[field]
        corrupted = _checked_fields(second)[field]
        corrupted.flatten()[0] = 0.0
        assert torch.equal(original, corrupted)  # Numeric equality misses the sign bit.
        with pytest.raises(AssertionError, match="negative-zero bits"):
            _assert_complete(first, second)


def test_every_causal_miss_and_hit_matches_independent_retained_replay(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource
) -> None:
    weights = TokenWeights()
    schedules = rt.schedules(source)
    workloads = schedules + tuple(
        (name + "-repeat", workload) for name, workload in schedules[:2]
    )
    demand, fork, answer = (
        cpu._CpuContext.demand,
        StateBackend.fork,
        StateBackend.answer,
    )
    observed: list[tuple[ReplayOrigin, str, int | None]] = []
    observed_tokens: dict[ReplayOrigin, TokenIds] = {}
    contexts: list[cpu._CpuContext] = []
    branch_parents: dict[
        tuple[int, int], tuple[StateHandle, _Frozen, SnapshotHandle, _Frozen]
    ] = {}

    def demanded(
        context: cpu._CpuContext,
        runtime: s._TreatmentRuntime,
        revision: Revision,
        tokens: TokenIds,
        stage: Literal["setup", "delete"],
        event_index: int | None,
    ) -> tuple[s._State, ReplayOrigin]:
        expected_tokens = _retained(source, revision)
        assert tokens == expected_tokens
        before = tuple(weights.inputs)
        state, origin = demand(context, runtime, revision, tokens, stage, event_index)
        scope = rt.scope_of(runtime)
        assert scope._weights is weights and isinstance(state, StateHandle)
        assert any(state is owned for owned in runtime._owned)
        assert context.active_request is not None and context.pending is not None
        index = context.active_request
        row = context.requests[index]
        assert row.origin == origin and row.status == "unattempted"
        assert row.lookup in ("hit", "miss")
        assert (row.workload, row.stage, row.event_index) == (
            context.current_workload,
            stage,
            event_index,
        )
        if row.lookup == "miss":
            assert origin not in context.handles and context.pending.handle is not None
            snapshot = context.pending.handle
            assert tuple(weights.inputs[len(before) :]) == tuple(
                (token,) for token in tokens
            )
        else:
            assert context.pending.handle is None and tuple(weights.inputs) == before
            snapshot, saved_by = context.handles[origin]
            assert row.saved_by == saved_by < index
            previous = context.requests[saved_by]
            assert (
                previous.lookup == "miss"
                and previous.status == "complete"
                and previous.origin == origin
            )
            assert scope._get(state).replay_tokens_sha256 is None
        assert context.owner is not None
        diagnostic_inputs = tuple(weights.inputs)
        with _ordinary(expected_tokens) as reference:
            assert reference.weights._model is not weights._model
            actual, ordinary = (
                _payload(scope, state),
                _payload(reference.scope, reference.state),
            )
            _assert_complete(actual, ordinary)
            _assert_complete(_saved(context.owner, snapshot), ordinary)
            _assert_disjoint(actual, ordinary, _saved(context.owner, snapshot))
            if row.lookup == "miss":
                wrong = (*expected_tokens[:-1], expected_tokens[-1] + 1)
                with _ordinary(wrong) as wrong_reference:
                    with pytest.raises(AssertionError, match="raw field"):
                        _assert_complete(
                            actual,
                            _payload(wrong_reference.scope, wrong_reference.state),
                        )
        assert tuple(weights.inputs) == diagnostic_inputs
        observed.append((origin, row.lookup, row.saved_by))
        assert observed_tokens.setdefault(origin, expected_tokens) == expected_tokens
        if not contexts:
            contexts.append(context)
        assert contexts[0] is context
        return state, origin

    def forked(scope: StateBackend, parent: StateHandle) -> StateHandle:
        if scope._weights is not weights:
            return fork(scope, parent)
        context = contexts[0]
        origin = scope._get(parent).origin
        assert origin is not None and origin in context.handles
        snapshot, saved_by = context.handles[origin]
        assert context.requests[saved_by].status == "complete"
        assert context.pending is None and context.owner is not None
        parent_before, saved_before = (
            _freeze(_payload(scope, parent)),
            _freeze(_saved(context.owner, snapshot)),
        )
        child = fork(scope, parent)
        _assert_complete(_payload(scope, parent), _payload(scope, child))
        _assert_disjoint(
            _payload(scope, child),
            _payload(scope, parent),
            _saved(context.owner, snapshot),
        )
        branch_parents[id(scope), child._serial] = (
            parent,
            parent_before,
            snapshot,
            saved_before,
        )
        return child

    def answered(scope: StateBackend, scratch: StateHandle, query: Query) -> TokenIds:
        output = cast(TokenIds, answer(scope, scratch, query))
        if scope._weights is weights:
            parent, frozen, snapshot, saved_before = branch_parents.pop(
                (id(scope), scratch._serial)
            )
            context = contexts[0]
            assert context.owner is not None
            origin = scope._get(parent).origin
            assert origin is not None
            _compare_answer(scope, scratch, observed_tokens[origin], query, output)
            _assert_frozen(_payload(scope, parent), frozen)
            _assert_frozen(_saved(context.owner, snapshot), saved_before)
            _assert_disjoint(
                _payload(scope, parent),
                _payload(scope, scratch),
                _saved(context.owner, snapshot),
            )
        return output

    monkeypatch.setattr(cpu._CpuContext, "demand", demanded)
    monkeypatch.setattr(StateBackend, "fork", forked)
    monkeypatch.setattr(StateBackend, "answer", answered)
    try:
        result = rt.run(tmp_path, source, workloads, weights)
        assert result.status == "complete" and result.physical_closed, result.exceptions
        assert (
            not result.scientific_eligible
            and result.mechanism == "cpu-causal-snapshots-v1"
        )
        assert len(observed) == len(result.requests) == 14 and not branch_parents
        assert [lookup for _, lookup, _ in observed] == [
            "miss",
            "miss",
            "miss",
            "hit",
            "miss",
            "hit",
            "hit",
            "hit",
            "hit",
            "hit",
            "hit",
            "hit",
            "hit",
            "hit",
        ]
        for origin in observed_tokens:
            assert {
                lookup
                for observed_origin, lookup, _ in observed
                if observed_origin == origin
            } == {"miss", "hit"}
        assert {origin.revision_id for origin, _, _ in observed} == {
            origin.revision_id for origin in result.published_origins
        }
        assert len(result.published_origins) == 4
        assert all(row.status == "complete" for row in result.requests)
        for index, row in enumerate(result.requests):
            assert observed[index] == (row.origin, row.lookup, row.saved_by)
            if row.lookup == "hit":
                assert row.saved_by is not None and row.saved_by < index
                prior = result.requests[row.saved_by]
                assert (prior.origin, prior.lookup, prior.status) == (
                    row.origin,
                    "miss",
                    "complete",
                )
        assert (
            result.attempted_input_tokens
            == weights.forward_calls
            == len(weights.inputs)
        )
        final_counts = []
        for item in result.scope_ledgers:
            assert item.final_attempted_input_tokens is not None
            assert item.final_memory and item.final_memory.token_counts_exact
            final_counts.append(item.final_attempted_input_tokens)
        assert sum(final_counts) == weights.forward_calls
        assert result.context_ledger is not None
        operations = result.context_ledger.operations
        assert len(operations) == 14
        assert [operation.kind for operation in operations] == [
            "save",
            "save",
            "save",
            "import",
            "save",
            "import",
            "import",
            "import",
            "import",
            "import",
            "import",
            "import",
            "import",
            "import",
        ]
        assert (
            sum(operation.copy.copy_confirmed_bytes.total for operation in operations)
            == 14 * _PAYLOAD_BYTES
        )
        assert (
            sum(operation.transferred_bytes.total for operation in operations)
            == 10 * _PAYLOAD_BYTES
        )
        assert all(
            event.answer is None or event.answer.score is None
            for treatment in result.treatments
            for event in treatment.events
        )
        assert not (tmp_path / "artifacts").exists()
    finally:
        _close_weights(weights)


def test_continuations_branches_eos_bound_and_release_match_fresh_replay(
    source: SealedSource,
) -> None:
    weights = TokenWeights()
    tokens = _retained(source, source.base)
    origin = cpu._origin(source, source.base, "c" * 64, "d" * 64)
    try:
        owner = weights._cpu_snapshot_owner(source, base_origin=origin)
        first = weights.scope()
        original = first.replay(tokens)
        first.bind_origin(original, tokens=tokens, origin=origin)
        original_before = _freeze(_payload(first, original))
        snapshot = first.save_snapshot(
            original,
            snapshots=owner,
            revision=source.base,
            expected=origin,
            post_observation=lambda: None,
        )
        saved_before = _freeze(_saved(owner, snapshot))
        second = weights.scope()
        imported_a = first.materialize_snapshot(
            snapshot,
            snapshots=owner,
            revision=source.base,
            expected=origin,
            post_observation=lambda: None,
        )
        imported_b = second.materialize_snapshot(
            snapshot,
            snapshots=owner,
            revision=source.base,
            expected=origin,
            post_observation=lambda: None,
        )
        assert weights.forward_calls == 5
        with _ordinary(tokens) as reference:
            for scope, state in (
                (first, original),
                (first, imported_a),
                (second, imported_b),
            ):
                _assert_complete(
                    _payload(scope, state), _payload(reference.scope, reference.state)
                )
                scope.validate_origin(state, expected=origin)
            _assert_complete(
                _saved(owner, snapshot), _payload(reference.scope, reference.state)
            )
            _assert_disjoint(
                _payload(first, original),
                _payload(first, imported_a),
                _payload(second, imported_b),
                _saved(owner, snapshot),
                _payload(reference.scope, reference.state),
            )
        parent_a, parent_b = (
            _freeze(_payload(first, imported_a)),
            _freeze(_payload(second, imported_b)),
        )
        suffix_a, suffix_b = (30, 31), (40, 41)
        continued_a = first.consume(imported_a, suffix_a)
        continued_b = second.consume(imported_b, suffix_b)
        assert continued_a is not imported_a and continued_b is not imported_b
        for scope, state, suffix in (
            (first, continued_a, suffix_a),
            (second, continued_b, suffix_b),
        ):
            assert (
                scope._get(state).origin is None
                and scope._get(state).replay_tokens_sha256 is None
            )
            with pytest.raises(CompatibilityError, match="fresh validated replay"):
                scope.bind_origin(state, tokens=tokens + suffix, origin=origin)
            with (
                _ordinary(tokens, suffix=suffix) as segmented,
                _ordinary(tokens + suffix) as concatenated,
            ):
                _assert_complete(
                    _payload(scope, state), _payload(segmented.scope, segmented.state)
                )
                _assert_complete(
                    _payload(scope, state),
                    _payload(concatenated.scope, concatenated.state),
                )
                _assert_complete(
                    _payload(segmented.scope, segmented.state),
                    _payload(concatenated.scope, concatenated.state),
                )
        _assert_frozen(_payload(first, original), original_before)
        _assert_frozen(_payload(first, imported_a), parent_a)
        _assert_frozen(_payload(second, imported_b), parent_b)
        _assert_frozen(_saved(owner, snapshot), saved_before)
        _assert_disjoint(
            _payload(first, original),
            _payload(first, imported_a),
            _payload(second, imported_b),
            _payload(first, continued_a),
            _payload(second, continued_b),
            _saved(owner, snapshot),
        )
        continued_a_before, continued_b_before = (
            _freeze(_payload(first, continued_a)),
            _freeze(_payload(second, continued_b)),
        )
        branch_a, branch_b = first.fork(continued_a), second.fork(continued_b)
        _assert_complete(_payload(first, branch_a), _payload(first, continued_a))
        _assert_complete(_payload(second, branch_b), _payload(second, continued_b))
        branch_b_before = _freeze(_payload(second, branch_b))
        mutation = first.fork(continued_a)
        _assert_disjoint(
            _payload(first, mutation),
            _payload(first, branch_a),
            _payload(second, branch_b),
            _payload(first, continued_a),
            _payload(second, continued_b),
            _saved(owner, snapshot),
        )
        for tensor in _checked_fields(_payload(first, mutation)):
            tensor.flatten()[10].add_(1)
        with pytest.raises(AssertionError, match="raw field"):
            _assert_complete(_payload(first, mutation), _payload(first, continued_a))
        _assert_frozen(_payload(first, continued_a), continued_a_before)
        _assert_frozen(_payload(second, continued_b), continued_b_before)
        _assert_frozen(_payload(second, branch_b), branch_b_before)
        _assert_frozen(_saved(owner, snapshot), saved_before)
        first.release(mutation)
        # Literal history cells: 39 -> 21 -> 95 -> 0, so the first answer is EOS 2.
        eos_query = Query("eos", (95,), 128)
        eos = first.answer(branch_a, eos_query)
        assert eos == (2,) and first.ledger().emitted_tokens == 1
        _compare_answer(first, branch_a, tokens + suffix_a, eos_query, eos)
        _assert_frozen(_payload(first, continued_a), continued_a_before)
        _assert_frozen(_payload(first, imported_a), parent_a)
        _assert_frozen(_payload(first, original), original_before)
        _assert_frozen(_payload(second, branch_b), branch_b_before)
        _assert_frozen(_saved(owner, snapshot), saved_before)
        first.close()
        assert (
            first.ledger().live_states
            == first.ledger().live_state_bytes
            == first.ledger().live_readout_bytes
            == 0
        )
        _assert_frozen(_payload(second, branch_b), branch_b_before)
        _assert_frozen(_payload(second, imported_b), parent_b)
        _assert_frozen(_payload(second, continued_b), continued_b_before)
        third = weights.scope()
        before_import = tuple(weights.inputs)
        rematerialized = third.materialize_snapshot(
            snapshot,
            snapshots=owner,
            revision=source.base,
            expected=origin,
            post_observation=lambda: None,
        )
        assert tuple(weights.inputs) == before_import
        third.validate_origin(rematerialized, expected=origin)
        _compare_ordinary(third, rematerialized, tokens)
        _assert_frozen(_saved(owner, snapshot), saved_before)
        _assert_frozen(_payload(second, branch_b), branch_b_before)
        _assert_disjoint(
            _payload(third, rematerialized),
            _payload(second, branch_b),
            _payload(second, continued_b),
            _payload(second, imported_b),
            _saved(owner, snapshot),
        )
        # 39 -> 31 -> 8 -> 58. Feedback 10 maps 58 to 58, with no EOS.
        bound_query = Query("bound", (33,), 128)
        bound = second.answer(branch_b, bound_query)
        assert bound == (10,) * 128 and 2 not in bound
        assert second.ledger().emitted_tokens == 128 and branch_b.cursor == 135
        _compare_answer(second, branch_b, tokens + suffix_b, bound_query, bound)
        _assert_frozen(_payload(second, imported_b), parent_b)
        _assert_frozen(_payload(second, continued_b), continued_b_before)
        _assert_frozen(_saved(owner, snapshot), saved_before)
        _compare_ordinary(third, rematerialized, tokens)
        _assert_disjoint(
            _payload(third, rematerialized),
            _payload(second, branch_b),
            _payload(second, continued_b),
            _payload(second, imported_b),
            _saved(owner, snapshot),
        )
        assert weights.forward_calls == len(weights.inputs) == 138
        assert (
            tuple(token for call in weights.inputs for token in call)
            == tokens + suffix_a + suffix_b + (95, 33) + (10,) * 127
        )
        second.close()
        _compare_ordinary(third, rematerialized, tokens)
        _assert_frozen(_saved(owner, snapshot), saved_before)
        third.close()
        owner.close()
        assert owner.ledger().closed and owner.ledger().live_bytes.total == 0
        assert owner.ledger().source_leases == owner.ledger().lent_copies == 0
        assert all(
            operation.copy.model_inputs == 0 for operation in owner.ledger().operations
        )
    finally:
        _close_weights(weights)


def test_repeated_deletion_preserves_identity_bytes_and_all_work(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource
) -> None:
    weights = TokenWeights()
    deletion = source.delete(source.base, frozenset({RecordId("0")}))
    repeated = source.delete(deletion.target, frozenset({RecordId("0")}))
    workloads = (
        ("noop", Workload((Delete(deletion), Delete(repeated), Delete(repeated)))),
    )
    delete = s._TreatmentRuntime.delete
    unchanged: list[StateHandle] = []

    def deleted(
        runtime: s._TreatmentRuntime, request: DeletionRequest, index: int = 0
    ) -> s._EventResult:
        if request.prior != request.target:
            return delete(runtime, request, index)
        scope = rt.scope_of(runtime)
        assert isinstance(runtime.recorder, cpu._CpuRecorder)
        context = runtime.recorder.context
        owner = context.owner
        state = runtime._accepted
        assert (
            owner is not None
            and isinstance(state, StateHandle)
            and runtime.revision is not None
        )
        accepted_origin = scope._get(state).origin
        assert accepted_origin is not None
        snapshot = context.handles[accepted_origin][0]
        _compare_ordinary(scope, state, _retained(source, runtime.revision))
        before = (
            state,
            runtime.revision,
            tuple(weights.inputs),
            scope.ledger(),
            owner.ledger(),
            tuple(context.requests),
            dict(context.handles),
            _freeze(_payload(scope, state)),
            _freeze(_saved(owner, snapshot)),
        )
        result = delete(runtime, request, index)
        after = (
            runtime._accepted,
            runtime.revision,
            tuple(weights.inputs),
            scope.ledger(),
            owner.ledger(),
            tuple(context.requests),
            dict(context.handles),
            _freeze(_payload(scope, state)),
            _freeze(_saved(owner, snapshot)),
        )
        assert before == after and runtime._accepted is state
        assert [attempt.stage for attempt in result.attempts] == ["delete.admission"]
        assert result.outcome == "unchanged" and not result.adopted
        unchanged.append(state)
        return result

    monkeypatch.setattr(s._TreatmentRuntime, "delete", deleted)
    try:
        result = rt.run(tmp_path, source, workloads, weights)
        assert result.status == "complete" and result.physical_closed, result.exceptions
        assert not result.scientific_eligible
        assert len(unchanged) == 2 and unchanged[0] is unchanged[1]
        assert len(result.requests) == 2
        assert [(row.lookup, row.status) for row in result.requests] == [
            ("miss", "complete"),
            ("miss", "complete"),
        ]
        assert result.attempted_input_tokens == weights.forward_calls == 9
        assert result.context_ledger is not None
        assert [operation.kind for operation in result.context_ledger.operations] == [
            "save",
            "save",
        ]
    finally:
        _close_weights(weights)


@pytest.mark.parametrize("later_hit", [False, True])
def test_actual_copy_observation_failure_preserves_classification_and_null_later_rows(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    source: SealedSource,
    later_hit: bool,
) -> None:
    weights = TokenWeights()
    deletion = source.delete(source.base, frozenset({RecordId("0")}))
    workloads = (
        ("one", Workload(())),
        ("two", Workload(())),
        ("later", Workload((Delete(deletion),))),
    )
    observe = cpu._CpuRecorder._observe
    marker = RuntimeError("synthetic copy observation failure")
    failed_at: list[tuple[str, int, int]] = []

    def observed(recorder: cpu._CpuRecorder, stage: str) -> None:
        observe(recorder, stage)
        context = recorder.context
        if (
            context.current_workload != ("two" if later_hit else "one")
            or stage != "setup.copy-post-observation"
        ):
            return
        assert (
            not failed_at
            and context.active_request is not None
            and context.owner is not None
        )
        index = context.active_request
        row = context.requests[index]
        assert row.lookup == ("hit" if later_hit else "miss")
        ledger = context.owner.ledger()
        operation = ledger.operations[-1]
        assert operation.kind == ("import" if later_hit else "save")
        assert (
            operation.copy.allocated_bytes.total
            == operation.copy.copy_confirmed_bytes.total
            == _PAYLOAD_BYTES
        )
        assert (
            operation.copy.allocation_attempts == 97
            and operation.copy.copy_unknown_bytes.total == 0
        )
        scope = rt.scope_of(context.runtimes[-1][1])
        before = tuple(weights.inputs)
        with _ordinary(_retained(source, source.base)) as reference:
            if later_hit:
                assert row.saved_by == 0 and context.requests[0].status == "complete"
                snapshot, saved_by = context.handles[row.origin]
                assert saved_by == 0
                _assert_complete(
                    _saved(context.owner, snapshot),
                    _payload(reference.scope, reference.state),
                )
            else:
                assert row.origin not in context.handles
                state = context.runtimes[-1][1]._owned[-1]
                assert isinstance(state, StateHandle)
                _assert_complete(
                    _payload(scope, state), _payload(reference.scope, reference.state)
                )
        assert tuple(weights.inputs) == before
        failed_at.append((row.lookup, index, weights.forward_calls))
        raise marker

    monkeypatch.setattr(cpu._CpuRecorder, "_observe", observed)
    try:
        result = rt.run(tmp_path, source, workloads, weights)
        failed_index = int(later_hit)
        assert failed_at == [("hit" if later_hit else "miss", failed_index, 5)]
        assert (
            result.status == "failed"
            and result.physical_closed
            and not result.scientific_eligible
        )
        assert result.primary_error is not None and result.cleanup_errors == ()
        failed = result.requests[failed_index]
        assert (failed.lookup, failed.status) == (
            "hit" if later_hit else "miss",
            "failed",
        )
        assert all(
            row.status == "skipped" and row.lookup is None and row.saved_by is None
            for row in result.requests[failed_index + 1 :]
        )
        assert (
            len(result.requests) == 4 and len(result.published_origins) == failed_index
        )
        assert result.treatments[failed_index].final_revision is None
        assert all(
            treatment.status == "skipped"
            for treatment in result.treatments[failed_index + 1 :]
        )
        assert result.treatments[-1].events[0].outcome == "skipped"
        assert weights.forward_calls == result.attempted_input_tokens == 5
        assert weights.inputs == [(1,), (5,), (6,), (7,), (8,)]
        assert any(exception.original is marker for exception in result.exceptions)
        assert result.context_ledger is not None
        ledger = result.context_ledger
        assert (
            ledger.closed and ledger.live_bytes.total == ledger.partial_bytes.total == 0
        )
        assert ledger.source_leases == ledger.lent_copies == 0
        assert len(ledger.operations) == 1 + failed_index
        assert ledger.operations[-1].status == "failed"
        assert (
            sum(
                operation.copy.copy_confirmed_bytes.total
                for operation in ledger.operations
            )
            == (1 + failed_index) * _PAYLOAD_BYTES
        )
        assert all(
            operation.copy.live_bytes.total
            == operation.copy.partial_bytes.total
            == operation.copy.borrowed_sources
            == operation.copy.lent_copies
            == 0
            for operation in ledger.operations
        )
        assert all(
            scope.imports
            and scope.imports.live_bytes.total == 0
            and scope.final_memory
            and scope.final_memory.live_states
            == scope.final_memory.live_state_bytes
            == scope.final_memory.live_readout_bytes
            == 0
            for scope in result.scope_ledgers
        )
    finally:
        _close_weights(weights)
