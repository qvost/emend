"""Real CPU storage controls. No real model, driver, kernel or loading is allowed."""

from __future__ import annotations

import atexit
import importlib.abc
import importlib.util
import os
import sys
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Literal, Never, cast

import pytest
import torch
from torch import Tensor
from triton.runtime import driver  # type: ignore[import-untyped]

_DENIALS: list[str] = []


def _denied(*args: object, **kwargs: object) -> Never:
    _DENIALS.append(str(args[0]) if args else "forbidden runtime call")
    raise AssertionError("CUDA, driver, model loading and Triton work are forbidden")


class _NoDriver:
    def get_benchmarker(self) -> Callable[..., Never]:
        return _denied

    def __getattr__(self, name: str) -> Never:
        _denied(name)


assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
assert not torch.cuda.is_initialized()  # type: ignore[no-untyped-call]


def _assert_cpu_exit() -> None:
    assert not torch.cuda.is_initialized()  # type: ignore[no-untyped-call]
    assert not _DENIALS, _DENIALS


atexit.register(_assert_cpu_exit)
driver.active = _NoDriver()
driver.default = driver.active


# Imports may register kernels, but may never discover a driver or execute one.
def _deny_api(name: str) -> Callable[..., Never]:
    def deny(*args: object, **kwargs: object) -> Never:
        _denied(name)

    return deny


for _name in (
    "_lazy_init",
    "init",
    "is_available",
    "is_bf16_supported",
    "device_count",
    "synchronize",
    "current_device",
    "get_device_properties",
    "get_device_name",
    "current_stream",
    "default_stream",
    "set_device",
    "Stream",
    "CUDAGraph",
    "graph",
    "stream",
    "memory_allocated",
    "memory_reserved",
    "max_memory_allocated",
    "max_memory_reserved",
    "reset_peak_memory_stats",
    "empty_cache",
):
    setattr(torch.cuda, _name, _deny_api(_name))

# Use the installed cache source without executing FLA's model/kernel import tree.
_fla_spec = importlib.util.find_spec("fla")
assert _fla_spec is not None and _fla_spec.submodule_search_locations is not None
_fla_root = Path(next(iter(_fla_spec.submodule_search_locations)))
for _package, _path in (("fla", _fla_root), ("fla.models", _fla_root / "models")):
    _namespace = ModuleType(_package)
    _namespace.__path__ = [str(_path)]
    sys.modules[_package] = _namespace

from fla.models.cache_utils import Cache, FLALayer  # noqa: E402

from emend import _cpu_snapshot_runtime as cpu  # noqa: E402
from emend import study as s  # noqa: E402
from emend._replay_origin import ReplayOrigin  # noqa: E402
from emend._snapshot_tensors import READOUT_BYTES, STATE_BYTES, CopyOwner  # noqa: E402
from emend.backend import (  # noqa: E402
    FrozenModel,
    SnapshotHandle,
    SnapshotOwner,
    StateBackend,
    StateHandle,
    StateOwnershipError,
)
from emend.context import (  # noqa: E402
    Ask,
    Delete,
    DeletionRequest,
    Digest,
    Query,
    RecordId,
    Revision,
    SealedSource,
    SourceId,
    TokenIds,
    TokenizationPin,
    TokenRecord,
    Workload,
)
from emend.methods import _BoundReplay, _ReplayProposal  # noqa: E402

_PAYLOAD = STATE_BYTES + READOUT_BYTES


class _NoModelImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path: object, target: object = None) -> None:
        if fullname.startswith(
            (
                "fla.models.gated_deltanet.configuration",
                "fla.models.gated_deltanet.modeling",
                "safetensors.torch",
                "transformers.models.auto",
            )
        ):
            _denied(fullname)


@pytest.fixture(autouse=True)
def storage_only(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized()  # type: ignore[no-untyped-call]
    assert not _DENIALS, _DENIALS
    guard = _NoModelImports()
    sys.meta_path.insert(0, guard)
    monkeypatch.setattr(FrozenModel, "load", _denied)
    monkeypatch.setattr(FrozenModel, "_forward", _denied)
    monkeypatch.setattr(s, "_load_weights", _denied)
    monkeypatch.setattr(torch, "load", _denied)
    monkeypatch.setattr(torch, "compile", _denied)
    from triton.runtime.jit import JITFunction  # type: ignore[import-untyped]

    monkeypatch.setattr(JITFunction, "run", _denied)
    monkeypatch.setattr(JITFunction, "warmup", _denied)
    yield
    sys.meta_path.remove(guard)
    assert not torch.cuda.is_initialized()  # type: ignore[no-untyped-call]
    assert not _DENIALS, _DENIALS


class StorageWeights(FrozenModel):
    """Frozen Linear storage placeholder; only this explicit writer advances Cache."""

    def __init__(self) -> None:
        super().__init__(
            torch.nn.Linear(1, 1).eval().requires_grad_(False), {"test_double": True}
        )
        self.forward_calls = 0
        self.fail_at: int | None = None
        self.failure: BaseException = RuntimeError("storage forward")

    def _forward(self, cache: Cache, tokens: TokenIds) -> Tensor:
        self.forward_calls += 1
        if self.forward_calls == self.fail_at:
            raise self.failure
        for index in range(24):
            if index < len(cache.layers):
                fields = cache.layers[index].state
                recurrent, conv = fields["recurrent_state"], fields["conv_state"]
                for tensor in (recurrent, *conv):
                    tensor.add_(len(tokens))
            else:
                recurrent = torch.full(
                    (1, 4, 256, 256), float(index), dtype=torch.float32
                )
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


@pytest.fixture
def source() -> SealedSource:
    return SealedSource.seal(
        prefix=(1,),
        records=tuple(TokenRecord(RecordId(str(i)), (i + 5,)) for i in range(4)),
        tokenization=TokenizationPin(
            Digest("a" * 64), Digest("b" * 64), "piecewise-record-blocks-v1", 1
        ),
    )


def plan_for(
    tmp_path: Path, source: SealedSource, workloads: tuple[tuple[str, Workload], ...]
) -> s.StudyPlan:
    return s.StudyPlan(
        s.ExecutionPin(
            s._MODEL,
            s._WEIGHTS,
            s._SOURCE,
            Digest("c" * 64),
            source._tokenization,
            Digest("d" * 64),
            Digest("e" * 64),
            2,
            32000,
        ),
        s.EvaluationPlan(
            tuple(
                s.ReferenceAnswer(event.revision.id, event.query.id, (7, 7), "storage")
                for _, workload in workloads
                for event in workload.events
                if isinstance(event, Ask)
            ),
            Digest("d" * 64),
            Digest("e" * 64),
            Digest("f" * 64),
        ),
        s.ResourceLimits(1 << 50, 1, 2_000_000, 100_000),
        s.policy_digest(s._MEASUREMENT),
        s.policy_digest(s._FAILURE),
        s.policy_digest(s._FALLBACK),
        tmp_path / "artifacts" / "unused",
        tmp_path / "artifacts",
    )


def run(
    tmp_path: Path,
    source: SealedSource,
    workloads: tuple[tuple[str, Workload], ...],
    weights: StorageWeights | None = None,
    *,
    plan: s.StudyPlan | None = None,
    boundary: Callable[[], None] | None = None,
    attestation: bytes = b"raw CPU identity",
) -> cpu._CpuContextResult:
    return cpu._run_cpu_snapshot_context(
        source=source,
        workloads=workloads,
        plan=plan or plan_for(tmp_path, source, workloads),
        weights=weights or StorageWeights(),
        attestation=attestation,
        check_boundary=boundary,
    )


def schedules(source: SealedSource) -> tuple[tuple[str, Workload], ...]:
    result: list[tuple[str, Workload]] = []
    for name, groups in (
        ("forward", (("0",), ("1",))),
        ("reverse", (("1",), ("0",))),
        ("union", (("0", "1"),)),
    ):
        events: list[Delete | Ask] = [Ask(source.base, Query("base", (20,), 2))]
        revision = source.base
        for group in groups:
            request = source.delete(revision, frozenset(map(RecordId, group)))
            events.extend((Delete(request), Ask(request.target, Query("q", (21,), 2))))
            revision = request.target
        result.append((name, Workload(tuple(events))))
    return tuple(result)


def scope_of(runtime: s._TreatmentRuntime) -> StateBackend:
    assert isinstance(runtime._backend, StateBackend)
    return runtime._backend


def tensors(scope: StateBackend, handle: StateHandle) -> tuple[Tensor, ...]:
    allocation = scope._get(handle)
    assert allocation.cache is not None and allocation.logits is not None
    assert type(allocation.cache) is Cache
    assert all(type(layer) is FLALayer for layer in allocation.cache.layers)
    assert [
        allocation.cache._seen_tokens,
        *(layer._seen_tokens for layer in allocation.cache.layers),
    ] == [handle.cursor] * 25
    return (
        *(
            tensor
            for layer in allocation.cache.layers
            for tensor in (layer.state["recurrent_state"], *layer.state["conv_state"])
        ),
        allocation.logits,
    )


def test_reuse_all_four_revisions_independent_storage_and_observed_costs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource
) -> None:
    workloads = schedules(source)
    weights = StorageWeights()
    bind, fork, demand = (
        StateBackend.bind_origin,
        StateBackend.fork,
        cpu._CpuContext.demand,
    )
    fingerprints: dict[ReplayOrigin, str] = {}
    contexts: list[cpu._CpuContext] = []
    bound: list[ReplayOrigin] = []

    def binding(
        scope: StateBackend,
        state: StateHandle,
        *,
        tokens: TokenIds,
        origin: ReplayOrigin,
    ) -> None:
        bound.append(origin)
        bind(scope, state, tokens=tokens, origin=origin)

    def materialize(
        context: cpu._CpuContext,
        runtime: s._TreatmentRuntime,
        revision: Revision,
        tokens: TokenIds,
        stage: Literal["setup", "delete"],
        event_index: int | None,
    ) -> tuple[s._State, ReplayOrigin]:
        if not contexts:
            contexts.append(context)
        state, origin = demand(context, runtime, revision, tokens, stage, event_index)
        scope = scope_of(runtime)
        assert isinstance(state, StateHandle)
        assert state in runtime._owned
        values = tensors(scope, state)
        assert len(values) == 97
        assert all(bool(torch.signbit(value.flatten()[0])) for value in values)
        fingerprint = scope.fingerprint(state)
        assert fingerprints.setdefault(origin, fingerprint) == fingerprint
        assert context.owner is not None and context.pending is not None
        saved_handle = context.pending.handle
        if saved_handle is None:
            saved_handle = context.handles[origin][0]
        saved = context.owner._get(saved_handle)
        assert saved.ready is not None
        payload = saved.copier._get(saved.ready).payload
        assert payload is not None
        frozen_fields = (
            *(
                value
                for layer in payload.cache.layers
                for value in (
                    layer.state["recurrent_state"],
                    *layer.state["conv_state"],
                )
            ),
            payload.logits,
        )
        assert all(
            value.data_ptr() != frozen.data_ptr()
            and torch.equal(value.view(torch.uint8), frozen.view(torch.uint8))
            for value, frozen in zip(values, frozen_fields, strict=True)
        )
        if context.requests[cast(int, context.active_request)].lookup == "hit":
            assert scope._get(state).replay_tokens_sha256 is None
        return state, origin

    def branch(scope: StateBackend, parent: StateHandle) -> StateHandle:
        context = contexts[0]
        origin = scope._get(parent).origin
        assert (
            origin in context.handles
        )  # Save and caller observations preceded question.
        child = fork(scope, parent)
        first, second = tensors(scope, parent), tensors(scope, child)
        assert all(
            a.data_ptr() != b.data_ptr() for a, b in zip(first, second, strict=True)
        )
        assert all(
            torch.equal(a.view(torch.uint8), b.view(torch.uint8))
            for a, b in zip(first, second, strict=True)
        )
        second[0].add_(1)
        assert scope.fingerprint(parent) == fingerprints[origin]
        return child

    monkeypatch.setattr(StateBackend, "bind_origin", binding)
    monkeypatch.setattr(StateBackend, "fork", branch)
    monkeypatch.setattr(cpu._CpuContext, "demand", materialize)
    result = run(tmp_path, source, workloads, weights)
    assert result.status == "complete" and result.physical_closed
    assert (
        not result.scientific_eligible and result.mechanism == "cpu-causal-snapshots-v1"
    )
    assert len(result.published_origins) == len(bound) == len(fingerprints) == 4
    assert [row.lookup for row in result.requests] == [
        "miss",
        "miss",
        "miss",
        "hit",
        "miss",
        "hit",
        "hit",
        "hit",
    ]
    assert all(row.status == "complete" for row in result.requests)
    for i, row in enumerate(result.requests):
        if row.lookup == "hit":
            assert row.saved_by is not None and row.saved_by < i
            prior = result.requests[row.saved_by]
            assert prior.origin == row.origin and prior.status == "complete"
            assert prior.lookup == "miss"
    assert result.context_ledger is not None
    operations = result.context_ledger.operations
    assert len(operations) == 8
    assert sum(op.copy.allocated_bytes.total for op in operations) == 8 * _PAYLOAD
    assert sum(op.copy.copy_confirmed_bytes.total for op in operations) == 8 * _PAYLOAD
    assert sum(op.transferred_bytes.total for op in operations) == 4 * _PAYLOAD
    assert (
        sum(
            item.imports.transferred_bytes.total
            for item in result.scope_ledgers
            if item.imports is not None
        )
        == 4 * _PAYLOAD
    )
    # Context and scope copies name the same context serials, not extra copies.
    assert {
        op.serial
        for item in result.scope_ledgers
        if item.imports
        for op in item.imports.operations
        if op.kind == "import"
    } == {3, 5, 6, 7}
    for observation in result.observations:
        assert observation.mutable_payload_bytes == (
            observation.scope_state_bytes
            + observation.scope_readout_bytes
            + observation.context_bytes.total
        )
        assert observation.total_owned_bytes == (
            observation.mutable_payload_bytes + observation.shared_weight_bytes
        )
        assert (
            observation.context_partial_bytes.total <= observation.context_bytes.total
        )
    assert any(
        item.stage.endswith("copy-post-observation")
        and item.source_leases
        and item.context_bytes.total
        and item.scope_state_bytes
        for item in result.observations
    )
    assert any(
        item.stage.endswith("copy-post-observation")
        and any(scope.imports.live_bytes.total > 0 for scope in item.scopes)
        for item in result.observations
    )
    assert result.observed_peak_owned_bytes == max(
        item.total_owned_bytes for item in result.observations
    )
    assert result.attempted_input_tokens == weights.forward_calls == 32
    assert [item.token_offset for item in result.scope_ledgers] == [0, 18, 28]
    assert [item.final_attempted_input_tokens for item in result.scope_ledgers] == [
        18,
        10,
        4,
    ]
    assert all(
        item.final_memory and item.final_memory.preparation_input_tokens == 0
        for item in result.scope_ledgers
    )
    assert (
        sum(
            item.final_memory.emitted_tokens
            for item in result.scope_ledgers
            if item.final_memory
        )
        == 16
    )
    assert result.primary_error is None and result.exceptions == ()
    assert result.context_cost.wall_ns is not None
    assert result.context_close_cost.wall_ns is not None
    assert result.context_cost.wall_ns >= result.context_close_cost.wall_ns
    assert all(
        event.answer is None or event.answer.score is None
        for treatment in result.treatments
        for event in treatment.events
    )
    assert not (tmp_path / "artifacts").exists()
    assert (
        weights._model is not None
        and not weights._scopes
        and not weights._snapshot_owners
    )
    weights.close()


def test_noop_only_admission_and_proposal_validation_precedes_demand(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource
) -> None:
    first = source.delete(source.base, frozenset({RecordId("0")}))
    noop = source.delete(first.target, frozenset({RecordId("0")}))
    workloads = (("one", Workload((Delete(first), Delete(noop)))),)
    weights = StorageWeights()
    delete = s._TreatmentRuntime.delete
    before_after: list[tuple[object, ...]] = []

    def execute(
        runtime: s._TreatmentRuntime, request: DeletionRequest, index: int = 0
    ) -> s._EventResult:
        scope = scope_of(runtime)
        if request.target == request.prior:
            owner = next(iter(weights._snapshot_owners))
            before = (
                runtime._accepted,
                runtime.revision,
                scope.ledger(),
                owner.ledger(),
            )
            row = delete(runtime, request, index)
            after = (
                runtime._accepted,
                runtime.revision,
                scope.ledger(),
                owner.ledger(),
            )
            assert before == after
            before_after.append(before)
            return row
        return delete(runtime, request, index)

    monkeypatch.setattr(s._TreatmentRuntime, "delete", execute)
    result = run(tmp_path, source, workloads, weights)
    assert len(result.requests) == 2 and before_after
    assert result.treatments[0].events[1].outcome == "unchanged"
    assert result.status == "complete"

    class WrongProposal(_BoundReplay):
        def propose(self, target: Revision, *, base: None = None) -> _ReplayProposal:
            return _ReplayProposal(source.base)

    monkeypatch.setattr(s, "_bind_method", lambda _: WrongProposal())
    rejected = run(tmp_path, source, workloads)
    assert rejected.status == "failed"
    assert [(row.lookup, row.status) for row in rejected.requests] == [
        ("miss", "complete"),
        (None, "failed"),
    ]
    assert rejected.treatments[0].final_revision == source.base.id
    assert rejected.attempted_input_tokens == 5


@pytest.mark.parametrize(
    "change",
    [
        "empty",
        "too-many",
        "list",
        "bad-entry",
        "bad-name",
        "duplicate",
        "bad-workload",
        "events",
        "fifth",
        "attestation",
        "snapshot",
        "foreign",
        "execution",
        "budget",
    ],
)
def test_preflight_rejects_without_scope_or_owner(
    tmp_path: Path, source: SealedSource, change: str
) -> None:
    workloads: tuple[tuple[str, Workload], ...] = (("one", Workload(())),)
    plan = plan_for(tmp_path, source, workloads)
    attestation = b"identity"
    if change == "empty":
        workloads = ()
    elif change == "too-many":
        workloads = tuple((str(i), Workload(())) for i in range(8))
    elif change == "list":
        workloads = cast(tuple[tuple[str, Workload], ...], list(workloads))
    elif change == "bad-entry":
        workloads = cast(tuple[tuple[str, Workload], ...], (("one",),))
    elif change == "bad-name":
        workloads = ((" ", Workload(())),)
    elif change == "duplicate":
        workloads = workloads * 2
    elif change == "bad-workload":
        workloads = cast(tuple[tuple[str, Workload], ...], (("one", None),))
    elif change == "events":
        noop = Delete(source.delete(source.base, frozenset()))
        workloads = (("one", Workload((noop,) * 65)),)
    elif change == "fifth":
        revision = source.base
        edits: list[Delete] = []
        for i in range(4):
            request = source.delete(revision, frozenset({RecordId(str(i))}))
            edits.append(Delete(request))
            revision = request.target
        workloads = (("one", Workload(tuple(edits))),)
    elif change == "attestation":
        attestation = b""
    elif change == "snapshot":
        plan = replace(plan, model_snapshot=tmp_path / "never-load")
    elif change == "foreign":
        foreign = replace(source.base, source=SourceId("f" * 64))
        workloads = (("one", Workload((Ask(foreign, Query("q", (20,), 2)),))),)
    elif change == "execution":
        plan = replace(plan, execution=replace(plan.execution, model_id="wrong"))
    elif change == "budget":
        workloads = (("one", Workload(())), ("two", Workload(())))
        plan = replace(
            plan, resources=replace(plan.resources, max_total_consumed_tokens=5)
        )
    weights = StorageWeights()
    with pytest.raises(cpu._CpuAdmissionError) as caught:
        run(tmp_path, source, workloads, weights, plan=plan, attestation=attestation)
    assert isinstance(caught.value.original, s.StudyAdmissionError)
    assert caught.value.__cause__ is caught.value.original
    assert caught.value.context_cost.wall_ns is not None
    assert not weights._scopes and not weights._snapshot_owners
    assert weights.forward_calls == 0 and weights._model is not None
    assert not (tmp_path / "artifacts").exists()


@pytest.mark.parametrize(
    "change",
    [
        "configured",
        "parameter",
        "buffer",
        "training",
        "grad",
        "scope",
        "owner",
        "closed",
    ],
)
def test_early_cpu_factory_rejects_before_device_query(
    tmp_path: Path, source: SealedSource, change: str
) -> None:
    weights = StorageWeights()
    workloads = (("one", Workload(())),)
    model = weights._model
    assert model is not None
    owner: SnapshotOwner | None = None
    scope: StateBackend | None = None
    if change == "configured":
        weights.device = torch.device("cuda")
    elif change == "parameter":
        model._parameters["weight"] = torch.nn.Parameter(
            torch.empty(1, device="meta"), requires_grad=False
        )
    elif change == "buffer":
        model.register_buffer("noncpu", torch.empty(1, device="meta"))
    elif change == "training":
        model.train()
    elif change == "grad":
        model.requires_grad_(True)
    elif change == "scope":
        scope = weights.scope()
    elif change == "owner":
        owner = weights._cpu_snapshot_owner(
            source, base_origin=cpu._origin(source, source.base, "c" * 64, "d" * 64)
        )
    else:
        weights.close()
    with pytest.raises(cpu._CpuAdmissionError):
        run(tmp_path, source, workloads, weights)
    assert weights.forward_calls == 0
    if scope:
        scope.close()
    if owner:
        owner.close()
    weights.device = torch.device("cpu")
    weights.close()


def test_failed_owner_registration_is_cleaned(
    monkeypatch: pytest.MonkeyPatch, source: SealedSource
) -> None:
    weights = StorageWeights()
    bind = SnapshotOwner._bind_weights
    error = RuntimeError("registered then failed")

    def fail(owner: SnapshotOwner, weights: FrozenModel) -> None:
        bind(owner, weights)
        raise error

    monkeypatch.setattr(SnapshotOwner, "_bind_weights", fail)
    with pytest.raises(RuntimeError) as caught:
        weights._cpu_snapshot_owner(
            source, base_origin=cpu._origin(source, source.base, "c" * 64, "d" * 64)
        )
    assert (
        caught.value is error and not weights._snapshot_owners and not weights._scopes
    )


@pytest.mark.parametrize(
    "change", ["source", "execution", "attestation", "foreign-weights", "forged"]
)
def test_demands_recheck_complete_origin_and_exact_weights_before_lookup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource, change: str
) -> None:
    demand = cpu._CpuContext.demand
    other = StorageWeights()
    weights = StorageWeights()
    workloads = (("one", Workload(())), ("two", Workload(())), ("three", Workload(())))

    def changed(
        context: cpu._CpuContext,
        runtime: s._TreatmentRuntime,
        revision: Revision,
        tokens: TokenIds,
        stage: Literal["setup", "delete"],
        event_index: int | None,
    ) -> tuple[s._State, ReplayOrigin]:
        if context.current_workload == "two":
            if change == "source":
                runtime.source = SealedSource.seal(
                    prefix=(1, 9),
                    records=source._records,
                    tokenization=source._tokenization,
                )
            elif change == "execution":
                runtime.plan = replace(
                    runtime.plan,
                    execution=replace(
                        runtime.plan.execution, numerical_policy=Digest("f" * 64)
                    ),
                )
            elif change == "attestation":
                runtime._attestation += b" "
            elif change == "foreign-weights":
                runtime.weights = cast(s._Weights, other)
            else:
                origin = context.requests[0].origin
                handle, index = context.handles[origin]
                context.handles[origin] = replace(handle), index
        return demand(context, runtime, revision, tokens, stage, event_index)

    monkeypatch.setattr(cpu._CpuContext, "demand", changed)
    result = run(tmp_path, source, workloads, weights)
    assert result.status == "failed" and result.physical_closed
    assert result.requests[1].status == "failed"
    assert result.requests[1].lookup == ("hit" if change == "forged" else None)
    assert result.requests[2].status == "skipped" and result.requests[2].lookup is None
    assert weights.forward_calls == 5 and other.forward_calls == 0
    assert result.context_ledger and len(result.context_ledger.operations) == 1


@pytest.mark.parametrize(
    "failure",
    [
        "replay",
        "validate",
        "save",
        "import",
        "copy-post",
        "import-post",
        "recorder-post",
        "recorder-finish",
        "recorder-resource",
        "boundary",
    ],
)
def test_failure_latches_context_and_never_publishes_provisional_key_or_falls_back(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource, failure: str
) -> None:
    weights = StorageWeights()
    workloads = (("one", Workload(())), ("two", Workload(())), ("three", Workload(())))
    marker = RuntimeError(failure)
    contexts: list[cpu._CpuContext] = []
    opened = cpu._CpuContext.open

    def capture(context: cpu._CpuContext) -> None:
        opened(context)
        contexts.append(context)

    monkeypatch.setattr(cpu._CpuContext, "open", capture)
    if failure == "replay":
        weights.fail_at, weights.failure = 1, marker
    elif failure == "validate":
        original_validate = StateBackend.validate

        def validate(
            scope: StateBackend, state: StateHandle, *, retained_tokens: int
        ) -> None:
            if scope._get(state).origin is not None:
                raise marker
            original_validate(scope, state, retained_tokens=retained_tokens)

        monkeypatch.setattr(StateBackend, "validate", validate)
    elif failure in ("save", "import"):
        method = "save_snapshot" if failure == "save" else "materialize_snapshot"
        monkeypatch.setattr(StateBackend, method, lambda *a, **kw: _raise(marker))
    elif failure in ("copy-post", "import-post", "recorder-post"):
        observe = cpu._CpuRecorder._observe

        def observed(recorder: cpu._CpuRecorder, stage: str) -> None:
            observe(recorder, stage)
            if (
                failure != "import-post" or recorder.context.current_workload == "two"
            ) and stage == (
                "setup.copy-post-observation"
                if failure in ("copy-post", "import-post")
                else "setup.validate.after"
            ):
                raise marker

        monkeypatch.setattr(cpu._CpuRecorder, "_observe", observed)
    elif failure == "recorder-finish":
        finish = s._finish

        def finished(
            mark: s._Mark,
            window: str,
            backend: s._StateBackend | None = None,
            *,
            partial: bool = False,
        ) -> s.RuntimeCost:
            if window == "setup.validate":
                raise marker
            return finish(mark, window, backend, partial=partial)

        monkeypatch.setattr(s, "_finish", finished)
    elif failure == "recorder-resource":
        limits = cpu._CpuRecorder._limits

        def limited(recorder: cpu._CpuRecorder, memory: s._Memory | None) -> None:
            limits(recorder, memory)
            context = recorder.context
            if context.pending and recorder.attempts[-1].stage == "setup.replay":
                raise marker

        monkeypatch.setattr(cpu._CpuRecorder, "_limits", limited)

    def boundary() -> None:
        if failure == "boundary" and contexts and contexts[0].pending:
            raise marker

    result = run(tmp_path, source, workloads, weights, boundary=boundary)
    assert result.status == "failed" and result.physical_closed
    failed_index = 1 if failure in ("import", "import-post") else 0
    assert result.requests[failed_index].status == "failed"
    assert result.requests[failed_index].lookup == ("hit" if failed_index else "miss")
    assert all(
        row.status == "skipped" and row.lookup is None
        for row in result.requests[failed_index + 1 :]
    )
    assert len(result.published_origins) == failed_index
    assert len(contexts[0].handles) == failed_index and contexts[0].pending is None
    assert any(
        item.original is marker or item.original.__cause__ is marker
        for item in result.exceptions
    )
    assert result.treatments[failed_index].final_revision is None
    assert weights.forward_calls == (1 if failure == "replay" else 5)
    if failure == "replay":
        assert result.attempted_input_tokens is None
        assert result.observed_attempted_input_lower_bound == 1


def _raise(error: BaseException) -> Never:
    raise error


@pytest.mark.parametrize("phase", ["save", "import"])
def test_partial_copy_failure_retains_physical_bytes_and_closes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource, phase: str
) -> None:
    copy = CopyOwner._copy
    marker = RuntimeError("copy stopped after registered allocations")
    calls = 0

    def fail(copier: CopyOwner, destination: Tensor, original: Tensor) -> None:
        nonlocal calls
        calls += 1
        if calls == (3 if phase == "save" else 100):
            raise marker
        copy(copier, destination, original)

    monkeypatch.setattr(CopyOwner, "_copy", fail)
    workloads = (("one", Workload(())), ("two", Workload(())), ("three", Workload(())))
    result = run(tmp_path, source, workloads)
    assert result.status == "failed" and result.physical_closed
    assert result.context_ledger is not None
    operation = result.context_ledger.operations[-1]
    assert operation.kind == phase and operation.status == "failed"
    assert (
        0
        < operation.copy.copy_confirmed_bytes.total
        < operation.copy.allocated_bytes.total
    )
    assert operation.copy.copy_unknown_bytes.total > 0
    assert operation.copy.live_bytes.total == operation.copy.partial_bytes.total == 0
    failed = result.requests[0 if phase == "save" else 1]
    assert failed.lookup == ("miss" if phase == "save" else "hit")
    assert failed.status == "failed"
    assert (
        result.requests[-1].status == "skipped" and result.requests[-1].lookup is None
    )


def test_nested_interruptions_and_cleanup_errors_preserve_originals_and_partial_ids(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource
) -> None:
    first = RuntimeError("primary")
    interruption = KeyboardInterrupt("interrupted")
    interruption.__dict__["partial_tokens"] = (7,)
    nested = BaseExceptionGroup(
        "answer", [first, BaseExceptionGroup("inner", [interruption])]
    )
    close_error = ExceptionGroup(
        "scope", [RuntimeError("close-a"), RuntimeError("close-b")]
    )
    method_error = ExceptionGroup(
        "method", [RuntimeError("method-a"), RuntimeError("method-b")]
    )
    answer, close = StateBackend.answer, StateBackend.close
    attempted: list[str] = []

    def fail_answer(scope: StateBackend, state: StateHandle, query: Query) -> TokenIds:
        output = answer(scope, state, query)
        assert output == (7, 7)
        raise nested

    def fail_close(scope: StateBackend) -> None:
        close(scope)
        attempted.append("scope")
        raise close_error

    class BadClose(_BoundReplay):
        def close(self) -> None:
            attempted.append("method")
            raise method_error

    owner_close = SnapshotOwner.close

    def context_close(owner: SnapshotOwner) -> None:
        attempted.append("context")
        owner_close(owner)

    monkeypatch.setattr(s, "_bind_method", lambda _: BadClose())
    monkeypatch.setattr(StateBackend, "answer", fail_answer)
    monkeypatch.setattr(StateBackend, "close", fail_close)
    monkeypatch.setattr(SnapshotOwner, "close", context_close)
    workloads = (
        ("one", Workload((Ask(source.base, Query("q", (20,), 2)),))),
        ("two", Workload(())),
    )
    result = run(tmp_path, source, workloads)
    assert result.status == "failed" and result.physical_closed
    originals = [item.original for item in result.exceptions]
    assert (
        nested in originals and method_error in originals and close_error in originals
    )
    assert (
        originals.index(nested)
        < originals.index(method_error)
        < originals.index(close_error)
    )
    retained = next(item for item in result.exceptions if item.original is nested)
    assert retained.original is nested
    assert nested.exceptions[1] is not interruption
    inner = nested.exceptions[1]
    assert isinstance(inner, BaseExceptionGroup) and inner.exceptions[0] is interruption
    assert retained.partial_tokens == (7,) and len(retained.errors) == 2
    row = result.treatments[0].events[0]
    assert row.answer is not None and row.answer.tokens == (7,)
    assert row.answer.output_status == "partial"
    assert result.treatments[1].status == "skipped"
    assert attempted == ["method", "scope", "context"]
    assert result.treatments[0].final_revision == source.base.id


def test_scope_close_failure_keeps_owner_until_storage_is_safe_and_blocks_second_context(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource
) -> None:
    weights = StorageWeights()
    scope_close = StateBackend.close
    release = StateBackend.release
    state: list[StateBackend] = []

    def blocked_release(scope: StateBackend, handle: StateHandle) -> None:
        raise RuntimeError("retained allocation")

    def blocked_close(scope: StateBackend) -> None:
        state.append(scope)
        raise RuntimeError("scope could not close")

    monkeypatch.setattr(StateBackend, "release", blocked_release)
    monkeypatch.setattr(StateBackend, "close", blocked_close)
    workloads = (("one", Workload(())), ("two", Workload(())))
    result = run(tmp_path, source, workloads, weights)
    assert not result.physical_closed and result.status == "failed"
    assert result.context_ledger is not None and result.context_ledger.closed
    assert state and weights._scopes
    with pytest.raises(StateOwnershipError):
        weights.close()
    with pytest.raises(cpu._CpuAdmissionError):
        run(tmp_path, source, workloads, weights)
    assert weights.forward_calls == 5
    monkeypatch.setattr(StateBackend, "release", release)
    monkeypatch.setattr(StateBackend, "close", scope_close)
    for scope in tuple(weights._scopes):
        scope.close()
    following = run(tmp_path, source, (("fresh", Workload(())),), weights)
    assert following.physical_closed and following.status == "complete"
    weights.close()


@pytest.mark.parametrize("field", ["missing", "inexact", "preparation"])
def test_scope_final_attempts_count_once_and_missing_or_inexact_latches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource, field: str
) -> None:
    memory = StateBackend.ledger
    samples = cpu._CpuContext.sample

    def ledger(scope: StateBackend) -> s._Ledger:
        observed = memory(scope)
        if field == "preparation" and scope._input_tokens:
            return replace(
                observed,
                input_tokens=observed.input_tokens + 4,
                attempted_input_tokens=observed.attempted_input_tokens + 4,
                preparation_input_tokens=4,
                preparation_attempted_input_tokens=4,
            )
        if field == "inexact" and scope._closed:
            return replace(
                observed, token_counts_exact=False, partial_reason="injected"
            )
        return observed

    def sample(context: cpu._CpuContext, stage: str) -> cpu._CpuObservation:
        if stage == "scope.final" and field == "missing":
            raise RuntimeError("final counter unavailable")
        return samples(context, stage)

    monkeypatch.setattr(StateBackend, "ledger", ledger)
    monkeypatch.setattr(cpu._CpuContext, "sample", sample)
    workloads = (("one", Workload(())), ("two", Workload(())))
    result = run(tmp_path, source, workloads)
    if field == "preparation":
        assert result.status == "complete" and result.attempted_input_tokens == 9
        assert [item.token_offset for item in result.scope_ledgers] == [0, 9]
    else:
        assert result.status == "failed" and result.attempted_input_tokens is None
        assert result.treatments[1].status == "skipped"
        assert result.observed_attempted_input_lower_bound == (
            5 if field == "inexact" else 0
        )
    assert result.physical_closed


@pytest.mark.parametrize(
    "boundary", ["context-start", "context-end", "close-start", "close-end"]
)
def test_context_safe_timing_wraps_admission_and_cleanup_without_summing_children(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource, boundary: str
) -> None:
    begin, finish = s._begin, s._finish
    safe_begin = s._safe_begin
    marker = RuntimeError("clock failure")
    armed = False

    def broken_begin(backend: s._StateBackend | None = None) -> s._Mark:
        if armed:
            raise marker
        return begin(backend)

    def boundary_begin(
        backend: s._StateBackend | None,
        stage: str,
        *,
        on_error: Callable[[BaseException, str], None] | None = None,
    ) -> tuple[s._Mark | None, tuple[s._Error, ...]]:
        nonlocal armed
        if (boundary == "context-start" and stage == "cpu-context") or (
            boundary == "close-start" and stage == "cpu-context-close"
        ):
            armed = True
        return safe_begin(backend, stage, on_error=on_error)

    def broken_finish(
        mark: s._Mark,
        window: str,
        backend: s._StateBackend | None = None,
        *,
        partial: bool = False,
    ) -> s.RuntimeCost:
        if (window == "cpu-context" and boundary == "context-end") or (
            window == "cpu-context-close" and boundary == "close-end"
        ):
            raise marker
        return finish(mark, window, backend, partial=partial)

    monkeypatch.setattr(s, "_begin", broken_begin)
    monkeypatch.setattr(s, "_safe_begin", boundary_begin)
    monkeypatch.setattr(s, "_finish", broken_finish)
    weights = StorageWeights()
    workloads = (("one", Workload(())),)
    if boundary == "context-start":
        with pytest.raises(cpu._CpuAdmissionError) as caught:
            run(tmp_path, source, workloads, weights)
        assert caught.value.context_cost.coverage == "unmeasured"
        assert caught.value.original is marker
        assert weights.forward_calls == 0 and not weights._snapshot_owners
    else:
        result = run(tmp_path, source, workloads, weights)
        assert result.status == "failed" and result.physical_closed
        assert any(item.original is marker for item in result.exceptions)
        assert result.treatments[0].status == "complete"
        if boundary == "context-end":
            assert result.context_cost.coverage == "unmeasured"
        if boundary == "close-end":
            assert result.context_close_cost.coverage == "unmeasured"


def test_identity_binds_ordered_workloads_manifest_execution_and_raw_bytes(
    tmp_path: Path, source: SealedSource
) -> None:
    workloads = (("one", Workload(())), ("two", Workload(())))
    plan = plan_for(tmp_path, source, workloads)
    first = run(tmp_path, source, workloads, plan=plan, attestation=b"raw")
    assert first.mechanism_identity == s._digest(
        (
            first.mechanism,
            source.id,
            first.execution_pin_sha256,
            first.attestation_sha256,
            first.workload_digests,
            first.manifest_digests,
        )
    )
    variants = (
        run(tmp_path, source, workloads, plan=plan, attestation=b"raw "),
        run(
            tmp_path, source, tuple(reversed(workloads)), plan=plan, attestation=b"raw"
        ),
        run(
            tmp_path,
            source,
            workloads,
            plan=replace(
                plan,
                execution=replace(plan.execution, numerical_policy=Digest("f" * 64)),
            ),
            attestation=b"raw",
        ),
    )
    assert all(item.mechanism_identity != first.mechanism_identity for item in variants)
    assert all(
        item.status == "complete" and not item.scientific_eligible for item in variants
    )


@pytest.mark.parametrize("change", ["configured", "parameter", "buffer", "module"])
def test_changed_weights_at_scope_boundary_stop_before_next_scope(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource, change: str
) -> None:
    weights = StorageWeights()
    boundary = cpu._CpuContext.boundary
    admission = cpu._CpuContext.open
    opened: list[cpu._CpuContext] = []
    changed = False
    original_model = weights._model
    assert original_model is not None

    def remember(context: cpu._CpuContext) -> None:
        admission(context)
        opened.append(context)

    def mutate(context: cpu._CpuContext) -> None:
        nonlocal changed
        if context.runtimes and not weights._scopes and not changed:
            changed = True
            if change == "configured":
                weights.device = torch.device("cuda")
            elif change == "parameter":
                original_model._parameters["weight"] = torch.nn.Parameter(
                    torch.empty(1, device="meta"), requires_grad=False
                )
            elif change == "buffer":
                original_model.register_buffer("late", torch.empty(1, device="meta"))
            else:
                weights._model = torch.nn.Linear(1, 1).eval().requires_grad_(False)
        boundary(context)

    monkeypatch.setattr(cpu._CpuContext, "open", remember)
    monkeypatch.setattr(cpu._CpuContext, "boundary", mutate)
    workloads = (("one", Workload(())), ("two", Workload(())))
    result = run(tmp_path, source, workloads, weights)
    assert changed and result.status == "failed" and not result.physical_closed
    assert result.treatments[1].status == "skipped" and len(opened[0].runtimes) == 1
    assert result.requests[1].lookup is None and weights.forward_calls == 5
    assert result.context_ledger is not None and result.context_ledger.closed
    assert not result.context_ledger.live_bytes.total
    assert not weights._scopes and not weights._snapshot_owners
    weights.device = torch.device("cpu")
    weights.close()


@pytest.mark.parametrize("failure", ["save", "recorder", "superseded"])
def test_changed_demand_failures_preserve_actual_accepted_revision(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource, failure: str
) -> None:
    first = source.delete(source.base, frozenset({RecordId("0")}))
    second = source.delete(first.target, frozenset({RecordId("1")}))
    workload = Workload(
        (Delete(first), Delete(second), Ask(second.target, Query("q", (20,), 2)))
    )
    workloads = (("one", workload), ("two", Workload(())))
    if failure == "save":
        save = StateBackend.save_snapshot

        def failed_save(
            scope: StateBackend,
            state: StateHandle,
            *,
            snapshots: SnapshotOwner,
            revision: Revision,
            expected: ReplayOrigin,
            post_observation: Callable[[], None],
        ) -> SnapshotHandle:
            if revision == second.target:
                raise RuntimeError("changed demand save")
            return save(
                scope,
                state,
                snapshots=snapshots,
                revision=revision,
                expected=expected,
                post_observation=post_observation,
            )

        monkeypatch.setattr(StateBackend, "save_snapshot", failed_save)
    elif failure == "recorder":
        observe = cpu._CpuRecorder._observe

        def fail_observe(recorder: cpu._CpuRecorder, stage: str) -> None:
            observe(recorder, stage)
            pending = recorder.context.pending
            if (
                pending is not None
                and recorder.context.requests[pending.request].origin.revision_id
                == second.target.id
                and stage == "delete.validate.after"
            ):
                raise RuntimeError("outer validation observation")

        monkeypatch.setattr(cpu._CpuRecorder, "_observe", fail_observe)
    else:
        release = StateBackend.release
        once = False

        def fail_release(scope: StateBackend, handle: StateHandle) -> None:
            nonlocal once
            origin = scope._get(handle).origin
            if (
                origin is not None
                and origin.revision_id == first.target.id
                and not once
            ):
                once = True
                raise RuntimeError("superseded release")
            release(scope, handle)

        monkeypatch.setattr(StateBackend, "release", fail_release)
    result = run(tmp_path, source, workloads)
    assert result.status == "failed" and result.physical_closed
    assert result.treatments[0].final_revision == (
        second.target.id if failure == "superseded" else first.target.id
    )
    assert result.treatments[0].events[1].adopted is (failure == "superseded")
    assert result.treatments[0].events[2].outcome == "skipped"
    assert result.treatments[1].status == "skipped"
    assert result.requests[2].lookup == "miss"
    assert result.requests[2].status == (
        "complete" if failure == "superseded" else "failed"
    )
    assert len(result.published_origins) == (3 if failure == "superseded" else 2)


def test_seven_workloads_and_sixty_four_noop_events_are_bounded_and_input_honest(
    tmp_path: Path, source: SealedSource
) -> None:
    noop = Delete(source.delete(source.base, frozenset()))
    workloads = tuple(
        (str(index), Workload((noop,) * (10 if index < 6 else 4))) for index in range(7)
    )
    result = run(tmp_path, source, workloads)
    assert result.status == "complete" and result.physical_closed
    assert len(result.requests) == len(result.treatments) == 7
    assert [row.lookup for row in result.requests] == ["miss", *("hit",) * 6]
    assert result.attempted_input_tokens == 5
    assert [item.token_offset for item in result.scope_ledgers] == [0, *(5,) * 6]
    assert all(
        event.outcome == "unchanged"
        for treatment in result.treatments
        for event in treatment.events
    )


def test_unexpected_scope_cleanup_exception_still_precedes_context_close(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource
) -> None:
    marker = ExceptionGroup(
        "runtime bookkeeping", [RuntimeError("a"), RuntimeError("b")]
    )
    order: list[str] = []
    close = StateBackend.close
    context_close = SnapshotOwner.close

    def broken(runtime: s._TreatmentRuntime) -> tuple[s._Error, ...]:
        order.append("runtime")
        raise marker

    def scope_close(scope: StateBackend) -> None:
        order.append("scope")
        close(scope)

    def owner_close(owner: SnapshotOwner) -> None:
        order.append("context")
        context_close(owner)

    monkeypatch.setattr(s._TreatmentRuntime, "close", broken)
    monkeypatch.setattr(StateBackend, "close", scope_close)
    monkeypatch.setattr(SnapshotOwner, "close", owner_close)
    result = run(tmp_path, source, (("one", Workload(())), ("two", Workload(()))))
    assert result.status == "failed" and result.physical_closed
    assert order == ["runtime", "scope", "context"]
    assert any(item.original is marker for item in result.exceptions)
    assert result.treatments[1].status == "skipped"


@pytest.mark.parametrize("emergency", [False, True])
def test_configured_device_change_never_queries_cuda_during_measurement_or_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    source: SealedSource,
    emergency: bool,
) -> None:
    weights = StorageWeights()
    changed = False
    order: list[str] = []
    scopes: list[StateBackend] = []
    close_scope = StateBackend._cpu_snapshot_close
    close_owner = SnapshotOwner.close

    def physical_close(scope: StateBackend, owner: SnapshotOwner) -> None:
        assert weights.device == torch.device("cuda")
        order.append("scope")
        scopes.append(scope)
        close_scope(scope, owner)

    def context_close(owner: SnapshotOwner) -> None:
        order.append("context")
        close_owner(owner)

    monkeypatch.setattr(StateBackend, "_cpu_snapshot_close", physical_close)
    monkeypatch.setattr(SnapshotOwner, "close", context_close)
    if emergency:
        monkeypatch.setattr(
            s._TreatmentRuntime,
            "close",
            lambda _: _raise(RuntimeError("unexpected runtime cleanup failure")),
        )

    def boundary() -> None:
        nonlocal changed
        if weights.forward_calls and not changed:
            changed = True
            weights.device = torch.device("cuda")

    result = run(
        tmp_path,
        source,
        (("one", Workload(())), ("two", Workload(()))),
        weights,
        boundary=boundary,
    )
    assert changed and result.status == "failed" and not result.physical_closed
    assert result.requests[0].status == "failed" and result.requests[0].lookup == "miss"
    assert result.published_origins == () and weights.forward_calls == 5
    assert all(
        item.errors[0].error_type != "AssertionError" for item in result.exceptions
    )
    assert result.treatments[1].status == "skipped"
    assert order == ["scope", "context"]
    assert scopes and all(scope._closed and not scope._live for scope in scopes)
    assert not weights._scopes and not weights._snapshot_owners
    assert weights.device == torch.device("cuda")
    weights.device = torch.device("cpu")
    weights.close()


def test_cpu_cleanup_releases_unreturned_allocation_after_configuration_change(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource
) -> None:
    replay = StateBackend.replay
    weights = StorageWeights()
    scope_seen: list[StateBackend] = []

    def interrupted(scope: StateBackend, tokens: TokenIds) -> StateHandle:
        replay(scope, tokens)
        scope_seen.append(scope)
        weights.device = torch.device("cuda")
        raise RuntimeError("allocation registered before handle returned")

    monkeypatch.setattr(StateBackend, "replay", interrupted)
    result = run(
        tmp_path,
        source,
        (("one", Workload(())), ("two", Workload(()))),
        weights,
    )
    assert result.status == "failed" and not result.physical_closed
    assert scope_seen and all(scope._closed and not scope._live for scope in scope_seen)
    assert not weights._scopes and not weights._snapshot_owners
    assert result.requests[0].lookup == "miss" and result.requests[0].status == "failed"
    assert result.treatments[1].status == "skipped"
    assert weights.device == torch.device("cuda")
    weights.device = torch.device("cpu")
    weights.close()


@pytest.mark.parametrize("hit", [False, True])
def test_interrupted_changed_demand_keeps_attempted_lookup_failed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    source: SealedSource,
    hit: bool,
) -> None:
    first = source.delete(source.base, frozenset({RecordId("0")}))
    workload = Workload((Delete(first),))
    workloads = (
        (("saved", workload), ("one", workload), ("later", Workload(())))
        if hit
        else (("one", workload), ("later", Workload(())))
    )
    publish = cpu._CpuContext.publish
    marker = KeyboardInterrupt("interrupted changed-demand publication")

    def interrupted(context: cpu._CpuContext) -> None:
        pending = context.pending
        if (
            context.current_workload == "one"
            and pending is not None
            and context.requests[pending.request].stage == "delete"
        ):
            raise marker
        publish(context)

    monkeypatch.setattr(cpu._CpuContext, "publish", interrupted)
    result = run(tmp_path, source, workloads)
    attempted = next(
        row
        for row in result.requests
        if row.workload == "one" and row.stage == "delete"
    )
    assert attempted.status == "failed"
    assert attempted.lookup == ("hit" if hit else "miss")
    assert result.status == "failed" and result.physical_closed
    assert result.treatments[-1].status == "skipped"
    assert (
        result.requests[-1].status == "skipped" and result.requests[-1].lookup is None
    )
    assert any(item.original is marker for item in result.exceptions)
    assert result.treatments[-2].final_revision == source.base.id


@pytest.mark.parametrize(
    "field",
    [
        "live_graphs",
        "live_workspace_bytes",
        "cuda_peak_allocated_bytes",
        "host",
        "tokens",
    ],
)
def test_cpu_observations_preserve_resource_gates_and_forbid_gpu_fields(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource, field: str
) -> None:
    ledger = StateBackend.ledger

    def observed(scope: StateBackend) -> s._Ledger:
        memory = ledger(scope)
        if memory.input_tokens and field == "live_graphs":
            return replace(memory, live_graphs=1)
        if memory.input_tokens and field == "live_workspace_bytes":
            return replace(memory, live_workspace_bytes=1)
        if memory.input_tokens and field == "cuda_peak_allocated_bytes":
            return replace(memory, cuda_peak_allocated_bytes=0)
        if memory.input_tokens and field == "tokens":
            return replace(memory, attempted_input_tokens=100_001)
        return memory

    monkeypatch.setattr(StateBackend, "ledger", observed)
    workloads = (("one", Workload(())), ("two", Workload(())))
    plan = plan_for(tmp_path, source, workloads)
    if field == "host":
        plan = replace(plan, resources=replace(plan.resources, host_peak_bytes=1))
    result = run(tmp_path, source, workloads, plan=plan)
    assert result.status == "failed" and result.treatments[1].status == "skipped"
    assert result.published_origins == ()
    assert result.primary_error is not None
    assert result.primary_error.kind == (
        "budget" if field in ("host", "tokens") else "incompatible"
    )
