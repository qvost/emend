"""Deterministic orchestration contracts. These tests do not execute FLA."""

from __future__ import annotations

import copy
import hashlib
import importlib.abc
import json
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from emend import (
    Ask,
    Delete,
    Digest,
    Query,
    RecordId,
    SealedSource,
    TokenizationPin,
    TokenRecord,
    Workload,
)
from emend import study as s
from emend._artifact_store import ArtifactStore
from emend._replay_origin import ReplayOrigin, token_digest
from emend._study_artifacts import (
    STUDY_DECODED_LIMIT,
    STUDY_INDEX_SCHEMA,
    read_study_artifacts,
)
from emend.context import Revision, RevisionId, SourceId
from emend.methods import FullReplay, _BoundReplay, _ReplayProposal

_EMPTY_WORKLOAD = Workload(())


def report_bytes(index: Path) -> bytes:
    return read_study_artifacts(
        index, stored_limit=2_000_000, decoded_limit=STUDY_DECODED_LIMIT
    ).report


@pytest.fixture(autouse=True)
def block_scientific_imports() -> Iterator[None]:
    class NoScientificRuntime(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname: str, path: object, target: object = None) -> None:
            if fullname == "emend.backend" or fullname.split(".")[0] in {
                "torch",
                "fla",
                "triton",
                "tokenizers",
                "transformers",
                "safetensors",
                "numpy",
            }:
                raise AssertionError("optional scientific runtime import")

    guard = NoScientificRuntime()
    sys.meta_path.insert(0, guard)
    try:
        yield
    finally:
        sys.meta_path.remove(guard)


class Fault(Exception):
    def __init__(self, kind: str = "backend") -> None:
        self.kind = kind
        super().__init__("SECRET_VALUE must not appear in artifacts")


class PartialAnswer(Fault):
    partial_tokens = (91,)


@dataclass(eq=False)
class State:
    scope: Scope
    tokens: tuple[int, ...]
    cursor: int
    layers: list[dict[str, list[int]]]
    released: bool = False
    origin: ReplayOrigin | None = None
    origin_bindable: bool = False
    validated: bool = False


class Scope:
    """Mutable nested storage, including allocations made before a return."""

    def __init__(self, weights: Weights, faults: dict[str, BaseException]) -> None:
        self.weights = weights
        self.faults = dict(faults)
        self.calls: Counter[str] = Counter()
        self.states: list[State] = []
        self.inputs = self.emitted = self.attempted = 0
        self.exact = True
        self.peak = 0
        self.closed = False
        self.after_answer_peak = False
        self.fail_ledger = False
        self.ledger_calls = 0

    def hit(self, name: str) -> None:
        self.calls[name] += 1
        specific = f"{name}:{self.calls[name]}"
        error = self.faults.pop(specific, self.faults.pop(name, None))
        if error:
            raise error

    def allocate(self, tokens: tuple[int, ...]) -> State:
        state = State(
            self, tokens, len(tokens), [{"recurrent": list(tokens), "conv": [7, 8, 9]}]
        )
        self.states.append(state)
        self.peak = max(
            self.peak, sum(not state.released for state in self.states) * 100
        )
        return state

    def replay(self, tokens: Sequence[int]) -> State:
        self.attempted += len(tokens)
        state = self.allocate(tuple(tokens))
        try:
            self.hit("replay")
        except BaseException:
            self.exact = False
            raise
        self.inputs += len(tokens)
        state.origin_bindable = True
        return state

    def check(self, state: s._State) -> State:
        if (
            not isinstance(state, State)
            or state.scope is not self
            or state.released
            or self.closed
        ):
            raise Fault("ownership")
        return state

    def validate(self, state: s._State, *, retained_tokens: int) -> None:
        state = self.check(state)
        state.validated = False
        try:
            self.hit("validate")
            if state.cursor != retained_tokens:
                raise Fault()
        except BaseException:
            state.origin = None
            state.origin_bindable = False
            raise
        state.validated = True

    def bind_origin(
        self, state: s._State, *, tokens: tuple[int, ...], origin: ReplayOrigin
    ) -> None:
        state = self.check(state)
        self.hit("bind_origin")
        bindable = state.origin_bindable
        state.origin_bindable = False
        if (
            not bindable
            or not state.validated
            or state.origin is not None
            or state.tokens != tokens
            or len(tokens) != state.cursor
            or state.cursor != origin.cursor
            or token_digest(tokens) != origin.tokens_sha256
        ):
            raise Fault("incompatible")
        state.origin = origin

    def validate_origin(self, state: s._State, *, expected: ReplayOrigin) -> None:
        state = self.check(state)
        self.hit("validate_origin")
        if (
            state.origin != expected
            or state.cursor != expected.cursor
            or token_digest(state.tokens) != expected.tokens_sha256
        ):
            raise Fault("incompatible")

    def fork(self, state: s._State) -> State:
        state = self.check(state)
        branch = self.allocate(state.tokens)
        branch.layers = copy.deepcopy(state.layers)
        self.hit("fork")
        return branch

    def answer(self, scratch: s._State, query: Query) -> tuple[int, ...]:
        state = self.check(scratch)
        state.origin = None
        state.origin_bindable = False
        state.layers[0]["conv"][0] += 1000
        state.layers[0]["recurrent"].append(999)
        self.attempted += len(query.tokens)
        self.inputs += len(query.tokens)
        state.cursor += len(query.tokens)
        try:
            self.hit("answer")
        except PartialAnswer:
            self.attempted += 1
            self.emitted += 1
            self.exact = False
            raise
        # One emitted token is fed back, while the final EOS is not.
        output = (sum(state.tokens) % 100 + query.tokens[0], 2)
        self.attempted += 1
        self.inputs += 1
        self.emitted += 2
        state.cursor += 1
        self.after_answer_peak = "answer-peak" in self.faults
        self.fail_ledger = "answer-ledger" in self.faults
        return output

    def release(self, state: s._State) -> None:
        if not isinstance(state, State) or state.scope is not self:
            raise Fault("ownership")
        if state.released:
            return
        state.origin = None
        state.origin_bindable = False
        self.hit("release")
        state.released = True

    def close(self) -> None:
        self.calls["close"] += 1
        errors = []
        for state in self.states:
            if not state.released:
                try:
                    self.release(state)
                except BaseException as error:
                    errors.append(error)
        self.closed = True
        try:
            self.hit("close-fault")
        except BaseException as error:
            errors.append(error)
        if errors:
            raise BaseExceptionGroup("scope cleanup", errors)

    def ledger(self) -> s._Memory:
        self.ledger_calls += 1
        self.hit("ledger")
        if self.fail_ledger:
            raise Fault("device")
        live = sum(not state.released for state in self.states)
        return s._Memory(
            live,
            live * 100,
            0,
            self.peak,
            1000,
            1000 + live * 100,
            4096,
            999999 if self.after_answer_peak else 1000 + self.peak,
            4096,
            self.inputs,
            self.emitted,
            self.attempted,
            self.exact,
            None if self.exact else "unknown partial completion",
            live_workspace_bytes=0,
            live_graphs=0,
            graph_intermediate_bytes=0,
            graph_intermediate_accounting="Scalar eager test has no graph allocations",
            logical_input_tokens=self.inputs,
            logical_attempted_input_tokens=self.attempted,
            preparation_input_tokens=0,
            preparation_attempted_input_tokens=0,
            preparation_wall_ns=0,
            preparation_reset_wall_ns=0,
            preparation_events=(),
            workspace_imports=0,
            workspace_exports=0,
            execution_policy="eager-fixed-token-step-v1",
        )


class Weights:
    def __init__(
        self,
        source: SealedSource,
        configurations: tuple[dict[str, BaseException], ...] = (),
    ) -> None:
        self.configurations = configurations
        self.scopes: list[Scope] = []
        self.frozen_eval = True
        self.eos_id = 2
        self.closed = False
        self.synchronizations = 0
        self.sync_fail_at: int | None = None
        self.close_fault: BaseException | None = None
        self.provenance: dict[str, object] = {
            "model_id": s._MODEL,
            "model_revision": s._WEIGHTS,
            "fla_revision": s._SOURCE,
            "config_sha256": "c" * 64,
            "tokenizer_sha256": source._tokenization.artifact,
            "numerical_policy": "synthetic exact integers",
            "all_parameters_frozen": True,
            "eval": True,
            "vocabulary_size": 1000,
        }

    def scope(self) -> Scope:
        assert not self.closed
        faults = (
            self.configurations[len(self.scopes)]
            if len(self.scopes) < len(self.configurations)
            else {}
        )
        scope = Scope(self, faults)
        self.scopes.append(scope)
        return scope

    def synchronize(self) -> None:
        self.synchronizations += 1
        if self.synchronizations == self.sync_fail_at:
            raise Fault("synchronization")

    def close(self) -> None:
        self.closed = True
        if self.close_fault:
            raise self.close_fault


@pytest.fixture
def source() -> SealedSource:
    return SealedSource.seal(
        prefix=(1,),
        records=(
            TokenRecord(RecordId("A"), (10, 11)),
            TokenRecord(RecordId("B"), (20,)),
            TokenRecord(RecordId("C"), (30, 31)),
        ),
        tokenization=TokenizationPin(
            Digest("a" * 64), Digest("b" * 64), "piecewise-record-blocks-v1", 1
        ),
    )


def plan_for(
    tmp_path: Path, source: SealedSource, workload: Workload = _EMPTY_WORKLOAD
) -> s.StudyPlan:
    refs = tuple(
        s.ReferenceAnswer(event.revision.id, event.query.id, (91, 2), "fixture")
        for event in workload.events
        if isinstance(event, Ask)
    )
    return s.StudyPlan(
        s.ExecutionPin(
            s._MODEL,
            s._WEIGHTS,
            s._SOURCE,
            Digest("c" * 64),
            source._tokenization,
            s._digest(s._environment()),
            s._digest("synthetic exact integers"),
            2,
            1000,
        ),
        s.EvaluationPlan(refs, Digest("d" * 64), Digest("e" * 64), Digest("f" * 64)),
        s.ResourceLimits(1 << 50, 100000, 2000000, 100000),
        s.policy_digest(s._MEASUREMENT),
        s.policy_digest(s._FAILURE),
        s.policy_digest(s._FALLBACK),
        tmp_path / "artifacts" / "run",
        tmp_path / "artifacts",
    )


def edits(source: SealedSource) -> tuple[Delete, Delete]:
    a = source.delete(source.base, frozenset({RecordId("A")}))
    c = source.delete(a.target, frozenset({RecordId("C")}))
    return Delete(a), Delete(c)


def run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    source: SealedSource,
    workload: Workload,
    weights: Weights | None = None,
    methods: int = 1,
    plan: s.StudyPlan | None = None,
) -> s.StudyReport:
    weights = weights or Weights(source)
    monkeypatch.setattr(s, "_load_weights", lambda _: weights)
    return s.run_study(
        source=source,
        workload=workload,
        plan=plan or plan_for(tmp_path, source, workload),
        methods=tuple(FullReplay() for _ in range(methods)),
    )


@pytest.mark.parametrize(
    "change",
    [
        "policy",
        "method",
        "reference",
        "budget",
        "branch",
        "query-definition",
        "forged",
        "stale",
        "foreign",
        "output",
    ],
)
def test_admission_before_loading(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource, change: str
) -> None:
    workload = Workload((Ask(source.base, Query("q", (3,), 2)),))
    plan = plan_for(tmp_path, source, workload)
    methods = (FullReplay(),)
    if change == "policy":
        plan = replace(plan, fallback_policy=Digest("0" * 64))
    elif change == "method":
        methods = (object(),)  # type: ignore[assignment]
    elif change == "reference":
        plan = replace(plan, evaluation=replace(plan.evaluation, references=()))
    elif change == "budget":
        plan = replace(
            plan, resources=replace(plan.resources, max_total_consumed_tokens=7)
        )
    elif change == "branch":
        workload = Workload((Ask(source.base, Query("q", (3,) * 2040, 3)),))
    elif change == "query-definition":
        workload = Workload((*workload.events, Ask(source.base, Query("q", (4,), 2))))
    elif change == "forged":
        a, _ = edits(source)
        forged = replace(a.request.target, retained_tokens=123)
        workload = Workload((Delete(replace(a.request, target=forged)),))
    elif change == "stale":
        a, _ = edits(source)
        workload = Workload((a, Ask(source.base, Query("q", (3,), 2))))
    elif change == "foreign":
        other = replace(source.base, source=SourceId("9" * 64))
        workload = Workload((Ask(other, Query("q", (3,), 2)),))
    elif change == "output":
        plan.output.mkdir(parents=True)
        (plan.output / "keep").write_text("owned by another run")
    monkeypatch.setattr(
        s, "_load_weights", lambda _: pytest.fail("admission loaded weights")
    )
    with pytest.raises(s.StudyAdmissionError):
        s.run_study(source=source, workload=workload, plan=plan, methods=methods)


def test_admission_conflicting_reference_and_invalid_query(
    tmp_path: Path, source: SealedSource
) -> None:
    workload = Workload((Ask(source.base, Query("q", (3,), 2)),))
    plan = plan_for(tmp_path, source, workload)
    reference = plan.evaluation.references[0]
    plan = replace(
        plan,
        evaluation=replace(
            plan.evaluation, references=(reference, replace(reference, tokens=(8,)))
        ),
    )
    with pytest.raises(s.StudyAdmissionError):
        s._admit(source, workload, plan, (FullReplay(),))
    for tokens, bound in (((), 1), ((True,), 1), ((3,), 0), ((3,), True)):
        with pytest.raises(ValueError):
            Query("q", tokens, bound)


def test_runtime_union_orders_anchor_and_noop(
    tmp_path: Path, source: SealedSource
) -> None:
    weights = Weights(source)
    endpoints = []
    for groups in (({"A"}, {"C"}), ({"C"}, {"A"}), ({"A", "C"},)):
        plan = plan_for(tmp_path, source)
        runtime = s._TreatmentRuntime(
            source, plan, weights, attestation=s._attest(weights, plan.execution)
        )
        runtime.setup(FullReplay())
        original = runtime._original
        assert isinstance(original, State)
        assert original is runtime._accepted
        for group in groups:
            assert runtime.revision is not None
            result = runtime.delete(
                source.delete(runtime.revision, frozenset(map(RecordId, group)))
            )
            assert result.outcome == "accepted" and result.adopted
            assert runtime._original is original and not original.released
        scope = weights.scopes[-1]
        accepted = runtime._accepted
        assert isinstance(accepted, State)
        assert accepted.tokens == (1, 20)
        assert accepted.cursor == 2
        endpoints.append(runtime.revision)
        calls = scope.calls.copy()
        for ids in (frozenset(), frozenset({RecordId("A")})):
            assert runtime.revision is not None
            row = runtime.delete(source.delete(runtime.revision, ids))
            assert row.outcome == "unchanged" and not row.adopted
            assert runtime._accepted is accepted
            assert {k: v for k, v in scope.calls.items() if k != "ledger"} == {
                k: v for k, v in calls.items() if k != "ledger"
            }
            assert row.attempts[0].cost.wall_ns is not None
            assert row.attempts[0].cost.input_tokens == 0
        if len(groups) == 2:
            assert scope.states[1].released
        assert runtime.close() == ()
        assert scope.ledger().live_states == 0
        assert runtime.close() == ()
        with pytest.raises(s._Failure, match="closed"):
            runtime.answer(source.base, Query("q", (3,), 2))
    assert endpoints[0] == endpoints[1] == endpoints[2]
    assert all(scope.weights is weights for scope in weights.scopes)
    assert len(
        {id(state.layers) for scope in weights.scopes for state in scope.states}
    ) == sum(len(scope.states) for scope in weights.scopes)


def test_runtime_scratch_isolation_and_parent_after_failure(
    tmp_path: Path, source: SealedSource
) -> None:
    weights = Weights(source)
    plan = plan_for(tmp_path, source)
    runtime = s._TreatmentRuntime(
        source, plan, weights, attestation=s._attest(weights, plan.execution)
    )
    runtime.setup(FullReplay())
    scope = weights.scopes[0]
    parent = runtime._accepted
    assert isinstance(parent, State)
    initial = copy.deepcopy(parent.layers)
    for query in (Query("a", (3,), 2), Query("b", (4,), 2), Query("a", (3,), 2)):
        result = runtime.answer(source.base, query)
        assert result.outcome == "answered"
        assert parent.layers == initial and parent.cursor == 6
    scope.faults["answer"] = Fault()
    failed = runtime.answer(source.base, Query("fail", (3,), 2))
    assert failed.outcome == "failed" and scope.ledger().live_states == 1
    assert parent.layers == initial
    assert runtime.answer(source.base, Query("after", (4,), 2)).outcome == "answered"
    assert runtime.close() == ()


@pytest.mark.parametrize("stage", ["replay:2", "validate:2", "fork", "answer"])
def test_report_failures_preserve_actual_and_skip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource, stage: str
) -> None:
    a, _ = edits(source)
    workload = Workload(
        (
            a,
            Ask(a.request.target, Query("q", (3,), 2)),
            Ask(a.request.target, Query("q", (3,), 2)),
        )
    )
    weights = Weights(source, ({stage: Fault()},))
    report = run(monkeypatch, tmp_path, source, workload, weights)
    t = report.treatments[0]
    failed_index = 0 if stage in ("replay:2", "validate:2") else 1
    assert t.events[failed_index].outcome == "failed"
    assert all(
        e.outcome == "skipped" and e.attempts == ()
        for e in t.events[failed_index + 1 :]
    )
    assert t.final_revision == (
        source.base.id if failed_index == 0 else a.request.target.id
    )
    assert t.teardown_complete and not t.workload_complete
    assert report.failed_treatments == 1 and weights.closed
    assert all(state.released for state in weights.scopes[0].states)
    assert "SECRET_VALUE" not in report_bytes(report.artifacts).decode("ascii")


def test_report_postadoption_failure_preserves_new_revision(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource
) -> None:
    a, c = edits(source)
    workload = Workload((a, c, Ask(c.request.target, Query("q", (3,), 2))))
    weights = Weights(source, ({"release:1": Fault()}, {}))
    report = run(monkeypatch, tmp_path, source, workload, weights, methods=2)
    first, second = report.treatments
    assert first.events[1].outcome == "failed" and first.events[1].adopted
    assert first.events[1].accepted_after == c.request.target.id
    assert (
        first.final_revision == c.request.target.id
        and first.events[2].outcome == "skipped"
    )
    assert second.status == "skipped" and len(weights.scopes) == 1
    assert weights.closed and all(state.released for state in weights.scopes[0].states)


@pytest.mark.parametrize("fault", ["replay:1", "validate:1"])
def test_report_setup_partial_storage_and_next_treatment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource, fault: str
) -> None:
    workload = Workload((Ask(source.base, Query("q", (3,), 2)),))
    weights = Weights(source, ({fault: Fault()}, {}))
    report = run(monkeypatch, tmp_path, source, workload, weights, methods=2)
    a, b = report.treatments
    assert a.final_revision is None and a.setup_status == "failed"
    assert a.events[0].outcome == "skipped" and a.teardown_complete
    assert b.status == "complete" and report.status == "partial"
    assert all(state.released for scope in weights.scopes for state in scope.states)


def test_report_duplicate_methods_artifact_roundtrip_and_cost(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource
) -> None:
    workload = Workload((Ask(source.base, Query("q", (3,), 2)),))
    weights = Weights(source)
    report = run(monkeypatch, tmp_path, source, workload, weights, methods=2)
    assert report.complete_treatments == 2 and report.status == "complete"
    assert tuple(t.id for t in report.treatments) == (
        "full-replay-0000",
        "full-replay-0001",
    )
    assert report.questions.scheduled == report.questions.answered == 2
    assert report.shared_weight_bytes == 1000
    for treatment in report.treatments:
        cost = treatment.workload_cost
        assert cost.input_tokens == 8 and cost.emitted_tokens == 2
        assert cost.memory is not None
        assert cost.memory.peak_owned_bytes == 200
        assert cost.memory.cuda_peak_allocated_bytes == 1200
        assert cost.gpu_ns is None and cost.isolated_host_peak_bytes is None
        assert cost.wall_ns is not None and treatment.teardown_cost.wall_ns is not None
        assert (
            treatment.workload_plus_teardown.wall_ns
            == cost.wall_ns + treatment.teardown_cost.wall_ns
        )
        assert treatment.teardown_cost.memory is not None
        assert treatment.teardown_cost.memory.live_states == 0
    index = json.loads(report.artifacts.read_text())
    assert index["schema_version"] == STUDY_INDEX_SCHEMA
    assert index["publication_boundary"] == "payloads-and-index"
    assert not (report.artifacts.parent / "report.json").exists()
    verified = read_study_artifacts(
        report.artifacts, stored_limit=2_000_000, decoded_limit=STUDY_DECODED_LIMIT
    )
    assert verified.report == s._encode(report)
    assert verified.execution == s._attest(
        weights, plan_for(tmp_path, source, workload).execution
    )
    for item in index["files"]:
        payload = (report.artifacts.parent / item["path"]).read_bytes()
        assert item["bytes"] == len(payload)
        assert item["sha256"] == hashlib.sha256(payload).hexdigest()
    stored = json.loads(report_bytes(report.artifacts).decode("ascii"))
    assert stored == s._scalar(report)
    manifest = (report.artifacts.parent / "manifest.json").read_bytes()
    assert hashlib.sha256(manifest).hexdigest() == report.manifest
    assert all(scope.weights is weights for scope in weights.scopes)


def test_report_primary_group_cleanup_and_unsafe_stop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource
) -> None:
    workload = Workload((Ask(source.base, Query("q", (3,), 2)),))
    grouped = ExceptionGroup(
        "nested",
        [
            Fault("backend"),
            ExceptionGroup("cleanup", [Fault("device"), Fault("ownership")]),
        ],
    )
    weights = Weights(source, ({"answer": grouped}, {}))
    report = run(monkeypatch, tmp_path, source, workload, weights, methods=2)
    event = report.treatments[0].events[0]
    assert event.error is not None
    assert event.error.kind == "backend"
    assert [error.kind for error in event.cleanup_errors] == ["device", "ownership"]
    assert report.treatments[1].status == "skipped"
    assert weights.closed and all(state.released for state in weights.scopes[0].states)


def test_report_partial_answer_counters(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource
) -> None:
    workload = Workload(
        (Ask(source.base, Query("q", (3,), 2)), Ask(source.base, Query("q", (3,), 2)))
    )
    weights = Weights(source, ({"answer": PartialAnswer()},))
    report = run(monkeypatch, tmp_path, source, workload, weights)
    answer = report.treatments[0].events[0].answer
    assert answer is not None
    assert (
        answer.tokens == (91,)
        and answer.output_status == "partial"
        and answer.score is None
    )
    assert (
        report.questions.answered == 0
        and report.questions.failed == 1
        and report.questions.skipped == 1
    )
    cost = report.treatments[0].workload_cost
    assert cost.emitted_tokens == 1 and cost.token_coverage == "partial"
    assert cost.input_tokens == 7 and cost.attempted_input_tokens == 8


@pytest.mark.parametrize(
    "peak_field", ["cuda_peak_allocated_bytes", "cuda_peak_reserved_bytes"]
)
def test_cost_post_resource_failure_retains_measurements_and_answer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    source: SealedSource,
    peak_field: str,
) -> None:
    original_ledger = Scope.ledger

    def ledger(scope: Scope) -> s._Memory:
        memory = original_ledger(scope)
        if scope.after_answer_peak:
            memory = replace(memory, cuda_peak_allocated_bytes=1000 + scope.peak)
            return (
                replace(memory, cuda_peak_allocated_bytes=999999)
                if peak_field == "cuda_peak_allocated_bytes"
                else replace(memory, cuda_peak_reserved_bytes=999999)
            )
        return memory

    monkeypatch.setattr(Scope, "ledger", ledger)
    workload = Workload((Ask(source.base, Query("q", (3,), 2)),))
    weights = Weights(source, ({"answer-peak": Fault()},))
    report = run(monkeypatch, tmp_path, source, workload, weights)
    event = report.treatments[0].events[0]
    attempt = next(a for a in event.attempts if a.stage == "ask.answer")
    assert event.answer is not None and attempt.error is not None
    assert event.outcome == "failed" and event.answer.output_status == "complete"
    assert event.answer.tokens == (6, 2)
    assert attempt.error.kind == "budget" and attempt.cost.coverage == "partial"
    assert attempt.cost.input_tokens == 2 and attempt.cost.emitted_tokens == 2
    assert getattr(attempt.cost.memory, peak_field) == 999999
    assert weights.closed


def test_report_ledger_failure_does_not_bypass_cleanup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource
) -> None:
    workload = Workload(
        (Ask(source.base, Query("q", (3,), 2)), Ask(source.base, Query("q", (3,), 2)))
    )
    weights = Weights(source, ({"answer-ledger": Fault()}, {}))
    report = run(monkeypatch, tmp_path, source, workload, weights, methods=2)
    assert report.status == "failed" and report.treatments[1].status == "skipped"
    assert weights.scopes[0].calls["close"] == 1 and weights.closed
    assert all(state.released for state in weights.scopes[0].states)
    assert report.treatments[0].workload_cost.coverage == "partial"
    answer = report.treatments[0].events[0].answer
    assert answer is not None and answer.tokens == (6, 2)


def test_report_adapter_close_and_multiple_release_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource
) -> None:
    class BadClose(_BoundReplay):
        def close(self) -> None:
            raise Fault("method-close")

    monkeypatch.setattr(s, "_bind_method", lambda _: BadClose())
    a, _ = edits(source)
    weights = Weights(
        source,
        ({"release:1": Fault("first-release"), "release:2": Fault("second-release")},),
    )
    report = run(monkeypatch, tmp_path, source, Workload((a,)), weights)
    treatment = report.treatments[0]
    assert treatment.workload_complete and not treatment.teardown_complete
    assert treatment.primary_error is not None
    assert treatment.primary_error.kind == "method-close"
    assert [e.kind for e in treatment.cleanup_errors] == [
        "method-close",
        "first-release",
        "second-release",
    ]
    assert weights.scopes[0].calls["close"] == 1
    assert all(state.released for state in weights.scopes[0].states)


def test_method_close_error_precedes_later_teardown_timer_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource
) -> None:
    class BadClose(_BoundReplay):
        def close(self) -> None:
            raise Fault("method-close")

    finish = s._finish
    tripped = False

    def broken_finish(
        mark: s._Mark,
        window: str,
        backend: s._StateBackend | None = None,
        *,
        partial: bool = False,
    ) -> s.RuntimeCost:
        nonlocal tripped
        if window == "teardown" and not tripped:
            tripped = True
            raise Fault("timer-last")
        return finish(mark, window, backend, partial=partial)

    monkeypatch.setattr(s, "_bind_method", lambda _: BadClose())
    monkeypatch.setattr(s, "_finish", broken_finish)
    weights = Weights(source)
    report = run(monkeypatch, tmp_path, source, Workload(()), weights, methods=2)
    treatment = report.treatments[0]
    assert report.primary_error is not None and treatment.primary_error is not None
    assert report.primary_error.kind == treatment.primary_error.kind == "method-close"
    assert [(error.kind, error.stage) for error in treatment.cleanup_errors] == [
        ("method-close", "teardown.method"),
        ("timer-last", "teardown.accounting"),
    ]
    assert report.treatments[1].status == "skipped"
    assert not treatment.teardown_complete
    assert weights.closed and weights.scopes[0].closed
    assert weights.scopes[0].calls["close"] == 1
    assert all(state.released for state in weights.scopes[0].states)


@pytest.mark.parametrize(
    "failure", ["config", "environment", "numerical", "frozen", "startup"]
)
def test_report_startup_attestation_and_cleanup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource, failure: str
) -> None:
    weights = Weights(source)
    workload = Workload((Ask(source.base, Query("q", (3,), 2)),))
    plan = plan_for(tmp_path, source, workload)
    if failure == "config":
        weights.provenance["config_sha256"] = "9" * 64
    elif failure == "environment":
        plan = replace(
            plan,
            execution=replace(plan.execution, resolved_environment=Digest("9" * 64)),
        )
    elif failure == "numerical":
        plan = replace(
            plan, execution=replace(plan.execution, numerical_policy=Digest("9" * 64))
        )
    elif failure == "frozen":
        weights.frozen_eval = False
    if failure == "startup":

        def fail(_: object) -> None:
            raise Fault("incompatible")

        monkeypatch.setattr(s, "_load_weights", fail)
        report = s.run_study(
            source=source, workload=workload, plan=plan, methods=(FullReplay(),)
        )
    else:
        report = run(monkeypatch, tmp_path, source, workload, weights, plan=plan)
        assert weights.closed
    assert report.skipped_treatments == 1 and report.status == "failed"
    assert not weights.scopes


def test_report_refused_artifact_size_and_write_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource
) -> None:
    workload = Workload(())
    plan = plan_for(tmp_path, source)
    plan = replace(
        plan, resources=replace(plan.resources, retained_artifact_bytes=13000)
    )
    weights = Weights(source)
    monkeypatch.setattr(s, "STUDY_DECODED_LIMIT", 64)
    with pytest.raises(s.StudyArtifactError) as caught:
        run(monkeypatch, tmp_path, source, workload, weights, plan=plan)
    assert caught.value.report.status == "failed" and weights.closed
    assert all(state.released for scope in weights.scopes for state in scope.states)
    second = replace(
        plan_for(tmp_path, source), output=tmp_path / "artifacts" / "write-fails"
    )
    original = ArtifactStore.publish_raw

    def broken(
        store: ArtifactStore, name: str, payload: bytes, *, stored_limit: int
    ) -> object:
        if name == "index.json":
            raise OSError("no write")
        return original(store, name, payload, stored_limit=stored_limit)

    monkeypatch.setattr(ArtifactStore, "publish_raw", broken)
    with pytest.raises(s.StudyArtifactError) as caught:
        run(monkeypatch, tmp_path, source, workload, Weights(source), plan=second)
    assert caught.value.report.primary_error is not None
    assert caught.value.report.primary_error.stage == "publication"


def test_report_scoring_failure_is_not_model_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource
) -> None:
    workload = Workload((Ask(source.base, Query("q", (3,), 2)),))

    def fail(*_: object) -> None:
        raise ValueError("interpreter failed")

    monkeypatch.setattr(s, "_score", fail)
    report = run(monkeypatch, tmp_path, source, workload)
    assert report.treatments[0].events[0].outcome == "answered"
    assert report.questions.unscorable == 1
    assert (
        report.questions.observed_accuracy is None
        and report.questions.completion_adjusted_utility is None
    )


def test_cost_fake_clock_phase_aggregation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource
) -> None:
    ticks = iter(range(0, 100000, 10))
    cpu = iter(range(0, 100000, 3))
    monkeypatch.setattr(time, "perf_counter_ns", lambda: next(ticks))
    monkeypatch.setattr(time, "process_time_ns", lambda: next(cpu))
    report = run(monkeypatch, tmp_path, source, Workload(()))
    treatment = report.treatments[0]
    assert treatment.workload_cost.input_tokens == 6
    assert treatment.workload_cost.memory is not None
    assert treatment.workload_cost.memory.peak_owned_bytes == 100
    assert treatment.workload_cost.wall_ns is not None
    assert treatment.workload_cost.cpu_ns is not None
    assert treatment.teardown_cost.wall_ns is not None
    assert treatment.teardown_cost.cpu_ns is not None
    assert (
        treatment.workload_plus_teardown.wall_ns
        == treatment.workload_cost.wall_ns + treatment.teardown_cost.wall_ns
    )
    assert (
        treatment.workload_plus_teardown.cpu_ns
        == treatment.workload_cost.cpu_ns + treatment.teardown_cost.cpu_ns
    )


@pytest.mark.parametrize("boundary", ["workload-end", "teardown-start", "teardown-end"])
def test_report_phase_boundary_ledger_fault_always_cleans(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource, boundary: str
) -> None:
    original_finish, original_begin = s._finish, s._safe_begin
    tripped = False

    def finish(
        mark: s._Mark,
        window: str,
        backend: s._StateBackend | None = None,
        *,
        partial: bool = False,
    ) -> s.RuntimeCost:
        nonlocal tripped
        if (
            not tripped
            and backend is not None
            and (
                (boundary == "workload-end" and window == "workload")
                or (boundary == "teardown-end" and window == "teardown")
            )
        ):
            tripped = True
            raise Fault("device")
        return original_finish(mark, window, backend, partial=partial)

    def begin(
        backend: s._StateBackend | None, stage: str
    ) -> tuple[s._Mark | None, tuple[s._Error, ...]]:
        nonlocal tripped
        if boundary == "teardown-start" and stage == "teardown" and not tripped:
            tripped = True
            return s._begin(), (s._error(Fault("device"), stage + ".accounting"),)
        return original_begin(backend, stage)

    monkeypatch.setattr(s, "_finish", finish)
    monkeypatch.setattr(s, "_safe_begin", begin)
    weights = Weights(source)
    workload = Workload((Ask(source.base, Query("q", (3,), 2)),))
    report = run(monkeypatch, tmp_path, source, workload, weights, methods=2)
    assert tripped and report.treatments[0].status == "failed"
    assert report.treatments[0].events[0].outcome == "answered"
    assert report.treatments[1].status == "skipped"
    assert weights.closed and weights.scopes[0].calls["close"] == 1
    assert all(state.released for state in weights.scopes[0].states)
    assert report.artifacts.is_file()


def test_runtime_rejected_candidate_preserves_parent_and_disposal_errors(
    tmp_path: Path, source: SealedSource
) -> None:
    weights = Weights(source)
    plan = plan_for(tmp_path, source)
    runtime = s._TreatmentRuntime(
        source, plan, weights, attestation=s._attest(weights, plan.execution)
    )
    runtime.setup(FullReplay())
    scope = weights.scopes[0]
    original = runtime._accepted
    assert isinstance(original, State)
    scope.faults["validate:2"] = Fault("nonfinite")
    first, _ = edits(source)
    result = runtime.delete(first.request)
    assert not result.adopted and result.accepted_after == source.base.id
    assert scope.states[1].released and not original.released
    answer = runtime.answer(source.base, Query("preserved", (3,), 2)).answer
    assert answer is not None and answer.tokens == (6, 2)
    scope.faults["validate"] = Fault("nonfinite")
    scope.faults["release"] = Fault("ownership")
    failed = runtime.delete(first.request)
    assert failed.error is not None
    assert failed.error.kind == "nonfinite"
    assert [e.kind for e in failed.cleanup_errors] == ["ownership"]
    assert failed.accepted_after == source.base.id
    with pytest.raises(s._Failure, match="uncertain"):
        runtime.answer(source.base, Query("blocked", (3,), 2))
    runtime.close()
    assert all(state.released for state in scope.states)


def test_runtime_measured_admission_distinguishes_stale_from_malformed(
    tmp_path: Path, source: SealedSource
) -> None:
    weights = Weights(source)
    plan = plan_for(tmp_path, source)
    runtime = s._TreatmentRuntime(
        source, plan, weights, attestation=s._attest(weights, plan.execution)
    )
    runtime.setup(FullReplay())
    first, _ = edits(source)
    assert runtime.delete(first.request).adopted
    calls = weights.scopes[0].calls["replay"]
    stale = runtime.delete(first.request)
    assert stale.error is not None
    assert stale.error.kind == "stale" and not stale.adopted
    forged = replace(
        first.request, target=replace(first.request.target, retained_tokens=123)
    )
    invalid = runtime.delete(forged)
    assert invalid.error is not None
    assert invalid.error.kind == "malformed" and not invalid.adopted
    assert weights.scopes[0].calls["replay"] == calls
    runtime.close()


def test_report_proposal_failure_and_method_setup_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource
) -> None:
    class BadProposal(_BoundReplay):
        def propose(self, target: Revision, *, base: None = None) -> _ReplayProposal:
            raise Fault("proposal")

    monkeypatch.setattr(s, "_bind_method", lambda _: BadProposal())
    first, _ = edits(source)
    weights = Weights(source)
    report = run(monkeypatch, tmp_path, source, Workload((first,)), weights)
    error = report.treatments[0].events[0].error
    assert error is not None and error.kind == "proposal"
    assert weights.scopes[0].calls["replay"] == 1
    assert weights.closed

    def bad_bind(_: object) -> None:
        raise Fault("method-setup")

    monkeypatch.setattr(s, "_bind_method", bad_bind)
    weights = Weights(source)
    plan = replace(
        plan_for(tmp_path, source), output=tmp_path / "artifacts" / "method-fails"
    )
    report = run(monkeypatch, tmp_path, source, Workload(()), weights, plan=plan)
    error = report.treatments[0].primary_error
    assert error is not None and error.kind == "method-setup"
    assert not weights.scopes and weights.closed


@pytest.mark.parametrize("kind", ["oom", "device", "synchronization"])
def test_report_unsafe_operation_stops_all_treatments(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource, kind: str
) -> None:
    first, _ = edits(source)
    weights = Weights(source, ({"replay:2": Fault(kind)}, {}))
    report = run(monkeypatch, tmp_path, source, Workload((first,)), weights, methods=2)
    error = report.treatments[0].primary_error
    assert error is not None and error.kind == kind
    assert report.treatments[1].status == "skipped"
    assert len(weights.scopes) == 1 and weights.closed


def test_report_shared_close_failure_preserves_workload_and_answer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource
) -> None:
    weights = Weights(source)
    weights.close_fault = Fault("ownership")
    workload = Workload((Ask(source.base, Query("q", (3,), 2)),))
    report = run(monkeypatch, tmp_path, source, workload, weights)
    assert report.treatments[0].status == "complete"
    answer = report.treatments[0].events[0].answer
    assert answer is not None and answer.tokens == (6, 2)
    assert report.primary_error is not None
    assert report.status == "partial" and report.primary_error.kind == "ownership"
    assert len(report.shared_teardown_attempts) == 1


def test_report_budget_bounds_and_immutable_scalar_evidence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource
) -> None:
    workload = Workload((Ask(source.base, Query("q", (3,), 2)),))
    plan = plan_for(tmp_path, source, workload)
    with pytest.raises(s.StudyAdmissionError):
        s._admit(
            source,
            workload,
            replace(
                plan, resources=replace(plan.resources, max_total_consumed_tokens=17)
            ),
            (FullReplay(), FullReplay()),
        )
    plan = replace(
        plan, resources=replace(plan.resources, max_total_consumed_tokens=18)
    )
    report = run(monkeypatch, tmp_path, source, workload, methods=2, plan=plan)
    assert report.questions.correct == 0 and report.questions.observed_accuracy == 0
    assert report.questions.completion_adjusted_utility == 0
    from dataclasses import FrozenInstanceError

    with pytest.raises(FrozenInstanceError):
        report.__setattr__("status", "failed")
    assert "State(" not in json.dumps(s._scalar(report))
    index = json.loads(report.artifacts.read_text())
    assert (
        sum(item["bytes"] for item in index["files"]) + report.artifacts.stat().st_size
        <= plan.resources.retained_artifact_bytes
    )


def test_cost_missing_device_peak_blocks_real_expansion_and_host_gate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource
) -> None:
    original = Scope.ledger

    def no_peak(scope: Scope) -> s._Memory:
        return replace(
            original(scope),
            cuda_peak_allocated_bytes=None,
            cuda_peak_reserved_bytes=None,
        )

    monkeypatch.setattr(Scope, "ledger", no_peak)
    weights = Weights(source)
    report = run(monkeypatch, tmp_path, source, Workload(()), weights, methods=2)
    error = report.treatments[0].primary_error
    assert error is not None and error.kind == "incompatible"
    assert report.treatments[1].status == "skipped"
    assert not weights.scopes[0].states and weights.closed
    plan = plan_for(tmp_path, source)
    plan = replace(
        plan,
        output=tmp_path / "artifacts" / "host-limit",
        resources=replace(plan.resources, host_peak_bytes=1),
    )
    monkeypatch.setattr(
        s, "_load_weights", lambda _: pytest.fail("host gate loaded weights")
    )
    report = s.run_study(
        source=source, workload=Workload(()), plan=plan, methods=(FullReplay(),)
    )
    assert report.primary_error is not None
    assert report.primary_error.kind == "budget" and report.skipped_treatments == 1


def test_borrowed_weights_close_each_scope_and_reference_parent_attestation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource
) -> None:
    weights = Weights(source)
    monkeypatch.setattr(
        s, "_load_weights", lambda _: pytest.fail("borrowed call loaded weights")
    )
    workload = Workload((Ask(source.base, Query("q", (3,), 2)),))
    plan = plan_for(tmp_path, source, workload)
    attestation = s._attest(weights, plan.execution)
    for index in range(2):
        child_plan = replace(plan, output=tmp_path / "artifacts" / f"child-{index}")
        report = s._run_study_with_weights(
            source=source,
            workload=workload,
            plan=child_plan,
            methods=(FullReplay(),),
            weights=weights,
            attestation=attestation,
        )
        assert report.status == "complete" and not weights.closed
        assert report.startup_attempts == report.shared_teardown_attempts == ()
        assert weights.scopes[index].closed
        assert all(state.released for state in weights.scopes[index].states)
        child = json.loads((child_plan.output / "execution.json").read_bytes())
        assert (
            child["parent_execution_evidence_sha256"]
            == hashlib.sha256(attestation).hexdigest()
        )
        assert "backend_provenance" not in child
    assert len(weights.scopes) == 2
    assert all(scope.weights is weights for scope in weights.scopes)
    weights.close()


def test_borrowed_publication_failure_cleans_scope_and_leaves_shared_owner(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource
) -> None:
    weights = Weights(source)
    plan = plan_for(tmp_path, source)
    attestation = s._attest(weights, plan.execution)
    with pytest.raises(s.StudyAdmissionError):
        s._run_study_with_weights(
            source=source,
            workload=Workload(()),
            plan=plan,
            methods=(FullReplay(),),
            weights=weights,
            attestation=s._encode({"unattested": True}),
        )
    assert not plan.output.exists() and not weights.scopes

    def fail_publish(*args: object, **kwargs: object) -> None:
        raise OSError("Injected child publication failure")

    monkeypatch.setattr(s, "_publish", fail_publish)
    with pytest.raises(s.StudyArtifactError):
        s._run_study_with_weights(
            source=source,
            workload=Workload(()),
            plan=plan,
            methods=(FullReplay(),),
            weights=weights,
            attestation=attestation,
        )
    assert weights.scopes[0].closed and not weights.closed
    assert all(state.released for state in weights.scopes[0].states)
    weights.close()


@pytest.mark.parametrize("persistent", [False, True])
@pytest.mark.parametrize(
    "boundary", ["begin-teardown", "ask.answer", "workload", "teardown"]
)
def test_timer_helper_fault_preserves_answers_and_all_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    source: SealedSource,
    persistent: bool,
    boundary: str,
) -> None:
    begin, safe_begin, finish = s._begin, s._safe_begin, s._finish
    armed = False
    failures = 0

    def fail() -> None:
        nonlocal failures
        failures += 1
        raise Fault(f"timer-{failures}")

    def broken_begin(backend: s._StateBackend | None = None) -> s._Mark:
        if armed and (persistent or not failures):
            fail()
        return begin(backend)

    def boundary_begin(
        backend: s._StateBackend | None, stage: str
    ) -> tuple[s._Mark | None, tuple[s._Error, ...]]:
        nonlocal armed
        if boundary == "begin-teardown" and stage == "teardown":
            armed = True
        return safe_begin(backend, stage)

    def broken_finish(
        mark: s._Mark,
        window: str,
        backend: s._StateBackend | None = None,
        *,
        partial: bool = False,
    ) -> s.RuntimeCost:
        nonlocal armed
        if window == boundary:
            armed = True
        if boundary != "begin-teardown" and armed and (persistent or not failures):
            fail()
        return finish(mark, window, backend, partial=partial)

    monkeypatch.setattr(s, "_begin", broken_begin)
    monkeypatch.setattr(s, "_safe_begin", boundary_begin)
    monkeypatch.setattr(s, "_finish", broken_finish)
    weights = Weights(source)
    workload = Workload((Ask(source.base, Query("q", (3,), 2)),))
    report = run(monkeypatch, tmp_path, source, workload, weights, methods=2)
    treatment = report.treatments[0]
    assert treatment.primary_error is not None
    assert treatment.events[0].answer is not None
    assert failures and treatment.primary_error.kind == "timer-1"
    assert treatment.events[0].answer.tokens == (6, 2)
    assert treatment.events[0].answer.output_status == "complete"
    assert report.treatments[1].status == "skipped"
    assert len(weights.scopes) == 1
    assert weights.scopes[0].calls["close"] == 1 and weights.scopes[0].closed
    assert all(state.released for state in weights.scopes[0].states)
    assert weights.closed and len(report.shared_teardown_attempts) == 1
    assert report.status == "failed" and report.artifacts.is_file()
    assert "SECRET_VALUE" not in report_bytes(report.artifacts).decode("ascii")
    if persistent:
        assert report.evaluation_overhead.coverage == "unmeasured"
        assert report.publication_cost.coverage == "unmeasured"


def test_wrapped_group_keeps_partial_answer_and_unsafe_leaves(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource
) -> None:
    grouped = ExceptionGroup("forward and accounting", [Fault("device"), Fault()])
    wrapped = PartialAnswer()
    wrapped.__cause__ = grouped
    weights = Weights(source, ({"answer": wrapped}, {}))
    workload = Workload((Ask(source.base, Query("q", (3,), 2)),))
    report = run(monkeypatch, tmp_path, source, workload, weights, methods=2)
    event = report.treatments[0].events[0]
    assert event.answer is not None and event.error is not None
    assert event.answer.tokens == (91,) and event.answer.output_status == "partial"
    assert event.error.kind == "device"
    assert [error.kind for error in event.cleanup_errors] == ["backend"]
    assert report.treatments[1].status == "skipped" and len(weights.scopes) == 1
    assert weights.closed and all(state.released for state in weights.scopes[0].states)


@pytest.mark.parametrize("borrowed", [False, True])
def test_primary_answer_error_precedes_persistent_timer_cleanup_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    source: SealedSource,
    borrowed: bool,
) -> None:
    weights = Weights(source, ({"answer": PartialAnswer("device")}, {}))
    workload = Workload((Ask(source.base, Query("q", (3,), 2)),))
    plan = plan_for(tmp_path, source, workload)
    attestation = s._attest(weights, plan.execution)
    original = s._finish
    armed = False
    failures = 0

    def fail_finish(
        mark: s._Mark,
        window: str,
        backend: s._StateBackend | None = None,
        *,
        partial: bool = False,
    ) -> s.RuntimeCost:
        nonlocal armed, failures
        armed |= window == "ask.answer"
        if armed:
            failures += 1
            raise Fault(f"timer-{failures}")
        return original(mark, window, backend, partial=partial)

    monkeypatch.setattr(s, "_finish", fail_finish)
    if borrowed:
        report = s._run_study_with_weights(
            source=source,
            workload=workload,
            plan=plan,
            methods=(FullReplay(), FullReplay()),
            weights=weights,
            attestation=attestation,
        )
        assert not weights.closed and report.shared_teardown_attempts == ()
        weights.close()
    else:
        report = run(monkeypatch, tmp_path, source, workload, weights, methods=2)
    event = report.treatments[0].events[0]
    assert event.error is not None and report.primary_error is not None
    assert event.answer is not None
    assert event.error.kind == report.primary_error.kind == "device"
    assert [error.kind for error in event.cleanup_errors] == [
        "timer-1",
        "timer-2",
        "timer-3",
        "timer-4",
    ]
    assert event.answer.tokens == (91,) and event.answer.output_status == "partial"
    assert report.treatments[1].status == "skipped"
    assert weights.closed and weights.scopes[0].closed
    assert weights.scopes[0].calls["close"] == 1
    assert all(state.released for state in weights.scopes[0].states)
    assert report.artifacts.is_file()


def test_parent_deadline_checks_operation_boundaries_and_never_block_cleanup(
    tmp_path: Path, source: SealedSource
) -> None:
    weights = Weights(source)
    workload = Workload(
        (Ask(source.base, Query("q", (3,), 2)), Ask(source.base, Query("q", (3,), 2)))
    )
    plan = plan_for(tmp_path, source, workload)
    expired_calls = 0

    def boundary() -> None:
        nonlocal expired_calls
        if weights.scopes and weights.scopes[0].emitted:
            expired_calls += 1
            raise s._Failure("budget", "parent deadline exceeded")

    report = s._run_study_with_weights(
        source=source,
        workload=workload,
        plan=plan,
        methods=(FullReplay(),),
        weights=weights,
        attestation=s._attest(weights, plan.execution),
        check_boundary=boundary,
    )
    assert expired_calls == 1
    treatment = report.treatments[0]
    assert treatment.events[0].error is not None
    assert treatment.events[0].answer is not None
    assert treatment.events[0].error.stage == "ask.answer.boundary"
    assert treatment.events[0].error.kind == "budget"
    assert treatment.events[0].answer.tokens == (6, 2)
    assert treatment.events[0].answer.output_status == "complete"
    assert treatment.events[1].outcome == "skipped"
    assert treatment.teardown_complete and weights.scopes[0].closed
    assert all(state.released for state in weights.scopes[0].states)
    assert not weights.closed
    weights.close()


def test_preparation_persistence_copy_and_aggregate_cap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource
) -> None:
    original = Scope.ledger
    events: tuple[dict[str, object], ...] = tuple(
        {
            "stage": stage,
            "input_tokens": 0 if stage == "capture-recording" else 1,
            "status": "completed",
            "wall_ns": 1,
        }
        for stage in (
            "warmup-1",
            "warmup-2",
            "warmup-3",
            "capture-recording",
            "capture-validation",
        )
    )

    def ledger(scope: Scope) -> s._Memory:
        memory = original(scope)
        prepared = bool(scope.calls["replay"])
        workspace = prepared and not scope.closed
        return replace(
            memory,
            live_state_bytes=memory.live_state_bytes + (100 if workspace else 0),
            peak_owned_bytes=memory.peak_owned_bytes + (100 if prepared else 0),
            input_tokens=memory.input_tokens + (4 if prepared else 0),
            attempted_input_tokens=memory.attempted_input_tokens
            + (4 if prepared else 0),
            preparation_input_tokens=4 if prepared else 0,
            preparation_attempted_input_tokens=4 if prepared else 0,
            preparation_wall_ns=12 if prepared else 0,
            preparation_reset_wall_ns=7 if prepared else 0,
            preparation_events=events if prepared else (),
            live_workspace_bytes=100 if workspace else 0,
            live_graphs=int(workspace),
            graph_intermediate_bytes=None,
            workspace_imports=0 if scope.closed else 2,
            workspace_exports=0 if scope.closed else 1,
            execution_policy="private-scope-token-graph-v1",
        )

    monkeypatch.setattr(Scope, "ledger", ledger)
    weights = Weights(source)
    report = run(monkeypatch, tmp_path, source, Workload(()), weights)
    treatment = report.treatments[0]
    assert treatment.workload_cost.input_tokens == 10
    memory = treatment.workload_cost.memory
    assert memory is not None
    assert memory.logical_input_tokens == 6 and memory.preparation_input_tokens == 4
    assert memory.preparation_wall_ns == 12 and memory.preparation_reset_wall_ns == 7
    assert memory.graph_intermediate_bytes is None
    assert memory.workspace_imports == 2 and memory.workspace_exports == 1
    assert memory.preparation_events == events
    assert all(
        a is not b for a, b in zip(memory.preparation_events, events, strict=True)
    )
    closed = treatment.teardown_cost.memory
    assert closed is not None and closed.live_workspace_bytes == closed.live_graphs == 0
    assert closed.workspace_imports == closed.workspace_exports == 0
    assert treatment.workload_plus_teardown.input_tokens == 10
    stored = json.loads(report_bytes(report.artifacts))
    assert stored["treatments"][0]["workload_cost"]["memory"] == s._scalar(memory)
    events[0]["status"] = "attempted"
    assert memory.preparation_events[0]["status"] == "completed"
    events[0]["status"] = "completed"

    plan = plan_for(tmp_path, source)
    plan = replace(
        plan,
        output=tmp_path / "artifacts" / "preparation-cap",
        resources=replace(plan.resources, max_total_consumed_tokens=8),
    )
    limited = run(monkeypatch, tmp_path, source, Workload(()), plan=plan)
    assert limited.primary_error is not None and limited.primary_error.kind == "budget"
    assert limited.treatments[0].teardown_complete
    assert limited.treatments[0].teardown_cost.memory is not None
    assert limited.treatments[0].teardown_cost.memory.attempted_input_tokens == 10


@pytest.mark.parametrize("reset_failure", [False, True])
def test_partial_preparation_failure_retains_counts_and_events(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    source: SealedSource,
    reset_failure: bool,
) -> None:
    original_replay, original_ledger = Scope.replay, Scope.ledger

    def replay(scope: Scope, tokens: Sequence[int]) -> State:
        original_replay(scope, tokens)
        scope.exact = False
        raise Fault("device")

    def ledger(scope: Scope) -> s._Memory:
        memory = original_ledger(scope)
        if not scope.calls["replay"]:
            return memory
        completed = 2 if reset_failure else 1
        return replace(
            memory,
            input_tokens=memory.input_tokens + completed,
            attempted_input_tokens=memory.attempted_input_tokens + 2,
            preparation_input_tokens=completed,
            preparation_attempted_input_tokens=2,
            preparation_wall_ns=5,
            preparation_reset_wall_ns=3,
            preparation_events=(
                {
                    "stage": "warmup-1",
                    "input_tokens": 1,
                    "status": "completed",
                    "wall_ns": 1,
                },
                {
                    "stage": "warmup-2",
                    "input_tokens": 1,
                    "status": "completed" if reset_failure else "attempted",
                    "wall_ns": 1,
                },
            ),
            execution_policy="private-scope-token-graph-v1",
        )

    monkeypatch.setattr(Scope, "replay", replay)
    monkeypatch.setattr(Scope, "ledger", ledger)
    weights = Weights(source)
    report = run(monkeypatch, tmp_path, source, Workload(()), weights, methods=2)
    first, second = report.treatments
    assert first.setup_status == "failed" and first.teardown_complete
    assert second.status == "skipped" and weights.closed
    memory = first.teardown_cost.memory
    assert memory is not None and not memory.token_counts_exact
    assert memory.preparation_attempted_input_tokens == 2
    assert memory.preparation_input_tokens == (2 if reset_failure else 1)
    assert (
        memory.input_tokens
        == memory.logical_input_tokens + memory.preparation_input_tokens
    )
    assert (memory.input_tokens == memory.attempted_input_tokens) is reset_failure
    stored = json.loads(report_bytes(report.artifacts))
    assert stored["treatments"][0]["teardown_cost"]["memory"] == s._scalar(memory)


@pytest.mark.parametrize("field", ["live_workspace_bytes", "live_graphs"])
def test_closed_scope_graph_ownership_stops_next_treatment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource, field: str
) -> None:
    original = Scope.ledger

    def ledger(scope: Scope) -> s._Memory:
        memory = original(scope)
        if not scope.closed:
            return memory
        return (
            replace(memory, live_workspace_bytes=1)
            if field == "live_workspace_bytes"
            else replace(memory, live_graphs=1)
        )

    monkeypatch.setattr(Scope, "ledger", ledger)
    weights = Weights(source)
    report = run(monkeypatch, tmp_path, source, Workload(()), weights, methods=2)
    first, second = report.treatments
    assert first.primary_error is not None and first.primary_error.kind == "ownership"
    assert not first.teardown_complete and second.status == "skipped"
    assert first.teardown_cost.memory is not None
    assert first.teardown_cost.memory.live_states == 0
    assert getattr(first.teardown_cost.memory, field) == 1
    assert len(weights.scopes) == 1 and weights.closed


def _canonical_runtime(
    tmp_path: Path, source: SealedSource
) -> tuple[s._TreatmentRuntime, Weights, Scope]:
    weights = Weights(source)
    plan = plan_for(tmp_path, source)
    runtime = s._TreatmentRuntime(
        source, plan, weights, attestation=s._attest(weights, plan.execution)
    )
    runtime.setup(FullReplay())
    return runtime, weights, weights.scopes[-1]


def test_canonical_origin_valid_runtime_replays_exact_tokens_and_keeps_arithmetic(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource
) -> None:
    runtime, weights, scope = _canonical_runtime(tmp_path, source)
    resolved: list[tuple[Revision, tuple[int, ...]]] = []
    retained = SealedSource.retained_tokens

    def resolve(source: SealedSource, revision: Revision) -> tuple[int, ...]:
        tokens = retained(source, revision)
        resolved.append((revision, tokens))
        return tokens

    monkeypatch.setattr(SealedSource, "retained_tokens", resolve)
    original = scope.states[0]
    origin = original.origin
    assert origin is not None and original.validated
    assert origin.source_id == source.id and origin.revision_id == source.base.id
    assert origin.tokens_sha256 == hashlib.sha256(b"[1,10,11,20,30,31]").hexdigest()
    result = runtime.answer(source.base, Query("before", (3,), 2))
    assert result.answer is not None and result.answer.tokens == (6, 2)
    assert original.origin == origin and scope.states[-1].origin is None
    first, _ = edits(source)
    assert runtime.delete(first.request).adopted
    accepted = scope.states[-1]
    assert accepted.tokens == source.retained_tokens(first.request.target)
    assert accepted.origin is not None
    assert accepted.origin.revision_id == first.request.target.id
    assert accepted.origin.tokens_sha256 == token_digest(accepted.tokens)
    assert original.origin == origin and not original.released
    result = runtime.answer(first.request.target, Query("after", (3,), 2))
    assert result.answer is not None and result.answer.tokens == (85, 2)
    assert [revision for revision, _ in resolved].count(source.base) >= 2
    assert any(revision == first.request.target for revision, _ in resolved)
    assert scope.inputs == scope.attempted == 14 and scope.emitted == 4
    assert runtime.close() == ()
    assert all(state.origin is None and state.released for state in scope.states)
    assert not runtime._owned and runtime._accepted_origin is None
    assert not weights.closed


@pytest.mark.parametrize("operation", ["answer", "delete"])
@pytest.mark.parametrize(
    "change",
    [
        "source",
        "revision",
        "tokens",
        "cursor",
        "execution",
        "tokenization-artifact",
        "tokenization-options",
        "tokenization-policy",
        "tokenization-bos",
        "attestation",
        "foreign-scope",
        "unstamped",
    ],
)
def test_canonical_origin_rejects_before_answer_fork_or_deletion_proposal(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    source: SealedSource,
    operation: str,
    change: str,
) -> None:
    runtime, weights, scope = _canonical_runtime(tmp_path, source)
    state = scope.states[0]
    origin = state.origin
    assert origin is not None
    if change in ("source", "revision"):
        state.origin = (
            replace(origin, source_id=SourceId("f" * 64))
            if change == "source"
            else replace(origin, revision_id=RevisionId("f" * 64))
        )
    elif change == "tokens":
        state.tokens = (1, 10, 12, 20, 30, 31)
    elif change == "cursor":
        state.cursor += 1
    elif change == "execution":
        runtime.plan = replace(
            runtime.plan,
            execution=replace(runtime.plan.execution, configuration=Digest("f" * 64)),
        )
    elif change.startswith("tokenization-"):
        pin = runtime.plan.execution.tokenization
        part = change.removeprefix("tokenization-")
        pin = (
            replace(pin, artifact=Digest("f" * 64))
            if part == "artifact"
            else replace(pin, options=Digest("f" * 64))
            if part == "options"
            else replace(pin, policy="original-token-boundaries-v1")
            if part == "policy"
            else replace(pin, bos_id=9)
        )
        runtime.plan = replace(
            runtime.plan, execution=replace(runtime.plan.execution, tokenization=pin)
        )
    elif change == "attestation":
        runtime._attestation += b" "
    elif change == "foreign-scope":
        foreign = weights.scope().allocate(state.tokens)
        foreign.origin = origin
        runtime._accepted = foreign
    else:
        state.origin = None
    proposed: list[Revision] = []
    propose = _BoundReplay.propose

    def record_proposal(
        method: _BoundReplay, target: Revision, *, base: None = None
    ) -> _ReplayProposal:
        proposed.append(target)
        return propose(method, target, base=base)

    monkeypatch.setattr(_BoundReplay, "propose", record_proposal)
    before = scope.calls.copy()
    result = (
        runtime.answer(source.base, Query("blocked", (3,), 2))
        if operation == "answer"
        else runtime.delete(edits(source)[0].request)
    )
    assert result.outcome == "failed" and not result.adopted
    assert result.error is not None
    assert result.error.stage == (
        "ask.origin" if operation == "answer" else "delete.origin"
    )
    assert not proposed
    for name in ("fork", "answer", "replay", "bind_origin"):
        assert scope.calls[name] == before[name]
    assert runtime.revision == source.base
    assert runtime.close() == ()
    for other in weights.scopes[1:]:
        other.close()


@pytest.mark.parametrize("operation", ["answer", "delete"])
def test_canonical_origin_recomputes_source_tokens_at_each_guard(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    source: SealedSource,
    operation: str,
) -> None:
    runtime, _, scope = _canonical_runtime(tmp_path, source)
    retained = SealedSource.retained_tokens

    def changed(source: SealedSource, revision: Revision) -> tuple[int, ...]:
        tokens = retained(source, revision)
        return (*tokens[:-1], 32)

    monkeypatch.setattr(SealedSource, "retained_tokens", changed)
    result = (
        runtime.answer(source.base, Query("blocked", (3,), 2))
        if operation == "answer"
        else runtime.delete(edits(source)[0].request)
    )
    assert result.outcome == "failed" and result.error is not None
    assert result.error.stage.endswith(".origin")
    assert scope.calls["replay"] == 1
    assert scope.calls["fork"] == scope.calls["answer"] == 0
    assert runtime.close() == ()


@pytest.mark.parametrize("operation", ["answer", "delete"])
def test_canonical_origin_rejects_original_state_after_revision_adoption(
    tmp_path: Path, source: SealedSource, operation: str
) -> None:
    runtime, _, scope = _canonical_runtime(tmp_path, source)
    first, second = edits(source)
    assert runtime.delete(first.request).adopted
    runtime._accepted = scope.states[0]
    before = scope.calls.copy()
    result = (
        runtime.answer(first.request.target, Query("stale", (3,), 2))
        if operation == "answer"
        else runtime.delete(second.request)
    )
    assert result.outcome == "failed" and result.error is not None
    assert result.error.stage.endswith(".origin")
    assert scope.calls["fork"] == before["fork"]
    assert scope.calls["replay"] == before["replay"]
    assert runtime.close() == ()


@pytest.mark.parametrize("phase", ["setup", "delete"])
@pytest.mark.parametrize(
    "failure", ["replay", "validate", "bind_origin", "validate_origin"]
)
def test_canonical_origin_failed_candidate_is_never_adopted_and_is_cleared(
    tmp_path: Path, source: SealedSource, phase: str, failure: str
) -> None:
    weights = Weights(source)
    plan = plan_for(tmp_path, source)
    runtime = s._TreatmentRuntime(
        source, plan, weights, attestation=s._attest(weights, plan.execution)
    )
    if phase == "setup":
        weights.configurations = ({failure: Fault()},)
        with pytest.raises(s._StepFailed):
            runtime.setup(FullReplay())
        assert runtime._accepted is None and runtime.revision is None
    else:
        runtime.setup(FullReplay())
        scope = weights.scopes[0]
        # The first origin check protects the prior, the second checks the candidate.
        key = "validate_origin:3" if failure == "validate_origin" else failure
        scope.faults[key] = Fault()
        result = runtime.delete(edits(source)[0].request)
        assert result.outcome == "failed" and not result.adopted
        assert runtime.revision == source.base
        assert runtime._accepted is scope.states[0]
        if failure != "replay":
            assert scope.states[-1].released
            assert scope.states[-1].origin is None
    scope = weights.scopes[0]
    if failure in ("replay", "validate"):
        assert scope.calls["bind_origin"] == (0 if phase == "setup" else 1)
    assert runtime.close() == ()
    assert all(state.released and state.origin is None for state in scope.states)


@pytest.mark.parametrize("borrowed", [False, True])
def test_canonical_origin_execute_study_binds_raw_attestation_without_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    source: SealedSource,
    borrowed: bool,
) -> None:
    weights = Weights(source)
    weights.provenance.update(
        execution_policy="fixture-policy",
        execution_policy_detail="fixture-detail",
        execution_source_sha256="f" * 64,
    )
    plan = plan_for(tmp_path, source)
    raw = s._attest(weights, plan.execution)
    bound: list[ReplayOrigin] = []
    published: list[bytes | None] = []
    bind = Scope.bind_origin

    def capture_bind(
        scope: Scope, state: s._State, *, tokens: tuple[int, ...], origin: ReplayOrigin
    ) -> None:
        bind(scope, state, tokens=tokens, origin=origin)
        bound.append(origin)

    def publish(
        store: ArtifactStore,
        manifest: bytes,
        provenance: bytes | None,
        report: s.StudyReport,
        limit: int,
    ) -> s.StudyReport:
        published.append(provenance)
        return report

    monkeypatch.setattr(Scope, "bind_origin", capture_bind)
    monkeypatch.setattr(s, "_load_weights", lambda _: weights)
    monkeypatch.setattr(s, "_publish", publish)
    if borrowed:
        report = s._run_study_with_weights(
            source=source,
            workload=_EMPTY_WORKLOAD,
            plan=plan,
            methods=(FullReplay(), FullReplay()),
            weights=weights,
            attestation=raw,
        )
    else:
        report = s.run_study(
            source=source,
            workload=_EMPTY_WORKLOAD,
            plan=plan,
            methods=(FullReplay(), FullReplay()),
        )
    assert report.status == "complete" and report.complete_treatments == 2
    assert len(bound) == 2
    for origin in bound:
        assert (
            origin.execution_pin_sha256
            == hashlib.sha256(s._encode(plan.execution)).hexdigest()
        )
        assert origin.attestation_sha256 == hashlib.sha256(raw).hexdigest()
    wrapper = s._encode(
        {
            "parent_execution_evidence_sha256": hashlib.sha256(raw).hexdigest(),
            "shared_weights_lifetime": "owned by parent assay",
        }
    )
    assert published == [wrapper if borrowed else raw]
    assert bound[0].attestation_sha256 != hashlib.sha256(wrapper).hexdigest()
    assert weights.closed is (not borrowed)
    assert all(scope.closed for scope in weights.scopes)
    assert all(
        state.origin is None for scope in weights.scopes for state in scope.states
    )
    assert {p.name for p in plan.output.iterdir()} == {".emend-terminal.json"}


@pytest.mark.parametrize("borrowed", [False, True])
@pytest.mark.parametrize(
    "fault",
    [
        "symlink",
        "leaf-symlink",
        "capacity",
        "fallocate",
        "fsync",
        "traversal-open",
        "traversal-close",
    ],
)
def test_store_reservation_precedes_load_and_borrowed_scope(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    source: SealedSource,
    borrowed: bool,
    fault: str,
) -> None:
    import os

    from emend._artifact_store import ArtifactStoreError

    plan = plan_for(tmp_path, source)
    weights = Weights(source)
    attestation = s._attest(weights, plan.execution)
    plan.output.parent.mkdir(parents=True)
    if fault == "symlink":
        real = tmp_path / "real"
        real.mkdir()
        alias = plan.output.parent / "alias"
        alias.symlink_to(real, target_is_directory=True)
        plan = replace(plan, output=alias / "run", artifact_root=tmp_path)
    elif fault == "leaf-symlink":
        plan.output.symlink_to(plan.output.parent / "missing")
    elif fault == "capacity":
        monkeypatch.setattr(s, "STUDY_TERMINAL_BYTES", 8)

    def fail(*args: object, **kwargs: object) -> object:
        raise OSError("reservation")

    if fault == "fallocate":
        monkeypatch.setattr(os, "posix_fallocate", fail)
    elif fault == "fsync":
        monkeypatch.setattr(os, "fsync", fail)
    elif fault == "traversal-open":
        original_open = os.open

        def open_fd(
            name: str, flags: int, mode: int = 0o777, *, dir_fd: int | None = None
        ) -> int:
            if name == plan.output.parent.name:
                raise OSError("traversal")
            return original_open(name, flags, mode, dir_fd=dir_fd)

        monkeypatch.setattr(os, "open", open_fd)
    elif fault == "traversal-close":
        original_close = os.close

        def close_fd(fd: int) -> None:
            original_close(fd)
            raise OSError("traversal-close")

        monkeypatch.setattr(os, "close", close_fd)
    monkeypatch.setattr(
        s, "_load_weights", lambda _: pytest.fail("reservation loaded weights")
    )
    with pytest.raises((s.StudyAdmissionError, ArtifactStoreError)):
        if borrowed:
            s._run_study_with_weights(
                source=source,
                workload=_EMPTY_WORKLOAD,
                plan=plan,
                methods=(FullReplay(),),
                weights=weights,
                attestation=attestation,
            )
        else:
            s.run_study(
                source=source,
                workload=_EMPTY_WORKLOAD,
                plan=plan,
                methods=(FullReplay(),),
            )
    assert not weights.scopes and not weights.closed


def test_production_encoded_publication_relief_and_canonical_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: SealedSource,
) -> None:
    # A repetitive scalar report exceeds the local allowance before encoding.
    plan = plan_for(tmp_path, source)
    plan = replace(
        plan, resources=replace(plan.resources, retained_artifact_bytes=25_000)
    )
    original = s._evaluate

    def evaluate(
        treatments: tuple[s._TreatmentResult, ...], plan: s.StudyPlan
    ) -> tuple[tuple[s._TreatmentResult, ...], s._QuestionCounts]:
        updated, counts = original(treatments, plan)
        return tuple(
            replace(
                t,
                workload_cost=replace(
                    t.workload_cost, reason="repeated scalar evidence " * 6000
                ),
            )
            for t in updated
        ), counts

    monkeypatch.setattr(s, "_evaluate", evaluate)
    output, manifest = s._admit(source, _EMPTY_WORKLOAD, plan, (FullReplay(),))
    report = run(monkeypatch, tmp_path, source, _EMPTY_WORKLOAD, plan=plan)
    result = read_study_artifacts(
        report.artifacts, stored_limit=25_000, decoded_limit=STUDY_DECODED_LIMIT
    )
    assert len(result.report) + len(result.manifest) > 25_000
    assert result.report == s._encode(report)
    assert result.manifest == s._encode(
        {
            "resolved_plan": json.loads(manifest),
            "execution_evidence_digest": hashlib.sha256(
                result.execution or b""
            ).hexdigest(),
        }
    )
    assert report.artifacts == output / "index.json"
    assert (
        sum(f.stored.bytes for f in result.files) + report.artifacts.stat().st_size
        < 25_000
    )
    assert not (output / "report.json").exists()


@pytest.mark.parametrize("fault", ["report", "index", "scan", "terminal", "close"])
def test_publication_faults_preserve_runtime_timer_and_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    source: SealedSource,
    fault: str,
) -> None:
    weights = Weights(source, ({"answer": PartialAnswer("device")},))
    workload = Workload((Ask(source.base, Query("q", (3,), 2)),))
    original_finish = s._finish

    def finish(
        mark: s._Mark,
        window: str,
        backend: s._StateBackend | None = None,
        *,
        partial: bool = False,
    ) -> s.RuntimeCost:
        if window == "publication-through-static-artifacts":
            raise Fault("publication-timer")
        return original_finish(mark, window, backend, partial=partial)

    monkeypatch.setattr(s, "_finish", finish)
    original_raw = ArtifactStore.publish_raw
    original_publish = ArtifactStore.publish
    original_close = ArtifactStore.close
    calls: list[str] = []
    primary = Fault("publication-primary")
    terminal_error = Fault("terminal-error")
    close_error = Fault("close-error")

    def raw(
        store: ArtifactStore, name: str, payload: bytes, *, stored_limit: int
    ) -> object:
        if name == "index.json" and fault in ("index", "terminal"):
            raise primary
        return original_raw(store, name, payload, stored_limit=stored_limit)

    def publish(
        store: ArtifactStore,
        name: str,
        payload: bytes,
        *,
        stored_limit: int,
        decoded_limit: int,
    ) -> object:
        if fault == "report":
            raise primary
        return original_publish(
            store, name, payload, stored_limit=stored_limit, decoded_limit=decoded_limit
        )

    original_inventory = ArtifactStore.inventory

    def inventory(store: ArtifactStore) -> object:
        if fault == "scan":
            raise primary
        return original_inventory(store)

    original_terminal = ArtifactStore.terminal

    def terminal(store: ArtifactStore, reason: object) -> object:
        calls.append("terminal")
        if fault == "terminal":
            raise terminal_error
        return original_terminal(store, reason)  # type: ignore[arg-type]

    def close(store: ArtifactStore) -> None:
        calls.append("close")
        original_close(store)
        raise BaseExceptionGroup("close leaves", [close_error, KeyboardInterrupt()])

    monkeypatch.setattr(ArtifactStore, "publish_raw", raw)
    monkeypatch.setattr(ArtifactStore, "publish", publish)
    monkeypatch.setattr(ArtifactStore, "inventory", inventory)
    monkeypatch.setattr(ArtifactStore, "terminal", terminal)
    monkeypatch.setattr(ArtifactStore, "close", close)
    with pytest.raises(s.StudyArtifactError) as caught:
        run(monkeypatch, tmp_path, source, workload, weights)
    report = caught.value.report
    assert report.primary_error is not None and report.primary_error.kind == "device"
    kinds = [e.kind for e in report.cleanup_errors]
    assert "publication-timer" in kinds
    if fault != "close":
        assert kinds.index("publication-timer") < kinds.index("publication-primary")
    if fault == "terminal":
        assert (
            kinds.index("publication-primary")
            < kinds.index("terminal-error")
            < kinds.index("close-error")
        )
    assert kinds[-2:] == ["close-error", "interrupted"]
    assert calls == (["close"] if fault == "close" else ["terminal", "close"])
    assert report.treatments[0].events[0].answer is not None
    assert report.treatments[0].events[0].answer.tokens == (91,)
    assert report.status == "failed" and weights.closed
    if fault == "close":
        result = read_study_artifacts(
            report.artifacts, stored_limit=2_000_000, decoded_limit=STUDY_DECODED_LIMIT
        )
        assert result.index_schema == STUDY_INDEX_SCHEMA
        assert (
            report.artifacts.parent / ".emend-terminal.json"
        ).read_bytes() == b" " * 1024
    else:
        assert not report.artifacts.exists()


def test_oversized_group_preserves_every_leaf_partial_id_and_incomplete_terminal(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    source: SealedSource,
) -> None:
    leaves = [PartialAnswer("device"), *(Fault(f"leaf-{i}") for i in range(200))]
    weights = Weights(
        source, ({"answer": BaseExceptionGroup("large failure", leaves)},)
    )
    monkeypatch.setattr(s, "STUDY_DECODED_LIMIT", 4096)
    workload = Workload((Ask(source.base, Query("q", (3,), 2)),))
    with pytest.raises(s.StudyArtifactError) as caught:
        run(monkeypatch, tmp_path, source, workload, weights)
    report = caught.value.report
    event = report.treatments[0].events[0]
    assert event.error is not None and event.error.kind == "device"
    assert [e.kind for e in event.cleanup_errors] == [f"leaf-{i}" for i in range(200)]
    assert event.answer is not None and event.answer.tokens == (91,)
    assert len(s._encode(report)) > 4096 and report.status == "failed"
    terminal = json.loads(
        (report.artifacts.parent / ".emend-terminal.json").read_bytes()
    )
    assert terminal["evidence_complete"] is False
    assert (
        terminal["current_inventory_complete"] is False
        and terminal["failure_cap_proven"] is False
    )
    assert (
        not report.artifacts.exists()
        and not (report.artifacts.parent / "report.emend").exists()
    )


def test_store_closes_when_report_assembly_exits(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource
) -> None:
    weights = Weights(source)
    primary = KeyboardInterrupt()

    def fail(*args: object, **kwargs: object) -> object:
        raise primary

    monkeypatch.setattr(s, "_evaluate", fail)
    real_close = ArtifactStore.close
    closed: list[ArtifactStore] = []

    def close(store: ArtifactStore) -> None:
        closed.append(store)
        real_close(store)

    monkeypatch.setattr(ArtifactStore, "close", close)
    with pytest.raises(KeyboardInterrupt) as caught:
        run(monkeypatch, tmp_path, source, _EMPTY_WORKLOAD, weights)
    assert caught.value is primary and weights.closed
    assert len(closed) == 1 and closed[0]._closed
    assert (
        json.loads(
            (tmp_path / "artifacts" / "run" / ".emend-terminal.json").read_bytes()
        )["reason"]
        == "interrupted"
    )


def test_private_demand_injection_preserves_proposal_noop_and_ownership(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource
) -> None:
    weights = Weights(source)
    plan = plan_for(tmp_path, source)
    demands: list[tuple[str, int | None, Revision]] = []
    proposed: list[Revision] = []
    propose = _BoundReplay.propose

    def proposal(
        method: _BoundReplay, target: Revision, *, base: None = None
    ) -> _ReplayProposal:
        proposed.append(target)
        return propose(method, target, base=base)

    def demand(
        runtime: s._TreatmentRuntime,
        revision: Revision,
        tokens: tuple[int, ...],
        stage: str,
        event_index: int | None,
    ) -> tuple[s._State, ReplayOrigin]:
        backend = runtime._backend
        assert backend is not None
        if stage == "delete":
            assert proposed[-1] == revision
        demands.append((stage, event_index, revision))
        state = runtime._own(backend.replay(tokens))
        expected = runtime._origin(revision, tokens)
        backend.validate(state, retained_tokens=revision.retained_tokens)
        backend.bind_origin(state, tokens=tokens, origin=expected)
        backend.validate_origin(state, expected=expected)
        return state, expected

    monkeypatch.setattr(_BoundReplay, "propose", proposal)
    runtime = s._TreatmentRuntime(
        source, plan, weights, attestation=b"raw", _canonical_demand=demand
    )
    runtime.setup(FullReplay())
    first, _ = edits(source)
    assert runtime.delete(first.request, 3).adopted
    accepted, revision = runtime._accepted, runtime.revision
    counters = weights.scopes[0].calls.copy()
    assert revision is not None
    noop = runtime.delete(source.delete(revision, first.request.requested), 4)
    assert noop.outcome == "unchanged" and not noop.adopted
    assert runtime._accepted is accepted and runtime.revision == revision
    assert weights.scopes[0].calls["replay"] == counters["replay"]
    assert demands == [("setup", None, source.base), ("delete", 3, revision)]
    assert proposed == [revision]
    assert runtime.close() == ()


def test_injected_allocation_is_owned_before_recorder_post_failure(
    tmp_path: Path, source: SealedSource
) -> None:
    weights = Weights(source)
    plan = plan_for(tmp_path, source)

    def demand(
        runtime: s._TreatmentRuntime,
        revision: Revision,
        tokens: tuple[int, ...],
        stage: str,
        event_index: int | None,
    ) -> tuple[s._State, ReplayOrigin]:
        assert runtime._backend is not None
        state = runtime._own(runtime._backend.replay(tokens))
        return state, runtime._origin(revision, tokens)

    class Observe(s._Recorder):
        def _observe(self, stage: str) -> None:
            if stage == "setup.replay.after":
                assert runtime._original in runtime._owned
                raise Fault("post-observation")

    runtime = s._TreatmentRuntime(
        source, plan, weights, attestation=b"raw", _canonical_demand=demand
    )
    runtime.recorder = Observe(plan, weights)
    with pytest.raises(s._StepFailed) as caught:
        runtime.setup(FullReplay())
    assert caught.value.error.stage == "setup.replay.after"
    assert runtime._accepted is None and runtime.revision is None
    assert runtime.close() == ()
    assert all(state.released for state in weights.scopes[0].states)


def test_runtime_factory_receives_exact_caller_inputs(
    tmp_path: Path, source: SealedSource
) -> None:
    weights = Weights(source)
    plan = plan_for(tmp_path, source)
    called: list[s._TreatmentRuntime] = []
    boundary_calls: list[bool] = []

    def boundary() -> None:
        boundary_calls.append(True)

    def factory(
        source: SealedSource,
        plan: s.StudyPlan,
        weights: s._Weights,
        check_boundary: Callable[[], None] | None = None,
        *,
        attestation: bytes,
    ) -> s._TreatmentRuntime:
        assert weights is borrowed and attestation is raw and check_boundary is boundary
        runtime = s._TreatmentRuntime(
            source, plan, weights, check_boundary, attestation=attestation
        )
        called.append(runtime)
        return runtime

    borrowed, raw = weights, b"exact raw attestation"
    result, unsafe = s._run_treatment(
        "injected",
        FullReplay(),
        source,
        Workload(()),
        plan,
        weights,
        17,
        boundary,
        attestation=raw,
        _runtime_factory=factory,
    )
    assert result.status == "complete" and not unsafe and len(called) == 1
    assert called[0].recorder.token_offset == 17 and boundary_calls
    assert not weights.closed and weights.scopes[0].closed


def test_observation_errors_keep_order_and_never_block_cleanup(
    tmp_path: Path, source: SealedSource
) -> None:
    weights = Weights(source)
    plan = plan_for(tmp_path, source)
    caught: list[tuple[BaseException, str]] = []
    calls: list[str] = []
    before, primary, after = Fault("before"), Fault("body"), Fault("after")

    class Observe(s._Recorder):
        def _observe(self, stage: str) -> None:
            raise before if stage.endswith(".before") else after

        def _caught(self, error: BaseException, stage: str) -> None:
            caught.append((error, stage))

    def operation() -> None:
        calls.append("cleanup")
        raise primary

    recorder = Observe(plan, weights)
    with pytest.raises(s._StepFailed):
        recorder.run("close", operation, cleanup=True)
    assert calls == ["cleanup"]
    assert caught == [
        (before, "close.before"),
        (primary, "close"),
        (after, "close.after"),
    ]
    attempt = recorder.attempts[0]
    assert attempt.error is not None and attempt.error.kind == "before"
    assert [error.kind for error in attempt.cleanup_errors] == ["body", "after"]


def test_legacy_record_fields_policies_and_manifest_stay_cpu_free(
    tmp_path: Path, source: SealedSource
) -> None:
    from dataclasses import fields

    assert tuple(field.name for field in fields(s._TreatmentResult)) == (
        "id",
        "setup_status",
        "final_revision",
        "workload_complete",
        "teardown_complete",
        "status",
        "setup_attempts",
        "teardown_attempts",
        "events",
        "primary_error",
        "cleanup_errors",
        "workload_cost",
        "teardown_cost",
        "workload_plus_teardown",
    )
    plan = plan_for(tmp_path, source)
    _, manifest = s._admit(source, Workload(()), plan, (FullReplay(),))
    decoded = json.loads(manifest)
    assert decoded["schema_version"] == "emend-replay-study-v1"
    assert decoded["required_token_upper_bound"] == 6
    assert decoded["policies"][s._FALLBACK]["contents"] == {
        "attempts": 1,
        "fallback": False,
        "retry": False,
    }
    assert (
        "cpu-causal" not in manifest.decode() and "mechanism" not in manifest.decode()
    )


class _BorrowedRun:
    def __init__(self, tmp_path: Path, source: SealedSource) -> None:
        self.source = source
        self.workload = Workload(
            (
                Ask(source.base, Query("first", (3,), 2)),
                Ask(source.base, Query("second", (4,), 2)),
            )
        )
        self.plan = plan_for(tmp_path, source, self.workload)
        self.weights = Weights(source)
        self.attestation = s._attest(self.weights, self.plan.execution)
        self.progress = s._BorrowedStudyProgress()

    def run(
        self, *, methods: int = 1, check_boundary: Callable[[], None] | None = None
    ) -> s.StudyReport:
        return s._run_study_with_weights(
            source=self.source,
            workload=self.workload,
            plan=self.plan,
            methods=(FullReplay(),) * methods,
            weights=self.weights,
            attestation=self.attestation,
            check_boundary=check_boundary,
            progress=self.progress,
        )

    def snapshot(self) -> s._BorrowedStudySnapshot:
        assert self.progress.claimed and self.progress.snapshot is not None
        return self.progress.snapshot


def _assert_scopes_closed(weights: Weights) -> None:
    for scope in weights.scopes:
        assert scope.closed and scope.calls["close"] == 1
        assert all(state.released for state in scope.states)


@pytest.fixture
def borrowed_run(
    tmp_path: Path, source: SealedSource, monkeypatch: pytest.MonkeyPatch
) -> Iterator[_BorrowedRun]:
    child = _BorrowedRun(tmp_path, source)
    loads: list[s.StudyPlan] = []

    def load(plan: s.StudyPlan) -> Weights:
        loads.append(plan)
        return child.weights

    monkeypatch.setattr(s, "_load_weights", load)
    yield child
    assert not loads and not child.weights.closed
    _assert_scopes_closed(child.weights)
    child.weights.close()


def _assert_terminal_only(plan: s.StudyPlan, reason: str) -> None:
    terminal = plan.output / ".emend-terminal.json"
    assert tuple(plan.output.iterdir()) == (terminal,)
    data = terminal.read_bytes()
    assert len(data) == 1024
    frame = json.loads(data)
    assert frame["reason"] == reason
    assert frame["evidence_complete"] is False
    assert frame["current_inventory_complete"] is False
    assert frame["failure_cap_proven"] is False


def _interrupt_scoring(
    child: _BorrowedRun,
    monkeypatch: pytest.MonkeyPatch,
    *,
    at: int = 1,
    methods: int = 1,
    fail_start: bool = False,
) -> s._BorrowedStudySnapshot:
    interrupt = KeyboardInterrupt()
    begin, evaluate, score, finish = (
        s._safe_begin,
        s._evaluate,
        s._score,
        s._safe_finish,
    )
    before: list[s._BorrowedStudySnapshot] = []
    raw: list[tuple[s._TreatmentResult, ...]] = []
    at_entry: list[s._BorrowedStudySnapshot] = []
    compared: list[s._Answer] = []
    finishes: list[str] = []
    closed: list[ArtifactStore] = []
    close = ArtifactStore.close

    def broken_start() -> s._Mark:
        raise ExceptionGroup("timer", [Fault("start"), Fault("start-tail")])

    def start(
        backend: s._StateBackend | None, stage: str
    ) -> tuple[s._Mark | None, tuple[s._Error, ...]]:
        if stage == "evaluation":
            before.append(child.snapshot())
            if fail_start:
                with monkeypatch.context() as patch:
                    patch.setattr(s, "_begin", broken_start)
                    return begin(backend, stage)
        return begin(backend, stage)

    def observe(
        treatments: tuple[s._TreatmentResult, ...], plan: s.StudyPlan
    ) -> tuple[tuple[s._TreatmentResult, ...], s._QuestionCounts]:
        _assert_scopes_closed(child.weights)
        raw.append(treatments)
        at_entry.append(child.snapshot())
        assert at_entry[0].treatments is treatments
        return evaluate(treatments, plan)

    def compare(answer: s._Answer, reference: s.ReferenceAnswer, eos: int) -> bool:
        compared.append(answer)
        if len(compared) == at:
            raise interrupt
        return score(answer, reference, eos)

    def stop(
        mark: s._Mark | None,
        window: str,
        backend: s._StateBackend | None,
        *,
        partial: bool = False,
    ) -> tuple[s.RuntimeCost, tuple[s._Error, ...]]:
        if window.startswith("evaluation"):
            finishes.append(window)
        return finish(mark, window, backend, partial=partial)

    def close_store(store: ArtifactStore) -> None:
        closed.append(store)
        close(store)

    with monkeypatch.context() as patch:
        patch.setattr(s, "_safe_begin", start)
        patch.setattr(s, "_evaluate", observe)
        patch.setattr(s, "_score", compare)
        patch.setattr(s, "_safe_finish", stop)
        patch.setattr(ArtifactStore, "close", close_store)
        with pytest.raises(KeyboardInterrupt) as caught:
            child.run(methods=methods)
    assert caught.value is interrupt and not hasattr(interrupt, "report")
    assert len(before) == len(raw) == len(closed) == 1 and not finishes
    assert (
        closed[0]._closed and closed[0]._terminal_used and closed[0]._stage_counter == 0
    )
    _assert_terminal_only(child.plan, "interrupted")
    snapshot = child.snapshot()
    assert snapshot is at_entry[0] and snapshot is not before[0]
    assert before[0].treatments is raw[0] is snapshot.treatments
    assert not snapshot.evaluated and snapshot.evaluation_overhead is None
    assert len(compared) == at
    assert tuple(compared) == tuple(e.answer for e in raw[0][0].events[:at])
    assert all(answer.output_status == "complete" for answer in compared)
    (scope,) = child.weights.scopes
    assert scope.calls["answer"] == sum(e.answer is not None for e in raw[0][0].events)
    if fail_start:
        assert [(e.kind, e.stage) for e in snapshot.cleanup_errors] == [
            ("start", "evaluation.accounting"),
            ("start-tail", "evaluation.accounting"),
        ]
        assert snapshot.errors == before[0].errors + snapshot.cleanup_errors
        assert snapshot.primary_error is (
            before[0].primary_error or snapshot.cleanup_errors[0]
        )
    else:
        assert snapshot == before[0]
    return snapshot


@pytest.mark.parametrize("at", [1, 2])
def test_borrowed_progress_interrupted_comparison(
    borrowed_run: _BorrowedRun, monkeypatch: pytest.MonkeyPatch, at: int
) -> None:
    snapshot = _interrupt_scoring(borrowed_run, monkeypatch, at=at)
    assert borrowed_run.progress.entered == 1
    assert (
        snapshot.primary_error is None
        and snapshot.cleanup_errors == snapshot.errors == ()
    )
    (row,) = snapshot.treatments
    assert row.status == "complete" and row.teardown_complete
    assert row.final_revision == borrowed_run.source.base.id
    for event, query, tokens in zip(
        row.events, ("first", "second"), ((6, 2), (7, 2)), strict=True
    ):
        assert (
            event.outcome == "answered" and event.accepted_after == row.final_revision
        )
        assert event.attempts[-1].stage == "ask.release-scratch"
        answer = event.answer
        assert (
            answer is not None and answer.query_id == query and answer.tokens == tokens
        )
        assert answer.output_status == "complete" and answer.stop_reason == "eos"
        assert answer.score is None and answer.unscorable_reason == "evaluation pending"
    memory = row.teardown_cost.memory
    assert memory is not None and memory.token_counts_exact and memory.live_states == 0
    assert (
        memory.attempted_input_tokens,
        memory.input_tokens,
        memory.emitted_tokens,
    ) == (10, 10, 4)


@pytest.mark.parametrize("fail_start", [False, True])
def test_borrowed_progress_partial_answer_and_skipped_ask(
    borrowed_run: _BorrowedRun, monkeypatch: pytest.MonkeyPatch, fail_start: bool
) -> None:
    borrowed_run.workload = Workload(
        (*borrowed_run.workload.events, borrowed_run.workload.events[0])
    )
    borrowed_run.weights.configurations = ({"answer:2": PartialAnswer()},)
    snapshot = _interrupt_scoring(borrowed_run, monkeypatch, fail_start=fail_start)
    (row,) = snapshot.treatments
    first, second, skipped = row.events
    assert (
        first.answer is not None
        and first.answer.tokens == (6, 2)
        and first.answer.score is None
    )
    assert second.outcome == "failed" and second.answer is not None
    assert second.answer.tokens == (91,) and second.answer.score is None
    assert (
        second.answer.output_status == "partial"
        and second.answer.stop_reason == "decode-failed"
    )
    assert (
        skipped.outcome == "skipped" and not skipped.attempts and skipped.answer is None
    )
    assert row.status == "failed" and row.teardown_complete
    assert (
        second.error is not None
        and second.error is row.primary_error is snapshot.primary_error
    )
    assert snapshot.errors == (second.error, *snapshot.cleanup_errors)
    assert len(snapshot.cleanup_errors) == (2 if fail_start else 0)
    memory = row.teardown_cost.memory
    assert memory is not None and not memory.token_counts_exact
    assert (
        memory.attempted_input_tokens,
        memory.input_tokens,
        memory.emitted_tokens,
    ) == (10, 9, 3)
    assert row.workload_cost.token_coverage == "partial"


def test_borrowed_progress_lost_ledger_after_complete_answer(
    borrowed_run: _BorrowedRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    borrowed_run.weights.configurations = ({"answer-ledger": Fault()},)
    snapshot = _interrupt_scoring(borrowed_run, monkeypatch, methods=2)
    row, skipped = snapshot.treatments
    assert (
        row.status == "failed"
        and skipped.status == "skipped"
        and borrowed_run.progress.entered == 1
    )
    first, second = row.events
    assert first.outcome == "failed" and second.outcome == "skipped"
    assert first.answer is not None and first.answer.tokens == (6, 2)
    assert first.answer.output_status == "complete" and first.answer.score is None
    assert first.error is not None and first.error.stage == "ask.answer.accounting"
    assert snapshot.errors == (first.error, *row.cleanup_errors)
    for cost in (row.workload_cost, row.teardown_cost, row.workload_plus_teardown):
        assert cost.memory is None
        assert (
            cost.attempted_input_tokens
            is cost.input_tokens
            is cost.emitted_tokens
            is None
        )
    ledgers = [a.cost.memory for a in first.attempts if a.cost.memory is not None]
    assert max(m.input_tokens for m in ledgers) == 6
    assert len(borrowed_run.weights.scopes) == 1


@pytest.mark.parametrize("earlier_answer_failure", [False, True])
def test_borrowed_progress_method_close_occurrences(
    borrowed_run: _BorrowedRun,
    monkeypatch: pytest.MonkeyPatch,
    earlier_answer_failure: bool,
) -> None:
    repeated = Fault("close")
    faults: BaseException = repeated
    if earlier_answer_failure:
        borrowed_run.weights.configurations = ({"answer:2": PartialAnswer("answer")},)
        faults = ExceptionGroup(
            "teardown", [repeated, ExceptionGroup("inner", [Fault("other"), repeated])]
        )
    closes: list[_BoundReplay] = []

    def close(method: _BoundReplay) -> None:
        closes.append(method)
        raise faults

    monkeypatch.setattr(_BoundReplay, "close", close)
    snapshot = _interrupt_scoring(borrowed_run, monkeypatch, methods=2)
    row, skipped = snapshot.treatments
    assert (
        len(closes) == borrowed_run.progress.entered == 1
        and skipped.status == "skipped"
    )
    assert row.status == "failed" and not row.teardown_complete
    assert row.primary_error is not None and row.primary_error is snapshot.primary_error
    assert snapshot.cleanup_errors == ()
    method = row.teardown_attempts[0]
    assert method.stage == "teardown.method" and method.outcome == "failed"
    assert row.cleanup_errors == (method.error, *method.cleanup_errors)
    if earlier_answer_failure:
        assert not row.workload_complete and row.events[1].error is row.primary_error
        assert snapshot.errors == (row.primary_error, *row.cleanup_errors)
        assert [(e.kind, e.stage) for e in snapshot.errors] == [
            ("answer", "ask.answer"),
            ("close", "teardown.method"),
            ("other", "teardown.method"),
            ("close", "teardown.method"),
        ]
    else:
        assert row.workload_complete and row.primary_error is method.error
        assert snapshot.errors == row.cleanup_errors == (row.primary_error,)
    assert all("SECRET_VALUE" not in e.message for e in snapshot.errors)


def test_borrowed_progress_start_errors_before_interrupt(
    borrowed_run: _BorrowedRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = _interrupt_scoring(borrowed_run, monkeypatch, fail_start=True)
    assert snapshot.errors == snapshot.cleanup_errors
    assert snapshot.primary_error is snapshot.errors[0]


@pytest.mark.parametrize("failures", [1, 2])
def test_borrowed_progress_finish_errors_before_manifest_failure(
    borrowed_run: _BorrowedRun, monkeypatch: pytest.MonkeyPatch, failures: int
) -> None:
    evaluate, score, finish, safe_finish, encode = (
        s._evaluate,
        s._score,
        s._finish,
        s._safe_finish,
        s._encode,
    )
    evaluated: list[tuple[s._TreatmentResult, ...]] = []
    comparisons: list[str] = []
    attempts: list[bool] = []
    costs: list[s.RuntimeCost] = []
    encodings: list[s._BorrowedStudySnapshot] = []
    failure = Fault("resolved-manifest")
    window_name = "evaluation-after-all-treatment-scopes"

    def observe(
        treatments: tuple[s._TreatmentResult, ...], plan: s.StudyPlan
    ) -> tuple[tuple[s._TreatmentResult, ...], s._QuestionCounts]:
        updated, questions = evaluate(treatments, plan)
        evaluated.append(updated)
        return updated, questions

    def compare(answer: s._Answer, reference: s.ReferenceAnswer, eos: int) -> bool:
        comparisons.append(answer.query_id)
        return score(answer, reference, eos)

    def broken_finish(
        mark: s._Mark,
        window: str,
        backend: s._StateBackend | None = None,
        *,
        partial: bool = False,
    ) -> s.RuntimeCost:
        if window == window_name:
            attempts.append(partial)
            if len(attempts) <= failures:
                raise Fault(f"finish-{len(attempts)}")
        return finish(mark, window, backend, partial=partial)

    def stop(
        mark: s._Mark | None,
        window: str,
        backend: s._StateBackend | None,
        *,
        partial: bool = False,
    ) -> tuple[s.RuntimeCost, tuple[s._Error, ...]]:
        if window == window_name:
            snapshot = borrowed_run.snapshot()
            assert snapshot.evaluated and snapshot.treatments is evaluated[0]
            assert snapshot.evaluation_overhead is None and not snapshot.errors
        cost, errors = safe_finish(mark, window, backend, partial=partial)
        if window == window_name:
            costs.append(cost)
        return cost, errors

    def break_manifest(value: object) -> bytes:
        if isinstance(value, dict) and "resolved_plan" in value:
            encodings.append(borrowed_run.snapshot())
            raise failure
        return encode(value)

    monkeypatch.setattr(s, "_evaluate", observe)
    monkeypatch.setattr(s, "_score", compare)
    monkeypatch.setattr(s, "_finish", broken_finish)
    monkeypatch.setattr(s, "_safe_finish", stop)
    monkeypatch.setattr(s, "_encode", break_manifest)
    with pytest.raises(Fault) as caught:
        borrowed_run.run()
    assert caught.value is failure and not hasattr(failure, "report")
    assert len(evaluated) == len(encodings) == len(costs) == 1
    assert comparisons == ["first", "second"] and attempts == [False, True]
    assert borrowed_run.weights.scopes[0].calls["answer"] == 2
    snapshot = borrowed_run.snapshot()
    assert snapshot is encodings[0] and snapshot.treatments is evaluated[0]
    assert snapshot.evaluated and snapshot.evaluation_overhead is costs[0]
    assert costs[0].coverage == ("partial" if failures == 1 else "unmeasured")
    assert (costs[0].wall_ns is None) is (failures == 2)
    assert (
        snapshot.primary_error is snapshot.errors[0]
        and snapshot.cleanup_errors == snapshot.errors
    )
    assert [(e.kind, e.stage) for e in snapshot.errors] == [
        (f"finish-{i + 1}", window_name + ".accounting") for i in range(failures)
    ]
    assert tuple(e.answer.score for e in evaluated[0][0].events if e.answer) == (
        False,
        False,
    )
    _assert_terminal_only(borrowed_run.plan, "publication_failed")


def test_borrowed_progress_grouped_interrupt_terminal_and_close(
    borrowed_run: _BorrowedRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    from emend._artifact_store import TerminalReason

    repeated = KeyboardInterrupt()
    middle = Fault("middle")
    nested = BaseExceptionGroup("nested", [middle, repeated])
    interrupt = BaseExceptionGroup("evaluation", [repeated, nested])
    terminal_error, close_error = Fault("terminal"), Fault("close")
    calls: list[str] = []
    stores: list[ArtifactStore] = []
    close = ArtifactStore.close

    def compare(answer: s._Answer, reference: s.ReferenceAnswer, eos: int) -> bool:
        calls.append(answer.query_id)
        raise interrupt

    def fail_terminal(store: ArtifactStore, reason: TerminalReason) -> None:
        calls.append(reason.value)
        stores.append(store)
        raise terminal_error

    def fail_close(store: ArtifactStore) -> None:
        calls.append("close")
        stores.append(store)
        close(store)
        raise close_error

    monkeypatch.setattr(s, "_score", compare)
    monkeypatch.setattr(ArtifactStore, "terminal", fail_terminal)
    monkeypatch.setattr(ArtifactStore, "close", fail_close)
    with pytest.raises(BaseExceptionGroup) as caught:
        borrowed_run.run()
    original, terminal, closing = caught.value.exceptions
    assert (
        original is interrupt and terminal is terminal_error and closing is close_error
    )
    assert interrupt.exceptions == (repeated, nested) and nested.exceptions == (
        middle,
        repeated,
    )
    assert calls == ["first", "interrupted", "close"]
    assert (
        stores[0] is stores[1] and stores[0]._closed and stores[0]._stage_counter == 0
    )
    assert not hasattr(caught.value, "report")
    snapshot = borrowed_run.snapshot()
    assert (
        snapshot.errors == ()
        and not snapshot.evaluated
        and snapshot.evaluation_overhead is None
    )
    assert tuple(
        e.answer.tokens for e in snapshot.treatments[0].events if e.answer
    ) == ((6, 2), (7, 2))
    path = borrowed_run.plan.output / ".emend-terminal.json"
    assert tuple(path.parent.iterdir()) == (path,) and path.read_bytes() == b" " * 1024


def test_borrowed_progress_startup_failure_precedes_entry(
    borrowed_run: _BorrowedRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    encode = s._encode
    repeated = Fault("startup")
    calls: list[object] = []

    def fail_reference(value: object) -> bytes:
        if isinstance(value, dict) and "parent_execution_evidence_sha256" in value:
            calls.append(value)
            raise ExceptionGroup("startup", [repeated, Fault("tail"), repeated])
        return encode(value)

    monkeypatch.setattr(s, "_encode", fail_reference)
    report = borrowed_run.run(methods=2)
    snapshot = borrowed_run.snapshot()
    assert (
        len(calls) == 1
        and not borrowed_run.weights.scopes
        and borrowed_run.progress.entered == 0
    )
    assert snapshot.treatments is report.treatments and report.skipped_treatments == 2
    assert (
        snapshot.primary_error is report.primary_error
        and snapshot.cleanup_errors == report.cleanup_errors
    )
    assert snapshot.errors == (report.primary_error, *report.cleanup_errors)
    assert [(e.kind, e.stage) for e in snapshot.errors] == [
        ("startup", "startup.unexpected"),
        ("tail", "startup.unexpected"),
        ("startup", "startup.unexpected"),
    ]
    assert report.status == "failed" and report.artifacts.is_file()


@pytest.mark.parametrize("prefix", [0, 1])
def test_borrowed_progress_entered_without_result(
    borrowed_run: _BorrowedRun, monkeypatch: pytest.MonkeyPatch, prefix: int
) -> None:
    run_treatment = s._run_treatment
    entries: list[int] = []
    borrowed_run.weights.configurations = ({"answer:2": PartialAnswer("earlier")},)

    def fail_entry(
        identity: str,
        method: FullReplay,
        source: SealedSource,
        workload: Workload,
        plan: s.StudyPlan,
        weights: s._Weights,
        token_offset: int,
        check_boundary: Callable[[], None] | None,
        *,
        attestation: bytes,
    ) -> tuple[s._TreatmentResult, bool]:
        entries.append(borrowed_run.progress.entered)
        if len(entries) > prefix:
            raise BaseExceptionGroup("unexpected", [KeyboardInterrupt(), Fault("tail")])
        return run_treatment(
            identity,
            method,
            source,
            workload,
            plan,
            weights,
            token_offset,
            check_boundary,
            attestation=attestation,
        )

    monkeypatch.setattr(s, "_run_treatment", fail_entry)
    report = borrowed_run.run(methods=3)
    snapshot = borrowed_run.snapshot()
    assert snapshot.treatments is report.treatments and report.status == "failed"
    real = tuple(row for row in snapshot.treatments if row.status != "skipped")
    assert len(real) == len(borrowed_run.weights.scopes) == prefix
    assert borrowed_run.progress.entered == len(real) + 1 and entries == list(
        range(1, prefix + 2)
    )
    assert report.skipped_treatments == 3 - prefix
    assert all(row.teardown_cost.memory is None for row in snapshot.treatments[prefix:])
    assert [(e.kind, e.stage) for e in snapshot.cleanup_errors] == [
        ("interrupted", "study.unexpected"),
        ("tail", "study.unexpected"),
    ]
    if real:
        assert real[0].events[0].answer is not None and real[0].events[
            0
        ].answer.tokens == (6, 2)
        assert (
            real[0].primary_error is not None
            and real[0].primary_error.kind == "earlier"
        )
        assert snapshot.errors == (real[0].primary_error, *snapshot.cleanup_errors)
    else:
        assert snapshot.errors == snapshot.cleanup_errors
    assert snapshot.primary_error is report.primary_error is snapshot.errors[0]
    assert report.artifacts.is_file()


def test_borrowed_progress_rejects_unborrowed_or_invalid_record_before_admission(
    borrowed_run: _BorrowedRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Other(s._BorrowedStudyProgress):
        pass

    def unexpected(*args: object) -> None:
        pytest.fail("invalid progress reached admission")

    monkeypatch.setattr(s, "_admit", unexpected)
    progress = borrowed_run.progress
    assert (
        progress.claimed is False
        and progress.entered == 0
        and progress.snapshot is None
    )
    with pytest.raises(s.StudyAdmissionError):
        s._execute_study(
            source=borrowed_run.source,
            workload=borrowed_run.workload,
            plan=borrowed_run.plan,
            methods=(FullReplay(),),
            progress=progress,
        )
    assert not progress.claimed
    progress.entered = 1
    with pytest.raises(s.StudyAdmissionError):
        borrowed_run.run()
    assert progress.entered == 1 and not progress.claimed
    borrowed_run.progress = Other()
    with pytest.raises(s.StudyAdmissionError):
        borrowed_run.run()
    assert (
        not borrowed_run.progress.claimed
        and not borrowed_run.weights.scopes
        and not borrowed_run.plan.output.exists()
    )


@pytest.mark.parametrize("fault", ["attestation", "budget"])
def test_borrowed_progress_admission_consumes_claim(
    borrowed_run: _BorrowedRun, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    with monkeypatch.context() as patch:
        if fault == "attestation":
            patch.setattr(borrowed_run, "attestation", b"{")
        else:
            limits = replace(borrowed_run.plan.resources, max_total_consumed_tokens=1)
            patch.setattr(
                borrowed_run, "plan", replace(borrowed_run.plan, resources=limits)
            )
        with pytest.raises(s.StudyAdmissionError, match=fault):
            borrowed_run.run()
    rejected = borrowed_run.progress
    assert rejected.claimed and rejected.entered == 0 and rejected.snapshot is None
    with pytest.raises(s.StudyAdmissionError, match="fresh progress"):
        borrowed_run.run()
    assert not borrowed_run.plan.output.exists() and not borrowed_run.weights.scopes


def test_borrowed_progress_single_claim_and_independent_attempts(
    borrowed_run: _BorrowedRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = borrowed_run.plan
    interrupted = _interrupt_scoring(borrowed_run, monkeypatch)
    old = borrowed_run.progress
    borrowed_run.plan = replace(plan, output=plan.output.with_name("another"))
    with pytest.raises(s.StudyAdmissionError, match="fresh progress"):
        borrowed_run.run()
    assert (
        not borrowed_run.plan.output.exists()
        and old.snapshot is interrupted
        and old.entered == 1
    )
    borrowed_run.progress = s._BorrowedStudyProgress()
    borrowed_run.progress.snapshot = interrupted
    with pytest.raises(s.StudyAdmissionError, match="fresh progress"):
        borrowed_run.run()
    assert (
        not borrowed_run.plan.output.exists()
        and borrowed_run.progress.snapshot is interrupted
    )

    borrowed_run.progress = s._BorrowedStudyProgress()
    nested = replace(plan, output=plan.output.with_name("reentry"))
    checked: list[int] = []

    def reenter() -> None:
        if checked:
            return
        checked.append(borrowed_run.progress.entered)
        with monkeypatch.context() as patch:
            patch.setattr(borrowed_run, "plan", nested)
            with pytest.raises(s.StudyAdmissionError, match="fresh progress"):
                borrowed_run.run()

    report = borrowed_run.run(check_boundary=reenter)
    current = borrowed_run.snapshot()
    assert checked == [1] and report.status == "complete" and report.artifacts.is_file()
    assert current.evaluated and current.treatments is report.treatments
    assert old.snapshot is interrupted and not interrupted.evaluated
    assert current.treatments is not interrupted.treatments
    borrowed_run.plan = nested
    with pytest.raises(s.StudyAdmissionError, match="fresh progress"):
        borrowed_run.run()
    assert borrowed_run.snapshot() is current and borrowed_run.progress.entered == 1
    assert not nested.output.exists() and len(borrowed_run.weights.scopes) == 2


@pytest.mark.parametrize("fault", ["none", "evaluator", "publication", "close"])
def test_borrowed_progress_report_precedence(
    borrowed_run: _BorrowedRun, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    score, publish, close = s._score, ArtifactStore.publish_raw, ArtifactStore.close
    failure = Fault(fault)
    calls: list[str] = []

    def compare(answer: s._Answer, reference: s.ReferenceAnswer, eos: int) -> bool:
        calls.append(answer.query_id)
        if fault == "evaluator" and answer.query_id == "first":
            raise ValueError("evaluator")
        return score(answer, reference, eos)

    def raw(
        store: ArtifactStore, name: str, payload: bytes, *, stored_limit: int
    ) -> object:
        calls.append(name)
        if name == "index.json" and fault == "publication":
            raise failure
        return publish(store, name, payload, stored_limit=stored_limit)

    def close_store(store: ArtifactStore) -> None:
        calls.append("close")
        close(store)
        if fault == "close":
            raise failure

    monkeypatch.setattr(s, "_score", compare)
    monkeypatch.setattr(ArtifactStore, "publish_raw", raw)
    monkeypatch.setattr(ArtifactStore, "close", close_store)
    if fault in ("publication", "close"):
        with pytest.raises(s.StudyArtifactError) as caught:
            borrowed_run.run()
        assert caught.value.original is failure
        report = caught.value.report
        assert report.status == "failed" and report.primary_error is not None
        assert report.primary_error.kind == fault and report.cleanup_errors == (
            report.primary_error,
        )
    else:
        report = borrowed_run.run()
        assert report.status == "complete" and report.primary_error is None
    assert calls == [
        "first",
        "second",
        "manifest.json",
        "execution.json",
        "index.json",
        "close",
    ]
    assert len(borrowed_run.weights.scopes) == borrowed_run.progress.entered == 1
    assert borrowed_run.weights.scopes[0].calls["answer"] == 2
    snapshot = borrowed_run.snapshot()
    assert snapshot.evaluated and snapshot.treatments is report.treatments
    assert snapshot.evaluation_overhead is report.evaluation_overhead
    assert (
        snapshot.primary_error is None
        and snapshot.errors == snapshot.cleanup_errors == ()
    )
    assert report.startup_attempts == report.shared_teardown_attempts == ()
    assert report.artifacts == borrowed_run.plan.output / "index.json"
    first, second = report.treatments[0].events
    assert first.answer is not None and first.answer.tokens == (6, 2)
    assert second.answer is not None and second.answer.score is False
    if fault == "evaluator":
        assert first.outcome == "answered" and first.answer.score is None
        assert first.answer.unscorable_reason == "evaluator failed; aggregate invalid"
        assert (
            report.questions.unscorable == 1
            and report.questions.aggregate_reason == "evaluator failed"
        )
        assert (
            report.questions.observed_accuracy
            is report.questions.completion_adjusted_utility
            is None
        )
    else:
        assert first.answer.score is False and report.questions.unscorable == 0
    if fault == "publication":
        assert not report.artifacts.exists()
        assert (
            json.loads(
                (borrowed_run.plan.output / ".emend-terminal.json").read_bytes()
            )["reason"]
            == "publication_failed"
        )
        return
    stored = read_study_artifacts(
        report.artifacts, stored_limit=2_000_000, decoded_limit=STUDY_DECODED_LIMIT
    )
    assert stored.execution == s._encode(
        {
            "parent_execution_evidence_sha256": hashlib.sha256(
                borrowed_run.attestation
            ).hexdigest(),
            "shared_weights_lifetime": "owned by parent assay",
        }
    )
    assert set(json.loads(stored.manifest)) == {
        "resolved_plan",
        "execution_evidence_digest",
    }
    assert set(json.loads(stored.report)) == {
        "manifest",
        "artifacts",
        "complete_treatments",
        "failed_treatments",
        "skipped_treatments",
        "status",
        "treatments",
        "startup_attempts",
        "shared_teardown_attempts",
        "evaluation_overhead",
        "publication_cost",
        "questions",
        "primary_error",
        "cleanup_errors",
        "shared_weight_bytes",
        "stored_token_bytes",
        "actual_evaluation_peak_bytes",
        "evaluation_peak_reason",
        "fidelity_reason",
        "schema_version",
    }
    if fault == "close":
        assert (
            json.loads(stored.report)["status"] == "complete"
            and report.status == "failed"
        )
    else:
        assert stored.report == s._encode(report)


def test_borrowed_progress_omitted_and_standalone_ownership(
    tmp_path: Path, source: SealedSource, monkeypatch: pytest.MonkeyPatch
) -> None:
    workload = Workload((Ask(source.base, Query("first", (3,), 2)),))
    plan = plan_for(tmp_path, source, workload)
    borrowed_plan = replace(plan, output=plan.output.with_name("borrowed"))
    standalone, shared = Weights(source), Weights(source)
    loads: list[s.StudyPlan] = []
    closes: list[Weights] = []
    answers: list[s._Answer] = []
    close = Weights.close
    interrupt = KeyboardInterrupt()

    def track_close(weights: Weights) -> None:
        closes.append(weights)
        close(weights)

    def load(request: s.StudyPlan) -> Weights:
        loads.append(request)
        return standalone

    def compare(answer: s._Answer, reference: s.ReferenceAnswer, eos: int) -> bool:
        answers.append(answer)
        raise interrupt

    def no_progress() -> None:
        pytest.fail("omitted progress allocated a record")

    monkeypatch.setattr(Weights, "close", track_close)
    monkeypatch.setattr(s, "_load_weights", load)
    monkeypatch.setattr(s, "_score", compare)
    monkeypatch.setattr(s, "_BorrowedStudyProgress", no_progress)
    with pytest.raises(KeyboardInterrupt) as caught:
        s.run_study(
            source=source, workload=workload, plan=plan, methods=(FullReplay(),)
        )
    assert caught.value is interrupt and standalone.closed
    with pytest.raises(KeyboardInterrupt) as caught:
        s._run_study_with_weights(
            source=source,
            workload=workload,
            plan=borrowed_plan,
            methods=(FullReplay(),),
            weights=shared,
            attestation=s._attest(shared, plan.execution),
        )
    assert caught.value is interrupt and not shared.closed
    assert loads == [plan] and closes == [standalone]
    assert [answer.tokens for answer in answers] == [(6, 2), (6, 2)]
    for weights, attempted in ((standalone, plan), (shared, borrowed_plan)):
        assert len(weights.scopes) == 1 and weights.scopes[0].calls["answer"] == 1
        _assert_scopes_closed(weights)
        _assert_terminal_only(attempted, "interrupted")
    shared.close()
    assert closes == [standalone, shared]


def test_partial_tokens_static_depth_first_lookup() -> None:
    first = Fault()
    first.__dict__["partial_tokens"] = (-1, 1000, 2**100)
    nested = ExceptionGroup("nested", [Fault(), first])
    outer = ExceptionGroup("outer", [Fault(), nested, PartialAnswer()])
    assert s._partial_tokens(PartialAnswer()) == (91,)
    assert s._partial_tokens(outer) == (-1, 1000, 2**100)
    outer.__dict__["partial_tokens"] = (True,)
    nested.__dict__["partial_tokens"] = (7,)
    assert s._partial_tokens(outer) == (7,)


@pytest.mark.parametrize(
    ("current", "stale", "expected", "cleanup_fails"),
    [
        pytest.param((7,), (9,), (7,), False, id="valid-child"),
        pytest.param((7,), (-1,), (7,), False, id="invalid-child"),
        pytest.param((7,), (-1,), (7,), True, id="failed-cleanup"),
        pytest.param((-1,), (9,), None, False, id="invalid-outer"),
        pytest.param((7, 8, 1000), (9,), None, False, id="invalid-tail"),
        pytest.param((7, 8, 9), (9,), (7, 8), False, id="bounded"),
    ],
)
def test_partial_tokens_grouped_feedback(
    borrowed_run: _BorrowedRun,
    monkeypatch: pytest.MonkeyPatch,
    current: tuple[int, ...],
    stale: tuple[int, ...],
    expected: tuple[int, ...] | None,
    cleanup_fails: bool,
) -> None:
    interrupt = KeyboardInterrupt()
    interrupt.__dict__["partial_tokens"] = stale
    repeated = Fault("accounting")
    wrapper = Fault()
    wrapper.__cause__ = ExceptionGroup("cause", [repeated, Fault("other"), repeated])
    failure = BaseExceptionGroup("feedback", [interrupt, wrapper])
    failure.__dict__["partial_tokens"] = current
    faults: dict[str, BaseException] = {"answer": failure}
    if cleanup_fails:
        faults.update({"release": Fault("scratch"), "close-fault": Fault("close")})
    borrowed_run.weights.configurations = (faults,)
    answer = Scope.answer
    caught: list[BaseException] = []

    def feedback(scope: Scope, scratch: s._State, query: Query) -> tuple[int, ...]:
        try:
            return answer(scope, scratch, query)
        except BaseExceptionGroup:
            # One emission and a failed feedback step, independent of the metadata.
            scope.emitted += 1
            scope.attempted += 1
            scope.exact = False
            raise

    def observe(recorder: s._Recorder, error: BaseException, stage: str) -> None:
        if stage == "ask.answer":
            caught.append(error)

    monkeypatch.setattr(Scope, "answer", feedback)
    monkeypatch.setattr(s._Recorder, "_caught", observe)
    report = borrowed_run.run(methods=2)
    assert len(caught) == 1 and caught[0] is failure
    assert s._partial_tokens(failure) == current
    snapshot = borrowed_run.snapshot()
    assert snapshot.evaluated and snapshot.treatments is report.treatments
    assert borrowed_run.progress.entered == 1 and report.status == "failed"
    row, blocked = report.treatments
    assert row.status == "failed" and blocked.status == "skipped"
    assert row.teardown_complete is not cleanup_fails
    event, skipped = row.events
    assert event.outcome == "failed" and skipped.outcome == "skipped"
    assert not skipped.attempts and skipped.answer is None
    assert event.error is not None
    assert event.error is row.primary_error is report.primary_error
    assert event.error.error_type == "KeyboardInterrupt"
    assert snapshot.errors == (event.error, *row.cleanup_errors)
    occurrences = [
        ("interrupted", "ask.answer"),
        ("accounting", "ask.answer"),
        ("other", "ask.answer"),
        ("accounting", "ask.answer"),
    ]
    if cleanup_fails:
        occurrences.extend(
            [("scratch", "ask.release-scratch"), ("close", "teardown.scope")]
        )
    assert [(e.kind, e.stage) for e in snapshot.errors] == occurrences
    event_errors = row.cleanup_errors[:-1] if cleanup_fails else row.cleanup_errors
    assert event.cleanup_errors == event_errors
    assert event.answer is not None and event.answer.tokens == expected
    assert event.answer.score is None and report.questions.answered == 0
    if expected is None:
        assert event.answer.output_status == event.answer.stop_reason == "unavailable"
    else:
        assert event.answer.output_status == "partial"
        assert event.answer.stop_reason == "decode-failed"
    (scope,) = borrowed_run.weights.scopes
    assert scope.calls["answer"] == 1
    assert scope.calls["release"] == (3 if cleanup_fails else 2)
    assert event.attempts[-1].stage == "ask.release-scratch"
    memory = row.teardown_cost.memory
    assert memory is not None and memory.live_states == 0
    assert not memory.token_counts_exact
    assert (
        memory.attempted_input_tokens,
        memory.input_tokens,
        memory.emitted_tokens,
    ) == (8, 7, 1)
    assert row.workload_cost.token_coverage == "partial"
    decode = event.attempts[-2]
    assert decode.stage == "ask.answer" and decode.outcome == "failed"
    cost = decode.cost
    assert cost.attempted_input_tokens == 2 and cost.input_tokens == 1
    assert cost.emitted_tokens == 1 and cost.token_coverage == "partial"


@pytest.mark.parametrize("location", ["outer", "nested"])
def test_partial_tokens_empty_group_before_emission(
    borrowed_run: _BorrowedRun, location: str
) -> None:
    nested = BaseExceptionGroup("nested", [KeyboardInterrupt(), PartialAnswer()])
    outer = BaseExceptionGroup("outer", [nested, PartialAnswer()])
    owner = outer if location == "outer" else nested
    owner.__dict__["partial_tokens"] = ()
    borrowed_run.weights.configurations = ({"answer": outer},)
    row, blocked = borrowed_run.run(methods=2).treatments
    assert row.status == "failed" and blocked.status == "skipped"
    answer = row.events[0].answer
    assert answer is not None and answer.tokens == () and answer.score is None
    assert answer.output_status == "partial" and answer.stop_reason == "decode-failed"
    assert row.workload_cost.emitted_tokens == 0


@pytest.mark.parametrize(
    "metadata",
    [None, (-1,), (1000,), (True,), "property"],
    ids=["absent", "negative", "vocabulary-limit", "boolean", "descriptor"],
)
def test_partial_tokens_unavailable_preserves_interrupt(
    borrowed_run: _BorrowedRun, metadata: object
) -> None:
    class Interrupt(KeyboardInterrupt):
        @property
        def partial_tokens(self) -> tuple[int, ...]:
            raise AssertionError("unexpected descriptor access")

    failure = Interrupt() if metadata == "property" else KeyboardInterrupt()
    if metadata == "property":
        assert s._partial_tokens(failure) is None
    if isinstance(metadata, tuple):
        failure.__dict__["partial_tokens"] = metadata
    borrowed_run.weights.configurations = ({"answer": failure},)
    report = borrowed_run.run(methods=2)
    row, blocked = report.treatments
    assert row.status == "failed" and row.teardown_complete and not row.cleanup_errors
    assert blocked.status == "skipped" and borrowed_run.progress.entered == 1
    assert row.primary_error is not None and row.primary_error.kind == "interrupted"
    assert row.primary_error.error_type == type(failure).__name__
    assert borrowed_run.snapshot().errors == (row.primary_error,)
    answer = row.events[0].answer
    assert answer is not None and answer.tokens is None and answer.score is None
    assert answer.output_status == answer.stop_reason == "unavailable"
    assert report.questions.attempted == 1 and report.questions.skipped == 3


@pytest.mark.parametrize("fail_release", [False, True])
def test_partial_tokens_contained_failure_and_cleanup(
    borrowed_run: _BorrowedRun, fail_release: bool
) -> None:
    failure = PartialAnswer()
    failure.__dict__["partial_tokens"] = (1000,)
    faults: dict[str, BaseException] = {"answer": failure}
    if fail_release:
        faults["release"] = Fault("scratch")
    borrowed_run.weights.configurations = (faults,)
    row, second = borrowed_run.run(methods=2).treatments
    assert row.status == "failed" and row.teardown_complete
    assert row.primary_error is not None
    assert row.primary_error.error_type == "PartialAnswer"
    answer = row.events[0].answer
    assert answer is not None and answer.tokens is None and answer.score is None
    assert row.workload_cost.emitted_tokens == 1
    if fail_release:
        assert [e.stage for e in row.cleanup_errors] == ["ask.release-scratch"]
        assert second.status == "skipped" and borrowed_run.progress.entered == 1
    else:
        assert not row.cleanup_errors and second.status == "complete"
        assert borrowed_run.progress.entered == 2


@pytest.mark.parametrize("grouped", [False, True], ids=["interrupt", "group"])
@pytest.mark.parametrize(
    ("current", "expected"),
    [((7,), (7,)), ((), ()), ((-1,), None)],
    ids=["current", "empty", "invalid"],
)
def test_partial_tokens_written_under_property(
    borrowed_run: _BorrowedRun,
    monkeypatch: pytest.MonkeyPatch,
    grouped: bool,
    current: tuple[int, ...],
    expected: tuple[int, ...] | None,
) -> None:
    class Interrupt(KeyboardInterrupt):
        @property
        def partial_tokens(self) -> tuple[int, ...]:
            raise AssertionError("unexpected descriptor access")

    class Group(BaseExceptionGroup[BaseException]):
        @property
        def partial_tokens(self) -> tuple[int, ...]:
            raise AssertionError("unexpected descriptor access")

    failure: BaseException
    if grouped:
        stale = KeyboardInterrupt()
        stale.__dict__["partial_tokens"] = (91,)
        failure = Group("feedback", [stale, Fault("accounting")])
    else:
        failure = Interrupt()
    failure.__dict__["partial_tokens"] = current
    assert s._partial_tokens(failure) == current
    original = Scope.answer

    def feedback(scope: Scope, scratch: s._State, query: Query) -> tuple[int, ...]:
        try:
            return original(scope, scratch, query)
        except (Interrupt, Group):
            if current:
                scope.emitted += 1
                scope.attempted += 1
                scope.exact = False
            raise

    monkeypatch.setattr(Scope, "answer", feedback)
    borrowed_run.weights.configurations = ({"answer": failure},)
    row, blocked = borrowed_run.run(methods=2).treatments
    assert row.status == "failed" and row.teardown_complete
    assert blocked.status == "skipped" and borrowed_run.progress.entered == 1
    assert row.primary_error is not None and row.primary_error.kind == "interrupted"
    assert [e.kind for e in row.cleanup_errors] == (["accounting"] if grouped else [])
    answer = row.events[0].answer
    assert answer is not None and answer.tokens == expected and answer.score is None
    status = "partial" if expected is not None else "unavailable"
    assert answer.output_status == status
    assert row.workload_cost.emitted_tokens == len(current)


@pytest.mark.parametrize("fail_at", [5, 6], ids=["before-replay", "after-replay"])
def test_replay_synchronization_stops_borrowed_study(
    borrowed_run: _BorrowedRun, monkeypatch: pytest.MonkeyPatch, fail_at: int
) -> None:
    weights = borrowed_run.weights
    failure = OSError()
    synchronize = weights.synchronize
    boundaries: list[int] = []
    caught: list[tuple[BaseException, str]] = []
    observations: list[tuple[str, int, int]] = []

    def sync() -> None:
        synchronize()
        if weights.synchronizations == fail_at:
            raise failure

    def capture(recorder: s._Recorder, error: BaseException, stage: str) -> None:
        caught.append((error, stage))

    def observe(recorder: s._Recorder, stage: str) -> None:
        if stage.startswith("setup.replay."):
            scope = weights.scopes[0]
            observations.append((stage, weights.synchronizations, scope.ledger_calls))

    wall = iter(range(0, 10000, 10))
    cpu = iter(range(0, 10000, 3))
    monkeypatch.setattr(time, "perf_counter_ns", lambda: next(wall))
    monkeypatch.setattr(time, "process_time_ns", lambda: next(cpu))
    monkeypatch.setattr(weights, "synchronize", sync)
    monkeypatch.setattr(s._Recorder, "_caught", capture)
    monkeypatch.setattr(s._Recorder, "_observe", observe)
    report = borrowed_run.run(
        methods=2, check_boundary=lambda: boundaries.append(weights.synchronizations)
    )
    first, blocked = report.treatments
    snapshot = borrowed_run.snapshot()
    assert snapshot.evaluated and snapshot.treatments == report.treatments
    assert borrowed_run.progress.entered == 1 and not weights.closed
    assert not report.startup_attempts and not report.shared_teardown_attempts
    assert report.status == first.status == "failed" and blocked.status == "skipped"
    assert first.setup_status == "failed" and first.final_revision is None
    assert first.teardown_complete and not first.workload_complete
    assert not blocked.setup_attempts and not blocked.teardown_attempts
    assert report.questions.skipped == report.questions.scheduled == 4
    for event in first.events + blocked.events:
        assert event.outcome == "skipped" and event.skip_reason and not event.attempts

    _, _, replay = first.setup_attempts
    assert replay.stage == replay.cost.window == "setup.replay"
    assert replay.ordinal == 3 and replay.outcome == "failed"
    error = replay.error
    assert error is not None and error.stage == "setup.replay.synchronize"
    assert (error.kind, error.error_type) == ("backend", "OSError")
    assert caught == [(failure, error.stage)] and snapshot.errors == (error,)
    assert snapshot.primary_error == report.primary_error == error
    assert first.primary_error == error
    assert not (replay.cleanup_errors or first.cleanup_errors or report.cleanup_errors)
    assert report_bytes(report.artifacts) == s._encode(report)

    (scope,) = weights.scopes
    _assert_scopes_closed(weights)
    assert boundaries == [0, 2, 2, 4, 4, 6]
    assert not scope.calls["validate"] and not scope.calls["answer"]
    cost = replay.cost
    assert cost.coverage == first.workload_cost.coverage == "partial"
    assert (cost.wall_ns, cost.cpu_ns, cost.gpu_ns) == (10, 3, None)
    assert (first.workload_cost.wall_ns, first.workload_cost.cpu_ns) == (30, 9)
    assert cost.memory is not None
    if fail_at == 5:
        assert observations == [("setup.replay.after", 6, 3)]
        assert weights.synchronizations == 12 and not scope.states
        assert scope.calls["replay"] == scope.calls["release"] == 0
        assert cost.token_coverage == "unmeasured"
        assert cost.attempted_input_tokens is cost.input_tokens is None
        assert cost.emitted_tokens is None
        assert cost.memory.live_states == 0
    else:
        assert observations == [
            ("setup.replay.before", 5, 3),
            ("setup.replay.after", 6, 4),
        ]
        assert weights.synchronizations == 14 and len(scope.states) == 1
        assert scope.calls["replay"] == scope.calls["release"] == 1
        assert cost.token_coverage == "complete"
        assert cost.attempted_input_tokens == cost.input_tokens == 6
        assert cost.emitted_tokens == 0 and cost.memory.live_states == 1
    final = first.teardown_cost.memory
    assert final is not None and final.token_counts_exact
    consumed = 0 if fail_at == 5 else 6
    assert final.attempted_input_tokens == final.input_tokens == consumed
    assert first.workload_cost.input_tokens == consumed
    assert final.live_states == final.live_state_bytes == final.emitted_tokens == 0
    assert first.teardown_cost.coverage == "complete"


@pytest.mark.parametrize("fault", ["boundary", "ledger"])
def test_recoverable_before_replay_allows_next_treatment(
    borrowed_run: _BorrowedRun, fault: str
) -> None:
    weights = borrowed_run.weights
    boundaries: list[int] = []
    if fault == "ledger":
        # The scope finish and workload start precede the replay baseline.
        weights.configurations = ({"ledger:3": OSError()},)

    def boundary() -> None:
        boundaries.append(weights.synchronizations)
        if fault == "boundary" and len(boundaries) == 5:
            raise OSError()

    first, second = borrowed_run.run(methods=2, check_boundary=boundary).treatments
    error = first.primary_error
    assert error is not None and error.stage == "setup.replay.before"
    assert (error.kind, error.error_type) == ("backend", "OSError")
    assert borrowed_run.snapshot().errors == (error,)
    assert first.teardown_complete and not first.cleanup_errors
    assert first.setup_attempts[-1].error == error
    assert boundaries[4:6] == [4, 5 if fault == "boundary" else 6]
    assert second.status == "complete" and borrowed_run.progress.entered == 2
    failed, completed = weights.scopes
    assert not failed.calls["replay"] and completed.calls["replay"] == 1
    assert completed.calls["answer"] == 2


def test_failed_pre_release_sync_still_releases_before_standalone_close(
    tmp_path: Path, source: SealedSource, monkeypatch: pytest.MonkeyPatch
) -> None:
    weights = Weights(source)
    synchronize, close = weights.synchronize, weights.close
    releases: list[int] = []
    release = Scope.release
    closes: list[int] = []

    def sync() -> None:
        synchronize()
        # Three startup calls, eight setup calls, then two around method close.
        if weights.synchronizations == 14:
            raise OSError()

    def release_state(scope: Scope, state: s._State) -> None:
        releases.append(weights.synchronizations)
        release(scope, state)

    def close_weights() -> None:
        closes.append(weights.synchronizations)
        close()

    monkeypatch.setattr(weights, "synchronize", sync)
    monkeypatch.setattr(Scope, "release", release_state)
    monkeypatch.setattr(weights, "close", close_weights)
    report = run(monkeypatch, tmp_path, source, Workload(()), weights, methods=2)
    first, blocked = report.treatments
    assert first.workload_complete and not first.teardown_complete
    assert blocked.status == "skipped" and len(weights.scopes) == 1
    assert releases == [14] and closes == [20]
    assert weights.synchronizations == 21 and weights.closed
    _assert_scopes_closed(weights)
    method, disposal, scope_close, ledger = first.teardown_attempts
    assert disposal.stage == "teardown.release" and disposal.outcome == "failed"
    assert all(a.outcome == "succeeded" for a in (method, scope_close, ledger))
    error = disposal.error
    assert error is not None and error.stage == "teardown.release.synchronize"
    assert first.primary_error == report.primary_error == error
    assert first.cleanup_errors == (error,) and not disposal.cleanup_errors
    assert disposal.cost.coverage == first.teardown_cost.coverage == "partial"
    assert disposal.cost.token_coverage == "unmeasured"
    final = first.teardown_cost.memory
    assert final is not None and final.live_states == final.live_state_bytes == 0
    assert final.attempted_input_tokens == final.input_tokens == 6


def _assert_missing_baseline(cost: s.RuntimeCost) -> None:
    assert cost.wall_ns is not None and cost.cpu_ns is not None
    assert cost.memory is not None and cost.memory_reason is None
    assert cost.token_coverage == "unmeasured"
    assert cost.token_reason == "initial token counters unavailable"
    assert cost.attempted_input_tokens is cost.input_tokens is None
    assert cost.emitted_tokens is None


def test_cost_teardown_baseline_ledger_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: SealedSource
) -> None:
    # Scope finish, workload start, replay and validation pairs, then workload end.
    weights = Weights(source, ({"ledger:8": Fault("baseline")},))
    report = run(monkeypatch, tmp_path, source, _EMPTY_WORKLOAD, weights, methods=2)
    row, blocked = report.treatments
    error = row.primary_error
    assert error is not None and error == report.primary_error
    assert (error.kind, error.stage) == ("baseline", "teardown.accounting")
    assert row.cleanup_errors == (error,) and blocked.status == "skipped"
    assert row.workload_complete and not row.teardown_complete
    assert all(a.outcome == "succeeded" for a in row.teardown_attempts)
    cost = row.teardown_cost
    _assert_missing_baseline(cost)
    assert cost.coverage == "complete" and cost.reason is None
    final = cost.memory
    assert final is not None and final.token_counts_exact and final.live_states == 0
    assert final.attempted_input_tokens == final.input_tokens == 6
    assert final.emitted_tokens == 0
    total = row.workload_plus_teardown
    assert total.token_coverage == "partial" and total.input_tokens is None
    assert total.token_reason == "one component token count is incomplete"


@pytest.mark.parametrize("fault", ["pre-sync", "boundary"])
def test_cost_skipped_replay_baseline(borrowed_run: _BorrowedRun, fault: str) -> None:
    weights = borrowed_run.weights
    if fault == "pre-sync":
        weights.sync_fail_at = 5
    boundaries = 0

    def boundary() -> None:
        nonlocal boundaries
        boundaries += 1
        if fault == "boundary" and boundaries == 5:
            raise Fault("boundary")

    (row,) = borrowed_run.run(check_boundary=boundary).treatments
    replay = row.setup_attempts[-1]
    assert replay.stage == "setup.replay" and replay.outcome == "failed"
    error = replay.error
    assert error is not None and borrowed_run.snapshot().errors == (error,)
    if fault == "pre-sync":
        assert error.stage == "setup.replay.synchronize"
        assert error.kind == "synchronization" and weights.synchronizations == 12
    else:
        assert error.stage == "setup.replay.before"
        assert error.kind == "boundary" and weights.synchronizations == 11
    assert not weights.scopes[0].calls["replay"] and row.teardown_complete
    assert replay.cost.coverage == "partial"
    _assert_missing_baseline(replay.cost)


def test_cost_scope_acquired_during_setup(borrowed_run: _BorrowedRun) -> None:
    report = borrowed_run.run()
    assert report.status == "complete" and not borrowed_run.snapshot().errors
    method, scope, replay, _ = report.treatments[0].setup_attempts
    assert method.stage == "setup.method" and method.cost.memory is None
    assert method.cost.memory_reason == "no allocation scope"
    assert method.cost.token_reason == "no allocation scope"
    assert method.cost.token_coverage == "unmeasured"
    assert scope.stage == "setup.scope" and scope.outcome == "succeeded"
    assert scope.error is None and scope.cost.coverage == "complete"
    _assert_missing_baseline(scope.cost)
    cost = replay.cost
    assert cost.token_coverage == "complete" and cost.token_reason is None
    assert cost.attempted_input_tokens == cost.input_tokens == 6
    assert cost.emitted_tokens == 0


def test_cost_inexact_token_counters(borrowed_run: _BorrowedRun) -> None:
    borrowed_run.weights.configurations = ({"answer": PartialAnswer()},)
    (row,) = borrowed_run.run().treatments
    reason = "backend completion is unknown; counters are lower bounds"
    for cost in (row.workload_cost, row.teardown_cost):
        assert cost.memory is not None and not cost.memory.token_counts_exact
        assert cost.token_coverage == "partial"
        assert cost.token_reason == reason
    assert row.workload_cost.attempted_input_tokens == 8
    assert row.workload_cost.input_tokens == 7 and row.workload_cost.emitted_tokens == 1
    assert row.teardown_cost.input_tokens == row.teardown_cost.emitted_tokens == 0


def test_cost_failed_final_ledger(borrowed_run: _BorrowedRun) -> None:
    borrowed_run.weights.configurations = ({"answer-ledger": Fault()},)
    (row,) = borrowed_run.run().treatments
    attempt = row.events[0].attempts[-2]
    assert attempt.error is not None and attempt.error.stage == "ask.answer.accounting"
    cost = attempt.cost
    assert cost.memory is None and cost.coverage == "partial"
    assert cost.memory_reason == "measurement failed; live allocation safety is unknown"
    assert cost.token_coverage == "unmeasured"
    assert cost.token_reason == "no allocation scope"


@pytest.mark.parametrize("failure", ["start", "finish"])
def test_cost_clock_failure(
    source: SealedSource, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    def broken_clock() -> int:
        raise Fault("clock")

    weights = Weights(source)
    scope = weights.scope()
    mark = s._begin(scope) if failure == "finish" else None
    monkeypatch.setattr(time, "perf_counter_ns", broken_clock)
    if mark is None:
        mark, errors = s._safe_begin(scope, "workload")
        assert mark is None and len(errors) == 1
    cost, errors = s._safe_finish(mark, "workload", scope)
    assert len(errors) == (0 if failure == "start" else 2)
    assert cost.coverage == "unmeasured"
    assert cost.reason == f"measurement {failure} failed"
    assert cost.wall_ns is cost.cpu_ns is None
    assert cost.memory is None
    assert cost.token_coverage == "unmeasured"
    assert cost.token_reason == "no allocation scope"
    scope.close()
    weights.close()


_EVENT_BOUNDARIES = [
    pytest.param("events.append(row)", id="before-append"),
    pytest.param("if row.error is not None:", id="after-append"),
    pytest.param("primary = row.error", id="before-primary"),
    pytest.param("cleanup = row.cleanup_errors", id="before-cleanup"),
    pytest.param("break", id="after-promotion"),
]


def _interrupt_event(
    child: _BorrowedRun,
    monkeypatch: pytest.MonkeyPatch,
    statement: str,
    *,
    methods: int = 1,
) -> s.StudyReport:
    from inspect import getsourcelines
    from types import FrameType

    lines, start = getsourcelines(s._run_treatment)
    target = start + [line.strip() for line in lines].index(statement)
    interrupt = KeyboardInterrupt()
    received: list[s._EventResult] = []
    caught: list[BaseException] = []

    def capture(recorder: s._Recorder, error: BaseException, stage: str) -> None:
        if stage == "treatment":
            caught.append(error)

    class Trace:
        def __call__(self, frame: FrameType, event: str, arg: object) -> Trace | None:
            if frame.f_code is not s._run_treatment.__code__:
                return None
            if event == "line" and frame.f_lineno == target and not received:
                row = frame.f_locals["row"]
                if isinstance(row, s._EventResult) and row.index == 1:
                    received.append(row)
                    raise interrupt
            return self

    monkeypatch.setattr(s._Recorder, "_caught", capture)
    previous = sys.gettrace()
    try:
        sys.settrace(Trace())
        report = child.run(methods=methods)
    finally:
        sys.settrace(previous)
    assert caught == [interrupt]
    (original,) = received
    treatment = report.treatments[0]
    first, second, skipped = treatment.events
    assert (first.index, second.index, skipped.index) == (0, 1, 2)
    answer = original.answer
    if answer is not None and answer.output_status == "complete":
        answer = replace(answer, score=False, unscorable_reason=None)
    assert second == replace(original, answer=answer)
    assert skipped.outcome == "skipped" and not skipped.attempts
    assert skipped.answer is None and not skipped.adopted
    assert skipped.accepted_before == skipped.accepted_after == treatment.final_revision
    assert treatment.status == "failed" and not treatment.workload_complete
    assert treatment.workload_cost.coverage == "partial"
    assert child.progress.entered == len(child.weights.scopes) == 1
    snapshot = child.snapshot()
    assert snapshot.evaluated and snapshot.treatments is report.treatments
    assert snapshot.primary_error is report.primary_error is treatment.primary_error
    assert snapshot.cleanup_errors == report.cleanup_errors == ()
    assert snapshot.errors == (treatment.primary_error, *treatment.cleanup_errors)
    if original.error is None:
        assert skipped.skip_reason == "blocked by treatment failure"
        assert snapshot.errors == s._errors(interrupt, "treatment")
    else:
        assert skipped.skip_reason == "blocked by event 1"
        assert treatment.primary_error is original.error
        assert treatment.cleanup_errors[: len(original.cleanup_errors) + 1] == (
            *original.cleanup_errors,
            *s._errors(interrupt, "treatment"),
        )
    return report


@pytest.mark.parametrize("statement", _EVENT_BOUNDARIES)
def test_received_partial_ask(
    borrowed_run: _BorrowedRun, monkeypatch: pytest.MonkeyPatch, statement: str
) -> None:
    child = borrowed_run
    child.workload = Workload((*child.workload.events, child.workload.events[0]))
    child.weights.configurations = ({"answer:2": PartialAnswer()},)
    report = _interrupt_event(child, monkeypatch, statement)
    (treatment,) = report.treatments
    first, second, _ = treatment.events
    assert first.answer is not None and first.answer.tokens == (6, 2)
    assert first.answer.score is False and first.outcome == "answered"
    assert second.answer is not None and second.answer.tokens == (91,)
    assert second.answer.output_status == "partial" and second.answer.score is None
    assert second.outcome == "failed" and second.error is not None
    assert second.error.error_type == "PartialAnswer" and not second.cleanup_errors
    assert len(treatment.cleanup_errors) == 1 and treatment.teardown_complete
    assert treatment.final_revision == child.source.base.id
    assert [a.ordinal for a in first.attempts] == list(range(5, 10))
    assert [a.ordinal for a in second.attempts] == list(range(10, 15))
    assert second.attempts[-2].error is second.error
    release = second.attempts[-1]
    assert release.stage == "ask.release-scratch" and release.outcome == "succeeded"
    assert treatment.teardown_attempts[0].ordinal == 15
    cost = treatment.workload_cost
    assert cost.token_coverage == "partial"
    assert (
        cost.attempted_input_tokens,
        cost.input_tokens,
        cost.emitted_tokens,
    ) == (10, 9, 3)
    assert report.questions == s._QuestionCounts(3, 2, 1, 1, 1, 0, 0, 0.0, 0.0, None)


@pytest.mark.parametrize("statement", _EVENT_BOUNDARIES[:2])
def test_received_successful_ask(
    borrowed_run: _BorrowedRun, monkeypatch: pytest.MonkeyPatch, statement: str
) -> None:
    child = borrowed_run
    child.workload = Workload((*child.workload.events, child.workload.events[0]))
    report = _interrupt_event(child, monkeypatch, statement, methods=2)
    treatment, blocked = report.treatments
    assert blocked.status == "skipped" and treatment.teardown_complete
    assert treatment.primary_error is not None and not treatment.cleanup_errors
    first, second, _ = treatment.events
    assert first.outcome == second.outcome == "answered" and second.error is None
    assert second.answer is not None and second.answer.tokens == (7, 2)
    assert second.answer.score is False and child.weights.scopes[0].calls["answer"] == 2
    assert report.questions == s._QuestionCounts(6, 2, 2, 0, 4, 0, 0, 0.0, 0.0, None)


@pytest.mark.parametrize("statement", _EVENT_BOUNDARIES)
def test_received_adopted_delete(
    borrowed_run: _BorrowedRun,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    statement: str,
) -> None:
    child = borrowed_run
    a, c = edits(child.source)
    target = c.request.target
    child.workload = Workload((a, c, Ask(target, Query("q", (3,), 2))))
    child.plan = plan_for(tmp_path, child.source, child.workload)
    child.weights.configurations = ({"release:1": Fault("superseded")},)
    report = _interrupt_event(child, monkeypatch, statement, methods=2)
    treatment, blocked = report.treatments
    assert blocked.status == "skipped" and treatment.teardown_complete
    first, second, _ = treatment.events
    assert first.outcome == "accepted" and second.outcome == "failed"
    assert second.adopted and second.accepted_before == a.request.target.id
    assert second.accepted_after == treatment.final_revision == target.id
    assert [a.ordinal for a in second.attempts] == list(range(11, 18))
    assert second.error is not None and second.error is second.attempts[-1].error
    assert second.error.stage == "delete.release-superseded"
    assert len(treatment.cleanup_errors) == 1 and not second.cleanup_errors
    assert treatment.teardown_attempts[0].ordinal == 18
    assert child.weights.scopes[0].calls["release"] == 4
    cost = treatment.workload_cost
    assert cost.attempted_input_tokens == cost.input_tokens == 12


@pytest.mark.parametrize("statement", _EVENT_BOUNDARIES[3:])
def test_received_ask_cleanup_order(
    borrowed_run: _BorrowedRun, monkeypatch: pytest.MonkeyPatch, statement: str
) -> None:
    child = borrowed_run
    child.workload = Workload((*child.workload.events, child.workload.events[0]))
    repeated = Fault("repeat")
    scratch = ExceptionGroup("release", [Fault("scratch"), repeated, repeated])
    faults: dict[str, BaseException] = {
        "release:2": scratch,
        "close-fault": Fault("close"),
    }
    child.weights.configurations = (faults,)
    begin, finish = s._safe_begin, s._finish

    def fail_start(
        backend: s._StateBackend | None, stage: str
    ) -> tuple[s._Mark | None, tuple[s._Error, ...]]:
        if stage == "teardown":
            child.weights.scopes[0].faults["ledger"] = Fault("start")
        return begin(backend, stage)

    def fail_finish(
        mark: s._Mark,
        window: str,
        backend: s._StateBackend | None = None,
        *,
        partial: bool = False,
    ) -> s.RuntimeCost:
        if window in ("workload", "teardown") and backend is not None:
            raise Fault(window)
        return finish(mark, window, backend, partial=partial)

    monkeypatch.setattr(s, "_safe_begin", fail_start)
    monkeypatch.setattr(s, "_finish", fail_finish)
    report = _interrupt_event(child, monkeypatch, statement)
    (treatment,) = report.treatments
    second = treatment.events[1]
    assert second.outcome == "failed" and not treatment.teardown_complete
    assert second.answer is not None and second.answer.tokens == (7, 2)
    assert second.answer.output_status == "complete" and second.answer.score is False
    assert report.questions == s._QuestionCounts(3, 2, 2, 1, 1, 0, 0, 0.0, 0.0, None)
    assert len(second.cleanup_errors) == 2
    assert [(e.kind, e.stage) for e in child.snapshot().errors] == [
        ("scratch", "ask.release-scratch"),
        ("repeat", "ask.release-scratch"),
        ("repeat", "ask.release-scratch"),
        ("interrupted", "treatment"),
        ("workload", "workload.accounting"),
        ("start", "teardown.accounting"),
        ("close", "teardown.scope"),
        ("teardown", "teardown.accounting"),
    ]


@pytest.mark.parametrize("failure", ["setup", "first", "later", "discarded"])
def test_no_event_receipt(
    source: SealedSource, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    from emend import DeletionRequest

    a, c = edits(source)
    workload = Workload((a, c, Ask(c.request.target, Query("q", (3,), 2))))
    weights = Weights(source)
    delete = s._TreatmentRuntime.delete
    interrupt = KeyboardInterrupt()
    if failure == "setup":
        weights.configurations = ({"replay:1": Fault("setup")},)

    def stop(
        runtime: s._TreatmentRuntime, request: DeletionRequest, index: int = 0
    ) -> s._EventResult:
        if index == 0 and failure != "first":
            return delete(runtime, request, index)
        if failure == "discarded":
            delete(runtime, request, index)
        raise interrupt

    monkeypatch.setattr(s._TreatmentRuntime, "delete", stop)
    report = run(monkeypatch, tmp_path, source, workload, weights)
    (treatment,) = report.treatments
    assert weights.closed and treatment.teardown_complete
    assert not treatment.workload_complete and not treatment.cleanup_errors
    _assert_scopes_closed(weights)
    assert treatment.primary_error is report.primary_error
    assert treatment.primary_error is not None
    first, second, last = treatment.events
    skipped = treatment.events
    if failure == "setup":
        assert treatment.primary_error.stage == "setup.replay"
        assert treatment.final_revision is None and treatment.setup_status == "failed"
        reason = "blocked by setup failure"
    else:
        assert treatment.primary_error == s._errors(interrupt, "treatment")[0]
        reason = "blocked by treatment failure"
        if failure == "first":
            assert treatment.final_revision == source.base.id
        else:
            assert first.outcome == "accepted" and first.adopted
            assert first.accepted_after == a.request.target.id
            expected = c if failure == "discarded" else a
            assert treatment.final_revision == expected.request.target.id
            skipped = (second, last)
    for event in skipped:
        assert event.outcome == "skipped" and event.skip_reason == reason
        assert event.accepted_before == event.accepted_after == treatment.final_revision
        assert not event.adopted and not event.attempts and event.answer is None
