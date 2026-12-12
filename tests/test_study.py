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
