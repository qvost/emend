"""CPU fixture and control-flow checks, with no model-quality evidence."""

from __future__ import annotations

import copy
import hashlib
import importlib.abc
import json
import re
import runpy
import subprocess
import sys
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from emend import _artifact_codec as codec
from emend import assay as a
from emend import study as s
from emend._replay_origin import ReplayOrigin, token_digest
from emend._study_artifacts import (
    STUDY_DECODED_LIMIT,
    STUDY_INDEX_SCHEMA,
    read_study_artifacts,
)
from emend.context import (
    Ask,
    Delete,
    Digest,
    Query,
    RecordId,
    RevisionId,
    TokenizationPin,
)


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


class ToyTokenizer:
    def encode(self, text: str) -> tuple[int, ...]:
        if text == "ac":
            return (400,)
        return tuple(ord(char) + 3 for char in text)

    def decode(self, tokens: tuple[int, ...]) -> str:
        return "".join(
            chr(token - 3) if token >= 3 else f"<special{token}>" for token in tokens
        )


def execution_pin() -> s.ExecutionPin:
    return s.ExecutionPin(
        s._MODEL,
        s._WEIGHTS,
        s._SOURCE,
        Digest("c" * 64),
        TokenizationPin(
            Digest("a" * 64),
            s._digest(a.TOKENIZER_OPTIONS),
            "piecewise-record-blocks-v1",
            1,
        ),
        s._digest(s._environment()),
        s._digest("scalar-test-only"),
        2,
        512,
    )


@pytest.fixture(scope="module")
def contexts() -> tuple[a.PreparedContext, ...]:
    return tuple(
        a.prepare_context(fixture, ToyTokenizer(), execution_pin())
        for fixture in a.generate_fixtures(17)
    )


def perfect_rows(
    contexts: tuple[a.PreparedContext, ...],
) -> tuple[a.QuestionResult, ...]:
    rows = []
    for context in contexts:
        refs = {(r.revision, r.query_id): r for r in context.references}
        for schedule in a.build_schedules(context):
            for i, event in enumerate(schedule.workload.events):
                if isinstance(event, Ask):
                    reference = refs[event.revision.id, event.query.id]
                    score = a.score_answer(
                        raw_ids=reference.tokens + (2,),
                        reference=reference,
                        tokenizer=ToyTokenizer(),
                        eos_id=2,
                    )
                    rows.append(
                        a.QuestionResult(
                            context.fixture.id,
                            context.fixture.group,
                            context.fixture.split,
                            schedule.name,
                            i,
                            event.revision.id,
                            event.query.id,
                            "answered",
                            score,
                        )
                    )
    return tuple(rows)


def prerequisite_values(pin: s.ExecutionPin) -> dict[str, object]:
    """Small receipts exercise admission structure, without model evidence."""
    source = [{"source": "test.weight", "bytes": 4, "sha256": "d" * 64}]
    destination = [{"name": "test.weight", "sha256": "d" * 64}]
    inventory_digest = hashlib.sha256(
        json.dumps(destination, sort_keys=True).encode()
    ).hexdigest()
    code = {"test_only": "scalar converter"}
    conversion = {
        "checkpoint_sha256": "e" * 64,
        "destination_inventory_sha256": inventory_digest,
        "embedding_head_equal_and_tied": True,
        "conversion_policy": "scalar-test-only",
        "reference_files": {"test.py": "f" * 64},
    }
    provenance = {
        "model_id": pin.model_id,
        "model_revision": pin.weight_revision,
        "fla_revision": pin.source_revision,
        "config_sha256": pin.configuration,
        "tokenizer_sha256": pin.tokenization.artifact,
        "checkpoint_sha256": "e" * 64,
        "source_inventory": source,
        "destination_inventory": destination,
        "destination_inventory_sha256": inventory_digest,
        "conversion_policy": "scalar-test-only",
        "converter_sha256": s._digest(code),
        "embedding_head_equal_and_tied": True,
        "all_parameters_frozen": True,
        "eval": True,
        "unexplained_missing_keys": [],
        "unexplained_unexpected_keys": [],
        "vocabulary_size": pin.vocabulary_size,
        "numerical_policy": "scalar-test-only",
    }
    field = {"max_abs": 0, "relative_rms": 0, "reference_max_abs": 1, "finite": True}
    persistent = [
        {**field, "layer": layer, "field": name}
        for layer in range(24)
        for name in (
            "recurrent_state",
            "conv_state[0]",
            "conv_state[1]",
            "conv_state[2]",
        )
    ]
    comparison = {"bounded_error_gate": "passed", "fields": persistent, "logits": field}
    ledger = {
        "live_states": 0,
        "live_state_bytes": 0,
        "live_readout_bytes": 0,
        "token_counts_exact": True,
        "attempted_input_tokens": 1,
        "input_tokens": 1,
    }
    lengths = (1, 3, 4, 5, 63, 64, 65)
    cases = [
        {
            "length": length,
            "token_ids": [10] * length,
            "restored_continuation_exact": True,
            "fixed_step_repeat_exact": True,
            "independent_mutated_fields": 96,
            "whole_vs_token_step": comparison,
        }
        for length in lengths
    ]
    calibration = {
        "status": "passed",
        "errors": 0,
        "provenance": provenance,
        "fixed_reference_thresholds": {"test_only": "exact"},
        "reference_files": conversion["reference_files"],
        "mlp_reference": [
            {**field, "layer": layer, "length": length, "dtype": dtype}
            for layer in range(24)
            for length in (1, 65)
            for dtype in ("torch.float32", "torch.bfloat16")
        ],
        "layer_reference": [
            {**field, "layer": 0, "length": length, "D_perturbation_exact": True}
            for length in (1, 65)
        ],
        "teardown_scope_ledger": ledger,
        "continuation": cases,
    }
    frozen = {
        "canonical": "fixed-token-step-v1",
        "calibration_sha256": s._digest(calibration),
    }
    holdout = {
        **calibration,
        "continuation_policy": frozen,
        "continuation": [
            {
                **case,
                "split": split,
                "canonical_policy": "fixed-token-step-v1",
                "token_ids": [10 if split == "calibration-recheck" else 11] * length,
                "canonical_vs_explicit_token_step_exact": True,
                "parent_and_other_branch_unchanged": True,
                "two_branch_storage_proof": {
                    "pairwise_disjoint": True,
                    "fresh_cache_layer_and_state_dicts": True,
                    "unique_storage_count": 288,
                    "persistent_fields_per_state": 96,
                },
                "whole_vs_token_step": comparison,
                "segmented": []
                if case["length"] == 1
                else [{"canonical_exact": True, "vs_token_step": comparison}],
            }
            for split in ("calibration-recheck", "heldout")
            for case, length in zip(cases, lengths, strict=True)
        ],
    }
    attestation = {
        "backend_provenance": provenance,
        "environment_digest": pin.resolved_environment,
        "numerical_policy_digest": pin.numerical_policy,
    }
    manifest = {"execution_evidence_digest": s._digest(attestation)}
    treatment = {
        "status": "complete",
        "teardown_complete": True,
        "primary_error": None,
        "cleanup_errors": [],
        "teardown_cost": {"memory": ledger},
    }
    report = {
        "status": "complete",
        "primary_error": None,
        "cleanup_errors": [],
        "manifest": s._digest(manifest),
        "treatments": [treatment, treatment],
        "questions": {"scheduled": 16, "answered": 16},
    }
    reports = {
        "execution.json": attestation,
        "manifest.json": manifest,
        "report.json": report,
    }
    fixture = {"backend_evidence": {"sha256": s._digest(holdout)}}
    return {
        "checkpoint-inventory": {
            "model_id": pin.model_id,
            "model_revision": pin.weight_revision,
            "checkpoint_sha256": "e" * 64,
            "source_inventory": source,
            "source_tensor_count": 1,
            "source_payload_bytes": 4,
        },
        "tensor-inventory": {
            "destination_inventory": destination,
            "destination_inventory_sha256": inventory_digest,
        },
        "conversion-policy": conversion,
        "conversion-code": code,
        "numeric-tolerances": {
            "source_reference_bounds": {"test_only": "exact"},
            "continuation": frozen,
        },
        "backend-calibration": calibration,
        "backend-holdout": holdout,
        "study-preflight": {
            "status": "passed",
            "fixture": fixture,
            "study_reports": reports,
            "study_index": {
                "files": [
                    {
                        "path": name,
                        "bytes": len(s._encode(value)),
                        "sha256": s._digest(value),
                    }
                    for name, value in reports.items()
                ]
            },
            "smoke": {
                "status": "passed",
                "fixture_sha256": s._digest(fixture),
                "checks": dict.fromkeys(
                    (
                        "closed_storage",
                        "complete",
                        "no_op",
                        "questions",
                        "repeat_outputs",
                    ),
                    True,
                ),
            },
        },
    }


def write_evidence(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "evidence"
    root.mkdir()
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    values: dict[str, object] = {
        role: {"test_only": True} for role in a.REQUIRED_EVIDENCE_ROLES
    }
    values.update(
        {
            "configuration": {"model_type": "test-only"},
            "tokenizer": {"test_only": True},
            "tokenizer-options": a.TOKENIZER_OPTIONS,
            "environment": s._environment(),
            "numerical-policy": "scalar-test-only",
            "numeric-tolerances": {"test_only": "exact integers"},
            "backend-calibration": {"status": "passed"},
            "backend-holdout": {"status": "passed"},
            "study-preflight": {"status": "passed"},
            "resource-observations": {
                "host_peak_bytes": 1000,
                "device_peak_bytes": 2000,
            },
        }
    )
    pin = replace(
        execution_pin(),
        configuration=s._digest(values["configuration"]),
        tokenization=replace(
            execution_pin().tokenization, artifact=s._digest(values["tokenizer"])
        ),
    )
    values.update(prerequisite_values(pin))
    tok = ToyTokenizer()
    values["tokenizer-witness"] = {
        "tokenizer_sha256": pin.tokenization.artifact,
        "options_sha256": pin.tokenization.options,
        "blocks": ["a", "b", "c"],
        "block_ids": [tok.encode("a"), tok.encode("b"), tok.encode("c")],
        "deleted_indices": [1],
        "retained_ids": tok.encode("a") + tok.encode("c"),
        "flattened_ids": [400],
    }
    entries = []
    for role, value in values.items():
        data = s._encode(value)
        path = root / f"{role}.json"
        path.write_bytes(data)
        entries.append(
            a.Artifact(
                path.name, len(data), Digest(hashlib.sha256(data).hexdigest()), role
            )
        )
    (snapshot / "config.json").write_bytes(s._encode(values["configuration"]))
    (snapshot / "tokenizer.json").write_bytes(s._encode(values["tokenizer"]))
    (root / "index.json").write_bytes(
        s._encode(
            {
                "schema_version": a.EVIDENCE_SCHEMA,
                "execution": pin,
                "artifacts": entries,
                "resources": s.ResourceLimits(
                    1 << 40, 2 << 30, a.ARTIFACT_CAP, 1_024_000
                ),
                "admission": a.AdmissionObservations(4 << 30, 7 << 30, 8 << 30),
            }
        )
    )
    return root / "index.json", snapshot


@dataclass
class ScalarState:
    scope: ScalarScope
    tokens: tuple[int, ...]
    cursor: int
    mutable: list[int]
    released: bool = False
    scratch: bool = False
    origin: ReplayOrigin | None = None
    replay_tokens_sha256: str | None = None
    validated: bool = False

    def clear_origin(self) -> None:
        self.origin = None
        self.replay_tokens_sha256 = None
        self.validated = False


class ScalarFault(Exception):
    def __init__(self, kind: str = "backend") -> None:
        self.kind = kind
        super().__init__("SECRET must not be serialized")


class ScalarScope:
    def __init__(self, weights: ScalarWeights) -> None:
        self.weights = weights
        self.states: list[ScalarState] = []
        self.closed = False
        self.inputs = self.attempted = self.emitted = self.peak = 0
        self.answer_returned = False

    def allocate(self, tokens: tuple[int, ...]) -> ScalarState:
        state = ScalarState(self, tokens, len(tokens), [0])
        self.states.append(state)
        self.peak = max(self.peak, sum(not s.released for s in self.states) * 10)
        return state

    def replay(self, tokens: Sequence[int]) -> ScalarState:
        self.attempted += len(tokens)
        self.inputs += len(tokens)
        state = self.allocate(tuple(tokens))
        state.replay_tokens_sha256 = token_digest(state.tokens)
        return state

    def check(self, state: s._State) -> ScalarState:
        if (
            not isinstance(state, ScalarState)
            or state.scope is not self
            or state.released
            or self.closed
            or not any(state is owned for owned in self.states)
        ):
            raise ScalarFault("ownership")
        return state

    def validate(self, state: s._State, *, retained_tokens: int) -> None:
        state = self.check(state)
        state.validated = False
        try:
            if (
                type(retained_tokens) is not int
                or retained_tokens <= 0
                or type(state.cursor) is not int
                or state.cursor != retained_tokens
                or len(state.tokens) != retained_tokens
            ):
                raise ScalarFault("incompatible")
        except BaseException:
            state.clear_origin()
            raise
        state.validated = True

    def bind_origin(
        self, state: s._State, *, tokens: tuple[int, ...], origin: ReplayOrigin
    ) -> None:
        state = self.check(state)
        replay_digest = state.replay_tokens_sha256
        state.replay_tokens_sha256 = None
        if (
            replay_digest is None
            or not state.validated
            or state.scratch
            or state.origin is not None
            or type(origin) is not ReplayOrigin
            or tokens != state.tokens
            or len(tokens) != state.cursor
            or type(state.cursor) is not int
            or state.cursor != origin.cursor
            or token_digest(tokens) != origin.tokens_sha256
            or replay_digest != origin.tokens_sha256
        ):
            raise ScalarFault("incompatible")
        state.origin = origin

    def validate_origin(self, state: s._State, *, expected: ReplayOrigin) -> None:
        state = self.check(state)
        if (
            type(expected) is not ReplayOrigin
            or state.scratch
            or state.origin != expected
            or type(state.cursor) is not int
            or state.cursor != expected.cursor
            or token_digest(state.tokens) != expected.tokens_sha256
        ):
            raise ScalarFault("incompatible")

    def fork(self, state: s._State) -> ScalarState:
        state = self.check(state)
        assert state.mutable == [0]
        branch = self.allocate(state.tokens)
        branch.scratch = True
        return branch

    def answer(self, scratch: s._State, query: Query) -> tuple[int, ...]:
        state = self.check(scratch)
        if not state.scratch:
            raise ScalarFault("ownership")
        state.clear_origin()
        state.mutable[0] += 1
        self.inputs += len(query.tokens)
        self.attempted += len(query.tokens)
        if self.weights.answer_fault is not None:
            raise self.weights.answer_fault
        tok = ToyTokenizer()
        fields = dict(
            re.findall(
                r"(?:^|\n)(?:[0-9a-f]{24}: )?([a-z]+) = ([a-z]+)",
                tok.decode(state.tokens[1:]),
            )
        )
        text = tok.decode(query.tokens)
        match = re.search(r"(?:value of |Latest )([a-z]+)", text)
        assert match is not None
        value = "wrong" if self.weights.wrong else fields[match[1]]
        output = tok.encode(value) + (2,)
        self.inputs += len(output) - 1
        self.attempted += len(output) - 1
        self.emitted += len(output)
        self.answer_returned = True
        return output

    def release(self, state: s._State) -> None:
        if not isinstance(state, ScalarState) or state.scope is not self:
            raise ScalarFault("ownership")
        state.clear_origin()
        state.released = True

    def close(self) -> None:
        for state in self.states:
            self.release(state)
        self.closed = True

    def ledger(self) -> s._Memory:
        live = sum(not state.released for state in self.states)
        if self.weights.ledger_fault and self.answer_returned:
            raise ScalarFault("device")
        return s._Memory(
            live,
            live * 10,
            0,
            self.peak,
            1000,
            1000 + live * 10,
            2000,
            9999999999
            if self.weights.resource_fault and self.answer_returned
            else 2000,
            2000,
            self.inputs,
            self.emitted,
            self.attempted,
            True,
            None,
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


class ScalarWeights:
    def __init__(self, execution: s.ExecutionPin) -> None:
        self.execution = execution
        self.frozen_eval = True
        self.eos_id = 2
        self.scopes: list[ScalarScope] = []
        self.closes = 0
        self.wrong = False
        self.answer_fault: BaseException | None = None
        self.close_fault: BaseException | None = None
        self.resource_fault = False
        self.ledger_fault = False
        self.provenance: dict[str, object] = {
            "model_id": s._MODEL,
            "model_revision": s._WEIGHTS,
            "fla_revision": s._SOURCE,
            "config_sha256": execution.configuration,
            "tokenizer_sha256": execution.tokenization.artifact,
            "vocabulary_size": execution.vocabulary_size,
            "numerical_policy": "scalar-test-only",
        }

    def scope(self) -> ScalarScope:
        assert self.closes == 0
        assert all(
            scope.closed and scope.ledger().live_states == 0 for scope in self.scopes
        )
        scope = ScalarScope(self)
        self.scopes.append(scope)
        return scope

    def synchronize(self) -> None:
        pass

    def close(self) -> None:
        self.closes += 1
        assert all(scope.closed for scope in self.scopes)
        if self.close_fault is not None:
            raise self.close_fault


def prepared_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, ScalarWeights, list[Path]]:
    index, snapshot = write_evidence(tmp_path)
    monkeypatch.setattr(a, "_load_tokenizer", lambda evidence: ToyTokenizer())
    manifest = a.prepare_assay(
        snapshot=snapshot, evidence=index, output=tmp_path / "prepared", seed=17
    )
    weights = ScalarWeights(a.read_execution_evidence(index).execution)
    weights.provenance.update(
        json.loads((index.parent / "backend-holdout.json").read_bytes())["provenance"]
    )
    loads: list[Path] = []

    def load(path: Path) -> ScalarWeights:
        loads.append(path)
        return weights

    monkeypatch.setattr(a, "_load_weights", load)
    monkeypatch.setattr(
        a, "_observe_admission", lambda: a.read_execution_evidence(index).admission
    )
    monkeypatch.setattr(a, "_start_device_window", lambda: None)
    monkeypatch.setattr(
        a,
        "_observe_device",
        lambda window: a._DeviceObservation(window, 1000, 2000, 2000, 2000),
    )
    return manifest, weights, loads


def test_lifetime_all_224_scopes_and_persisted_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, weights, loads = prepared_run(tmp_path, monkeypatch)
    real_scope = weights.scope

    def scope() -> ScalarScope:
        if len(weights.scopes) >= 56:
            decision = json.loads(
                (tmp_path / "run" / "calibration-decision.json").read_bytes()
            )
            assert decision["decision"]["decision"] == "continue"
        return real_scope()

    monkeypatch.setattr(weights, "scope", scope)
    report = a.run_assay(manifest=manifest, output=tmp_path / "run")
    assert report.status == "passed"
    assert len(loads) == weights.closes == 1
    assert len(weights.scopes) == 224
    assert all(
        scope.closed and scope.ledger().live_states == 0 for scope in weights.scopes
    )
    assert len(report.schedules) == 224 and len(report.questions) == 640
    assert sum(len(row.treatment.events) for row in report.schedules) == 928
    assert report.calibration is not None and report.calibration.canonical.correct == 64
    assert report.evaluation is not None and report.evaluation.canonical.correct == 192
    assert a.inspect_report(report.artifacts)["status"] == "passed"
    report_path = report.artifacts.parent / "report.json"
    payload = json.loads(report_path.read_bytes())
    for status in ("negative", "unsupported"):
        payload["status"] = status
        report_path.write_bytes(s._encode(payload))
        rehash_index(report.artifacts)
        with pytest.raises(a.AssayAdmissionError, match="status"):
            a.inspect_report(report.artifacts)


@pytest.mark.parametrize("change", ["unstamped", "tokens", "cursor"])
def test_canonical_origin_assay_guard_rejects_drift_before_fork_and_cleans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    manifest, weights, _ = prepared_run(tmp_path, monkeypatch)
    original = ScalarScope.bind_origin
    forks: list[ScalarState] = []

    def bind(
        scope: ScalarScope,
        state: s._State,
        *,
        tokens: tuple[int, ...],
        origin: ReplayOrigin,
    ) -> None:
        original(scope, state, tokens=tokens, origin=origin)
        owned = scope.check(state)
        if change == "unstamped":
            owned.origin = None
        elif change == "tokens":
            owned.tokens = (*tokens[:-1], tokens[-1] + 1)
        else:
            owned.cursor += 1

    def fork(scope: ScalarScope, state: s._State) -> ScalarState:
        forks.append(scope.check(state))
        raise AssertionError("Origin drift must fail before a question fork")

    monkeypatch.setattr(ScalarScope, "bind_origin", bind)
    monkeypatch.setattr(ScalarScope, "fork", fork)
    report = a.run_assay(manifest=manifest, output=tmp_path / "run")
    assert report.status == "failed" and not forks
    assert report.primary_error is not None
    assert report.primary_error.stage == "setup.validate"
    assert report.primary_error.kind == "incompatible"
    assert weights.closes == 1
    assert all(scope.closed for scope in weights.scopes)
    assert all(
        state.released and state.origin is None
        for scope in weights.scopes
        for state in scope.states
    )


def test_calibration_negative_keeps_evaluation_unopened_and_simplification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, weights, _ = prepared_run(tmp_path, monkeypatch)
    weights.wrong = True
    report = a.run_assay(manifest=manifest, output=tmp_path / "run")
    assert report.status == "negative" and weights.closes == 1
    assert len(weights.scopes) == 56
    assert report.counts.skipped == 480
    assert report.evaluation is None
    assert a.inspect_report(report.artifacts)["status"] == "negative"
    prepared, _ = a.read_prepared_assay(manifest)
    simplified = a.prepare_assay(
        snapshot=prepared.snapshot,
        evidence=prepared.evidence_index,
        output=tmp_path / "simplified",
        seed=17,
        task_version=2,
        prior_report=report.artifacts,
    )
    assert a.read_prepared_assay(simplified)[0].task_version == 2


def test_evaluation_quality_negative_cannot_simplify_or_claim_passed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, weights, _ = prepared_run(tmp_path, monkeypatch)
    real_scope = weights.scope

    def scope() -> ScalarScope:
        weights.wrong = len(weights.scopes) >= 56
        return real_scope()

    monkeypatch.setattr(weights, "scope", scope)
    report = a.run_assay(manifest=manifest, output=tmp_path / "run")
    assert report.status == "negative" and len(weights.scopes) == 224
    assert report.calibration is not None and report.calibration.decision == "continue"
    assert report.evaluation is not None and report.evaluation.decision == "stop"
    assert not report.integrity_violations
    assert a.inspect_report(report.artifacts)["status"] == "negative"
    prepared, _ = a.read_prepared_assay(manifest)
    with pytest.raises(a.AssayAdmissionError, match="simplification"):
        a.prepare_assay(
            snapshot=prepared.snapshot,
            evidence=prepared.evidence_index,
            output=tmp_path / "simplified",
            seed=prepared.seed,
            task_version=2,
            prior_report=report.artifacts,
        )
    report_path = report.artifacts.parent / "report.json"
    payload = json.loads(report_path.read_bytes())
    payload["status"] = "passed"
    report_path.write_bytes(s._encode(payload))
    rehash_index(report.artifacts)
    with pytest.raises(a.AssayAdmissionError, match="status"):
        a.inspect_report(report.artifacts)


def test_integrity_failure_cannot_be_rewritten_as_negative_or_simplified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, weights, _ = prepared_run(tmp_path, monkeypatch)
    weights.wrong = True
    original = ScalarScope.answer

    def changed(
        scope: ScalarScope, state: ScalarState, query: Query
    ) -> tuple[int, ...]:
        output = original(scope, state, query)
        if len(weights.scopes) == 5:
            return ToyTokenizer().encode("other") + (2,)
        return output

    monkeypatch.setattr(ScalarScope, "answer", changed)
    report = a.run_assay(manifest=manifest, output=tmp_path / "run")
    assert report.status == "failed" and len(weights.scopes) == 56
    assert report.primary_error is None and not report.cleanup_errors
    assert report.integrity_violations == (
        "order or repeat greedy output differs from canonical output",
    )
    assert report.evaluation is None
    assert a.inspect_report(report.artifacts)["status"] == "failed"
    report_path = report.artifacts.parent / "report.json"
    payload = json.loads(report_path.read_bytes())
    payload["status"] = "negative"
    report_path.write_bytes(s._encode(payload))
    rehash_index(report.artifacts)
    with pytest.raises(a.AssayAdmissionError, match="status"):
        a.inspect_report(report.artifacts)
    prepared, _ = a.read_prepared_assay(manifest)
    with pytest.raises(a.AssayAdmissionError):
        a.prepare_assay(
            snapshot=prepared.snapshot,
            evidence=prepared.evidence_index,
            output=tmp_path / "simplified",
            seed=prepared.seed,
            task_version=2,
            prior_report=report.artifacts,
        )
    assert not (tmp_path / "simplified").exists()


@pytest.mark.parametrize(
    "fault", ["attestation", "answer", "oom", "ledger", "resource", "close"]
)
def test_failure_closes_once_and_keeps_all_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    manifest, weights, _ = prepared_run(tmp_path, monkeypatch)
    if fault == "attestation":
        weights.frozen_eval = False
    elif fault in ("answer", "oom"):
        weights.answer_fault = ScalarFault("oom" if fault == "oom" else "backend")
    elif fault == "ledger":
        weights.ledger_fault = True
    elif fault == "resource":
        weights.resource_fault = True
    else:
        weights.close_fault = ScalarFault("device")
    report = a.run_assay(manifest=manifest, output=tmp_path / "run")
    assert report.status == "failed" and weights.closes == 1
    assert len(report.questions) == 640 and len(report.schedules) == 224
    assert all(scope.closed for scope in weights.scopes)
    assert "SECRET" not in (tmp_path / "run" / "report.json").read_text()
    if fault == "resource":
        answer = report.schedules[0].treatment.events[0].answer
        assert (
            answer is not None
            and answer.tokens is not None
            and answer.output_status == "complete"
        )
        assert (
            report.questions[0].score is not None
            and report.questions[0].score.raw_ids == answer.tokens
        )
    if fault == "oom":
        assert len(weights.scopes) == 1


def test_failure_publication_preserves_primary_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, weights, _ = prepared_run(tmp_path, monkeypatch)
    weights.answer_fault = ScalarFault("oom")
    weights.close_fault = ScalarFault("ownership")

    def fail(*args: object) -> a.AssayReport:
        raise OSError("SECRET")

    monkeypatch.setattr(a, "_publish_assay", fail)
    with pytest.raises(a.AssayArtifactError) as caught:
        a.run_assay(manifest=manifest, output=tmp_path / "run")
    assert weights.closes == 1
    assert (
        caught.value.report.primary_error is not None
        and caught.value.report.primary_error.kind == "oom"
    )
    assert [error.stage for error in caught.value.report.cleanup_errors][-2:] == [
        "shared-teardown",
        "assay.publication",
    ]


@pytest.mark.parametrize("timer", ["_begin", "_finish"])
def test_lifetime_outer_timer_failure_cannot_skip_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, timer: str
) -> None:
    manifest, weights, _ = prepared_run(tmp_path, monkeypatch)
    original = getattr(a, timer)

    def fail_after_load(*args: object, **kwargs: object) -> object:
        if weights.closes == 1 or weights.scopes:
            raise RuntimeError("SECRET")
        return original(*args, **kwargs)

    monkeypatch.setattr(a, timer, fail_after_load)
    with pytest.raises(a.AssayArtifactError) as caught:
        a.run_assay(manifest=manifest, output=tmp_path / "run")
    assert weights.closes == 1
    assert len(caught.value.report.questions) == 640


def test_cli_help_and_inspect_import_no_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, _, _ = prepared_run(tmp_path, monkeypatch)
    guard = """
import importlib.abc
import runpy
import sys
class NoModel(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split('.')[0] in {'torch', 'tokenizers', 'fla', 'triton'} or fullname == 'emend.backend':
            raise AssertionError('model import during help or inspection')
sys.meta_path.insert(0, NoModel())
sys.argv = ['examples/frozen_assay.py'] + sys.argv[1:]
runpy.run_path('examples/frozen_assay.py', run_name='__main__')
"""
    for args in (("--help",), ("inspect", "--manifest", str(manifest))):
        result = subprocess.run(
            [sys.executable, "-c", guard, *args],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["contexts"] == 32


@pytest.mark.parametrize("status,code", [("passed", 0), ("negative", 2), ("failed", 3)])
def test_cli_result_exit_codes(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    status: str,
    code: int,
) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(
        a,
        "run_assay",
        lambda **kwargs: SimpleNamespace(
            status=status, artifacts=Path("unused"), counts=None
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["frozen_assay.py", "run", "--manifest", "unused", "--output", "unused"],
    )
    namespace = runpy.run_path("examples/frozen_assay.py")
    assert namespace["main"]() == code
    assert json.loads(capsys.readouterr().out)["status"] == status


@pytest.mark.parametrize("damage", ["reference", "query", "revision", "schedule"])
def test_manifest_rejects_missing_reference_duplicate_query_and_forgery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    manifest, _, _ = prepared_run(tmp_path, monkeypatch)
    envelope = json.loads(manifest.read_bytes())
    context = envelope["contents"]["contexts"][0]
    if damage == "reference":
        context["references"].pop()
    elif damage == "query":
        context["queries"][1]["id"] = context["queries"][0]["id"]
    elif damage == "revision":
        context["source"]["_base"]["retained_tokens"] += 1
    else:
        envelope["contents"]["schedules"][0][1][0]["workload"]["events"][0]["revision"][
            "retained_tokens"
        ] -= 1
    envelope["manifest_sha256"] = s._digest(envelope["contents"])
    manifest.write_bytes(s._encode(envelope))
    with pytest.raises(a.AssayAdmissionError):
        a.read_prepared_assay(manifest)


def test_artifact_caps_and_outputs_cannot_be_reused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, _, _ = prepared_run(tmp_path, monkeypatch)
    prepared, _ = a.read_prepared_assay(manifest)
    with pytest.raises(a.AssayAdmissionError, match="already exists"):
        a.prepare_assay(
            snapshot=prepared.snapshot,
            evidence=prepared.evidence_index,
            output=manifest.parent,
            seed=17,
        )
    index = json.loads(prepared.evidence_index.read_bytes())
    index["resources"]["max_total_consumed_tokens"] = 100
    prepared.evidence_index.write_bytes(s._encode(index))
    with pytest.raises(a.AssayAdmissionError, match="aggregate token budget"):
        a.prepare_assay(
            snapshot=prepared.snapshot,
            evidence=prepared.evidence_index,
            output=tmp_path / "too-small",
            seed=17,
        )
    index["resources"]["retained_artifact_bytes"] = a.ARTIFACT_CAP + 1
    prepared.evidence_index.write_bytes(s._encode(index))
    with pytest.raises(a.AssayAdmissionError, match="hard artifact"):
        a.read_execution_evidence(prepared.evidence_index)
    index["resources"]["retained_artifact_bytes"] = 1024
    prepared.evidence_index.write_bytes(s._encode(index))
    with pytest.raises(a.AssayAdmissionError, match="prerequisite artifacts"):
        a.read_execution_evidence(prepared.evidence_index)


def test_failure_load_and_live_admission_use_no_scopes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, weights, _ = prepared_run(tmp_path, monkeypatch)

    def load(path: Path) -> ScalarWeights:
        raise ScalarFault("incompatible")

    monkeypatch.setattr(a, "_load_weights", load)
    report = a.run_assay(manifest=manifest, output=tmp_path / "load-failed")
    assert report.status == "failed" and not weights.scopes and weights.closes == 0
    assert report.counts.skipped == 640
    monkeypatch.setattr(
        a, "_observe_admission", lambda: a.AdmissionObservations(1, 1, 8 << 30)
    )
    report = a.run_assay(manifest=manifest, output=tmp_path / "admission-failed")
    assert report.status == "failed" and weights.closes == 0
    assert report.primary_error is not None and report.primary_error.kind == "budget"


def test_deadline_after_complete_answer_retains_output_and_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, weights, _ = prepared_run(tmp_path, monkeypatch)
    now = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    original = ScalarScope.answer

    def expire(scope: ScalarScope, state: ScalarState, query: Query) -> tuple[int, ...]:
        output = original(scope, state, query)
        now[0] = a.DEADLINE_SECONDS + 1
        return output

    monkeypatch.setattr(ScalarScope, "answer", expire)
    report = a.run_assay(manifest=manifest, output=tmp_path / "run")
    assert report.status == "failed" and weights.closes == 1
    assert len(weights.scopes) == 1 and weights.scopes[0].closed
    first, second = report.schedules[0].treatment.events
    assert first.answer is not None and first.answer.output_status == "complete"
    assert first.answer.tokens and second.outcome == "skipped"
    assert report.questions[0].score is not None
    assert report.questions[0].score.raw_ids == first.answer.tokens
    assert report.primary_error is not None and report.primary_error.kind == "budget"
    assert len(report.questions) == 640 and report.emitted_tokens > 0
    assert a.inspect_report(report.artifacts)["status"] == "failed"


@pytest.mark.parametrize("timer", ["_begin", "_finish"])
def test_publication_timer_errors_keep_primary_and_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, timer: str
) -> None:
    manifest, weights, _ = prepared_run(tmp_path, monkeypatch)
    weights.answer_fault = ScalarFault("oom")
    original = getattr(a, timer)

    def fail_after_close(*args: object, **kwargs: object) -> object:
        if weights.closes:
            raise ScalarFault("ownership")
        return original(*args, **kwargs)

    monkeypatch.setattr(a, timer, fail_after_close)
    with pytest.raises(a.AssayArtifactError) as caught:
        a.run_assay(manifest=manifest, output=tmp_path / "run")
    assert caught.value.report.primary_error is not None
    assert caught.value.report.primary_error.kind == "oom"
    stage = "publication.before" if timer == "_begin" else "publication.accounting"
    assert caught.value.report.cleanup_errors[-1].stage == stage
    assert caught.value.report.cleanup_errors[-1].kind == "ownership"
    assert weights.closes == 1
    assert len(caught.value.report.questions) == 640


def rehash_index(path: Path) -> None:
    index = json.loads(path.read_bytes())
    for entry in index["files"]:
        payload = (path.parent / entry["path"]).read_bytes()
        entry["bytes"] = len(payload)
        entry["sha256"] = hashlib.sha256(payload).hexdigest()
    path.write_bytes(s._encode(index))


def read_child(index: Path) -> dict[str, object]:
    return a._object(
        json.loads(
            read_study_artifacts(
                index, stored_limit=a.ARTIFACT_CAP, decoded_limit=STUDY_DECODED_LIMIT
            ).report
        )
    )


def write_child(index: Path, child: dict[str, object]) -> None:
    contents = json.loads(index.read_bytes())
    payload = s._encode(child)
    encoded = contents["schema_version"] == STUDY_INDEX_SCHEMA
    name = "report.emend" if encoded else "report.json"
    data = (
        codec.encode_artifact(
            payload, stored_limit=a.ARTIFACT_CAP, decoded_limit=STUDY_DECODED_LIMIT
        )
        if encoded
        else payload
    )
    (index.parent / name).write_bytes(data)
    if encoded:
        next(item for item in contents["files"] if item["path"] == name)["decoded"] = {
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
        index.write_bytes(s._encode(contents))
    rehash_index(index)


def preparation_scope(
    monkeypatch: pytest.MonkeyPatch,
    weights: ScalarWeights,
    *,
    fail_at: str | None = None,
    reset_failure: bool = False,
) -> None:
    """Model preparation bookkeeping only, without tensor or GPU operations."""

    class PreparationScope(ScalarScope):
        def __init__(self) -> None:
            super().__init__(weights)
            self.preparation_events: list[dict[str, object]] = []
            self.prepared = self.preparation_attempted = 0
            self.exact = True

        def replay(self, tokens: Sequence[int]) -> ScalarState:
            if self.preparation_events:
                return super().replay(tokens)
            state = super().replay(tokens[:1])
            state.clear_origin()
            for stage in (
                "warmup-1",
                "warmup-2",
                "warmup-3",
                "capture-recording",
                "capture-validation",
            ):
                inputs = 0 if stage == "capture-recording" else 1
                self.preparation_attempted += inputs
                failed = stage == fail_at
                self.prepared += inputs if not failed or reset_failure else 0
                self.preparation_events.append(
                    {
                        "stage": stage,
                        "input_tokens": inputs,
                        "status": "attempted"
                        if failed and not reset_failure
                        else "completed",
                        "wall_ns": 1,
                    }
                )
                if failed:
                    self.exact = False
                    raise ScalarFault("device")
            self.inputs += len(tokens) - 1
            self.attempted += len(tokens) - 1
            state.tokens = tuple(tokens)
            state.cursor = len(tokens)
            state.replay_tokens_sha256 = token_digest(state.tokens)
            return state

        def ledger(self) -> s._Memory:
            memory = super().ledger()
            workspace = bool(self.preparation_events) and not self.closed
            return replace(
                memory,
                live_state_bytes=memory.live_state_bytes + (20 if workspace else 0),
                live_readout_bytes=10 if workspace else 0,
                peak_owned_bytes=memory.peak_owned_bytes
                + (30 if self.preparation_events else 0),
                input_tokens=memory.input_tokens + self.prepared,
                attempted_input_tokens=memory.attempted_input_tokens
                + self.preparation_attempted,
                token_counts_exact=self.exact,
                partial_reason=None if self.exact else "preparation failed",
                live_workspace_bytes=30 if workspace else 0,
                live_graphs=int(len(self.preparation_events) >= 4 and not self.closed),
                graph_intermediate_bytes=None,
                graph_intermediate_accounting="Graph intermediates are covered by CUDA allocator allocated/reserved peaks; explicit workspace tensors are also included in owned state/readout bytes.",
                preparation_input_tokens=self.prepared,
                preparation_attempted_input_tokens=self.preparation_attempted,
                preparation_wall_ns=10 if self.preparation_events else 0,
                preparation_reset_wall_ns=5 if self.preparation_events else 0,
                preparation_events=tuple(
                    dict(event) for event in self.preparation_events
                ),
                workspace_imports=int(
                    self.exact and len(self.preparation_events) == 5 and not self.closed
                ),
                workspace_exports=int(
                    self.exact and bool(self.preparation_events) and not self.closed
                ),
                execution_policy=a._GRAPH_POLICY,
            )

    def scope() -> PreparationScope:
        assert all(scope.closed for scope in weights.scopes)
        value = PreparationScope()
        weights.scopes.append(value)
        return value

    weights.provenance["execution_policy"] = a._GRAPH_POLICY
    monkeypatch.setattr(weights, "scope", scope)


def rewrite_first_treatment(report: a.AssayReport, payload: dict[str, object]) -> None:
    """Rehash both copies so inspection must check semantics, not stale hashes."""
    result = a._object(a._array(payload["schedules"])[0])
    if result["child_index"] is not None:
        child_index = Path(a._text(result["child_index"]))
        child = read_child(child_index)
        child["treatments"] = [result["treatment"]]
        write_child(child_index, child)
    (report.artifacts.parent / "report.json").write_bytes(s._encode(payload))
    rehash_index(report.artifacts)


@pytest.mark.parametrize("reset_failure", [False, True])
def test_partial_preparation_failure_is_inspectable_and_charged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reset_failure: bool
) -> None:
    manifest, weights, _ = prepared_run(tmp_path, monkeypatch)
    preparation_scope(
        monkeypatch, weights, fail_at="warmup-2", reset_failure=reset_failure
    )
    report = a.run_assay(manifest=manifest, output=tmp_path / "run")
    memory = report.schedules[0].treatment.teardown_cost.memory
    assert memory is not None and not memory.token_counts_exact
    assert memory.preparation_input_tokens == (2 if reset_failure else 1)
    assert memory.preparation_attempted_input_tokens == 2
    assert (
        report.completed_input_tokens
        == memory.logical_input_tokens + memory.preparation_input_tokens
    )
    assert report.attempted_input_tokens == memory.logical_attempted_input_tokens + 2
    assert (
        report.completed_input_tokens == report.attempted_input_tokens
    ) is reset_failure
    assert not report.token_counts_exact and report.status == "failed"
    assert len(weights.scopes) == weights.closes == 1
    assert memory.live_workspace_bytes == memory.live_graphs == 0
    assert memory.workspace_imports == memory.workspace_exports == 0
    assert a.inspect_report(report.artifacts)["status"] == "failed"
    payload = a._object(
        json.loads((report.artifacts.parent / "report.json").read_bytes())
    )
    first = a._object(a._array(payload["schedules"])[0])
    retained = a._object(
        a._object(a._object(first["treatment"])["teardown_cost"])["memory"]
    )
    retained["token_counts_exact"] = True
    rewrite_first_treatment(report, payload)
    with pytest.raises(a.AssayAdmissionError):
        a.inspect_report(report.artifacts)
    if reset_failure:
        retained["partial_reason"] = None
        payload["token_counts_exact"] = True
        rewrite_first_treatment(report, payload)
        with pytest.raises(a.AssayAdmissionError, match="exactness"):
            a.inspect_report(report.artifacts)


def test_inspection_rejects_preparation_reclassified_as_logical_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, weights, _ = prepared_run(tmp_path, monkeypatch)
    preparation_scope(monkeypatch, weights)
    weights.answer_fault = ScalarFault("device")
    report = a.run_assay(manifest=manifest, output=tmp_path / "run")
    assert a.inspect_report(report.artifacts)["status"] == "failed"
    payload = a._object(
        json.loads((report.artifacts.parent / "report.json").read_bytes())
    )

    def reclassify(value: object) -> None:
        if isinstance(value, dict):
            item = a._object(value)
            if "preparation_events" in item:
                item["logical_input_tokens"] = item["input_tokens"]
                item["logical_attempted_input_tokens"] = item["attempted_input_tokens"]
                for field in (
                    "preparation_input_tokens",
                    "preparation_attempted_input_tokens",
                    "preparation_wall_ns",
                    "preparation_reset_wall_ns",
                ):
                    item[field] = 0
                item["preparation_events"] = []
                item["workspace_imports"] = 0
                item["workspace_exports"] = 0
            for child in item.values():
                reclassify(child)
        elif isinstance(value, list):
            for child in a._array(value):
                reclassify(child)

    reclassify(payload)
    rewrite_first_treatment(report, payload)
    with pytest.raises(a.AssayAdmissionError, match="complete preparation"):
        a.inspect_report(report.artifacts)


def test_multiple_eager_first_tokens_do_not_prove_graph_preparation() -> None:
    weights = ScalarWeights(execution_pin())
    scope = weights.scope()
    scope.replay((1,))
    scope.replay((1,))
    scope.close()
    memory = replace(scope.ledger(), execution_policy=a._GRAPH_POLICY)
    assert memory.logical_input_tokens == 2 and not memory.preparation_events
    a._validate_memory(json.loads(s._encode(memory)), require_graph=True)


@pytest.mark.parametrize("publication_failure", [False, True])
def test_opened_skipped_child_keeps_inexact_failed_report_readable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, publication_failure: bool
) -> None:
    manifest, weights, _ = prepared_run(tmp_path, monkeypatch)

    def interrupt(*args: object, **kwargs: object) -> object:
        raise KeyboardInterrupt()

    monkeypatch.setattr(s, "_run_treatment", interrupt)
    if publication_failure:

        def fail_publication(*args: object, **kwargs: object) -> object:
            raise OSError("publication unavailable")

        monkeypatch.setattr(s, "_publish", fail_publication)
    report = a.run_assay(manifest=manifest, output=tmp_path / "run")
    assert report.status == "failed" and not report.token_counts_exact
    assert weights.closes == 1 and not weights.scopes
    first = report.schedules[0]
    assert first.treatment.status == "skipped"
    assert first.treatment.teardown_cost.memory is None
    assert (first.child_index is None) is publication_failure
    assert a.inspect_report(report.artifacts)["status"] == "failed"


def test_inspection_rejects_hash_valid_graph_accounting_tampering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, weights, _ = prepared_run(tmp_path, monkeypatch)
    preparation_scope(monkeypatch, weights)
    weights.answer_fault = ScalarFault("device")
    report = a.run_assay(manifest=manifest, output=tmp_path / "run")
    assert a.inspect_report(report.artifacts)["status"] == "failed"
    original = a._object(
        json.loads((report.artifacts.parent / "report.json").read_bytes())
    )

    def treatment(payload: dict[str, object]) -> dict[str, object]:
        return a._object(a._object(a._array(payload["schedules"])[0])["treatment"])

    def memory(
        payload: dict[str, object], target: str = "teardown_cost"
    ) -> dict[str, object]:
        scope = treatment(payload)
        if target == "setup-attempt":
            return a._object(
                a._object(a._object(a._array(scope["setup_attempts"])[-1])["cost"])[
                    "memory"
                ]
            )
        if target == "event-attempt":
            event = a._object(a._array(scope["events"])[0])
            return a._object(
                a._object(a._object(a._array(event["attempts"])[-1])["cost"])["memory"]
            )
        return a._object(a._object(scope[target])["memory"])

    def reject(payload: dict[str, object]) -> None:
        rewrite_first_treatment(report, payload)
        with pytest.raises(a.AssayAdmissionError):
            a.inspect_report(report.artifacts)

    for field in a._LEDGER_EXTENSION:
        damaged = copy.deepcopy(original)
        memory(damaged).pop(field)
        reject(damaged)
    damaged = copy.deepcopy(original)
    for field in a._LEDGER_EXTENSION:
        memory(damaged).pop(field)
    reject(damaged)

    counters = (
        "input_tokens",
        "attempted_input_tokens",
        "emitted_tokens",
        "live_workspace_bytes",
        "live_graphs",
        "graph_intermediate_bytes",
        "logical_input_tokens",
        "logical_attempted_input_tokens",
        "preparation_input_tokens",
        "preparation_attempted_input_tokens",
        "preparation_wall_ns",
        "preparation_reset_wall_ns",
        "workspace_imports",
        "workspace_exports",
    )
    for field in counters:
        for invalid in (True, -1, 0.5):
            damaged = copy.deepcopy(original)
            memory(damaged)[field] = invalid
            reject(damaged)

    for target in (
        "workload_cost",
        "workload_plus_teardown",
        "setup-attempt",
        "event-attempt",
    ):
        damaged = copy.deepcopy(original)
        memory(damaged, target)["logical_input_tokens"] = 0
        reject(damaged)
    damaged = copy.deepcopy(original)
    final = memory(damaged)
    final.update(
        logical_input_tokens=final["input_tokens"],
        logical_attempted_input_tokens=final["attempted_input_tokens"],
        preparation_input_tokens=0,
        preparation_attempted_input_tokens=0,
        preparation_wall_ns=0,
        preparation_reset_wall_ns=0,
        preparation_events=[],
    )
    reject(damaged)
    for field in ("live_workspace_bytes", "live_graphs"):
        damaged = copy.deepcopy(original)
        memory(damaged)[field] = 1
        reject(damaged)
        damaged = copy.deepcopy(original)
        memory(damaged, "workload_plus_teardown")[field] = 1
        reject(damaged)
    invalid_cases: tuple[tuple[str, object], ...] = (
        ("logical_input_tokens", 0),
        ("logical_attempted_input_tokens", 0),
        ("preparation_input_tokens", 3),
        ("preparation_attempted_input_tokens", 5),
        ("input_tokens", 10**9),
        ("execution_policy", "fixed-token-step-v1"),
        ("graph_intermediate_accounting", ""),
        ("preparation_wall_ns", 9),
        ("preparation_reset_wall_ns", 11),
    )
    for field, bad_value in invalid_cases:
        damaged = copy.deepcopy(original)
        memory(damaged)[field] = bad_value
        reject(damaged)
    for damage in (
        "order",
        "duplicate",
        "extra",
        "warmup-input",
        "recording-input",
        "status",
        "exact",
        "duration",
        "negative-duration",
        "boolean-input",
        "counts",
    ):
        damaged = copy.deepcopy(original)
        ledger = memory(damaged)
        events = a._array(ledger["preparation_events"])
        if damage == "order":
            events[0], events[1] = events[1], events[0]
        elif damage == "duplicate":
            a._object(events[1])["stage"] = "warmup-1"
        elif damage == "extra":
            events.append(copy.deepcopy(events[-1]))
        elif damage in ("warmup-input", "recording-input", "boolean-input"):
            a._object(events[3 if damage == "recording-input" else 0])[
                "input_tokens"
            ] = (
                1
                if damage == "recording-input"
                else True
                if damage == "boolean-input"
                else 0
            )
        elif damage in ("status", "exact"):
            a._object(events[-1])["status"] = (
                "failed" if damage == "status" else "attempted"
            )
        elif damage in ("duration", "negative-duration"):
            a._object(events[0])["wall_ns"] = 10 if damage == "duration" else -1
        else:
            events.pop()
        reject(damaged)
    # Missing final snapshots still require validation of fallback evidence.
    damaged = copy.deepcopy(original)
    a._object(treatment(damaged)["teardown_cost"])["memory"] = None
    damaged["token_counts_exact"] = False
    rewrite_first_treatment(report, damaged)
    assert a.inspect_report(report.artifacts)["status"] == "failed"
    memory(damaged, "workload_plus_teardown")["preparation_wall_ns"] = True
    reject(damaged)


def test_historical_memory_extension_can_be_wholly_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, weights, _ = prepared_run(tmp_path, monkeypatch)
    weights.answer_fault = ScalarFault("device")
    report = a.run_assay(manifest=manifest, output=tmp_path / "run")
    payload = a._object(
        json.loads((report.artifacts.parent / "report.json").read_bytes())
    )

    def remove(value: object) -> None:
        if isinstance(value, dict):
            item = a._object(value)
            if "input_tokens" in item and "token_counts_exact" in item:
                for field in a._LEDGER_EXTENSION:
                    item.pop(field, None)
            for child in item.values():
                remove(child)
        elif isinstance(value, list):
            for child in a._array(value):
                remove(child)

    remove(payload)
    rewrite_first_treatment(report, payload)
    assert a.inspect_report(report.artifacts)["status"] == "failed"
    first = a._object(a._array(payload["schedules"])[0])
    ledger = a._object(
        a._object(a._object(first["treatment"])["teardown_cost"])["memory"]
    )
    assert not set(a._LEDGER_EXTENSION) & ledger.keys()
    ledger["live_graphs"] = 0
    rewrite_first_treatment(report, payload)
    with pytest.raises(a.AssayAdmissionError, match="extension"):
        a.inspect_report(report.artifacts)


def test_prerequisite_graph_ledgers_reject_hash_valid_tampering(tmp_path: Path) -> None:
    index, _ = write_evidence(tmp_path)
    original = (index.parent / "backend-holdout.json").read_bytes()
    envelope = a._object(json.loads(index.read_bytes()))
    entry = next(
        a._object(value)
        for value in a._array(envelope["artifacts"])
        if a._object(value)["role"] == "backend-holdout"
    )

    def write(report: dict[str, object]) -> None:
        data = s._encode(report)
        (index.parent / "backend-holdout.json").write_bytes(data)
        entry.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        index.write_bytes(s._encode(envelope))

    extension: dict[str, object] = {
        "live_workspace_bytes": 0,
        "live_graphs": 0,
        "graph_intermediate_bytes": None,
        "graph_intermediate_accounting": "Graph intermediates are covered by CUDA allocator allocated/reserved peaks; explicit workspace tensors are also included in owned state/readout bytes.",
        "logical_input_tokens": 1,
        "logical_attempted_input_tokens": 1,
        "preparation_input_tokens": 0,
        "preparation_attempted_input_tokens": 0,
        "preparation_wall_ns": 0,
        "preparation_reset_wall_ns": 0,
        "preparation_events": [],
        "workspace_imports": 0,
        "workspace_exports": 0,
        "execution_policy": a._GRAPH_POLICY,
    }
    for damage in (
        "workspace",
        "graphs",
        "missing",
        "partial",
        "attempted",
        "boolean",
        "inexact",
        "canonical-workspace",
        "first-forward",
    ):
        report = a._object(json.loads(original))
        ledger = a._object(report["teardown_scope_ledger"])
        ledger.update(copy.deepcopy(extension))
        a._object(report["provenance"])["execution_policy"] = a._GRAPH_POLICY
        if damage in ("workspace", "graphs"):
            ledger[
                "live_workspace_bytes" if damage == "workspace" else "live_graphs"
            ] = 1
        elif damage == "missing":
            for field in a._LEDGER_EXTENSION:
                ledger.pop(field)
        elif damage == "partial":
            ledger.pop("workspace_exports")
        elif damage == "attempted":
            ledger["attempted_input_tokens"] = 2
        elif damage == "boolean":
            ledger["logical_input_tokens"] = True
        elif damage == "inexact":
            ledger["token_counts_exact"] = False
        elif damage == "canonical-workspace":
            report["canonical_teardown_ledger"] = {**ledger, "live_workspace_bytes": 1}
        else:
            report["first_forward_ledger"] = {**ledger, "preparation_reset_wall_ns": 1}
        write(report)
        with pytest.raises(a.AssayAdmissionError):
            a.read_execution_evidence(index)


def test_preparation_charges_remaining_global_allowance_and_report_growth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, weights, _ = prepared_run(tmp_path, monkeypatch)
    preparation_scope(monkeypatch, weights)
    weights.wrong = True
    remaining: list[int] = []
    original = a._schedule_plan

    def schedule_plan(
        context: a.PreparedContext,
        schedule: a.Schedule,
        evidence: a.ExecutionEvidence,
        prepared: a.PreparedAssay,
        output: Path,
        *,
        artifact_limit: int,
        token_limit: int,
    ) -> s.StudyPlan:
        remaining.append(token_limit)
        return original(
            context,
            schedule,
            evidence,
            prepared,
            output,
            artifact_limit=artifact_limit,
            token_limit=token_limit,
        )

    monkeypatch.setattr(a, "_schedule_plan", schedule_plan)
    report = a.run_assay(manifest=manifest, output=tmp_path / "run")
    assert report.status == "negative" and len(weights.scopes) == 56
    observed = 0
    for limit, result in zip(remaining, report.schedules[:56], strict=True):
        assert limit == 1_024_000 - observed
        memory = result.treatment.teardown_cost.memory
        assert memory is not None and memory.preparation_input_tokens == 4
        assert (
            memory.logical_attempted_input_tokens + 4 == memory.attempted_input_tokens
        )
        observed += memory.attempted_input_tokens
    assert observed == report.attempted_input_tokens
    assert a.inspect_report(report.artifacts)["status"] == "negative"
    index = a._object(json.loads(report.artifacts.read_bytes()))
    extension_bytes = snapshots = 0

    def measure(value: object) -> None:
        nonlocal extension_bytes, snapshots
        if isinstance(value, dict):
            item = a._object(value)
            if set(a._LEDGER_EXTENSION) <= item.keys():
                historical = {
                    k: v for k, v in item.items() if k not in a._LEDGER_EXTENSION
                }
                extension_bytes += len(s._encode(item)) - len(s._encode(historical))
                snapshots += 1
            for child in item.values():
                measure(child)
        elif isinstance(value, list):
            for child in a._array(value):
                measure(child)

    used = report.artifacts.stat().st_size
    for raw in a._array(index["files"]):
        entry = a._object(raw)
        path = report.artifacts.parent / a._text(entry["path"])
        used += path.stat().st_size
        if path.name == "report.emend":
            measure(read_child(path.parent / "index.json"))
        elif path.name != ".emend-terminal.json":
            measure(json.loads(path.read_bytes()))
    prepared, evidence = a.read_prepared_assay(manifest)
    prerequisites = evidence.path.stat().st_size + sum(
        entry.bytes for entry in evidence.artifacts
    )
    # Four times the observed 56-scope output is a conservative 224-scope scalar estimate.
    projected = 4 * used + prerequisites
    growth = {
        "kind": "scalar CPU report sizing; no model or GPU measurement",
        "opened_scopes": len(weights.scopes),
        "memory_snapshots": snapshots,
        "ledger_extension_bytes": extension_bytes,
        "attempt_bytes": used,
        "prerequisite_bytes": prerequisites,
        "projected_224_scope_bytes": projected,
        "cap_bytes": a.ARTIFACT_CAP,
        "manifest": prepared.manifest,
    }
    (tmp_path / "report-growth.json").write_bytes(s._encode(growth))
    assert extension_bytes > 0 and projected < a.ARTIFACT_CAP


@pytest.mark.parametrize("damage", ["noop", "scope-status", "ledger", "union"])
def test_inspection_recomputes_integrity_after_hash_valid_rewrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    manifest, _, _ = prepared_run(tmp_path, monkeypatch)
    report = a.run_assay(manifest=manifest, output=tmp_path / "run")
    payload = json.loads((report.artifacts.parent / "report.json").read_bytes())
    result = next(
        row
        for row in payload["schedules"]
        if row["schedule"] == ("repeat-a" if damage == "noop" else "union")
    )
    treatment = result["treatment"]
    if damage == "noop":
        next(event for event in treatment["events"] if event["outcome"] == "unchanged")[
            "adopted"
        ] = True
    elif damage == "scope-status":
        treatment["status"] = "failed"
    elif damage == "ledger":
        treatment["teardown_cost"]["memory"]["token_counts_exact"] = False
    else:
        treatment["final_revision"] = "f" * 64
    child_index = Path(result["child_index"])
    child = read_child(child_index)
    a._array(child["treatments"])[0] = treatment
    write_child(child_index, child)
    (report.artifacts.parent / "report.json").write_bytes(s._encode(payload))
    rehash_index(report.artifacts)
    with pytest.raises(a.AssayAdmissionError):
        a.inspect_report(report.artifacts)


@pytest.mark.parametrize(
    "damage",
    [
        "status-only",
        "fp32",
        "mlp-coverage",
        "layer-coverage",
        "field-coverage",
        "storage",
        "converter",
        "preflight",
    ],
)
def test_prerequisite_semantics_reject_hash_valid_incomplete_evidence(
    tmp_path: Path, damage: str
) -> None:
    index, _ = write_evidence(tmp_path)
    role = "study-preflight" if damage == "preflight" else "backend-holdout"
    path = index.parent / f"{role}.json"
    report = json.loads(path.read_bytes())
    if damage == "status-only":
        report = {"status": "passed"}
    elif damage == "fp32":
        next(
            probe
            for probe in report["mlp_reference"]
            if probe["dtype"] == "torch.float32"
        )["relative_rms"] = 1e-4
    elif damage == "mlp-coverage":
        report["mlp_reference"].pop()
    elif damage == "layer-coverage":
        report["layer_reference"].pop()
    elif damage == "field-coverage":
        report["continuation"][0]["whole_vs_token_step"]["fields"].pop()
    elif damage == "storage":
        report["continuation"][0]["two_branch_storage_proof"][
            "unique_storage_count"
        ] = 1
    elif damage == "converter":
        report["provenance"]["converter_sha256"] = "f" * 64
    else:
        report["study_reports"]["report.json"]["status"] = "failed"
    data = s._encode(report)
    path.write_bytes(data)
    envelope = json.loads(index.read_bytes())
    entry = next(entry for entry in envelope["artifacts"] if entry["role"] == role)
    entry.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    index.write_bytes(s._encode(envelope))
    with pytest.raises(a.AssayAdmissionError):
        a.read_execution_evidence(index)


def test_live_converter_binding_closes_before_opening_scopes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, weights, _ = prepared_run(tmp_path, monkeypatch)
    weights.provenance["converter_sha256"] = "f" * 64
    report = a.run_assay(manifest=manifest, output=tmp_path / "run")
    assert report.status == "failed" and weights.closes == 1 and not weights.scopes
    assert (
        report.primary_error is not None and report.primary_error.kind == "incompatible"
    )


@pytest.mark.parametrize("window", ["shared-startup.load", "shared-startup.attest"])
def test_shared_startup_transient_cuda_peak_stops_before_scope_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, window: str
) -> None:
    manifest, weights, loads = prepared_run(tmp_path, monkeypatch)
    peak = [0]
    scopes = weights.scope

    def reset_scope() -> ScalarScope:
        peak[0] = 0
        return scopes()

    def sample(stage: str) -> a._DeviceObservation:
        if stage == window:
            peak[0] = (2 << 30) + 1
        return a._DeviceObservation(stage, 1000, 2000, peak[0], peak[0])

    monkeypatch.setattr(weights, "scope", reset_scope)
    monkeypatch.setattr(a, "_observe_device", sample)
    report = a.run_assay(manifest=manifest, output=tmp_path / "run")
    assert report.status == "failed" and len(loads) == weights.closes == 1
    assert not weights.scopes and report.counts.skipped == 640
    observed = next(
        item for item in report.shared_device_observations if item.window == window
    )
    assert observed.peak_reserved_bytes == (2 << 30) + 1
    assert observed.allocated_bytes == 1000 and observed.reserved_bytes == 2000
    assert report.primary_error is not None and report.primary_error.kind == "budget"


def test_interpreter_literal_example_and_restatement() -> None:
    pairs = (
        ("dax", "amber"),
        ("mip", "ivory"),
        ("dax", "cobalt"),
        ("por", "silver"),
        ("dax", "jade"),
        ("kip", "coral"),
        ("mip", "violet"),
        ("tez", "bronze"),
    )
    records = tuple(
        a.Record(RecordId(f"r{i}"), key, value) for i, (key, value) in enumerate(pairs)
    )
    fixture = a.Fixture(
        "literal",
        a.GROUPS[0],
        0,
        "calibration",
        records,
        RecordId("r2"),
        RecordId("r4"),
        ("dax", "mip"),
    )
    for ids, expected in (
        ((), "jade"),
        (("r2",), "jade"),
        (("r4",), "cobalt"),
        (("r2", "r4"), "amber"),
    ):
        deleted = frozenset(RecordId(value) for value in ids)
        assert a.interpret(fixture, deleted, "dax") == expected
        assert a.interpret(fixture, deleted, "mip") == "violet"
    restated = replace(
        fixture, records=records + (a.Record(RecordId("r8"), "dax", "jade"),)
    )
    assert a.interpret(restated, frozenset({fixture.a, fixture.b}), "dax") == "jade"
    with pytest.raises(a.AssayAdmissionError, match="unknown"):
        a.interpret(fixture, frozenset({RecordId("unknown")}), "dax")


def test_fixture_generation_and_split_isolation(
    contexts: tuple[a.PreparedContext, ...],
) -> None:
    fixtures = tuple(c.fixture for c in contexts)
    assert fixtures == a.generate_fixtures(17)
    assert fixtures != a.generate_fixtures(18)
    assert sum(f.split == "calibration" for f in fixtures) == 8
    for group in a.GROUPS:
        grouped = [f for f in fixtures if f.group == group]
        assert [len(f.records) for f in grouped] == list(a.RECORD_COUNTS)
        assert sum(f.split == "calibration" for f in grouped) == 2
    damaged = replace(
        fixtures[2],
        records=(replace(fixtures[2].records[0], value=fixtures[0].records[0].value),)
        + fixtures[2].records[1:],
    )
    with pytest.raises(a.AssayAdmissionError, match="cross splits"):
        a.validate_fixtures(fixtures[:2] + (damaged,) + fixtures[3:])
    with pytest.raises(a.AssayAdmissionError, match="question definitions"):
        a.validate_fixtures(
            (replace(fixtures[0], query_keys=(fixtures[0].query_keys[0],) * 2),)
            + fixtures[1:]
        )


def test_fixture_topology_answers(contexts: tuple[a.PreparedContext, ...]) -> None:
    for context in contexts:
        f = context.fixture
        writes = [r for r in f.records if r.key == f.query_keys[0]]
        if f.group == "retained-restatements":
            assert writes[-1].value == writes[-2].value
            assert (
                a.interpret(f, frozenset({f.a, f.b}), f.query_keys[0])
                == writes[-1].value
            )
        else:
            assert (
                a.interpret(f, frozenset({f.a, f.b}), f.query_keys[0])
                == writes[0].value
            )
        if f.group == "delayed-repeated-keys":
            positions = {r.id: i for i, r in enumerate(f.records)}
            assert positions[f.b] - positions[f.a] >= 4
            assert positions[f.b] < len(f.records) - 1


def test_schedule_counts_and_actual_prior(
    contexts: tuple[a.PreparedContext, ...],
) -> None:
    questions = deletions = noops = 0
    for context in contexts:
        schedules = a.build_schedules(context)
        assert tuple(schedule.name for schedule in schedules) == a.SCHEDULES
        assert len(context.references) == 8
        for schedule in schedules:
            revision = context.source.base
            for event in schedule.workload.events:
                if isinstance(event, Delete):
                    deletions += 1
                    target = context.source.validate_request(
                        event.request, expected_prior=revision
                    )
                    noops += target is revision
                    revision = target
                else:
                    questions += 1
                    assert event.revision == revision
    assert (len(contexts) * 7, questions, deletions, noops) == (224, 640, 288, 32)
    assert (
        sum(
            schedule.required_tokens
            for c in contexts
            for schedule in a.build_schedules(c)
        )
        <= 1_024_000
    )


def test_token_blocks_own_delimiters_and_survive_without_reencoding(
    contexts: tuple[a.PreparedContext, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    for context in contexts:
        source = context.source
        assert 512 <= source.base.retained_tokens <= 1792
        assert source.retained_tokens(source.base).count(1) == 1
        offset = len(source._prefix)
        for block in context.blocks:
            assert block.text.endswith("\n")
            assert ToyTokenizer().encode(block.text) == block.tokens
            assert (block.start, block.stop) == (offset, offset + len(block.tokens))
            offset = block.stop
        expected = source._prefix + tuple(
            t
            for block in context.blocks
            if block.record.id != context.fixture.a
            for t in block.tokens
        )
        monkeypatch.setattr(
            ToyTokenizer,
            "encode",
            lambda *args: pytest.fail("re-encoding after sealing"),
        )
        assert (
            source.retained_tokens(
                source.delete(source.base, frozenset({context.fixture.a})).target
            )
            == expected
        )
        assert (
            source.retained_tokens(
                source.delete(
                    source.base, frozenset(r.id for r in context.fixture.records)
                ).target
            )
            == source._prefix
        )
        monkeypatch.undo()


def test_token_simplification_keeps_semantics(
    contexts: tuple[a.PreparedContext, ...],
) -> None:
    context = contexts[0]
    simpler = a.prepare_context(
        context.fixture, ToyTokenizer(), execution_pin(), task_version=2
    )
    assert simpler.fixture == context.fixture
    assert simpler.source.id != context.source.id
    assert ": " not in simpler.blocks[0].text
    assert simpler.query_texts[0] == f"\nLatest {context.fixture.query_keys[0]} = "
    assert [r.interpreter_answer for r in simpler.references] == [
        r.interpreter_answer for r in context.references
    ]
    with pytest.raises(a.AssayAdmissionError, match="options"):
        a.prepare_context(
            context.fixture,
            ToyTokenizer(),
            replace(
                execution_pin(),
                tokenization=replace(
                    execution_pin().tokenization, options=Digest("b" * 64)
                ),
            ),
        )
    with pytest.raises(a.AssayAdmissionError, match="one simplification"):
        a.prepare_context(
            context.fixture, ToyTokenizer(), execution_pin(), task_version=3
        )


@pytest.mark.parametrize(
    "text,correct",
    [
        ("amber", True),
        (" \t\r\namber\v\f", True),
        ("Amber", False),
        ("amber.", False),
        ("The value is amber", False),
        ("\u00a0amber", False),
        ("\u200bamber", False),
    ],
)
def test_score_ascii_exact(text: str, correct: bool) -> None:
    tok = ToyTokenizer()
    reference = s.ReferenceAnswer(
        RevisionId("a" * 64), "q", tok.encode("amber"), "amber"
    )
    score = a.score_answer(
        raw_ids=tok.encode(text) + (2,), reference=reference, tokenizer=tok, eos_id=2
    )
    assert score.task_correct is correct
    assert score.raw_decoded == text
    assert score.raw_ids == tok.encode(text) + (2,)


def test_score_token_alias_partial_failure_and_special_tokens() -> None:
    class AliasTokenizer(ToyTokenizer):
        def decode(self, tokens: tuple[int, ...]) -> str:
            return " amber " if tokens == (400,) else super().decode(tokens)

    tok = AliasTokenizer()
    ref = s.ReferenceAnswer(RevisionId("a" * 64), "q", tok.encode("amber"), "amber")
    alias = a.score_answer(raw_ids=(400, 2), reference=ref, tokenizer=tok, eos_id=2)
    assert alias.task_correct and alias.reference_token_match is False
    failed = a.score_answer(
        raw_ids=ref.tokens + (2,),
        reference=ref,
        tokenizer=tok,
        eos_id=2,
        operational_success=False,
    )
    assert failed.task_correct is True and not failed.operational_success
    partial = a.score_answer(
        raw_ids=ref.tokens,
        reference=ref,
        tokenizer=tok,
        eos_id=2,
        output_status="partial",
    )
    assert partial.raw_decoded == "amber" and partial.task_correct is None
    for ids in (ref.tokens + (2, 2), (1,) + ref.tokens + (2,)):
        assert (
            a.score_answer(
                raw_ids=ids, reference=ref, tokenizer=tok, eos_id=2
            ).task_correct
            is False
        )


def test_score_decoder_failure_is_unscorable() -> None:
    class BrokenTokenizer(ToyTokenizer):
        def decode(self, tokens: tuple[int, ...]) -> str:
            raise ValueError("do not persist this message")

    ref = s.ReferenceAnswer(RevisionId("a" * 64), "q", (100,), "amber")
    score = a.score_answer(
        raw_ids=(100, 2), reference=ref, tokenizer=BrokenTokenizer(), eos_id=2
    )
    assert score.task_correct is None
    assert score.unscorable_reason == "evaluator failed; aggregate invalid"


def test_artifact_pin_resolution_and_changed_bytes(tmp_path: Path) -> None:
    path = tmp_path / "data.json"
    path.write_bytes(s._encode(a.TOKENIZER_OPTIONS))
    entry = a.Artifact(
        "data.json",
        path.stat().st_size,
        Digest(hashlib.sha256(path.read_bytes()).hexdigest()),
        "tokenizer-options",
    )
    assert entry.sha256 == s._digest(a.TOKENIZER_OPTIONS)
    assert a.resolve_artifacts(tmp_path, (entry,), require_roles=False) == {
        "tokenizer-options": path
    }
    path.write_bytes(path.read_bytes().replace(b"false", b"true "))
    with pytest.raises(a.AssayAdmissionError, match="differ"):
        a.resolve_artifacts(tmp_path, (entry,), require_roles=False)
    with pytest.raises(a.AssayAdmissionError, match="paths"):
        a.resolve_artifacts(
            tmp_path, (replace(entry, path="../data.json"),), require_roles=False
        )
    with pytest.raises(a.AssayAdmissionError, match="unresolved"):
        a.resolve_artifacts(tmp_path, ())


def test_calibration_gate_unique_pairs_and_thresholds(
    contexts: tuple[a.PreparedContext, ...],
) -> None:
    rows = perfect_rows(contexts)

    def decide(data: tuple[a.QuestionResult, ...]) -> a.GateDecision:
        return a.decide_gate(
            contexts, data, split="calibration", manifest=Digest("a" * 64)
        )

    assert decide(rows).canonical.correct == 64
    assert decide(rows).decision == "continue"
    assert (
        decide(
            rows + tuple(r for r in rows if r.schedule == "repeat-a")
        ).canonical.correct
        == 64
    )
    canonical = [
        i
        for i, r in enumerate(rows)
        if r.split == "calibration" and r.schedule in a.CANONICAL_SCHEDULES
    ]

    def wrong(indices: list[int]) -> tuple[a.QuestionResult, ...]:
        result = list(rows)
        for i in indices:
            score = result[i].score
            assert score is not None
            result[i] = replace(result[i], score=replace(score, task_correct=False))
        return tuple(result)

    # Spread seven failures across groups, preserving each group's floor.
    failures = canonical[:2] + canonical[16:18] + canonical[32:34] + canonical[48:49]
    assert decide(wrong(failures)).canonical.correct == 57
    assert decide(wrong(failures)).decision == "stop"
    six = failures[:-1]
    assert decide(wrong(six)).canonical.correct == 58
    assert decide(wrong(six)).decision == "continue"
    group_failure = decide(wrong(canonical[:5] + canonical[16:17]))
    assert group_failure.canonical.correct == 58 and group_failure.decision == "stop"
    changed = set(decide(rows).answer_changing_pairs)
    changing_indices = [
        i
        for i in canonical
        if (rows[i].context_id, rows[i].revision, rows[i].query_id) in changed
    ]
    slice_failure = decide(wrong(changing_indices[:6]))
    assert slice_failure.canonical.correct == 58 and slice_failure.decision == "stop"
    assert "answer-changing" in " ".join(slice_failure.violations)
    assert decide(rows[:-1]).canonical.correct == 64
    assert decide(rows + (rows[0],)).decision == "stop"


def test_gate_missing_evaluator_and_operational_failure(
    contexts: tuple[a.PreparedContext, ...],
) -> None:
    rows = list(perfect_rows(contexts))
    score = rows[0].score
    assert score is not None
    rows[0] = replace(
        rows[0],
        score=replace(
            score,
            task_correct=None,
            unscorable_reason="evaluator failed; aggregate invalid",
        ),
    )
    decision = a.decide_gate(
        contexts, tuple(rows), split="calibration", manifest=Digest("a" * 64)
    )
    assert decision.canonical.unscorable == 1
    assert decision.canonical.observed_accuracy is None
    assert decision.decision == "stop"
    rows[0] = replace(
        rows[0], outcome="failed", score=replace(score, operational_success=False)
    )
    assert a.question_counts(tuple(rows)).failed == 1
    assert (
        a.decide_gate(
            contexts, tuple(rows), split="calibration", manifest=Digest("a" * 64)
        ).decision
        == "stop"
    )


@pytest.mark.parametrize("version", ["emend-replay-study-v1", STUDY_INDEX_SCHEMA])
def test_actual_child_inspection_supports_both_versions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str
) -> None:
    manifest, weights, _ = prepared_run(tmp_path, monkeypatch)
    weights.answer_fault = ScalarFault("device")
    report = a.run_assay(manifest=manifest, output=tmp_path / "run")
    child = report.schedules[0].child_index
    assert child is not None
    if version == "emend-replay-study-v1":
        verified = read_study_artifacts(
            child, stored_limit=a.ARTIFACT_CAP, decoded_limit=STUDY_DECODED_LIMIT
        )
        (child.parent / "report.json").write_bytes(verified.report)
        (child.parent / "report.emend").unlink()
        (child.parent / ".emend-terminal.json").unlink()
        child.write_bytes(
            s._encode(
                {
                    "schema_version": version,
                    "files": [
                        {
                            "path": name,
                            "bytes": (child.parent / name).stat().st_size,
                            "sha256": hashlib.sha256(
                                (child.parent / name).read_bytes()
                            ).hexdigest(),
                        }
                        for name in ("manifest.json", "execution.json", "report.json")
                    ],
                }
            )
        )
        outer = json.loads(report.artifacts.read_bytes())
        outer["files"] = [
            entry
            for entry in outer["files"]
            if not entry["path"].endswith(("report.emend", ".emend-terminal.json"))
        ]
        outer["files"].append(
            {
                "path": str(
                    (child.parent / "report.json").relative_to(report.artifacts.parent)
                ),
                "bytes": len(verified.report),
                "sha256": hashlib.sha256(verified.report).hexdigest(),
                "role": "legacy-child-report",
            }
        )
        report.artifacts.write_bytes(s._encode(outer))
        rehash_index(report.artifacts)
    assert a.inspect_report(report.artifacts)["status"] == "failed"


@pytest.mark.parametrize(
    "damage",
    [
        "schema",
        "missing-schema",
        "mixed",
        "duplicate",
        "escape",
        "report-symlink",
        "index-symlink",
        "ancestor-symlink",
        "fifo",
        "stored",
        "decoded",
        "outer-missing",
        "outer-mismatch",
        "outer-extra-missing",
        "outer-extra-corrupt",
        "outer-duplicate-path",
        "outer-duplicate-role",
        "nested-index",
        "provenance",
    ],
)
def test_actual_child_reader_rejects_malformed_and_rehashed_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    import os

    manifest, weights, _ = prepared_run(tmp_path, monkeypatch)
    weights.answer_fault = ScalarFault("device")
    report = a.run_assay(manifest=manifest, output=tmp_path / "run")
    child = report.schedules[0].child_index
    assert child is not None
    index = json.loads(child.read_bytes())
    item = next(item for item in index["files"] if item["path"] == "report.emend")
    if damage == "schema":
        index["schema_version"] = "unknown"
    elif damage == "missing-schema":
        index.pop("schema_version")
    elif damage == "mixed":
        item["path"] = "report.json"
    elif damage == "duplicate":
        index["files"][-1] = dict(index["files"][0])
    elif damage == "escape":
        item["path"] = "../report.emend"
    elif damage == "stored":
        item["sha256"] = "0" * 64
    elif damage == "decoded":
        item["decoded"]["sha256"] = "0" * 64
    elif damage == "provenance":
        execution = child.parent / "execution.json"
        data = json.loads(execution.read_bytes())
        data["parent_execution_evidence_sha256"] = "0" * 64
        execution.write_bytes(s._encode(data))
        rehash_index(child)
        index = json.loads(child.read_bytes())
    elif damage in ("report-symlink", "fifo"):
        leaf = child.parent / "report.emend"
        data = leaf.read_bytes()
        leaf.unlink()
        if damage == "fifo":
            os.mkfifo(leaf)
        else:
            target = tmp_path / "copy"
            target.write_bytes(data)
            leaf.symlink_to(target)
    elif damage == "ancestor-symlink":
        moved = child.parent.with_name("moved")
        child.parent.rename(moved)
        child.parent.symlink_to(moved, target_is_directory=True)
    child.write_bytes(s._encode(index))
    if damage == "nested-index":
        child.write_bytes(b'{"nested":' + b"[" * 1500 + b"0" + b"]" * 1500 + b"}")
    elif damage == "index-symlink":
        target = tmp_path / "index-copy"
        child.rename(target)
        child.symlink_to(target)
    outer = json.loads(report.artifacts.read_bytes())
    if damage == "outer-missing":
        outer["files"] = [
            entry
            for entry in outer["files"]
            if not entry["path"].endswith("report.emend")
        ]
    elif damage == "outer-mismatch":
        entry = next(
            entry for entry in outer["files"] if entry["path"].endswith("report.emend")
        )
        entry["sha256"] = "0" * 64
    elif damage in ("outer-extra-missing", "outer-extra-corrupt"):
        extra = child.parent / "unused.bin"
        extra.write_bytes(b"expected")
        outer["files"].append(
            {
                "path": str(extra.relative_to(report.artifacts.parent)),
                "bytes": 8,
                "sha256": hashlib.sha256(b"expected").hexdigest(),
                "role": "extra-child-file",
            }
        )
    elif damage == "outer-duplicate-path":
        entry = next(
            entry for entry in outer["files"] if entry["path"].endswith("report.emend")
        )
        outer["files"].append({**entry, "role": "duplicate-child-path"})
    elif damage == "outer-duplicate-role":
        entry = next(
            entry for entry in outer["files"] if entry["path"].endswith("report.emend")
        )
        entry["role"] = next(
            item["role"] for item in outer["files"] if item["path"] == "report.json"
        )
    report.artifacts.write_bytes(s._encode(outer))
    if damage not in ("fifo", "outer-mismatch"):
        rehash_index(report.artifacts)
    else:
        entry = next(
            entry
            for entry in outer["files"]
            if entry["path"].endswith("scopes/000/index.json")
        )
        data = child.read_bytes()
        entry.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        report.artifacts.write_bytes(s._encode(outer))
    if damage == "outer-extra-missing":
        (child.parent / "unused.bin").unlink()
    elif damage == "outer-extra-corrupt":
        (child.parent / "unused.bin").write_bytes(b"modified")
    if damage in ("index-symlink", "ancestor-symlink", "report-symlink"):
        original_resolve, original_open = Path.resolve, Path.open

        def resolve_guard(path: Path, *args: object, **kwargs: object) -> Path:
            assert not path.is_relative_to(child.parent), "followed child path"
            return original_resolve(path, *args, **kwargs)  # type: ignore[arg-type]

        def open_guard(path: Path, *args: object, **kwargs: object) -> object:
            assert not path.is_relative_to(child.parent), "opened child through Path"
            return original_open(path, *args, **kwargs)  # type: ignore[call-overload]

        monkeypatch.setattr(Path, "resolve", resolve_guard)
        monkeypatch.setattr(Path, "open", open_guard)
    with pytest.raises(a.AssayAdmissionError):
        a.inspect_report(report.artifacts)


@pytest.mark.parametrize("schema", [None, "emend-replay-study-v1", STUDY_INDEX_SCHEMA])
def test_embedded_preflight_stays_legacy(tmp_path: Path, schema: str | None) -> None:
    path, _ = write_evidence(tmp_path)
    preflight = path.parent / "study-preflight.json"
    value = json.loads(preflight.read_bytes())
    if schema is not None:
        value["study_index"]["schema_version"] = schema
    payload = s._encode(value)
    preflight.write_bytes(payload)
    outer = json.loads(path.read_bytes())
    next(
        entry for entry in outer["artifacts"] if entry["role"] == "study-preflight"
    ).update(bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
    path.write_bytes(s._encode(outer))
    if schema == STUDY_INDEX_SCHEMA:
        with pytest.raises(a.AssayAdmissionError, match="encoded embedded"):
            a.read_execution_evidence(path)
    else:
        assert a.read_execution_evidence(path).path == path


def test_child_close_failure_keeps_parent_failed_and_index_unassigned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from emend._artifact_store import ArtifactStore, ArtifactStoreError

    manifest, weights, _ = prepared_run(tmp_path, monkeypatch)
    original_close = ArtifactStore.close
    attempts: list[Path] = []

    def close(store: ArtifactStore) -> None:
        attempts.append(store._output_path)
        original_close(store)
        raise ArtifactStoreError(
            "close_failed", "one or more descriptors failed to close"
        ) from BaseExceptionGroup(
            "ordered close failures",
            [
                ScalarFault("first-close"),
                KeyboardInterrupt(),
                ScalarFault("last-close"),
            ],
        )

    monkeypatch.setattr(ArtifactStore, "close", close)
    report = a.run_assay(manifest=manifest, output=tmp_path / "run")
    assert len(attempts) == 1 and len(weights.scopes) == 1 and weights.closes == 1
    assert report.status == "failed" and report.schedules[0].child_index is None
    assert report.schedules[0].treatment.status == "complete"
    errors = [
        error
        for error in (report.primary_error, *report.cleanup_errors)
        if error is not None and error.stage == "child.publication"
    ]
    assert [error.kind for error in errors] == [
        "first-close",
        "interrupted",
        "last-close",
    ]
    child = tmp_path / "run" / "scopes" / "000" / "index.json"
    assert child.is_file()
    assert (child.parent / ".emend-terminal.json").read_bytes() == b" " * 1024
    assert a.inspect_report(report.artifacts)["status"] == "failed"
    prepared, _ = a.read_prepared_assay(manifest)
    with pytest.raises(a.AssayAdmissionError):
        a._check_simplification(prepared, report.artifacts)


def test_subtree_allowances_charge_siblings_and_failed_staging_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from emend._artifact_store import ArtifactStore

    manifest, weights, _ = prepared_run(tmp_path, monkeypatch)
    original_plan = a._schedule_plan
    original_publish = ArtifactStore.publish
    original_create = ArtifactStore.create_output
    allowances: list[int] = []
    used: list[int] = []
    stores: list[ArtifactStore] = []
    prerequisite = 0

    def schedule_plan(
        context: a.PreparedContext,
        schedule: a.Schedule,
        evidence: a.ExecutionEvidence,
        prepared: a.PreparedAssay,
        output: Path,
        *,
        artifact_limit: int,
        token_limit: int,
    ) -> s.StudyPlan:
        nonlocal prerequisite
        prerequisite = evidence.path.stat().st_size + sum(
            file.bytes for file in evidence.artifacts
        )
        local = sum(
            path.stat().st_size
            for path in output.parent.parent.rglob("*")
            if path.is_file()
        )
        assert (
            artifact_limit
            == evidence.resources.retained_artifact_bytes
            - prerequisite
            - local
            - a._ArtifactBudget.reserve_bytes
        )
        used.append(local)
        allowances.append(artifact_limit)
        return original_plan(
            context,
            schedule,
            evidence,
            prepared,
            output,
            artifact_limit=artifact_limit,
            token_limit=token_limit,
        )

    def create(
        cls: type[ArtifactStore],
        *,
        output: Path,
        total_limit: int,
        terminal_bytes: int,
        max_entries: int,
    ) -> ArtifactStore:
        store = original_create(
            output=output,
            total_limit=total_limit,
            terminal_bytes=terminal_bytes,
            max_entries=max_entries,
        )
        assert total_limit == allowances[-1]
        assert store.inventory().stored_bytes == terminal_bytes
        assert len(store._roots) == 1 and store._roots[0].path == output
        stores.append(store)
        return store

    def publish(
        store: ArtifactStore,
        name: str,
        payload: bytes,
        *,
        stored_limit: int,
        decoded_limit: int,
    ) -> object:
        if len(stores) == 3:
            import os

            def fail(*args: object, **kwargs: object) -> None:
                raise OSError("link")

            with monkeypatch.context() as patch:
                patch.setattr(os, "link", fail)
                return original_publish(
                    store,
                    name,
                    payload,
                    stored_limit=stored_limit,
                    decoded_limit=decoded_limit,
                )
        return original_publish(
            store, name, payload, stored_limit=stored_limit, decoded_limit=decoded_limit
        )

    monkeypatch.setattr(a, "_schedule_plan", schedule_plan)
    monkeypatch.setattr(ArtifactStore, "create_output", classmethod(create))
    monkeypatch.setattr(ArtifactStore, "publish", publish)
    report = a.run_assay(manifest=manifest, output=tmp_path / "run")
    assert report.status == "failed" and len(stores) == 3 and len(weights.scopes) == 3
    assert len(allowances) == 3 and allowances[0] > allowances[1] > allowances[2]
    retained = sum(
        path.stat().st_size for path in (tmp_path / "run").rglob("*") if path.is_file()
    )
    stages = list((tmp_path / "run" / "scopes" / "002").glob(".emend-stage-*"))
    assert len(stages) == 1 and stages[0].stat().st_size > 0
    budget = object.__new__(a._ArtifactBudget)
    budget.output = tmp_path / "run"
    budget.limit = a.ARTIFACT_CAP
    budget.prerequisite_bytes = prerequisite
    assert budget.used() == retained + prerequisite
    assert (
        budget.available_for_child()
        == a.ARTIFACT_CAP - retained - prerequisite - a._ArtifactBudget.reserve_bytes
    )
    assert a.inspect_report(report.artifacts)["status"] == "failed"
