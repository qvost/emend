"""Core-only complete CPU diagnostic controls. Scientific imports stay denied."""

from __future__ import annotations

import atexit
import copy
import importlib.abc
import json
import os
import random
import string
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest

_FORBIDDEN = (
    "torch",
    "fla",
    "triton",
    "tokenizers",
    "transformers",
    "safetensors",
    "numpy",
    "emend.backend",
)
_DENIALS: list[str] = []


class _CoreOnly(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path: object, target: object = None) -> None:
        if any(
            fullname == name or fullname.startswith(name + ".") for name in _FORBIDDEN
        ):
            _DENIALS.append(fullname)
            raise AssertionError("scientific import forbidden")


_guard = _CoreOnly()
sys.meta_path.insert(0, _guard)


def _assert_core_exit() -> None:
    assert not _DENIALS
    assert not any(name in sys.modules for name in _FORBIDDEN)


atexit.register(_assert_core_exit)

from emend import _artifact_codec as codec  # noqa: E402
from emend import _cpu_snapshot_artifacts as a  # noqa: E402
from emend import study as s  # noqa: E402
from emend._artifact_store import (  # noqa: E402
    ArtifactStore,
    ArtifactStoreError,
    FileIdentity,
    TerminalReason,
)
from emend._replay_origin import ReplayOrigin  # noqa: E402
from emend._study_artifacts import read_study_artifacts  # noqa: E402
from emend.context import (  # noqa: E402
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

if TYPE_CHECKING:
    from emend._cpu_snapshot_runtime import _CpuContextResult

LIMIT = 8 * 1024 * 1024


def _bytes(state: int = 0, readout: int = 0) -> dict[str, object]:
    return {"state": state, "readout": readout}


def _memory(inputs: int = 3) -> dict[str, object]:
    item: dict[str, object] = dict.fromkeys(a._MEMORY_KEYS.split(), 0)
    item.update(
        input_tokens=inputs,
        attempted_input_tokens=inputs,
        logical_input_tokens=inputs,
        logical_attempted_input_tokens=inputs,
        shared_weight_bytes=8,
        peak_owned_bytes=16,
        token_counts_exact=True,
        partial_reason=None,
        cuda_allocated_bytes=None,
        cuda_reserved_bytes=None,
        cuda_peak_allocated_bytes=None,
        cuda_peak_reserved_bytes=None,
        graph_intermediate_accounting="CPU storage only",
        preparation_events=[],
        execution_policy="eager-fixed-token-step-v1",
    )
    return item


def _cost(window: str, inputs: int | None = None) -> dict[str, object]:
    item = cast(
        dict[str, object],
        a._scalar(
            s.RuntimeCost(
                window,
                10,
                5,
                "complete",
                None,
                memory_reason=None if inputs is not None else "no allocation scope",
                input_tokens=inputs,
                attempted_input_tokens=inputs,
                emitted_tokens=0 if inputs is not None else None,
                token_coverage="complete" if inputs is not None else "unmeasured",
                token_reason=None if inputs is not None else "no allocation scope",
            )
        ),
    )
    item["memory"] = _memory(inputs or 0) if inputs is not None else None
    return item


def _copy() -> dict[str, object]:
    item: dict[str, object] = dict.fromkeys(a._COPY_KEYS.split(), 0)
    item.update(
        states=[], closed=True, errors=[], allocation_attempts=1, peak_owned_bytes=16
    )
    for key in (
        "allocation_attempted_bytes",
        "allocated_bytes",
        "copy_attempted_bytes",
        "copy_confirmed_bytes",
    ):
        item[key] = _bytes(12, 4)
    for key in ("copy_unknown_bytes", "live_bytes", "partial_bytes"):
        item[key] = _bytes()
    return item


def _operation(serial: int, origin: object, *, kind: str = "save") -> dict[str, object]:
    return {
        "serial": serial,
        "kind": kind,
        "origin": origin,
        "status": "released" if kind == "save" else "moved",
        "copy": _copy(),
        "transferred_bytes": _bytes() if kind == "save" else _bytes(12, 4),
        "windows_ns": [[kind, 1], ["release", 1]],
        "errors": [],
    }


def _imports(operations: list[dict[str, object]]) -> dict[str, object]:
    return {
        "operations": operations,
        "live_bytes": _bytes(),
        "partial_bytes": _bytes(),
        "transferred_bytes": _bytes(
            12 * sum(op["kind"] == "import" for op in operations),
            4 * sum(op["kind"] == "import" for op in operations),
        ),
        "peak_owned_bytes": 16,
        "closed": True,
        "errors": [],
    }


def _event(index: int, event: Ask | Delete) -> dict[str, object]:
    if isinstance(event, Delete):
        changed = event.request.prior != event.request.target
        result = s._EventResult(
            index,
            "delete",
            event.request.prior.id,
            event.request.target.id,
            event.request.prior.id,
            event.request.target.id,
            changed,
            "replay" if changed else "unchanged",
            "accepted" if changed else "unchanged",
            (),
        )
    else:
        result = s._EventResult(
            index,
            "ask",
            event.revision.id,
            event.revision.id,
            event.revision.id,
            event.revision.id,
            False,
            "query",
            "answered",
            (),
            answer=s._Answer(
                index,
                event.query.id,
                s._query_digest(event.query, _execution()),
                event.revision.id,
                (7,),
                "generation-bound",
                "complete",
            ),
        )
    return cast(dict[str, object], a._scalar(result))


def _execution() -> s.ExecutionPin:
    return s.ExecutionPin(
        s._MODEL,
        s._WEIGHTS,
        s._SOURCE,
        Digest("c" * 64),
        TokenizationPin(
            Digest("a" * 64), Digest("b" * 64), "piecewise-record-blocks-v1", 1
        ),
        Digest("d" * 64),
        Digest("e" * 64),
        2,
        32000,
    )


class Fixture:
    def __init__(self, path: Path, *, repeated: bool = False) -> None:
        self.source = SealedSource.seal(
            prefix=(1,),
            records=(TokenRecord(RecordId("r"), (5, 6)),),
            tokenization=_execution().tokenization,
        )
        deletion = self.source.delete(self.source.base, frozenset({RecordId("r")}))
        noop = self.source.delete(deletion.target, frozenset({RecordId("r")}))
        workload = Workload(
            (Delete(deletion), Delete(noop), Ask(deletion.target, Query("q", (20,), 1)))
        )
        self.workloads: tuple[tuple[str, Workload], ...] = (
            (("one", workload), ("two", workload)) if repeated else (("one", workload),)
        )
        self.plan = s.StudyPlan(
            _execution(),
            s.EvaluationPlan(
                (s.ReferenceAnswer(deletion.target.id, "q", (7,), "answer"),),
                Digest("d" * 64),
                Digest("e" * 64),
                Digest("f" * 64),
            ),
            s.ResourceLimits(1 << 50, 1, LIMIT, 1000),
            s.policy_digest(s._MEASUREMENT),
            s.policy_digest(s._FAILURE),
            s.policy_digest(s._FALLBACK),
            path / "missing" / "output",
            path / "missing",
        )
        self.attestation = b"raw CPU identity\x00not necessarily JSON"
        self.manifest = a._manifest(
            self.source, self.workloads, self.plan, self.attestation
        )
        requests = a._canonical_requests(self.manifest, self.source, self.workloads)
        operations: list[dict[str, object]] = []
        scopes: list[dict[str, object]] = []
        observations: list[dict[str, object]] = []
        treatments: list[dict[str, object]] = []
        published: list[object] = []
        for i, request in enumerate(requests):
            request.update(
                status="complete",
                lookup="miss" if i < 2 else "hit",
                saved_by=None if i < 2 else i - 2,
            )
            operations.append(
                _operation(i, request["origin"], kind="save" if i < 2 else "import")
            )
            if i < 2:
                published.append(request["origin"])
        offset = 0
        for i, (name, wl) in enumerate(self.workloads):
            inputs = 5 if i == 0 else 1
            mem = _memory(inputs)
            imports = _imports(operations[i * 2 : i * 2 + 2])
            scopes.append(
                {
                    "workload": name,
                    "imports": imports,
                    "final_memory": mem,
                    "token_offset": offset,
                    "final_attempted_input_tokens": inputs,
                }
            )
            offset += inputs
            treatments.append(
                {
                    "id": name,
                    "setup_status": "succeeded",
                    "final_revision": deletion.target.id,
                    "workload_complete": True,
                    "teardown_complete": True,
                    "status": "complete",
                    "setup_attempts": [],
                    "teardown_attempts": [],
                    "events": [_event(j, e) for j, e in enumerate(wl.events)],
                    "primary_error": None,
                    "cleanup_errors": [],
                    "workload_cost": _cost("workload", inputs),
                    "teardown_cost": _cost("teardown", 0),
                    "workload_plus_teardown": _cost("workload-plus-teardown", inputs),
                }
            )
            combined = cast(dict[str, object], treatments[-1]["workload_plus_teardown"])
            combined.update(wall_ns=20, cpu_ns=10)
        observations.append(
            {
                "stage": "cpu-context.closed",
                "scopes": [
                    {
                        "workload": row["workload"],
                        "imports": row["imports"],
                        "memory": row["final_memory"],
                    }
                    for row in scopes
                ],
                "context_bytes": _bytes(),
                "context_partial_bytes": _bytes(),
                "source_leases": 0,
                "lent_copies": 0,
                "scope_state_bytes": 0,
                "scope_readout_bytes": 0,
                "shared_weight_bytes": 8,
                "mutable_payload_bytes": 0,
                "total_owned_bytes": 8,
            }
        )
        mrows = a._rows(self.manifest["workloads"])
        self.result: dict[str, object] = {
            key: self.manifest[key]
            for key in (
                "mechanism",
                "mechanism_identity",
                "scientific_eligible",
                "source_id",
                "execution_pin_sha256",
                "attestation_sha256",
            )
        }
        self.result.update(
            workload_digests=[[r["name"], r["workload_digest"]] for r in mrows],
            manifest_digests=[[r["name"], r["child_manifest_digest"]] for r in mrows],
            treatments=treatments,
            requests=requests,
            context_ledger={
                "operations": operations,
                "live_revisions": [],
                "live_bytes": _bytes(),
                "partial_bytes": _bytes(),
                "peak_owned_bytes": 32,
                "source_leases": 0,
                "lent_copies": 0,
                "closed": True,
                "errors": [],
            },
            scope_ledgers=scopes,
            observations=observations,
            observed_peak_owned_bytes=8,
            published_origins=published,
            physical_closed=True,
            status="complete",
            primary_error=None,
            cleanup_errors=[],
            exceptions=[],
            context_cost=_cost("cpu-context"),
            context_close_cost=_cost("cpu-context-close"),
            attempted_input_tokens=offset,
            observed_attempted_input_lower_bound=offset,
        )

    def prepare(self, **overrides: object) -> a.PreparedCpuSnapshotArtifacts:
        values: dict[str, object] = dict(
            source=self.source,
            workloads=self.workloads,
            plan=self.plan,
            attestation=self.attestation,
            result=cast("_CpuContextResult", _runtime(self.result)),
            stored_limit=LIMIT,
            decoded_limit=LIMIT,
        )
        values.update(overrides)
        return a.prepare_cpu_snapshot_artifacts(**values)  # type: ignore[arg-type]

    def fail(self) -> None:
        self.result.update(
            status="failed",
            primary_error={
                "kind": "backend",
                "stage": "treatment",
                "error_type": "RuntimeError",
                "message": "secret raw text",
            },
        )


def _runtime(value: object) -> object:
    if isinstance(value, dict):
        item = cast(dict[str, object], value)
        if set(item) == set(a._COST_KEYS.split()):
            fields = {key: _runtime(v) for key, v in item.items()}
            return SimpleNamespace(**fields)
        if set(item) == set(a._COPY_KEYS.split()):
            fields = {key: _runtime(v) for key, v in item.items()}
            fields["states"] = tuple(
                SimpleNamespace(value=v) for v in a._arr(item["states"])
            )
            return SimpleNamespace(**fields)
        if set(item) == {
            "source_id",
            "revision_id",
            "cursor",
            "tokens_sha256",
            "execution_pin_sha256",
            "attestation_sha256",
        }:
            return ReplayOrigin(**item)  # type: ignore[arg-type]
        return SimpleNamespace(**{key: _runtime(v) for key, v in item.items()})
    if isinstance(value, list):
        return tuple(_runtime(v) for v in value)
    return value


@pytest.fixture(autouse=True)
def _deny_lifetime() -> None:
    _assert_core_exit()


def test_complete_roundtrip_and_inert_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = Fixture(tmp_path, repeated=True)
    prepared = fixture.prepare()
    publication = a.publish_cpu_snapshot_artifacts(
        prepared, output=tmp_path / "complete", total_limit=prepared.required_peak_bytes
    )
    assert publication.payloads_and_index_published and publication.store_closed
    monkeypatch.setattr(
        s, "_admit", lambda *args, **kw: pytest.fail("filesystem admission called")
    )
    monkeypatch.setattr(
        Path, "resolve", lambda *args, **kw: pytest.fail("recorded path resolved")
    )
    read = a.read_cpu_snapshot_artifacts(
        tmp_path / "complete" / "index.json", stored_limit=LIMIT, decoded_limit=LIMIT
    )
    assert (read.manifest, read.attestation, read.report, read.index) == (
        prepared.manifest,
        prepared.attestation,
        prepared.report,
        prepared.index,
    )
    assert read.files == publication.files and len(read.files) == 5
    for file in read.files:
        assert file.stored == a._identity(Path(file.path).read_bytes())
    with pytest.raises(ValueError):
        read_study_artifacts(
            tmp_path / "complete" / "index.json",
            stored_limit=LIMIT,
            decoded_limit=LIMIT,
        )


def test_failed_false_closure_and_nullable_counts_roundtrip(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path)
    fixture.fail()
    fixture.result.update(physical_closed=False, attempted_input_tokens=None)
    row = a._rows(fixture.result["scope_ledgers"])[0]
    row["final_memory"] = None
    row["final_attempted_input_tokens"] = None
    fixture.result["observed_attempted_input_lower_bound"] = 0
    prepared = fixture.prepare()
    a.publish_cpu_snapshot_artifacts(
        prepared, output=tmp_path / "failed", total_limit=prepared.required_peak_bytes
    )
    read = a.read_cpu_snapshot_artifacts(
        tmp_path / "failed" / "index.json", stored_limit=LIMIT, decoded_limit=LIMIT
    )
    result = a._obj(a._load(read.report)["result"])
    assert result["status"] == "failed" and result["physical_closed"] is False
    assert result["attempted_input_tokens"] is None
    assert "secret raw text" not in read.report.decode()


def _mutate_result(fixture: Fixture, mode: str) -> None:
    result = fixture.result
    req = a._rows(result["requests"])
    ledger = a._obj(result["context_ledger"])
    op = a._rows(ledger["operations"])[0]
    cp = a._obj(op["copy"])
    obs = a._rows(result["observations"])[0]
    memory = a._obj(a._rows(obs["scopes"])[0]["memory"])
    event = a._rows(a._rows(result["treatments"])[0]["events"])[0]
    if mode == "invent-hit":
        req[0].update(lookup="hit", saved_by=0)
    elif mode == "wrong-ancestry":
        req[2]["saved_by"] = 1
    elif mode == "omit-request":
        a._arr(result["requests"]).pop()
    elif mode == "reorder-request":
        result["requests"] = list(reversed(req))
    elif mode == "noop-drift":
        req[1]["event_index"] = 1
    elif mode == "origin":
        a._obj(req[0]["origin"])["tokens_sha256"] = "f" * 64
    elif mode == "represented":
        req[0]["represented_tokens"] = 1
    elif mode == "false-closure":
        a._obj(a._rows(obs["scopes"])[0]["imports"])["closed"] = False
    elif mode == "missing-final-scope":
        a._rows(obs["scopes"]).pop()
        obs["scopes"] = []
    elif mode == "closed-context":
        ledger["closed"] = False
    elif mode == "missing-close-observation":
        obs["stage"] = "scope.final"
    elif mode == "peak":
        result["observed_peak_owned_bytes"] = 9
    elif mode == "observation-total":
        obs["total_owned_bytes"] = 9
    elif mode == "copy-unknown":
        cp["copy_unknown_bytes"] = _bytes(1)
    elif mode == "copy-partial":
        cp["partial_bytes"] = _bytes(1)
    elif mode == "copy-model-input":
        cp["model_inputs"] = 1
    elif mode == "cuda":
        memory["cuda_allocated_bytes"] = 0
    elif mode == "input-arithmetic":
        memory["input_tokens"] = 6
    elif mode == "logical-arithmetic":
        memory["logical_input_tokens"] = 0
    elif mode == "aggregate":
        result["attempted_input_tokens"] = 100
    elif mode == "offset":
        a._rows(result["scope_ledgers"])[1]["token_offset"] = 0
    elif mode == "revision":
        event["accepted_after"] = fixture.source.base.id
    elif mode == "source":
        result["source_id"] = "e" * 64
    elif mode == "execution":
        result["execution_pin_sha256"] = "e" * 64
    elif mode == "child":
        a._arr(a._arr(result["manifest_digests"])[0])[1] = "e" * 64
    elif mode == "operation-conflict":
        early = copy.deepcopy(obs)
        early["stage"] = "scope.final"
        a._rows(a._obj(a._rows(early["scopes"])[0]["imports"])["operations"])[0][
            "kind"
        ] = "import"
        result["observations"] = [early, obs]
    elif mode == "duplicate-operation":
        a._arr(ledger["operations"]).append(copy.deepcopy(op))
    elif mode == "omitted-final-operation":
        a._arr(ledger["operations"]).pop()
    elif mode == "double-cost":
        a._obj(a._rows(result["treatments"])[0]["workload_plus_teardown"])[
            "wall_ns"
        ] = 30
    elif mode == "bool-int":
        cp["allocation_attempts"] = True
    else:
        raise AssertionError(mode)


@pytest.mark.parametrize(
    "mode",
    [
        "invent-hit",
        "wrong-ancestry",
        "omit-request",
        "reorder-request",
        "noop-drift",
        "origin",
        "represented",
        "false-closure",
        "missing-final-scope",
        "closed-context",
        "missing-close-observation",
        "peak",
        "observation-total",
        "copy-unknown",
        "copy-partial",
        "copy-model-input",
        "cuda",
        "input-arithmetic",
        "logical-arithmetic",
        "aggregate",
        "offset",
        "revision",
        "source",
        "execution",
        "child",
        "operation-conflict",
        "duplicate-operation",
        "omitted-final-operation",
        "double-cost",
        "bool-int",
    ],
)
def test_semantic_tampering_rejected(tmp_path: Path, mode: str) -> None:
    fixture = Fixture(tmp_path, repeated=True)
    _mutate_result(fixture, mode)
    with pytest.raises(a.CpuSnapshotProfileError) as caught:
        fixture.prepare()
    assert caught.value.result is not None and caught.value.original is not None


def _sanitized_failure() -> dict[str, object]:
    return {
        "kind": "backend",
        "stage": "treatment",
        "error_type": "RuntimeError",
        "message": a._OMITTED,
    }


def test_exception_occurrences_static_signed_leaves(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path)
    fixture.fail()

    class SecretError(RuntimeError):
        kind = "private-environment-value"

        def __str__(self) -> str:
            raise AssertionError("text conversion")

        def __repr__(self) -> str:
            raise AssertionError("repr conversion")

    error = SecretError("secret path")
    error.partial_tokens = (-7, 999999)  # type: ignore[attr-defined]
    interrupted = KeyboardInterrupt("secret interrupt")
    interrupted.partial_tokens = (-1, 40000, 9)  # type: ignore[attr-defined]
    wrapped = RuntimeError("secret wrapper")
    wrapped.__cause__ = BaseExceptionGroup("secret group", [error, interrupted, error])
    original = BaseExceptionGroup("outer", [wrapped, error])
    runtime = cast(SimpleNamespace, _runtime(fixture.result))
    exception = SimpleNamespace(
        stage="treatment",
        original=original,
        errors=(s._Error("secret kind", "treatment", "SecretError", "secret"),) * 4,
        partial_tokens=(-7, 999999),
    )
    runtime.exceptions = (exception, exception)
    prepared = fixture.prepare(result=runtime)
    result = a._obj(a._load(prepared.report)["result"])
    exceptions = a._rows(result["exceptions"])
    assert len(exceptions) == 2
    for item in exceptions:
        leaves = a._rows(item["original"])
        assert [leaf["partial_tokens"] for leaf in leaves] == [
            [-7, 999999],
            [-1, 40000, 9],
            [-7, 999999],
            [-7, 999999],
        ]
        assert len(a._arr(item["errors"])) == 4
        assert item["partial_tokens"] == [-7, 999999]
        assert leaves[0]["error_type"] == "other"
    assert b"secret" not in prepared.report and b"SecretError" not in prepared.report
    assert runtime.exceptions[0].original is original


def test_static_descriptor_rejects_without_execution(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path)
    fixture.fail()
    accessed: list[bool] = []

    class BadPartial(RuntimeError):
        @property
        def partial_tokens(self) -> tuple[int, ...]:
            accessed.append(True)
            raise AssertionError("property executed")

    runtime = cast(SimpleNamespace, _runtime(fixture.result))
    original = BadPartial()
    runtime.exceptions = (
        SimpleNamespace(
            stage="treatment", original=original, errors=(), partial_tokens=None
        ),
    )
    with pytest.raises(a.CpuSnapshotProfileError) as caught:
        fixture.prepare(result=runtime)
    assert not accessed and cast(object, caught.value.result) is runtime


def test_failed_earlier_scope_ledger_final_observation_closes(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path)
    fixture.fail()
    row = a._rows(fixture.result["scope_ledgers"])[0]
    earlier = copy.deepcopy(a._obj(row["imports"]))
    earlier.update(closed=False, live_bytes=_bytes(1), partial_bytes=_bytes(1))
    row["imports"] = earlier
    fixture.prepare()
    fixture.result["scope_ledgers"] = []
    fixture.result["attempted_input_tokens"] = None
    fixture.result["observed_attempted_input_lower_bound"] = 0
    fixture.prepare()


def test_no_opened_scope_admitted_factory_failure(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path)
    fixture.fail()
    fixture.result["treatments"] = [
        a._scalar(
            s._skipped_treatment("one", fixture.workloads[0][1], "factory failure")
        )
    ]
    for row in a._rows(fixture.result["requests"]):
        row.update(status="skipped", lookup=None, saved_by=None)
    fixture.result.update(
        published_origins=[],
        scope_ledgers=[],
        attempted_input_tokens=0,
        observed_attempted_input_lower_bound=0,
    )
    a._obj(fixture.result["context_ledger"]).update(operations=[], peak_owned_bytes=0)
    a._rows(fixture.result["observations"])[0]["scopes"] = []
    fixture.prepare()


@pytest.mark.parametrize(
    "profile", ["raw-attestation", "compressible-report", "entropy-report"]
)
def test_exact_reservation_store_boundary(tmp_path: Path, profile: str) -> None:
    fixture = Fixture(tmp_path)
    fixture.attestation = (
        b"x" * 50000 if profile == "raw-attestation" else b"raw CPU identity"
    )
    if profile != "raw-attestation":
        alphabet = (
            string.ascii_letters + string.digits + "!#$%&()*+,-./:;<=>?@[]^_`{|}~"
        )
        reason = (
            "x" * 512000
            if profile == "compressible-report"
            else "".join(random.Random(20261213).choices(alphabet, k=512000))
        )
        a._obj(fixture.result["context_cost"])["memory_reason"] = reason
    fixture.manifest = a._manifest(
        fixture.source, fixture.workloads, fixture.plan, fixture.attestation
    )
    # Rebind all origins and parent bytes after changing raw attestation.
    old = fixture.result["attestation_sha256"]
    raw = fixture.manifest["attestation_sha256"]
    text = s._encode(fixture.result).replace(
        cast(str, old).encode(), cast(str, raw).encode()
    )
    fixture.result = a._load(text)
    for key in ("mechanism_identity", "manifest_digests"):
        fixture.result[key] = (
            fixture.manifest[key]
            if key == "mechanism_identity"
            else [
                [r["name"], r["child_manifest_digest"]]
                for r in a._rows(fixture.manifest["workloads"])
            ]
        )
    prepared = fixture.prepare()
    if profile == "entropy-report":
        assert len(prepared.encoded_report) > len(prepared.report) * 3 // 4
    elif profile == "compressible-report":
        assert len(prepared.encoded_report) < len(prepared.report) // 10
    with pytest.raises(a.CpuSnapshotPublicationError):
        a.publish_cpu_snapshot_artifacts(
            prepared,
            output=tmp_path / "below",
            total_limit=prepared.required_peak_bytes - 1,
        )
    assert not (tmp_path / "below").exists()
    ok = a.publish_cpu_snapshot_artifacts(
        prepared, output=tmp_path / "exact", total_limit=prepared.required_peak_bytes
    )
    assert ok.store_closed
    payloads = (
        prepared.manifest,
        prepared.attestation,
        prepared.encoded_report,
        prepared.index,
    )
    prior, peaks = 0, []
    for payload in payloads:
        peaks.append(a.TERMINAL_BYTES + prior + 2 * len(payload))
        prior += len(payload)
    failure_stage = peaks.index(max(peaks))
    if profile == "entropy-report":
        assert failure_stage == 2
    for entries, limit, stage in (
        (6, prepared.required_peak_bytes - 1, failure_stage),
        (5, prepared.required_peak_bytes, 3),
    ):
        path = tmp_path / f"direct-{entries}"
        store = ArtifactStore.create_output(
            output=path, total_limit=limit, terminal_bytes=1024, max_entries=entries
        )
        attempted = -1
        try:
            with pytest.raises(ArtifactStoreError):
                for position, (name, payload) in enumerate(
                    zip(a._NAMES, payloads, strict=True)
                ):
                    attempted = position
                    store.publish_raw(name, payload, stored_limit=len(payload))
            assert attempted == stage
            store.terminal(
                s._terminal_reason(ArtifactStoreError("capacity_exceeded", "capacity"))
            )
        finally:
            store.close()
        assert (
            json.loads((path / a._TERMINAL).read_bytes())["evidence_complete"] is False
        )


@pytest.mark.parametrize(
    "field",
    [
        "identities",
        "decoded_identity",
        "required_peak_bytes",
        "required_entries",
        "index",
        "encoded_report",
    ],
)
def test_prepared_mutations_rejected_before_store(tmp_path: Path, field: str) -> None:
    prepared = Fixture(tmp_path).prepare()
    changes: dict[str, object] = {
        "identities": (*prepared.identities[:4], a._identity(b"wrong")),
        "decoded_identity": a._identity(b"wrong"),
        "required_peak_bytes": prepared.required_peak_bytes - 1,
        "required_entries": 5,
        "index": prepared.index + b" ",
        "encoded_report": prepared.encoded_report + b"x",
    }
    invalid = replace(prepared, **{field: changes[field]})  # type: ignore[arg-type]
    with pytest.raises(a.CpuSnapshotPublicationError) as caught:
        a.publish_cpu_snapshot_artifacts(
            invalid, output=tmp_path / "invalid", total_limit=LIMIT
        )
    assert caught.value.prepared is invalid and not (tmp_path / "invalid").exists()


def test_complete_oversize_and_recursion_preserve_result(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path)
    fixture.fail()
    fixture.result["cleanup_errors"] = [dict(_sanitized_failure()) for _ in range(2000)]
    with pytest.raises(a.CpuSnapshotProfileError) as caught:
        fixture.prepare(decoded_limit=1000)
    assert caught.value.result is not None
    assert not list(tmp_path.iterdir())
    with pytest.raises(RecursionError):
        a._load(b'{"nested":' + b"[" * 2000 + b"0" + b"]" * 2000 + b"}")


def _rewrite(
    path: Path, name: str, payload: bytes, *, decoded: bytes | None = None
) -> None:
    (path / name).write_bytes(payload)
    index = a._load((path / "index.json").read_bytes())
    for row in a._rows(index["files"]):
        if row["path"] == name:
            identity = a._identity(payload)
            row.update(bytes=identity.bytes, sha256=identity.sha256)
            if decoded is not None:
                row["decoded"] = a._identity_object(a._identity(decoded))
    (path / "index.json").write_bytes(s._encode(index))


@pytest.mark.parametrize(
    "mode",
    [
        "duplicate",
        "noncanonical",
        "unknown",
        "nan",
        "schema",
        "traversal",
        "index-cap",
        "decode-cap",
        "stored-cap",
        "malformed-codec",
        "symlink",
        "fifo",
        "terminal",
        "rehash-parent",
        "rehash-source",
        "rehash-plan",
        "semantic-report",
        "recursion",
    ],
)
def test_reader_corruption_controls(tmp_path: Path, mode: str) -> None:
    prepared = Fixture(tmp_path).prepare()
    path = tmp_path / "out"
    a.publish_cpu_snapshot_artifacts(
        prepared, output=path, total_limit=prepared.required_peak_bytes
    )
    stored, decoded = LIMIT, LIMIT
    index_path = path / "index.json"
    item = a._load(prepared.index)
    if mode == "duplicate":
        index_path.write_bytes(
            prepared.index[:-1] + b',"mechanism":"cpu-causal-snapshots-v1"}'
        )
    elif mode == "noncanonical":
        index_path.write_bytes(json.dumps(item).encode())
    elif mode == "unknown":
        item["unknown"] = 0
        index_path.write_bytes(s._encode(item))
    elif mode == "nan":
        index_path.write_bytes(prepared.index[:-1] + b',"unknown":NaN}')
    elif mode == "schema":
        item["schema_version"] = "emend-cpu-snapshot-index-v2"
        index_path.write_bytes(s._encode(item))
    elif mode == "traversal":
        a._rows(item["files"])[0]["path"] = "../manifest.json"
        index_path.write_bytes(s._encode(item))
    elif mode == "index-cap":
        index_path.write_bytes(b" " * (a.INDEX_LIMIT + 1))
    elif mode == "decode-cap":
        decoded = len(prepared.report) - 1
    elif mode == "stored-cap":
        stored = sum(identity.bytes for identity in prepared.identities) - 1
    elif mode == "malformed-codec":
        _rewrite(path, "report.emend", b"malformed")
    elif mode in ("symlink", "fifo"):
        (path / "execution.bin").unlink()
        if mode == "symlink":
            (tmp_path / "raw").write_bytes(prepared.attestation)
            (path / "execution.bin").symlink_to(tmp_path / "raw")
        else:
            os.mkfifo(path / "execution.bin")
    elif mode == "terminal":
        _rewrite(path, a._TERMINAL, b"x" * 1024)
    elif mode.startswith("rehash"):
        manifest = a._load(prepared.manifest)
        if mode == "rehash-parent":
            manifest["mechanism_identity"] = "f" * 64
        elif mode == "rehash-source":
            a._obj(manifest["source"])["_id"] = "f" * 64
        else:
            a._obj(a._obj(manifest["plan"])["execution"])["vocabulary_size"] = True
        _rewrite(path, "manifest.json", s._encode(manifest))
    elif mode == "semantic-report":
        report = a._load(prepared.report)
        a._rows(a._obj(report["result"])["requests"])[0]["lookup"] = "hit"
        raw = s._encode(report)
        encoded = codec.encode_artifact(raw, stored_limit=LIMIT, decoded_limit=LIMIT)
        _rewrite(path, "report.emend", encoded, decoded=raw)
    else:
        index_path.write_bytes(b'{"nested":' + b"[" * 2000 + b"0" + b"]" * 2000 + b"}")
    with pytest.raises(a.CpuSnapshotProfileError) as caught:
        a.read_cpu_snapshot_artifacts(
            index_path, stored_limit=stored, decoded_limit=decoded
        )
    if mode == "recursion":
        assert caught.value.category == "recursion"


def test_combined_write_terminal_and_close_faults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepared = Fixture(tmp_path).prepare()

    write = OSError("write original")
    terminal = OSError("terminal original")
    closes = [OSError("close 1"), OSError("close 2"), OSError("close 3")]
    original_publish = ArtifactStore.publish_raw
    original_terminal = ArtifactStore.terminal
    original_close = ArtifactStore.close
    os_close = os.close
    attempted: list[int] = []

    def fail_publish(
        store: ArtifactStore, name: str, payload: bytes, *, stored_limit: int
    ) -> FileIdentity:
        raise write

    def fail_terminal(store: ArtifactStore, reason: TerminalReason) -> FileIdentity:
        raise terminal

    def fail_close(store: ArtifactStore) -> None:
        descriptors = {
            store._terminal_fd,
            store._output_fd,
            *(r.descriptor for r in store._roots),
        }

        def closing(fd: int) -> None:
            os_close(fd)
            if fd in descriptors:
                attempted.append(fd)
                raise closes[len(attempted) - 1]

        with monkeypatch.context() as local:
            local.setattr(os, "close", closing)
            original_close(store)

    monkeypatch.setattr(ArtifactStore, "publish_raw", fail_publish)
    monkeypatch.setattr(ArtifactStore, "terminal", fail_terminal)
    monkeypatch.setattr(ArtifactStore, "close", fail_close)
    with pytest.raises(a.CpuSnapshotPublicationError) as caught:
        a.publish_cpu_snapshot_artifacts(
            prepared,
            output=tmp_path / "broken",
            total_limit=prepared.required_peak_bytes,
        )
    error = caught.value
    assert error.causes[:2] == (write, terminal) and len(error.causes) == 3
    assert error.causes[2].__cause__ is not None and len(attempted) == 3
    assert isinstance(error.causes[2].__cause__, BaseExceptionGroup)
    assert error.causes[2].__cause__.exceptions == tuple(closes)
    assert error.prepared is prepared and error.result is prepared.result
    assert (
        not error.publication.payloads_and_index_published
        and not error.publication.store_closed
    )
    monkeypatch.setattr(ArtifactStore, "publish_raw", original_publish)
    monkeypatch.setattr(ArtifactStore, "terminal", original_terminal)


def test_close_fault_after_index_retains_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepared = Fixture(tmp_path).prepare()
    close = ArtifactStore.close
    marker = OSError("final close")

    def failed(store: ArtifactStore) -> None:
        close(store)
        raise marker

    monkeypatch.setattr(ArtifactStore, "close", failed)
    with pytest.raises(a.CpuSnapshotPublicationError) as caught:
        a.publish_cpu_snapshot_artifacts(
            prepared,
            output=tmp_path / "closed",
            total_limit=prepared.required_peak_bytes,
        )
    assert caught.value.causes == (marker,)
    assert caught.value.publication.payloads_and_index_published
    assert not caught.value.publication.store_closed
    read = a.read_cpu_snapshot_artifacts(
        tmp_path / "closed" / "index.json", stored_limit=LIMIT, decoded_limit=LIMIT
    )
    assert read.report == prepared.report


def test_core_subprocess_denial_lifetime(tmp_path: Path) -> None:
    prepared = Fixture(tmp_path).prepare()
    a.publish_cpu_snapshot_artifacts(
        prepared,
        output=tmp_path / "subprocess",
        total_limit=prepared.required_peak_bytes,
    )
    code = """import runpy, sys
scope = runpy.run_path(sys.argv[1])
a = scope['a']
a.read_cpu_snapshot_artifacts(scope['Path'](sys.argv[2]), stored_limit=8*1024*1024, decoded_limit=8*1024*1024)
scope['_assert_core_exit']()
print('core-only read verified')
"""
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            str(Path(__file__).absolute()),
            str(tmp_path / "subprocess" / "index.json"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "core-only read verified"


@pytest.mark.parametrize(
    "case",
    [
        "failed-hit-no-ancestry",
        "failed-before-lookup",
        "complete-before-adoption",
        "missing-final-ledger",
        "failed-oversized-overlap",
        "inexact-counter",
    ],
)
def test_honest_failed_boundaries(tmp_path: Path, case: str) -> None:
    fixture = Fixture(tmp_path, repeated=True)
    fixture.fail()
    requests = a._rows(fixture.result["requests"])
    treatments = a._rows(fixture.result["treatments"])
    if case in (
        "failed-hit-no-ancestry",
        "failed-before-lookup",
        "complete-before-adoption",
    ):
        target_workload = fixture.workloads[1][1]
        failed = a._obj(
            a._scalar(s._skipped_treatment("two", target_workload, "interrupted"))
        )
        failed.update(
            status="failed",
            setup_status="failed",
            primary_error=_sanitized_failure(),
            final_revision=None,
            teardown_complete=True,
        )
        treatments[1].update(failed)
        requests[2].update(
            status="failed",
            lookup="hit" if case == "failed-hit-no-ancestry" else None,
            saved_by=None,
        )
        requests[3].update(status="skipped", lookup=None, saved_by=None)
        if case == "complete-before-adoption":
            requests[2].update(status="complete", lookup="hit", saved_by=0)
        ledger = a._obj(fixture.result["context_ledger"])
        ops = a._rows(ledger["operations"])
        ledger["operations"] = (
            ops[:3] if case == "complete-before-adoption" else ops[:2]
        )
        obs_scope = a._rows(a._rows(fixture.result["observations"])[0]["scopes"])[1]
        obs_scope["imports"] = _imports(a._rows(ledger["operations"])[2:])
        a._rows(fixture.result["scope_ledgers"])[1]["imports"] = obs_scope["imports"]
    elif case == "missing-final-ledger":
        fixture.result["context_ledger"] = None
        fixture.result["physical_closed"] = False
    elif case == "inexact-counter":
        scope = a._rows(fixture.result["scope_ledgers"])[0]
        memory = copy.deepcopy(a._obj(scope["final_memory"]))
        memory.update(
            token_counts_exact=False,
            partial_reason="backend reports incomplete token accounting",
        )
        scope["final_memory"] = memory
        fixture.result["attempted_input_tokens"] = None
    else:
        fixture = Fixture(tmp_path)
        fixture.fail()
        ledger = a._obj(fixture.result["context_ledger"])
        op = a._rows(ledger["operations"])[0]
        cp = a._obj(op["copy"])
        cp["allocated_bytes"] = _bytes(100, 40)
        cp["peak_owned_bytes"] = 140
        error = {"stage": "stage", "kind": "PayloadError", "message": a._OMITTED}
        cp["errors"] = [error]
        op.update(status="failed", errors=[error])
        ledger.update(
            operations=[op],
            errors=[error],
            live_revisions=[a._obj(op["origin"])["revision_id"]],
        )
        requests = a._rows(fixture.result["requests"])
        requests[0]["status"] = "failed"
        requests[1].update(status="skipped", lookup=None)
        fixture.result["published_origins"] = []
        treatment = a._obj(
            a._scalar(
                s._skipped_treatment("one", fixture.workloads[0][1], "setup failed")
            )
        )
        treatment.update(
            status="failed", setup_status="failed", primary_error=_sanitized_failure()
        )
        fixture.result["treatments"] = [treatment]
        imports = _imports([op])
        imports["errors"] = [error]
        a._rows(fixture.result["scope_ledgers"])[0]["imports"] = imports
        a._rows(a._rows(fixture.result["observations"])[0]["scopes"])[0]["imports"] = (
            imports
        )
        # Union storage may be smaller than the sum of overlapping operation storage.
        ledger["peak_owned_bytes"] = 1
    fixture.prepare()


def test_operation_counters_cannot_decrease_in_observation_order(
    tmp_path: Path,
) -> None:
    fixture = Fixture(tmp_path)
    final = a._rows(fixture.result["observations"])[0]
    before = copy.deepcopy(final)
    before["stage"] = "scope.final"
    first_copy = a._obj(
        a._rows(a._obj(a._rows(before["scopes"])[0]["imports"])["operations"])[0][
            "copy"
        ]
    )
    first_copy["allocation_attempts"] = 2
    fixture.result["observations"] = [before, final]
    with pytest.raises(a.CpuSnapshotProfileError):
        fixture.prepare()


def test_error_and_observation_oversize_remain_complete(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path)
    fixture.fail()
    final = a._rows(fixture.result["observations"])[0]
    fixture.result["observations"] = [copy.deepcopy(final) for _ in range(40)]
    with pytest.raises(a.CpuSnapshotProfileError) as caught:
        fixture.prepare(decoded_limit=1000)
    assert caught.value.result is not None
    assert len(caught.value.result.observations) == 40


def test_existing_recorded_paths_are_inert(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path)
    fixture.plan.output.mkdir(parents=True)
    # Admission's live output check would reject this path. Persistence must not.
    prepared = fixture.prepare()
    a.publish_cpu_snapshot_artifacts(
        prepared, output=tmp_path / "stored", total_limit=prepared.required_peak_bytes
    )
    a.read_cpu_snapshot_artifacts(
        tmp_path / "stored" / "index.json", stored_limit=LIMIT, decoded_limit=LIMIT
    )


def test_final_counter_cannot_discard_observed_inputs(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path)
    final = a._rows(fixture.result["scope_ledgers"])[0]
    memory = copy.deepcopy(a._obj(final["final_memory"]))
    for field in (
        "input_tokens",
        "attempted_input_tokens",
        "logical_input_tokens",
        "logical_attempted_input_tokens",
    ):
        memory[field] = 0
    final.update(final_memory=memory, final_attempted_input_tokens=0)
    fixture.result.update(
        attempted_input_tokens=0, observed_attempted_input_lower_bound=0
    )
    with pytest.raises(a.CpuSnapshotProfileError):
        fixture.prepare()


def test_operation_serials_follow_canonical_request_order(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path)
    ledger = a._obj(fixture.result["context_ledger"])
    operations = a._rows(ledger["operations"])
    reordered = [copy.deepcopy(operations[1]), copy.deepcopy(operations[0])]
    for serial, operation in enumerate(reordered):
        operation["serial"] = serial
    ledger["operations"] = reordered
    for row in a._rows(fixture.result["scope_ledgers"]):
        a._obj(row["imports"])["operations"] = reordered
    for observation in a._rows(fixture.result["observations"]):
        for row in a._rows(observation["scopes"]):
            a._obj(row["imports"])["operations"] = reordered
    with pytest.raises(a.CpuSnapshotProfileError):
        fixture.prepare()


def test_failed_setup_cannot_demand_later_deletion(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path)
    fixture.fail()
    treatment = a._obj(
        a._scalar(s._skipped_treatment("one", fixture.workloads[0][1], "setup failed"))
    )
    treatment.update(
        status="failed", setup_status="failed", primary_error=_sanitized_failure()
    )
    fixture.result["treatments"] = [treatment]
    with pytest.raises(a.CpuSnapshotProfileError):
        fixture.prepare()


def test_request_origin_rejects_boolean_cursor(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path)
    prepared = fixture.prepare()
    output = tmp_path / "boolean-origin"
    a.publish_cpu_snapshot_artifacts(
        prepared, output=output, total_limit=prepared.required_peak_bytes
    )
    report = a._load(prepared.report)
    request = a._rows(a._obj(report["result"])["requests"])[1]
    origin = copy.deepcopy(a._obj(request["origin"]))
    assert origin["cursor"] == 1
    origin["cursor"] = True
    request["origin"] = origin
    raw = s._encode(report)
    encoded = codec.encode_artifact(raw, stored_limit=LIMIT, decoded_limit=LIMIT)
    _rewrite(output, "report.emend", encoded, decoded=raw)
    with pytest.raises(a.CpuSnapshotProfileError):
        a.read_cpu_snapshot_artifacts(
            output / "index.json", stored_limit=LIMIT, decoded_limit=LIMIT
        )


def test_prepared_result_must_match_bound_report_before_io(tmp_path: Path) -> None:
    prepared = Fixture(tmp_path).prepare()
    unrelated = Fixture(tmp_path)
    unrelated.fail()
    replacement = cast("_CpuContextResult", _runtime(unrelated.result))
    invalid = replace(prepared, result=replacement)
    with pytest.raises(a.CpuSnapshotPublicationError) as caught:
        a.publish_cpu_snapshot_artifacts(
            invalid, output=tmp_path / "invalid-result", total_limit=LIMIT
        )
    assert caught.value.prepared is invalid and caught.value.result is replacement
    assert not (tmp_path / "invalid-result").exists()


@pytest.mark.parametrize("terminal_fails", [False, True])
def test_failure_terminal_identity_tracks_observed_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, terminal_fails: bool
) -> None:
    prepared = Fixture(tmp_path).prepare()
    marker = OSError("write failed")
    original_terminal = ArtifactStore.terminal

    def failed_write(
        store: ArtifactStore, name: str, payload: bytes, *, stored_limit: int
    ) -> FileIdentity:
        raise marker

    def terminal(store: ArtifactStore, reason: TerminalReason) -> FileIdentity:
        receipt = original_terminal(store, reason)
        if terminal_fails:
            raise OSError("terminal failed after write")
        return receipt

    monkeypatch.setattr(ArtifactStore, "publish_raw", failed_write)
    monkeypatch.setattr(ArtifactStore, "terminal", terminal)
    output = tmp_path / "terminal-receipt"
    with pytest.raises(a.CpuSnapshotPublicationError) as caught:
        a.publish_cpu_snapshot_artifacts(
            prepared, output=output, total_limit=prepared.required_peak_bytes
        )
    terminals = [
        file
        for file in caught.value.publication.files
        if Path(file.path).name == a._TERMINAL
    ]
    if terminal_fails:
        assert not terminals
    else:
        assert terminals == [
            FileIdentity(
                str(output / a._TERMINAL),
                a._identity((output / a._TERMINAL).read_bytes()),
            )
        ]


@pytest.mark.parametrize(
    ("mode", "serial"),
    [
        ("unknown-copy", 0),
        ("unknown-copy", 2),
        ("partial-transfer", 2),
        ("failed", 0),
        ("failed-final", 0),
    ],
)
def test_complete_requests_require_successful_copy_evidence(
    tmp_path: Path, mode: str, serial: int
) -> None:
    prepared = Fixture(tmp_path, repeated=True).prepare()
    output = tmp_path / "complete-copy-evidence"
    a.publish_cpu_snapshot_artifacts(
        prepared, output=output, total_limit=prepared.required_peak_bytes
    )
    report = a._load(prepared.report)
    result = a._obj(report["result"])
    context = a._obj(result["context_ledger"])
    ledgers = [
        context,
        *(a._obj(row["imports"]) for row in a._rows(result["scope_ledgers"])),
        *(
            a._obj(row["imports"])
            for observation in a._rows(result["observations"])
            for row in a._rows(observation["scopes"])
        ),
    ]
    for ledger in ledgers:
        operations = a._rows(ledger["operations"])
        for operation in operations:
            if operation["serial"] != serial:
                continue
            if mode == "failed-final" and ledger is not context:
                continue
            copied = a._obj(operation["copy"])
            if mode == "unknown-copy":
                copied["copy_confirmed_bytes"] = _bytes()
                copied["copy_unknown_bytes"] = copy.deepcopy(
                    copied["copy_attempted_bytes"]
                )
            elif mode == "partial-transfer":
                operation["transferred_bytes"] = _bytes(1)
            else:
                operation["status"] = "failed"
                context["live_revisions"] = [a._obj(operation["origin"])["revision_id"]]
        if mode == "partial-transfer" and "transferred_bytes" in ledger:
            ledger["transferred_bytes"] = _bytes(
                *(
                    sum(
                        a._counts(operation["transferred_bytes"])[i]
                        for operation in operations
                    )
                    for i in range(2)
                )
            )
    raw = s._encode(report)
    encoded = codec.encode_artifact(raw, stored_limit=LIMIT, decoded_limit=LIMIT)
    _rewrite(output, "report.emend", encoded, decoded=raw)
    with pytest.raises(a.CpuSnapshotProfileError):
        a.read_cpu_snapshot_artifacts(
            output / "index.json", stored_limit=LIMIT, decoded_limit=LIMIT
        )


def test_observed_inexact_counters_cannot_become_exact(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path)
    early = copy.deepcopy(a._rows(fixture.result["observations"])[0])
    early["stage"] = "scope.final"
    memory = a._obj(a._rows(early["scopes"])[0]["memory"])
    memory.update(
        token_counts_exact=False,
        partial_reason="backend reports incomplete token accounting",
    )
    fixture.result["observations"] = [
        early,
        *a._rows(fixture.result["observations"]),
    ]
    with pytest.raises(a.CpuSnapshotProfileError):
        fixture.prepare()


@pytest.mark.parametrize("mode", ["missing", "stage"])
def test_captured_exception_occurrences_remain_bound(tmp_path: Path, mode: str) -> None:
    fixture = Fixture(tmp_path)
    fixture.fail()
    original = BaseExceptionGroup("group", [RuntimeError(), KeyboardInterrupt()])
    runtime = cast(SimpleNamespace, _runtime(fixture.result))
    errors = tuple(s._errors(original, "treatment"))
    if mode == "missing":
        errors = ()
    else:
        errors = tuple(replace(error, stage="cpu-context.close") for error in errors)
    runtime.exceptions = (
        SimpleNamespace(
            stage="treatment", original=original, errors=errors, partial_tokens=None
        ),
    )
    with pytest.raises(a.CpuSnapshotProfileError):
        fixture.prepare(result=runtime)
