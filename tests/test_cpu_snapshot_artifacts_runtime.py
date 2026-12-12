"""Guarded CPU storage fixtures. No model, CUDA, driver or checkpoint work."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import test_cpu_snapshot_runtime as rt
import torch
from torch import Tensor

from emend import _artifact_codec as codec
from emend import _cpu_snapshot_artifacts as a
from emend import _cpu_snapshot_runtime as cpu
from emend import study as s
from emend._snapshot_tensors import CopyOwner
from emend.backend import SnapshotOwner, StateBackend, StateHandle
from emend.context import (
    Ask,
    Delete,
    DeletionRequest,
    Query,
    RecordId,
    SealedSource,
    TokenIds,
    Workload,
)
from emend.methods import _BoundReplay

storage_only = rt.storage_only
source = rt.source
LIMIT = 16 * 1024 * 1024
_CORE = "/home/qvost/Projects/emend/.cache/core-env/bin/python"


def _roundtrip(
    tmp_path: Path,
    source: SealedSource,
    workloads: tuple[tuple[str, Workload], ...],
    result: cpu._CpuContextResult,
    plan: s.StudyPlan,
) -> a.CpuSnapshotArtifacts:
    prepared = a.prepare_cpu_snapshot_artifacts(
        source=source,
        workloads=workloads,
        plan=plan,
        attestation=b"raw CPU identity",
        result=result,
        stored_limit=LIMIT,
        decoded_limit=LIMIT,
    )
    publication = a.publish_cpu_snapshot_artifacts(
        prepared, output=tmp_path / "retained", total_limit=prepared.required_peak_bytes
    )
    assert publication.store_closed and publication.payloads_and_index_published
    read = a.read_cpu_snapshot_artifacts(
        tmp_path / "retained" / "index.json", stored_limit=LIMIT, decoded_limit=LIMIT
    )
    assert read.report == prepared.report and read.files == publication.files
    assert (
        read.manifest == prepared.manifest and read.attestation == b"raw CPU identity"
    )
    assert a._obj(a._load(read.report)["result"])["status"] == result.status
    code = """import importlib.abc, sys
class Deny(importlib.abc.MetaPathFinder):
 def find_spec(self, fullname, path, target=None):
  if any(fullname==n or fullname.startswith(n+'.') for n in ('torch','fla','triton','tokenizers','transformers','safetensors','numpy','emend.backend')):
   raise AssertionError('scientific import denied')
sys.meta_path.insert(0, Deny())
from pathlib import Path
from emend import _artifact_codec as codec
from emend import _cpu_snapshot_artifacts as a
r=a.read_cpu_snapshot_artifacts(Path(sys.argv[1]),stored_limit=16777216,decoded_limit=16777216)
print(a._identity(r.report).sha256)
"""
    done = subprocess.run(
        [_CORE, "-c", code, str(tmp_path / "retained" / "index.json")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == a._identity(prepared.report).sha256
    tampered = a._load(prepared.report)
    a._obj(tampered["result"])["observed_peak_owned_bytes"] = 0
    raw = s._encode(tampered)
    encoded = codec.encode_artifact(raw, stored_limit=LIMIT, decoded_limit=LIMIT)
    index = a._load(prepared.index)
    entry = next(v for v in a._rows(index["files"]) if v["path"] == "report.emend")
    identity = a._identity(encoded)
    entry.update(
        bytes=identity.bytes,
        sha256=identity.sha256,
        decoded=a._identity_object(a._identity(raw)),
    )
    (tmp_path / "retained" / "report.emend").write_bytes(encoded)
    (tmp_path / "retained" / "index.json").write_bytes(s._encode(index))
    with pytest.raises(a.CpuSnapshotProfileError):
        a.read_cpu_snapshot_artifacts(
            tmp_path / "retained" / "index.json",
            stored_limit=LIMIT,
            decoded_limit=LIMIT,
        )
    denied = subprocess.run(
        [_CORE, "-c", code, str(tmp_path / "retained" / "index.json")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert denied.returncode != 0 and "CpuSnapshotProfileError" in denied.stderr
    (tmp_path / "retained" / "report.emend").write_bytes(prepared.encoded_report)
    (tmp_path / "retained" / "index.json").write_bytes(prepared.index)
    assert not torch.cuda.is_initialized()  # type: ignore[no-untyped-call]
    assert not rt._DENIALS
    return read


def test_actual_complete_cpu_profile(tmp_path: Path, source: SealedSource) -> None:
    workloads = rt.schedules(source)
    plan = rt.plan_for(tmp_path, source, workloads)
    weights = rt.StorageWeights()
    result = rt.run(tmp_path, source, workloads, weights, plan=plan)
    assert result.status == "complete" and result.physical_closed
    assert result.context_ledger and result.context_ledger.operations
    read = _roundtrip(tmp_path, source, workloads, result, plan)
    assert len(read.files) == 5
    weights.close()


@pytest.mark.parametrize(
    "failure",
    [
        "save",
        "import",
        "device",
        "unreturned",
        "grouped",
        "inserted",
        "adopted",
        "factory",
    ],
)
def test_actual_failed_cpu_profiles(
    tmp_path: Path, source: SealedSource, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    weights = rt.StorageWeights()
    deletion = source.delete(source.base, frozenset({RecordId("0")}))
    workload = Workload((Delete(deletion), Ask(deletion.target, Query("q", (20,), 2))))
    workloads = (("one", workload), ("two", workload), ("later", Workload(())))
    marker = KeyboardInterrupt("private interrupted diagnostic")
    if failure in ("save", "import"):
        observe = cpu._CpuRecorder._observe

        def observed(recorder: cpu._CpuRecorder, stage: str) -> None:
            observe(recorder, stage)
            name = "two" if failure == "import" else "one"
            if (
                recorder.context.current_workload == name
                and stage == "setup.copy-post-observation"
            ):
                raise marker

        monkeypatch.setattr(cpu._CpuRecorder, "_observe", observed)
    elif failure in ("device", "unreturned"):
        replay = StateBackend.replay

        def interrupted(scope: StateBackend, tokens: TokenIds) -> StateHandle:
            state = replay(scope, tokens)
            weights.device = torch.device("cuda")
            if failure == "unreturned":
                raise marker
            return state

        monkeypatch.setattr(StateBackend, "replay", interrupted)
    elif failure == "grouped":
        first = RuntimeError("private first")
        first.partial_tokens = (7,)  # type: ignore[attr-defined]
        marker.partial_tokens = (-9, 999999)  # type: ignore[attr-defined]
        nested = BaseExceptionGroup("private grouped detail", [first, marker, first])

        def failed(scope: StateBackend, scratch: StateHandle, query: Query) -> TokenIds:
            raise nested

        monkeypatch.setattr(StateBackend, "answer", failed)
    elif failure == "inserted":
        publish = cpu._CpuContext.publish
        once = False

        def inserting(context: cpu._CpuContext) -> None:
            nonlocal once
            pending = context.pending
            if (
                pending is not None
                and pending.handle is not None
                and context.requests[pending.request].stage == "delete"
                and not once
            ):
                once = True
                row = context.requests[pending.request]
                context.handles[row.origin] = pending.handle, pending.request
                raise marker
            publish(context)

        monkeypatch.setattr(cpu._CpuContext, "publish", inserting)
    elif failure == "adopted":
        delete = cpu._CpuRuntime.delete

        def adopted(
            runtime: cpu._CpuRuntime, request: DeletionRequest, index: int = 0
        ) -> s._EventResult:
            delete(runtime, request, index)
            raise marker

        monkeypatch.setattr(cpu._CpuRuntime, "delete", adopted)
    else:
        runtime = cpu._CpuRuntime

        def factory(*args: object, **kwargs: object) -> cpu._CpuRuntime:
            raise marker

        monkeypatch.setattr(cpu, "_CpuRuntime", factory)
        assert runtime is not None
    plan = rt.plan_for(tmp_path, source, workloads)
    result = rt.run(tmp_path, source, workloads, weights, plan=plan)
    assert result.status == "failed"
    if failure == "inserted":
        assert (
            result.requests[1].status == "failed" and len(result.published_origins) == 2
        )
        assert result.treatments[0].events[0].outcome == "skipped"
    if failure == "adopted":
        event = result.treatments[0].events[0]
        assert event.outcome == "skipped" and not event.adopted
        assert event.accepted_before == event.accepted_after == deletion.target.id
        assert result.requests[1].status == "complete"
    if failure == "factory":
        assert result.physical_closed and not result.scope_ledgers
        assert result.observations[-1].scopes == ()
    _roundtrip(tmp_path, source, workloads, result, plan)
    weights.device = torch.device("cpu")
    weights.close()


@pytest.mark.parametrize(
    "failure", ["partial-save", "partial-import", "overlap", "cleanup"]
)
def test_actual_copy_and_cleanup_failures_remain_readable(
    tmp_path: Path, source: SealedSource, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    weights = rt.StorageWeights()
    workloads = (("one", Workload(())), ("two", Workload(())), ("later", Workload(())))
    primary = RuntimeError("private copy failure")
    if failure.startswith("partial-"):
        copy_tensor = CopyOwner._copy
        calls = 0

        def interrupted(
            copier: CopyOwner, destination: Tensor, original: Tensor
        ) -> None:
            nonlocal calls
            calls += 1
            if calls == (3 if failure == "partial-save" else 100):
                raise primary
            copy_tensor(copier, destination, original)

        monkeypatch.setattr(CopyOwner, "_copy", interrupted)
    elif failure == "overlap":
        allocate = CopyOwner._allocate
        allocated: list[Tensor] = []

        def overlapping(copier: CopyOwner, original: Tensor) -> Tensor:
            tensor = (
                allocated[-1] if len(allocated) == 2 else allocate(copier, original)
            )
            allocated.append(tensor)
            return tensor

        monkeypatch.setattr(CopyOwner, "_allocate", overlapping)
    else:
        interruption = KeyboardInterrupt("private answer interruption")
        primary.partial_tokens = (7,)  # type: ignore[attr-defined]
        interruption.partial_tokens = (-1, 90000)  # type: ignore[attr-defined]
        answer_error = BaseExceptionGroup("answer", [primary, interruption, primary])
        method_error = ExceptionGroup(
            "method", [RuntimeError("method-a"), RuntimeError("method-b")]
        )
        scope_error = ExceptionGroup(
            "scope", [RuntimeError("scope-a"), RuntimeError("scope-b")]
        )
        close_scope, close_owner = StateBackend.close, SnapshotOwner.close
        attempted: list[str] = []

        def answer(scope: StateBackend, state: StateHandle, query: Query) -> TokenIds:
            raise answer_error

        def close(scope: StateBackend) -> None:
            close_scope(scope)
            attempted.append("scope")
            raise scope_error

        def close_context(owner: SnapshotOwner) -> None:
            attempted.append("context")
            close_owner(owner)

        class BadClose(_BoundReplay):
            def close(self) -> None:
                attempted.append("method")
                raise method_error

        monkeypatch.setattr(s, "_bind_method", lambda _: BadClose())
        monkeypatch.setattr(StateBackend, "answer", answer)
        monkeypatch.setattr(StateBackend, "close", close)
        monkeypatch.setattr(SnapshotOwner, "close", close_context)
        workloads = (
            ("one", Workload((Ask(source.base, Query("q", (20,), 2)),))),
            ("two", Workload(())),
            ("later", Workload(())),
        )
    plan = rt.plan_for(tmp_path, source, workloads)
    result = rt.run(tmp_path, source, workloads, weights, plan=plan)
    assert result.status == "failed" and result.physical_closed
    assert result.context_ledger is not None
    if failure.startswith("partial-"):
        operation = result.context_ledger.operations[-1]
        assert operation.kind == failure.removeprefix("partial-")
        assert (
            0
            < operation.copy.copy_confirmed_bytes.total
            < operation.copy.allocated_bytes.total
        )
        assert operation.copy.copy_unknown_bytes.total > 0
    elif failure == "overlap":
        operation = result.context_ledger.operations[0]
        assert operation.status == "failed" and operation.copy.allocation_attempts == 3
        assert operation.copy.allocated_bytes.total > 0
    else:
        assert attempted == ["method", "scope", "context"]
        originals = [item.original for item in result.exceptions]
        assert (
            originals.index(answer_error)
            < originals.index(method_error)
            < originals.index(scope_error)
        )
    read = _roundtrip(tmp_path, source, workloads, result, plan)
    persisted = a._obj(a._load(read.report)["result"])
    assert persisted["status"] == "failed"
    if failure == "cleanup":
        exceptions = a._rows(persisted["exceptions"])
        leaves = a._rows(exceptions[0]["original"])
        assert [leaf["partial_tokens"] for leaf in leaves] == [[7], [-1, 90000], [7]]
    weights.close()
