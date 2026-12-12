"""Scalar preflight assembly controls. These establish no scientific gate."""

from __future__ import annotations

import hashlib
import importlib.abc
import inspect
import json
import os
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import FrozenInstanceError, dataclass, fields, replace
from pathlib import Path
from typing import cast

import pytest

_SCIENTIFIC = {
    "torch",
    "fla",
    "triton",
    "tokenizers",
    "transformers",
    "safetensors",
    "numpy",
}


def _forbidden(name: str) -> bool:
    return (
        name.split(".")[0] in _SCIENTIFIC
        or name == "emend.backend"
        or name.startswith("emend.backend.")
    )


class _NoScientificRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path: object, target: object = None) -> None:
        if _forbidden(fullname):
            raise AssertionError("optional scientific runtime import")


@contextmanager
def _denial() -> Iterator[None]:
    assert not any(_forbidden(name) for name in sys.modules)
    guard = _NoScientificRuntime()
    sys.meta_path.insert(0, guard)
    try:
        yield
        assert not any(_forbidden(name) for name in sys.modules)
    finally:
        sys.meta_path.remove(guard)


with _denial():
    import test_assay as assay_fixtures
    import test_preflight_study as study_fixtures

    from emend import _artifact_store as store
    from emend import _preflight_payload as assembly
    from emend import _preflight_study as bridge
    from emend import _study_artifacts as reader
    from emend import assay, study


@pytest.fixture(autouse=True)
def _block_scientific_imports(tmp_path: Path) -> Iterator[None]:
    artifacts = Path(__file__).resolve().parents[1] / ".cache/tmp-plan017"
    assert tmp_path.is_relative_to(artifacts)
    with _denial():
        yield


_LEGACY = "emend-replay-study-v1"
_V2 = reader.STUDY_INDEX_SCHEMA
_LIMIT = 2_000_000
_CHECKS = ("closed_storage", "complete", "no_op", "questions", "repeat_outputs")


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _json(payload: bytes) -> dict[str, object]:
    return bridge._canonical_object(payload)


def _object(value: object) -> dict[str, object]:
    assert type(value) is dict
    return cast(dict[str, object], value)


def _receipt(path: Path) -> store.FileIdentity:
    payload = path.read_bytes()
    return store.FileIdentity(
        str(path), store.ByteIdentity(len(payload), _sha(payload))
    )


@dataclass(frozen=True)
class _Sources:
    smoke: store.FileIdentity
    fixture: store.FileIdentity
    study_index: store.FileIdentity
    physical: study_fixtures._Fixture

    def total(self) -> int:
        return (
            self.smoke.stored.bytes + self.fixture.stored.bytes + self.physical.total()
        )


def _sources(
    root: Path,
    version: str = _V2,
    *,
    payloads: bridge.StudyPayloads | None = None,
    smoke_object: dict[str, object] | None = None,
    fixture_object: dict[str, object] | None = None,
    recorded_path: bool = False,
) -> _Sources:
    physical = study_fixtures._fixture(root / "study", version, payloads)
    if fixture_object is None:
        fixture_object = {
            "backend_evidence": {
                "path": str(root / "missing-backend" / "evidence.json"),
                "sha256": "a" * 64,
            },
            "source_pin": "historical-fixture-pin",
            "costs": {"wall_ns": 23},
            "claim": "Retained scalar fixture only.",
        }
    fixture_path = root / "fixture.json"
    fixture_path.write_bytes(study._encode(fixture_object))
    fixture = _receipt(fixture_path)
    if smoke_object is None:
        smoke_object = {
            "status": "passed",
            "checks": dict.fromkeys(_CHECKS, True),
            "fixture_sha256": fixture.stored.sha256,
            "questions": {"answered": 16, "scheduled": 16},
            "after_close": {"historical_observation": 29},
            "source_pin": "historical-smoke-pin",
            "claim": "Retained observations. No task acceptance or speed claim.",
        }
    if recorded_path:
        smoke_object = {**smoke_object, "study_index": str(physical.path)}
    smoke_path = root / "smoke.json"
    smoke_path.write_bytes(study._encode(smoke_object))
    return _Sources(_receipt(smoke_path), fixture, _receipt(physical.path), physical)


def _read(
    sources: _Sources,
    *,
    stored_limit: int = _LIMIT,
    decoded_limit: int = _LIMIT,
) -> assembly.PreflightPayload:
    return assembly.read_preflight_payload(
        smoke=sources.smoke,
        fixture=sources.fixture,
        study_index=sources.study_index,
        stored_limit=stored_limit,
        decoded_limit=decoded_limit,
    )


def _replace_raw(sources: _Sources, role: str, payload: bytes) -> _Sources:
    receipt = cast(store.FileIdentity, getattr(sources, role))
    path = Path(receipt.path)
    path.write_bytes(payload)
    return _replace_receipt(sources, role, _receipt(path))


def _replace_receipt(
    sources: _Sources, role: str, receipt: store.FileIdentity
) -> _Sources:
    if role == "smoke":
        return replace(sources, smoke=receipt)
    if role == "fixture":
        return replace(sources, fixture=receipt)
    assert role == "study_index"
    return replace(sources, study_index=receipt)


def _replace_fixture(sources: _Sources, fixture: dict[str, object]) -> _Sources:
    sources = _replace_raw(sources, "fixture", study._encode(fixture))
    smoke = _json(Path(sources.smoke.path).read_bytes())
    smoke["fixture_sha256"] = sources.fixture.stored.sha256
    return _replace_raw(sources, "smoke", study._encode(smoke))


def _originals(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


def test_versions_produce_identical_payloads_and_exact_declared_charges(
    tmp_path: Path,
) -> None:
    results = []
    fixture_object: dict[str, object] = {
        "backend_evidence": {
            "path": str(tmp_path / "missing-backend" / "evidence.json"),
            "sha256": "a" * 64,
        },
        "source_pin": "historical-fixture-pin",
        "costs": {"wall_ns": 23},
        "claim": "Retained scalar fixture only.",
    }
    for version in (_LEGACY, _V2):
        root = tmp_path / version
        sources = _sources(root, version, fixture_object=fixture_object)
        before = _originals(root)
        result = _read(sources, stored_limit=sources.total())
        results.append(result)
        assert result.smoke == before["smoke.json"]
        assert result.fixture == before["fixture.json"]
        assert result.payload == study._encode(
            {
                "status": "passed",
                "smoke": _json(result.smoke),
                "fixture": _json(result.fixture),
                "study_index": _json(result.study.study_index),
                "study_reports": _json(result.study.study_reports),
            }
        )
        assert result.identity == store.ByteIdentity(
            len(result.payload), _sha(result.payload)
        )
        assert result.study.physical_index == sources.study_index
        assert result.physical_files == tuple(
            sorted(
                (
                    sources.smoke,
                    sources.fixture,
                    sources.study_index,
                    *result.study.physical_files,
                ),
                key=lambda file: file.path,
            )
        )
        assert len({file.path for file in result.physical_files}) == len(before)
        assert result.stored_bytes == sources.total() == sum(map(len, before.values()))
        assert result.stored_bytes == sum(
            file.stored.bytes for file in result.physical_files
        )
        assert result.stored_bytes == (
            result.study.stored_bytes + len(result.smoke) + len(result.fixture)
        )
        assert _originals(root) == before
        assert not (root / "missing-backend").exists()
        assert not (root / "study-preflight.json").exists()
    assert not (tmp_path / "missing-backend").exists()
    legacy, encoded = results
    assert legacy.smoke == encoded.smoke
    assert legacy.fixture == encoded.fixture
    assert legacy.payload == encoded.payload
    assert legacy.identity == encoded.identity
    assert legacy.stored_bytes != encoded.stored_bytes
    assert len(legacy.physical_files) == 6
    assert len(encoded.physical_files) == 7
    terminal = next(
        file
        for file in encoded.physical_files
        if Path(file.path).name == ".emend-terminal.json"
    )
    assert terminal.stored == store.ByteIdentity(1024, _sha(b" " * 1024))


@pytest.mark.parametrize("version", [_LEGACY, _V2])
def test_exact_stored_and_complete_decoded_boundaries(
    tmp_path: Path, version: str
) -> None:
    sources = _sources(tmp_path / "inputs", version)
    expected = _read(sources)
    result = _read(
        sources, stored_limit=sources.total(), decoded_limit=len(expected.payload)
    )
    assert result == expected
    with pytest.raises(assembly.PreflightPayloadError) as caught:
        _read(sources, stored_limit=sources.total() - 1)
    assert caught.value.reason_code == "read_failed"
    assert isinstance(caught.value.__cause__, bridge.PreflightStudyError)
    with pytest.raises(assembly.PreflightPayloadError) as caught:
        _read(sources, decoded_limit=len(expected.payload) - 1)
    assert caught.value.reason_code == "limit_exceeded"
    assert isinstance(caught.value.__cause__, ValueError)


def test_actual_bridge_once_with_reduced_charge_and_capped_decoded_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sources = _sources(tmp_path / "inputs")
    calls: list[tuple[Path, int, int]] = []
    projections: list[bridge.PreflightStudyProjection] = []
    raw_calls: list[tuple[Path, int, store.ByteIdentity | None]] = []
    real_bridge, real_raw = bridge.read_preflight_study, reader._raw_bytes

    def project(
        path: Path, *, stored_limit: int, decoded_limit: int
    ) -> bridge.PreflightStudyProjection:
        calls.append((path, stored_limit, decoded_limit))
        result = real_bridge(
            path, stored_limit=stored_limit, decoded_limit=decoded_limit
        )
        projections.append(result)
        return result

    def raw(
        path: Path, limit: int, identity: store.ByteIdentity | None = None
    ) -> bytes:
        raw_calls.append((path, limit, identity))
        return real_raw(path, limit, identity)

    monkeypatch.setattr(assembly, "read_preflight_study", project)
    monkeypatch.setattr(assembly, "_raw_bytes", raw)
    result = _read(
        sources,
        stored_limit=sources.total(),
        decoded_limit=reader.STUDY_DECODED_LIMIT + 1,
    )
    assert result.study is projections[0]
    assert calls == [
        (
            Path(sources.study_index.path),
            sources.physical.total(),
            reader.STUDY_DECODED_LIMIT,
        )
    ]
    expected_reads = [
        (Path(receipt.path), receipt.stored.bytes, receipt.stored)
        for receipt in (sources.smoke, sources.fixture)
    ]
    assert raw_calls == expected_reads * 2
    assert set(inspect.signature(assembly.read_preflight_payload).parameters) == {
        "smoke",
        "fixture",
        "study_index",
        "stored_limit",
        "decoded_limit",
    }


class _Integer(int):
    pass


@pytest.mark.parametrize("name", ["stored_limit", "decoded_limit"])
@pytest.mark.parametrize("value", [True, False, 0, -1, 1.2, "100", None, _Integer(100)])
def test_invalid_limits_fail_before_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, value: object
) -> None:
    sources = _sources(tmp_path / "inputs")

    def forbidden(*args: object, **kwargs: object) -> bytes:
        pytest.fail("invalid limits reached I/O")

    monkeypatch.setattr(assembly, "_raw_bytes", forbidden)
    limits = {"stored_limit": _LIMIT, "decoded_limit": _LIMIT}
    limits[name] = cast(int, value)
    with pytest.raises(assembly.PreflightPayloadError) as caught:
        _read(sources, **limits)
    assert caught.value.reason_code == "invalid_argument"
    assert isinstance(caught.value.__cause__, ValueError)


class _FileSubclass(store.FileIdentity):
    pass


class _ByteSubclass(store.ByteIdentity):
    pass


def _forged_receipt(path: object, stored: object) -> store.FileIdentity:
    receipt = object.__new__(store.FileIdentity)
    object.__setattr__(receipt, "path", path)
    object.__setattr__(receipt, "stored", stored)
    return receipt


@pytest.mark.parametrize("role", ["smoke", "fixture", "study_index"])
@pytest.mark.parametrize(
    "damage",
    [
        "none",
        "mapping",
        "path",
        "file-subclass",
        "stored-type",
        "byte-subclass",
        "bool-size",
        "bad-digest",
        "relative",
        "dot",
        "double-slash",
        "traversal",
        "null",
    ],
)
def test_exact_receipts_and_normalized_paths_precede_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, role: str, damage: str
) -> None:
    sources = _sources(tmp_path / "inputs")
    receipt = cast(store.FileIdentity, getattr(sources, role))
    replacement: object
    if damage == "none":
        replacement = None
    elif damage == "mapping":
        replacement = {"path": receipt.path, "stored": receipt.stored}
    elif damage == "path":
        replacement = Path(receipt.path)
    elif damage == "file-subclass":
        replacement = _FileSubclass(receipt.path, receipt.stored)
    elif damage in ("stored-type", "byte-subclass", "bool-size", "bad-digest"):
        stored: object = {"bytes": 0, "sha256": _sha(b"")}
        if damage == "byte-subclass":
            stored = _ByteSubclass(receipt.stored.bytes, receipt.stored.sha256)
        elif damage in ("bool-size", "bad-digest"):
            stored = object.__new__(store.ByteIdentity)
            object.__setattr__(stored, "bytes", True if damage == "bool-size" else 0)
            object.__setattr__(
                stored, "sha256", "A" * 64 if damage == "bad-digest" else _sha(b"")
            )
        replacement = _forged_receipt(receipt.path, stored)
    else:
        parent, name = str(Path(receipt.path).parent), Path(receipt.path).name
        paths = {
            "relative": name,
            "dot": f"{parent}/./{name}",
            "double-slash": f"{parent}//{name}",
            "traversal": f"{parent}/unused/../{name}",
            "null": receipt.path + "\0",
        }
        replacement = _forged_receipt(paths[damage], receipt.stored)

    def forbidden(*args: object, **kwargs: object) -> bytes:
        pytest.fail("invalid receipt reached I/O")

    monkeypatch.setattr(assembly, "_raw_bytes", forbidden)
    damaged = _replace_receipt(sources, role, cast(store.FileIdentity, replacement))
    with pytest.raises(assembly.PreflightPayloadError) as caught:
        _read(damaged)
    assert caught.value.reason_code == "invalid_argument"
    assert caught.value.__cause__ is not None


@pytest.mark.parametrize(
    "roles",
    [("smoke", "fixture"), ("smoke", "study_index"), ("fixture", "study_index")],
)
def test_duplicate_input_roles_rejected_before_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, roles: tuple[str, str]
) -> None:
    sources = _sources(tmp_path / "inputs")
    sources = _replace_receipt(sources, roles[0], getattr(sources, roles[1]))

    def forbidden(*args: object, **kwargs: object) -> bytes:
        pytest.fail("duplicate roles reached I/O")

    monkeypatch.setattr(assembly, "_raw_bytes", forbidden)
    with pytest.raises(assembly.PreflightPayloadError) as caught:
        _read(sources)
    assert caught.value.reason_code == "invalid_argument"


@pytest.mark.parametrize("remaining", [-1, 0])
def test_raw_charges_must_leave_positive_study_space(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, remaining: int
) -> None:
    sources = _sources(tmp_path / "inputs")

    def forbidden(*args: object, **kwargs: object) -> bytes:
        pytest.fail("invalid aggregate raw allowance reached I/O")

    monkeypatch.setattr(assembly, "_raw_bytes", forbidden)
    with pytest.raises(assembly.PreflightPayloadError) as caught:
        _read(
            sources,
            stored_limit=sources.smoke.stored.bytes
            + sources.fixture.stored.bytes
            + remaining,
        )
    assert caught.value.reason_code == "invalid_argument"


@pytest.mark.parametrize("role", ["smoke", "fixture"])
def test_raw_reads_use_the_smaller_decoded_allowance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, role: str
) -> None:
    sources = _sources(tmp_path / "inputs")
    data = _json(Path(getattr(sources, role).path).read_bytes())
    data["retained"] = "x" * 4096
    sources = (
        _replace_fixture(sources, data)
        if role == "fixture"
        else _replace_raw(sources, role, study._encode(data))
    )
    real = reader._raw_bytes
    calls: list[tuple[Path, int]] = []

    def bounded(
        path: Path, limit: int, identity: store.ByteIdentity | None = None
    ) -> bytes:
        calls.append((path, limit))
        return real(path, limit, identity)

    monkeypatch.setattr(assembly, "_raw_bytes", bounded)
    with pytest.raises(assembly.PreflightPayloadError) as caught:
        _read(sources, decoded_limit=1024)
    assert caught.value.reason_code == "read_failed"
    assert calls[-1] == (Path(getattr(sources, role).path), 1024)
    assert isinstance(caught.value.__cause__, store.ArtifactStoreError)


@pytest.mark.parametrize("role", ["smoke", "fixture"])
@pytest.mark.parametrize("damage", ["digest", "short", "long"])
def test_raw_digest_and_length_drift_rejected(
    tmp_path: Path, role: str, damage: str
) -> None:
    sources = _sources(tmp_path / "inputs")
    path = Path(getattr(sources, role).path)
    data = path.read_bytes()
    path.write_bytes(
        data[:-1] + b" "
        if damage == "digest"
        else data[:-1]
        if damage == "short"
        else data + b" "
    )
    with pytest.raises(assembly.PreflightPayloadError) as caught:
        _read(sources)
    assert caught.value.reason_code == "read_failed"
    assert isinstance(caught.value.__cause__, store.ArtifactStoreError)


@pytest.mark.parametrize("damage", ["digest", "length"])
def test_supplied_index_receipt_must_match_actual_projection(
    tmp_path: Path, damage: str
) -> None:
    sources = _sources(tmp_path / "inputs")
    identity = sources.study_index.stored
    identity = (
        replace(identity, sha256="0" * 64)
        if damage == "digest"
        else replace(identity, bytes=identity.bytes + 1)
    )
    sources = replace(
        sources, study_index=replace(sources.study_index, stored=identity)
    )
    with pytest.raises(assembly.PreflightPayloadError) as caught:
        _read(sources)
    assert caught.value.reason_code == "identity_mismatch"
    assert isinstance(caught.value.__cause__, ValueError)


@pytest.mark.parametrize("role", ["smoke", "fixture"])
@pytest.mark.parametrize(
    "case,payload,cause",
    study_fixtures._BAD_JSON,
    ids=[case[0] for case in study_fixtures._BAD_JSON],
)
def test_strict_raw_canonical_objects_retain_causes(
    tmp_path: Path, role: str, case: str, payload: bytes, cause: type[Exception]
) -> None:
    sources = _replace_raw(_sources(tmp_path / "inputs"), role, payload)
    with pytest.raises(assembly.PreflightPayloadError) as caught:
        _read(sources)
    assert caught.value.reason_code == "invalid_payload", case
    assert isinstance(caught.value.__cause__, cause)


@pytest.mark.parametrize(
    "damage",
    [
        "missing-status",
        "status-type",
        "unknown-status",
        "checks-type",
        "missing-check",
        "extra-check",
        "passed-false",
        "failed-true",
    ],
)
def test_smoke_status_and_check_equation(tmp_path: Path, damage: str) -> None:
    sources = _sources(tmp_path / "inputs")
    smoke = _json(Path(sources.smoke.path).read_bytes())
    checks = _object(smoke["checks"])
    if damage == "missing-status":
        smoke.pop("status")
    elif damage == "status-type":
        smoke["status"] = True
    elif damage == "unknown-status":
        smoke["status"] = "complete"
    elif damage == "checks-type":
        smoke["checks"] = []
    elif damage == "missing-check":
        checks.pop("no_op")
    elif damage == "extra-check":
        checks["extra"] = True
    elif damage == "passed-false":
        checks["complete"] = False
    else:
        smoke["status"] = "failed"
    sources = _replace_raw(sources, "smoke", study._encode(smoke))
    with pytest.raises(assembly.PreflightPayloadError) as caught:
        _read(sources)
    assert caught.value.reason_code == "invalid_payload"
    assert caught.value.__cause__ is not None


@pytest.mark.parametrize("check", _CHECKS)
@pytest.mark.parametrize("value", [0, 1, "true", None])
def test_each_smoke_check_requires_an_exact_boolean(
    tmp_path: Path, check: str, value: object
) -> None:
    sources = _sources(tmp_path / "inputs")
    smoke = _json(Path(sources.smoke.path).read_bytes())
    _object(smoke["checks"])[check] = value
    sources = _replace_raw(sources, "smoke", study._encode(smoke))
    with pytest.raises(assembly.PreflightPayloadError) as caught:
        _read(sources)
    assert caught.value.reason_code == "invalid_payload"


@pytest.mark.parametrize("damage", ["missing", "uppercase", "different", "type"])
def test_smoke_binds_exact_verified_fixture_digest(tmp_path: Path, damage: str) -> None:
    sources = _sources(tmp_path / "inputs")
    smoke = _json(Path(sources.smoke.path).read_bytes())
    if damage == "missing":
        smoke.pop("fixture_sha256")
    else:
        smoke["fixture_sha256"] = (
            sources.fixture.stored.sha256.upper()
            if damage == "uppercase"
            else "0" * 64
            if damage == "different"
            else 1
        )
    sources = _replace_raw(sources, "smoke", study._encode(smoke))
    with pytest.raises(assembly.PreflightPayloadError) as caught:
        _read(sources)
    assert caught.value.reason_code == "binding_mismatch"
    assert caught.value.__cause__ is not None


@pytest.mark.parametrize("version", [_LEGACY, _V2])
@pytest.mark.parametrize("spelling", ["exact", "lexical"])
def test_recorded_absolute_path_is_checked_and_preserved_without_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str, spelling: str
) -> None:
    sources = _sources(tmp_path / "inputs", version, recorded_path=True)
    if spelling == "lexical":
        smoke = _json(Path(sources.smoke.path).read_bytes())
        smoke["study_index"] = f"{sources.physical.path.parent}/./unused/../index.json"
        sources = _replace_raw(sources, "smoke", study._encode(smoke))
    before = Path(sources.smoke.path).read_bytes()

    def forbidden(*args: object, **kwargs: object) -> Path:
        pytest.fail("assembly resolved a path")

    monkeypatch.setattr(Path, "resolve", forbidden)
    result = _read(sources)
    assert result.smoke == before
    assert (
        _object(_json(result.payload)["smoke"])["study_index"]
        == _json(before)["study_index"]
    )


@pytest.mark.parametrize(
    "value", [None, 1, [], "", "study/index.json", "conflict", "alias", "null"]
)
def test_conflicting_or_invalid_recorded_path_is_rejected(
    tmp_path: Path, value: object
) -> None:
    sources = _sources(tmp_path / "inputs")
    if value == "conflict":
        value = str(tmp_path / "missing" / "index.json")
    elif value == "alias":
        alias = tmp_path / "alias"
        alias.symlink_to(sources.physical.path.parent, target_is_directory=True)
        value = str(alias / "index.json")
    elif value == "null":
        value = sources.study_index.path + "\0"
    smoke = _json(Path(sources.smoke.path).read_bytes())
    smoke["study_index"] = value
    sources = _replace_raw(sources, "smoke", study._encode(smoke))
    with pytest.raises(assembly.PreflightPayloadError) as caught:
        _read(sources)
    assert caught.value.reason_code == "binding_mismatch"
    assert caught.value.__cause__ is not None
    assert not (tmp_path / "missing").exists()


def _replace_execution(
    payloads: bridge.StudyPayloads, execution: dict[str, object]
) -> bridge.StudyPayloads:
    execution_bytes = study._encode(execution)
    manifest = _json(payloads.manifest)
    manifest["execution_evidence_digest"] = _sha(execution_bytes)
    manifest_bytes = study._encode(manifest)
    report = _json(payloads.report)
    report["manifest"] = _sha(manifest_bytes)
    return bridge.StudyPayloads(manifest_bytes, study._encode(report), execution_bytes)


@pytest.mark.parametrize("damage", ["none", "different", "uppercase", "missing"])
def test_optional_retained_fixture_environment_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    environment = {"python": "historical-python", "packages": {"retained": "old-pin"}}
    execution = _json(study_fixtures._payloads().execution)
    if damage != "missing":
        digest = _sha(study._encode(environment))
        execution["environment_digest"] = (
            "0" * 64
            if damage == "different"
            else digest.upper()
            if damage == "uppercase"
            else digest
        )
    payloads = _replace_execution(study_fixtures._payloads(), execution)
    sources = _sources(
        tmp_path / "inputs",
        payloads=payloads,
        fixture_object={"environment": environment},
    )

    def forbidden() -> dict[str, object]:
        pytest.fail("assembly constructed a fresh environment")

    monkeypatch.setattr(study, "_environment", forbidden)
    if damage == "none":
        result = _read(sources)
        assert _json(result.fixture)["environment"] == environment
        assert result.study.payloads.execution == payloads.execution
    else:
        with pytest.raises(assembly.PreflightPayloadError) as caught:
            _read(sources)
        assert caught.value.reason_code == "binding_mismatch"
        assert caught.value.__cause__ is not None


@pytest.mark.parametrize("role", ["smoke", "fixture"])
@pytest.mark.parametrize("phase", ["during-study", "before-final"])
def test_raw_mutation_during_study_and_before_final_rechecks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, role: str, phase: str
) -> None:
    sources = _sources(tmp_path / "inputs")
    path = Path(getattr(sources, role).path)
    original = path.read_bytes()
    real = bridge.read_preflight_study
    calls = 0

    def mutate(
        index: Path, *, stored_limit: int, decoded_limit: int
    ) -> bridge.PreflightStudyProjection:
        nonlocal calls
        calls += 1
        if phase == "during-study":
            path.write_bytes(original[:-1] + b" ")
        result = real(index, stored_limit=stored_limit, decoded_limit=decoded_limit)
        if phase == "before-final":
            path.write_bytes(original[:-1] + b" ")
        return result

    monkeypatch.setattr(assembly, "read_preflight_study", mutate)
    with pytest.raises(assembly.PreflightPayloadError) as caught:
        _read(sources)
    assert calls == 1
    assert caught.value.reason_code == "identity_mismatch"
    cause = caught.value.__cause__
    assert isinstance(cause, store.ArtifactStoreError)
    assert cause.reason_code == "identity_mismatch"


def test_fixture_drift_between_final_raw_checks_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sources = _sources(tmp_path / "inputs")
    fixture_path = Path(sources.fixture.path)
    original = fixture_path.read_bytes()
    real = reader._raw_bytes
    calls = 0

    def mutate(
        path: Path, limit: int, identity: store.ByteIdentity | None = None
    ) -> bytes:
        nonlocal calls
        calls += 1
        result = real(path, limit, identity)
        if calls == 3:
            fixture_path.write_bytes(original[:-1] + b" ")
        return result

    monkeypatch.setattr(assembly, "_raw_bytes", mutate)
    with pytest.raises(assembly.PreflightPayloadError) as caught:
        _read(sources)
    assert calls == 4
    assert caught.value.reason_code == "identity_mismatch"
    assert isinstance(caught.value.__cause__, store.ArtifactStoreError)


class _Unprintable(OSError):
    def __str__(self) -> str:
        raise AssertionError("original exception text was converted")


@pytest.mark.parametrize(
    "phase", ["smoke", "fixture", "study", "final-smoke", "final-fixture"]
)
def test_original_ordered_failures_retained_without_retry_or_text_conversion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    sources = _sources(tmp_path / "inputs")
    primary, close1, close2 = (_Unprintable("private") for _ in range(3))
    group = ExceptionGroup(
        "ordered operation and close failures", [primary, close1, close2]
    )
    failure = store.ArtifactStoreError("read_failed", "study file read failed")
    failure.__cause__ = group
    real_raw, real_study = reader._raw_bytes, bridge.read_preflight_study
    raw_calls = study_calls = 0
    failure_call = {"smoke": 1, "fixture": 2, "final-smoke": 3, "final-fixture": 4}.get(
        phase
    )

    def raw(
        path: Path, limit: int, identity: store.ByteIdentity | None = None
    ) -> bytes:
        nonlocal raw_calls
        raw_calls += 1
        if raw_calls == failure_call:
            raise failure
        return real_raw(path, limit, identity)

    def project(
        index: Path, *, stored_limit: int, decoded_limit: int
    ) -> bridge.PreflightStudyProjection:
        nonlocal study_calls
        study_calls += 1
        if phase == "study":
            raise failure
        return real_study(index, stored_limit=stored_limit, decoded_limit=decoded_limit)

    monkeypatch.setattr(assembly, "_raw_bytes", raw)
    monkeypatch.setattr(assembly, "read_preflight_study", project)
    with pytest.raises(assembly.PreflightPayloadError) as caught:
        _read(sources)
    assert caught.value.__cause__ is failure
    assert failure.__cause__ is group
    assert group.exceptions == (primary, close1, close2)
    assert str(caught.value) == (
        "preflight payload source identities differ"
        if phase.startswith("final")
        else "preflight payload source read failed"
    )
    assert raw_calls == (2 if phase == "study" else failure_call)
    assert study_calls == (0 if phase in ("smoke", "fixture") else 1)


def test_actual_raw_reader_keeps_read_then_descriptor_close_failure_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sources = _sources(tmp_path / "inputs")
    primary, close1, close2 = (_Unprintable("private") for _ in range(3))
    reads = closes = 0
    original_close = os.close

    def fail_read(descriptor: int, size: int) -> bytes:
        nonlocal reads
        reads += 1
        raise primary

    def fail_close(descriptor: int) -> None:
        nonlocal closes
        closes += 1
        original_close(descriptor)
        if closes <= 2:
            raise (close1 if closes == 1 else close2)

    with monkeypatch.context() as patch:
        patch.setattr(os, "read", fail_read)
        patch.setattr(os, "close", fail_close)
        with pytest.raises(assembly.PreflightPayloadError) as caught:
            _read(sources)
    failure = caught.value.__cause__
    assert isinstance(failure, store.ArtifactStoreError)
    group = failure.__cause__
    assert isinstance(group, ExceptionGroup)
    assert group.exceptions == (primary, close1, close2)
    assert reads == 1 and closes > 2


@pytest.mark.parametrize("failure", [KeyboardInterrupt(), MemoryError("allocation")])
def test_original_interruption_or_memory_failure_remains_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: BaseException
) -> None:
    sources = _sources(tmp_path / "inputs")

    def fail(*args: object, **kwargs: object) -> bytes:
        raise failure

    monkeypatch.setattr(assembly, "_raw_bytes", fail)
    with pytest.raises(
        (assembly.PreflightPayloadError, KeyboardInterrupt, MemoryError)
    ) as caught:
        _read(sources)
    assert caught.value is failure or caught.value.__cause__ is failure


@pytest.mark.parametrize("role", ["smoke", "fixture", "study_index"])
@pytest.mark.parametrize("damage", ["symlink", "fifo", "ancestor"])
def test_symlinked_sources_ancestors_and_fifos_fail_without_blocking(
    tmp_path: Path, role: str, damage: str
) -> None:
    sources = _sources(tmp_path / "inputs")
    receipt = cast(store.FileIdentity, getattr(sources, role))
    path = Path(receipt.path)
    if damage == "ancestor":
        alias = tmp_path / "alias"
        alias.symlink_to(path.parent, target_is_directory=True)
        sources = _replace_receipt(
            sources, role, replace(receipt, path=str(alias / path.name))
        )
    else:
        target = tmp_path / "original"
        path.rename(target)
        if damage == "fifo":
            os.mkfifo(path)
        else:
            path.symlink_to(target)
    with pytest.raises(assembly.PreflightPayloadError) as caught:
        _read(sources)
    assert caught.value.reason_code == "read_failed"
    assert caught.value.__cause__ is not None


@pytest.mark.parametrize(
    "schema", ["emend-cpu-snapshot-index-v1", "emend-cpu-diagnostic-v1", "unsupported"]
)
def test_cpu_and_unsupported_study_schemas_fail_through_actual_bridge(
    tmp_path: Path, schema: str
) -> None:
    sources = _sources(tmp_path / "inputs")
    sources.physical.index["schema_version"] = schema
    sources.physical.save_index()
    sources = replace(sources, study_index=_receipt(sources.physical.path))
    with pytest.raises(assembly.PreflightPayloadError) as caught:
        _read(sources)
    assert caught.value.reason_code == "read_failed"
    assert isinstance(caught.value.__cause__, bridge.PreflightStudyError)
    assert caught.value.__cause__.reason_code == "invalid_index"


@pytest.mark.parametrize("name", ["manifest.json", "execution.json"])
def test_raw_role_overlap_with_indexed_study_path_rejected(
    tmp_path: Path, name: str
) -> None:
    sources = _sources(tmp_path / "inputs")
    sources = replace(sources, fixture=_receipt(sources.physical.path.parent / name))
    smoke = _json(Path(sources.smoke.path).read_bytes())
    smoke["fixture_sha256"] = sources.fixture.stored.sha256
    sources = _replace_raw(sources, "smoke", study._encode(smoke))
    with pytest.raises(assembly.PreflightPayloadError) as caught:
        _read(sources)
    assert caught.value.reason_code == "source_mismatch"
    assert isinstance(caught.value.__cause__, ValueError)


def test_hard_link_at_distinct_path_is_charged_separately(tmp_path: Path) -> None:
    sources = _sources(tmp_path / "inputs")
    path = Path(sources.fixture.path)
    path.unlink()
    manifest = sources.physical.path.parent / "manifest.json"
    os.link(manifest, path)
    sources = replace(sources, fixture=_receipt(path))
    smoke = _json(Path(sources.smoke.path).read_bytes())
    smoke["fixture_sha256"] = sources.fixture.stored.sha256
    sources = _replace_raw(sources, "smoke", study._encode(smoke))
    before = _originals(path.parent)
    result = _read(sources, stored_limit=sources.total())
    assert manifest.stat().st_ino == path.stat().st_ino
    linked = [
        file for file in result.physical_files if file.stored == sources.fixture.stored
    ]
    assert {file.path for file in linked} == {str(manifest), str(path)}
    assert result.stored_bytes == sources.total() == sum(map(len, before.values()))
    assert _originals(path.parent) == before


@pytest.mark.parametrize("damage", ["missing", "duplicate", "charge", "over-limit"])
def test_actual_projection_physical_charge_reconciliation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    sources = _sources(tmp_path / "inputs")
    real = bridge.read_preflight_study

    def inconsistent(
        index: Path, *, stored_limit: int, decoded_limit: int
    ) -> bridge.PreflightStudyProjection:
        result = real(index, stored_limit=stored_limit, decoded_limit=decoded_limit)
        if damage == "missing":
            return replace(result, physical_files=result.physical_files[:-1])
        if damage == "duplicate":
            return replace(
                result,
                physical_files=(*result.physical_files, result.physical_files[0]),
            )
        if damage == "charge":
            return replace(result, stored_bytes=result.stored_bytes + 1)
        extra = store.FileIdentity(
            str(tmp_path / "extra"), store.ByteIdentity(1, _sha(b"x"))
        )
        return replace(
            result,
            physical_files=(*result.physical_files, extra),
            stored_bytes=result.stored_bytes + 1,
        )

    monkeypatch.setattr(assembly, "read_preflight_study", inconsistent)
    with pytest.raises(assembly.PreflightPayloadError) as caught:
        _read(sources, stored_limit=sources.total())
    assert caught.value.reason_code == "source_mismatch"
    assert isinstance(caught.value.__cause__, ValueError)


@pytest.mark.parametrize("name", ["study_index", "study_reports"])
def test_actual_projection_logical_bytes_use_strict_parser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    sources = _sources(tmp_path / "inputs")
    real = bridge.read_preflight_study

    def inconsistent(
        index: Path, *, stored_limit: int, decoded_limit: int
    ) -> bridge.PreflightStudyProjection:
        result = real(index, stored_limit=stored_limit, decoded_limit=decoded_limit)
        if name == "study_index":
            return replace(result, study_index=b'{ "unverified":true}')
        return replace(result, study_reports=b'{ "unverified":true}')

    monkeypatch.setattr(assembly, "read_preflight_study", inconsistent)
    with pytest.raises(assembly.PreflightPayloadError) as caught:
        _read(sources)
    assert caught.value.reason_code == "invalid_payload"
    assert isinstance(caught.value.__cause__, ValueError)


@pytest.mark.parametrize(
    "failed_smoke,failed_study", [(True, False), (False, True), (True, True)]
)
def test_failed_fields_costs_repeated_errors_and_historical_pins_are_preserved(
    tmp_path: Path, failed_smoke: bool, failed_study: bool
) -> None:
    payloads = study_fixtures._payloads(failed=failed_study)
    report = _json(payloads.report)
    report.update(
        errors=["retained resource failure", "retained resource failure"],
        cleanup_errors=[{"kind": "close", "stage": "retained"}] * 2,
        costs={"wall_ns": 17, "coverage": "partial"},
        source_pin="historical-study-pin",
    )
    payloads = replace(payloads, report=study._encode(report))
    sources = _sources(tmp_path / "inputs", payloads=payloads)
    if failed_smoke:
        smoke = _json(Path(sources.smoke.path).read_bytes())
        smoke["status"] = "failed"
        smoke["checks"] = dict.fromkeys(_CHECKS, False)
        smoke["errors"] = ["retained failure", "retained failure"]
        sources = _replace_raw(sources, "smoke", study._encode(smoke))
    result = _read(sources)
    outer = _json(result.payload)
    assert outer["status"] == ("failed" if failed_smoke else "passed")
    assert study._encode(outer["smoke"]) == result.smoke
    assert study._encode(outer["fixture"]) == result.fixture
    assert (
        study._encode(_object(outer["study_reports"])["report.json"]) == payloads.report
    )
    assert result.study.payloads == payloads
    assert _json(result.study.payloads.report)["status"] == (
        "failed" if failed_study else "complete"
    )
    assert "environment" not in _object(outer["fixture"])
    assert "study_index" not in _object(outer["smoke"])


def _replace_evidence_payload(index: Path, payload: bytes) -> None:
    (index.parent / "study-preflight.json").write_bytes(payload)
    outer = _json(index.read_bytes())
    entries = cast(list[dict[str, object]], outer["artifacts"])
    receipt = next(item for item in entries if item["role"] == "study-preflight")
    receipt.update(bytes=len(payload), sha256=_sha(payload))
    index.write_bytes(study._encode(outer))


def _assay_sources(
    root: Path,
    version: str,
    *,
    failed_smoke: bool = False,
    failed_study: bool = False,
    source_damage: str | None = None,
) -> tuple[Path, _Sources]:
    root.mkdir()
    # Reuse the unchanged scalar writer, without running its test suite or assay.
    index, _ = assay_fixtures.write_evidence(root)
    preflight = _json((index.parent / "study-preflight.json").read_bytes())
    reports = _object(preflight["study_reports"])
    report = _object(reports["report.json"])
    report["schema_version"] = _LEGACY
    if failed_study:
        report["status"] = "failed"
        report["primary_error"] = {"kind": "resource", "stage": "runtime"}
    payloads = bridge.StudyPayloads(
        study._encode(reports["manifest.json"]),
        study._encode(report),
        study._encode(reports["execution.json"]),
    )
    fixture = _object(preflight["fixture"])
    smoke = _object(preflight["smoke"])
    if failed_smoke:
        smoke["status"] = "failed"
        _object(smoke["checks"])["complete"] = False
    if source_damage == "backend-evidence":
        _object(fixture["backend_evidence"])["sha256"] = "0" * 64
        smoke["fixture_sha256"] = _sha(study._encode(fixture))
    elif source_damage == "execution-source":
        execution = _json(payloads.execution)
        _object(execution["backend_provenance"])["fla_revision"] = (
            "historical-other-source"
        )
        payloads = _replace_execution(payloads, execution)
    sources = _sources(
        root / "retained",
        version,
        payloads=payloads,
        smoke_object=smoke,
        fixture_object=fixture,
    )
    return index, sources


@pytest.mark.parametrize("version", [_LEGACY, _V2])
def test_unchanged_execution_reader_accepts_both_scalar_assemblies(
    tmp_path: Path, version: str
) -> None:
    index, sources = _assay_sources(tmp_path / "scalar", version)
    original_outer = _json(index.read_bytes())
    other_roles = {
        path.name: path.read_bytes()
        for path in index.parent.iterdir()
        if path.name not in ("index.json", "study-preflight.json")
    }
    before = _originals(Path(sources.smoke.path).parent)
    result = _read(sources)
    _replace_evidence_payload(index, result.payload)
    admitted = assay.read_execution_evidence(index)
    assert admitted.path == index
    assert admitted.digest == _sha(index.read_bytes())
    assert (index.parent / "study-preflight.json").read_bytes() == result.payload
    final_outer = _json(index.read_bytes())
    for name in ("resources", "execution", "admission", "schema_version"):
        assert final_outer[name] == original_outer[name]
    assert {
        name: (index.parent / name).read_bytes() for name in other_roles
    } == other_roles
    assert _originals(Path(sources.smoke.path).parent) == before


@pytest.mark.parametrize("version", [_LEGACY, _V2])
@pytest.mark.parametrize("failure", ["smoke", "study", "both"])
def test_unchanged_execution_reader_rejects_preserved_failed_prerequisites(
    tmp_path: Path, version: str, failure: str
) -> None:
    index, sources = _assay_sources(
        tmp_path / "scalar",
        version,
        failed_smoke=failure in ("smoke", "both"),
        failed_study=failure in ("study", "both"),
    )
    result = _read(sources)
    _replace_evidence_payload(index, result.payload)
    assert _json(result.payload)["status"] == (
        "passed" if failure == "study" else "failed"
    )
    assert _json(result.study.payloads.report)["status"] == (
        "complete" if failure == "smoke" else "failed"
    )
    with pytest.raises(assay.AssayAdmissionError):
        assay.read_execution_evidence(index)


@pytest.mark.parametrize("version", [_LEGACY, _V2])
@pytest.mark.parametrize(
    "damage",
    [
        "logical-digest",
        "logical-length",
        "object-drift",
        "backend-evidence",
        "execution-source",
    ],
)
def test_unchanged_execution_reader_rejects_bad_receipts_or_source_bindings(
    tmp_path: Path, version: str, damage: str
) -> None:
    index, sources = _assay_sources(tmp_path / "scalar", version, source_damage=damage)
    result = _read(sources)
    outer = _json(result.payload)
    if damage in ("logical-digest", "logical-length"):
        entries = cast(list[dict[str, object]], _object(outer["study_index"])["files"])
        entries[0]["sha256" if damage == "logical-digest" else "bytes"] = (
            "0" * 64 if damage == "logical-digest" else 1
        )
    elif damage == "object-drift":
        _object(_object(outer["study_reports"])["report.json"])["changed"] = True
    _replace_evidence_payload(index, study._encode(outer))
    with pytest.raises(assay.AssayAdmissionError):
        assay.read_execution_evidence(index)


def test_results_hold_only_frozen_records_bytes_and_tuples(tmp_path: Path) -> None:
    result = _read(_sources(tmp_path / "inputs"))
    records: tuple[
        assembly.PreflightPayload
        | store.ByteIdentity
        | bridge.PreflightStudyProjection
        | bridge.StudyPayloads
        | store.FileIdentity,
        ...,
    ] = (
        result,
        result.identity,
        result.study,
        result.study.payloads,
        *result.physical_files,
    )
    for record in records:
        for field in fields(record):
            assert not isinstance(getattr(record, field.name), dict | list | set)
            with pytest.raises(FrozenInstanceError):
                setattr(record, field.name, None)


@pytest.mark.parametrize("version", [_LEGACY, _V2])
def test_core_subprocess_import_and_operation_deny_scientific_runtime(
    tmp_path: Path, version: str
) -> None:
    sources = _sources(tmp_path / "inputs", version)
    before = _originals(Path(sources.smoke.path).parent)
    expected = _read(sources)
    script = """
import importlib.abc
import json
import sys
blocked = {'torch', 'fla', 'triton', 'tokenizers', 'transformers', 'safetensors', 'numpy'}
def forbidden(name):
    return name.split('.')[0] in blocked or name == 'emend.backend' or name.startswith('emend.backend.')
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if forbidden(fullname):
            raise AssertionError('optional scientific runtime import')
assert not any(forbidden(name) for name in sys.modules)
sys.meta_path.insert(0, Guard())
from emend._artifact_store import ByteIdentity, FileIdentity
from emend._preflight_payload import read_preflight_payload
receipts = [FileIdentity(item['path'], ByteIdentity(item['bytes'], item['sha256'])) for item in json.loads(sys.argv[1])]
result = read_preflight_payload(smoke=receipts[0], fixture=receipts[1], study_index=receipts[2], stored_limit=2000000, decoded_limit=2000000)
assert not any(forbidden(name) for name in sys.modules)
print(json.dumps([result.smoke.hex(), result.fixture.hex(), result.payload.hex(), result.identity.bytes, result.identity.sha256, result.stored_bytes]))
"""
    receipts = [
        {"path": file.path, "bytes": file.stored.bytes, "sha256": file.stored.sha256}
        for file in (sources.smoke, sources.fixture, sources.study_index)
    ]
    result = subprocess.run(
        [sys.executable, "-c", script, json.dumps(receipts)],
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert json.loads(result.stdout) == [
        expected.smoke.hex(),
        expected.fixture.hex(),
        expected.payload.hex(),
        expected.identity.bytes,
        expected.identity.sha256,
        expected.stored_bytes,
    ]
    assert _originals(Path(sources.smoke.path).parent) == before
