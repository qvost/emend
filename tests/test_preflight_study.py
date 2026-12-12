"""Scalar representation controls. These fixtures establish no scientific gate."""

from __future__ import annotations

import hashlib
import importlib.abc
import json
import os
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import FrozenInstanceError, dataclass, replace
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


# The guard covers initial imports as well as every test operation.
with _denial():
    import test_assay as assay_fixtures

    from emend import _artifact_codec as codec
    from emend import _artifact_store as store
    from emend import _preflight_study as bridge
    from emend import _study_artifacts as reader
    from emend import assay, study


@pytest.fixture(autouse=True)
def _block_scientific_imports() -> Iterator[None]:
    with _denial():
        yield


_LEGACY = "emend-replay-study-v1"
_V2 = reader.STUDY_INDEX_SCHEMA
_LIMIT = 2_000_000
_NAMES = ("manifest.json", "report.json", "execution.json")


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _object(value: object) -> dict[str, object]:
    assert type(value) is dict
    return cast(dict[str, object], value)


def _json(payload: bytes) -> dict[str, object]:
    return _object(json.loads(payload))


def _entries(index: dict[str, object]) -> list[dict[str, object]]:
    return cast(list[dict[str, object]], index["files"])


def _payloads(*, failed: bool = False) -> bridge.StudyPayloads:
    execution = study._encode(
        {"raw": {"attestation": "unchanged", "source_pin": "historical"}}
    )
    manifest = study._encode({"execution_evidence_digest": _sha(execution)})
    report = study._encode(
        {
            "schema_version": _LEGACY,
            "manifest": _sha(manifest),
            "status": "failed" if failed else "complete",
            "errors": ["resource failure"] if failed else [],
            "timings": {"wall_ns": 17},
        }
    )
    return bridge.StudyPayloads(manifest, report, execution)


@dataclass(frozen=True)
class _Fixture:
    path: Path
    index: dict[str, object]
    payloads: bridge.StudyPayloads

    def save_index(self) -> None:
        self.path.write_bytes(study._encode(self.index))

    def total(self) -> int:
        return len(self.path.read_bytes()) + sum(
            cast(int, item["bytes"]) for item in _entries(self.index)
        )


def _fixture(
    root: Path,
    version: str = _V2,
    payloads: bridge.StudyPayloads | None = None,
) -> _Fixture:
    root.mkdir(parents=True)
    if payloads is None:
        payloads = _payloads()
    encoded = version == _V2
    physical = {
        "manifest.json": payloads.manifest,
        "report.emend" if encoded else "report.json": codec.encode_artifact(
            payloads.report, stored_limit=_LIMIT, decoded_limit=_LIMIT
        )
        if encoded
        else payloads.report,
        "execution.json": payloads.execution,
    }
    if encoded:
        physical[".emend-terminal.json"] = b" " * reader.STUDY_TERMINAL_BYTES
    entries: list[dict[str, object]] = []
    for name, data in physical.items():
        (root / name).write_bytes(data)
        entry: dict[str, object] = {
            "path": name,
            "bytes": len(data),
            "sha256": _sha(data),
        }
        if encoded:
            entry["encoding"] = "emend-artifact-v1" if name == "report.emend" else "raw"
            if name == "report.emend":
                entry["decoded"] = {
                    "bytes": len(payloads.report),
                    "sha256": _sha(payloads.report),
                }
        entries.append(entry)
    index: dict[str, object] = {"schema_version": version, "files": entries}
    if encoded:
        index["publication_boundary"] = "payloads-and-index"
    fixture = _Fixture(root / "index.json", index, payloads)
    fixture.save_index()
    return fixture


def _read(fixture: _Fixture) -> bridge.PreflightStudyProjection:
    return bridge.read_preflight_study(
        fixture.path, stored_limit=_LIMIT, decoded_limit=_LIMIT
    )


def _originals(fixture: _Fixture) -> dict[str, bytes]:
    return {
        path.name: path.read_bytes()
        for path in fixture.path.parent.iterdir()
        if path.is_file()
    }


def test_versions_have_identical_logical_bytes_and_exact_physical_charges(
    tmp_path: Path,
) -> None:
    fixtures = [_fixture(tmp_path / version, version) for version in (_LEGACY, _V2)]
    projections = []
    for fixture in fixtures:
        before = _originals(fixture)
        projection = bridge.read_preflight_study(
            fixture.path,
            stored_limit=fixture.total(),
            decoded_limit=len(fixture.payloads.report),
        )
        projections.append(projection)
        assert projection.payloads == fixture.payloads
        assert projection.physical_schema == fixture.index["schema_version"]
        assert projection.physical_index_bytes == before["index.json"]
        assert projection.physical_index == store.FileIdentity(
            str(fixture.path),
            store.ByteIdentity(len(before["index.json"]), _sha(before["index.json"])),
        )
        assert (
            projection.stored_bytes == fixture.total() == sum(map(len, before.values()))
        )
        assert projection.stored_bytes == projection.physical_index.stored.bytes + sum(
            file.stored.bytes for file in projection.physical_files
        )
        assert projection.physical_files == tuple(
            sorted(projection.physical_files, key=lambda file: file.path)
        )
        assert len(projection.physical_files) == len(_entries(fixture.index))
        for file in projection.physical_files:
            data = before[Path(file.path).name]
            assert file.stored == store.ByteIdentity(len(data), _sha(data))
        assert _originals(fixture) == before
        logical = _json(projection.study_index)
        assert logical == {
            "schema_version": _LEGACY,
            "files": [
                {"path": name, "bytes": len(data), "sha256": _sha(data)}
                for name, data in zip(
                    _NAMES,
                    (
                        fixture.payloads.manifest,
                        fixture.payloads.report,
                        fixture.payloads.execution,
                    ),
                    strict=True,
                )
            ],
        }
        reports = _json(projection.study_reports)
        assert set(reports) == set(_NAMES)
        assert study._encode(reports) == projection.study_reports
        assert study._encode(logical) == projection.study_index
        for record, field, replacement in (
            (projection, "stored_bytes", 0),
            (projection.payloads, "report", b"changed"),
        ):
            with pytest.raises(FrozenInstanceError):
                setattr(record, field, replacement)
    legacy, encoded = projections
    assert legacy.payloads == encoded.payloads
    assert legacy.study_index == encoded.study_index
    assert legacy.study_reports == encoded.study_reports
    assert {Path(file.path).name for file in legacy.physical_files} == set(_NAMES)
    assert {Path(file.path).name for file in encoded.physical_files} == {
        "manifest.json",
        "report.emend",
        "execution.json",
        ".emend-terminal.json",
    }
    terminal = next(
        file
        for file in encoded.physical_files
        if Path(file.path).name == ".emend-terminal.json"
    )
    assert terminal.stored == store.ByteIdentity(1024, _sha(b" " * 1024))


@pytest.mark.parametrize("version", [_LEGACY, _V2])
@pytest.mark.parametrize(
    "damage",
    [
        "missing-execution",
        "unsupported-schema",
        "cpu-schema",
        "unknown-name",
        "duplicate-name",
        "traversal",
        "absolute-name",
        "extra-index-field",
        "extra-entry-field",
        "bad-marker",
        "bool-bytes",
        "negative-bytes",
        "bad-digest",
        "uppercase-digest",
        "files-type",
        "entry-type",
        "extra-file",
    ],
)
def test_invalid_index_rejected_before_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str, damage: str
) -> None:
    fixture = _fixture(tmp_path / "study", version)
    entries = _entries(fixture.index)
    report = entries[1]
    if damage == "missing-execution":
        entries[:] = [item for item in entries if item["path"] != "execution.json"]
    elif damage == "unsupported-schema":
        fixture.index["schema_version"] = "unknown"
    elif damage == "cpu-schema":
        fixture.index["schema_version"] = "emend-cpu-snapshot-index-v1"
    elif damage == "unknown-name":
        report["path"] = "unknown.json"
    elif damage == "duplicate-name":
        entries[-1] = dict(entries[0])
    elif damage == "traversal":
        report["path"] = "../report.json"
    elif damage == "absolute-name":
        report["path"] = str(fixture.path.parent / "report.json")
    elif damage == "extra-index-field":
        fixture.index["extra"] = True
    elif damage == "extra-entry-field":
        report["extra"] = True
    elif damage == "bad-marker":
        report["encoding"] = "raw"
    elif damage == "bool-bytes":
        report["bytes"] = True
    elif damage == "negative-bytes":
        report["bytes"] = -1
    elif damage == "bad-digest":
        report["sha256"] = "invalid"
    elif damage == "uppercase-digest":
        report["sha256"] = "A" * 64
    elif damage == "files-type":
        fixture.index["files"] = {}
    elif damage == "entry-type":
        cast(list[object], entries)[0] = []
    elif damage == "extra-file":
        entries.append({"path": "extra.json", "bytes": 0, "sha256": _sha(b"")})
    else:
        raise AssertionError(damage)
    fixture.save_index()

    def forbidden(*args: object, **kwargs: object) -> reader.StudyArtifacts:
        pytest.fail("invalid first index reached the ordinary reader")

    monkeypatch.setattr(bridge, "read_study_artifacts", forbidden)
    with pytest.raises(bridge.PreflightStudyError) as caught:
        _read(fixture)
    assert caught.value.reason_code == "invalid_index"
    assert caught.value.__cause__ is not None


@pytest.mark.parametrize(
    "damage",
    ["boundary", "missing-terminal", "decoded-fields", "decoded-bool", "raw-marker"],
)
def test_encoded_index_fields(tmp_path: Path, damage: str) -> None:
    fixture = _fixture(tmp_path / "study")
    entries = _entries(fixture.index)
    if damage == "boundary":
        fixture.index["publication_boundary"] = "complete"
    elif damage == "missing-terminal":
        entries.pop()
    elif damage == "decoded-fields":
        _object(entries[1]["decoded"])["extra"] = 1
    elif damage == "decoded-bool":
        _object(entries[1]["decoded"])["bytes"] = True
    else:
        entries[0]["encoding"] = "emend-artifact-v1"
    fixture.save_index()
    with pytest.raises(bridge.PreflightStudyError) as caught:
        _read(fixture)
    assert caught.value.reason_code == "invalid_index"


@pytest.mark.parametrize("version", [_LEGACY, _V2])
@pytest.mark.parametrize("name", ["manifest", "report", "execution"])
@pytest.mark.parametrize("damage", ["digest", "size"])
def test_changed_stored_receipts_are_rejected(
    tmp_path: Path, version: str, name: str, damage: str
) -> None:
    fixture = _fixture(tmp_path / "study", version)
    entry = next(
        item for item in _entries(fixture.index) if str(item["path"]).startswith(name)
    )
    entry["sha256" if damage == "digest" else "bytes"] = (
        "0" * 64 if damage == "digest" else cast(int, entry["bytes"]) + 1
    )
    fixture.save_index()
    with pytest.raises(bridge.PreflightStudyError) as caught:
        _read(fixture)
    assert caught.value.reason_code == "read_failed"
    assert caught.value.__cause__ is not None


@pytest.mark.parametrize("damage", ["decoded-digest", "decoded-size", "codec"])
def test_encoded_receipt_and_codec_rejected(tmp_path: Path, damage: str) -> None:
    fixture = _fixture(tmp_path / "study")
    entry = _entries(fixture.index)[1]
    if damage == "codec":
        payload = b"x" * cast(int, entry["bytes"])
        (fixture.path.parent / "report.emend").write_bytes(payload)
        entry["sha256"] = _sha(payload)
    else:
        _object(entry["decoded"])[
            "sha256" if damage == "decoded-digest" else "bytes"
        ] = "0" * 64 if damage == "decoded-digest" else len(fixture.payloads.report) + 1
    fixture.save_index()
    with pytest.raises(bridge.PreflightStudyError) as caught:
        _read(fixture)
    assert caught.value.reason_code == "read_failed"


@pytest.mark.parametrize("damage", ["missing", "nonblank", "short", "identity"])
def test_terminal_is_verified_and_charged(tmp_path: Path, damage: str) -> None:
    fixture = _fixture(tmp_path / "study")
    path = fixture.path.parent / ".emend-terminal.json"
    entry = _entries(fixture.index)[-1]
    if damage == "missing":
        path.unlink()
    elif damage == "identity":
        entry["sha256"] = "0" * 64
    else:
        data = b"x" * 1024 if damage == "nonblank" else b" " * 1023
        path.write_bytes(data)
        entry["bytes"], entry["sha256"] = len(data), _sha(data)
    fixture.save_index()
    with pytest.raises(bridge.PreflightStudyError) as caught:
        _read(fixture)
    assert caught.value.reason_code == "read_failed"


@pytest.mark.parametrize("name", ["stored_limit", "decoded_limit"])
@pytest.mark.parametrize("value", [True, False, 0, -1, 1.2, "100"])
def test_exact_positive_limits_precede_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, value: object
) -> None:
    def forbidden(*args: object, **kwargs: object) -> bytes:
        pytest.fail("invalid limit reached I/O")

    monkeypatch.setattr(bridge, "_raw_bytes", forbidden)
    limits = {"stored_limit": _LIMIT, "decoded_limit": _LIMIT}
    limits[name] = cast(int, value)
    with pytest.raises(bridge.PreflightStudyError) as caught:
        bridge.read_preflight_study(tmp_path / "index.json", **limits)
    assert caught.value.reason_code == "invalid_argument"
    assert isinstance(caught.value.__cause__, ValueError)


def test_aggregate_and_decoded_limits_precede_payload_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _fixture(tmp_path / "study")

    def forbidden(*args: object, **kwargs: object) -> reader.StudyArtifacts:
        pytest.fail("over-limit first index reached payload verification")

    monkeypatch.setattr(bridge, "read_study_artifacts", forbidden)
    with pytest.raises(bridge.PreflightStudyError) as caught:
        bridge.read_preflight_study(
            fixture.path, stored_limit=fixture.total() - 1, decoded_limit=_LIMIT
        )
    assert caught.value.reason_code == "invalid_index"
    with pytest.raises(bridge.PreflightStudyError) as caught:
        bridge.read_preflight_study(
            fixture.path,
            stored_limit=_LIMIT,
            decoded_limit=len(fixture.payloads.report) - 1,
        )
    assert caught.value.reason_code == "invalid_index"
    _object(_entries(fixture.index)[1]["decoded"])["bytes"] = (
        reader.STUDY_DECODED_LIMIT + 1
    )
    fixture.save_index()
    with pytest.raises(bridge.PreflightStudyError) as caught:
        bridge.read_preflight_study(
            fixture.path,
            stored_limit=_LIMIT,
            decoded_limit=reader.STUDY_DECODED_LIMIT + 1,
        )
    assert caught.value.reason_code == "invalid_index"


def test_index_read_is_bounded(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path / "study")
    with pytest.raises(bridge.PreflightStudyError) as caught:
        bridge.read_preflight_study(fixture.path, stored_limit=1, decoded_limit=_LIMIT)
    assert caught.value.reason_code == "read_failed"
    fixture.path.write_bytes(b" " * (reader.STUDY_INDEX_LIMIT + 1))
    with pytest.raises(bridge.PreflightStudyError) as caught:
        _read(fixture)
    assert caught.value.reason_code == "read_failed"


_BAD_JSON: list[tuple[str, bytes, type[Exception]]] = [
    ("duplicate", b'{"a":1,"a":2}', ValueError),
    ("nested-duplicate", b'{"a":{"b":1,"b":2}}', ValueError),
    ("nan", b'{"a":NaN}', ValueError),
    ("infinity", b'{"a":Infinity}', ValueError),
    ("negative-infinity", b'{"a":-Infinity}', ValueError),
    ("overflow", b'{"a":1e999}', ValueError),
    ("nested-overflow", b'{"a":[-1e999]}', ValueError),
    ("whitespace", b'{ "a":1}', ValueError),
    ("order", b'{"b":1,"a":2}', ValueError),
    ("escape", b'{"a":"\\u0061"}', ValueError),
    ("utf8", '{"a":"é"}'.encode(), ValueError),
    ("list", b"[]", ValueError),
    ("scalar", b"null", ValueError),
    ("malformed", b"{", json.JSONDecodeError),
    ("unicode", b'{"a":"\xff"}', UnicodeError),
    ("surrogate", b'{"a":"\\ud800"}', UnicodeError),
    ("surrogate-key", b'{"\\udfff":1}', UnicodeError),
    ("bom", b"\xef\xbb\xbf{}", json.JSONDecodeError),
    ("recursion", b'{"a":' + b"[" * 1500 + b"0" + b"]" * 1500 + b"}", RecursionError),
]


@pytest.mark.parametrize("name", ["manifest", "report", "execution", "index"])
@pytest.mark.parametrize("case,payload,cause", _BAD_JSON, ids=[x[0] for x in _BAD_JSON])
def test_strict_canonical_objects_retain_causes(
    tmp_path: Path, name: str, case: str, payload: bytes, cause: type[Exception]
) -> None:
    payloads = _payloads()
    if name != "index":
        payloads = replace(payloads, **{name: payload})
    fixture = _fixture(tmp_path / "study", payloads=payloads)
    if name == "index":
        fixture.path.write_bytes(payload)
    with pytest.raises(bridge.PreflightStudyError) as caught:
        _read(fixture)
    assert caught.value.reason_code == (
        "invalid_index" if name == "index" else "invalid_payload"
    ), case
    assert isinstance(caught.value.__cause__, cause)


@pytest.mark.parametrize("version", [_LEGACY, _V2])
@pytest.mark.parametrize("damage", ["report-schema", "manifest", "execution", "upper"])
def test_report_schema_and_exact_digest_bindings(
    tmp_path: Path, version: str, damage: str
) -> None:
    payloads = _payloads()
    report = _json(payloads.report)
    manifest = _json(payloads.manifest)
    if damage == "report-schema":
        report["schema_version"] = "emend-cpu-diagnostic-v1"
    elif damage == "manifest":
        report["manifest"] = "0" * 64
    elif damage == "execution":
        manifest["execution_evidence_digest"] = "0" * 64
        payloads = replace(payloads, manifest=study._encode(manifest))
        report["manifest"] = _sha(payloads.manifest)
    else:
        report["manifest"] = _sha(payloads.manifest).upper()
    payloads = replace(payloads, report=study._encode(report))
    fixture = _fixture(tmp_path / "study", version, payloads)
    with pytest.raises(bridge.PreflightStudyError) as caught:
        _read(fixture)
    assert caught.value.reason_code == (
        "invalid_payload" if damage == "report-schema" else "binding_mismatch"
    )
    assert isinstance(caught.value.__cause__, ValueError)


def test_failed_status_and_raw_attestation_are_preserved(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path / "study", payloads=_payloads(failed=True))
    result = _read(fixture)
    assert result.payloads == fixture.payloads
    assert _json(result.payloads.report)["status"] == "failed"
    assert _json(result.payloads.report)["errors"] == ["resource failure"]
    assert study._encode(_json(result.study_reports)["execution.json"]) == (
        fixture.payloads.execution
    )


@pytest.mark.parametrize("phase", ["before-reader", "after-reader"])
def test_index_mutation_at_both_boundaries_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    fixture = _fixture(tmp_path / "study")
    real = reader.read_study_artifacts
    calls = 0

    def changed_index() -> None:
        # The ordinary reader accepts order changes. The bridge binds exact bytes.
        _entries(fixture.index).reverse()
        fixture.save_index()

    def mutate(
        index: Path, *, stored_limit: int, decoded_limit: int
    ) -> reader.StudyArtifacts:
        nonlocal calls
        calls += 1
        if phase == "before-reader":
            changed_index()
        result = real(index, stored_limit=stored_limit, decoded_limit=decoded_limit)
        if phase == "after-reader":
            changed_index()
        return result

    monkeypatch.setattr(bridge, "read_study_artifacts", mutate)
    with pytest.raises(bridge.PreflightStudyError) as caught:
        _read(fixture)
    assert caught.value.reason_code == "identity_mismatch"
    assert calls == 1
    assert isinstance(caught.value.__cause__, store.ArtifactStoreError)


@pytest.mark.parametrize(
    "damage", ["schema", "paths", "stored", "manifest", "execution", "report", "null"]
)
def test_actual_reader_return_reconciled_to_first_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    fixture = _fixture(tmp_path / "study")
    real = reader.read_study_artifacts

    def inconsistent(
        index: Path, *, stored_limit: int, decoded_limit: int
    ) -> reader.StudyArtifacts:
        result = real(index, stored_limit=stored_limit, decoded_limit=decoded_limit)
        if damage == "schema":
            return replace(result, index_schema=_LEGACY)
        if damage == "paths":
            return replace(result, files=result.files[:-1])
        if damage == "stored":
            first = result.files[0]
            wrong = replace(first, stored=store.ByteIdentity(0, _sha(b"")))
            return replace(result, files=(wrong, *result.files[1:]))
        if damage == "null":
            return replace(result, execution=None)
        if damage == "manifest":
            return replace(result, manifest=b"{}")
        if damage == "execution":
            return replace(result, execution=b"{}")
        return replace(result, report=b"{}")

    monkeypatch.setattr(bridge, "read_study_artifacts", inconsistent)
    with pytest.raises(bridge.PreflightStudyError) as caught:
        _read(fixture)
    assert caught.value.reason_code == "identity_mismatch"
    assert isinstance(caught.value.__cause__, ValueError)


@pytest.mark.parametrize("phase", ["first-index", "reader", "final-index"])
def test_read_failure_retains_ordered_original_causes_without_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    fixture = _fixture(tmp_path / "study")
    primary = OSError("sensitive original read text")
    close = OSError("sensitive descriptor close text")
    group = ExceptionGroup("ordered operation and close failures", [primary, close])
    source = store.ArtifactStoreError("read_failed", "study file read failed")
    source.__cause__ = group
    raw = reader._raw_bytes
    raw_calls = 0
    reader_calls = 0
    real_reader = reader.read_study_artifacts

    def fail_raw(
        path: Path, limit: int, identity: store.ByteIdentity | None = None
    ) -> bytes:
        nonlocal raw_calls
        raw_calls += 1
        if phase == "first-index" or (phase == "final-index" and raw_calls == 2):
            raise source
        return raw(path, limit, identity)

    def fail_reader(
        index: Path, *, stored_limit: int, decoded_limit: int
    ) -> reader.StudyArtifacts:
        nonlocal reader_calls
        reader_calls += 1
        if phase == "reader":
            raise source
        return real_reader(
            index, stored_limit=stored_limit, decoded_limit=decoded_limit
        )

    monkeypatch.setattr(bridge, "_raw_bytes", fail_raw)
    monkeypatch.setattr(bridge, "read_study_artifacts", fail_reader)
    with pytest.raises(bridge.PreflightStudyError) as caught:
        _read(fixture)
    assert caught.value.__cause__ is source
    assert source.__cause__ is group
    assert group.exceptions == (primary, close)
    assert "sensitive" not in str(caught.value)
    assert raw_calls == (2 if phase == "final-index" else 1)
    assert reader_calls == (0 if phase == "first-index" else 1)


@pytest.mark.parametrize("error", [KeyboardInterrupt(), MemoryError("allocation")])
def test_interrupt_or_memory_failure_retains_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: BaseException
) -> None:
    fixture = _fixture(tmp_path / "study")

    def fail(*args: object, **kwargs: object) -> bytes:
        raise error

    monkeypatch.setattr(bridge, "_raw_bytes", fail)
    with pytest.raises((bridge.PreflightStudyError, KeyboardInterrupt)) as caught:
        _read(fixture)
    assert caught.value is error or caught.value.__cause__ is error


@pytest.mark.parametrize("damage", ["symlink", "fifo"])
@pytest.mark.parametrize(
    "name",
    [
        "index.json",
        "manifest.json",
        "report.emend",
        "execution.json",
        ".emend-terminal.json",
    ],
)
def test_symlink_and_fifo_fail_without_blocking(
    tmp_path: Path, damage: str, name: str
) -> None:
    fixture = _fixture(tmp_path / "study")
    path = fixture.path.parent / name
    data = path.read_bytes()
    path.unlink()
    if damage == "symlink":
        target = fixture.path.parent / "target"
        target.write_bytes(data)
        path.symlink_to(target)
    else:
        os.mkfifo(path)
    with pytest.raises(bridge.PreflightStudyError) as caught:
        _read(fixture)
    assert caught.value.reason_code == "read_failed"
    assert caught.value.__cause__ is not None


def test_symlinked_ancestor_is_not_resolved(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path / "real")
    alias = tmp_path / "alias"
    alias.symlink_to(fixture.path.parent, target_is_directory=True)
    with pytest.raises(bridge.PreflightStudyError) as caught:
        bridge.read_preflight_study(
            alias / "index.json", stored_limit=_LIMIT, decoded_limit=_LIMIT
        )
    assert caught.value.reason_code == "read_failed"


def test_relative_path_and_no_output_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _fixture(tmp_path / "study")
    monkeypatch.chdir(tmp_path)
    result = bridge.read_preflight_study(
        Path("study/index.json"), stored_limit=_LIMIT, decoded_limit=_LIMIT
    )
    assert result.physical_index.path == str(fixture.path)
    missing = tmp_path / "missing" / "index.json"
    with pytest.raises(bridge.PreflightStudyError):
        bridge.read_preflight_study(missing, stored_limit=_LIMIT, decoded_limit=_LIMIT)
    assert not missing.parent.exists()
    with pytest.raises(bridge.PreflightStudyError) as caught:
        bridge.read_preflight_study(
            Path("study/../study/index.json"), stored_limit=_LIMIT, decoded_limit=_LIMIT
        )
    assert caught.value.reason_code == "invalid_argument"


def _replace_preflight(evidence_index: Path, preflight: dict[str, object]) -> None:
    data = study._encode(preflight)
    (evidence_index.parent / "study-preflight.json").write_bytes(data)
    outer = _json(evidence_index.read_bytes())
    entries = cast(list[dict[str, object]], outer["artifacts"])
    receipt = next(item for item in entries if item["role"] == "study-preflight")
    receipt["bytes"], receipt["sha256"] = len(data), _sha(data)
    evidence_index.write_bytes(study._encode(outer))


def _assay_fixture(
    root: Path, version: str, *, failed: bool = False
) -> tuple[Path, _Fixture, bridge.PreflightStudyProjection, dict[str, object]]:
    root.mkdir()
    # Reuse the unchanged scalar helper without running its test suite.
    evidence_index, _ = assay_fixtures.write_evidence(root)
    preflight = _json((evidence_index.parent / "study-preflight.json").read_bytes())
    reports = _object(preflight["study_reports"])
    report = _object(reports["report.json"])
    report["schema_version"] = _LEGACY
    if failed:
        report["status"] = "failed"
        report["primary_error"] = {"kind": "resource", "stage": "runtime"}
    payloads = bridge.StudyPayloads(
        study._encode(reports["manifest.json"]),
        study._encode(report),
        study._encode(reports["execution.json"]),
    )
    fixture = _fixture(root / "physical-study", version, payloads)
    result = _read(fixture)
    preflight["study_index"] = _json(result.study_index)
    preflight["study_reports"] = _json(result.study_reports)
    _replace_preflight(evidence_index, preflight)
    return evidence_index, fixture, result, preflight


@pytest.mark.parametrize("version", [_LEGACY, _V2])
def test_unchanged_execution_reader_accepts_both_scalar_projections(
    tmp_path: Path, version: str
) -> None:
    evidence_index, fixture, projection, preflight = _assay_fixture(
        tmp_path / "scalar", version
    )
    before = _originals(fixture)
    result = assay.read_execution_evidence(evidence_index)
    assert result.path == evidence_index
    assert result.digest == _sha(evidence_index.read_bytes())
    assert preflight["study_index"] == _json(projection.study_index)
    assert _originals(fixture) == before


@pytest.mark.parametrize("version", [_LEGACY, _V2])
@pytest.mark.parametrize(
    "damage", ["logical-digest", "object-drift", "direct-v2", "failed"]
)
def test_unchanged_execution_reader_rejects_altered_or_failed_logical_evidence(
    tmp_path: Path, version: str, damage: str
) -> None:
    evidence_index, fixture, projection, preflight = _assay_fixture(
        tmp_path / "scalar", version, failed=damage == "failed"
    )
    if damage == "logical-digest":
        _entries(_object(preflight["study_index"]))[0]["sha256"] = "0" * 64
    elif damage == "object-drift":
        _object(_object(preflight["study_reports"])["report.json"])["changed"] = True
    elif damage == "direct-v2":
        encoded = (
            fixture
            if version == _V2
            else _fixture(tmp_path / "encoded", payloads=projection.payloads)
        )
        preflight["study_index"] = encoded.index
    else:
        assert _json(projection.payloads.report)["status"] == "failed"
    _replace_preflight(evidence_index, preflight)
    with pytest.raises(assay.AssayAdmissionError):
        assay.read_execution_evidence(evidence_index)


@pytest.mark.parametrize("version", [_LEGACY, _V2])
def test_rewriting_only_failed_status_does_not_pass_prerequisites(
    tmp_path: Path, version: str
) -> None:
    evidence_index, _, projection, preflight = _assay_fixture(
        tmp_path / "scalar", version, failed=True
    )
    reports = _json(projection.study_reports)
    _object(reports["report.json"])["status"] = "complete"
    preflight["study_reports"] = reports
    # Even a rehashed logical report retains its runtime failure.
    logical = _json(projection.study_index)
    report = study._encode(reports["report.json"])
    entry = next(item for item in _entries(logical) if item["path"] == "report.json")
    entry["bytes"], entry["sha256"] = len(report), _sha(report)
    preflight["study_index"] = logical
    _replace_preflight(evidence_index, preflight)
    with pytest.raises(assay.AssayAdmissionError):
        assay.read_execution_evidence(evidence_index)


@pytest.mark.parametrize("version", [_LEGACY, _V2])
def test_core_subprocess_import_and_operation_preserve_bytes(
    tmp_path: Path, version: str
) -> None:
    fixture = _fixture(tmp_path / "study", version)
    before = _originals(fixture)
    expected = _read(fixture)
    source_paths = (
        "src/emend/_study_artifacts.py",
        "src/emend/study.py",
        "src/emend/assay.py",
        "src/emend/_artifact_store.py",
        "tests/test_assay.py",
        "tests/test_study_artifacts.py",
    )
    source_before = {path: Path(path).read_bytes() for path in source_paths}
    script = """
import importlib.abc
import json
import sys
from pathlib import Path
blocked = {'torch','fla','triton','tokenizers','transformers','safetensors','numpy'}
def forbidden(name):
    return name.split('.')[0] in blocked or name == 'emend.backend' or name.startswith('emend.backend.')
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if forbidden(fullname):
            raise AssertionError('optional scientific runtime import')
sys.meta_path.insert(0, Guard())
from emend._preflight_study import read_preflight_study
result = read_preflight_study(Path(sys.argv[1]), stored_limit=2000000, decoded_limit=2000000)
assert not any(forbidden(name) for name in sys.modules)
print(json.dumps([result.payloads.manifest.hex(), result.payloads.report.hex(), result.payloads.execution.hex(), result.study_index.hex(), result.study_reports.hex()]))
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(fixture.path)],
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert json.loads(result.stdout) == [
        data.hex()
        for data in (
            expected.payloads.manifest,
            expected.payloads.report,
            expected.payloads.execution,
            expected.study_index,
            expected.study_reports,
        )
    ]
    assert _originals(fixture) == before
    assert {path: Path(path).read_bytes() for path in source_paths} == source_before
