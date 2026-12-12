"""Byte-only study format checks on disposable files."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest

from emend import _artifact_codec as codec
from emend import _study_artifacts as reader
from emend._artifact_store import ArtifactStoreError


def encode(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("ascii")


def fixture(
    root: Path, *, version: str = reader.STUDY_INDEX_SCHEMA, execution: bool = True
) -> tuple[Path, dict[str, object], bytes]:
    root.mkdir(parents=True, exist_ok=True)
    report = b'{ "exact": [1,2,3], "schema_version": "emend-replay-study-v1" }\n'
    encoded = version == reader.STUDY_INDEX_SCHEMA
    payloads = {
        "manifest.json": b'{ "unchanged":true }\n',
        "report.emend" if encoded else "report.json": codec.encode_artifact(
            report, stored_limit=10000, decoded_limit=10000
        )
        if encoded
        else report,
    }
    if execution:
        payloads["execution.json"] = b'{ "raw": "attestation" }\n'
    if encoded:
        payloads[".emend-terminal.json"] = b" " * 1024
    entries = []
    for name, payload in payloads.items():
        (root / name).write_bytes(payload)
        entry: dict[str, object] = {
            "path": name,
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
        if encoded:
            entry["encoding"] = "emend-artifact-v1" if name == "report.emend" else "raw"
            if name == "report.emend":
                entry["decoded"] = {
                    "bytes": len(report),
                    "sha256": hashlib.sha256(report).hexdigest(),
                }
        entries.append(entry)
    index: dict[str, object] = {"schema_version": version, "files": entries}
    if encoded:
        index["publication_boundary"] = "payloads-and-index"
    path = root / "index.json"
    path.write_bytes(encode(index))
    return path, index, report


def entries(index: dict[str, object]) -> list[dict[str, object]]:
    return cast(list[dict[str, object]], index["files"])


@pytest.mark.parametrize(
    "version", ["emend-replay-study-v1", reader.STUDY_INDEX_SCHEMA]
)
@pytest.mark.parametrize("execution", [False, True])
def test_both_versions_preserve_exact_bytes(
    tmp_path: Path, version: str, execution: bool
) -> None:
    path, index, report = fixture(tmp_path, version=version, execution=execution)
    size = path.stat().st_size + sum(
        cast(int, item["bytes"]) for item in entries(index)
    )
    result = reader.read_study_artifacts(
        path, stored_limit=size, decoded_limit=len(report)
    )
    assert result.report == report
    assert result.manifest == b'{ "unchanged":true }\n'
    assert result.execution == (b'{ "raw": "attestation" }\n' if execution else None)
    assert result.index_schema == version
    assert tuple(file.path for file in result.files) == tuple(
        sorted(file.path for file in result.files)
    )
    for file in result.files:
        raw = Path(file.path).read_bytes()
        assert file.stored.bytes == len(raw)
        assert file.stored.sha256 == hashlib.sha256(raw).hexdigest()
    with pytest.raises(ValueError):
        reader.read_study_artifacts(
            path, stored_limit=size - 1, decoded_limit=len(report)
        )
    with pytest.raises(ValueError):
        reader.read_study_artifacts(
            path, stored_limit=size, decoded_limit=len(report) - 1
        )


@pytest.mark.parametrize(
    "damage",
    [
        "unknown",
        "missing-schema",
        "duplicate",
        "mixed",
        "escape",
        "absolute",
        "unknown-file",
        "extra-field",
        "raw-report",
        "boundary",
        "bool-bytes",
        "negative",
        "hash",
        "decoded-bool",
        "decoded-extra",
        "missing-manifest",
        "missing-terminal",
        "too-many",
    ],
)
def test_structure_rejected_before_payload_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    path, index, _ = fixture(tmp_path)
    items = entries(index)
    report = next(item for item in items if item["path"] == "report.emend")
    if damage == "unknown":
        index["schema_version"] = "unknown"
    elif damage == "missing-schema":
        index.pop("schema_version")
    elif damage == "duplicate":
        items[-1] = dict(items[0])
    elif damage == "mixed":
        report["path"] = "report.json"
    elif damage == "escape":
        report["path"] = "../report.emend"
    elif damage == "absolute":
        report["path"] = str(tmp_path / "report.emend")
    elif damage == "unknown-file":
        report["path"] = "unknown"
    elif damage == "extra-field":
        index["extra"] = True
    elif damage == "raw-report":
        report["encoding"] = "raw"
    elif damage == "boundary":
        index["publication_boundary"] = "complete"
    elif damage == "bool-bytes":
        report["bytes"] = True
    elif damage == "negative":
        report["bytes"] = -1
    elif damage == "hash":
        report["sha256"] = "A" * 64
    elif damage == "decoded-bool":
        cast(dict[str, object], report["decoded"])["bytes"] = True
    elif damage == "decoded-extra":
        cast(dict[str, object], report["decoded"])["extra"] = True
    elif damage == "missing-manifest":
        items.remove(items[0])
    elif damage == "missing-terminal":
        items[:] = [item for item in items if item["path"] != ".emend-terminal.json"]
    else:
        items.extend([dict(report), dict(report)])
    path.write_bytes(encode(index))
    real_open = os.open

    def index_only(
        name: str, flags: int, mode: int = 0o777, *, dir_fd: int | None = None
    ) -> int:
        if not flags & os.O_DIRECTORY:
            assert name == "index.json"
        return real_open(name, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", index_only)
    with pytest.raises(ValueError):
        reader.read_study_artifacts(path, stored_limit=10000, decoded_limit=10000)


@pytest.mark.parametrize("damage", ["encoding", "decoded", "mixed"])
def test_legacy_has_no_encoded_fields(tmp_path: Path, damage: str) -> None:
    path, index, _ = fixture(tmp_path, version="emend-replay-study-v1")
    item = entries(index)[1]
    if damage == "encoding":
        item["encoding"] = "raw"
    elif damage == "decoded":
        item["decoded"] = {"bytes": 1, "sha256": "0" * 64}
    else:
        item["path"] = "report.emend"
    path.write_bytes(encode(index))
    with pytest.raises(ValueError):
        reader.read_study_artifacts(path, stored_limit=10000, decoded_limit=10000)


@pytest.mark.parametrize("bad", [True, False, 0, -1, 1.2, "100"])
def test_exact_positive_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: object
) -> None:
    def forbidden(*args: object, **kwargs: object) -> int:
        pytest.fail("invalid limit opened a file")

    monkeypatch.setattr(os, "open", forbidden)
    for name in ("stored_limit", "decoded_limit"):
        limits = {"stored_limit": 10000, "decoded_limit": 10000}
        limits[name] = cast(int, bad)
        with pytest.raises(ValueError):
            reader.read_study_artifacts(tmp_path / "index.json", **limits)


def test_deep_index_has_fixed_structural_error(tmp_path: Path) -> None:
    path, _, _ = fixture(tmp_path)
    path.write_bytes(b'{"nested":' + b"[" * 1500 + b"0" + b"]" * 1500 + b"}")
    with pytest.raises(ValueError, match="invalid study artifact structure") as caught:
        reader.read_study_artifacts(path, stored_limit=10000, decoded_limit=10000)
    assert isinstance(caught.value.__cause__, RecursionError)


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
@pytest.mark.parametrize(
    "damage", ["symlink", "fifo", "directory", "growth", "truncate", "hash"]
)
def test_rejects_hostile_files(tmp_path: Path, name: str, damage: str) -> None:
    path, _, _ = fixture(tmp_path)
    leaf = tmp_path / name
    data = leaf.read_bytes()
    leaf.unlink()
    if damage == "symlink":
        target = tmp_path / "other"
        target.write_bytes(data)
        leaf.symlink_to(target)
    elif damage == "fifo":
        os.mkfifo(leaf)
    elif damage == "directory":
        leaf.mkdir()
    elif damage == "growth":
        leaf.write_bytes(data + b"x")
    elif damage == "truncate":
        leaf.write_bytes(data[:-1])
    else:
        leaf.write_bytes(b"x" * len(data))
    with pytest.raises((ValueError, ArtifactStoreError)):
        reader.read_study_artifacts(path, stored_limit=10000, decoded_limit=10000)


def test_symlinked_ancestor_is_not_resolved(tmp_path: Path) -> None:
    real = tmp_path / "real"
    fixture(real)
    alias = tmp_path / "alias"
    alias.symlink_to(real, target_is_directory=True)
    with pytest.raises(ArtifactStoreError):
        reader.read_study_artifacts(
            alias / "index.json", stored_limit=10000, decoded_limit=10000
        )


def test_declared_decoded_limit_precedes_payload_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, index, _ = fixture(tmp_path)
    cast(dict[str, object], entries(index)[1]["decoded"])["bytes"] = (
        reader.STUDY_DECODED_LIMIT + 1
    )
    path.write_bytes(encode(index))

    def forbidden(*args: object, **kwargs: object) -> bytes:
        pytest.fail("oversized report reached decoder")

    monkeypatch.setattr(reader, "read_stored_artifact", forbidden)
    original = reader._raw_bytes

    def index_only(p: Path, limit: int, identity: object = None) -> bytes:
        assert p == path
        return original(p, limit)

    monkeypatch.setattr(reader, "_raw_bytes", index_only)
    with pytest.raises(ValueError):
        reader.read_study_artifacts(
            path, stored_limit=10000, decoded_limit=reader.STUDY_DECODED_LIMIT + 1
        )


def test_index_one_byte_bound(tmp_path: Path) -> None:
    path, _, _ = fixture(tmp_path)
    data = path.read_bytes()
    path.write_bytes(data.ljust(reader.STUDY_INDEX_LIMIT, b" "))
    reader.read_study_artifacts(path, stored_limit=100000, decoded_limit=10000)
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ArtifactStoreError):
        reader.read_study_artifacts(path, stored_limit=100000, decoded_limit=10000)


@pytest.mark.parametrize(
    "damage", ["decoded-hash", "decoded-size", "codec", "terminal"]
)
def test_rehashed_corruption_is_rejected(tmp_path: Path, damage: str) -> None:
    path, index, _ = fixture(tmp_path)
    item = entries(index)[1]
    if damage.startswith("decoded"):
        cast(dict[str, object], item["decoded"])[
            "sha256" if damage == "decoded-hash" else "bytes"
        ] = "0" * 64 if damage == "decoded-hash" else 1
    else:
        name = "report.emend" if damage == "codec" else ".emend-terminal.json"
        item = next(item for item in entries(index) if item["path"] == name)
        data = b"x" * cast(int, item["bytes"])
        (tmp_path / name).write_bytes(data)
        item["sha256"] = hashlib.sha256(data).hexdigest()
    path.write_bytes(encode(index))
    with pytest.raises((ValueError, ArtifactStoreError)):
        reader.read_study_artifacts(path, stored_limit=10000, decoded_limit=10000)


def test_import_and_read_without_runtime(tmp_path: Path) -> None:
    path, _, _ = fixture(tmp_path)
    script = """
import importlib.abc, sys, types
from pathlib import Path
# Load the private reader independently of the existing public study exports.
package = types.ModuleType('emend')
package.__path__ = [str(Path('src/emend').absolute())]
sys.modules['emend'] = package
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname in {'emend.study','emend.assay','emend.backend'} or fullname.split('.')[0] in {'torch','fla','triton','tokenizers','transformers','safetensors','numpy'}:
            raise AssertionError('forbidden runtime import')
sys.meta_path.insert(0,Guard())
from pathlib import Path
from emend._study_artifacts import read_study_artifacts
assert read_study_artifacts(Path(sys.argv[1]), stored_limit=10000, decoded_limit=10000).report
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
