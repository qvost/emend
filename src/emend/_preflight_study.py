"""Project verified ordinary study bytes without changing evidence eligibility."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from ._artifact_store import ByteIdentity, FileIdentity, _absolute_path
from ._study_artifacts import (
    STUDY_DECODED_LIMIT,
    STUDY_INDEX_LIMIT,
    STUDY_INDEX_SCHEMA,
    _raw_bytes,
    read_study_artifacts,
)
from .study import _encode

_LEGACY_SCHEMA = "emend-replay-study-v1"
_TERMINAL = ".emend-terminal.json"
_PAYLOAD_NAMES = ("manifest.json", "report.json", "execution.json")
_Reason = Literal[
    "invalid_argument",
    "invalid_index",
    "read_failed",
    "identity_mismatch",
    "invalid_payload",
    "binding_mismatch",
]
_MESSAGES: dict[_Reason, str] = {
    "invalid_argument": "invalid preflight study path or limits",
    "invalid_index": "invalid canonical preflight study index or limits",
    "read_failed": "preflight study read failed",
    "identity_mismatch": "preflight study identities differ",
    "invalid_payload": "invalid canonical preflight study payload",
    "binding_mismatch": "preflight study byte bindings differ",
}


class PreflightStudyError(Exception):
    """A categorized failure with fixed text and the original chained cause."""

    def __init__(self, reason_code: _Reason) -> None:
        self.reason_code = reason_code
        super().__init__(_MESSAGES[reason_code])


@dataclass(frozen=True, slots=True)
class StudyPayloads:
    manifest: bytes
    report: bytes
    execution: bytes


@dataclass(frozen=True, slots=True)
class PreflightStudyProjection:
    """Exact canonical logical bytes and separately verified physical identities.

    These reads do not establish a continuous filesystem snapshot, exclude
    unindexed contents, or prove final writer descriptor closure. The files are
    indexed observations, not a complete directory inventory. No scientific
    status, eligibility or freshness is assigned by this representation bridge.
    """

    payloads: StudyPayloads
    study_index: bytes
    study_reports: bytes
    physical_schema: str
    physical_index_bytes: bytes
    physical_index: FileIdentity
    physical_files: tuple[FileIdentity, ...]
    stored_bytes: int


@dataclass(frozen=True, slots=True)
class _PhysicalIndex:
    schema: str
    files: tuple[FileIdentity, ...]
    report_decoded: ByteIdentity
    stored_bytes: int


def _identity(payload: bytes) -> ByteIdentity:
    return ByteIdentity(len(payload), hashlib.sha256(payload).hexdigest())


def _object(value: object) -> dict[str, object]:
    if type(value) is not dict or any(type(key) is not str for key in value):
        raise ValueError("expected a JSON object")
    return cast(dict[str, object], value)


def _pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _constant(value: str) -> object:
    raise ValueError("nonfinite JSON number")


def _float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("nonfinite JSON number")
    return number


def _unicode(value: object) -> None:
    if isinstance(value, str):
        value.encode("utf-8", errors="strict")
    elif isinstance(value, dict):
        for key, item in value.items():
            _unicode(key)
            _unicode(item)
    elif isinstance(value, list):
        for item in value:
            _unicode(item)


def _canonical_object(payload: bytes) -> dict[str, object]:
    item = _object(
        json.loads(
            payload.decode("utf-8", errors="strict"),
            object_pairs_hook=_pairs,
            parse_constant=_constant,
            parse_float=_float,
        )
    )
    _unicode(item)
    if _encode(item) != payload:
        raise ValueError("JSON bytes are not canonical")
    return item


def _entry_identity(entry: dict[str, object]) -> ByteIdentity:
    size, digest = entry["bytes"], entry["sha256"]
    if type(size) is not int or type(digest) is not str:
        raise ValueError("invalid byte identity")
    return ByteIdentity(size, digest)


def _physical_index(
    path: Path, raw: bytes, stored_limit: int, decoded_limit: int
) -> _PhysicalIndex:
    item = _canonical_object(raw)
    schema = item["schema_version"]
    if schema not in (_LEGACY_SCHEMA, STUDY_INDEX_SCHEMA):
        raise ValueError("unsupported study schema")
    encoded = schema == STUDY_INDEX_SCHEMA
    keys = {"schema_version", "files"}
    if encoded:
        keys.add("publication_boundary")
        if item["publication_boundary"] != "payloads-and-index":
            raise ValueError("invalid study publication boundary")
    if set(item) != keys:
        raise ValueError("invalid study index fields")
    report_name = "report.emend" if encoded else "report.json"
    required = {"manifest.json", report_name, "execution.json"}
    if encoded:
        required.add(_TERMINAL)
    entries = item["files"]
    if type(entries) is not list or len(entries) != len(required):
        raise ValueError("invalid indexed file set")
    files: dict[str, FileIdentity] = {}
    report_decoded: ByteIdentity | None = None
    for raw_entry in entries:
        entry = _object(raw_entry)
        name = entry["path"]
        if type(name) is not str or name not in required or name in files:
            raise ValueError("invalid indexed file name")
        entry_keys = {"path", "bytes", "sha256"}
        if encoded:
            entry_keys.add("encoding")
            if name == report_name:
                entry_keys.add("decoded")
            if entry["encoding"] != (
                "emend-artifact-v1" if name == report_name else "raw"
            ):
                raise ValueError("invalid indexed encoding")
        if set(entry) != entry_keys:
            raise ValueError("invalid indexed entry fields")
        identity = _entry_identity(entry)
        files[name] = FileIdentity(str(path.parent / name), identity)
        if name == report_name:
            if encoded:
                decoded = _object(entry["decoded"])
                if set(decoded) != {"bytes", "sha256"}:
                    raise ValueError("invalid decoded receipt fields")
                report_decoded = _entry_identity(decoded)
            else:
                report_decoded = identity
    if set(files) != required or report_decoded is None:
        raise ValueError("missing indexed study file")
    stored_bytes = len(raw) + sum(file.stored.bytes for file in files.values())
    if stored_bytes > stored_limit or report_decoded.bytes > decoded_limit:
        raise ValueError("study byte limit exceeded")
    return _PhysicalIndex(
        schema,
        tuple(sorted(files.values(), key=lambda file: file.path)),
        report_decoded,
        stored_bytes,
    )


def read_preflight_study(
    index: Path, *, stored_limit: int, decoded_limit: int
) -> PreflightStudyProjection:
    """Verify one explicit ordinary study and project its unchanged decoded bytes.

    The physical index is observed before and after the existing bounded reader.
    This performs no publication, status promotion or scientific admission.
    """
    try:
        if (
            type(stored_limit) is not int
            or stored_limit <= 0
            or type(decoded_limit) is not int
            or decoded_limit <= 0
        ):
            raise ValueError("limits must be positive exact integers")
        decoded_limit = min(decoded_limit, STUDY_DECODED_LIMIT)
        index = _absolute_path(index, "preflight study index")
    except Exception as error:
        raise PreflightStudyError("invalid_argument") from error
    index_limit = min(stored_limit, STUDY_INDEX_LIMIT)
    try:
        raw_index = _raw_bytes(index, index_limit)
    except Exception as error:
        raise PreflightStudyError("read_failed") from error
    index_identity = _identity(raw_index)
    try:
        physical = _physical_index(index, raw_index, stored_limit, decoded_limit)
    except Exception as error:
        raise PreflightStudyError("invalid_index") from error
    try:
        verified = read_study_artifacts(
            index, stored_limit=stored_limit, decoded_limit=decoded_limit
        )
    except Exception as error:
        raise PreflightStudyError("read_failed") from error
    try:
        identities = {Path(file.path).name: file.stored for file in physical.files}
        if (
            verified.index_schema != physical.schema
            or verified.files != physical.files
            or verified.execution is None
            or _identity(verified.manifest) != identities["manifest.json"]
            or _identity(verified.report) != physical.report_decoded
            or _identity(verified.execution) != identities["execution.json"]
        ):
            raise ValueError("verified study differs from the first index")
        payloads = StudyPayloads(verified.manifest, verified.report, verified.execution)
    except Exception as error:
        raise PreflightStudyError("identity_mismatch") from error
    try:
        final_index = _raw_bytes(index, index_limit, index_identity)
        if final_index != raw_index:
            raise ValueError("physical index bytes changed")
    except Exception as error:
        raise PreflightStudyError("identity_mismatch") from error
    try:
        manifest = _canonical_object(payloads.manifest)
        report = _canonical_object(payloads.report)
        execution = _canonical_object(payloads.execution)
        if report["schema_version"] != _LEGACY_SCHEMA:
            raise ValueError("unsupported ordinary study report schema")
    except Exception as error:
        raise PreflightStudyError("invalid_payload") from error
    try:
        if (
            report["manifest"] != _identity(payloads.manifest).sha256
            or manifest["execution_evidence_digest"]
            != _identity(payloads.execution).sha256
        ):
            raise ValueError("study byte binding differs")
    except Exception as error:
        raise PreflightStudyError("binding_mismatch") from error
    try:
        logical_index = _encode(
            {
                "schema_version": _LEGACY_SCHEMA,
                "files": [
                    {
                        "path": name,
                        "bytes": len(payload),
                        "sha256": _identity(payload).sha256,
                    }
                    for name, payload in zip(
                        _PAYLOAD_NAMES,
                        (payloads.manifest, payloads.report, payloads.execution),
                        strict=True,
                    )
                ],
            }
        )
        logical_reports = _encode(
            dict(zip(_PAYLOAD_NAMES, (manifest, report, execution), strict=True))
        )
    except Exception as error:
        raise PreflightStudyError("invalid_payload") from error
    return PreflightStudyProjection(
        payloads,
        logical_index,
        logical_reports,
        physical.schema,
        raw_index,
        FileIdentity(str(index), index_identity),
        physical.files,
        physical.stored_bytes,
    )
