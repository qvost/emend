"""Assemble retained preflight bytes without assigning scientific eligibility."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ._artifact_store import ByteIdentity, FileIdentity, _absolute_path
from ._preflight_study import (
    PreflightStudyProjection,
    _canonical_object,
    read_preflight_study,
)
from ._study_artifacts import STUDY_DECODED_LIMIT, _raw_bytes
from .study import _encode

_CHECKS = frozenset(
    {"closed_storage", "complete", "no_op", "questions", "repeat_outputs"}
)
_Reason = Literal[
    "invalid_argument",
    "read_failed",
    "invalid_payload",
    "identity_mismatch",
    "binding_mismatch",
    "source_mismatch",
    "limit_exceeded",
]
_MESSAGES: dict[_Reason, str] = {
    "invalid_argument": "invalid preflight payload receipts or limits",
    "read_failed": "preflight payload source read failed",
    "invalid_payload": "invalid canonical preflight payload",
    "identity_mismatch": "preflight payload source identities differ",
    "binding_mismatch": "preflight payload byte bindings differ",
    "source_mismatch": "preflight payload source paths or charges differ",
    "limit_exceeded": "preflight payload byte limit exceeded",
}


class PreflightPayloadError(Exception):
    """A categorized failure with fixed safe text and its original chained cause."""

    def __init__(self, reason_code: _Reason) -> None:
        self.reason_code = reason_code
        super().__init__(_MESSAGES[reason_code])


@dataclass(frozen=True, slots=True)
class PreflightPayload:
    """Exact logical bytes and separately verified declared source-file charges.

    The observations do not establish a continuous filesystem snapshot, a complete
    directory or inode inventory, or final writer descriptor closure. Distinct
    hard-link paths are charged separately. The payload has no physical output
    file, and this local allowance is not the complete assay artifact budget.
    No scientific status, eligibility or freshness is assigned by assembly.
    """

    smoke: bytes
    fixture: bytes
    study: PreflightStudyProjection
    payload: bytes
    identity: ByteIdentity
    physical_files: tuple[FileIdentity, ...]
    stored_bytes: int


def _receipt_path(receipt: FileIdentity) -> Path:
    if type(receipt) is not FileIdentity or type(receipt.stored) is not ByteIdentity:
        raise ValueError("expected exact file and byte identities")
    ByteIdentity(receipt.stored.bytes, receipt.stored.sha256)
    if type(receipt.path) is not str:
        raise ValueError("expected an absolute normalized receipt path")
    path = _absolute_path(Path(receipt.path), "preflight source")
    if receipt.path != str(path):
        raise ValueError("receipt path spelling is not absolute and normalized")
    return path


def read_preflight_payload(
    *,
    smoke: FileIdentity,
    fixture: FileIdentity,
    study_index: FileIdentity,
    stored_limit: int,
    decoded_limit: int,
) -> PreflightPayload:
    """Verify explicit retained files and assemble their unchanged logical bytes.

    Smoke and fixture identities are observed before and after one actual study
    projection call. Failed prerequisites remain representable and retain their
    statuses. The unchanged scientific consumer still decides their admission.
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
        smoke_path, fixture_path, index_path = (
            _receipt_path(receipt) for receipt in (smoke, fixture, study_index)
        )
        if len({smoke_path, fixture_path, index_path}) != 3:
            raise ValueError("incompatible source roles share a path")
        raw_charge = smoke.stored.bytes + fixture.stored.bytes
        if raw_charge >= stored_limit:
            raise ValueError("raw sources leave no positive study allowance")
    except Exception as error:
        raise PreflightPayloadError("invalid_argument") from error

    smoke_limit = min(smoke.stored.bytes, decoded_limit)
    fixture_limit = min(fixture.stored.bytes, decoded_limit)
    try:
        smoke_bytes = _raw_bytes(smoke_path, smoke_limit, smoke.stored)
        fixture_bytes = _raw_bytes(fixture_path, fixture_limit, fixture.stored)
    except Exception as error:
        raise PreflightPayloadError("read_failed") from error
    try:
        smoke_object = _canonical_object(smoke_bytes)
        fixture_object = _canonical_object(fixture_bytes)
        status = smoke_object["status"]
        checks = smoke_object["checks"]
        if (
            type(status) is not str
            or status not in ("passed", "failed")
            or type(checks) is not dict
            or set(checks) != _CHECKS
            or any(type(value) is not bool for value in checks.values())
            or (status == "passed") != all(checks.values())
        ):
            raise ValueError("smoke status and exact boolean checks disagree")
    except Exception as error:
        raise PreflightPayloadError("invalid_payload") from error
    try:
        if smoke_object["fixture_sha256"] != fixture.stored.sha256:
            raise ValueError("smoke fixture digest differs from verified bytes")
    except Exception as error:
        raise PreflightPayloadError("binding_mismatch") from error

    try:
        projection = read_preflight_study(
            index_path,
            stored_limit=stored_limit - raw_charge,
            decoded_limit=decoded_limit,
        )
    except Exception as error:
        raise PreflightPayloadError("read_failed") from error
    try:
        if projection.physical_index != study_index:
            raise ValueError("physical study index differs from supplied receipt")
    except Exception as error:
        raise PreflightPayloadError("identity_mismatch") from error
    try:
        if "study_index" in smoke_object:
            recorded = smoke_object["study_index"]
            if type(recorded) is not str or not Path(recorded).is_absolute():
                raise ValueError("recorded study index must be absolute text")
            normalized = _absolute_path(
                Path(os.path.normpath(recorded)), "recorded preflight study index"
            )
            if normalized != index_path:
                raise ValueError("recorded and verified study index paths differ")
        if "environment" in fixture_object:
            execution = _canonical_object(projection.payloads.execution)
            environment_digest = hashlib.sha256(
                _encode(fixture_object["environment"])
            ).hexdigest()
            if execution["environment_digest"] != environment_digest:
                raise ValueError("fixture and study environment digests differ")
    except Exception as error:
        raise PreflightPayloadError("binding_mismatch") from error

    try:
        if _raw_bytes(smoke_path, smoke_limit, smoke.stored) != smoke_bytes:
            raise ValueError("smoke bytes changed")
        if _raw_bytes(fixture_path, fixture_limit, fixture.stored) != fixture_bytes:
            raise ValueError("fixture bytes changed")
    except Exception as error:
        raise PreflightPayloadError("identity_mismatch") from error
    try:
        sources = (
            smoke,
            fixture,
            projection.physical_index,
            *projection.physical_files,
        )
        paths = tuple(_receipt_path(source) for source in sources)
        if len(set(paths)) != len(paths):
            raise ValueError("incompatible source roles share a path")
        physical_files = tuple(sorted(sources, key=lambda source: source.path))
        stored_bytes = sum(source.stored.bytes for source in physical_files)
        if stored_bytes != projection.stored_bytes + raw_charge:
            raise ValueError("declared source charges differ from study charges")
        if stored_bytes > stored_limit:
            raise ValueError("declared sources exceed stored allowance")
    except Exception as error:
        raise PreflightPayloadError("source_mismatch") from error
    try:
        payload = _encode(
            {
                "status": smoke_object["status"],
                "smoke": smoke_object,
                "fixture": fixture_object,
                "study_index": _canonical_object(projection.study_index),
                "study_reports": _canonical_object(projection.study_reports),
            }
        )
    except Exception as error:
        raise PreflightPayloadError("invalid_payload") from error
    try:
        if len(payload) > decoded_limit:
            raise ValueError("complete logical payload exceeds decoded allowance")
    except Exception as error:
        raise PreflightPayloadError("limit_exceeded") from error
    return PreflightPayload(
        smoke_bytes,
        fixture_bytes,
        projection,
        payload,
        ByteIdentity(len(payload), hashlib.sha256(payload).hexdigest()),
        physical_files,
        stored_bytes,
    )
