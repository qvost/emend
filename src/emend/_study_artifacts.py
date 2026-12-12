"""Verify versioned study files without importing the study runtime."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from ._artifact_store import (
    ArtifactStoreError,
    ByteIdentity,
    FileIdentity,
    StoredArtifact,
    _absolute_path,
    _close_read_descriptors,
    _file_flags,
    _open_read_directory,
    _store_failure,
    read_stored_artifact,
)

STUDY_INDEX_SCHEMA = "emend-replay-study-index-v2"
STUDY_DECODED_LIMIT = 64 * 1024 * 1024
STUDY_INDEX_LIMIT = 16 * 1024
STUDY_TERMINAL_BYTES = 1024
STUDY_MAX_ENTRIES = 32
_LEGACY_SCHEMA = "emend-replay-study-v1"
_ENCODING = "emend-artifact-v1"
_TERMINAL = ".emend-terminal.json"


@dataclass(frozen=True, slots=True)
class StudyArtifacts:
    index_schema: str
    report: bytes
    manifest: bytes
    execution: bytes | None
    files: tuple[FileIdentity, ...]


def _limit(value: int) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError("study limits must be positive integers")
    return value


def _raw_bytes(path: Path, limit: int, identity: ByteIdentity | None = None) -> bytes:
    descriptors: list[int] = []
    try:
        nonblocking = getattr(os, "O_NONBLOCK", None)
        if nonblocking is None:
            raise ArtifactStoreError(
                "invalid_argument", "nonblocking file opens are unavailable"
            )
        flags = _file_flags(os.O_RDONLY | cast(int, nonblocking))
        parent = _open_read_directory(path.parent, descriptors)
        descriptors.append(os.open(path.name, flags, dir_fd=parent))
        descriptor = descriptors[-1]
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise ArtifactStoreError(
                "read_failed", "study file is not a bounded regular file"
            )
        if identity is not None and info.st_size != identity.bytes:
            raise ArtifactStoreError("identity_mismatch", "study file identity differs")
        blocks: list[bytes] = []
        size = 0
        while True:
            block = os.read(descriptor, min(65536, limit + 1 - size))
            if not block:
                break
            size += len(block)
            if size > limit or size > info.st_size:
                raise ArtifactStoreError(
                    "read_failed", "study file changed during read"
                )
            blocks.append(block)
        if size != info.st_size or os.fstat(descriptor).st_size != info.st_size:
            raise ArtifactStoreError("read_failed", "study file changed during read")
        payload = b"".join(blocks)
        if (
            identity is not None
            and ByteIdentity(size, hashlib.sha256(payload).hexdigest()) != identity
        ):
            raise ArtifactStoreError("identity_mismatch", "study file identity differs")
    except BaseException as error:
        _store_failure(
            error,
            _close_read_descriptors(descriptors),
            "read_failed",
            "study file read failed",
        )
    failures = _close_read_descriptors(descriptors)
    if failures:
        raise ArtifactStoreError(
            "close_failed", "one or more descriptors failed to close"
        ) from BaseExceptionGroup("ordered descriptor close failures", failures)
    return payload


def _object(value: object) -> dict[str, object]:
    if type(value) is not dict or any(type(key) is not str for key in value):
        raise ValueError("invalid study artifact structure")
    return cast(dict[str, object], value)


def _pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("invalid study artifact structure")
        result[key] = value
    return result


def _identity(item: dict[str, object]) -> ByteIdentity:
    size, digest = item["bytes"], item["sha256"]
    if type(size) is not int or type(digest) is not str:
        raise ValueError("invalid study artifact structure")
    return ByteIdentity(size, digest)


def read_study_artifacts(
    index: Path, *, stored_limit: int, decoded_limit: int
) -> StudyArtifacts:
    """Return verified bytes and physical identities for either explicit version.

    The index certifies payload publication. It cannot certify final store closure.
    """
    stored_limit, decoded_limit = (
        _limit(stored_limit),
        min(_limit(decoded_limit), STUDY_DECODED_LIMIT),
    )
    index = _absolute_path(index, "study index")
    raw_index = _raw_bytes(index, min(stored_limit, STUDY_INDEX_LIMIT))
    try:
        item = _object(json.loads(raw_index, object_pairs_hook=_pairs))
        schema = item["schema_version"]
        if schema not in (_LEGACY_SCHEMA, STUDY_INDEX_SCHEMA):
            raise ValueError("invalid study artifact structure")
        encoded = schema == STUDY_INDEX_SCHEMA
        if encoded and (
            set(item) != {"schema_version", "publication_boundary", "files"}
            or item["publication_boundary"] != "payloads-and-index"
        ):
            raise ValueError("invalid study artifact structure")
        entries = item["files"]
        if type(entries) is not list or not 2 <= len(entries) <= (4 if encoded else 3):
            raise ValueError("invalid study artifact structure")
        report_name = "report.emend" if encoded else "report.json"
        required = {"manifest.json", report_name}
        if encoded:
            required.add(_TERMINAL)
        allowed = required | {"execution.json"}
        files: dict[str, FileIdentity] = {}
        report_receipt: StoredArtifact | None = None
        for raw in entries:
            entry = _object(raw)
            name = entry["path"]
            if type(name) is not str or name not in allowed or name in files:
                raise ValueError("invalid study artifact structure")
            keys = {"path", "bytes", "sha256"}
            if encoded:
                keys.add("encoding")
                if name == report_name:
                    keys.add("decoded")
                if entry["encoding"] != (_ENCODING if name == report_name else "raw"):
                    raise ValueError("invalid study artifact structure")
            if set(entry) != keys:
                raise ValueError("invalid study artifact structure")
            identity = _identity(entry)
            path = str(index.parent / name)
            files[name] = FileIdentity(path, identity)
            if name == report_name:
                if encoded:
                    decoded = _object(entry["decoded"])
                    if set(decoded) != {"bytes", "sha256"}:
                        raise ValueError("invalid study artifact structure")
                    decoded_identity = _identity(decoded)
                    if decoded_identity.bytes > decoded_limit:
                        raise ValueError("study report exceeds decoded limit")
                    report_receipt = StoredArtifact(
                        path, _ENCODING, identity, decoded_identity
                    )
                elif identity.bytes > decoded_limit:
                    raise ValueError("study report exceeds decoded limit")
        if not required <= files.keys():
            raise ValueError("invalid study artifact structure")
        if (
            len(raw_index) + sum(file.stored.bytes for file in files.values())
            > stored_limit
        ):
            raise ValueError("study files exceed stored limit")
    except (KeyError, TypeError, ValueError, UnicodeError, RecursionError) as error:
        raise ValueError("invalid study artifact structure or limits") from error

    payloads: dict[str, bytes] = {}
    for name, file in sorted(files.items()):
        if name == report_name and report_receipt is not None:
            payloads[name] = read_stored_artifact(
                report_receipt, stored_limit=stored_limit, decoded_limit=decoded_limit
            )
        else:
            payloads[name] = _raw_bytes(Path(file.path), stored_limit, file.stored)
    if encoded and payloads[_TERMINAL] != b" " * STUDY_TERMINAL_BYTES:
        raise ValueError("study terminal is not a blank success allocation")
    return StudyArtifacts(
        schema,
        payloads[report_name],
        payloads["manifest.json"],
        payloads.get("execution.json"),
        tuple(sorted(files.values(), key=lambda file: file.path)),
    )
