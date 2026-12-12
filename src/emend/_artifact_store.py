"""Private, bounded publication for opaque artifact bytes.

All paths below an owned root are walked through open directory descriptors.
The caller must keep every declared root exclusive while the store is open.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import threading
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal, Never, cast

from . import _artifact_codec

_ENCODING = "emend-artifact-v1"
_TERMINAL_NAME = ".emend-terminal.json"
_STAGING_PREFIX = ".emend-stage-"
_MAX_BASENAME_BYTES = 128
_IO_CHUNK_BYTES = 64 * 1024
_TERMINAL_SCHEMA = "emend-artifact-store-terminal-v1"
_ERROR_CODES = frozenset(
    {
        "invalid_argument",
        "inventory_failed",
        "capacity_exceeded",
        "codec_failed",
        "publication_failed",
        "read_failed",
        "identity_mismatch",
        "terminal_failed",
        "terminal_exhausted",
        "close_failed",
        "closed",
    }
)
_ErrorCode = Literal[
    "invalid_argument",
    "inventory_failed",
    "capacity_exceeded",
    "codec_failed",
    "publication_failed",
    "read_failed",
    "identity_mismatch",
    "terminal_failed",
    "terminal_exhausted",
    "close_failed",
    "closed",
]


class ArtifactStoreError(Exception):
    """A store failure with a fixed code and no copied exception text."""

    def __init__(self, reason_code: _ErrorCode, message: str) -> None:
        if reason_code not in _ERROR_CODES:
            raise ValueError("invalid artifact store reason code")
        self.reason_code = reason_code
        super().__init__(message)


class TerminalReason(StrEnum):
    inventory_failed = "inventory_failed"
    capacity_exceeded = "capacity_exceeded"
    codec_failed = "codec_failed"
    publication_failed = "publication_failed"
    interrupted = "interrupted"


def _is_sha256(value: object) -> bool:
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


@dataclass(frozen=True, slots=True)
class ByteIdentity:
    bytes: int
    sha256: str

    def __post_init__(self) -> None:
        if type(self.bytes) is not int or self.bytes < 0:
            raise ValueError("identity byte length must be a nonnegative integer")
        if not _is_sha256(self.sha256):
            raise ValueError("identity SHA-256 must be lowercase hexadecimal")


@dataclass(frozen=True, slots=True)
class FileIdentity:
    path: str
    stored: ByteIdentity

    def __post_init__(self) -> None:
        if not _is_absolute_path(self.path):
            raise ValueError("file identity path must be absolute")
        if type(self.stored) is not ByteIdentity:
            raise ValueError("file identity requires an exact ByteIdentity")


@dataclass(frozen=True, slots=True)
class StoredArtifact:
    path: str
    encoding: str
    stored: ByteIdentity
    decoded: ByteIdentity

    def __post_init__(self) -> None:
        if not _is_absolute_path(self.path):
            raise ValueError("artifact path must be absolute")
        if type(self.encoding) is not str or self.encoding != _ENCODING:
            raise ValueError("unsupported artifact encoding")
        if (
            type(self.stored) is not ByteIdentity
            or type(self.decoded) is not ByteIdentity
        ):
            raise ValueError("artifact identities must be exact ByteIdentity values")


@dataclass(frozen=True, slots=True)
class Inventory:
    files: tuple[FileIdentity, ...]
    stored_bytes: int

    def __post_init__(self) -> None:
        if type(self.files) is not tuple or any(
            type(item) is not FileIdentity for item in self.files
        ):
            raise ValueError(
                "inventory files must be an exact tuple of FileIdentity values"
            )
        if type(self.stored_bytes) is not int or self.stored_bytes < 0:
            raise ValueError("inventory byte total must be a nonnegative integer")
        paths = tuple(item.path for item in self.files)
        if len(set(paths)) != len(paths) or paths != tuple(sorted(paths)):
            raise ValueError("inventory paths must be unique and sorted")
        if sum(item.stored.bytes for item in self.files) != self.stored_bytes:
            raise ValueError("inventory byte total differs from its files")


def _is_absolute_path(value: object) -> bool:
    return (
        type(value) is str
        and "\0" not in value
        and Path(value).is_absolute()
        and ".." not in Path(value).parts
    )


def _positive_integer(value: object, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise ArtifactStoreError(
            "invalid_argument", f"{label} must be a positive integer"
        )
    return value


def _absolute_path(value: object, label: str) -> Path:
    if not isinstance(value, Path) or ".." in value.parts:
        raise ArtifactStoreError(
            "invalid_argument", f"{label} must be a path without '..'"
        )
    try:
        candidate = value if value.is_absolute() else Path.cwd() / value
    except (OSError, RuntimeError) as error:
        raise ArtifactStoreError(
            "invalid_argument", f"{label} cannot be made absolute"
        ) from error
    result = Path(os.path.normpath(os.fspath(candidate)))
    if "\0" in os.fspath(result):
        raise ArtifactStoreError("invalid_argument", f"{label} contains a null byte")
    return result


def _directory_flags() -> int:
    nofollow = getattr(os, "O_NOFOLLOW", None)
    directory = getattr(os, "O_DIRECTORY", None)
    if nofollow is None or directory is None or not hasattr(os, "supports_dir_fd"):
        raise ArtifactStoreError(
            "invalid_argument", "safe directory descriptors are unavailable"
        )
    close_on_exec = cast(int, getattr(os, "O_CLOEXEC", 0))
    return os.O_RDONLY | cast(int, directory) | cast(int, nofollow) | close_on_exec


def _file_flags(access: int) -> int:
    nofollow = getattr(os, "O_NOFOLLOW", None)
    if nofollow is None:
        raise ArtifactStoreError(
            "invalid_argument", "no-follow file opens are unavailable"
        )
    close_on_exec = cast(int, getattr(os, "O_CLOEXEC", 0))
    return access | cast(int, nofollow) | close_on_exec


def _open_directory(path: Path) -> int:
    descriptors: list[int] = []
    try:
        _open_read_directory(path, descriptors)
    except BaseException as error:
        raise _with_cleanup(error, _close_read_descriptors(descriptors)) from None
    return _retain_directory(descriptors)


def _open_relative_directory(descriptor: int, components: tuple[str, ...]) -> int:
    flags = _directory_flags()
    descriptors = [os.dup(descriptor)]
    try:
        for component in components:
            descriptors.append(os.open(component, flags, dir_fd=descriptors[-1]))
    except BaseException as error:
        raise _with_cleanup(error, _close_read_descriptors(descriptors)) from None
    return _retain_directory(descriptors)


def _with_cleanup(error: BaseException, failures: list[BaseException]) -> BaseException:
    return (
        BaseExceptionGroup("ordered operation and close failures", [error, *failures])
        if failures
        else error
    )


def _retain_directory(descriptors: list[int]) -> int:
    result = descriptors.pop()
    failures = _close_read_descriptors(descriptors)
    if failures:
        failures.extend(_close_read_descriptors([result]))
        raise BaseExceptionGroup("ordered descriptor close failures", failures)
    return result


def _store_failure(
    error: BaseException,
    failures: list[BaseException],
    reason: _ErrorCode,
    message: str,
) -> Never:
    cause = _with_cleanup(error, failures)
    if not isinstance(error, Exception):
        raise cause from None
    if isinstance(error, ArtifactStoreError):
        if not failures:
            raise error
        reason, message = error.reason_code, cast(str, error.args[0])
    raise ArtifactStoreError(reason, message) from cause


@dataclass(frozen=True, slots=True)
class _Root:
    path: Path
    descriptor: int


class _ScanFailure(Exception):
    def __init__(self, reason_code: _ErrorCode, message: str) -> None:
        self.reason_code = reason_code
        super().__init__(message)


def _scan(
    roots: tuple[_Root, ...], *, max_entries: int, total_limit: int
) -> tuple[Inventory, int]:
    entries = 0
    total = 0
    files: list[FileIdentity] = []
    seen_paths: set[str] = set()
    active_directories: set[tuple[int, int]] = set()

    def visit(descriptor: int, directory: Path) -> None:
        nonlocal entries, total
        directory_info = os.fstat(descriptor)
        directory_key = (directory_info.st_dev, directory_info.st_ino)
        if directory_key in active_directories:
            raise _ScanFailure("inventory_failed", "directory cycle")
        active_directories.add(directory_key)
        try:
            with os.scandir(descriptor) as directory_entries:
                for entry in directory_entries:
                    name = entry.name
                    if name in (".", "..") or "/" in name or "\0" in name:
                        raise _ScanFailure(
                            "inventory_failed", "invalid directory entry"
                        )
                    path = directory / name
                    path_text = os.fspath(path)
                    if path_text in seen_paths:
                        continue
                    entries += 1
                    if entries > max_entries:
                        raise _ScanFailure("capacity_exceeded", "entry limit exceeded")
                    seen_paths.add(path_text)
                    info = os.stat(name, dir_fd=descriptor, follow_symlinks=False)
                    if stat.S_ISLNK(info.st_mode):
                        raise _ScanFailure("inventory_failed", "symbolic link found")
                    if stat.S_ISDIR(info.st_mode):
                        child_fd = os.open(name, _directory_flags(), dir_fd=descriptor)
                        try:
                            child_info = os.fstat(child_fd)
                            if (child_info.st_dev, child_info.st_ino) != (
                                info.st_dev,
                                info.st_ino,
                            ):
                                raise _ScanFailure(
                                    "inventory_failed",
                                    "directory changed during inventory",
                                )
                            visit(child_fd, path)
                        except BaseException as error:
                            raise _with_cleanup(
                                error, _close_read_descriptors([child_fd])
                            ) from None
                        else:
                            os.close(child_fd)
                        continue
                    if not stat.S_ISREG(info.st_mode):
                        raise _ScanFailure("inventory_failed", "special file found")
                    if total + info.st_size > total_limit:
                        raise _ScanFailure(
                            "capacity_exceeded", "inventory exceeds total limit"
                        )
                    file_fd = os.open(name, _file_flags(os.O_RDONLY), dir_fd=descriptor)
                    try:
                        opened = os.fstat(file_fd)
                        if not stat.S_ISREG(opened.st_mode) or (
                            opened.st_dev,
                            opened.st_ino,
                            opened.st_size,
                        ) != (info.st_dev, info.st_ino, info.st_size):
                            raise _ScanFailure(
                                "inventory_failed", "file changed during inventory"
                            )
                        digest = hashlib.sha256()
                        file_bytes = 0
                        while True:
                            block = os.read(file_fd, _IO_CHUNK_BYTES)
                            if not block:
                                break
                            file_bytes += len(block)
                            if file_bytes > info.st_size:
                                raise _ScanFailure(
                                    "inventory_failed", "file grew during inventory"
                                )
                            digest.update(block)
                        if file_bytes != info.st_size:
                            raise _ScanFailure(
                                "inventory_failed", "file changed during inventory"
                            )
                    except BaseException as error:
                        raise _with_cleanup(
                            error, _close_read_descriptors([file_fd])
                        ) from None
                    else:
                        os.close(file_fd)
                    total += file_bytes
                    files.append(
                        FileIdentity(
                            path_text, ByteIdentity(file_bytes, digest.hexdigest())
                        )
                    )
        finally:
            active_directories.remove(directory_key)

    try:
        for root in roots:
            visit(root.descriptor, root.path)
    except _ScanFailure as error:
        raise ArtifactStoreError(
            error.reason_code, "complete inventory failed"
        ) from error
    except OSError as error:
        raise ArtifactStoreError(
            "inventory_failed", "complete inventory failed"
        ) from error
    except ExceptionGroup as error:
        raise ArtifactStoreError(
            "inventory_failed", "complete inventory failed"
        ) from error
    files.sort(key=lambda item: item.path)
    return Inventory(tuple(files), total), entries


def _terminal_frames(
    *, baseline_files: int, baseline_bytes: int, total_limit: int, terminal_bytes: int
) -> dict[TerminalReason, bytes]:
    frames: dict[TerminalReason, bytes] = {}
    for reason in TerminalReason:
        payload = {
            "schema_version": _TERMINAL_SCHEMA,
            "reason": reason.value,
            "evidence_complete": False,
            "current_inventory_complete": False,
            "failure_cap_proven": False,
            "accounting": "baseline-observations",
            "baseline_file_count": baseline_files,
            "baseline_stored_bytes": baseline_bytes,
            "total_limit": total_limit,
            "terminal_bytes": terminal_bytes,
        }
        frame = json.dumps(
            payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")
        ).encode("ascii")
        if len(frame) > terminal_bytes:
            raise ArtifactStoreError(
                "capacity_exceeded",
                "terminal allocation cannot hold every reason frame",
            )
        frames[reason] = frame.ljust(terminal_bytes, b" ")
    return frames


def _write_all(descriptor: int, payload: bytes) -> None:
    view = memoryview(payload)
    offset = 0
    while offset < len(view):
        written = os.write(descriptor, view[offset : offset + _IO_CHUNK_BYTES])
        if written <= 0:
            raise OSError("write made no progress")
        offset += written


def _pwrite_all(descriptor: int, payload: bytes) -> None:
    view = memoryview(payload)
    offset = 0
    while offset < len(view):
        written = os.pwrite(descriptor, view[offset : offset + _IO_CHUNK_BYTES], offset)
        if written <= 0:
            raise OSError("positioned write made no progress")
        offset += written


def _identity(payload: bytes) -> ByteIdentity:
    return ByteIdentity(len(payload), hashlib.sha256(payload).hexdigest())


def _read_path(artifact: StoredArtifact) -> Path:
    if type(artifact) is not StoredArtifact:
        raise ArtifactStoreError(
            "invalid_argument", "artifact identity has an invalid type"
        )
    if artifact.encoding != _ENCODING:
        raise ArtifactStoreError("invalid_argument", "unsupported artifact encoding")
    return Path(artifact.path)


def _read_flags(artifact: StoredArtifact, stored_limit: int, decoded_limit: int) -> int:
    if artifact.stored.bytes > stored_limit:
        raise ArtifactStoreError(
            "invalid_argument", "stored receipt exceeds stored_limit"
        )
    if artifact.decoded.bytes > decoded_limit:
        raise ArtifactStoreError(
            "invalid_argument", "decoded receipt exceeds decoded_limit"
        )
    nonblocking = getattr(os, "O_NONBLOCK", None)
    if nonblocking is None:
        raise ArtifactStoreError(
            "invalid_argument", "nonblocking file opens are unavailable"
        )
    return _file_flags(os.O_RDONLY | cast(int, nonblocking))


def _open_read_directory(path: Path, descriptors: list[int]) -> int:
    flags = _directory_flags()
    descriptors.append(os.open(os.sep, flags))
    for component in path.parts[1:]:
        descriptors.append(os.open(component, flags, dir_fd=descriptors[-1]))
    return descriptors[-1]


def _close_read_descriptors(descriptors: list[int]) -> list[BaseException]:
    failures: list[BaseException] = []
    for descriptor in reversed(descriptors):
        try:
            os.close(descriptor)
        except BaseException as error:
            failures.append(error)
    return failures


def _read_encoded(
    descriptor: int, artifact: StoredArtifact, stored_limit: int
) -> bytes:
    info = os.fstat(descriptor)
    if not stat.S_ISREG(info.st_mode) or info.st_size > stored_limit:
        raise ArtifactStoreError(
            "read_failed", "stored artifact is not a bounded regular file"
        )
    if info.st_size != artifact.stored.bytes:
        raise ArtifactStoreError(
            "identity_mismatch", "stored artifact identity differs"
        )
    blocks: list[bytes] = []
    size = 0
    while True:
        block = os.read(descriptor, min(_IO_CHUNK_BYTES, stored_limit + 1 - size))
        if not block:
            break
        blocks.append(block)
        size += len(block)
        if size > stored_limit:
            raise ArtifactStoreError(
                "read_failed", "stored artifact exceeds stored_limit"
            )
        if size > info.st_size:
            raise ArtifactStoreError(
                "read_failed", "stored artifact changed during read"
            )
    if size != info.st_size or os.fstat(descriptor).st_size != info.st_size:
        raise ArtifactStoreError("read_failed", "stored artifact changed during read")
    encoded = b"".join(blocks)
    if _identity(encoded) != artifact.stored:
        raise ArtifactStoreError(
            "identity_mismatch", "stored artifact identity differs"
        )
    return encoded


def _read_artifact(
    artifact: StoredArtifact,
    artifact_path: Path,
    *,
    stored_limit: int,
    decoded_limit: int,
    flags: int,
    parent_fd: int | None = None,
) -> bytes:
    descriptors: list[int] = []
    reason_code: _ErrorCode = "read_failed"
    message = "stored artifact read failed"
    try:
        if parent_fd is None:
            parent_fd = _open_read_directory(artifact_path.parent, descriptors)
        descriptors.append(os.open(artifact_path.name, flags, dir_fd=parent_fd))
        encoded = _read_encoded(descriptors[-1], artifact, stored_limit)
        reason_code = "codec_failed"
        message = "artifact decoding failed"
        payload = _artifact_codec.decode_artifact(
            encoded, stored_limit=stored_limit, decoded_limit=decoded_limit
        )
        reason_code = "read_failed"
        message = "stored artifact read failed"
        if _identity(payload) != artifact.decoded:
            raise ArtifactStoreError(
                "identity_mismatch", "decoded artifact identity differs"
            )
    except BaseException as error:
        failures = _close_read_descriptors(descriptors)
        store_error = (
            isinstance(error, ArtifactStoreError) and reason_code != "codec_failed"
        )
        if not failures:
            if store_error or not isinstance(error, Exception):
                raise
            raise ArtifactStoreError(reason_code, message) from error
        cause = BaseExceptionGroup(
            "ordered artifact read and close failures", [error, *failures]
        )
        if not isinstance(error, Exception):
            raise cause from None
        if store_error:
            assert isinstance(error, ArtifactStoreError)
            reason_code = error.reason_code
            message = cast(str, error.args[0])
        raise ArtifactStoreError(reason_code, message) from cause
    failures = _close_read_descriptors(descriptors)
    if failures:
        raise ArtifactStoreError(
            "close_failed", "one or more descriptors failed to close"
        ) from BaseExceptionGroup("ordered descriptor close failures", failures)
    return payload


def read_stored_artifact(
    artifact: StoredArtifact, *, stored_limit: int, decoded_limit: int
) -> bytes:
    """Verify persisted encoded bytes using only read-owned descriptors.

    The caller supplies the receipt's trust, allowed root and semantic checks.
    """
    stored_limit = _positive_integer(stored_limit, "stored_limit")
    decoded_limit = _positive_integer(decoded_limit, "decoded_limit")
    artifact_path = _read_path(artifact)
    _validate_name(artifact_path.name)
    flags = _read_flags(artifact, stored_limit, decoded_limit)
    return _read_artifact(
        artifact,
        artifact_path,
        stored_limit=stored_limit,
        decoded_limit=decoded_limit,
        flags=flags,
    )


class ArtifactStore:
    """Publish bounded encoded artifacts inside caller-owned exclusive roots."""

    _roots: tuple[_Root, ...]
    _output_path: Path
    _output_fd: int
    _terminal_fd: int
    _terminal_bytes: int
    _total_limit: int
    _max_entries: int
    _frames: dict[TerminalReason, bytes]
    _terminal_receipts: dict[TerminalReason, FileIdentity]
    _lock: threading.RLock
    _closed: bool
    _failed: bool
    _terminal_used: bool
    _stage_counter: int
    _reserved_bytes: int
    _reserved_entries: int

    @classmethod
    def create(
        cls,
        *,
        owned_roots: tuple[Path, ...],
        output: Path,
        total_limit: int,
        terminal_bytes: int,
        max_entries: int,
    ) -> ArtifactStore:
        total_limit = _positive_integer(total_limit, "total_limit")
        terminal_bytes = _positive_integer(terminal_bytes, "terminal_bytes")
        max_entries = _positive_integer(max_entries, "max_entries")
        if type(owned_roots) is not tuple or not owned_roots:
            raise ArtifactStoreError(
                "invalid_argument", "owned_roots must be a nonempty tuple"
            )

        canonical_roots = tuple(
            sorted(
                {_absolute_path(root, "owned root") for root in owned_roots},
                key=lambda path: (len(path.parts), os.fspath(path)),
            )
        )
        roots_to_open: list[Path] = []
        for path in canonical_roots:
            if not any(path.is_relative_to(parent) for parent in roots_to_open):
                roots_to_open.append(path)
        output_path = _absolute_path(output, "output")
        owner = next(
            (root for root in roots_to_open if output_path.is_relative_to(root)), None
        )
        if owner is None or output_path == owner:
            raise ArtifactStoreError(
                "invalid_argument", "output must be a new child of an owned root"
            )
        relative_output = output_path.relative_to(owner)
        if not relative_output.parts or relative_output.name in (".", ".."):
            raise ArtifactStoreError(
                "invalid_argument", "output must have a child directory name"
            )

        roots: list[_Root] = []
        local_descriptors: list[int] = []
        parent_fd: int | None = None
        output_fd: int | None = None
        inventory_complete = False
        try:
            for path in roots_to_open:
                descriptor = _open_directory(path)
                local_descriptors.append(descriptor)
                roots.append(_Root(path, descriptor))

            inventory, entry_count = _scan(
                tuple(roots), max_entries=max_entries, total_limit=total_limit
            )
            inventory_complete = True
            if inventory.stored_bytes + terminal_bytes > total_limit:
                raise ArtifactStoreError(
                    "capacity_exceeded",
                    "baseline inventory and terminal exceed total_limit",
                )
            if entry_count + 2 > max_entries:
                raise ArtifactStoreError(
                    "capacity_exceeded",
                    "entry limit cannot hold output and terminal reserve",
                )
            frames = _terminal_frames(
                baseline_files=len(inventory.files),
                baseline_bytes=inventory.stored_bytes,
                total_limit=total_limit,
                terminal_bytes=terminal_bytes,
            )

            owner_root = next(root for root in roots if root.path == owner)
            parent_fd = _open_relative_directory(
                owner_root.descriptor, tuple(relative_output.parts[:-1])
            )
            local_descriptors.append(parent_fd)
            os.mkdir(relative_output.name, mode=0o700, dir_fd=parent_fd)
            output_fd = os.open(
                relative_output.name, _directory_flags(), dir_fd=parent_fd
            )
            local_descriptors.append(output_fd)
            os.fsync(parent_fd)
            return cls._prepare(
                roots=tuple(roots),
                output_path=output_path,
                output_fd=output_fd,
                parent_fd=parent_fd,
                descriptors=local_descriptors,
                inventory=inventory,
                entry_count=entry_count + 1,
                total_limit=total_limit,
                terminal_bytes=terminal_bytes,
                max_entries=max_entries,
                frames=frames,
            )
        except BaseException as error:
            _store_failure(
                error,
                _close_read_descriptors(local_descriptors),
                "inventory_failed" if not inventory_complete else "publication_failed",
                "artifact store creation failed",
            )

    @classmethod
    def create_output(
        cls,
        *,
        output: Path,
        total_limit: int,
        terminal_bytes: int,
        max_entries: int,
    ) -> ArtifactStore:
        """Own only a fresh output subtree within the caller's local allowance."""
        total_limit = _positive_integer(total_limit, "total_limit")
        terminal_bytes = _positive_integer(terminal_bytes, "terminal_bytes")
        max_entries = _positive_integer(max_entries, "max_entries")
        output_path = _absolute_path(output, "output")
        if output_path == output_path.parent:
            raise ArtifactStoreError("invalid_argument", "output must be a new child")
        if terminal_bytes > total_limit:
            raise ArtifactStoreError(
                "capacity_exceeded", "terminal exceeds total_limit"
            )
        frames = _terminal_frames(
            baseline_files=0,
            baseline_bytes=0,
            total_limit=total_limit,
            terminal_bytes=terminal_bytes,
        )
        descriptors: list[int] = []
        try:
            parent_fd = _open_directory(output_path.parent)
            descriptors.append(parent_fd)
            os.mkdir(output_path.name, mode=0o700, dir_fd=parent_fd)
            output_fd = os.open(output_path.name, _directory_flags(), dir_fd=parent_fd)
            descriptors.append(output_fd)
            root_fd = os.dup(output_fd)
            descriptors.append(root_fd)
            os.fsync(parent_fd)
            return cls._prepare(
                roots=(_Root(output_path, root_fd),),
                output_path=output_path,
                output_fd=output_fd,
                parent_fd=parent_fd,
                descriptors=descriptors,
                inventory=Inventory((), 0),
                entry_count=0,
                total_limit=total_limit,
                terminal_bytes=terminal_bytes,
                max_entries=max_entries,
                frames=frames,
            )
        except BaseException as error:
            _store_failure(
                error,
                _close_read_descriptors(descriptors),
                "publication_failed",
                "artifact store creation failed",
            )

    @classmethod
    def _prepare(
        cls,
        *,
        roots: tuple[_Root, ...],
        output_path: Path,
        output_fd: int,
        parent_fd: int,
        descriptors: list[int],
        inventory: Inventory,
        entry_count: int,
        total_limit: int,
        terminal_bytes: int,
        max_entries: int,
        frames: dict[TerminalReason, bytes],
    ) -> ArtifactStore:
        terminal_fd = os.open(
            _TERMINAL_NAME,
            _file_flags(os.O_RDWR | os.O_CREAT | os.O_EXCL),
            0o600,
            dir_fd=output_fd,
        )
        descriptors.append(terminal_fd)
        if not hasattr(os, "posix_fallocate"):
            raise ArtifactStoreError(
                "publication_failed", "terminal preallocation is unavailable"
            )
        os.posix_fallocate(terminal_fd, 0, terminal_bytes)
        blank = b" " * min(_IO_CHUNK_BYTES, terminal_bytes)
        remaining = terminal_bytes
        while remaining:
            block = blank[: min(len(blank), remaining)]
            _write_all(terminal_fd, block)
            remaining -= len(block)
        os.fsync(terminal_fd)
        os.fsync(output_fd)
        descriptors.remove(parent_fd)
        os.close(parent_fd)

        instance = cls.__new__(cls)
        instance._roots = roots
        instance._output_path = output_path
        instance._output_fd = output_fd
        instance._terminal_fd = terminal_fd
        instance._terminal_bytes = terminal_bytes
        instance._total_limit = total_limit
        instance._max_entries = max_entries
        instance._frames = frames
        instance._terminal_receipts = {
            reason: FileIdentity(
                os.fspath(output_path / _TERMINAL_NAME), _identity(frame)
            )
            for reason, frame in frames.items()
        }
        instance._lock = threading.RLock()
        instance._closed = False
        instance._failed = False
        instance._terminal_used = False
        instance._stage_counter = 0
        instance._reserved_bytes = inventory.stored_bytes + terminal_bytes
        instance._reserved_entries = entry_count + 1
        descriptors.clear()
        return instance

    def inventory(self) -> Inventory:
        with self._lock:
            self._require_open()
            try:
                inventory, _ = _scan(
                    self._roots,
                    max_entries=self._max_entries,
                    total_limit=self._total_limit,
                )
                return inventory
            except ArtifactStoreError:
                self._failed = True
                raise
            except Exception as error:
                self._failed = True
                raise ArtifactStoreError(
                    "inventory_failed", "complete inventory failed"
                ) from error
            except BaseException:
                self._failed = True
                raise

    def publish(
        self, name: str, payload: bytes, *, stored_limit: int, decoded_limit: int
    ) -> StoredArtifact:
        with self._lock:
            self._require_open()
            if self._failed:
                raise ArtifactStoreError(
                    "publication_failed", "normal writes are disabled"
                )
            _validate_name(name)
            stored_limit = _positive_integer(stored_limit, "stored_limit")
            decoded_limit = _positive_integer(decoded_limit, "decoded_limit")
            if type(payload) is not bytes:
                raise ArtifactStoreError("invalid_argument", "payload must be bytes")
            try:
                encoded = _artifact_codec.encode_artifact(
                    payload, stored_limit=stored_limit, decoded_limit=decoded_limit
                )
            except Exception as error:
                self._failed = True
                raise ArtifactStoreError(
                    "codec_failed", "artifact encoding failed"
                ) from error
            except BaseException:
                self._failed = True
                raise

            receipt = self._publish_bytes(name, encoded)
            return StoredArtifact(
                receipt.path, _ENCODING, receipt.stored, _identity(payload)
            )

    def publish_raw(
        self, name: str, payload: bytes, *, stored_limit: int
    ) -> FileIdentity:
        with self._lock:
            self._require_open()
            if self._failed:
                raise ArtifactStoreError(
                    "publication_failed", "normal writes are disabled"
                )
            _validate_name(name)
            stored_limit = _positive_integer(stored_limit, "stored_limit")
            if type(payload) is not bytes:
                raise ArtifactStoreError("invalid_argument", "payload must be bytes")
            if len(payload) > stored_limit:
                self._failed = True
                raise ArtifactStoreError(
                    "capacity_exceeded", "raw payload exceeds stored_limit"
                )
            return self._publish_bytes(name, payload)

    def _publish_bytes(self, name: str, payload: bytes) -> FileIdentity:
        try:
            inventory, entry_count = _scan(
                self._roots,
                max_entries=self._max_entries,
                total_limit=self._total_limit,
            )
        except ArtifactStoreError:
            self._failed = True
            raise
        except Exception as error:
            self._failed = True
            raise ArtifactStoreError(
                "inventory_failed", "complete inventory failed"
            ) from error
        except BaseException:
            self._failed = True
            raise
        if (
            max(self._reserved_bytes, inventory.stored_bytes) + 2 * len(payload)
            > self._total_limit
            or max(self._reserved_entries, entry_count) + 2 > self._max_entries
        ):
            self._failed = True
            raise ArtifactStoreError(
                "capacity_exceeded", "publication peak exceeds store limits"
            )

        self._reserved_bytes = max(
            self._reserved_bytes, inventory.stored_bytes
        ) + 2 * len(payload)
        self._reserved_entries = max(self._reserved_entries, entry_count) + 2
        self._stage_counter += 1
        stage_name = f"{_STAGING_PREFIX}{self._stage_counter:08x}"
        stage_fd: int | None = None
        try:
            stage_fd = os.open(
                stage_name,
                _file_flags(os.O_WRONLY | os.O_CREAT | os.O_EXCL),
                0o600,
                dir_fd=self._output_fd,
            )
            _write_all(stage_fd, payload)
            os.fsync(stage_fd)
            closing_fd, stage_fd = stage_fd, None
            os.close(closing_fd)
            os.link(
                stage_name,
                name,
                src_dir_fd=self._output_fd,
                dst_dir_fd=self._output_fd,
                follow_symlinks=False,
            )
            os.fsync(self._output_fd)
            os.unlink(stage_name, dir_fd=self._output_fd)
            os.fsync(self._output_fd)
        except BaseException as error:
            self._failed = True
            failures = (
                _close_read_descriptors([stage_fd]) if stage_fd is not None else []
            )
            _store_failure(
                error, failures, "publication_failed", "artifact publication failed"
            )

        self._reserved_bytes = max(
            self._reserved_bytes - len(payload),
            inventory.stored_bytes + len(payload),
        )
        self._reserved_entries = max(self._reserved_entries - 1, entry_count + 1)
        return FileIdentity(os.fspath(self._output_path / name), _identity(payload))

    def read(
        self, artifact: StoredArtifact, *, stored_limit: int, decoded_limit: int
    ) -> bytes:
        with self._lock:
            self._require_open()
            stored_limit = _positive_integer(stored_limit, "stored_limit")
            decoded_limit = _positive_integer(decoded_limit, "decoded_limit")
            artifact_path = _read_path(artifact)
            if artifact_path.parent != self._output_path:
                raise ArtifactStoreError(
                    "invalid_argument", "artifact path is outside this output"
                )
            _validate_name(artifact_path.name)
            flags = _read_flags(artifact, stored_limit, decoded_limit)
            return _read_artifact(
                artifact,
                artifact_path,
                stored_limit=stored_limit,
                decoded_limit=decoded_limit,
                flags=flags,
                parent_fd=self._output_fd,
            )

    def terminal(self, reason: TerminalReason) -> FileIdentity:
        with self._lock:
            self._require_open()
            if type(reason) is not TerminalReason:
                raise ArtifactStoreError("invalid_argument", "unknown terminal reason")
            if self._terminal_used:
                raise ArtifactStoreError(
                    "terminal_exhausted", "terminal opportunity is exhausted"
                )
            self._terminal_used = True
            self._failed = True
            frame = self._frames[reason]
            try:
                _pwrite_all(self._terminal_fd, frame)
                os.fsync(self._terminal_fd)
            except Exception as error:
                raise ArtifactStoreError(
                    "terminal_failed", "terminal publication failed"
                ) from error
            return self._terminal_receipts[reason]

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            descriptors = [
                self._terminal_fd,
                self._output_fd,
                *(root.descriptor for root in reversed(self._roots)),
            ]
            failures: list[BaseException] = []
            for descriptor in descriptors:
                try:
                    os.close(descriptor)
                except BaseException as error:
                    failures.append(error)
            if failures:
                cause = BaseExceptionGroup(
                    "ordered descriptor close failures", failures
                )
                raise ArtifactStoreError(
                    "close_failed", "one or more descriptors failed to close"
                ) from cause

    def _require_open(self) -> None:
        if self._closed:
            raise ArtifactStoreError("closed", "artifact store is closed")


def _validate_name(name: object) -> None:
    if type(name) is not str:
        raise ArtifactStoreError("invalid_argument", "artifact name must be text")
    try:
        encoded = name.encode("ascii")
    except UnicodeEncodeError as error:
        raise ArtifactStoreError(
            "invalid_argument", "artifact name must be ASCII"
        ) from error
    if (
        not 1 <= len(encoded) <= _MAX_BASENAME_BYTES
        or re.fullmatch(r"[A-Za-z0-9._-]+", name) is None
        or name in (".", "..", _TERMINAL_NAME)
        or name.startswith(_STAGING_PREFIX)
    ):
        raise ArtifactStoreError(
            "invalid_argument", "artifact name must be a free bounded basename"
        )
