"""Bounded lossless storage of opaque artifact bytes.

The v1 envelope has a 49-byte, big-endian header (``>8sBQ32s``):
bytes 0:8 are the magic ``b"EMENDART"``, byte 8 is version 1, bytes 9:17
are the unsigned decoded length, and bytes 17:49 are the decoded SHA-256.
Exactly one zlib stream follows. Encoding uses compression level 9.

This codec performs no I/O or semantic validation. It does not normalize JSON,
replace canonical digests or establish scientific admission. Callers own file
publication and must supply separate stored and decoded byte limits.
"""

from __future__ import annotations

import hashlib
import struct
import zlib
from typing import cast

_MAGIC = b"EMENDART"
_VERSION = 1
_HEADER = struct.Struct(">8sBQ32s")
_COMPRESSION_LEVEL = 9
_CHUNK_BYTES = 64 * 1024


class ArtifactCodecError(ValueError):
    """Artifact bytes, envelope integrity or supplied limits are invalid."""


def _check_arguments(payload: bytes, stored_limit: int, decoded_limit: int) -> None:
    for name, value in (
        ("stored_limit", stored_limit),
        ("decoded_limit", decoded_limit),
    ):
        if type(value) is not int or value <= 0:
            raise ArtifactCodecError(f"{name} must be a positive integer")
    if not isinstance(payload, bytes):
        raise ArtifactCodecError("payload must be bytes")


def encode_artifact(payload: bytes, *, stored_limit: int, decoded_limit: int) -> bytes:
    """Encode exact bytes, counting the complete envelope against stored_limit."""
    _check_arguments(payload, stored_limit, decoded_limit)
    if len(payload) > decoded_limit:
        raise ArtifactCodecError("payload exceeds decoded_limit")
    if stored_limit < _HEADER.size:
        raise ArtifactCodecError("artifact header exceeds stored_limit")
    compressed = zlib.compress(payload, level=_COMPRESSION_LEVEL)
    if _HEADER.size + len(compressed) > stored_limit:
        raise ArtifactCodecError("encoded artifact exceeds stored_limit")
    return (
        _HEADER.pack(_MAGIC, _VERSION, len(payload), hashlib.sha256(payload).digest())
        + compressed
    )


def decode_artifact(payload: bytes, *, stored_limit: int, decoded_limit: int) -> bytes:
    """Verify and decode one envelope with bounded decompressor output.

    At most the declared length plus one detection byte can be decompressed.
    Both compressed input and output are processed in chunks of at most 64 KiB.
    No unbounded decompression or flush is used, even for an understated header.
    """
    _check_arguments(payload, stored_limit, decoded_limit)
    if len(payload) > stored_limit:
        raise ArtifactCodecError("stored artifact exceeds stored_limit")
    if len(payload) < _HEADER.size:
        raise ArtifactCodecError("incomplete artifact header")
    magic, version, decoded_length, expected_hash = cast(
        tuple[bytes, int, int, bytes], _HEADER.unpack_from(payload)
    )
    if magic != _MAGIC:
        raise ArtifactCodecError("invalid artifact magic")
    if version != _VERSION:
        raise ArtifactCodecError("unsupported artifact version")
    if decoded_length > decoded_limit:
        raise ArtifactCodecError("declared decoded length exceeds decoded_limit")

    decompressor = zlib.decompressobj()
    chunks: list[bytes] = []
    digest = hashlib.sha256()
    decoded_size = 0
    offset = _HEADER.size
    while not decompressor.eof:
        compressed = decompressor.unconsumed_tail
        if not compressed:
            compressed = payload[offset : offset + _CHUNK_BYTES]
            offset += len(compressed)
        try:
            chunk = decompressor.decompress(
                compressed, min(_CHUNK_BYTES, decoded_length - decoded_size + 1)
            )
        except zlib.error as error:
            raise ArtifactCodecError("invalid artifact zlib stream") from error
        decoded_size += len(chunk)
        if decoded_size > decoded_length:
            raise ArtifactCodecError("decoded length differs from artifact header")
        if not compressed and not chunk and not decompressor.eof:
            raise ArtifactCodecError("incomplete artifact zlib stream")
        if chunk:
            chunks.append(chunk)
            digest.update(chunk)

    if (
        decompressor.unused_data
        or decompressor.unconsumed_tail
        or offset < len(payload)
    ):
        raise ArtifactCodecError("trailing data after artifact zlib stream")
    if decoded_size != decoded_length:
        raise ArtifactCodecError("decoded length differs from artifact header")
    if digest.digest() != expected_hash:
        raise ArtifactCodecError("decoded SHA-256 differs from artifact header")
    return b"".join(chunks)
