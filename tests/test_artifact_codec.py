"""Opaque byte preservation, envelope integrity and decompression bounds."""

from __future__ import annotations

import hashlib
import struct
import zlib
from typing import Never, Protocol, cast

import pytest

from emend import _artifact_codec as codec

_RAW = b'{"a":1,"z":[true,null]}'
_INCOMPRESSIBLE = hashlib.shake_256(b"emend-artifact-codec-v1").digest(4096)


class CodecOperation(Protocol):
    def __call__(
        self, payload: bytes, *, stored_limit: int, decoded_limit: int
    ) -> bytes: ...


def envelope(
    raw: bytes,
    *,
    decoded_length: int | None = None,
    digest: bytes | None = None,
    stream: bytes | None = None,
) -> bytes:
    # Construct the wire format independently of the codec's encoder/constants.
    return struct.pack(
        ">8sBQ32s",
        b"EMENDART",
        1,
        len(raw) if decoded_length is None else decoded_length,
        hashlib.sha256(raw).digest() if digest is None else digest,
    ) + (zlib.compress(raw, level=9) if stream is None else stream)


def forbidden(*args: object, **kwargs: object) -> Never:
    pytest.fail("expensive operation reached before input rejection")


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param(_RAW, id="canonical-json"),
        pytest.param(b'{ "z": 1,\r\n"a": [2,3] }\n', id="noncanonical-json"),
        pytest.param("नेपाल café 🐈".encode(), id="unicode"),
        pytest.param(bytes(range(256)), id="binary"),
        pytest.param(b"", id="empty"),
        pytest.param(_INCOMPRESSIBLE, id="incompressible"),
        pytest.param(b"x" * 200_000, id="multiple-output-chunks"),
        pytest.param(
            hashlib.shake_256(b"multiple-input-chunks").digest(200_000),
            id="multiple-input-chunks",
        ),
    ],
)
def test_byte_exact_roundtrip(raw: bytes) -> None:
    decoded_limit = max(1, len(raw))
    encoded = codec.encode_artifact(
        raw, stored_limit=210_000, decoded_limit=decoded_limit
    )
    assert (
        codec.decode_artifact(
            encoded, stored_limit=len(encoded), decoded_limit=decoded_limit
        )
        == raw
    )


def test_versioned_header_and_exact_stored_and_decoded_limits() -> None:
    expected = envelope(_RAW)
    encoded = codec.encode_artifact(
        _RAW, stored_limit=len(expected), decoded_limit=len(_RAW)
    )
    assert encoded == expected
    assert encoded[:49] == (
        b"EMENDART\x01" + len(_RAW).to_bytes(8, "big") + hashlib.sha256(_RAW).digest()
    )
    assert (
        codec.decode_artifact(
            expected, stored_limit=len(expected), decoded_limit=len(_RAW)
        )
        == _RAW
    )


def test_incompressible_expansion_and_header_count_toward_stored_limit() -> None:
    encoded = envelope(_INCOMPRESSIBLE)
    compressed_size = len(encoded) - 49
    assert compressed_size > len(_INCOMPRESSIBLE)
    for stored_limit in (compressed_size, len(encoded) - 1):
        with pytest.raises(codec.ArtifactCodecError, match="stored_limit"):
            codec.encode_artifact(
                _INCOMPRESSIBLE,
                stored_limit=stored_limit,
                decoded_limit=len(_INCOMPRESSIBLE),
            )
    assert (
        codec.encode_artifact(
            _INCOMPRESSIBLE,
            stored_limit=len(encoded),
            decoded_limit=len(_INCOMPRESSIBLE),
        )
        == encoded
    )


def test_encoding_rejects_decoded_overflow_before_compression(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(zlib, "compress", forbidden)
    with pytest.raises(codec.ArtifactCodecError, match="decoded_limit"):
        codec.encode_artifact(_RAW, stored_limit=1024, decoded_limit=len(_RAW) - 1)


def test_encoding_rejects_impossible_header_budget_before_compression(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(zlib, "compress", forbidden)
    with pytest.raises(codec.ArtifactCodecError, match="stored_limit"):
        codec.encode_artifact(b"", stored_limit=48, decoded_limit=1)


def test_decoding_rejects_stored_overflow_before_decompression(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoded = envelope(_RAW)
    monkeypatch.setattr(zlib, "decompressobj", forbidden)
    with pytest.raises(codec.ArtifactCodecError, match="stored_limit"):
        codec.decode_artifact(
            encoded, stored_limit=len(encoded) - 1, decoded_limit=len(_RAW)
        )


@pytest.mark.parametrize("declared_length", [len(_RAW), 2**64 - 1])
def test_oversized_declared_length_rejected_before_decompressor_creation(
    monkeypatch: pytest.MonkeyPatch, declared_length: int
) -> None:
    encoded = envelope(_RAW, decoded_length=declared_length)
    monkeypatch.setattr(zlib, "decompressobj", forbidden)
    with pytest.raises(codec.ArtifactCodecError, match="decoded_limit"):
        codec.decode_artifact(
            encoded, stored_limit=len(encoded), decoded_limit=len(_RAW) - 1
        )


@pytest.mark.parametrize("cut", [0, 1, 7, 8, 9, 16, 17, 48])
def test_incomplete_header_rejected_before_decompression(
    monkeypatch: pytest.MonkeyPatch, cut: int
) -> None:
    encoded = envelope(_RAW)[:cut]
    monkeypatch.setattr(zlib, "decompressobj", forbidden)
    with pytest.raises(codec.ArtifactCodecError, match="header"):
        codec.decode_artifact(encoded, stored_limit=1024, decoded_limit=1024)


@pytest.mark.parametrize(
    ("prefix", "message"),
    [
        (b"NOTEMEND\x01", "magic"),
        (b"EMENDART\x00", "version"),
        (b"EMENDART\x02", "version"),
    ],
)
def test_malformed_or_unsupported_header_rejected_before_decompression(
    monkeypatch: pytest.MonkeyPatch, prefix: bytes, message: str
) -> None:
    encoded = prefix + envelope(_RAW)[9:]
    monkeypatch.setattr(zlib, "decompressobj", forbidden)
    with pytest.raises(codec.ArtifactCodecError, match=message):
        codec.decode_artifact(encoded, stored_limit=1024, decoded_limit=1024)


def test_raw_json_has_no_automatic_fallback() -> None:
    with pytest.raises(codec.ArtifactCodecError):
        codec.decode_artifact(_RAW * 4, stored_limit=1024, decoded_limit=1024)


@pytest.mark.parametrize("cut", [0, 1, 2, -4, -1])
def test_truncated_zlib_stream(cut: int) -> None:
    encoded = envelope(_RAW, stream=zlib.compress(_RAW, level=9)[:cut])
    with pytest.raises(codec.ArtifactCodecError, match="incomplete.*stream"):
        codec.decode_artifact(encoded, stored_limit=1024, decoded_limit=1024)


@pytest.mark.parametrize(
    "stream",
    [
        b"not a zlib stream",
        zlib.compress(_RAW, wbits=-15),
        zlib.compress(_RAW, wbits=31),
        zlib.compress(_RAW)[:-1] + bytes([zlib.compress(_RAW)[-1] ^ 1]),
    ],
    ids=["malformed", "raw-deflate", "gzip", "invalid-checksum"],
)
def test_compression_errors_wrapped_in_value_error_subtype(stream: bytes) -> None:
    encoded = envelope(_RAW, stream=stream)
    with pytest.raises(codec.ArtifactCodecError, match="invalid.*zlib") as caught:
        codec.decode_artifact(encoded, stored_limit=1024, decoded_limit=1024)
    assert isinstance(caught.value, ValueError)
    assert isinstance(caught.value.__cause__, zlib.error)


@pytest.mark.parametrize(
    "suffix",
    [b"\x00", b"trailing bytes", zlib.compress(b""), zlib.compress(b"second stream")],
    ids=["zero", "text", "concatenated-empty", "concatenated-nonempty"],
)
def test_trailing_bytes_and_concatenated_streams(suffix: bytes) -> None:
    encoded = envelope(_RAW) + suffix
    with pytest.raises(codec.ArtifactCodecError, match="trailing"):
        codec.decode_artifact(encoded, stored_limit=len(encoded), decoded_limit=1024)


def test_trailing_bytes_beyond_first_input_chunk() -> None:
    encoded = envelope(_RAW) + b"\x00" * 70_000
    with pytest.raises(codec.ArtifactCodecError, match="trailing"):
        codec.decode_artifact(encoded, stored_limit=len(encoded), decoded_limit=1024)


@pytest.mark.parametrize("difference", [-1, 1])
def test_incorrect_declared_length(difference: int) -> None:
    encoded = envelope(_RAW, decoded_length=len(_RAW) + difference)
    with pytest.raises(codec.ArtifactCodecError, match="decoded length differs"):
        codec.decode_artifact(encoded, stored_limit=1024, decoded_limit=1024)


def test_incorrect_decoded_hash() -> None:
    digest = hashlib.sha256(_RAW).digest()
    encoded = envelope(_RAW, digest=bytes([digest[0] ^ 1]) + digest[1:])
    with pytest.raises(codec.ArtifactCodecError, match="SHA-256"):
        codec.decode_artifact(encoded, stored_limit=1024, decoded_limit=1024)


@pytest.mark.parametrize("declared_length", [0, 1, 127, 65_536])
def test_understated_header_bounds_output_during_decompression(
    monkeypatch: pytest.MonkeyPatch, declared_length: int
) -> None:
    raw = b"x" * 262_144
    encoded = envelope(raw, decoded_length=declared_length)
    create_decompressor = zlib.decompressobj
    requests: list[int] = []
    output_sizes: list[int] = []

    class ObservedDecompressor:
        def __init__(self) -> None:
            self.inner = create_decompressor()

        @property
        def eof(self) -> bool:
            return self.inner.eof

        @property
        def unused_data(self) -> bytes:
            return self.inner.unused_data

        @property
        def unconsumed_tail(self) -> bytes:
            return self.inner.unconsumed_tail

        def decompress(self, data: bytes, max_length: int = 0) -> bytes:
            assert 0 < max_length <= declared_length + 1 - sum(output_sizes)
            requests.append(max_length)
            result = self.inner.decompress(data, max_length)
            output_sizes.append(len(result))
            return result

    monkeypatch.setattr(zlib, "decompressobj", ObservedDecompressor)
    with pytest.raises(codec.ArtifactCodecError, match="decoded length differs"):
        codec.decode_artifact(encoded, stored_limit=len(encoded), decoded_limit=65_536)
    assert requests
    assert 0 < sum(output_sizes) <= declared_length + 1 < len(raw)


def test_large_positive_limits_do_not_overflow_decompressor_argument() -> None:
    encoded = envelope(_RAW, decoded_length=2**64 - 1)
    with pytest.raises(codec.ArtifactCodecError, match="decoded length differs"):
        codec.decode_artifact(encoded, stored_limit=2**100, decoded_limit=2**100)
    assert (
        codec.decode_artifact(envelope(_RAW), stored_limit=2**100, decoded_limit=2**100)
        == _RAW
    )


@pytest.mark.parametrize("operation", [codec.encode_artifact, codec.decode_artifact])
@pytest.mark.parametrize("limit_name", ["stored_limit", "decoded_limit"])
@pytest.mark.parametrize("bad_limit", [True, False, 0, -1, 1.5, "1024", None])
def test_limits_require_positive_nonboolean_integers(
    operation: CodecOperation, limit_name: str, bad_limit: object
) -> None:
    limits = {"stored_limit": 1024, "decoded_limit": 1024}
    limits[limit_name] = cast(int, bad_limit)
    with pytest.raises(
        codec.ArtifactCodecError, match=f"{limit_name}.*positive integer"
    ):
        operation(
            envelope(_RAW),
            stored_limit=limits["stored_limit"],
            decoded_limit=limits["decoded_limit"],
        )


@pytest.mark.parametrize("operation", [codec.encode_artifact, codec.decode_artifact])
@pytest.mark.parametrize(
    "bad_payload", ["text", bytearray(b"bytes"), memoryview(b"bytes"), None]
)
def test_payload_requires_immutable_bytes(
    operation: CodecOperation, bad_payload: object
) -> None:
    with pytest.raises(codec.ArtifactCodecError, match="payload must be bytes"):
        operation(cast(bytes, bad_payload), stored_limit=1024, decoded_limit=1024)
