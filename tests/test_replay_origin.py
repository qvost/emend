"""Canonical, immutable replay identities use only standard-library values."""

from __future__ import annotations

import hashlib
from dataclasses import FrozenInstanceError, replace

import pytest

from emend._replay_origin import ReplayOrigin, token_digest
from emend.context import RevisionId, SourceId


def origin() -> ReplayOrigin:
    return ReplayOrigin(
        SourceId("a" * 64), RevisionId("b" * 64), 3, "c" * 64, "d" * 64, "e" * 64
    )


def test_replay_origin_canonical_bytes_and_immutability() -> None:
    value = origin()
    assert value.canonical_bytes() == (
        b'{"attestation_sha256":"'
        + b"e" * 64
        + b'","cursor":3,"execution_pin_sha256":"'
        + b"d" * 64
        + b'","revision_id":"'
        + b"b" * 64
        + b'","source_id":"'
        + b"a" * 64
        + b'","tokens_sha256":"'
        + b"c" * 64
        + b'","version":"emend-replay-origin-v1"}'
    )
    assert replace(value) == value and hash(replace(value)) == hash(value)
    assert not hasattr(value, "__dict__")
    with pytest.raises(FrozenInstanceError):
        value.__setattr__("cursor", 4)


@pytest.mark.parametrize(
    "field",
    [
        "source_id",
        "revision_id",
        "tokens_sha256",
        "execution_pin_sha256",
        "attestation_sha256",
    ],
)
@pytest.mark.parametrize("value", [None, True, 7, "A" * 64, "a" * 63, "g" * 64])
def test_replay_origin_rejects_invalid_digests(field: str, value: object) -> None:
    with pytest.raises(ValueError, match="lowercase SHA-256"):
        replace(origin(), **{field: value})  # type: ignore[arg-type]


@pytest.mark.parametrize("cursor", [True, False, 0, -1, 3.0, "3", None])
def test_replay_origin_rejects_invalid_cursor(cursor: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        replace(origin(), cursor=cursor)  # type: ignore[arg-type]


def test_replay_origin_requires_exact_string_type() -> None:
    class Text(str):
        pass

    with pytest.raises(ValueError, match="lowercase SHA-256"):
        replace(origin(), tokens_sha256=Text("c" * 64))


def test_replay_origin_token_digest_uses_exact_compact_array() -> None:
    tokens = (1, 23, 456)
    assert token_digest(tokens) == hashlib.sha256(b"[1,23,456]").hexdigest()
    assert token_digest(tokens) != token_digest((1, 234, 56))
    assert token_digest(tokens) != token_digest((456, 23, 1))


@pytest.mark.parametrize("tokens", [(), (True,), (-1,), (1, False)])
def test_replay_origin_rejects_invalid_tokens(tokens: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        token_digest(tokens)
