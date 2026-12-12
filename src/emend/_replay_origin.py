"""Canonical replay identity without a tensor runtime dependency."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

from .context import RevisionId, SourceId, TokenIds


def token_digest(tokens: TokenIds) -> str:
    """Hash the exact token tuple as a compact ASCII JSON array."""
    if type(tokens) is not tuple or not tokens:
        raise ValueError("Expected a nonempty token tuple")
    if any(type(token) is not int or token < 0 for token in tokens):
        raise ValueError("Expected nonnegative integer token IDs")
    encoded = json.dumps(tokens, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("ascii")).hexdigest()


@dataclass(frozen=True, slots=True)
class ReplayOrigin:
    source_id: SourceId
    revision_id: RevisionId
    cursor: int
    tokens_sha256: str
    execution_pin_sha256: str
    attestation_sha256: str

    def __post_init__(self) -> None:
        if type(self.cursor) is not int or self.cursor <= 0:
            raise ValueError("Replay cursor must be a positive integer")
        for name, value in (
            ("source_id", self.source_id),
            ("revision_id", self.revision_id),
            ("tokens_sha256", self.tokens_sha256),
            ("execution_pin_sha256", self.execution_pin_sha256),
            ("attestation_sha256", self.attestation_sha256),
        ):
            if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
                raise ValueError(f"{name} must be a lowercase SHA-256 hex digest")

    def canonical_bytes(self) -> bytes:
        return json.dumps(
            {
                "version": "emend-replay-origin-v1",
                "source_id": self.source_id,
                "revision_id": self.revision_id,
                "cursor": self.cursor,
                "tokens_sha256": self.tokens_sha256,
                "execution_pin_sha256": self.execution_pin_sha256,
                "attestation_sha256": self.attestation_sha256,
            },
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("ascii")
