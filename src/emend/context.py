"""Exact original token blocks and canonical cumulative record deletions.

Identities are SHA-256 over compact ASCII JSON arrays, with ensure_ascii=True
and no whitespace. Source fields are ["emend-sealed-source-v1", prefix,
[[record_id, tokens], ...], [artifact, options, policy, bos_id]]. Revision fields
are ["emend-cumulative-record-deletion-v1", source_id, sorted_deleted_ids].
Array positions and version tags define the encoding; strings are not normalized.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Literal, NewType, Self, TypeAlias

RecordId = NewType("RecordId", str)
SourceId = NewType("SourceId", str)
RevisionId = NewType("RevisionId", str)
Digest = NewType("Digest", str)
TokenIds: TypeAlias = tuple[int, ...]

_TokenizationPolicy: TypeAlias = Literal[
    "piecewise-record-blocks-v1", "original-token-boundaries-v1"
]
_POLICIES = ("piecewise-record-blocks-v1", "original-token-boundaries-v1")
_DIGEST = re.compile(r"[0-9a-f]{64}")


class InvalidRevisionError(ValueError):
    """A revision does not describe this source's canonical retained ledger."""


class InvalidDeletionRequestError(ValueError):
    """A deletion request is malformed or inconsistent with the source ledger."""


class StaleRevisionError(ValueError):
    """A valid request expects a different prior revision from the accepted one."""


def _check_text(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _check_digest(value: str, name: str) -> None:
    if not isinstance(value, str) or _DIGEST.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 hex digest")


def _check_integer(value: int, name: str, *, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _check_tokens(tokens: TokenIds, name: str) -> None:
    if not isinstance(tokens, tuple) or not tokens:
        raise ValueError(f"{name} must be a nonempty tuple of token IDs")
    for token in tokens:
        _check_integer(token, f"{name} token")


def _check_record_ids(ids: frozenset[RecordId]) -> None:
    if not isinstance(ids, frozenset):
        raise ValueError("record IDs must be a frozenset")
    for record_id in ids:
        _check_text(record_id, "record ID")


def _identity(fields: tuple[object, ...]) -> str:
    encoded = json.dumps(fields, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("ascii")).hexdigest()


@dataclass(frozen=True, slots=True)
class TokenizationPin:
    """SHA-256 artifact and options pins, an explicit boundary policy, and BOS."""

    artifact: Digest
    options: Digest
    policy: _TokenizationPolicy
    bos_id: int

    def __post_init__(self) -> None:
        _check_digest(self.artifact, "tokenization artifact")
        _check_digest(self.options, "tokenization options")
        if self.policy not in _POLICIES:
            raise ValueError("unsupported tokenization policy")
        _check_integer(self.bos_id, "BOS ID")


@dataclass(frozen=True, slots=True)
class TokenRecord:
    """A nonempty original token block, including its owned separator, if any."""

    id: RecordId
    tokens: TokenIds

    def __post_init__(self) -> None:
        _check_text(self.id, "record ID")
        _check_tokens(self.tokens, "record tokens")


@dataclass(frozen=True, slots=True)
class Revision:
    """A claimed revision. Source operations check all fields against the ledger."""

    source: SourceId
    id: RevisionId
    deleted: frozenset[RecordId]
    retained_tokens: int

    def __post_init__(self) -> None:
        _check_digest(self.source, "source ID")
        _check_digest(self.id, "revision ID")
        _check_record_ids(self.deleted)
        _check_integer(self.retained_tokens, "retained token count")


@dataclass(frozen=True, slots=True)
class DeletionRequest:
    """A planned transaction whose target must be checked again at admission."""

    prior: Revision
    target: Revision
    requested: frozenset[RecordId]

    def __post_init__(self) -> None:
        if not isinstance(self.prior, Revision) or not isinstance(
            self.target, Revision
        ):
            raise ValueError("prior and target must be revisions")
        _check_record_ids(self.requested)


@dataclass(frozen=True, slots=True)
class SealedSource:
    """An immutable prefix and ordered, nonempty original record blocks.

    Use seal to construct a source. An empty record ledger is allowed. Only the
    first prefix token may be BOS; ordinary immutable instructions may follow.
    Token tuples define ownership, so record intervals cannot overlap.
    """

    _prefix: TokenIds = field(repr=False)
    _records: tuple[TokenRecord, ...] = field(repr=False)
    _tokenization: TokenizationPin = field(repr=False)
    _id: SourceId = field(init=False)
    _base: Revision = field(init=False, repr=False)
    _record_ids: frozenset[RecordId] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        _check_tokens(self._prefix, "prefix")
        if not isinstance(self._tokenization, TokenizationPin):
            raise ValueError("tokenization must be a TokenizationPin")
        bos_id = self._tokenization.bos_id
        if self._prefix[0] != bos_id or self._prefix.count(bos_id) != 1:
            raise ValueError("prefix must start with its only BOS")
        if not isinstance(self._records, tuple):
            raise ValueError("records must be a tuple")
        seen: set[RecordId] = set()
        for record in self._records:
            if not isinstance(record, TokenRecord):
                raise ValueError("records must contain TokenRecord values")
            if record.id in seen:
                raise ValueError(f"duplicate record ID: {record.id!r}")
            if bos_id in record.tokens:
                raise ValueError("record tokens cannot contain BOS")
            seen.add(record.id)
        source_id = SourceId(
            _identity(
                (
                    "emend-sealed-source-v1",
                    self._prefix,
                    tuple((record.id, record.tokens) for record in self._records),
                    (
                        self._tokenization.artifact,
                        self._tokenization.options,
                        self._tokenization.policy,
                        bos_id,
                    ),
                )
            )
        )
        object.__setattr__(self, "_record_ids", frozenset(seen))
        object.__setattr__(self, "_id", source_id)
        object.__setattr__(self, "_base", self._revision(frozenset()))

    @classmethod
    def seal(
        cls,
        *,
        prefix: TokenIds,
        records: tuple[TokenRecord, ...],
        tokenization: TokenizationPin,
    ) -> Self:
        """Validate ownership and one BOS, then preserve all original token IDs."""
        return cls(prefix, records, tokenization)

    @property
    def id(self) -> SourceId:
        return self._id

    @property
    def base(self) -> Revision:
        return self._base

    def _revision(self, deleted: frozenset[RecordId]) -> Revision:
        retained = len(self._prefix) + sum(
            len(record.tokens) for record in self._records if record.id not in deleted
        )
        revision_id = RevisionId(
            _identity(("emend-cumulative-record-deletion-v1", self.id, sorted(deleted)))
        )
        return Revision(self.id, revision_id, deleted, retained)

    def _check_known_ids(self, ids: frozenset[RecordId]) -> None:
        _check_record_ids(ids)
        if not ids <= self._record_ids:
            raise ValueError(f"unknown record IDs: {sorted(ids - self._record_ids)!r}")

    def _check_revision(self, revision: Revision) -> None:
        try:
            if not isinstance(revision, Revision):
                raise ValueError("expected a Revision")
            if revision.source != self.id:
                raise ValueError("revision belongs to a different source")
            self._check_known_ids(revision.deleted)
            if revision != self._revision(revision.deleted):
                raise ValueError(
                    "revision identity or retained token count is not canonical"
                )
        except ValueError as error:
            raise InvalidRevisionError(str(error)) from error

    def delete(self, prior: Revision, records: frozenset[RecordId]) -> DeletionRequest:
        """Plan a cumulative deletion. Empty and repeated edits preserve prior."""
        self._check_revision(prior)
        self._check_known_ids(records)
        deleted = prior.deleted | records
        target = prior if deleted == prior.deleted else self._revision(deleted)
        return DeletionRequest(prior, target, records)

    def retained_tokens(self, revision: Revision) -> TokenIds:
        """Resolve prefix followed by surviving original blocks, without retokenizing."""
        self._check_revision(revision)
        return self._prefix + tuple(
            token
            for record in self._records
            if record.id not in revision.deleted
            for token in record.tokens
        )

    def validate_request(
        self, request: DeletionRequest, *, expected_prior: Revision
    ) -> Revision:
        """Recheck a transaction before model work and return its checked target.

        An invalid accepted revision raises InvalidRevisionError. A malformed
        request raises InvalidDeletionRequestError, even when its prior is stale.
        A valid request for another prior raises StaleRevisionError. This operation
        neither adopts a revision nor performs replay.
        """
        self._check_revision(expected_prior)
        try:
            if not isinstance(request, DeletionRequest):
                raise ValueError("expected a DeletionRequest")
            self._check_revision(request.target)
            planned = self.delete(request.prior, request.requested)
            if request.target != planned.target:
                raise ValueError("target does not equal the cumulative deletion union")
        except ValueError as error:
            raise InvalidDeletionRequestError(str(error)) from error
        if request.prior != expected_prior:
            raise StaleRevisionError("request prior differs from the accepted revision")
        return request.target


@dataclass(frozen=True, slots=True)
class Query:
    """An independent tokenized question with a positive answer token budget."""

    id: str
    tokens: TokenIds
    max_new_tokens: int

    def __post_init__(self) -> None:
        _check_text(self.id, "query ID")
        _check_tokens(self.tokens, "query tokens")
        _check_integer(self.max_new_tokens, "answer token budget", minimum=1)


@dataclass(frozen=True, slots=True)
class Delete:
    request: DeletionRequest

    def __post_init__(self) -> None:
        if not isinstance(self.request, DeletionRequest):
            raise ValueError("delete event requires a DeletionRequest")


@dataclass(frozen=True, slots=True)
class Ask:
    revision: Revision
    query: Query

    def __post_init__(self) -> None:
        if not isinstance(self.revision, Revision) or not isinstance(self.query, Query):
            raise ValueError("ask event requires a Revision and Query")


Event: TypeAlias = Delete | Ask


@dataclass(frozen=True, slots=True)
class Workload:
    """Serial events. The runner checks their revisions against accepted state."""

    events: tuple[Event, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.events, tuple) or any(
            not isinstance(event, Delete | Ask) for event in self.events
        ):
            raise ValueError("workload events must be a tuple of Delete or Ask values")
