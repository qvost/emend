from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import FrozenInstanceError, replace
from itertools import permutations
from pathlib import Path
from typing import cast

import pytest

from emend import (
    Ask,
    Delete,
    DeletionRequest,
    Digest,
    Event,
    InvalidDeletionRequestError,
    InvalidRevisionError,
    Query,
    RecordId,
    Revision,
    RevisionId,
    SealedSource,
    SourceId,
    StaleRevisionError,
    TokenIds,
    TokenizationPin,
    TokenRecord,
    Workload,
)

A = RecordId("overwrite-a")
B = RecordId("overwrite-b")
C = RecordId("retained-c")
UNKNOWN = RecordId("unknown")
PIN = TokenizationPin(
    artifact=Digest("a" * 64),
    options=Digest("b" * 64),
    policy="piecewise-record-blocks-v1",
    bos_id=1,
)
RECORDS = (
    TokenRecord(A, (10, 11, 2)),
    TokenRecord(B, (20, 2)),
    TokenRecord(C, (30, 31, 32, 2)),
)


@pytest.fixture
def source() -> SealedSource:
    return SealedSource.seal(prefix=(1, 90), records=RECORDS, tokenization=PIN)


def test_original_order_prefix_and_owned_separators(source: SealedSource) -> None:
    original = (1, 90, 10, 11, 2, 20, 2, 30, 31, 32, 2)
    assert source.retained_tokens(source.base) == original
    assert source.base.retained_tokens == 11
    deletion = source.delete(source.base, frozenset({A}))
    assert source.retained_tokens(deletion.target) == (1, 90, 20, 2, 30, 31, 32, 2)
    assert deletion.target.retained_tokens == 8
    assert source.retained_tokens(source.base) == original


def test_cumulative_union_is_independent_of_transaction_order(
    source: SealedSource,
) -> None:
    first_a = source.delete(source.base, frozenset({A}))
    first_b = source.delete(source.base, frozenset({B}))
    a_then_b = source.delete(first_a.target, frozenset({B}))
    b_then_a = source.delete(first_b.target, frozenset({A}))
    joint = source.delete(source.base, frozenset({B, A}))

    assert a_then_b.target == b_then_a.target == joint.target
    assert joint.target.deleted == frozenset({A, B})
    assert joint.target.retained_tokens == 6
    assert source.retained_tokens(joint.target) == (1, 90, 30, 31, 32, 2)
    assert source.retained_tokens(first_b.target) == (1, 90, 10, 11, 2, 30, 31, 32, 2)


def test_empty_repeated_and_mixed_requests(source: SealedSource) -> None:
    empty = source.delete(source.base, frozenset())
    assert empty.prior == empty.target == source.base
    assert empty.requested == frozenset()
    first = source.delete(source.base, frozenset({A}))
    repeated = source.delete(first.target, frozenset({A}))
    empty_after_edit = source.delete(first.target, frozenset())
    assert repeated.prior == repeated.target == empty_after_edit.target == first.target
    assert repeated.requested == frozenset({A})
    assert empty_after_edit.requested == frozenset()
    assert (
        source.validate_request(repeated, expected_prior=first.target) == first.target
    )
    assert source.validate_request(empty, expected_prior=source.base) == source.base
    assert (
        source.delete(first.target, frozenset({A, B})).target
        == source.delete(source.base, frozenset({A, B})).target
    )


def test_every_deletion_order_preserves_independent_expected_tokens(
    source: SealedSource,
) -> None:
    expected = {
        frozenset(): (1, 90, 10, 11, 2, 20, 2, 30, 31, 32, 2),
        frozenset({A}): (1, 90, 20, 2, 30, 31, 32, 2),
        frozenset({B}): (1, 90, 10, 11, 2, 30, 31, 32, 2),
        frozenset({C}): (1, 90, 10, 11, 2, 20, 2),
        frozenset({A, B}): (1, 90, 30, 31, 32, 2),
        frozenset({A, C}): (1, 90, 20, 2),
        frozenset({B, C}): (1, 90, 10, 11, 2),
        frozenset({A, B, C}): (1, 90),
    }
    for order in permutations((A, B, C)):
        revision = source.base
        deleted: set[RecordId] = set()
        for record_id in order:
            request = source.delete(revision, frozenset({record_id}))
            revision = source.validate_request(request, expected_prior=revision)
            deleted.add(record_id)
            tokens = expected[frozenset(deleted)]
            assert source.retained_tokens(revision) == tokens
            assert revision.retained_tokens == len(tokens)
            assert source.delete(source.base, frozenset(deleted)).target == revision


def test_boundary_fixture_preserves_ids_instead_of_reencoding_text() -> None:
    # This fixture's vocabulary merges "ab" when encoded together. Piecewise
    # source blocks retain IDs 10 and 11 even when deletion makes them adjacent.
    vocabulary = {"a": (10,), "x": (12,), "b": (11,), "ab": (99,)}
    blocks = (
        TokenRecord(A, vocabulary["a"]),
        TokenRecord(B, vocabulary["x"]),
        TokenRecord(C, vocabulary["b"]),
    )
    source = SealedSource.seal(prefix=(1,), records=blocks, tokenization=PIN)
    target = source.delete(source.base, frozenset({B})).target
    assert source.retained_tokens(source.base) == (1, 10, 12, 11)
    assert source.retained_tokens(target) == (1, 10, 11)
    assert source.retained_tokens(target) != (1, *vocabulary["ab"])


def test_empty_record_ledger_is_valid_but_empty_record_blocks_are_not() -> None:
    source = SealedSource.seal(prefix=(1, 90), records=(), tokenization=PIN)
    assert source.retained_tokens(source.base) == (1, 90)
    assert source.base.retained_tokens == 2
    assert source.delete(source.base, frozenset()).target == source.base
    with pytest.raises(ValueError):
        TokenRecord(A, ())


@pytest.mark.parametrize("prefix", [(), (90,), (90, 1), (1, 90, 1)])
def test_prefix_requires_exactly_one_initial_bos(prefix: TokenIds) -> None:
    with pytest.raises(ValueError):
        SealedSource.seal(prefix=prefix, records=RECORDS, tokenization=PIN)


def test_record_cannot_introduce_another_bos() -> None:
    with pytest.raises(ValueError):
        SealedSource.seal(
            prefix=(1,), records=(TokenRecord(A, (10, 1, 2)),), tokenization=PIN
        )


@pytest.mark.parametrize("bad_id", ["", " ", "\n", 1, None])
def test_record_id_must_be_a_nonempty_string(bad_id: object) -> None:
    with pytest.raises(ValueError):
        TokenRecord(cast(RecordId, bad_id), (10,))


def test_duplicate_record_ids_are_rejected() -> None:
    with pytest.raises(ValueError):
        SealedSource.seal(
            prefix=(1,),
            records=(TokenRecord(A, (10,)), TokenRecord(A, (20,))),
            tokenization=PIN,
        )


@pytest.mark.parametrize("bad_token", [True, False, -1, 1.5, "10", None])
def test_noninteger_boolean_and_negative_tokens_fail_every_token_boundary(
    bad_token: object,
) -> None:
    tokens = cast(TokenIds, (bad_token,))
    with pytest.raises(ValueError):
        TokenRecord(A, tokens)
    with pytest.raises(ValueError):
        Query("question", tokens, 4)
    with pytest.raises(ValueError):
        SealedSource.seal(prefix=(1, *tokens), records=(), tokenization=PIN)
    with pytest.raises(ValueError):
        replace(PIN, bos_id=cast(int, bad_token))


def test_zero_is_a_valid_token_id_and_can_be_bos() -> None:
    source = SealedSource.seal(
        prefix=(0, 90),
        records=(TokenRecord(A, (10,)),),
        tokenization=replace(PIN, bos_id=0),
    )
    assert source.retained_tokens(source.base) == (0, 90, 10)
    assert TokenRecord(A, (0,)).tokens == (0,)


@pytest.mark.parametrize("bad_tokens", [[10, 11], {10, 11}, "10", None])
def test_mutable_or_nontuple_token_blocks_are_rejected(bad_tokens: object) -> None:
    with pytest.raises(ValueError):
        TokenRecord(A, cast(TokenIds, bad_tokens))
    with pytest.raises(ValueError):
        Query("question", cast(TokenIds, bad_tokens), 4)
    with pytest.raises(ValueError):
        SealedSource.seal(
            prefix=cast(TokenIds, bad_tokens), records=(), tokenization=PIN
        )


@pytest.mark.parametrize(
    "bad_digest", ["", "sha256:abc", "A" * 64, "g" * 64, "a" * 63, None]
)
def test_tokenization_artifact_and_options_need_canonical_digests(
    bad_digest: object,
) -> None:
    with pytest.raises(ValueError):
        replace(PIN, artifact=cast(Digest, bad_digest))
    with pytest.raises(ValueError):
        replace(PIN, options=cast(Digest, bad_digest))


def test_unknown_tokenization_policy_is_rejected() -> None:
    with pytest.raises(ValueError):
        TokenizationPin(
            Digest("a" * 64),
            Digest("b" * 64),
            "unknown",  # type: ignore[arg-type]
            1,
        )


def test_source_identity_binds_tokenization_and_bos(source: SealedSource) -> None:
    pins = (
        replace(PIN, artifact=Digest("c" * 64)),
        replace(PIN, options=Digest("c" * 64)),
        replace(PIN, policy="original-token-boundaries-v1"),
    )
    for pin in pins:
        altered = SealedSource.seal(prefix=(1, 90), records=RECORDS, tokenization=pin)
        assert altered.id != source.id
        assert altered.base.id != source.base.id
    changed_bos = SealedSource.seal(
        prefix=(3, 90), records=RECORDS, tokenization=replace(PIN, bos_id=3)
    )
    assert changed_bos.id != source.id


def test_source_identity_binds_order_ids_blocks_and_prefix(
    source: SealedSource,
) -> None:
    alternatives = (
        ((1, 91), RECORDS),
        ((1, 90), tuple(reversed(RECORDS))),
        ((1, 90), (replace(RECORDS[0], id=RecordId("renamed")), *RECORDS[1:])),
        ((1, 90), (replace(RECORDS[0], tokens=(10, 12, 2)), *RECORDS[1:])),
        # Same flattened tokens, different ownership boundaries.
        ((1, 90), (TokenRecord(A, (10, 11)), TokenRecord(B, (2, 20, 2)), RECORDS[2])),
    )
    for prefix, records in alternatives:
        altered = SealedSource.seal(prefix=prefix, records=records, tokenization=PIN)
        assert altered.id != source.id
        assert altered.base.id != source.base.id
    identical = SealedSource.seal(prefix=(1, 90), records=RECORDS, tokenization=PIN)
    assert identical.id == source.id
    assert identical.base == source.base


def test_identity_is_independent_of_process_hash_seed() -> None:
    program = """
import json
from emend import Digest, RecordId, SealedSource, TokenizationPin, TokenRecord
pin = TokenizationPin(Digest('a' * 64), Digest('b' * 64), 'piecewise-record-blocks-v1', 1)
ids = (RecordId('a|b'), RecordId('雪'), RecordId('a'))
records = tuple(TokenRecord(record_id, (10 + index,)) for index, record_id in enumerate(ids))
source = SealedSource.seal(prefix=(1,), records=records, tokenization=pin)
target = source.delete(source.base, frozenset(ids)).target
print(json.dumps([source.id, source.base.id, target.id]))
"""
    results = [
        json.loads(
            subprocess.check_output(
                [sys.executable, "-c", program],
                env={**os.environ, "PYTHONHASHSEED": seed},
                text=True,
            )
        )
        for seed in ("1", "99")
    ]
    assert results[0] == results[1]


def test_record_ids_have_unambiguous_identity_encoding() -> None:
    sources = [
        SealedSource.seal(
            prefix=(1,),
            records=(TokenRecord(RecordId(record_id), (10,)),),
            tokenization=PIN,
        )
        for record_id in ("a,b", 'a"b', "a\\b", "雪", "e\u0301", "é")
    ]
    assert len({source.id for source in sources}) == 6


def test_unknown_ids_are_rejected_even_in_mixed_or_empty_ledgers(
    source: SealedSource,
) -> None:
    for requested in (frozenset({UNKNOWN}), frozenset({A, UNKNOWN})):
        with pytest.raises(ValueError):
            source.delete(source.base, requested)
    empty = SealedSource.seal(prefix=(1,), records=(), tokenization=PIN)
    with pytest.raises(ValueError):
        empty.delete(empty.base, frozenset({A}))


@pytest.mark.parametrize(
    "bad_ids", [{A}, [A, A], (A, A), frozenset({""}), frozenset({1})]
)
def test_requests_require_immutable_valid_id_sets(
    source: SealedSource, bad_ids: object
) -> None:
    with pytest.raises(ValueError):
        source.delete(source.base, cast(frozenset[RecordId], bad_ids))


def test_foreign_revisions_fail_before_planning_or_resolving(
    source: SealedSource,
) -> None:
    other = SealedSource.seal(prefix=(1, 91), records=RECORDS, tokenization=PIN)
    with pytest.raises(InvalidRevisionError):
        source.delete(other.base, frozenset())
    with pytest.raises(InvalidRevisionError):
        source.retained_tokens(other.base)


def test_complete_revision_is_checked_against_ledger(source: SealedSource) -> None:
    forged = (
        replace(source.base, id=RevisionId("0" * 64)),
        replace(source.base, retained_tokens=10),
        replace(source.base, deleted=frozenset({A})),
        replace(source.base, deleted=frozenset({UNKNOWN})),
        replace(source.base, source=SourceId("0" * 64)),
    )
    for revision in forged:
        with pytest.raises(InvalidRevisionError):
            source.delete(revision, frozenset())
        with pytest.raises(InvalidRevisionError):
            source.retained_tokens(revision)


def test_valid_external_revision_and_request_are_accepted(source: SealedSource) -> None:
    planned = source.delete(source.base, frozenset({A}))
    external_prior = Revision(source.base.source, source.base.id, frozenset(), 11)
    external_target = Revision(
        planned.target.source, planned.target.id, frozenset({A}), 8
    )
    request = DeletionRequest(external_prior, external_target, frozenset({A}))
    admitted = source.validate_request(request, expected_prior=source.base)
    assert admitted == planned.target
    assert source.retained_tokens(admitted) == (1, 90, 20, 2, 30, 31, 32, 2)


def test_stale_request_is_distinct_from_malformed_request(source: SealedSource) -> None:
    first = source.delete(source.base, frozenset({A}))
    next_request = source.delete(first.target, frozenset({B}))
    with pytest.raises(StaleRevisionError):
        source.validate_request(first, expected_prior=first.target)
    with pytest.raises(StaleRevisionError):
        source.validate_request(next_request, expected_prior=source.base)
    # The target is canonical, but it does not match the requested union.
    malformed = replace(next_request, requested=frozenset())
    with pytest.raises(InvalidDeletionRequestError):
        source.validate_request(malformed, expected_prior=source.base)
    assert (
        source.validate_request(next_request, expected_prior=first.target)
        == next_request.target
    )


def test_admission_rejects_forged_requests_and_validates_noops(
    source: SealedSource,
) -> None:
    first = source.delete(source.base, frozenset({A}))
    other = SealedSource.seal(prefix=(1, 91), records=RECORDS, tokenization=PIN)
    malformed = (
        replace(first, prior=replace(source.base, retained_tokens=10)),
        replace(first, target=replace(first.target, id=RevisionId("0" * 64))),
        replace(first, target=replace(first.target, retained_tokens=9)),
        replace(first, target=replace(first.target, deleted=frozenset({UNKNOWN}))),
        replace(first, target=other.base),
        replace(first, prior=other.base),
        replace(first, target=source.base),
        replace(first, target=source.delete(source.base, frozenset({B})).target),
        replace(first, requested=frozenset({UNKNOWN})),
        replace(first, requested=frozenset()),
        DeletionRequest(source.base, first.target, frozenset()),
        DeletionRequest(first.target, source.base, frozenset()),
    )
    for request in malformed:
        with pytest.raises(InvalidDeletionRequestError):
            source.validate_request(request, expected_prior=source.base)
    original = (1, 90, 10, 11, 2, 20, 2, 30, 31, 32, 2)
    assert source.retained_tokens(source.base) == original


@pytest.mark.parametrize("bad_length", [True, False, -1, 1.5, None])
def test_revision_length_requires_a_nonnegative_integer(
    source: SealedSource, bad_length: object
) -> None:
    with pytest.raises(ValueError):
        replace(source.base, retained_tokens=cast(int, bad_length))


def test_invalid_accepted_revision_is_not_reported_as_stale(
    source: SealedSource,
) -> None:
    request = source.delete(source.base, frozenset({A}))
    with pytest.raises(InvalidRevisionError):
        source.validate_request(
            request, expected_prior=replace(source.base, retained_tokens=10)
        )


@pytest.mark.parametrize("bad_budget", [True, False, -1, 0, 1.5])
def test_query_requires_positive_integer_answer_budget(bad_budget: object) -> None:
    with pytest.raises(ValueError):
        Query("question", (40,), cast(int, bad_budget))


def test_queries_and_workload_events_preserve_source_independence(
    source: SealedSource,
) -> None:
    query = Query("latest-value", (40, 41), 4)
    request = source.delete(source.base, frozenset({A}))
    workload = Workload(
        (Ask(source.base, query), Delete(request), Ask(request.target, query))
    )
    accepted = source.base
    question_contexts = []
    for event in workload.events:
        if isinstance(event, Delete):
            accepted = source.validate_request(event.request, expected_prior=accepted)
        else:
            assert event.revision == accepted
            question_contexts.append(source.retained_tokens(event.revision))
    assert question_contexts == [
        (1, 90, 10, 11, 2, 20, 2, 30, 31, 32, 2),
        (1, 90, 20, 2, 30, 31, 32, 2),
    ]
    assert Workload(()).events == ()
    with pytest.raises(ValueError):
        Query("", (40,), 4)
    with pytest.raises(ValueError):
        Query("empty-question", (), 4)
    with pytest.raises(ValueError):
        Workload(cast(tuple[Event, ...], [Ask(source.base, query)]))
    with pytest.raises(ValueError):
        Workload(cast(tuple[Event, ...], (query,)))


def test_value_objects_and_source_are_immutable(source: SealedSource) -> None:
    query = Query("question", (40,), 4)
    request = source.delete(source.base, frozenset({A}))
    values = (
        (PIN, "bos_id", 2),
        (RECORDS[0], "tokens", (99,)),
        (source.base, "retained_tokens", 0),
        (request, "target", source.base),
        (query, "tokens", (99,)),
        (Delete(request), "request", request),
        (Ask(source.base, query), "revision", request.target),
        (Workload(()), "events", (Ask(source.base, query),)),
    )
    for value, name, replacement in values:
        with pytest.raises(FrozenInstanceError):
            setattr(value, name, replacement)


def test_core_import_needs_no_third_party_packages() -> None:
    # -S excludes site-packages; supply only the package's source directory.
    program = """
import sys
sys.path.insert(0, sys.argv[1])
import emend
assert emend.SealedSource
assert 'torch' not in sys.modules
print('stdlib-only import passed')
"""
    import emend

    assert emend.__file__ is not None
    result = subprocess.check_output(
        [sys.executable, "-S", "-c", program, str(Path(emend.__file__).parent.parent)],
        text=True,
    )
    assert result.strip() == "stdlib-only import passed"
