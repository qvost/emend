"""Deterministic frozen-model fixtures and decoded task scores.

Preparation uses a local tokenizer. Importing this module needs no model runtime.
Replay consumes sealed IDs; the record interpreter reads structured fields only.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import random
import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Literal, Protocol, TypeVar, cast

from . import study as _study
from ._artifact_store import ArtifactStoreError, ByteIdentity
from ._study_artifacts import STUDY_DECODED_LIMIT, _raw_bytes, read_study_artifacts
from .context import (
    Ask,
    Delete,
    Digest,
    Query,
    RecordId,
    RevisionId,
    SealedSource,
    TokenIds,
    TokenizationPin,
    TokenRecord,
    Workload,
)
from .methods import FullReplay
from .study import ExecutionPin, ReferenceAnswer

SCHEMA = "emend-frozen-assay-v1"
EVIDENCE_SCHEMA = "emend-assay-execution-evidence-v1"
GROUPS = (
    "shared-key-overwrites",
    "distinct-key-controls",
    "delayed-repeated-keys",
    "retained-restatements",
)
SCHEDULES = ("base", "a", "b", "union", "a-then-b", "b-then-a", "repeat-a")
CANONICAL_SCHEDULES = SCHEDULES[:4]
RECORD_COUNTS = (8, 16, 10, 12, 14, 16, 8, 12)
TOKEN_TARGETS = (576, 1664, 768, 1024, 1280, 1664, 576, 1024)
ARTIFACT_CAP = 64 * 1024 * 1024
DEADLINE_SECONDS = 1800
REQUIRED_EVIDENCE_ROLES = (
    "configuration",
    "tokenizer",
    "tokenizer-options",
    "environment",
    "numerical-policy",
    "numeric-tolerances",
    "checkpoint-inventory",
    "conversion-policy",
    "conversion-code",
    "tensor-inventory",
    "model-license",
    "backend-license",
    "dependency-lock",
    "backend-calibration",
    "backend-holdout",
    "tokenizer-witness",
    "resource-observations",
    "study-preflight",
)
TOKENIZER_OPTIONS: dict[str, object] = {
    "backend": "tokenizers.Tokenizer",
    "encode": {"add_special_tokens": False},
    "decode": {"skip_special_tokens": False},
    "padding": None,
    "truncation": None,
}
_POLICIES: dict[str, object] = {
    "generator": {
        "version": "nonce-latest-value-v1",
        "consonants": "bcdfghjklmnpqrstvwxyz",
        "vowels": "aeiou",
        "nonce_syllables": 4,
        "namespaces": {"calibration": "ka", "evaluation": "tu"},
        "record_counts": RECORD_COUNTS,
        "token_targets": TOKEN_TARGETS,
        "padding": "round-robin complete neutral note sentences until target",
        "note": " This is an ordinary entry in the record list.",
    },
    "split": {"groups": GROUPS, "calibration_indices": (0, 1), "size": 32},
    "interpreter": {"rule": "last retained structured record for the exact key"},
    "decoder": {
        "name": "decoded-ascii-exact-v1",
        "terminal_eos_removed": 1,
        "skip_special_tokens": False,
        "strip": " \t\r\n\v\f",
        "comparison": "exact ASCII string; no case, Unicode or punctuation changes",
    },
    "gate": {
        "canonical_schedules": CANONICAL_SCHEDULES,
        "aggregate_percent": 90,
        "group_percent": 75,
        "answer_changing_percent": 75,
        "all_schedules_and_teardown": True,
        "max_calibration_simplifications": 1,
        "evaluation_retuning": False,
    },
    "resources": {
        "artifact_bytes": ARTIFACT_CAP,
        "deadline_seconds": DEADLINE_SECONDS,
        "host_reserve_bytes": 1024**3,
        "device_reserve_bytes": 512 * 1024**2,
        "device_ceiling_percent": 85,
        "source_tokens": (512, 1792),
        "branch_tokens": 2048,
        "query_tokens": 128,
        "max_new_tokens": 128,
        "batch": 1,
    },
    "failure": {"events": "abort-treatment-v1", "fallback": "no-fallback-v1"},
}
Split = Literal["calibration", "evaluation"]


class AssayAdmissionError(ValueError):
    """Fixtures, evidence or limits failed validation before model work."""


class AssayTokenizer(Protocol):
    def encode(self, text: str) -> TokenIds: ...
    def decode(self, tokens: TokenIds) -> str: ...


def policy_digest(name: str) -> Digest:
    return _study._digest(_POLICIES[name])


@dataclass(frozen=True, slots=True)
class Record:
    id: RecordId
    key: str
    value: str


@dataclass(frozen=True, slots=True)
class Fixture:
    id: str
    group: str
    local_index: int
    split: Split
    records: tuple[Record, ...]
    a: RecordId
    b: RecordId
    query_keys: tuple[str, str]


def interpret(fixture: Fixture, deleted: frozenset[RecordId], key: str) -> str:
    """Read fields in order without consulting token gathering or model outputs."""
    known = {record.id for record in fixture.records}
    if not deleted <= known:
        raise AssayAdmissionError("interpreter received unknown record IDs")
    current: str | None = None
    for record in fixture.records:
        if record.id not in deleted and record.key == key:
            current = record.value
    if current is None:
        raise AssayAdmissionError("question has no surviving answer")
    if re.fullmatch("[a-z]+", current) is None:
        raise AssayAdmissionError("interpreter target must be lowercase ASCII")
    return current


def generate_fixtures(seed: int = 0) -> tuple[Fixture, ...]:
    """Assign splits and nonce namespaces before constructing edits or questions."""
    if type(seed) is not int or seed < 0:
        raise AssayAdmissionError("seed must be a nonnegative integer")
    rng = random.Random(seed)
    used: set[str] = set()

    def nonce(split: Split) -> str:
        while True:
            value = ("ka" if split == "calibration" else "tu") + "".join(
                rng.choice("bcdfghjklmnpqrstvwxyz") + rng.choice("aeiou")
                for _ in range(4)
            )
            if value not in used:
                used.add(value)
                return value

    fixtures: list[Fixture] = []
    for group in GROUPS:
        for index, count in enumerate(RECORD_COUNTS):
            split: Split = "calibration" if index < 2 else "evaluation"
            keys = [nonce(split) for _ in range(count)]
            values = [nonce(split) for _ in range(count)]
            if group == "delayed-repeated-keys":
                a, b = 1, 5
                keys[a] = keys[b] = keys[0]
                keys[6] = keys[2]
                questions = (keys[0], keys[2])
            else:
                a, b = 2, 4
                keys[a] = keys[0]
                if group == "distinct-key-controls":
                    keys[b] = keys[1]
                    questions = (keys[0], keys[1])
                else:
                    keys[b] = keys[0]
                    keys[6] = keys[1]
                    questions = (keys[0], keys[1])
                    if group == "retained-restatements":
                        keys[5], values[5] = keys[b], values[b]
            records = tuple(
                Record(
                    RecordId(str(_study._digest((seed, group, index, position)))[:24]),
                    key,
                    value,
                )
                for position, (key, value) in enumerate(zip(keys, values, strict=True))
            )
            fixture = Fixture(
                str(_study._digest((group, records))),
                group,
                index,
                split,
                records,
                records[a].id,
                records[b].id,
                questions,
            )
            fixtures.append(fixture)
    result = tuple(fixtures)
    validate_fixtures(result)
    return result


def validate_fixtures(fixtures: tuple[Fixture, ...]) -> None:
    if len(fixtures) != 32:
        raise AssayAdmissionError("assay requires 32 base contexts")
    seen: set[Digest] = set()
    split_values: dict[str, set[str]] = {"calibration": set(), "evaluation": set()}
    slots: set[tuple[str, int]] = set()
    for fixture in fixtures:
        index = fixture.local_index
        if fixture.group not in GROUPS or type(index) is not int or not 0 <= index < 8:
            raise AssayAdmissionError("invalid topology or local context index")
        slot = (fixture.group, index)
        if slot in slots:
            raise AssayAdmissionError("duplicate topology context")
        slots.add(slot)
        if fixture.split != ("calibration" if index < 2 else "evaluation"):
            raise AssayAdmissionError("base context split changed")
        if len(fixture.records) != RECORD_COUNTS[index]:
            raise AssayAdmissionError("record count differs from frozen recipe")
        ids = {record.id for record in fixture.records}
        if len(ids) != len(fixture.records) or not {fixture.a, fixture.b} <= ids:
            raise AssayAdmissionError("record identities are missing or duplicated")
        if fixture.a == fixture.b or len(set(fixture.query_keys)) != 2:
            raise AssayAdmissionError("edits and question definitions must be distinct")
        semantic = _study._digest(tuple((r.key, r.value) for r in fixture.records))
        if semantic in seen:
            raise AssayAdmissionError("duplicate semantic contexts")
        seen.add(semantic)
        split_values[fixture.split].update(
            value
            for record in fixture.records
            for value in (record.id, record.key, record.value)
        )
        for deleted in (
            frozenset(),
            frozenset({fixture.a}),
            frozenset({fixture.b}),
            frozenset({fixture.a, fixture.b}),
        ):
            for key in fixture.query_keys:
                interpret(fixture, deleted, key)
    if split_values["calibration"] & split_values["evaluation"]:
        raise AssayAdmissionError("nonce or record identities cross splits")


@dataclass(frozen=True, slots=True)
class RecordBlock:
    record: Record
    text: str
    tokens: TokenIds
    start: int
    stop: int


@dataclass(frozen=True, slots=True)
class PreparedContext:
    fixture: Fixture
    task_version: int
    prefix_text: str
    blocks: tuple[RecordBlock, ...]
    source: SealedSource
    query_texts: tuple[str, str]
    queries: tuple[Query, Query]
    references: tuple[ReferenceAnswer, ...]


@dataclass(frozen=True, slots=True)
class Schedule:
    name: str
    workload: Workload
    required_tokens: int


def build_schedules(context: PreparedContext) -> tuple[Schedule, ...]:
    fixture, source = context.fixture, context.source
    steps = (
        (),
        ((fixture.a,),),
        ((fixture.b,),),
        ((fixture.a, fixture.b),),
        ((fixture.a,), (fixture.b,)),
        ((fixture.b,), (fixture.a,)),
        ((fixture.a,), (fixture.a,)),
    )
    schedules: list[Schedule] = []
    for name, changes in zip(SCHEDULES, steps, strict=True):
        events: list[Ask | Delete] = []
        revision = source.base
        upper = revision.retained_tokens
        if not changes:
            events.extend(Ask(revision, query) for query in context.queries)
        for ids in changes:
            request = source.delete(revision, frozenset(ids))
            events.append(Delete(request))
            if request.target != revision:
                upper += request.target.retained_tokens
            revision = request.target
            events.extend(Ask(revision, query) for query in context.queries)
        upper += sum(
            len(e.query.tokens) + e.query.max_new_tokens
            for e in events
            if isinstance(e, Ask)
        )
        schedules.append(Schedule(name, Workload(tuple(events)), upper))
    return tuple(schedules)


def _encoded(
    tokenizer: AssayTokenizer, text: str, pin: TokenizationPin, vocabulary_size: int
) -> TokenIds:
    tokens = tokenizer.encode(text)
    if (
        not isinstance(tokens, tuple)
        or not tokens
        or any(type(t) is not int or not 0 <= t < vocabulary_size for t in tokens)
    ):
        raise AssayAdmissionError("tokenizer returned invalid or empty IDs")
    if pin.bos_id in tokens:
        raise AssayAdmissionError("tokenizer inserted an undeclared BOS")
    return tokens


def prepare_context(
    fixture: Fixture,
    tokenizer: AssayTokenizer,
    execution: ExecutionPin,
    *,
    task_version: int = 1,
) -> PreparedContext:
    if type(task_version) is not int or task_version not in (1, 2):
        raise AssayAdmissionError("only the original task and one simplification exist")
    pin = execution.tokenization
    if (
        pin.options != _study._digest(TOKENIZER_OPTIONS)
        or pin.policy != "piecewise-record-blocks-v1"
    ):
        raise AssayAdmissionError("tokenizer options or boundary policy differ")
    prefix = (
        "Read the records in order. For a key, the last retained record gives its value.\n"
        "Answer later questions with the value only.\nRecords:\n"
        if task_version == 1
        else "The last retained record gives each key's value. Complete with the value only.\nRecords:\n"
    )
    prefix_ids = (pin.bos_id,) + _encoded(
        tokenizer, prefix, pin, execution.vocabulary_size
    )
    texts = [
        f"{record.id}: {record.key} = {record.value}"
        if task_version == 1
        else f"{record.key} = {record.value}"
        for record in fixture.records
    ]
    notes = [""] * len(texts)

    def encode_block(index: int) -> TokenIds:
        return _encoded(
            tokenizer,
            texts[index] + notes[index] + "\n",
            pin,
            execution.vocabulary_size,
        )

    encoded = [encode_block(i) for i in range(len(texts))]
    target = TOKEN_TARGETS[fixture.local_index]
    for step in range(4096):
        total = len(prefix_ids) + sum(map(len, encoded))
        if total >= target:
            break
        index = step % len(texts)
        notes[index] += " This is an ordinary entry in the record list."
        encoded[index] = encode_block(index)
    total = len(prefix_ids) + sum(map(len, encoded))
    if not target <= total <= 1792:
        raise AssayAdmissionError("padding cannot meet source limits within 16 records")
    blocks: list[RecordBlock] = []
    offset = len(prefix_ids)
    for record, text, note, tokens in zip(
        fixture.records, texts, notes, encoded, strict=True
    ):
        blocks.append(
            RecordBlock(
                record, text + note + "\n", tokens, offset, offset + len(tokens)
            )
        )
        offset += len(tokens)
    source = SealedSource.seal(
        prefix=prefix_ids,
        records=tuple(TokenRecord(b.record.id, b.tokens) for b in blocks),
        tokenization=pin,
    )
    if execution.eos_id in source.retained_tokens(source.base):
        raise AssayAdmissionError("source contains an inserted EOS")
    query_texts = tuple(
        f"\nQuestion: What is the current value of {key}?\nAnswer:"
        if task_version == 1
        else f"\nLatest {key} = "
        for key in fixture.query_keys
    )
    queries = tuple(
        Query(
            f"{fixture.id}/q{i}",
            _encoded(tokenizer, text, pin, execution.vocabulary_size),
            128,
        )
        for i, text in enumerate(query_texts)
    )
    references: list[ReferenceAnswer] = []
    for deleted in (
        frozenset(),
        frozenset({fixture.a}),
        frozenset({fixture.b}),
        frozenset({fixture.a, fixture.b}),
    ):
        revision = source.delete(source.base, deleted).target
        for key, query in zip(fixture.query_keys, queries, strict=True):
            if (
                len(query.tokens) > 128
                or revision.retained_tokens + len(query.tokens) + 128 > 2048
            ):
                raise AssayAdmissionError("query exceeds frozen branch limits")
            answer = interpret(fixture, deleted, key)
            answer_ids = _encoded(tokenizer, answer, pin, execution.vocabulary_size)
            if execution.eos_id in query.tokens or execution.eos_id in answer_ids:
                raise AssayAdmissionError("query or reference contains an inserted EOS")
            references.append(
                ReferenceAnswer(revision.id, query.id, answer_ids, answer)
            )
    return PreparedContext(
        fixture,
        task_version,
        prefix,
        tuple(blocks),
        source,
        (query_texts[0], query_texts[1]),
        (queries[0], queries[1]),
        tuple(references),
    )


@dataclass(frozen=True, slots=True)
class Artifact:
    path: str
    bytes: int
    sha256: Digest
    role: str


def resolve_artifacts(
    root: Path, artifacts: tuple[Artifact, ...], *, require_roles: bool = True
) -> dict[str, Path]:
    """Validate every indexed byte stream without loading model dependencies."""
    resolved: dict[str, Path] = {}
    paths: set[Path] = set()
    for artifact in artifacts:
        relative = Path(artifact.path)
        path = (root / relative).resolve()
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or not path.is_relative_to(root.resolve())
            or path in paths
        ):
            raise AssayAdmissionError(
                "artifact paths must be distinct and relative to evidence"
            )
        if not artifact.role or artifact.role in resolved:
            raise AssayAdmissionError("artifact roles must be nonempty and unique")
        if (
            type(artifact.bytes) is not int
            or artifact.bytes < 0
            or re.fullmatch("[0-9a-f]{64}", artifact.sha256) is None
        ):
            raise AssayAdmissionError("invalid artifact size or hash")
        if not path.is_file() or path.stat().st_size != artifact.bytes:
            raise AssayAdmissionError("artifact is missing or its size differs")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != artifact.sha256:
            raise AssayAdmissionError("artifact bytes differ from their pin")
        paths.add(path)
        resolved[artifact.role] = path
    if require_roles and not set(REQUIRED_EVIDENCE_ROLES) <= resolved.keys():
        raise AssayAdmissionError(
            "execution evidence has unresolved prerequisite roles"
        )
    return resolved


def _report_files(root: Path, artifacts: tuple[Artifact, ...]) -> dict[str, Path]:
    """Verify the complete outer inventory without following any child path."""
    files: dict[str, Path] = {}
    paths: set[Path] = set()
    for artifact in artifacts:
        relative = Path(artifact.path)
        if relative.is_absolute() or ".." in relative.parts or relative in paths:
            raise AssayAdmissionError(
                "artifact paths must be distinct and relative to evidence"
            )
        if not artifact.role or artifact.role in files:
            raise AssayAdmissionError("artifact roles must be nonempty and unique")
        files[artifact.role] = root / relative
        paths.add(relative)
    for artifact in artifacts:
        try:
            _raw_bytes(
                files[artifact.role],
                ARTIFACT_CAP,
                ByteIdentity(artifact.bytes, artifact.sha256),
            )
        except (ValueError, ArtifactStoreError) as error:
            raise AssayAdmissionError("invalid retained artifact") from error
    return files


def validate_execution_pins(
    execution: ExecutionPin, artifacts: tuple[Artifact, ...]
) -> None:
    indexed = {a.role: a.sha256 for a in artifacts}
    for role, digest in (
        ("configuration", execution.configuration),
        ("tokenizer", execution.tokenization.artifact),
        ("tokenizer-options", execution.tokenization.options),
        ("environment", execution.resolved_environment),
        ("numerical-policy", execution.numerical_policy),
    ):
        if indexed.get(role) != digest:
            raise AssayAdmissionError(
                "execution pin does not resolve to the required artifact"
            )
    if indexed["tokenizer-options"] != _study._digest(TOKENIZER_OPTIONS):
        raise AssayAdmissionError("unsupported tokenizer options")


@dataclass(frozen=True, slots=True)
class TaskScore:
    raw_ids: TokenIds | None
    raw_decoded: str | None
    normalized: str | None
    target: str
    reference_token_match: bool | None
    task_correct: bool | None
    output_status: Literal["complete", "partial", "unavailable"]
    operational_success: bool
    stop_reason: str
    decoder_policy: Digest
    unscorable_reason: str | None


def score_answer(
    *,
    raw_ids: TokenIds | None,
    reference: ReferenceAnswer,
    tokenizer: AssayTokenizer,
    eos_id: int,
    output_status: Literal["complete", "partial", "unavailable"] = "complete",
    operational_success: bool = True,
    stop_reason: str = "eos",
) -> TaskScore:
    """Decode after closure and keep task correctness distinct from token equality."""
    score = TaskScore(
        raw_ids,
        None,
        None,
        reference.interpreter_answer,
        None,
        None,
        output_status,
        operational_success,
        stop_reason,
        policy_digest("decoder"),
        None,
    )
    if raw_ids is None:
        return replace(score, unscorable_reason="complete model output unavailable")
    actual = raw_ids[:-1] if raw_ids and raw_ids[-1] == eos_id else raw_ids
    if output_status == "complete":
        expected = (
            reference.tokens[:-1]
            if reference.tokens and reference.tokens[-1] == eos_id
            else reference.tokens
        )
        score = replace(score, reference_token_match=actual == expected)
    try:
        decoded = tokenizer.decode(actual)
        if (
            not isinstance(decoded, str)
            or re.fullmatch("[a-z]+", reference.interpreter_answer) is None
        ):
            raise ValueError("invalid decoded text or interpreter target")
        normalized = decoded.strip(" \t\r\n\v\f")
    except Exception:
        return replace(score, unscorable_reason="evaluator failed; aggregate invalid")
    score = replace(score, raw_decoded=decoded, normalized=normalized)
    if output_status != "complete":
        return replace(score, unscorable_reason="complete model output unavailable")
    expected = (
        reference.tokens[:-1]
        if reference.tokens and reference.tokens[-1] == eos_id
        else reference.tokens
    )
    return replace(
        score,
        reference_token_match=actual == expected,
        task_correct=normalized == reference.interpreter_answer,
    )


@dataclass(frozen=True, slots=True)
class QuestionResult:
    context_id: str
    group: str
    split: Split
    schedule: str
    event_index: int
    revision: RevisionId
    query_id: str
    outcome: str
    score: TaskScore | None
    skip_reason: str | None = None


@dataclass(frozen=True, slots=True)
class QuestionCounts:
    scheduled: int
    attempted: int
    complete_answer: int
    failed: int
    skipped: int
    unscorable: int
    correct: int
    observed_accuracy: float | None
    scheduled_accuracy: float | None


def question_counts(rows: tuple[QuestionResult, ...]) -> QuestionCounts:
    complete = sum(
        r.score is not None and r.score.output_status == "complete" for r in rows
    )
    unscorable = sum(
        r.score is not None
        and r.score.output_status == "complete"
        and r.score.task_correct is None
        for r in rows
    )
    correct = sum(
        r.score is not None
        and r.score.task_correct is True
        and r.score.output_status == "complete"
        for r in rows
    )
    return QuestionCounts(
        len(rows),
        sum(r.outcome != "skipped" for r in rows),
        complete,
        sum(r.outcome == "failed" for r in rows),
        sum(r.outcome == "skipped" for r in rows),
        unscorable,
        correct,
        correct / complete if complete and not unscorable else None,
        correct / len(rows) if rows and not unscorable else None,
    )


@dataclass(frozen=True, slots=True)
class GateDecision:
    split: Split
    manifest: Digest
    decision: Literal["continue", "stop"]
    violations: tuple[str, ...]
    canonical: QuestionCounts
    groups: tuple[tuple[str, QuestionCounts], ...]
    answer_changing: QuestionCounts
    answer_changing_pairs: tuple[tuple[str, RevisionId, str], ...]
    no_deletion: QuestionCounts
    deletion: QuestionCounts
    policy: Digest


_QUALITY_VIOLATIONS = frozenset(
    {
        "aggregate task accuracy below 90 percent",
        "topology task accuracy below 75 percent or missing",
        "answer-changing task accuracy below 75 percent or missing",
    }
)


def _quality_only(violations: tuple[str, ...]) -> bool:
    return bool(violations) and all(
        violation in _QUALITY_VIOLATIONS for violation in violations
    )


def _gate_status(
    calibration: GateDecision | None, evaluation: GateDecision | None
) -> Literal["passed", "negative", "failed"]:
    if calibration is None:
        return "failed"
    if calibration.decision == "stop":
        return (
            "negative"
            if evaluation is None and _quality_only(calibration.violations)
            else "failed"
        )
    if calibration.violations or evaluation is None:
        return "failed"
    if evaluation.decision == "stop":
        return "negative" if _quality_only(evaluation.violations) else "failed"
    return "failed" if evaluation.violations else "passed"


def decide_gate(
    contexts: tuple[PreparedContext, ...],
    rows: tuple[QuestionResult, ...],
    *,
    split: Split,
    manifest: Digest,
    integrity_violations: tuple[str, ...] = (),
) -> GateDecision:
    expected: dict[tuple[str, RevisionId, str], ReferenceAnswer] = {}
    changed: set[tuple[str, RevisionId, str]] = set()
    scheduled: set[tuple[str, str, int, RevisionId, str]] = set()
    expected_groups: dict[str, str] = {}
    for context in contexts:
        if context.fixture.split != split:
            continue
        expected_groups[context.fixture.id] = context.fixture.group
        for schedule in build_schedules(context):
            for index, event in enumerate(schedule.workload.events):
                if isinstance(event, Ask):
                    scheduled.add(
                        (
                            context.fixture.id,
                            schedule.name,
                            index,
                            event.revision.id,
                            event.query.id,
                        )
                    )
        base = {
            r.query_id: r.interpreter_answer
            for r in context.references
            if r.revision == context.source.base.id
        }
        for reference in context.references:
            key = (context.fixture.id, reference.revision, reference.query_id)
            if key in expected:
                raise AssayAdmissionError("duplicate reference pairs")
            expected[key] = reference
            if reference.interpreter_answer != base[reference.query_id]:
                changed.add(key)
    selected = tuple(
        r for r in rows if r.split == split and r.schedule in CANONICAL_SCHEDULES
    )
    keys = [(r.context_id, r.revision, r.query_id) for r in selected]
    violations = list(integrity_violations)
    supplied = [
        (r.context_id, r.schedule, r.event_index, r.revision, r.query_id)
        for r in rows
        if r.split == split
    ]
    if set(supplied) != scheduled or len(supplied) != len(scheduled):
        violations.append("scheduled question coverage is incomplete or duplicated")
    if any(
        r.group != expected_groups.get(r.context_id)
        or (
            r.score is not None
            and (
                r.score.decoder_policy != policy_digest("decoder")
                or (r.context_id, r.revision, r.query_id) not in expected
                or r.score.target
                != expected[(r.context_id, r.revision, r.query_id)].interpreter_answer
            )
        )
        for r in rows
        if r.split == split
    ):
        violations.append("question metadata differs from frozen references")
    expected_size = 64 if split == "calibration" else 192
    if (
        len(expected) != expected_size
        or set(keys) != expected.keys()
        or len(keys) != len(set(keys))
    ):
        violations.append("canonical pair coverage is incomplete or duplicated")
    if any(
        r.outcome != "answered"
        or r.score is None
        or not r.score.operational_success
        or r.score.output_status != "complete"
        for r in rows
        if r.split == split
    ):
        violations.append("scheduled questions or teardown did not complete")
    canonical = question_counts(selected)
    groups = tuple(
        (group, question_counts(tuple(r for r in selected if r.group == group)))
        for group in GROUPS
    )
    changing_rows = tuple(
        r for r in selected if (r.context_id, r.revision, r.query_id) in changed
    )
    changing = question_counts(changing_rows)
    if canonical.unscorable or any(
        r.score is not None
        and r.score.unscorable_reason == "evaluator failed; aggregate invalid"
        for r in rows
        if r.split == split
    ):
        violations.append("evaluator failed")
    if canonical.correct * 100 < expected_size * 90:
        violations.append("aggregate task accuracy below 90 percent")
    if any(
        count.scheduled != expected_size // 4
        or count.correct * 100 < count.scheduled * 75
        for _, count in groups
    ):
        violations.append("topology task accuracy below 75 percent or missing")
    if (
        not changed
        or changing.scheduled != len(changed)
        or changing.correct * 100 < len(changed) * 75
    ):
        violations.append("answer-changing task accuracy below 75 percent or missing")
    return GateDecision(
        split,
        manifest,
        "stop" if violations else "continue",
        tuple(violations),
        canonical,
        groups,
        changing,
        tuple(sorted(changed)),
        question_counts(tuple(r for r in selected if r.schedule == "base")),
        question_counts(tuple(r for r in selected if r.schedule != "base")),
        policy_digest("gate"),
    )


def _object(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise AssayAdmissionError("expected a JSON object")
    return cast(dict[str, object], value)


def _array(value: object) -> list[object]:
    if not isinstance(value, list):
        raise AssayAdmissionError("expected a JSON array")
    return cast(list[object], value)


def _text(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise AssayAdmissionError("expected a nonempty string")
    return value


def _int(value: object, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise AssayAdmissionError("expected an integer within the declared bounds")
    return value


def _ids(value: object) -> TokenIds:
    return tuple(_int(token) for token in _array(value))


def _read_json(path: Path, *, limit: int = ARTIFACT_CAP) -> object:
    if not path.is_file() or path.stat().st_size > limit:
        raise AssayAdmissionError("JSON artifact is missing or exceeds its byte limit")
    try:
        return cast(object, json.loads(path.read_bytes()))
    except (ValueError, UnicodeError) as error:
        raise AssayAdmissionError("invalid JSON artifact") from error


def _artifact(value: object) -> Artifact:
    item = _object(value)
    return Artifact(
        _text(item["path"]),
        _int(item["bytes"]),
        Digest(_text(item["sha256"])),
        _text(item["role"]),
    )


def _execution(value: object) -> ExecutionPin:
    item = _object(value)
    tokenization = _object(item["tokenization"])
    if tokenization["policy"] != "piecewise-record-blocks-v1":
        raise AssayAdmissionError("unsupported boundary policy")
    execution = ExecutionPin(
        _text(item["model_id"]),
        _text(item["weight_revision"]),
        _text(item["source_revision"]),
        Digest(_text(item["configuration"])),
        TokenizationPin(
            Digest(_text(tokenization["artifact"])),
            Digest(_text(tokenization["options"])),
            "piecewise-record-blocks-v1",
            _int(tokenization["bos_id"]),
        ),
        Digest(_text(item["resolved_environment"])),
        Digest(_text(item["numerical_policy"])),
        _int(item["eos_id"]),
        _int(item["vocabulary_size"], minimum=1),
    )
    if (execution.model_id, execution.weight_revision, execution.source_revision) != (
        _study._MODEL,
        _study._WEIGHTS,
        _study._SOURCE,
    ):
        raise AssayAdmissionError(
            "execution differs from the selected checkpoint or source"
        )
    if (
        not 0 <= execution.eos_id < execution.vocabulary_size
        or not 0 <= execution.tokenization.bos_id < execution.vocabulary_size
        or execution.eos_id == execution.tokenization.bos_id
    ):
        raise AssayAdmissionError("invalid special-token IDs")
    return execution


@dataclass(frozen=True, slots=True)
class AdmissionObservations:
    host_available_bytes: int
    device_free_bytes: int
    device_total_bytes: int


@dataclass(frozen=True, slots=True)
class ExecutionEvidence:
    path: Path
    digest: Digest
    execution: ExecutionPin
    artifacts: tuple[Artifact, ...]
    resources: _study.ResourceLimits
    admission: AdmissionObservations

    def role_digest(self, role: str) -> Digest:
        return next(
            artifact.sha256 for artifact in self.artifacts if artifact.role == role
        )


def read_execution_evidence(path: Path) -> ExecutionEvidence:
    """Resolve the agreed execution envelope using scalar files and hashes only."""
    item = _object(_read_json(path, limit=1024 * 1024))
    try:
        if item["schema_version"] != EVIDENCE_SCHEMA:
            raise AssayAdmissionError("unsupported execution evidence schema")
        execution = _execution(item["execution"])
        artifacts = tuple(_artifact(value) for value in _array(item["artifacts"]))
        resolved = resolve_artifacts(path.parent, artifacts)
        validate_execution_pins(execution, artifacts)
        resources = _object(item["resources"])
        limits = _study.ResourceLimits(
            *(
                _int(resources[name], minimum=1)
                for name in (
                    "host_peak_bytes",
                    "device_peak_bytes",
                    "retained_artifact_bytes",
                    "max_total_consumed_tokens",
                )
            )
        )
        raw_admission = _object(item["admission"])
        admission = AdmissionObservations(
            *(
                _int(raw_admission[name], minimum=1)
                for name in (
                    "host_available_bytes",
                    "device_free_bytes",
                    "device_total_bytes",
                )
            )
        )
        if (
            limits.retained_artifact_bytes > ARTIFACT_CAP
            or limits.max_total_consumed_tokens > 1_024_000
        ):
            raise AssayAdmissionError("attempt exceeds the hard artifact or token cap")
        if (
            sum(artifact.bytes for artifact in artifacts) + path.stat().st_size
            > limits.retained_artifact_bytes
        ):
            raise AssayAdmissionError(
                "prerequisite artifacts exceed the retained byte cap"
            )
        if (
            admission.host_available_bytes < 1024**3
            or admission.device_free_bytes < 512 * 1024**2
            or admission.device_free_bytes > admission.device_total_bytes
        ):
            raise AssayAdmissionError("resource admission reserves are unavailable")
        if (
            limits.device_peak_bytes * 100 >= admission.device_total_bytes * 85
            or limits.device_peak_bytes > admission.device_total_bytes - 512 * 1024**2
        ):
            raise AssayAdmissionError(
                "device ceiling violates the reserved memory policy"
            )
        measured = _object(_read_json(resolved["resource-observations"]))
        if (
            _int(measured["host_peak_bytes"], minimum=1) > limits.host_peak_bytes
            or _int(measured["device_peak_bytes"], minimum=1) > limits.device_peak_bytes
        ):
            raise AssayAdmissionError(
                "measured minimum footprint exceeds the resource ceiling"
            )
        for role in (
            "tokenizer-options",
            "environment",
            "numerical-policy",
            "numeric-tolerances",
        ):
            if resolved[role].read_bytes() != _study._encode(
                _read_json(resolved[role])
            ):
                raise AssayAdmissionError(
                    "pinned policy or environment bytes are not canonical"
                )
        _validate_prerequisites(resolved, execution)
        witness = _object(_read_json(resolved["tokenizer-witness"]))
        blocks = tuple(_text(value) for value in _array(witness["blocks"]))
        block_ids = tuple(_ids(value) for value in _array(witness["block_ids"]))
        deleted = frozenset(_int(value) for value in _array(witness["deleted_indices"]))
        retained = _ids(witness["retained_ids"])
        flattened = _ids(witness["flattened_ids"])
        if (
            witness["tokenizer_sha256"] != execution.tokenization.artifact
            or witness["options_sha256"] != execution.tokenization.options
            or not blocks
            or len(blocks) != len(block_ids)
            or not deleted
            or not deleted < frozenset(range(len(blocks)))
            or any(not ids for ids in block_ids)
        ):
            raise AssayAdmissionError(
                "tokenizer boundary witness is incomplete or stale"
            )
        if (
            retained
            != tuple(
                token
                for index, ids in enumerate(block_ids)
                if index not in deleted
                for token in ids
            )
            or retained == flattened
            or not flattened
        ):
            raise AssayAdmissionError(
                "tokenizer witness does not demonstrate the boundary difference"
            )
        for ids in (*block_ids, retained, flattened):
            _study._tokens(ids, execution.vocabulary_size)
    except (KeyError, StopIteration, TypeError, _study.StudyAdmissionError) as error:
        raise AssayAdmissionError("execution evidence is incomplete") from error
    return ExecutionEvidence(
        path.resolve(),
        Digest(hashlib.sha256(path.read_bytes()).hexdigest()),
        execution,
        artifacts,
        limits,
        admission,
    )


def _validate_bound_provenance(
    provenance: dict[str, object],
    paths: dict[str, Path],
    execution: ExecutionPin,
    *,
    current_converter: bool = True,
) -> None:
    checkpoint = _object(_read_json(paths["checkpoint-inventory"]))
    tensors = _object(_read_json(paths["tensor-inventory"]))
    conversion = _object(_read_json(paths["conversion-policy"]))
    expected: dict[str, object] = {
        "model_id": execution.model_id,
        "model_revision": execution.weight_revision,
        "fla_revision": execution.source_revision,
        "config_sha256": execution.configuration,
        "tokenizer_sha256": execution.tokenization.artifact,
        "checkpoint_sha256": checkpoint["checkpoint_sha256"],
        "source_inventory": checkpoint["source_inventory"],
        "destination_inventory": tensors["destination_inventory"],
        "destination_inventory_sha256": tensors["destination_inventory_sha256"],
        "conversion_policy": conversion["conversion_policy"],
        "embedding_head_equal_and_tied": True,
        "all_parameters_frozen": True,
        "eval": True,
        "unexplained_missing_keys": [],
        "unexplained_unexpected_keys": [],
    }
    if current_converter:
        expected["converter_sha256"] = hashlib.sha256(
            paths["conversion-code"].read_bytes()
        ).hexdigest()
    if any(
        _study._encode(provenance.get(name)) != _study._encode(value)
        for name, value in expected.items()
    ):
        raise AssayAdmissionError(
            "prerequisite provenance differs from indexed conversion evidence"
        )


_GRAPH_POLICY = "private-scope-token-graph-v1"
_LEDGER_EXTENSION = (
    "live_workspace_bytes",
    "live_graphs",
    "graph_intermediate_bytes",
    "graph_intermediate_accounting",
    "logical_input_tokens",
    "logical_attempted_input_tokens",
    "preparation_input_tokens",
    "preparation_attempted_input_tokens",
    "preparation_wall_ns",
    "preparation_reset_wall_ns",
    "preparation_events",
    "workspace_imports",
    "workspace_exports",
    "execution_policy",
)


def _validate_memory(
    value: object, *, require_graph: bool = False, require_preparation: bool = False
) -> None:
    """Accept old observations only when the entire graph extension is absent."""
    ledger = _object(value)
    completed = _int(ledger["input_tokens"])
    attempted = _int(ledger["attempted_input_tokens"])
    exact = _boolean(ledger["token_counts_exact"])
    for name in ("live_states", "live_state_bytes", "live_readout_bytes"):
        _int(ledger[name])
    for name in (
        "peak_owned_bytes",
        "shared_weight_bytes",
        "emitted_tokens",
    ):
        if name in ledger:
            _int(ledger[name])
    for name in (
        "cuda_allocated_bytes",
        "cuda_reserved_bytes",
        "cuda_peak_allocated_bytes",
        "cuda_peak_reserved_bytes",
    ):
        if name in ledger and ledger[name] is not None:
            _int(ledger[name])
    if completed > attempted or (exact and completed != attempted):
        raise AssayAdmissionError("memory token accounting is inconsistent")
    if "partial_reason" in ledger:
        reason = _nullable_text(ledger["partial_reason"])
        if exact and reason is not None:
            raise AssayAdmissionError(
                "exact memory accounting retains a partial reason"
            )
    present = ledger.keys() & set(_LEDGER_EXTENSION)
    if not present and not require_graph:
        return
    if present != set(_LEDGER_EXTENSION):
        raise AssayAdmissionError("memory graph accounting extension is incomplete")
    if ledger["execution_policy"] not in (
        _GRAPH_POLICY,
        "eager-fixed-token-step-v1",
        "whole-or-segmented-fla-diagnostic-v1",
    ):
        raise AssayAdmissionError("unsupported memory execution policy")
    _text(ledger["graph_intermediate_accounting"])
    if ledger["graph_intermediate_bytes"] is not None:
        _int(ledger["graph_intermediate_bytes"])
    for name in (
        "live_workspace_bytes",
        "live_graphs",
        "workspace_imports",
        "workspace_exports",
    ):
        _int(ledger[name])
    logical = _int(ledger["logical_input_tokens"])
    logical_attempted = _int(ledger["logical_attempted_input_tokens"])
    preparation = _int(ledger["preparation_input_tokens"])
    preparation_attempted = _int(ledger["preparation_attempted_input_tokens"])
    if (
        logical + preparation != completed
        or logical_attempted + preparation_attempted != attempted
        or logical > logical_attempted
        or preparation > preparation_attempted
        or (
            exact
            and (logical != logical_attempted or preparation != preparation_attempted)
        )
    ):
        raise AssayAdmissionError("logical and preparation token accounting differs")
    wall = _int(ledger["preparation_wall_ns"])
    reset = _int(ledger["preparation_reset_wall_ns"])
    events = tuple(map(_object, _array(ledger["preparation_events"])))
    stages = (
        "warmup-1",
        "warmup-2",
        "warmup-3",
        "capture-recording",
        "capture-validation",
    )
    if tuple(event["stage"] for event in events) != stages[: len(events)]:
        raise AssayAdmissionError("preparation events are not an ordered prefix")
    event_attempted = event_completed = event_wall = 0
    for index, event in enumerate(events):
        inputs = _int(event["input_tokens"])
        if (
            inputs != (0 if event["stage"] == "capture-recording" else 1)
            or event["status"] not in ("attempted", "completed")
            or (event["status"] == "attempted" and (exact or index != len(events) - 1))
        ):
            raise AssayAdmissionError("invalid preparation event accounting")
        event_attempted += inputs
        if event["status"] == "completed":
            event_completed += inputs
        event_wall += _int(event["wall_ns"])
    if (event_attempted, event_completed) != (preparation_attempted, preparation):
        raise AssayAdmissionError("preparation events and token counts differ")
    if ledger["execution_policy"] == _GRAPH_POLICY and (
        require_preparation
        or ledger["workspace_imports"]
        or ledger["workspace_exports"]
    ):
        if len(events) != len(stages) or any(
            event["status"] != "completed" for event in events
        ):
            raise AssayAdmissionError(
                "completed graph execution lacks complete preparation evidence"
            )
    # Event windows and reset windows are disjoint subsets of preparation time.
    if event_wall + reset > wall:
        raise AssayAdmissionError("preparation durations exceed their whole window")


def _validate_memory_snapshots(value: object, *, require_graph: bool = False) -> bool:
    """Validate every retained snapshot, including failed and combined windows."""
    exact = True
    if isinstance(value, dict):
        item = _object(value)
        for name, child in item.items():
            if name == "memory" or name.endswith("_ledger"):
                if child is not None:
                    _validate_memory(child, require_graph=require_graph)
                    exact = _boolean(_object(child)["token_counts_exact"]) and exact
            else:
                exact = (
                    _validate_memory_snapshots(child, require_graph=require_graph)
                    and exact
                )
        if item.get("stage") == "setup.replay" and "cost" in item:
            memory = _object(item["cost"])["memory"]
            if memory is not None:
                _validate_memory(
                    memory,
                    require_graph=require_graph,
                    require_preparation=_int(
                        _object(memory).get("logical_input_tokens", 0)
                    )
                    > 1,
                )
        if "setup_attempts" in item and "teardown_cost" in item:
            observed = tuple(_retained_memories(item))
            for name in ("teardown_cost", "workload_plus_teardown"):
                memory = _object(item[name])["memory"]
                if memory is None or "preparation_events" not in _object(memory):
                    continue
                final = _object(memory)
                for previous in observed:
                    for counter in (
                        "preparation_input_tokens",
                        "preparation_attempted_input_tokens",
                        "preparation_wall_ns",
                        "preparation_reset_wall_ns",
                    ):
                        if counter in previous and _int(final[counter]) < _int(
                            previous[counter]
                        ):
                            raise AssayAdmissionError(
                                "final preparation accounting decreased"
                            )
                    if len(_array(final["preparation_events"])) < len(
                        _array(previous.get("preparation_events", []))
                    ):
                        raise AssayAdmissionError(
                            "final preparation events disappeared"
                        )
        if not exact and "teardown_cost" in item:
            for name in ("teardown_cost", "workload_plus_teardown"):
                if name in item:
                    memory = _object(item[name])["memory"]
                    if memory is not None and _object(memory)["token_counts_exact"]:
                        raise AssayAdmissionError(
                            "final scope exactness contradicts an inexact observation"
                        )
        if item.get("teardown_complete") is True:
            for name in ("teardown_cost", "workload_plus_teardown"):
                if name in item:
                    memory = _object(item[name])["memory"]
                    if memory is not None and _live_allocations(_object(memory)):
                        raise AssayAdmissionError(
                            "completed scope retains owned allocations"
                        )
    elif isinstance(value, list):
        for child in _array(value):
            exact = (
                _validate_memory_snapshots(child, require_graph=require_graph) and exact
            )
    return exact


def _retained_memories(value: object) -> Iterator[dict[str, object]]:
    if isinstance(value, dict):
        for name, child in _object(value).items():
            if name == "memory" or name.endswith("_ledger"):
                if child is not None:
                    yield _object(child)
            else:
                yield from _retained_memories(child)
    elif isinstance(value, list):
        for child in _array(value):
            yield from _retained_memories(child)


def _live_allocations(ledger: dict[str, object]) -> bool:
    return any(
        _int(ledger[name])
        for name in (
            "live_states",
            "live_state_bytes",
            "live_readout_bytes",
            "live_workspace_bytes",
            "live_graphs",
        )
        if name in ledger
    )


def _validate_zero_ledger(value: object, *, require_graph: bool = False) -> None:
    _validate_memory(value, require_graph=require_graph)
    ledger = _object(value)
    if _live_allocations(ledger) or ledger["token_counts_exact"] is not True:
        raise AssayAdmissionError(
            "prerequisite cleanup or token accounting is incomplete"
        )


def _validate_numeric_fields(
    values: tuple[object, ...],
    relative_bound: float,
    *,
    absolute_offset: float = 0.002,
    absolute_relative: float = 0.02,
) -> None:
    if not values:
        raise AssayAdmissionError("prerequisite numerical observations are missing")
    for value in values:
        field = _object(value)
        numbers = tuple(
            field[name] for name in ("max_abs", "relative_rms", "reference_max_abs")
        )
        if any(
            type(number) not in (int, float)
            or not math.isfinite(cast(float, number))
            or cast(float, number) < 0
            for number in numbers
        ):
            raise AssayAdmissionError("prerequisite numerical observations are invalid")
        absolute, relative, reference = (cast(float, number) for number in numbers)
        if (
            field["finite"] is not True
            or relative > relative_bound
            or absolute > absolute_offset + absolute_relative * reference
        ):
            raise AssayAdmissionError(
                "prerequisite numerical observations exceed frozen bounds"
            )


def _validate_persistent_comparison(comparison: dict[str, object]) -> None:
    fields = tuple(map(_object, _array(comparison["fields"])))
    if len(fields) != 96 or {(field["layer"], field["field"]) for field in fields} != {
        (layer, name)
        for layer in range(24)
        for name in (
            "recurrent_state",
            "conv_state[0]",
            "conv_state[1]",
            "conv_state[2]",
        )
    }:
        raise AssayAdmissionError(
            "continuation persistent-field coverage is incomplete"
        )
    _validate_numeric_fields((*fields, comparison["logits"]), 0.02)


def _validate_prerequisites(paths: dict[str, Path], execution: ExecutionPin) -> None:
    """Check the retained conversion, continuation and integrated replay reports."""
    checkpoint = _object(_read_json(paths["checkpoint-inventory"]))
    tensors = _object(_read_json(paths["tensor-inventory"]))
    conversion = _object(_read_json(paths["conversion-policy"]))
    source = tuple(map(_object, _array(checkpoint["source_inventory"])))
    destination = tuple(map(_object, _array(tensors["destination_inventory"])))
    if (
        checkpoint["model_id"] != execution.model_id
        or checkpoint["model_revision"] != execution.weight_revision
        or not source
        or not destination
        or len({_text(row["source"]) for row in source}) != len(source)
        or len({_text(row["name"]) for row in destination}) != len(destination)
        or checkpoint["source_tensor_count"] != len(source)
        or checkpoint["source_payload_bytes"]
        != sum(_int(row["bytes"], minimum=1) for row in source)
        or conversion["checkpoint_sha256"] != checkpoint["checkpoint_sha256"]
        or tensors["destination_inventory_sha256"]
        != hashlib.sha256(json.dumps(destination, sort_keys=True).encode()).hexdigest()
        or conversion["destination_inventory_sha256"]
        != tensors["destination_inventory_sha256"]
        or conversion["embedding_head_equal_and_tied"] is not True
    ):
        raise AssayAdmissionError("strict checkpoint or conversion inventories differ")
    tolerances = _object(_read_json(paths["numeric-tolerances"]))
    calibration = _object(_read_json(paths["backend-calibration"]))
    holdout = _object(_read_json(paths["backend-holdout"]))
    for report, current in ((calibration, False), (holdout, True)):
        if report["status"] != "passed" or report["errors"] != 0:
            raise AssayAdmissionError("a prerequisite has not passed")
        _validate_bound_provenance(
            _object(report["provenance"]), paths, execution, current_converter=current
        )
        require_graph = (
            _object(report["provenance"]).get("execution_policy") == _GRAPH_POLICY
        )
        _validate_memory_snapshots(report, require_graph=require_graph)
        _validate_zero_ledger(
            report["teardown_scope_ledger"], require_graph=require_graph
        )
        if "canonical_teardown_ledger" in report:
            _validate_zero_ledger(
                report["canonical_teardown_ledger"], require_graph=require_graph
            )
        if (
            _study._encode(report["fixed_reference_thresholds"])
            != _study._encode(tolerances["source_reference_bounds"])
            or report["reference_files"] != conversion["reference_files"]
        ):
            raise AssayAdmissionError(
                "conversion reference evidence differs from frozen bounds"
            )
        mlps = tuple(map(_object, _array(report["mlp_reference"])))
        if len(mlps) != 96 or {
            (probe["layer"], probe["length"], probe["dtype"]) for probe in mlps
        } != {
            (layer, length, dtype)
            for layer in range(24)
            for length in (1, 65)
            for dtype in ("torch.float32", "torch.bfloat16")
        }:
            raise AssayAdmissionError("conversion MLP probe coverage is incomplete")
        for probe in mlps:
            fp32 = probe["dtype"] == "torch.float32"
            _validate_numeric_fields(
                (probe,),
                2e-5 if fp32 else 0.02,
                absolute_offset=2e-5 if fp32 else 0.002,
                absolute_relative=2e-5 if fp32 else 0.02,
            )
        layers = tuple(map(_object, _array(report["layer_reference"])))
        if len(layers) != 2 or {
            (layer["layer"], layer["length"]) for layer in layers
        } != {(0, 1), (0, 65)}:
            raise AssayAdmissionError("conversion layer probe coverage is incomplete")
        _validate_numeric_fields(layers, 0.02)
        if any(_object(layer)["D_perturbation_exact"] is not True for layer in layers):
            raise AssayAdmissionError(
                "unused checkpoint fields lack conversion evidence"
            )
    frozen = _object(holdout["continuation_policy"])
    if (
        frozen["canonical"] != "fixed-token-step-v1"
        or frozen["calibration_sha256"]
        != hashlib.sha256(paths["backend-calibration"].read_bytes()).hexdigest()
        or _study._encode(frozen) != _study._encode(tolerances["continuation"])
    ):
        raise AssayAdmissionError(
            "continuation holdout is not bound to prior calibration"
        )
    calibrated = tuple(map(_object, _array(calibration["continuation"])))
    cases = tuple(map(_object, _array(holdout["continuation"])))
    lengths = {1, 3, 4, 5, 63, 64, 65}
    if (
        len(calibrated) != 7
        or {_int(case["length"]) for case in calibrated} != lengths
        or len(cases) != 14
        or any(
            {_int(case["length"]) for case in cases if case["split"] == split}
            != lengths
            for split in ("calibration-recheck", "heldout")
        )
    ):
        raise AssayAdmissionError(
            "continuation calibration or holdout coverage is incomplete"
        )
    for case in (*calibrated, *cases):
        tokens = _ids(case["token_ids"])
        _study._tokens(tokens, execution.vocabulary_size)
        if (
            len(tokens) != case["length"]
            or case["restored_continuation_exact"] is not True
            or (case["length"] == 65 and case["fixed_step_repeat_exact"] is not True)
            or case["independent_mutated_fields"] != 96
        ):
            raise AssayAdmissionError(
                "continuation or independent storage evidence failed"
            )
        _validate_persistent_comparison(_object(case["whole_vs_token_step"]))
    for case in cases:
        proof = _object(case["two_branch_storage_proof"])
        if (
            case["canonical_policy"] != "fixed-token-step-v1"
            or case["canonical_vs_explicit_token_step_exact"] is not True
            or case["parent_and_other_branch_unchanged"] is not True
            or proof["pairwise_disjoint"] is not True
            or proof["fresh_cache_layer_and_state_dicts"] is not True
            or proof["unique_storage_count"] != 288
            or proof["persistent_fields_per_state"] != 96
        ):
            raise AssayAdmissionError(
                "canonical continuation or branch independence failed"
            )
        comparisons = [_object(case["whole_vs_token_step"])]
        segments = tuple(map(_object, _array(case["segmented"])))
        if case["length"] != 1 and not segments:
            raise AssayAdmissionError("segmented continuation evidence is missing")
        for segment in segments:
            if segment["canonical_exact"] is not True:
                raise AssayAdmissionError("segmented canonical continuation differs")
            comparisons.append(_object(segment["vs_token_step"]))
        for comparison in comparisons:
            if comparison["bounded_error_gate"] != "passed":
                raise AssayAdmissionError(
                    "efficient continuation diagnostic exceeded bounds"
                )
            _validate_persistent_comparison(comparison)
    preflight = _object(_read_json(paths["study-preflight"]))
    smoke = _object(preflight["smoke"])
    fixture = _object(preflight["fixture"])
    reports = _object(preflight["study_reports"])
    study = _object(reports["report.json"])
    manifest = _object(reports["manifest.json"])
    attestation = _object(reports["execution.json"])
    _validate_bound_provenance(
        _object(attestation["backend_provenance"]), paths, execution
    )
    require_graph = (
        _object(attestation["backend_provenance"]).get("execution_policy")
        == _GRAPH_POLICY
    )
    _validate_memory_snapshots(study, require_graph=require_graph)
    embedded_index = _object(preflight["study_index"])
    if embedded_index.get("schema_version") not in (None, "emend-replay-study-v1"):
        raise AssayAdmissionError(
            "encoded embedded preflight study indices are unsupported"
        )
    for entry in map(_object, _array(embedded_index["files"])):
        payload = _study._encode(reports[_text(entry["path"])])
        if (
            len(payload) != entry["bytes"]
            or hashlib.sha256(payload).hexdigest() != entry["sha256"]
        ):
            raise AssayAdmissionError("indexed preflight study bytes differ")
    treatments = tuple(map(_object, _array(study["treatments"])))
    if (
        preflight["status"] != "passed"
        or smoke["status"] != "passed"
        or any(value is not True for value in _object(smoke["checks"]).values())
        or set(_object(smoke["checks"]))
        != {"closed_storage", "complete", "no_op", "questions", "repeat_outputs"}
        or smoke["fixture_sha256"] != _study._digest(fixture)
        or _object(fixture["backend_evidence"])["sha256"]
        != hashlib.sha256(paths["backend-holdout"].read_bytes()).hexdigest()
        or study["status"] != "complete"
        or study["primary_error"] is not None
        or study["cleanup_errors"] != []
        or study["manifest"] != _study._digest(manifest)
        or manifest["execution_evidence_digest"] != _study._digest(attestation)
        or attestation["environment_digest"] != execution.resolved_environment
        or attestation["numerical_policy_digest"] != execution.numerical_policy
        or len(treatments) != 2
        or _object(study["questions"])["answered"] != 16
        or _object(study["questions"])["scheduled"] != 16
    ):
        raise AssayAdmissionError(
            "integrated replay preflight evidence is incomplete or stale"
        )
    for treatment in treatments:
        if (
            treatment["status"] != "complete"
            or treatment["teardown_complete"] is not True
            or treatment["primary_error"] is not None
            or treatment["cleanup_errors"] != []
        ):
            raise AssayAdmissionError(
                "integrated replay preflight contains failed treatment rows"
            )
        _validate_zero_ledger(
            _object(treatment["teardown_cost"])["memory"], require_graph=require_graph
        )


class _Encoding(Protocol):
    @property
    def ids(self) -> list[int]: ...


class _TokenizerBackend(Protocol):
    def no_padding(self) -> None: ...
    def no_truncation(self) -> None: ...
    def get_vocab_size(self, with_added_tokens: bool = True) -> int: ...
    def token_to_id(self, token: str) -> int | None: ...
    def encode(self, text: str, *, add_special_tokens: bool) -> _Encoding: ...
    def decode(self, ids: list[int], *, skip_special_tokens: bool) -> str: ...


class _LocalTokenizer:
    def __init__(self, backend: _TokenizerBackend) -> None:
        self._backend = backend
        backend.no_padding()
        backend.no_truncation()

    def encode(self, text: str) -> TokenIds:
        return tuple(self._backend.encode(text, add_special_tokens=False).ids)

    def decode(self, tokens: TokenIds) -> str:
        return self._backend.decode(list(tokens), skip_special_tokens=False)


def _load_tokenizer(evidence: ExecutionEvidence) -> AssayTokenizer:
    paths = resolve_artifacts(evidence.path.parent, evidence.artifacts)
    module = importlib.import_module("tokenizers")
    backend = cast(
        _TokenizerBackend, module.Tokenizer.from_file(str(paths["tokenizer"]))
    )
    if (
        backend.get_vocab_size(with_added_tokens=True)
        != evidence.execution.vocabulary_size
    ):
        raise AssayAdmissionError(
            "serialized tokenizer vocabulary differs from execution"
        )
    if (
        backend.token_to_id("<s>") != evidence.execution.tokenization.bos_id
        or backend.token_to_id("</s>") != evidence.execution.eos_id
    ):
        raise AssayAdmissionError(
            "serialized tokenizer special IDs differ from execution"
        )
    tokenizer = _LocalTokenizer(backend)
    witness = _object(_read_json(paths["tokenizer-witness"]))
    blocks = tuple(_text(value) for value in _array(witness["blocks"]))
    deleted = frozenset(_int(value) for value in _array(witness["deleted_indices"]))
    if tuple(tokenizer.encode(block) for block in blocks) != tuple(
        _ids(value) for value in _array(witness["block_ids"])
    ) or tokenizer.encode(
        "".join(block for index, block in enumerate(blocks) if index not in deleted)
    ) != _ids(witness["flattened_ids"]):
        raise AssayAdmissionError("live tokenizer differs from retained witness")
    return tokenizer


@dataclass(frozen=True, slots=True)
class PreparedAssay:
    seed: int
    task_version: int
    snapshot: Path
    evidence_index: Path
    evidence_digest: Digest
    contexts: tuple[PreparedContext, ...]
    simplified_from: Path | None = None

    @property
    def manifest(self) -> Digest:
        return _study._digest(_manifest_contents(self))


def _manifest_contents(prepared: PreparedAssay) -> dict[str, object]:
    return {
        "schema_version": SCHEMA,
        "seed": prepared.seed,
        "task_version": prepared.task_version,
        "snapshot": prepared.snapshot,
        "evidence_index": prepared.evidence_index,
        "evidence_digest": prepared.evidence_digest,
        "contexts": prepared.contexts,
        "simplified_from": prepared.simplified_from,
        "policies": {
            name: {"contents": value, "sha256": _study._digest(value)}
            for name, value in _POLICIES.items()
        },
        "schedules": tuple(
            (context.fixture.id, build_schedules(context))
            for context in prepared.contexts
        ),
        "required_tokens": sum(
            schedule.required_tokens
            for context in prepared.contexts
            for schedule in build_schedules(context)
        ),
        "counts": {
            "contexts": 32,
            "calibration": 8,
            "evaluation": 24,
            "scopes": 224,
            "questions": 640,
            "deletions": 288,
            "events": 928,
        },
    }


def _decode_context(
    value: object, fixture: Fixture, execution: ExecutionPin, version: int
) -> PreparedContext:
    item = _object(value)
    if (
        _study._encode(item["fixture"]) != _study._encode(fixture)
        or item["task_version"] != version
    ):
        raise AssayAdmissionError("fixture differs from seeded split or task version")
    source_item = _object(item["source"])
    source = SealedSource.seal(
        prefix=_ids(source_item["_prefix"]),
        records=tuple(
            TokenRecord(RecordId(_text(record["id"])), _ids(record["tokens"]))
            for record in map(_object, _array(source_item["_records"]))
        ),
        tokenization=execution.tokenization,
    )
    if _study._encode(source) != _study._encode(source_item):
        raise AssayAdmissionError("sealed source identity or ledger changed")
    blocks = tuple(
        RecordBlock(
            record,
            _text(raw["text"]),
            _ids(raw["tokens"]),
            _int(raw["start"]),
            _int(raw["stop"]),
        )
        for record, raw in zip(
            fixture.records, map(_object, _array(item["blocks"])), strict=True
        )
    )
    queries = tuple(
        Query(
            _text(raw["id"]),
            _ids(raw["tokens"]),
            _int(raw["max_new_tokens"], minimum=1),
        )
        for raw in map(_object, _array(item["queries"]))
    )
    query_texts = tuple(_text(text) for text in _array(item["query_texts"]))
    refs = tuple(
        ReferenceAnswer(
            RevisionId(_text(raw["revision"])),
            _text(raw["query_id"]),
            _ids(raw["tokens"]),
            _text(raw["interpreter_answer"]),
        )
        for raw in map(_object, _array(item["references"]))
    )
    if len(queries) != 2 or len(query_texts) != 2 or len({q.id for q in queries}) != 2:
        raise AssayAdmissionError("duplicate or missing query definitions")
    context = PreparedContext(
        fixture,
        version,
        _text(item["prefix_text"]),
        blocks,
        source,
        (query_texts[0], query_texts[1]),
        (queries[0], queries[1]),
        refs,
    )
    offset = len(source._prefix)
    for block, token_record in zip(blocks, source._records, strict=True):
        if (
            (block.record.id, block.tokens) != (token_record.id, token_record.tokens)
            or (block.start, block.stop) != (offset, offset + len(block.tokens))
            or not block.text.endswith("\n")
        ):
            raise AssayAdmissionError("record block or delimiter ownership changed")
        offset = block.stop
    if not 512 <= source.base.retained_tokens <= 1792:
        raise AssayAdmissionError("source length is outside the frozen range")
    expected: dict[tuple[RevisionId, str], str] = {}
    for schedule in build_schedules(context):
        for event in schedule.workload.events:
            if isinstance(event, Ask):
                _study._tokens(event.query.tokens, execution.vocabulary_size)
                if (
                    len(event.query.tokens) > 128
                    or event.query.max_new_tokens != 128
                    or execution.tokenization.bos_id in event.query.tokens
                    or event.revision.retained_tokens + len(event.query.tokens) + 128
                    > 2048
                ):
                    raise AssayAdmissionError("query violates the sealed branch policy")
                key = fixture.query_keys[queries.index(event.query)]
                expected[event.revision.id, event.query.id] = interpret(
                    fixture, event.revision.deleted, key
                )
    if (
        len(refs) != 8
        or len({(r.revision, r.query_id) for r in refs}) != 8
        or {(r.revision, r.query_id): r.interpreter_answer for r in refs} != expected
    ):
        raise AssayAdmissionError("missing or conflicting canonical references")
    _study._tokens(source.retained_tokens(source.base), execution.vocabulary_size)
    for ref in refs:
        _study._tokens(ref.tokens, execution.vocabulary_size)
    return context


def read_prepared_assay(path: Path) -> tuple[PreparedAssay, ExecutionEvidence]:
    envelope = _object(_read_json(path))
    try:
        item = _object(envelope["contents"])
        if item["schema_version"] != SCHEMA or envelope[
            "manifest_sha256"
        ] != _study._digest(item):
            raise AssayAdmissionError("manifest schema or hash differs")
        evidence = read_execution_evidence(Path(_text(item["evidence_index"])))
        if item["evidence_digest"] != evidence.digest:
            raise AssayAdmissionError("execution evidence index changed")
        seed, version = _int(item["seed"]), _int(item["task_version"], minimum=1)
        if version not in (1, 2):
            raise AssayAdmissionError("only one task simplification is declared")
        contexts = tuple(
            _decode_context(value, fixture, evidence.execution, version)
            for value, fixture in zip(
                _array(item["contexts"]), generate_fixtures(seed), strict=True
            )
        )
        prior = item["simplified_from"]
        prepared = PreparedAssay(
            seed,
            version,
            Path(_text(item["snapshot"])),
            evidence.path,
            evidence.digest,
            contexts,
            Path(_text(prior)) if prior is not None else None,
        )
        if _study._encode(_manifest_contents(prepared)) != _study._encode(item):
            raise AssayAdmissionError("manifest policies, counts or schedules changed")
        if (
            sum(
                schedule.required_tokens
                for c in contexts
                for schedule in build_schedules(c)
            )
            > evidence.resources.max_total_consumed_tokens
        ):
            raise AssayAdmissionError(
                "aggregate token budget below conservative required work"
            )
        if (version == 1) != (prior is None):
            raise AssayAdmissionError(
                "simplification provenance is missing or unexpected"
            )
    except (KeyError, TypeError, ValueError) as error:
        if isinstance(error, AssayAdmissionError):
            raise
        raise AssayAdmissionError(
            "prepared manifest is incomplete or inconsistent"
        ) from error
    return prepared, evidence


def prepare_assay(
    *,
    snapshot: Path,
    evidence: Path,
    output: Path,
    seed: int = 0,
    task_version: int = 1,
    prior_report: Path | None = None,
) -> Path:
    """Seal all fixtures with local tokenizer bytes and refuse existing outputs."""
    resolved = read_execution_evidence(evidence)
    _check_snapshot(snapshot, resolved)
    if (task_version == 1 and prior_report is not None) or (
        task_version == 2 and prior_report is None
    ):
        raise AssayAdmissionError(
            "task simplification requires its failed calibration report"
        )
    tokenizer = _load_tokenizer(resolved)
    contexts = tuple(
        prepare_context(
            fixture, tokenizer, resolved.execution, task_version=task_version
        )
        for fixture in generate_fixtures(seed)
    )
    prepared = PreparedAssay(
        seed,
        task_version,
        snapshot.resolve(),
        resolved.path,
        resolved.digest,
        contexts,
        prior_report.resolve() if prior_report else None,
    )
    if prior_report is not None:
        _check_simplification(prepared, prior_report)
    if (
        sum(
            schedule.required_tokens
            for context in contexts
            for schedule in build_schedules(context)
        )
        > resolved.resources.max_total_consumed_tokens
    ):
        raise AssayAdmissionError(
            "aggregate token budget below conservative required work"
        )
    payload = _study._encode(
        {"manifest_sha256": prepared.manifest, "contents": _manifest_contents(prepared)}
    )
    if len(payload) > resolved.resources.retained_artifact_bytes:
        raise AssayAdmissionError("prepared manifest exceeds the artifact cap")
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        output.mkdir()
    except FileExistsError as error:
        raise AssayAdmissionError("preparation output already exists") from error
    with (output / "manifest.json").open("xb") as stream:
        stream.write(payload)
    read_prepared_assay(output / "manifest.json")
    return output / "manifest.json"


def _check_snapshot(snapshot: Path, evidence: ExecutionEvidence) -> None:
    for filename, digest in (
        ("config.json", evidence.execution.configuration),
        ("tokenizer.json", evidence.execution.tokenization.artifact),
    ):
        path = snapshot / filename
        if (
            not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != digest
        ):
            raise AssayAdmissionError(
                "local snapshot configuration or tokenizer differs"
            )


@dataclass(frozen=True, slots=True)
class ScheduleResult:
    context_id: str
    split: Split
    schedule: str
    child_index: Path | None
    calibration_decision: Digest | None
    treatment: _study._TreatmentResult


@dataclass(frozen=True, slots=True)
class _DeviceObservation:
    window: str
    allocated_bytes: int
    reserved_bytes: int
    peak_allocated_bytes: int
    peak_reserved_bytes: int


@dataclass(frozen=True, slots=True)
class AssayReport:
    manifest: Digest
    artifacts: Path
    status: Literal["passed", "negative", "failed"]
    schedules: tuple[ScheduleResult, ...]
    questions: tuple[QuestionResult, ...]
    counts: QuestionCounts
    calibration: GateDecision | None
    evaluation: GateDecision | None
    integrity_violations: tuple[str, ...]
    shared_startup: tuple[_study._Attempt, ...]
    shared_teardown: tuple[_study._Attempt, ...]
    scoring_cost: _study.RuntimeCost
    publication_cost: _study.RuntimeCost
    primary_error: _study._Error | None
    cleanup_errors: tuple[_study._Error, ...]
    attempted_input_tokens: int
    completed_input_tokens: int
    emitted_tokens: int
    token_counts_exact: bool
    shared_weight_bytes: int | None
    admission: AdmissionObservations
    token_count_reason: str | None = None
    shared_device_observations: tuple[_DeviceObservation, ...] = ()
    schema_version: str = SCHEMA
    diagnostic_reason: str = (
        "whole and segmented task-fidelity diagnostics not collected"
    )
    fidelity_reason: str = (
        "KL, state errors and independent replay comparison not collected"
    )
    actual_evaluation_peak_bytes: int | None = None
    evaluation_peak_reason: str = (
        "continuous assay allocator peak unavailable; child scope peaks are inclusive"
    )
    deadline_reason: str = "deadline checked at operation and schedule boundaries; cannot preempt a hung kernel"


class AssayArtifactError(RuntimeError):
    """Publication failed after cleanup. The in-memory report retains all rows."""

    def __init__(self, report: AssayReport, original: BaseException) -> None:
        self.report = report
        self.original = original
        super().__init__("assay artifact publication failed")


_T = TypeVar("_T")
_begin = _study._begin
_finish = _study._finish


class _AssayRecorder:
    def __init__(self, check_boundary: Callable[[], None] | None = None) -> None:
        self.attempts: list[_study._Attempt] = []
        self.check_boundary = check_boundary
        self.observe_resources: Callable[[str], None] | None = None

    def run(
        self,
        stage: str,
        operation: Callable[[], _T],
        *,
        weights: _study._Weights | None = None,
        cleanup: bool = False,
    ) -> tuple[_T | None, tuple[_study._Error, ...]]:
        errors: list[_study._Error] = []
        mark: _study._Mark | None = None
        value: _T | None = None
        try:
            if self.check_boundary is not None and not cleanup:
                self.check_boundary()
            if weights is not None:
                weights.synchronize()
            mark = _begin()
        except BaseException as failure:
            errors.extend(_study._errors(failure, stage + ".before"))
        if not errors or cleanup:
            try:
                value = operation()
            except BaseException as failure:
                errors.extend(_study._errors(failure, stage))
        try:
            if weights is not None:
                weights.synchronize()
        except BaseException as failure:
            errors.extend(_study._errors(failure, stage + ".synchronize"))
        if self.observe_resources is not None:
            try:
                self.observe_resources(stage)
            except BaseException as failure:
                errors.extend(_study._errors(failure, stage + ".resources"))
        if self.check_boundary is not None and not cleanup:
            try:
                self.check_boundary()
            except BaseException as failure:
                errors.extend(_study._errors(failure, stage + ".boundary"))
        cost = _study._unmeasured(stage, "timing boundary unavailable")
        if mark is not None:
            try:
                cost = _finish(mark, stage, partial=bool(errors))
            except BaseException as failure:
                errors.extend(_study._errors(failure, stage + ".accounting"))
        self.attempts.append(
            _study._Attempt(
                stage,
                len(self.attempts) + 1,
                "failed" if errors else "succeeded",
                cost,
                errors[0] if errors else None,
                tuple(errors[1:]),
            )
        )
        return value, tuple(errors)


class _ArtifactBudget:
    reserve_bytes = 4 * 1024 * 1024

    def __init__(
        self, output: Path, limit: int, *, prerequisite_bytes: int = 0
    ) -> None:
        self.output, self.limit = output, limit
        self.prerequisite_bytes = prerequisite_bytes
        output.parent.mkdir(parents=True, exist_ok=True)
        try:
            output.mkdir()
        except FileExistsError as error:
            raise AssayAdmissionError("run output already exists") from error
        self.reserve = output / "failure-index-reserve"
        with self.reserve.open("xb") as stream:
            stream.write(b" " * 65536)

    def used(self) -> int:
        return self.prerequisite_bytes + sum(
            path.stat().st_size for path in self.output.rglob("*") if path.is_file()
        )

    def available_for_child(self) -> int:
        remaining = self.limit - self.used() - self.reserve_bytes
        if remaining <= 0:
            raise _study._Failure("budget", "assay artifact reserve is exhausted")
        return remaining

    def write(self, name: str, payload: bytes, *, final: bool = False) -> None:
        reserve = 0 if final else self.reserve_bytes
        if self.used() + len(payload) + reserve > self.limit:
            raise _study._Failure("artifact", "assay artifact cap exceeded")
        with (self.output / name).open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())


def _load_weights(snapshot: Path) -> _study._Weights:
    module = importlib.import_module("emend.backend")
    return cast(_study._Weights, module.FrozenModel.load(snapshot))


def _observe_admission() -> AdmissionObservations:
    module = importlib.import_module("torch")
    free, total = module.cuda.mem_get_info()
    available = next(
        int(line.split()[1]) * 1024
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemAvailable:")
    )
    return AdmissionObservations(
        available, _int(free, minimum=1), _int(total, minimum=1)
    )


def _start_device_window() -> None:
    module = importlib.import_module("torch")
    module.cuda.synchronize()
    module.cuda.reset_peak_memory_stats()


def _observe_device(window: str) -> _DeviceObservation:
    module = importlib.import_module("torch")
    return _DeviceObservation(
        window,
        _int(module.cuda.memory_allocated()),
        _int(module.cuda.memory_reserved()),
        _int(module.cuda.max_memory_allocated()),
        _int(module.cuda.max_memory_reserved()),
    )


def _check_live_admission(
    observed: AdmissionObservations, evidence: ExecutionEvidence
) -> None:
    measured_path = resolve_artifacts(evidence.path.parent, evidence.artifacts)[
        "resource-observations"
    ]
    measured = _object(_read_json(measured_path))
    if observed.device_total_bytes != evidence.admission.device_total_bytes:
        raise _study._Failure(
            "incompatible", "live device capacity differs from admission evidence"
        )
    if (
        observed.host_available_bytes
        < _int(measured["host_peak_bytes"], minimum=1) + 1024**3
        or observed.device_free_bytes
        < _int(measured["device_peak_bytes"], minimum=1) + 512 * 1024**2
    ):
        raise _study._Failure(
            "budget", "live memory cannot fit the measured footprint and reserves"
        )


def _schedule_plan(
    context: PreparedContext,
    schedule: Schedule,
    evidence: ExecutionEvidence,
    prepared: PreparedAssay,
    output: Path,
    *,
    artifact_limit: int,
    token_limit: int,
) -> _study.StudyPlan:
    return _study.StudyPlan(
        evidence.execution,
        _study.EvaluationPlan(
            context.references,
            policy_digest("split"),
            policy_digest("interpreter"),
            evidence.role_digest("numeric-tolerances"),
        ),
        replace(
            evidence.resources,
            retained_artifact_bytes=artifact_limit,
            max_total_consumed_tokens=token_limit,
        ),
        _study.policy_digest("initial-read-through-final-answer-v1"),
        _study.policy_digest("abort-treatment-v1"),
        _study.policy_digest("no-fallback-v1"),
        output,
        output.parent.parent,
        prepared.snapshot,
    )


def _score_schedule(
    context: PreparedContext,
    schedule: Schedule,
    treatment: _study._TreatmentResult,
    tokenizer: AssayTokenizer,
    eos_id: int,
) -> tuple[QuestionResult, ...]:
    references = {(r.revision, r.query_id): r for r in context.references}
    rows: list[QuestionResult] = []
    for event, result in zip(schedule.workload.events, treatment.events, strict=True):
        if not isinstance(event, Ask):
            continue
        answer = result.answer
        score = (
            score_answer(
                raw_ids=answer.tokens,
                reference=references[event.revision.id, event.query.id],
                tokenizer=tokenizer,
                eos_id=eos_id,
                output_status=answer.output_status,
                operational_success=result.outcome == "answered"
                and treatment.teardown_complete
                and treatment.status == "complete",
                stop_reason=answer.stop_reason,
            )
            if answer is not None
            else None
        )
        if (
            answer is not None
            and score is not None
            and score.reference_token_match != answer.score
        ):
            if answer.output_status == "complete":
                raise _study._Failure(
                    "evaluator", "reference-token score differs from child evaluator"
                )
        rows.append(
            QuestionResult(
                context.fixture.id,
                context.fixture.group,
                context.fixture.split,
                schedule.name,
                result.index,
                event.revision.id,
                event.query.id,
                result.outcome,
                score,
                result.skip_reason,
            )
        )
    return tuple(rows)


def _integrity_checks(
    contexts: tuple[PreparedContext, ...],
    schedules: tuple[ScheduleResult, ...],
    rows: tuple[QuestionResult, ...],
    split: Split,
) -> tuple[str, ...]:
    retained = tuple(map(_object, _array(json.loads(_study._encode(schedules)))))
    return _retained_integrity_checks(contexts, retained, rows, split)


def _retained_integrity_checks(
    contexts: tuple[PreparedContext, ...],
    schedules: tuple[dict[str, object], ...],
    rows: tuple[QuestionResult, ...],
    split: Split,
) -> tuple[str, ...]:
    violations: list[str] = []
    split_schedules = tuple(result for result in schedules if result["split"] == split)
    if len(split_schedules) != (56 if split == "calibration" else 168) or any(
        _object(result["treatment"])["status"] != "complete"
        or _object(result["treatment"])["teardown_complete"] is not True
        for result in split_schedules
    ):
        violations.append("all scheduled scopes and teardown must complete")
    for result in split_schedules:
        treatment = _object(result["treatment"])
        _validate_memory_snapshots(treatment)
        memory = _object(treatment["teardown_cost"])["memory"]
        if treatment["status"] != "complete":
            continue
        if (
            memory is None
            or _live_allocations(_object(memory))
            or _object(memory)["token_counts_exact"] is not True
        ):
            violations.append("treatment allocation or token ledger is incomplete")
        if (
            treatment["setup_status"] != "succeeded"
            or treatment["workload_complete"] is not True
            or treatment["primary_error"] is not None
            or treatment["cleanup_errors"] != []
        ):
            violations.append("complete scope contains failed operation evidence")
        for event in map(_object, _array(treatment["events"])):
            attempts = tuple(map(_object, _array(event["attempts"])))
            if (
                event["outcome"] not in ("accepted", "unchanged", "answered")
                or event["error"] is not None
                or event["cleanup_errors"] != []
                or any(attempt["outcome"] != "succeeded" for attempt in attempts)
            ):
                violations.append("complete scope contains failed event evidence")
            if event["outcome"] == "unchanged" and (
                event["path"] != "unchanged"
                or event["adopted"] is not False
                or event["accepted_before"] != event["accepted_after"]
                or tuple(attempt["stage"] for attempt in attempts)
                != ("delete.admission",)
            ):
                violations.append(
                    "repeated deletion performed work or changed storage evidence"
                )
    canonical = {
        (r.context_id, r.revision, r.query_id): r
        for r in rows
        if r.split == split and r.schedule in CANONICAL_SCHEDULES
    }
    for row in rows:
        if row.split != split or row.schedule in CANONICAL_SCHEDULES:
            continue
        reference = canonical.get((row.context_id, row.revision, row.query_id))
        if (
            reference is None
            or reference.score is None
            or row.score is None
            or row.score.output_status != "complete"
            or reference.score.raw_ids != row.score.raw_ids
        ):
            violations.append(
                "order or repeat greedy output differs from canonical output"
            )
    expected_final = {
        context.fixture.id: context.source.delete(
            context.source.base, frozenset({context.fixture.a, context.fixture.b})
        ).target.id
        for context in contexts
        if context.fixture.split == split
    }
    for result in split_schedules:
        if (
            result["schedule"] in ("union", "a-then-b", "b-then-a")
            and _object(result["treatment"])["final_revision"]
            != expected_final[_text(result["context_id"])]
        ):
            violations.append("union revision or validated cursor differs")
    return tuple(dict.fromkeys(violations))


def _publish_assay(budget: _ArtifactBudget, report: AssayReport) -> AssayReport:
    recorder = _AssayRecorder()

    def static_publication() -> None:
        budget.reserve.unlink(missing_ok=True)

    _, errors = recorder.run("publication", static_publication, cleanup=True)
    if errors:
        report = replace(
            report,
            status="failed",
            primary_error=report.primary_error or errors[0],
            cleanup_errors=(*report.cleanup_errors, *errors),
            publication_cost=recorder.attempts[0].cost,
        )
        raise AssayArtifactError(report, _study._StepFailed(errors[0], errors[1:]))
    cost = replace(
        recorder.attempts[0].cost,
        coverage="partial",
        reason="final report and index writes excluded from their own timing",
    )
    report = replace(report, publication_cost=cost)
    budget.write("report.json", _study._encode(report), final=True)
    files = []
    for path in sorted(budget.output.rglob("*")):
        if path.is_file():
            name = str(path.relative_to(budget.output))
            role = {
                "report.json": "assay-report",
                "manifest.json": "prepared-manifest",
                "execution.json": "shared-attestation",
                "calibration-decision.json": "calibration-decision",
                "evaluation-decision.json": "evaluation-decision",
            }.get(name, name)
            files.append(
                Artifact(
                    name,
                    path.stat().st_size,
                    Digest(hashlib.sha256(path.read_bytes()).hexdigest()),
                    role,
                )
            )
    budget.write(
        "index.json",
        _study._encode(
            {"schema_version": SCHEMA, "manifest": report.manifest, "files": files}
        ),
        final=True,
    )
    return report


def run_assay(*, manifest: Path, output: Path) -> AssayReport:
    """Own one model lifetime, publish calibration, then conditionally evaluate."""
    prepared, evidence = read_prepared_assay(manifest)
    _check_snapshot(prepared.snapshot, evidence)
    tokenizer = _load_tokenizer(evidence)
    for context in prepared.contexts:
        if (
            prepare_context(
                context.fixture,
                tokenizer,
                evidence.execution,
                task_version=prepared.task_version,
            )
            != context
        ):
            raise AssayAdmissionError(
                "live tokenization differs from prepared IDs or padding"
            )
    if prepared.simplified_from is not None:
        _check_simplification(prepared, prepared.simplified_from)
    prerequisite_bytes = (
        sum(artifact.bytes for artifact in evidence.artifacts)
        + evidence.path.stat().st_size
    )
    if (
        evidence.resources.retained_artifact_bytes
        < prerequisite_bytes
        + manifest.stat().st_size
        + _ArtifactBudget.reserve_bytes
        + 65536
    ):
        raise AssayAdmissionError(
            "artifact cap cannot retain the manifest and failure reserve"
        )
    budget = _ArtifactBudget(
        output.resolve(),
        evidence.resources.retained_artifact_bytes,
        prerequisite_bytes=prerequisite_bytes,
    )
    budget.write("manifest.json", manifest.read_bytes())
    schedules: list[ScheduleResult] = []
    questions: list[QuestionResult] = []
    startup, teardown, scoring = _AssayRecorder(), _AssayRecorder(), _AssayRecorder()
    weights: _study._Weights | None = None
    attestation: bytes | None = None
    primary: _study._Error | None = None
    cleanup: list[_study._Error] = []
    blocked: str | None = None
    decisions: dict[Split, GateDecision] = {}
    violations: list[str] = []
    attempted = completed = emitted = 0
    exact = True
    shared_weight_bytes: int | None = None
    calibration_hash: Digest | None = None
    observed_admission = evidence.admission
    device_observations: list[_DeviceObservation] = []
    device_window_started = False
    started = time.monotonic()

    def record_errors(errors: tuple[_study._Error, ...]) -> None:
        nonlocal primary
        if errors:
            if primary is None:
                primary = errors[0]
                cleanup.extend(errors[1:])
            else:
                cleanup.extend(errors)

    def boundary() -> None:
        if time.monotonic() - started > DEADLINE_SECONDS:
            raise _study._Failure("budget", "assay elapsed deadline exceeded")
        if attempted > evidence.resources.max_total_consumed_tokens:
            raise _study._Failure("budget", "assay aggregate token budget exceeded")
        if _study._host_hwm() > evidence.resources.host_peak_bytes:
            raise _study._Failure(
                "budget", "assay host process high-water mark exceeds limit"
            )

    startup.check_boundary = scoring.check_boundary = boundary

    def observe_resources(window: str) -> None:
        if not device_window_started:
            return
        observed = _observe_device(window)
        device_observations.append(observed)
        if (
            max(
                observed.allocated_bytes,
                observed.reserved_bytes,
                observed.peak_allocated_bytes,
                observed.peak_reserved_bytes,
            )
            > evidence.resources.device_peak_bytes
        ):
            raise _study._Failure(
                "budget", "shared CUDA allocation or peak exceeds the frozen ceiling"
            )

    startup.observe_resources = teardown.observe_resources = observe_resources

    ordered = tuple(
        (context, schedule)
        for split in ("calibration", "evaluation")
        for context in prepared.contexts
        if context.fixture.split == split
        for schedule in build_schedules(context)
    )
    try:

        def admit_live() -> None:
            nonlocal observed_admission, device_window_started
            boundary()
            observed_admission = _observe_admission()
            _check_live_admission(observed_admission, evidence)
            _start_device_window()
            device_window_started = True

        _, errors = startup.run("shared-startup.admission", admit_live)
        record_errors(errors)

        def load() -> None:
            nonlocal weights
            boundary()
            weights = _load_weights(prepared.snapshot)
            weights.synchronize()

        if primary is None:
            _, errors = startup.run("shared-startup.load", load)
            record_errors(errors)
        if not errors:
            assert weights is not None

            def attest() -> bytes:
                assert weights is not None
                data = _study._attest(weights, evidence.execution)
                try:
                    _validate_bound_provenance(
                        _object(_object(json.loads(data))["backend_provenance"]),
                        resolve_artifacts(evidence.path.parent, evidence.artifacts),
                        evidence.execution,
                    )
                except AssayAdmissionError as failure:
                    raise _study._Failure(
                        "incompatible",
                        "live conversion provenance differs from indexed evidence",
                    ) from failure
                return data

            attestation, errors = startup.run(
                "shared-startup.attest",
                attest,
                weights=weights,
            )
            record_errors(errors)
        if primary is None and attestation is not None:
            budget.write("execution.json", attestation)
        else:
            blocked = "blocked by shared startup failure"
        for split in ("calibration", "evaluation"):
            for context, schedule in ordered:
                if context.fixture.split != split:
                    continue
                child: _study.StudyReport | None = None
                child_index: Path | None = None
                if blocked is None:
                    try:
                        boundary()
                        assert weights is not None and attestation is not None
                        child_output = (
                            budget.output / "scopes" / f"{len(schedules):03d}"
                        )
                        plan = _schedule_plan(
                            context,
                            schedule,
                            evidence,
                            prepared,
                            child_output,
                            artifact_limit=budget.available_for_child(),
                            token_limit=evidence.resources.max_total_consumed_tokens
                            - attempted,
                        )
                        child = _study._run_study_with_weights(
                            source=context.source,
                            workload=schedule.workload,
                            plan=plan,
                            methods=(FullReplay(),),
                            weights=weights,
                            attestation=attestation,
                            check_boundary=boundary,
                        )
                        child_index = child.artifacts
                    except _study.StudyArtifactError as failure:
                        child = failure.report
                        record_errors(
                            (child.primary_error,) if child.primary_error else ()
                        )
                        record_errors(
                            _study._errors(failure.original, "child.publication")
                        )
                        blocked = "blocked by child publication failure"
                    except BaseException as failure:
                        record_errors(_study._errors(failure, "assay.schedule"))
                        blocked = "blocked by unsafe schedule failure"
                treatment = (
                    child.treatments[0]
                    if child is not None
                    else _study._skipped_treatment(
                        "full-replay-0000", schedule.workload, blocked or "unattempted"
                    )
                )
                schedules.append(
                    ScheduleResult(
                        context.fixture.id,
                        context.fixture.split,
                        schedule.name,
                        child_index,
                        calibration_hash
                        if split == "evaluation" and child is not None
                        else None,
                        treatment,
                    )
                )
                if child is not None:
                    if child.primary_error is not None:
                        record_errors((child.primary_error, *child.cleanup_errors))
                    memory = treatment.teardown_cost.memory
                    if memory is None:
                        exact = False
                        blocked = "blocked by unavailable treatment ledger"
                        known = _known_token_counts(
                            _object(json.loads(_study._encode(treatment)))
                        )
                        attempted += known[0]
                        completed += known[1]
                        emitted += known[2]
                    else:
                        attempted += memory.attempted_input_tokens
                        completed += memory.input_tokens
                        emitted += memory.emitted_tokens
                        exact = exact and memory.token_counts_exact
                        shared_weight_bytes = max(
                            shared_weight_bytes or 0, memory.shared_weight_bytes
                        )
                    errors = tuple(
                        error
                        for error in (
                            child.primary_error,
                            *child.cleanup_errors,
                            treatment.primary_error,
                            *treatment.cleanup_errors,
                        )
                        if error is not None
                    )
                    if (
                        _study._unsafe(errors)
                        or child.cleanup_errors
                        or treatment.cleanup_errors
                        or any(error.kind in ("budget", "artifact") for error in errors)
                    ):
                        blocked = (
                            "blocked by unsafe operation, resource or cleanup failure"
                        )
                scored, errors = scoring.run(
                    "scoring-after-scope-close",
                    partial(
                        _score_schedule,
                        context,
                        schedule,
                        treatment,
                        tokenizer,
                        evidence.execution.eos_id,
                    ),
                )
                record_errors(errors)
                if scored is None:
                    scored = _unscored_schedule(context, schedule, treatment)
                    blocked = "blocked by evaluator failure"
                questions.extend(scored)
                if any(
                    row.score is not None
                    and row.score.unscorable_reason
                    == "evaluator failed; aggregate invalid"
                    for row in scored
                ):
                    blocked = "blocked by evaluator failure"
                if child is not None:
                    try:
                        boundary()
                    except BaseException as failure:
                        record_errors(_study._errors(failure, "assay.boundary"))
                        blocked = "blocked by resource boundary failure"
            if split == "evaluation" and calibration_hash is None:
                continue
            integrity = _integrity_checks(
                prepared.contexts,
                tuple(schedules),
                tuple(questions),
                split,
            )
            violations.extend(integrity)
            decision = decide_gate(
                prepared.contexts,
                tuple(questions),
                split=split,
                manifest=prepared.manifest,
                integrity_violations=integrity,
            )
            decisions[split] = decision
            payload = _study._encode(
                {
                    "decision": decision,
                    "evidence_sha256": evidence.digest,
                    "thresholds": _POLICIES["gate"],
                }
            )
            budget.write(f"{split}-decision.json", payload)
            if split == "calibration":
                if decision.decision == "continue" and primary is None:
                    calibration_hash = Digest(hashlib.sha256(payload).hexdigest())
                else:
                    blocked = blocked or "calibration stopped; evaluation unopened"
    except BaseException as failure:
        record_errors(_study._errors(failure, "assay"))
        blocked = "blocked by assay failure"
    finally:
        if weights is not None:
            _, errors = teardown.run(
                "shared-teardown", weights.close, weights=weights, cleanup=True
            )
            record_errors(errors)
    for context, schedule in ordered[len(schedules) :]:
        treatment = _study._skipped_treatment(
            "full-replay-0000", schedule.workload, blocked or "unattempted"
        )
        schedules.append(
            ScheduleResult(
                context.fixture.id,
                context.fixture.split,
                schedule.name,
                None,
                None,
                treatment,
            )
        )
        questions.extend(
            _score_schedule(
                context, schedule, treatment, tokenizer, evidence.execution.eos_id
            )
        )
    status = (
        _gate_status(decisions.get("calibration"), decisions.get("evaluation"))
        if primary is None and not cleanup
        else "failed"
    )
    score_cost = _study._unmeasured("scoring", "no scoring windows")
    if scoring.attempts:
        costs = tuple(attempt.cost for attempt in scoring.attempts)
        score_cost = replace(
            costs[0],
            window="scoring-after-closed-scopes",
            wall_ns=sum(cost.wall_ns for cost in costs if cost.wall_ns is not None)
            if all(cost.wall_ns is not None for cost in costs)
            else None,
            cpu_ns=sum(cost.cpu_ns for cost in costs if cost.cpu_ns is not None)
            if all(cost.cpu_ns is not None for cost in costs)
            else None,
            coverage="complete"
            if all(cost.coverage == "complete" for cost in costs)
            else "partial",
        )
    report = AssayReport(
        prepared.manifest,
        budget.output / "index.json",
        status,
        tuple(schedules),
        tuple(questions),
        question_counts(tuple(questions)),
        decisions.get("calibration"),
        decisions.get("evaluation"),
        tuple(dict.fromkeys(violations)),
        tuple(startup.attempts),
        tuple(teardown.attempts),
        score_cost,
        _study._unmeasured("publication", "not yet published"),
        primary,
        tuple(cleanup),
        attempted,
        completed,
        emitted,
        exact,
        shared_weight_bytes,
        observed_admission,
        None
        if exact
        else "failed treatment ledger unavailable; aggregate counts retain observed lower bounds",
        tuple(device_observations),
    )
    try:
        return _publish_assay(budget, report)
    except AssayArtifactError:
        raise
    except BaseException as failure:
        errors = _study._errors(failure, "assay.publication")
        report = replace(
            report,
            status="failed",
            primary_error=primary or errors[0],
            cleanup_errors=(*cleanup, *errors),
        )
        raise AssayArtifactError(report, failure) from failure


def _unscored_schedule(
    context: PreparedContext, schedule: Schedule, treatment: _study._TreatmentResult
) -> tuple[QuestionResult, ...]:
    references = {(r.revision, r.query_id): r for r in context.references}
    rows: list[QuestionResult] = []
    for event, result in zip(schedule.workload.events, treatment.events, strict=True):
        if isinstance(event, Ask):
            answer = result.answer
            score = (
                TaskScore(
                    answer.tokens,
                    None,
                    None,
                    references[event.revision.id, event.query.id].interpreter_answer,
                    answer.score,
                    None,
                    answer.output_status,
                    False,
                    answer.stop_reason,
                    policy_digest("decoder"),
                    "evaluator failed; aggregate invalid",
                )
                if answer
                else None
            )
            rows.append(
                QuestionResult(
                    context.fixture.id,
                    context.fixture.group,
                    context.fixture.split,
                    schedule.name,
                    result.index,
                    event.revision.id,
                    event.query.id,
                    result.outcome,
                    score,
                    result.skip_reason,
                )
            )
    return tuple(rows)


def _boolean(value: object) -> bool:
    if type(value) is not bool:
        raise AssayAdmissionError("expected a boolean")
    return value


def _nullable_text(value: object) -> str | None:
    if value is not None and not isinstance(value, str):
        raise AssayAdmissionError("expected a string or null")
    return value


def _known_token_counts(treatment: dict[str, object]) -> tuple[int, int, int]:
    _validate_memory_snapshots(treatment)
    costs = [
        _object(treatment[name])
        for name in ("workload_cost", "teardown_cost", "workload_plus_teardown")
    ]
    attempts = [
        *_array(treatment["setup_attempts"]),
        *_array(treatment["teardown_attempts"]),
    ]
    for event in map(_object, _array(treatment["events"])):
        attempts.extend(_array(event["attempts"]))
    costs.extend(_object(_object(attempt)["cost"]) for attempt in attempts)
    ledgers = tuple(
        _object(cost["memory"]) for cost in costs if cost["memory"] is not None
    )
    totals = [
        max((_int(ledger[name]) for ledger in ledgers), default=0)
        for name in ("attempted_input_tokens", "input_tokens", "emitted_tokens")
    ]
    return totals[0], totals[1], totals[2]


def _decode_question(value: object) -> QuestionResult:
    item = _object(value)
    if item["split"] not in ("calibration", "evaluation"):
        raise AssayAdmissionError("invalid question split")
    score: TaskScore | None = None
    if item["score"] is not None:
        raw = _object(item["score"])
        if raw["output_status"] not in ("complete", "partial", "unavailable"):
            raise AssayAdmissionError("invalid model output status")
        score = TaskScore(
            _ids(raw["raw_ids"]) if raw["raw_ids"] is not None else None,
            _nullable_text(raw["raw_decoded"]),
            _nullable_text(raw["normalized"]),
            _text(raw["target"]),
            _boolean(raw["reference_token_match"])
            if raw["reference_token_match"] is not None
            else None,
            _boolean(raw["task_correct"]) if raw["task_correct"] is not None else None,
            raw["output_status"],
            _boolean(raw["operational_success"]),
            _text(raw["stop_reason"]),
            Digest(_text(raw["decoder_policy"])),
            _nullable_text(raw["unscorable_reason"]),
        )
    return QuestionResult(
        _text(item["context_id"]),
        _text(item["group"]),
        item["split"],
        _text(item["schedule"]),
        _int(item["event_index"]),
        RevisionId(_text(item["revision"])),
        _text(item["query_id"]),
        _text(item["outcome"]),
        score,
        _nullable_text(item["skip_reason"]),
    )


def inspect_manifest(path: Path) -> dict[str, object]:
    prepared, evidence = read_prepared_assay(path)
    return {
        "schema_version": SCHEMA,
        "manifest": prepared.manifest,
        "contexts": len(prepared.contexts),
        "calibration": 8,
        "evaluation": 24,
        "scopes": 224,
        "questions": 640,
        "deletions": 288,
        "artifact_roles": len(evidence.artifacts),
        "task_version": prepared.task_version,
        "verified": "hashes, sealed IDs, schedules, limits and interpreter coverage; no model operations",
    }


def inspect_report(path: Path) -> dict[str, object]:
    """Check retained bytes and decision arithmetic without importing the model."""
    root = path.parent.resolve()
    try:
        index = _object(_read_json(path))
        if index["schema_version"] != SCHEMA:
            raise AssayAdmissionError("unsupported assay report schema")
        entries = tuple(_artifact(value) for value in _array(index["files"]))
        if sum(entry.bytes for entry in entries) + path.stat().st_size > ARTIFACT_CAP:
            raise AssayAdmissionError("retained attempt exceeds the artifact cap")
        files = _report_files(root, entries)
        prepared, evidence = read_prepared_assay(files["prepared-manifest"])
        if (
            sum(entry.bytes for entry in entries)
            + path.stat().st_size
            + evidence.path.stat().st_size
            + sum(artifact.bytes for artifact in evidence.artifacts)
            > evidence.resources.retained_artifact_bytes
        ):
            raise AssayAdmissionError(
                "retained attempt and prerequisite bytes exceed the artifact cap"
            )
        report = _object(_read_json(files["assay-report"]))
        if report["status"] not in ("passed", "negative", "failed"):
            raise AssayAdmissionError("unsupported assay report status")
        if (
            report["manifest"] != prepared.manifest
            or index["manifest"] != prepared.manifest
        ):
            raise AssayAdmissionError("report is bound to a different manifest")
        rows = tuple(_decode_question(value) for value in _array(report["questions"]))
        if len(rows) != 640 or _study._encode(question_counts(rows)) != _study._encode(
            report["counts"]
        ):
            raise AssayAdmissionError("question counts or denominators differ")
        indexed_rows = {
            (row.context_id, row.schedule, row.event_index): row for row in rows
        }
        if len(indexed_rows) != len(rows):
            raise AssayAdmissionError("duplicate scheduled question rows")
        references = {
            (context.fixture.id, ref.revision, ref.query_id): ref
            for context in prepared.contexts
            for ref in context.references
        }
        for row in rows:
            reference = references[(row.context_id, row.revision, row.query_id)]
            score = row.score
            if score is None:
                continue
            if (
                score.target != reference.interpreter_answer
                or score.decoder_policy != policy_digest("decoder")
            ):
                raise AssayAdmissionError(
                    "score differs from the frozen target or decoder"
                )
            if (
                score.raw_decoded is not None
                and score.normalized != score.raw_decoded.strip(" \t\r\n\v\f")
            ):
                raise AssayAdmissionError("ASCII score normalization changed")
            if score.task_correct is not None and (
                score.output_status != "complete"
                or score.normalized is None
                or score.task_correct
                != (score.normalized == reference.interpreter_answer)
            ):
                raise AssayAdmissionError("task score arithmetic differs")
            if score.raw_ids is not None and score.output_status == "complete":
                actual = (
                    score.raw_ids[:-1]
                    if score.raw_ids and score.raw_ids[-1] == evidence.execution.eos_id
                    else score.raw_ids
                )
                if score.reference_token_match != (actual == reference.tokens):
                    raise AssayAdmissionError(
                        "reference token score arithmetic differs"
                    )
        raw_schedules = tuple(map(_object, _array(report["schedules"])))
        expected = tuple(
            (context, schedule)
            for split in ("calibration", "evaluation")
            for context in prepared.contexts
            if context.fixture.split == split
            for schedule in build_schedules(context)
        )
        if len(raw_schedules) != 224:
            raise AssayAdmissionError("missing scheduled scopes")
        events = 0
        attempted = completed = emitted = 0
        counts_exact = True
        unindexed_child_uncertain = False
        child_publication_failed = report["status"] == "failed" and any(
            _object(error)["stage"] == "child.publication"
            for error in [report["primary_error"], *_array(report["cleanup_errors"])]
            if error is not None
        )
        opened_evaluation = False
        attestation_hash = (
            hashlib.sha256(files["shared-attestation"].read_bytes()).hexdigest()
            if "shared-attestation" in files
            else None
        )
        if attestation_hash is not None:
            attestation = _object(_read_json(files["shared-attestation"]))
            _validate_bound_provenance(
                _object(attestation["backend_provenance"]),
                resolve_artifacts(evidence.path.parent, evidence.artifacts),
                evidence.execution,
            )
            if (
                attestation["environment_digest"]
                != evidence.execution.resolved_environment
                or attestation["numerical_policy_digest"]
                != evidence.execution.numerical_policy
            ):
                raise AssayAdmissionError(
                    "shared attestation differs from execution pins"
                )
        require_graph = (
            attestation_hash is not None
            and _object(attestation["backend_provenance"]).get("execution_policy")
            == _GRAPH_POLICY
        )
        _validate_memory_snapshots(report, require_graph=require_graph)
        for result, (context, schedule) in zip(raw_schedules, expected, strict=True):
            if (result["context_id"], result["split"], result["schedule"]) != (
                context.fixture.id,
                context.fixture.split,
                schedule.name,
            ):
                raise AssayAdmissionError(
                    "scope ordering differs from frozen schedules"
                )
            treatment = _object(result["treatment"])
            raw_events = tuple(map(_object, _array(treatment["events"])))
            if len(raw_events) != len(schedule.workload.events):
                raise AssayAdmissionError("missing event rows")
            events += len(raw_events)
            memory = _object(treatment["teardown_cost"])["memory"]
            if memory is None:
                known = _known_token_counts(treatment)
                attempted += known[0]
                completed += known[1]
                emitted += known[2]
                if (
                    treatment["status"] != "skipped"
                    or result["child_index"] is not None
                ):
                    counts_exact = False
                elif child_publication_failed:
                    # A failed publication can leave an actual child without an index.
                    # Its conservative inexact result cannot be reconstructed uniquely.
                    unindexed_child_uncertain = True
            if memory is not None:
                ledger = _object(memory)
                attempted += _int(ledger["attempted_input_tokens"])
                completed += _int(ledger["input_tokens"])
                emitted += _int(ledger["emitted_tokens"])
                counts_exact = counts_exact and _boolean(ledger["token_counts_exact"])
                if treatment["teardown_complete"] and _live_allocations(ledger):
                    raise AssayAdmissionError(
                        "completed scope retains owned allocations"
                    )
            if result["child_index"] is not None:
                child_index = Path(_text(result["child_index"]))
                if ".." in child_index.parts:
                    raise AssayAdmissionError("child evidence is not indexed")
                if not child_index.is_absolute():
                    child_index = Path.cwd() / child_index
                if not child_index.is_relative_to(root) or str(
                    child_index.relative_to(root)
                ) not in {entry.path for entry in entries}:
                    raise AssayAdmissionError("child evidence is not indexed")
                try:
                    child_artifacts = read_study_artifacts(
                        child_index,
                        stored_limit=min(
                            ARTIFACT_CAP, evidence.resources.retained_artifact_bytes
                        ),
                        decoded_limit=STUDY_DECODED_LIMIT,
                    )
                except (ValueError, ArtifactStoreError) as error:
                    raise AssayAdmissionError(
                        "invalid child study artifacts"
                    ) from error
                outer_files = {entry.path: entry for entry in entries}
                for identity in child_artifacts.files:
                    physical_path = Path(identity.path)
                    if not physical_path.is_relative_to(root):
                        raise AssayAdmissionError("child evidence is not indexed")
                    outer = outer_files.get(str(physical_path.relative_to(root)))
                    if (
                        outer is None
                        or outer.bytes != identity.stored.bytes
                        or outer.sha256 != identity.stored.sha256
                    ):
                        raise AssayAdmissionError(
                            "child physical identity is not indexed"
                        )
                try:
                    child = _object(json.loads(child_artifacts.report))
                    child_execution = (
                        _object(json.loads(child_artifacts.execution))
                        if child_artifacts.execution is not None
                        else {}
                    )
                except (ValueError, UnicodeError) as error:
                    raise AssayAdmissionError(
                        "invalid child study artifacts"
                    ) from error
                _validate_memory_snapshots(child, require_graph=require_graph)
                if (
                    child["startup_attempts"] != []
                    or child["shared_teardown_attempts"] != []
                    or _study._encode(_array(child["treatments"])[0])
                    != _study._encode(treatment)
                ):
                    raise AssayAdmissionError(
                        "child lifetime or treatment evidence differs"
                    )
                if (
                    child_execution.get("parent_execution_evidence_sha256")
                    != attestation_hash
                ):
                    raise AssayAdmissionError(
                        "child execution does not reference shared attestation"
                    )
                if context.fixture.split == "evaluation":
                    opened_evaluation = True
                    if (
                        "calibration-decision" not in files
                        or result["calibration_decision"]
                        != hashlib.sha256(
                            files["calibration-decision"].read_bytes()
                        ).hexdigest()
                    ):
                        raise AssayAdmissionError(
                            "evaluation opened without its calibration decision"
                        )
            for event_index, (raw, event) in enumerate(
                zip(raw_events, schedule.workload.events, strict=True)
            ):
                target = (
                    event.request.target.id
                    if isinstance(event, Delete)
                    else event.revision.id
                )
                prior = event.request.prior.id if isinstance(event, Delete) else target
                if (
                    raw["index"] != event_index
                    or raw["kind"] != ("delete" if isinstance(event, Delete) else "ask")
                    or raw["requested_target"] != target
                    or raw["requested_prior"] != prior
                ):
                    raise AssayAdmissionError(
                        "event revision differs from the sealed schedule"
                    )
                if raw["outcome"] in ("accepted", "unchanged", "answered"):
                    if (
                        raw["accepted_before"] != prior
                        or raw["accepted_after"] != target
                    ):
                        raise AssayAdmissionError("accepted event revisions differ")
                    if isinstance(event, Delete) and (
                        raw["outcome"]
                        != (
                            "unchanged"
                            if event.request.prior == event.request.target
                            else "accepted"
                        )
                        or raw["adopted"]
                        is (event.request.prior == event.request.target)
                    ):
                        raise AssayAdmissionError(
                            "deletion adoption differs from schedule"
                        )
                if isinstance(event, Ask):
                    row = indexed_rows[context.fixture.id, schedule.name, event_index]
                    if row.outcome != raw["outcome"]:
                        raise AssayAdmissionError(
                            "question outcome differs from child row"
                        )
                    answer = raw["answer"]
                    if answer is None:
                        if row.score is not None:
                            raise AssayAdmissionError(
                                "question score has no child answer"
                            )
                    else:
                        answer = _object(answer)
                        score = row.score
                        if score is None or (
                            _study._encode(score.raw_ids)
                            != _study._encode(answer["tokens"])
                            or score.output_status != answer["output_status"]
                            or score.stop_reason != answer["stop_reason"]
                            or score.operational_success
                            != (
                                raw["outcome"] == "answered"
                                and treatment["status"] == "complete"
                                and treatment["teardown_complete"] is True
                            )
                        ):
                            raise AssayAdmissionError(
                                "question evidence differs from child answer"
                            )
        exact = _boolean(report["token_counts_exact"])
        if (
            (exact != counts_exact and not (not exact and unindexed_child_uncertain))
            or completed > attempted
            or (exact and completed != attempted)
        ):
            raise AssayAdmissionError("aggregate token accounting is inconsistent")
        if events != 928 or (attempted, completed, emitted) != (
            _int(report["attempted_input_tokens"]),
            _int(report["completed_input_tokens"]),
            _int(report["emitted_tokens"]),
        ):
            raise AssayAdmissionError("event or aggregate token counts differ")
        integrity_all: list[str] = []
        decisions: dict[Split, GateDecision] = {}
        for split in ("calibration", "evaluation"):
            raw_decision = report[split]
            if raw_decision is None:
                if (
                    split == "evaluation"
                    and opened_evaluation
                    and report["status"] != "failed"
                ):
                    raise AssayAdmissionError("evaluation decision is missing")
                continue
            integrity = _retained_integrity_checks(
                prepared.contexts, raw_schedules, rows, split
            )
            integrity_all.extend(integrity)
            decision = decide_gate(
                prepared.contexts,
                rows,
                split=split,
                manifest=prepared.manifest,
                integrity_violations=integrity,
            )
            # Integrity failures can also occur in row validation. Preserve their order once.
            decision = replace(
                decision, violations=tuple(dict.fromkeys(decision.violations))
            )
            decisions[split] = decision
            stored = _object(_read_json(files[f"{split}-decision"]))
            if (
                _study._encode(decision) != _study._encode(raw_decision)
                or _study._encode(stored["decision"]) != _study._encode(raw_decision)
                or stored["evidence_sha256"] != evidence.digest
                or _study._encode(stored["thresholds"])
                != _study._encode(_POLICIES["gate"])
            ):
                raise AssayAdmissionError(
                    "gate decision arithmetic or evidence differs"
                )
        if _study._encode(tuple(dict.fromkeys(integrity_all))) != _study._encode(
            report["integrity_violations"]
        ):
            raise AssayAdmissionError("stored integrity differs from retained rows")
        calibration = report["calibration"]
        if opened_evaluation and (
            calibration is None or _object(calibration)["decision"] != "continue"
        ):
            raise AssayAdmissionError("evaluation ran after a stopped calibration")
        if report["status"] != "failed" and report["status"] != _gate_status(
            decisions.get("calibration"), decisions.get("evaluation")
        ):
            raise AssayAdmissionError(
                "report status differs from recomputed gate decisions"
            )
        if report["status"] in ("passed", "negative"):
            device = tuple(map(_object, _array(report["shared_device_observations"])))
            if not {
                "shared-startup.load",
                "shared-startup.attest",
                "shared-teardown",
            } <= {observation["window"] for observation in device} or any(
                _int(observation[name]) > evidence.resources.device_peak_bytes
                for observation in device
                for name in (
                    "allocated_bytes",
                    "reserved_bytes",
                    "peak_allocated_bytes",
                    "peak_reserved_bytes",
                )
            ):
                raise AssayAdmissionError(
                    "shared CUDA windows are incomplete or exceed the ceiling"
                )
            if (
                report["primary_error"] is not None
                or report["cleanup_errors"] != []
                or len(_array(report["shared_teardown"])) != 1
                or any(
                    _object(value)["outcome"] != "succeeded"
                    for value in _array(report["shared_teardown"])
                )
            ):
                raise AssayAdmissionError(
                    "successful or negative report has operational failures"
                )
        if report["status"] == "passed" and (
            not opened_evaluation
            or _object(report["evaluation"])["decision"] != "continue"
        ):
            raise AssayAdmissionError("passed report lacks a passed evaluation")
    except (KeyError, IndexError, TypeError) as error:
        raise AssayAdmissionError("assay report is incomplete") from error
    return {
        "schema_version": SCHEMA,
        "status": report["status"],
        "manifest": prepared.manifest,
        "scopes": 224,
        "events": events,
        "questions": len(rows),
        "counts": report["counts"],
        "calibration": report["calibration"],
        "evaluation": report["evaluation"],
        "verified": "artifact hashes, rows, counts and decision arithmetic; device correctness is not established by inspection",
    }


def _check_simplification(prepared: PreparedAssay, prior_report: Path) -> None:
    inspect_report(prior_report)
    prior = _object(_read_json(prior_report.parent / "report.json"))
    original, _ = read_prepared_assay(prior_report.parent / "manifest.json")
    calibration = (
        _object(prior["calibration"]) if prior["calibration"] is not None else None
    )
    if (
        prepared.task_version != 2
        or original.task_version != 1
        or prior["status"] != "negative"
        or calibration is None
        or calibration["decision"] != "stop"
        or not _quality_only(
            tuple(_text(value) for value in _array(calibration["violations"]))
        )
        or prior["evaluation"] is not None
        or any(
            result["split"] == "evaluation"
            and _object(result["treatment"])["status"] != "skipped"
            for result in map(_object, _array(prior["schedules"]))
        )
    ):
        raise AssayAdmissionError(
            "simplification requires a quality-only negative first calibration with evaluation unopened"
        )
    if (
        prepared.seed != original.seed
        or prepared.evidence_digest != original.evidence_digest
        or tuple(context.fixture for context in prepared.contexts)
        != tuple(context.fixture for context in original.contexts)
    ):
        raise AssayAdmissionError(
            "simplification changed semantic records, splits or execution"
        )
