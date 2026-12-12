"""Deterministic frozen-model fixtures and decoded task scores.

Preparation uses a local tokenizer. Importing this module needs no model runtime.
Replay consumes sealed IDs; the record interpreter reads structured fields only.
"""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, Protocol

from . import study as _study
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
        and r.score.operational_success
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
