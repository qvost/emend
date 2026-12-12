"""CPU fixture and control-flow checks, with no model-quality evidence."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import pytest

from emend import assay as a
from emend import study as s
from emend.context import Ask, Delete, Digest, RecordId, TokenizationPin


class ToyTokenizer:
    def encode(self, text: str) -> tuple[int, ...]:
        return tuple(ord(char) + 3 for char in text)

    def decode(self, tokens: tuple[int, ...]) -> str:
        return "".join(
            chr(token - 3) if token >= 3 else f"<special{token}>" for token in tokens
        )


def execution_pin() -> s.ExecutionPin:
    return s.ExecutionPin(
        s._MODEL,
        s._WEIGHTS,
        s._SOURCE,
        Digest("c" * 64),
        TokenizationPin(
            Digest("a" * 64),
            s._digest(a.TOKENIZER_OPTIONS),
            "piecewise-record-blocks-v1",
            1,
        ),
        s._digest(s._environment()),
        s._digest("scalar-test-only"),
        2,
        512,
    )


@pytest.fixture(scope="module")
def contexts() -> tuple[a.PreparedContext, ...]:
    return tuple(
        a.prepare_context(fixture, ToyTokenizer(), execution_pin())
        for fixture in a.generate_fixtures(17)
    )


def perfect_rows(
    contexts: tuple[a.PreparedContext, ...],
) -> tuple[a.QuestionResult, ...]:
    rows = []
    for context in contexts:
        refs = {(r.revision, r.query_id): r for r in context.references}
        for schedule in a.build_schedules(context):
            for i, event in enumerate(schedule.workload.events):
                if isinstance(event, Ask):
                    reference = refs[event.revision.id, event.query.id]
                    score = a.score_answer(
                        raw_ids=reference.tokens + (2,),
                        reference=reference,
                        tokenizer=ToyTokenizer(),
                        eos_id=2,
                    )
                    rows.append(
                        a.QuestionResult(
                            context.fixture.id,
                            context.fixture.group,
                            context.fixture.split,
                            schedule.name,
                            i,
                            event.revision.id,
                            event.query.id,
                            "answered",
                            score,
                        )
                    )
    return tuple(rows)


def test_interpreter_literal_example_and_restatement() -> None:
    pairs = (
        ("dax", "amber"),
        ("mip", "ivory"),
        ("dax", "cobalt"),
        ("por", "silver"),
        ("dax", "jade"),
        ("kip", "coral"),
        ("mip", "violet"),
        ("tez", "bronze"),
    )
    records = tuple(
        a.Record(RecordId(f"r{i}"), key, value) for i, (key, value) in enumerate(pairs)
    )
    fixture = a.Fixture(
        "literal",
        a.GROUPS[0],
        0,
        "calibration",
        records,
        RecordId("r2"),
        RecordId("r4"),
        ("dax", "mip"),
    )
    for ids, expected in (
        ((), "jade"),
        (("r2",), "jade"),
        (("r4",), "cobalt"),
        (("r2", "r4"), "amber"),
    ):
        deleted = frozenset(RecordId(value) for value in ids)
        assert a.interpret(fixture, deleted, "dax") == expected
        assert a.interpret(fixture, deleted, "mip") == "violet"
    restated = replace(
        fixture, records=records + (a.Record(RecordId("r8"), "dax", "jade"),)
    )
    assert a.interpret(restated, frozenset({fixture.a, fixture.b}), "dax") == "jade"
    with pytest.raises(a.AssayAdmissionError, match="unknown"):
        a.interpret(fixture, frozenset({RecordId("unknown")}), "dax")


def test_fixture_generation_and_split_isolation(
    contexts: tuple[a.PreparedContext, ...],
) -> None:
    fixtures = tuple(c.fixture for c in contexts)
    assert fixtures == a.generate_fixtures(17)
    assert fixtures != a.generate_fixtures(18)
    assert sum(f.split == "calibration" for f in fixtures) == 8
    for group in a.GROUPS:
        grouped = [f for f in fixtures if f.group == group]
        assert [len(f.records) for f in grouped] == list(a.RECORD_COUNTS)
        assert sum(f.split == "calibration" for f in grouped) == 2
    damaged = replace(
        fixtures[2],
        records=(replace(fixtures[2].records[0], value=fixtures[0].records[0].value),)
        + fixtures[2].records[1:],
    )
    with pytest.raises(a.AssayAdmissionError, match="cross splits"):
        a.validate_fixtures(fixtures[:2] + (damaged,) + fixtures[3:])
    with pytest.raises(a.AssayAdmissionError, match="question definitions"):
        a.validate_fixtures(
            (replace(fixtures[0], query_keys=(fixtures[0].query_keys[0],) * 2),)
            + fixtures[1:]
        )


def test_fixture_topology_answers(contexts: tuple[a.PreparedContext, ...]) -> None:
    for context in contexts:
        f = context.fixture
        writes = [r for r in f.records if r.key == f.query_keys[0]]
        if f.group == "retained-restatements":
            assert writes[-1].value == writes[-2].value
            assert (
                a.interpret(f, frozenset({f.a, f.b}), f.query_keys[0])
                == writes[-1].value
            )
        else:
            assert (
                a.interpret(f, frozenset({f.a, f.b}), f.query_keys[0])
                == writes[0].value
            )
        if f.group == "delayed-repeated-keys":
            positions = {r.id: i for i, r in enumerate(f.records)}
            assert positions[f.b] - positions[f.a] >= 4
            assert positions[f.b] < len(f.records) - 1


def test_schedule_counts_and_actual_prior(
    contexts: tuple[a.PreparedContext, ...],
) -> None:
    questions = deletions = noops = 0
    for context in contexts:
        schedules = a.build_schedules(context)
        assert tuple(schedule.name for schedule in schedules) == a.SCHEDULES
        assert len(context.references) == 8
        for schedule in schedules:
            revision = context.source.base
            for event in schedule.workload.events:
                if isinstance(event, Delete):
                    deletions += 1
                    target = context.source.validate_request(
                        event.request, expected_prior=revision
                    )
                    noops += target is revision
                    revision = target
                else:
                    questions += 1
                    assert event.revision == revision
    assert (len(contexts) * 7, questions, deletions, noops) == (224, 640, 288, 32)
    assert (
        sum(
            schedule.required_tokens
            for c in contexts
            for schedule in a.build_schedules(c)
        )
        <= 1_024_000
    )


def test_token_blocks_own_delimiters_and_survive_without_reencoding(
    contexts: tuple[a.PreparedContext, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    for context in contexts:
        source = context.source
        assert 512 <= source.base.retained_tokens <= 1792
        assert source.retained_tokens(source.base).count(1) == 1
        offset = len(source._prefix)
        for block in context.blocks:
            assert block.text.endswith("\n")
            assert ToyTokenizer().encode(block.text) == block.tokens
            assert (block.start, block.stop) == (offset, offset + len(block.tokens))
            offset = block.stop
        expected = source._prefix + tuple(
            t
            for block in context.blocks
            if block.record.id != context.fixture.a
            for t in block.tokens
        )
        monkeypatch.setattr(
            ToyTokenizer,
            "encode",
            lambda *args: pytest.fail("re-encoding after sealing"),
        )
        assert (
            source.retained_tokens(
                source.delete(source.base, frozenset({context.fixture.a})).target
            )
            == expected
        )
        assert (
            source.retained_tokens(
                source.delete(
                    source.base, frozenset(r.id for r in context.fixture.records)
                ).target
            )
            == source._prefix
        )
        monkeypatch.undo()


def test_token_simplification_keeps_semantics(
    contexts: tuple[a.PreparedContext, ...],
) -> None:
    context = contexts[0]
    simpler = a.prepare_context(
        context.fixture, ToyTokenizer(), execution_pin(), task_version=2
    )
    assert simpler.fixture == context.fixture
    assert simpler.source.id != context.source.id
    assert ": " not in simpler.blocks[0].text
    assert simpler.query_texts[0] == f"\nLatest {context.fixture.query_keys[0]} = "
    assert [r.interpreter_answer for r in simpler.references] == [
        r.interpreter_answer for r in context.references
    ]
    with pytest.raises(a.AssayAdmissionError, match="options"):
        a.prepare_context(
            context.fixture,
            ToyTokenizer(),
            replace(
                execution_pin(),
                tokenization=replace(
                    execution_pin().tokenization, options=Digest("b" * 64)
                ),
            ),
        )
    with pytest.raises(a.AssayAdmissionError, match="one simplification"):
        a.prepare_context(
            context.fixture, ToyTokenizer(), execution_pin(), task_version=3
        )


@pytest.mark.parametrize(
    "text,correct",
    [
        ("amber", True),
        (" \t\r\namber\v\f", True),
        ("Amber", False),
        ("amber.", False),
        ("The value is amber", False),
        ("\u00a0amber", False),
        ("\u200bamber", False),
    ],
)
def test_score_ascii_exact(text: str, correct: bool) -> None:
    tok = ToyTokenizer()
    reference = s.ReferenceAnswer(
        s.RevisionId("a" * 64), "q", tok.encode("amber"), "amber"
    )
    score = a.score_answer(
        raw_ids=tok.encode(text) + (2,), reference=reference, tokenizer=tok, eos_id=2
    )
    assert score.task_correct is correct
    assert score.raw_decoded == text
    assert score.raw_ids == tok.encode(text) + (2,)


def test_score_token_alias_partial_failure_and_special_tokens() -> None:
    class AliasTokenizer(ToyTokenizer):
        def decode(self, tokens: tuple[int, ...]) -> str:
            return " amber " if tokens == (400,) else super().decode(tokens)

    tok = AliasTokenizer()
    ref = s.ReferenceAnswer(s.RevisionId("a" * 64), "q", tok.encode("amber"), "amber")
    alias = a.score_answer(raw_ids=(400, 2), reference=ref, tokenizer=tok, eos_id=2)
    assert alias.task_correct and alias.reference_token_match is False
    failed = a.score_answer(
        raw_ids=ref.tokens + (2,),
        reference=ref,
        tokenizer=tok,
        eos_id=2,
        operational_success=False,
    )
    assert failed.task_correct is True and not failed.operational_success
    partial = a.score_answer(
        raw_ids=ref.tokens,
        reference=ref,
        tokenizer=tok,
        eos_id=2,
        output_status="partial",
    )
    assert partial.raw_decoded == "amber" and partial.task_correct is None
    for ids in (ref.tokens + (2, 2), (1,) + ref.tokens + (2,)):
        assert (
            a.score_answer(
                raw_ids=ids, reference=ref, tokenizer=tok, eos_id=2
            ).task_correct
            is False
        )


def test_score_decoder_failure_is_unscorable() -> None:
    class BrokenTokenizer(ToyTokenizer):
        def decode(self, tokens: tuple[int, ...]) -> str:
            raise ValueError("do not persist this message")

    ref = s.ReferenceAnswer(s.RevisionId("a" * 64), "q", (100,), "amber")
    score = a.score_answer(
        raw_ids=(100, 2), reference=ref, tokenizer=BrokenTokenizer(), eos_id=2
    )
    assert score.task_correct is None
    assert score.unscorable_reason == "evaluator failed; aggregate invalid"


def test_artifact_pin_resolution_and_changed_bytes(tmp_path: Path) -> None:
    path = tmp_path / "data.json"
    path.write_bytes(s._encode(a.TOKENIZER_OPTIONS))
    entry = a.Artifact(
        "data.json",
        path.stat().st_size,
        Digest(hashlib.sha256(path.read_bytes()).hexdigest()),
        "tokenizer-options",
    )
    assert entry.sha256 == s._digest(a.TOKENIZER_OPTIONS)
    assert a.resolve_artifacts(tmp_path, (entry,), require_roles=False) == {
        "tokenizer-options": path
    }
    path.write_bytes(path.read_bytes().replace(b"false", b"true "))
    with pytest.raises(a.AssayAdmissionError, match="differ"):
        a.resolve_artifacts(tmp_path, (entry,), require_roles=False)
    with pytest.raises(a.AssayAdmissionError, match="paths"):
        a.resolve_artifacts(
            tmp_path, (replace(entry, path="../data.json"),), require_roles=False
        )
    with pytest.raises(a.AssayAdmissionError, match="unresolved"):
        a.resolve_artifacts(tmp_path, ())


def test_calibration_gate_unique_pairs_and_thresholds(
    contexts: tuple[a.PreparedContext, ...],
) -> None:
    rows = perfect_rows(contexts)

    def decide(data: tuple[a.QuestionResult, ...]) -> a.GateDecision:
        return a.decide_gate(
            contexts, data, split="calibration", manifest=Digest("a" * 64)
        )

    assert decide(rows).canonical.correct == 64
    assert decide(rows).decision == "continue"
    assert (
        decide(
            rows + tuple(r for r in rows if r.schedule == "repeat-a")
        ).canonical.correct
        == 64
    )
    canonical = [
        i
        for i, r in enumerate(rows)
        if r.split == "calibration" and r.schedule in a.CANONICAL_SCHEDULES
    ]

    def wrong(indices: list[int]) -> tuple[a.QuestionResult, ...]:
        result = list(rows)
        for i in indices:
            assert result[i].score is not None
            result[i] = replace(
                result[i], score=replace(result[i].score, task_correct=False)
            )
        return tuple(result)

    # Spread seven failures across groups, preserving each group's floor.
    failures = canonical[:2] + canonical[16:18] + canonical[32:34] + canonical[48:49]
    assert decide(wrong(failures)).canonical.correct == 57
    assert decide(wrong(failures)).decision == "stop"
    six = failures[:-1]
    assert decide(wrong(six)).canonical.correct == 58
    assert decide(wrong(six)).decision == "continue"
    group_failure = decide(wrong(canonical[:5] + canonical[16:17]))
    assert group_failure.canonical.correct == 58 and group_failure.decision == "stop"
    changed = set(decide(rows).answer_changing_pairs)
    changing_indices = [
        i
        for i in canonical
        if (rows[i].context_id, rows[i].revision, rows[i].query_id) in changed
    ]
    slice_failure = decide(wrong(changing_indices[:6]))
    assert slice_failure.canonical.correct == 58 and slice_failure.decision == "stop"
    assert "answer-changing" in " ".join(slice_failure.violations)
    assert decide(rows[:-1]).canonical.correct == 64
    assert decide(rows + (rows[0],)).decision == "stop"


def test_gate_missing_evaluator_and_operational_failure(
    contexts: tuple[a.PreparedContext, ...],
) -> None:
    rows = list(perfect_rows(contexts))
    score = rows[0].score
    assert score is not None
    rows[0] = replace(
        rows[0],
        score=replace(
            score,
            task_correct=None,
            unscorable_reason="evaluator failed; aggregate invalid",
        ),
    )
    decision = a.decide_gate(
        contexts, tuple(rows), split="calibration", manifest=Digest("a" * 64)
    )
    assert decision.canonical.unscorable == 1
    assert decision.canonical.observed_accuracy is None
    assert decision.decision == "stop"
    rows[0] = replace(
        rows[0], outcome="failed", score=replace(score, operational_success=False)
    )
    assert a.question_counts(tuple(rows)).failed == 1
    assert (
        a.decide_gate(
            contexts, tuple(rows), split="calibration", manifest=Digest("a" * 64)
        ).decision
        == "stop"
    )
