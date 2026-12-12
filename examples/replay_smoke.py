"""Run a bounded real replay study after the pinned backend preflight passes.

This checks integration and ownership. Answer scores are retained as observations
and do not establish the frozen assay's task gate or a performance result.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import shlex
import sys
from pathlib import Path


def run(snapshot: Path, evidence: Path, output: Path, cache: Path) -> int:
    from model_preflight import prepare_environment, resource_gate

    prepare_environment(cache)
    import torch
    from tokenizers import Tokenizer

    from emend import (
        Ask,
        Delete,
        Digest,
        EvaluationPlan,
        ExecutionPin,
        FullReplay,
        Query,
        RecordId,
        ReferenceAnswer,
        ResourceLimits,
        SealedSource,
        StudyPlan,
        TokenizationPin,
        TokenRecord,
        Workload,
        policy_digest,
        run_study,
    )
    from emend.backend import (
        CONFIG_SHA256,
        FLA_REVISION,
        MODEL_ID,
        MODEL_REVISION,
        TOKENIZER_SHA256,
        file_digest,
    )
    from emend.study import _digest, _encode, _environment

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    prior = json.loads(evidence.read_bytes())
    if (
        prior.get("status") != "passed"
        or prior.get("continuation_policy", {}).get("canonical")
        != "fixed-token-step-v1"
        or len(prior.get("continuation", [])) != 14
    ):
        raise ValueError(
            "A passed calibration and heldout continuation report is required"
        )
    provenance = prior["provenance"]
    if file_digest(snapshot / "tokenizer.json") != TOKENIZER_SHA256:
        raise ValueError("Pinned tokenizer bytes differ")
    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    options = {
        "wrapper": "tokenizers.Tokenizer.from_file",
        "version": importlib.metadata.version("tokenizers"),
        "add_special_tokens": False,
        "decode_skip_special_tokens": False,
        "source_bos": "prepend ID 1 once to immutable prefix",
        "record_boundaries": "encode each complete record and its trailing newline separately",
    }
    pin = TokenizationPin(
        Digest(TOKENIZER_SHA256), _digest(options), "piecewise-record-blocks-v1", 1
    )

    def encode(text: str) -> tuple[int, ...]:
        return tuple(tokenizer.encode(text, add_special_tokens=False).ids)

    prefix = (
        "Read the records in order. The last record for a key gives its value.\n"
        "Answer with the value only.\nRecords:\n"
    )
    records = (
        ("r0", "dax", "amber"),
        ("r1", "mip", "ivory"),
        ("r2", "dax", "cobalt"),
        ("r3", "por", "silver"),
        ("r4", "dax", "jade"),
        ("r5", "kip", "coral"),
        ("r6", "mip", "violet"),
        ("r7", "tez", "bronze"),
    )
    blocks = tuple(f"{record}: {key} = {value}\n" for record, key, value in records)
    source = SealedSource.seal(
        prefix=(1, *encode(prefix)),
        records=tuple(
            TokenRecord(RecordId(record[0]), encode(block))
            for record, block in zip(records, blocks, strict=True)
        ),
        tokenization=pin,
    )
    queries = tuple(
        Query(
            key, encode(f"\nQuestion: What is the current value of {key}?\nAnswer:"), 8
        )
        for key in ("dax", "mip")
    )
    first = source.delete(source.base, frozenset({RecordId("r2")}))
    union = source.delete(first.target, frozenset({RecordId("r4")}))
    repeated = source.delete(union.target, frozenset({RecordId("r2")}))
    events: tuple[Ask | Delete, ...] = (
        *(Ask(source.base, query) for query in queries),
        Delete(first),
        *(Ask(first.target, query) for query in queries),
        Delete(union),
        *(Ask(union.target, query) for query in queries),
        Delete(repeated),
        *(Ask(repeated.target, query) for query in queries),
    )
    references: dict[tuple[str, str], ReferenceAnswer] = {}
    for event in events:
        if isinstance(event, Ask):
            target = next(
                value
                for record, key, value in reversed(records)
                if record not in event.revision.deleted and key == event.query.id
            )
            references[event.revision.id, event.query.id] = ReferenceAnswer(
                event.revision.id, event.query.id, encode(target), target
            )
    witness_blocks = ("a", "b", "c")
    witness_ids = tuple(encode(block) for block in witness_blocks)
    retained = witness_ids[0] + witness_ids[2]
    reencoded = encode(witness_blocks[0] + witness_blocks[2])
    if retained == reencoded:
        raise ValueError("The pinned tokenizer boundary witness did not differ")
    environment = _environment()
    preparation: dict[str, object] = {
        "schema": "emend-replay-smoke-v1",
        "command": shlex.join([sys.executable, *sys.argv]),
        "backend_evidence": {
            "path": str(evidence.resolve()),
            "sha256": file_digest(evidence),
        },
        "environment": environment,
        "tokenization_options": options,
        "tokenization_pin": pin,
        "boundary_witness": {
            "blocks": witness_blocks,
            "original_ids": witness_ids,
            "deleted_index": 1,
            "retained_original_ids": retained,
            "flattened_text_reencoding_ids": reencoded,
            "different": True,
        },
        "prefix": prefix,
        "records": records,
        "record_blocks": blocks,
        "source_id": source.id,
        "source_tokens": source.retained_tokens(source.base),
        "claim": "Bounded integration check. No assay acceptance or speed claim.",
    }
    gate = resource_gate(cache, preparation)
    preparation["before_load"] = gate.check("smoke_before_load")
    output.mkdir(parents=True)
    with (output / "fixture.json").open("xb") as stream:
        stream.write(_encode(preparation))
    execution = ExecutionPin(
        MODEL_ID,
        MODEL_REVISION,
        FLA_REVISION,
        Digest(CONFIG_SHA256),
        pin,
        _digest(environment),
        _digest(provenance["numerical_policy"]),
        2,
        32000,
    )
    plan = StudyPlan(
        execution,
        EvaluationPlan(
            tuple(references.values()),
            _digest({"split": "integration-smoke-only", "source": source.id}),
            _digest(
                {
                    "interpreter": "last retained matching structured record in original order"
                }
            ),
            _digest(prior["continuation_policy"]),
        ),
        ResourceLimits(gate.host_bytes, gate.device_bytes, 8 * 1024**2, 8192),
        policy_digest("initial-read-through-final-answer-v1"),
        policy_digest("abort-treatment-v1"),
        policy_digest("no-fallback-v1"),
        output / "study",
        output,
        snapshot,
    )
    report = run_study(
        source=source,
        workload=Workload(events),
        plan=plan,
        methods=(FullReplay(), FullReplay()),
    )
    observed = tuple(
        tuple(event.answer.tokens for event in treatment.events if event.answer)
        for treatment in report.treatments
    )
    checks = {
        "complete": report.status == "complete" and report.complete_treatments == 2,
        "questions": report.questions.scheduled == report.questions.answered == 16,
        "repeat_outputs": len(observed) == 2 and observed[0] == observed[1],
        "closed_storage": all(
            treatment.teardown_cost.memory is not None
            and treatment.teardown_cost.memory.live_states == 0
            and treatment.teardown_cost.memory.live_state_bytes == 0
            and treatment.teardown_cost.memory.live_readout_bytes == 0
            for treatment in report.treatments
        ),
        "no_op": all(
            treatment.events[8].outcome == "unchanged"
            and not treatment.events[8].adopted
            for treatment in report.treatments
        ),
    }
    result = {
        "checks": checks,
        "status": "passed" if all(checks.values()) else "failed",
        "study_index": str(report.artifacts),
        "questions": report.questions,
        "fixture_sha256": file_digest(output / "fixture.json"),
        "after_close": gate.check("smoke_after_close"),
        "claim": "Token-reference scores are observations. Decoded task ability is unverified.",
    }
    with (output / "smoke.json").open("xb") as stream:
        stream.write(_encode(result))
    print(json.dumps({"status": result["status"], "artifacts": str(output)}))
    return 0 if all(checks.values()) else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, default=Path(".cache"))
    args = parser.parse_args()
    raise SystemExit(run(args.snapshot, args.evidence, args.output, args.cache_root))


if __name__ == "__main__":
    main()
