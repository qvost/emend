"""Finite CPU diagnostic persistence, without scientific runtime imports.

These bytes verify declared diagnostic integrity. They attest neither execution
nor scientific eligibility. Runtime timing excludes this module and store close.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

from . import _artifact_codec as codec
from . import study as s
from ._artifact_store import (
    ArtifactStore,
    ByteIdentity,
    FileIdentity,
    StoredArtifact,
    _absolute_path,
    read_stored_artifact,
)
from ._replay_origin import ReplayOrigin, token_digest
from ._study_artifacts import _raw_bytes
from .context import (
    Ask,
    Delete,
    DeletionRequest,
    Digest,
    Query,
    RecordId,
    Revision,
    RevisionId,
    SealedSource,
    SourceId,
    TokenizationPin,
    TokenRecord,
    Workload,
)

if TYPE_CHECKING:
    from ._cpu_snapshot_runtime import (
        _CpuContextResult,
        _CpuException,
        _CpuObservation,
        _CpuRequest,
        _CpuScopeLedger,
    )
    from ._snapshot_tensors import ByteCounts, CopyFailure, CopyLedger
    from .backend import SnapshotImportLedger, SnapshotLedger, SnapshotOperationLedger

MECHANISM = "cpu-causal-snapshots-v1"
MANIFEST_SCHEMA = "emend-cpu-snapshot-manifest-v1"
REPORT_SCHEMA = "emend-cpu-snapshot-report-v1"
INDEX_SCHEMA = "emend-cpu-snapshot-index-v1"
DECODED_LIMIT = 64 * 1024 * 1024
INDEX_LIMIT = 16 * 1024
TERMINAL_BYTES = 1024
REQUIRED_ENTRIES = 6
_NAMES = ("manifest.json", "execution.bin", "report.emend", "index.json")
_TERMINAL = ".emend-terminal.json"
_OMITTED = "raw error detail omitted"
_TIMING = {
    "runtime_context_includes": ["scope-cleanup", "context-cleanup"],
    "runtime_context_excludes": [
        "artifact-preparation",
        "publication",
        "descriptor-close",
    ],
    "windows": "parent windows are alternatives to nested child windows",
    "peak": "maximum retained simultaneous observation; continuous peak unavailable",
    "attestation": "raw byte identity only; execution not independently verified",
    "failure_output": "no universal durable failure-output bound",
}


class CpuSnapshotProfileError(ValueError):
    """Rejected complete profile, retaining the result and original cause."""

    def __init__(
        self,
        category: str,
        *,
        result: _CpuContextResult | None = None,
        original: BaseException | None = None,
    ) -> None:
        super().__init__("invalid CPU snapshot diagnostic profile")
        self.category, self.result, self.original = category, result, original


@dataclass(frozen=True, slots=True)
class PreparedCpuSnapshotArtifacts:
    manifest: bytes
    attestation: bytes
    report: bytes
    encoded_report: bytes
    index: bytes
    identities: tuple[ByteIdentity, ...]
    decoded_identity: ByteIdentity
    required_peak_bytes: int
    required_entries: int
    stored_limit: int
    decoded_limit: int
    result: _CpuContextResult


@dataclass(frozen=True, slots=True)
class CpuSnapshotPublication:
    prepared: PreparedCpuSnapshotArtifacts
    files: tuple[FileIdentity, ...]
    payloads_and_index_published: bool
    store_closed: bool


class CpuSnapshotPublicationError(RuntimeError):
    """Ordered publication, terminal and close failures remain in memory."""

    def __init__(
        self, publication: CpuSnapshotPublication, causes: tuple[BaseException, ...]
    ) -> None:
        super().__init__("CPU snapshot artifact publication failed")
        self.publication, self.prepared = publication, publication.prepared
        self.result, self.causes = publication.prepared.result, causes


@dataclass(frozen=True, slots=True)
class CpuSnapshotArtifacts:
    manifest: bytes
    attestation: bytes
    report: bytes
    index: bytes
    files: tuple[FileIdentity, ...]
    report_receipt: StoredArtifact


def _require(condition: bool, category: str = "structure") -> None:
    if not condition:
        raise CpuSnapshotProfileError(category)


def _obj(value: object, keys: str | None = None) -> dict[str, object]:
    _require(type(value) is dict)
    item = cast(dict[str, object], value)
    _require(all(type(k) is str for k in item))
    if keys is not None:
        _require(set(item) == set(keys.split()))
    return item


def _arr(value: object) -> list[object]:
    _require(type(value) is list)
    return cast(list[object], value)


def _rows(value: object) -> list[dict[str, object]]:
    return [_obj(row) for row in _arr(value)]


def _int(value: object, minimum: int = 0) -> int:
    _require(type(value) is int and value >= minimum)
    return cast(int, value)


def _text(value: object) -> str:
    _require(type(value) is str)
    return cast(str, value)


def _bool(value: object) -> bool:
    _require(type(value) is bool)
    return cast(bool, value)


def _enum(value: object, choices: str) -> str:
    text = _text(value)
    _require(text in choices.split())
    return text


def _digest(value: object) -> str:
    text = _text(value)
    s._check_digest(text)
    return text


def _tokens(value: object, *, signed: bool = False) -> tuple[int, ...]:
    values = _arr(value)
    _require(all(type(v) is int and (signed or v >= 0) for v in values))
    return tuple(cast(int, v) for v in values)


def _pairs(values: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in values:
        _require(key not in result, "duplicate-key")
        result[key] = value
    return result


def _nonfinite(value: str) -> object:
    raise CpuSnapshotProfileError("nonfinite")


def _load(payload: bytes) -> dict[str, object]:
    value: object = json.loads(
        payload, object_pairs_hook=_pairs, parse_constant=_nonfinite
    )
    item = _obj(value)
    _require(s._encode(item) == payload, "noncanonical")
    return item


def _identity(payload: bytes) -> ByteIdentity:
    _require(type(payload) is bytes)
    return ByteIdentity(len(payload), hashlib.sha256(payload).hexdigest())


def _scalar(value: object) -> object:
    """Core dataclass representation is pinned by the legacy child manifest."""
    result: object = json.loads(s._encode(value))
    return result


def _attrs(value: object, names: str) -> dict[str, object]:
    # Every caller supplies its schema's explicit fields, never discovered fields.
    return {name: getattr(value, name) for name in names.split()}


def _pin(value: object) -> TokenizationPin:
    item = _obj(value, "artifact options policy bos_id")
    policy = _enum(
        item["policy"], "piecewise-record-blocks-v1 original-token-boundaries-v1"
    )
    return TokenizationPin(
        Digest(_digest(item["artifact"])),
        Digest(_digest(item["options"])),
        cast(
            Literal["piecewise-record-blocks-v1", "original-token-boundaries-v1"],
            policy,
        ),
        _int(item["bos_id"]),
    )


def _source(value: object) -> SealedSource:
    item = _obj(value, "_prefix _records _tokenization _id _base _record_ids")
    records: list[TokenRecord] = []
    for row in _rows(item["_records"]):
        _obj(row, "id tokens")
        records.append(TokenRecord(RecordId(_text(row["id"])), _tokens(row["tokens"])))
    result = SealedSource.seal(
        prefix=_tokens(item["_prefix"]),
        records=tuple(records),
        tokenization=_pin(item["_tokenization"]),
    )
    _require(s._encode(result) == s._encode(item), "source-binding")
    return result


def _revision(value: object, source: SealedSource) -> Revision:
    item = _obj(value, "source id deleted retained_tokens")
    deleted = [RecordId(_text(v)) for v in _arr(item["deleted"])]
    _require(deleted == sorted(set(deleted)))
    revision = Revision(
        SourceId(_digest(item["source"])),
        RevisionId(_digest(item["id"])),
        frozenset(deleted),
        _int(item["retained_tokens"]),
    )
    source.retained_tokens(revision)
    return revision


def _workload(value: object, source: SealedSource) -> Workload:
    item = _obj(value, "events")
    events: list[Ask | Delete] = []
    for row in _rows(item["events"]):
        if set(row) == {"request"}:
            req = _obj(row["request"], "prior target requested")
            requested = [RecordId(_text(v)) for v in _arr(req["requested"])]
            _require(requested == sorted(set(requested)))
            events.append(
                Delete(
                    DeletionRequest(
                        _revision(req["prior"], source),
                        _revision(req["target"], source),
                        frozenset(requested),
                    )
                )
            )
        else:
            _obj(row, "revision query")
            q = _obj(row["query"], "id tokens max_new_tokens")
            events.append(
                Ask(
                    _revision(row["revision"], source),
                    Query(
                        _text(q["id"]),
                        _tokens(q["tokens"]),
                        _int(q["max_new_tokens"], 1),
                    ),
                )
            )
    return Workload(tuple(events))


def _plan(value: object) -> s.StudyPlan:
    item = _obj(
        value,
        "execution evaluation resources measurement_policy failure_policy fallback_policy output artifact_root model_snapshot",
    )
    x = _obj(
        item["execution"],
        "model_id weight_revision source_revision configuration tokenization resolved_environment numerical_policy eos_id vocabulary_size",
    )
    execution = s.ExecutionPin(
        _text(x["model_id"]),
        _text(x["weight_revision"]),
        _text(x["source_revision"]),
        Digest(_digest(x["configuration"])),
        _pin(x["tokenization"]),
        Digest(_digest(x["resolved_environment"])),
        Digest(_digest(x["numerical_policy"])),
        _int(x["eos_id"]),
        _int(x["vocabulary_size"], 1),
    )
    e = _obj(
        item["evaluation"],
        "references split_manifest interpreter_policy numeric_tolerances scoring_policy",
    )
    references: list[s.ReferenceAnswer] = []
    for r in _rows(e["references"]):
        _obj(r, "revision query_id tokens interpreter_answer")
        references.append(
            s.ReferenceAnswer(
                RevisionId(_digest(r["revision"])),
                _text(r["query_id"]),
                _tokens(r["tokens"]),
                _text(r["interpreter_answer"]),
            )
        )
    evaluation = s.EvaluationPlan(
        tuple(references),
        Digest(_digest(e["split_manifest"])),
        Digest(_digest(e["interpreter_policy"])),
        Digest(_digest(e["numeric_tolerances"])),
        Digest(_digest(e["scoring_policy"])),
    )
    r = _obj(
        item["resources"],
        "host_peak_bytes device_peak_bytes retained_artifact_bytes max_total_consumed_tokens",
    )
    resources = s.ResourceLimits(
        _int(r["host_peak_bytes"], 1),
        _int(r["device_peak_bytes"], 1),
        _int(r["retained_artifact_bytes"], 1),
        _int(r["max_total_consumed_tokens"], 1),
    )
    _require(item["model_snapshot"] is None, "model-snapshot")
    plan = s.StudyPlan(
        execution,
        evaluation,
        resources,
        Digest(_digest(item["measurement_policy"])),
        Digest(_digest(item["failure_policy"])),
        Digest(_digest(item["fallback_policy"])),
        Path(_text(item["output"])),
        Path(_text(item["artifact_root"])),
        None,
    )
    _require(s._encode(plan) == s._encode(item), "plan-binding")
    return plan


def _child(
    source: SealedSource, workload: Workload, plan: s.StudyPlan
) -> dict[str, object]:
    """Repeat only admission semantics. Recorded paths are never queried."""
    for supplied, name in (
        (plan.measurement_policy, s._MEASUREMENT),
        (plan.failure_policy, s._FAILURE),
        (plan.fallback_policy, s._FALLBACK),
        (plan.evaluation.scoring_policy, s._SCORING),
    ):
        _require(supplied == s.policy_digest(name), "policy")
    x = plan.execution
    _require(
        (x.model_id, x.weight_revision, x.source_revision)
        == (s._MODEL, s._WEIGHTS, s._SOURCE)
    )
    _require(x.tokenization == source._tokenization and x.eos_id < x.vocabulary_size)
    factual = source.retained_tokens(source.base)
    s._tokens(factual, x.vocabulary_size)
    _require(len(factual) <= s._MAX_BRANCH)
    queries: dict[str, Query] = {}
    required: set[tuple[RevisionId, str]] = set()
    revision, upper = source.base, len(factual)
    for event in workload.events:
        if isinstance(event, Delete):
            target = source.validate_request(event.request, expected_prior=revision)
            if target != revision:
                upper += target.retained_tokens
            revision = target
        else:
            source.retained_tokens(event.revision)
            _require(event.revision == revision)
            query = event.query
            s._tokens(query.tokens, x.vocabulary_size)
            _require(1 <= query.max_new_tokens <= 128)
            _require(
                revision.retained_tokens + len(query.tokens) + query.max_new_tokens
                <= s._MAX_BRANCH
            )
            _require(query.id not in queries or queries[query.id] == query)
            queries[query.id] = query
            required.add((revision.id, query.id))
            upper += len(query.tokens) + query.max_new_tokens
    references: dict[tuple[RevisionId, str], s.ReferenceAnswer] = {}
    for ref in plan.evaluation.references:
        s._tokens(ref.tokens, x.vocabulary_size, empty=True)
        key = (ref.revision, ref.query_id)
        _require(key not in references or references[key] == ref)
        references[key] = ref
    _require(required <= references.keys())
    _require(upper <= plan.resources.max_total_consumed_tokens)
    child = _obj(
        _scalar(
            {
                "schema_version": s._SCHEMA,
                "source": source,
                "source_id": source.id,
                "workload": workload,
                "workload_id": s._digest(workload),
                "plan": plan,
                "policies": {
                    name: {"contents": v, "digest": s._digest(v)}
                    for name, v in s._POLICIES.items()
                },
                "treatments": ("full-replay-0000",),
                "required_token_upper_bound": upper,
            }
        )
    )
    _require(len(s._encode(child)) <= plan.resources.retained_artifact_bytes)
    return child


def _origin(
    source: SealedSource, revision: Revision, execution: str, raw: str
) -> dict[str, object]:
    tokens = source.retained_tokens(revision)
    return _obj(
        _scalar(
            ReplayOrigin(
                source.id,
                revision.id,
                len(tokens),
                token_digest(tokens),
                execution,
                raw,
            )
        )
    )


def _manifest(
    source: SealedSource,
    workloads: tuple[tuple[str, Workload], ...],
    plan: s.StudyPlan,
    attestation: bytes,
) -> dict[str, object]:
    source = _source(_scalar(source))
    plan = _plan(_scalar(plan))
    _require(type(attestation) is bytes and bool(attestation))
    _require(type(workloads) is tuple and 1 <= len(workloads) <= 7)
    names: set[str] = set()
    rows: list[dict[str, object]] = []
    upper = events = 0
    origins: set[bytes] = set()
    execution, raw = (
        _identity(s._encode(plan.execution)).sha256,
        _identity(attestation).sha256,
    )
    for entry in workloads:
        _require(type(entry) is tuple and len(entry) == 2)
        name, supplied = entry
        _require(type(name) is str and bool(name.strip()) and name not in names)
        names.add(name)
        workload = _workload(_scalar(supplied), source)
        child = _child(source, workload, plan)
        events += len(workload.events)
        upper += _int(child["required_token_upper_bound"])
        origins.add(s._encode(_origin(source, source.base, execution, raw)))
        for event in workload.events:
            if (
                isinstance(event, Delete)
                and event.request.prior != event.request.target
            ):
                origins.add(
                    s._encode(_origin(source, event.request.target, execution, raw))
                )
        rows.append(
            {
                "name": name,
                "workload": _scalar(workload),
                "workload_digest": s._digest(workload),
                "child_manifest": child,
                "child_manifest_digest": s._digest(child),
            }
        )
    _require(
        events <= 64
        and len(origins) <= 4
        and upper <= plan.resources.max_total_consumed_tokens
    )
    wd = tuple((r["name"], r["workload_digest"]) for r in rows)
    md = tuple((r["name"], r["child_manifest_digest"]) for r in rows)
    parent = s._digest((MECHANISM, source.id, execution, raw, wd, md))
    return {
        "schema_version": MANIFEST_SCHEMA,
        "mechanism": MECHANISM,
        "scientific_eligible": False,
        "source": _scalar(source),
        "source_id": source.id,
        "plan": _scalar(plan),
        "execution_pin_sha256": execution,
        "attestation_sha256": raw,
        "workloads": rows,
        "mechanism_identity": parent,
    }


_KINDS = frozenset(
    "stale malformed oom backend interrupted incompatible ownership budget closed device synchronization artifact other".split()
)
_TYPES = frozenset(
    "BaseException Exception RuntimeError ValueError TypeError MemoryError OSError IOError AssertionError KeyboardInterrupt SystemExit InterruptedError TimeoutError OverflowError RecursionError AttributeError KeyError IndexError StopIteration GeneratorExit _Failure StateOwnershipError CompatibilityError BackendError AnswerError PayloadError CopyOwnershipError InvalidRevisionError InvalidDeletionRequestError StaleRevisionError other".split()
)
_BASE_STAGES = frozenset(
    "setup.method setup.scope setup.replay setup.validate delete.admission delete.origin delete.proposal delete.resolve delete.replay delete.validate delete.release-superseded delete.dispose-candidate ask.admission ask.origin ask.fork ask.answer ask.release-scratch teardown.method teardown.release teardown.scope teardown.ledger teardown.unexpected teardown.emergency-scope workload teardown workload-plus-teardown treatment cpu-context cpu-context-close cpu-context.admission cpu-context.unexpected cpu-context.close cpu-context.closed cpu-context.final-observation cpu-context.final-ledger scope.final scope.final-import-ledger scope.final-accounting scope.emergency-close scope.emergency-backend-close setup.copy-post-observation delete.copy-post-observation stage complete post-observation validation transfer save import release failure-accounting release-completion close post-close-observation other".split()
)
_STAGES = _BASE_STAGES | frozenset(
    base + suffix
    for base in _BASE_STAGES
    for suffix in (
        ".before",
        ".after",
        ".accounting",
        ".synchronize",
        ".boundary",
        ".resource",
    )
)
_COPY_KEYS = "live_records states allocation_attempts allocation_attempted_bytes allocated_bytes copy_attempted_bytes copy_confirmed_bytes copy_unknown_bytes live_bytes partial_bytes peak_owned_bytes borrowed_sources lent_copies closed errors model_inputs"
_OP_KEYS = "serial kind origin status copy transferred_bytes windows_ns errors"
_CONTEXT_KEYS = "operations live_revisions live_bytes partial_bytes peak_owned_bytes source_leases lent_copies closed errors"
_IMPORT_KEYS = "operations live_bytes partial_bytes transferred_bytes peak_owned_bytes closed errors"
_MEMORY_KEYS = "live_states live_state_bytes live_readout_bytes peak_owned_bytes shared_weight_bytes cuda_allocated_bytes cuda_reserved_bytes cuda_peak_allocated_bytes cuda_peak_reserved_bytes input_tokens emitted_tokens attempted_input_tokens token_counts_exact partial_reason live_workspace_bytes live_graphs graph_intermediate_bytes graph_intermediate_accounting logical_input_tokens logical_attempted_input_tokens preparation_input_tokens preparation_attempted_input_tokens preparation_wall_ns preparation_reset_wall_ns preparation_events workspace_imports workspace_exports execution_policy"
_COST_KEYS = "window wall_ns cpu_ns coverage reason gpu_ns gpu_reason memory memory_reason input_tokens emitted_tokens attempted_input_tokens token_coverage token_reason host_process_hwm_bytes isolated_host_peak_bytes isolated_host_reason descriptor_bytes checkpoint_bytes repair_weight_bytes"
_ATTEMPT_KEYS = "stage ordinal outcome cost error cleanup_errors"
_ANSWER_KEYS = "event_index query_id query_digest revision tokens stop_reason output_status score unscorable_reason"
_EVENT_KEYS = "index kind requested_prior requested_target accepted_before accepted_after adopted path outcome attempts error cleanup_errors skip_reason answer"
_TREATMENT_KEYS = "id setup_status final_revision workload_complete teardown_complete status setup_attempts teardown_attempts events primary_error cleanup_errors workload_cost teardown_cost workload_plus_teardown"
_REQUEST_KEYS = (
    "workload stage event_index origin represented_tokens status lookup saved_by"
)
_OBSERVATION_KEYS = "stage scopes context_bytes context_partial_bytes source_leases lent_copies scope_state_bytes scope_readout_bytes shared_weight_bytes mutable_payload_bytes total_owned_bytes"
_SCOPE_KEYS = "workload imports final_memory token_offset final_attempted_input_tokens"
_RESULT_KEYS = "mechanism mechanism_identity scientific_eligible source_id execution_pin_sha256 attestation_sha256 workload_digests manifest_digests treatments requests context_ledger scope_ledgers observations observed_peak_owned_bytes published_origins physical_closed status primary_error cleanup_errors exceptions context_cost context_close_cost attempted_input_tokens observed_attempted_input_lower_bound"


def _safe(value: str, allowed: frozenset[str]) -> str:
    return value if type(value) is str and value in allowed else "other"


def _stage(value: str) -> str:
    return _safe(value, _STAGES)


def _error(value: s._Error | None) -> dict[str, object] | None:
    if value is None:
        return None
    return {
        "kind": _safe(value.kind, _KINDS),
        "stage": _stage(value.stage),
        "error_type": _safe(value.error_type, _TYPES),
        "message": _OMITTED,
    }


def _copy_error(value: CopyFailure) -> dict[str, object]:
    return {
        "stage": _stage(value.stage),
        "kind": _safe(value.kind, _TYPES),
        "message": _OMITTED,
    }


def _bytes(value: ByteCounts) -> dict[str, object]:
    return {"state": value.state, "readout": value.readout}


def _project_origin(value: ReplayOrigin) -> dict[str, object]:
    return _attrs(
        value,
        "source_id revision_id cursor tokens_sha256 execution_pin_sha256 attestation_sha256",
    )


def _copy(value: CopyLedger) -> dict[str, object]:
    item = _attrs(value, _COPY_KEYS)
    item["states"] = [state.value for state in value.states]
    for key in (
        "allocation_attempted_bytes",
        "allocated_bytes",
        "copy_attempted_bytes",
        "copy_confirmed_bytes",
        "copy_unknown_bytes",
        "live_bytes",
        "partial_bytes",
    ):
        item[key] = _bytes(getattr(value, key))
    item["errors"] = [_copy_error(error) for error in value.errors]
    return item


def _operation(value: SnapshotOperationLedger) -> dict[str, object]:
    item = _attrs(value, _OP_KEYS)
    item["origin"], item["copy"] = _project_origin(value.origin), _copy(value.copy)
    item["transferred_bytes"] = _bytes(value.transferred_bytes)
    item["errors"] = [_copy_error(error) for error in value.errors]
    return item


def _context(value: SnapshotLedger | None) -> dict[str, object] | None:
    if value is None:
        return None
    item = _attrs(value, _CONTEXT_KEYS)
    item["operations"] = [_operation(op) for op in value.operations]
    item["live_bytes"], item["partial_bytes"] = (
        _bytes(value.live_bytes),
        _bytes(value.partial_bytes),
    )
    item["errors"] = [_copy_error(error) for error in value.errors]
    return item


def _imports(value: SnapshotImportLedger | None) -> dict[str, object] | None:
    if value is None:
        return None
    item = _attrs(value, _IMPORT_KEYS)
    item["operations"] = [_operation(op) for op in value.operations]
    for key in ("live_bytes", "partial_bytes", "transferred_bytes"):
        item[key] = _bytes(getattr(value, key))
    item["errors"] = [_copy_error(error) for error in value.errors]
    return item


def _memory(value: s._Memory | None) -> dict[str, object] | None:
    return None if value is None else _attrs(value, _MEMORY_KEYS)


def _cost(value: s.RuntimeCost) -> dict[str, object]:
    item = _attrs(value, _COST_KEYS)
    item["memory"] = _memory(value.memory)
    return item


def _attempt(value: s._Attempt) -> dict[str, object]:
    item = _attrs(value, _ATTEMPT_KEYS)
    item["cost"], item["error"] = _cost(value.cost), _error(value.error)
    item["cleanup_errors"] = [_error(e) for e in value.cleanup_errors]
    return item


def _event(value: s._EventResult) -> dict[str, object]:
    item = _attrs(value, _EVENT_KEYS)
    item["attempts"] = [_attempt(a) for a in value.attempts]
    item["error"], item["cleanup_errors"] = (
        _error(value.error),
        [_error(e) for e in value.cleanup_errors],
    )
    item["answer"] = (
        None if value.answer is None else _attrs(value.answer, _ANSWER_KEYS)
    )
    return item


def _treatment(value: s._TreatmentResult) -> dict[str, object]:
    item = _attrs(value, _TREATMENT_KEYS)
    for key in ("setup_attempts", "teardown_attempts"):
        item[key] = [_attempt(a) for a in getattr(value, key)]
    item["events"] = [_event(e) for e in value.events]
    item["primary_error"] = _error(value.primary_error)
    item["cleanup_errors"] = [_error(e) for e in value.cleanup_errors]
    for key in ("workload_cost", "teardown_cost", "workload_plus_teardown"):
        item[key] = _cost(getattr(value, key))
    return item


def _leaf_type(error: BaseException) -> tuple[str, str]:
    cls = type(error)
    name = type.__getattribute__(cls, "__name__")
    module = type.__getattribute__(cls, "__module__")
    known = module == "builtins" or (module, name) in {
        ("emend.study", "_Failure"),
        ("emend.backend", "StateOwnershipError"),
        ("emend.backend", "CompatibilityError"),
        ("emend.backend", "BackendError"),
        ("emend.backend", "AnswerError"),
        ("emend._snapshot_tensors", "PayloadError"),
        ("emend._snapshot_tensors", "CopyOwnershipError"),
        ("emend.context", "InvalidRevisionError"),
        ("emend.context", "InvalidDeletionRequestError"),
        ("emend.context", "StaleRevisionError"),
    }
    safe = _safe(name, _TYPES) if known else "other"
    category = {
        "MemoryError": "oom",
        "KeyboardInterrupt": "interrupted",
        "SystemExit": "interrupted",
        "GeneratorExit": "interrupted",
        "StateOwnershipError": "ownership",
        "CopyOwnershipError": "ownership",
        "CompatibilityError": "incompatible",
        "InvalidRevisionError": "malformed",
        "InvalidDeletionRequestError": "malformed",
        "StaleRevisionError": "stale",
    }.get(safe, "other")
    return safe, category


def _leaves(error: BaseException) -> list[dict[str, object]]:
    """Study's group/cause order, without recursion or exception formatting."""
    stack: list[tuple[BaseException, bool]] = [(error, False)]
    active: set[int] = set()
    leaves: list[dict[str, object]] = []
    while stack:
        current, exiting = stack.pop()
        if exiting:
            active.remove(id(current))
            continue
        _require(id(current) not in active, "exception-cycle")
        active.add(id(current))
        stack.append((current, True))
        cause = vars(BaseException)["__cause__"].__get__(current)
        if isinstance(current, BaseExceptionGroup):
            children = BaseExceptionGroup.exceptions.__get__(current)
            stack.extend((child, False) for child in reversed(children))
        elif isinstance(cause, BaseExceptionGroup):
            stack.append((cause, False))
        else:
            partial = inspect.getattr_static(current, "partial_tokens", None)
            _require(
                partial is None
                or (type(partial) is tuple and all(type(v) is int for v in partial)),
                "exception-partial-tokens",
            )
            name, category = _leaf_type(current)
            leaves.append(
                {
                    "position": len(leaves),
                    "error_type": name,
                    "kind": category,
                    "partial_tokens": partial,
                }
            )
    return leaves


def _exception(value: _CpuException) -> dict[str, object]:
    _require(
        value.partial_tokens is None
        or (
            type(value.partial_tokens) is tuple
            and all(type(v) is int for v in value.partial_tokens)
        )
    )
    return {
        "stage": _stage(value.stage),
        "original": _leaves(value.original),
        "errors": [_error(e) for e in value.errors],
        "partial_tokens": value.partial_tokens,
    }


def _request(value: _CpuRequest) -> dict[str, object]:
    item = _attrs(value, _REQUEST_KEYS)
    item["origin"] = _project_origin(value.origin)
    return item


def _observation(value: _CpuObservation) -> dict[str, object]:
    item = _attrs(value, _OBSERVATION_KEYS)
    item["scopes"] = [
        {
            "workload": v.workload,
            "memory": _memory(v.memory),
            "imports": _imports(v.imports),
        }
        for v in value.scopes
    ]
    item["context_bytes"], item["context_partial_bytes"] = (
        _bytes(value.context_bytes),
        _bytes(value.context_partial_bytes),
    )
    return item


def _scope(value: _CpuScopeLedger) -> dict[str, object]:
    item = _attrs(value, _SCOPE_KEYS)
    item["imports"], item["final_memory"] = (
        _imports(value.imports),
        _memory(value.final_memory),
    )
    return item


def _result(value: _CpuContextResult) -> dict[str, object]:
    item = _attrs(value, _RESULT_KEYS)
    item["treatments"] = [_treatment(v) for v in value.treatments]
    item["requests"] = [_request(v) for v in value.requests]
    item["context_ledger"] = _context(value.context_ledger)
    item["scope_ledgers"] = [_scope(v) for v in value.scope_ledgers]
    item["observations"] = [_observation(v) for v in value.observations]
    item["published_origins"] = [_project_origin(v) for v in value.published_origins]
    item["primary_error"], item["cleanup_errors"] = (
        _error(value.primary_error),
        [_error(e) for e in value.cleanup_errors],
    )
    item["exceptions"] = [_exception(v) for v in value.exceptions]
    item["context_cost"], item["context_close_cost"] = (
        _cost(value.context_cost),
        _cost(value.context_close_cost),
    )
    return item


def _validate_error(value: object, *, copy: bool = False) -> None:
    item = _obj(
        value, "stage kind message" if copy else "kind stage error_type message"
    )
    _require(_text(item["stage"]) in _STAGES)
    _require(_text(item["kind"]) in (_TYPES if copy else _KINDS))
    if not copy:
        _require(_text(item["error_type"]) in _TYPES)
    _require(item["message"] == _OMITTED)


def _validate_errors(value: object, *, copy: bool = False) -> None:
    for item in _arr(value):
        _validate_error(item, copy=copy)


def _nullable_error(value: object) -> None:
    if value is not None:
        _validate_error(value)


def _nullable_int(value: object) -> int | None:
    return None if value is None else _int(value)


def _nullable_text(value: object) -> None:
    if value is not None:
        _text(value)


def _counts(value: object) -> tuple[int, int]:
    item = _obj(value, "state readout")
    return _int(item["state"]), _int(item["readout"])


def _subset(part: object, whole: object) -> None:
    _require(
        all(p <= w for p, w in zip(_counts(part), _counts(whole), strict=True)),
        "byte-arithmetic",
    )


def _zero_copy(value: object) -> bool:
    item = _obj(value)
    return (
        _counts(item["live_bytes"]) == _counts(item["partial_bytes"]) == (0, 0)
        and item["borrowed_sources"] == item["lent_copies"] == 0
    )


def _validate_copy(value: object) -> dict[str, object]:
    item = _obj(value, _COPY_KEYS)
    for key in (
        "live_records",
        "allocation_attempts",
        "peak_owned_bytes",
        "borrowed_sources",
        "lent_copies",
        "model_inputs",
    ):
        _int(item[key])
    _bool(item["closed"])
    states = _arr(item["states"])
    _require(len(states) == item["live_records"])
    for state in states:
        _enum(state, "copying completed validated ready failed-safe failed-uncertain")
    for key in (
        "allocation_attempted_bytes",
        "allocated_bytes",
        "copy_attempted_bytes",
        "copy_confirmed_bytes",
        "copy_unknown_bytes",
        "live_bytes",
        "partial_bytes",
    ):
        _counts(item[key])
    _subset(item["partial_bytes"], item["live_bytes"])
    _subset(item["copy_confirmed_bytes"], item["copy_attempted_bytes"])
    _require(
        _counts(item["copy_unknown_bytes"])
        == tuple(
            a - c
            for a, c in zip(
                _counts(item["copy_attempted_bytes"]),
                _counts(item["copy_confirmed_bytes"]),
                strict=True,
            )
        ),
        "copy-arithmetic",
    )
    _require(item["model_inputs"] == 0)
    _require(_int(item["peak_owned_bytes"]) >= sum(_counts(item["live_bytes"])))
    if item["closed"]:
        _require(item["live_records"] == 0 and _zero_copy(item), "closed-copy")
    _validate_errors(item["errors"], copy=True)
    return item


def _validate_origin(value: object, allowed: set[bytes]) -> None:
    item = _obj(
        value,
        "source_id revision_id cursor tokens_sha256 execution_pin_sha256 attestation_sha256",
    )
    _int(item["cursor"], 1)
    for key in (
        "source_id",
        "revision_id",
        "tokens_sha256",
        "execution_pin_sha256",
        "attestation_sha256",
    ):
        _digest(item[key])
    _require(s._encode(item) in allowed, "origin-binding")


def _validate_operation(value: object, allowed: set[bytes]) -> dict[str, object]:
    item = _obj(value, _OP_KEYS)
    _int(item["serial"])
    _enum(item["kind"], "save import")
    _enum(item["status"], "pending ready moved failed released")
    _validate_origin(item["origin"], allowed)
    _validate_copy(item["copy"])
    transferred = _counts(item["transferred_bytes"])
    if item["kind"] == "save":
        _require(transferred == (0, 0))
    else:
        _subset(item["transferred_bytes"], _obj(item["copy"])["allocated_bytes"])
    for window in _arr(item["windows_ns"]):
        row = _arr(window)
        _require(len(row) == 2)
        _enum(row[0], "save import stage validation post-observation transfer release")
        _int(row[1])
    _validate_errors(item["errors"], copy=True)
    return item


def _validate_ledger(
    value: object, allowed: set[bytes], *, scope: bool
) -> dict[str, object]:
    item = _obj(value, _IMPORT_KEYS if scope else _CONTEXT_KEYS)
    _counts(item["live_bytes"])
    _subset(item["partial_bytes"], item["live_bytes"])
    _require(_int(item["peak_owned_bytes"]) >= sum(_counts(item["live_bytes"])))
    _bool(item["closed"])
    operations = [_validate_operation(op, allowed) for op in _arr(item["operations"])]
    serials = [_int(op["serial"]) for op in operations]
    _require(serials == sorted(set(serials)), "operation-serial")
    _validate_errors(item["errors"], copy=True)
    _require(
        item["errors"] == [e for op in operations for e in _arr(op["errors"])],
        "ledger-errors",
    )
    if scope:
        _require(item["partial_bytes"] == item["live_bytes"])
        expected = tuple(
            sum(
                _counts(op["transferred_bytes"])[i]
                for op in operations
                if op["kind"] == "import"
            )
            for i in range(2)
        )
        _require(_counts(item["transferred_bytes"]) == expected, "transfer-arithmetic")
    else:
        _int(item["source_leases"])
        _int(item["lent_copies"])
        revisions = [_digest(v) for v in _arr(item["live_revisions"])]
        _require(len(set(revisions)) == len(revisions))
        expected_revisions = [
            _obj(op["origin"])["revision_id"]
            for op in operations
            if op["kind"] == "save" and op["status"] != "released"
        ]
        _require(revisions == expected_revisions, "live-revisions")
    if item["closed"]:
        _require(
            _counts(item["live_bytes"]) == _counts(item["partial_bytes"]) == (0, 0),
            "closed-ledger",
        )
        if not scope:
            _require(item["source_leases"] == item["lent_copies"] == 0)
    return item


def _validate_memory(value: object) -> dict[str, object]:
    item = _obj(value, _MEMORY_KEYS)
    text_keys = {"partial_reason", "graph_intermediate_accounting", "execution_policy"}
    null_keys = {
        "cuda_allocated_bytes",
        "cuda_reserved_bytes",
        "cuda_peak_allocated_bytes",
        "cuda_peak_reserved_bytes",
    }
    for key in _MEMORY_KEYS.split():
        if key not in text_keys | null_keys | {
            "token_counts_exact",
            "preparation_events",
        }:
            _int(item[key])
    _bool(item["token_counts_exact"])
    _nullable_text(item["partial_reason"])
    _text(item["graph_intermediate_accounting"])
    _enum(
        item["execution_policy"],
        "eager-fixed-token-step-v1 whole-or-segmented-fla-diagnostic-v1",
    )
    _require(all(item[k] is None for k in null_keys), "cuda-field")
    _require(
        item["live_workspace_bytes"]
        == item["live_graphs"]
        == item["graph_intermediate_bytes"]
        == 0
    )
    _require(item["workspace_imports"] == item["workspace_exports"] == 0)
    _require(item["preparation_events"] == [])
    for stem in ("", "logical_", "preparation_"):
        _require(
            _int(item[stem + "input_tokens"])
            <= _int(item[stem + "attempted_input_tokens"]),
            "input-arithmetic",
        )
    for suffix in ("input_tokens", "attempted_input_tokens"):
        _require(
            _int(item[suffix])
            == _int(item["logical_" + suffix]) + _int(item["preparation_" + suffix]),
            "input-arithmetic",
        )
    _require(
        _int(item["peak_owned_bytes"])
        >= _int(item["live_state_bytes"]) + _int(item["live_readout_bytes"])
    )
    _require(bool(item["partial_reason"]) is (not item["token_counts_exact"]))
    return item


def _validate_cost(value: object, window: str | None = None) -> dict[str, object]:
    item = _obj(value, _COST_KEYS)
    _require(_text(item["window"]) in _STAGES)
    if window is not None:
        _require(item["window"] == window, "cost-window")
    coverage = _enum(item["coverage"], "complete partial unmeasured")
    tokens = _enum(item["token_coverage"], "complete partial unmeasured")
    for key in (
        "wall_ns",
        "cpu_ns",
        "input_tokens",
        "emitted_tokens",
        "attempted_input_tokens",
        "host_process_hwm_bytes",
    ):
        _nullable_int(item[key])
    for key in ("descriptor_bytes", "checkpoint_bytes", "repair_weight_bytes"):
        _int(item[key])
    for key in (
        "reason",
        "gpu_reason",
        "memory_reason",
        "token_reason",
        "isolated_host_reason",
    ):
        _nullable_text(item[key])
    _require(item["gpu_ns"] is None and item["isolated_host_peak_bytes"] is None)
    if coverage == "unmeasured":
        _require(item["wall_ns"] is item["cpu_ns"] is None)
    else:
        _require(item["wall_ns"] is not None and item["cpu_ns"] is not None)
    if coverage == "complete":
        _require(item["reason"] is None)
    memory = item["memory"]
    if memory is not None:
        mem = _validate_memory(memory)
        if tokens == "complete":
            _require(mem["token_counts_exact"] is True)
        for key in ("input_tokens", "attempted_input_tokens", "emitted_tokens"):
            if item[key] is not None:
                _require(_int(item[key]) <= _int(mem[key]))
    if tokens == "unmeasured":
        _require(
            all(
                item[k] is None
                for k in ("input_tokens", "attempted_input_tokens", "emitted_tokens")
            )
        )
    if tokens == "complete":
        _require(memory is not None and item["token_reason"] is None)
        _require(
            all(
                item[k] is not None
                for k in ("input_tokens", "attempted_input_tokens", "emitted_tokens")
            )
        )
    if item["input_tokens"] is not None and item["attempted_input_tokens"] is not None:
        _require(_int(item["input_tokens"]) <= _int(item["attempted_input_tokens"]))
    return item


def _validate_attempts(value: object) -> list[dict[str, object]]:
    rows = _rows(value)
    ordinals: list[int] = []
    for row in rows:
        _obj(row, _ATTEMPT_KEYS)
        stage = _text(row["stage"])
        _require(stage in _STAGES)
        ordinals.append(_int(row["ordinal"], 1))
        outcome = _enum(row["outcome"], "succeeded failed")
        _validate_cost(row["cost"], stage)
        _nullable_error(row["error"])
        _validate_errors(row["cleanup_errors"])
        _require(
            (outcome == "succeeded")
            == (row["error"] is None and not row["cleanup_errors"])
        )
    _require(ordinals == sorted(set(ordinals)), "attempt-order")
    return rows


def _validate_exception(value: object) -> None:
    item = _obj(value, "stage original errors partial_tokens")
    _require(_text(item["stage"]) in _STAGES)
    _validate_errors(item["errors"])
    if item["partial_tokens"] is not None:
        _tokens(item["partial_tokens"], signed=True)
    leaves = _rows(item["original"])
    _require(bool(leaves))
    errors = _rows(item["errors"])
    _require(
        len(errors) == len(leaves)
        and all(error["stage"] == item["stage"] for error in errors),
        "exception-occurrences",
    )
    for i, leaf in enumerate(leaves):
        _obj(leaf, "position error_type kind partial_tokens")
        _require(_int(leaf["position"]) == i)
        _require(_text(leaf["error_type"]) in _TYPES and _text(leaf["kind"]) in _KINDS)
        if leaf["partial_tokens"] is not None:
            _tokens(leaf["partial_tokens"], signed=True)


def _canonical_requests(
    manifest: dict[str, object],
    source: SealedSource,
    workloads: tuple[tuple[str, Workload], ...],
) -> list[dict[str, object]]:
    requests: list[dict[str, object]] = []
    execution, raw = (
        _text(manifest["execution_pin_sha256"]),
        _text(manifest["attestation_sha256"]),
    )
    for name, workload in workloads:
        rows: list[tuple[str, int | None, Revision]] = [("setup", None, source.base)]
        rows.extend(
            ("delete", i, e.request.target)
            for i, e in enumerate(workload.events)
            if isinstance(e, Delete) and e.request.prior != e.request.target
        )
        requests.extend(
            {
                "workload": name,
                "stage": stage,
                "event_index": i,
                "origin": _origin(source, revision, execution, raw),
                "represented_tokens": revision.retained_tokens,
            }
            for stage, i, revision in rows
        )
    return requests


def _prefix(first: object, second: object) -> bool:
    a, b = _arr(first), _arr(second)
    return len(a) <= len(b) and a == b[: len(a)]


def _operation_history(earlier: dict[str, object], later: dict[str, object]) -> None:
    _require(
        all(earlier[k] == later[k] for k in ("serial", "kind", "origin")),
        "operation-binding",
    )
    for key in ("windows_ns", "errors"):
        _require(_prefix(earlier[key], later[key]), "operation-prefix")
    before, after = _obj(earlier["copy"]), _obj(later["copy"])
    _require(_prefix(before["errors"], after["errors"]), "copy-error-prefix")
    for key in ("allocation_attempts", "peak_owned_bytes"):
        _require(_int(before[key]) <= _int(after[key]), "copy-monotonicity")
    for key in (
        "allocation_attempted_bytes",
        "allocated_bytes",
        "copy_attempted_bytes",
        "copy_confirmed_bytes",
    ):
        _subset(before[key], after[key])
    _subset(earlier["transferred_bytes"], later["transferred_bytes"])


def _validate_answer(value: object, event: Ask, index: int, plan: s.StudyPlan) -> None:
    answer = _obj(value, _ANSWER_KEYS)
    _require(_int(answer["event_index"]) == index)
    _require(
        answer["query_id"] == event.query.id
        and answer["query_digest"] == s._query_digest(event.query, plan.execution)
    )
    _require(answer["revision"] == event.revision.id)
    _require(answer["score"] is None, "scientific-score")
    _nullable_text(answer["unscorable_reason"])
    status = _enum(answer["output_status"], "complete partial unavailable")
    stop = _enum(
        answer["stop_reason"], "eos generation-bound decode-failed unavailable"
    )
    if status == "unavailable":
        _require(answer["tokens"] is None and stop == "unavailable")
        return
    tokens = _tokens(answer["tokens"])
    s._tokens(tokens, plan.execution.vocabulary_size, empty=status == "partial")
    _require(len(tokens) <= event.query.max_new_tokens)
    if status == "complete":
        _require(bool(tokens) and plan.execution.eos_id not in tokens[:-1])
        _require(
            stop
            == ("eos" if tokens[-1] == plan.execution.eos_id else "generation-bound")
        )
        _require(
            tokens[-1] == plan.execution.eos_id
            or len(tokens) == event.query.max_new_tokens
        )
    else:
        _require(stop == "decode-failed")


def _validate_treatments(
    result: dict[str, object],
    workloads: tuple[tuple[str, Workload], ...],
    source: SealedSource,
    plan: s.StudyPlan,
    requests: list[dict[str, object]],
    successful: set[int],
) -> set[str]:
    treatments = _rows(result["treatments"])
    _require(len(treatments) == len(workloads), "treatment-count")
    exceptions = _rows(result["exceptions"])
    unexpected = any(e["stage"] == "treatment" for e in exceptions)
    opened: set[str] = set()
    blocked = False
    for treatment, (name, workload) in zip(treatments, workloads, strict=True):
        _obj(treatment, _TREATMENT_KEYS)
        _require(treatment["id"] == name, "treatment-order")
        status = _enum(treatment["status"], "complete failed skipped")
        setup = _enum(treatment["setup_status"], "succeeded failed skipped")
        if blocked:
            _require(status == "skipped", "failure-latch")
        blocked |= status != "complete"
        _bool(treatment["workload_complete"])
        _bool(treatment["teardown_complete"])
        _nullable_error(treatment["primary_error"])
        _validate_errors(treatment["cleanup_errors"])
        all_attempts = _validate_attempts(treatment["setup_attempts"])
        all_attempts += _validate_attempts(treatment["teardown_attempts"])
        for key, window in (
            ("workload_cost", "workload"),
            ("teardown_cost", "teardown"),
            ("workload_plus_teardown", "workload-plus-teardown"),
        ):
            cost = _validate_cost(treatment[key], window)
            if cost["memory"] is not None:
                opened.add(name)
        wc, tc, combined = (
            _obj(treatment[k])
            for k in ("workload_cost", "teardown_cost", "workload_plus_teardown")
        )
        for key in (
            "wall_ns",
            "cpu_ns",
            "input_tokens",
            "emitted_tokens",
            "attempted_input_tokens",
        ):
            a, b = _nullable_int(wc[key]), _nullable_int(tc[key])
            expected = None if a is None or b is None else a + b
            _require(combined[key] == expected, "treatment-cost-arithmetic")
        rows = _rows(treatment["events"])
        _require(len(rows) == len(workload.events), "event-count")
        base = source.base.id
        actual: str | None = base if setup == "succeeded" else None
        if setup == "failed":
            first_actual = (
                rows[0]["accepted_before"] if rows else treatment["final_revision"]
            )
            _require(first_actual in (None, base))
            actual = cast(str | None, first_actual)
        skipped = False
        for i, (row, event) in enumerate(zip(rows, workload.events, strict=True)):
            _obj(row, _EVENT_KEYS)
            _require(_int(row["index"]) == i)
            kind = "delete" if isinstance(event, Delete) else "ask"
            _require(row["kind"] == kind)
            prior = (
                event.request.prior.id
                if isinstance(event, Delete)
                else event.revision.id
            )
            target = (
                event.request.target.id
                if isinstance(event, Delete)
                else event.revision.id
            )
            _require(
                row["requested_prior"] == prior and row["requested_target"] == target,
                "event-request",
            )
            outcome = _enum(
                row["outcome"], "accepted unchanged answered failed skipped"
            )
            adopted = _bool(row["adopted"])
            _enum(row["path"], "admission unchanged replay query unattempted")
            _nullable_error(row["error"])
            _validate_errors(row["cleanup_errors"])
            _nullable_text(row["skip_reason"])
            attempts = _validate_attempts(row["attempts"])
            all_attempts += attempts
            if outcome == "skipped":
                _require(row["path"] == "unattempted")
            elif isinstance(event, Ask):
                _require(row["path"] == "query")
            demand = next(
                (
                    j
                    for j, r in enumerate(requests)
                    if r["workload"] == name
                    and r["event_index"] == i
                    and r["stage"] == "delete"
                ),
                None,
            )
            if demand is not None:
                demand_status = requests[demand]["status"]
                if skipped or setup != "succeeded":
                    _require(
                        demand_status in ("skipped", "unattempted"),
                        "demand-after-failure",
                    )
                elif outcome == "skipped" and demand_status in ("complete", "failed"):
                    _require(
                        status == "failed" and unexpected,
                        "interrupted-demand",
                    )
            boundary = (
                outcome == "skipped"
                and not skipped
                and isinstance(event, Delete)
                and prior != target
                and actual == prior
                and row["accepted_before"] == target
                and row["accepted_after"] == target
                and status == "failed"
                and unexpected
                and demand is not None
                and demand in successful
                and requests[demand]["status"] == "complete"
            )
            if boundary:
                actual = target
            _require(row["accepted_before"] == actual, "accepted-before")
            if skipped or setup != "succeeded":
                _require(outcome == "skipped")
            if outcome == "skipped":
                skipped = True
                _require(not adopted and not attempts and row["answer"] is None)
            elif outcome == "failed":
                skipped = True
                _require(row["error"] is not None)
            else:
                _require(row["error"] is None and not row["cleanup_errors"])
            if isinstance(event, Delete):
                _require(row["answer"] is None and outcome != "answered")
                if adopted:
                    _require(
                        prior != target
                        and outcome in ("accepted", "failed")
                        and actual == prior
                    )
                    _require(
                        demand is not None
                        and requests[demand]["status"] == "complete"
                        and demand in successful
                    )
                    actual = target
                if outcome == "accepted":
                    _require(adopted)
                if outcome == "unchanged":
                    _require(prior == target == actual and not adopted)
            else:
                _require(not adopted and outcome not in ("accepted", "unchanged"))
                if row["answer"] is not None:
                    _validate_answer(row["answer"], event, i, plan)
                if outcome == "answered":
                    _require(
                        row["answer"] is not None
                        and _obj(row["answer"])["output_status"] == "complete"
                    )
            _require(row["accepted_after"] == actual, "accepted-after")
        ordinals = sorted(_int(a["ordinal"], 1) for a in all_attempts)
        _require(len(ordinals) == len(set(ordinals)), "attempt-duplicate")
        for attempt in all_attempts:
            if _obj(attempt["cost"])["memory"] is not None or (
                attempt["stage"] == "setup.scope" and attempt["outcome"] == "succeeded"
            ):
                opened.add(name)
        _require(treatment["final_revision"] == actual, "final-revision")
        if status == "complete":
            _require(
                setup == "succeeded"
                and treatment["workload_complete"] is True
                and treatment["teardown_complete"] is True
            )
            _require(
                treatment["primary_error"] is None and not treatment["cleanup_errors"]
            )
            _require(
                all(r["outcome"] in ("accepted", "unchanged", "answered") for r in rows)
            )
            _require(all(a["outcome"] == "succeeded" for a in all_attempts))
        elif status == "failed":
            _require(treatment["primary_error"] is not None)
        elif status == "skipped":
            _require(setup == "skipped" and actual is None and not all_attempts)
    return opened


def _validate_result(
    result: dict[str, object],
    manifest: dict[str, object],
    source: SealedSource,
    workloads: tuple[tuple[str, Workload], ...],
    plan: s.StudyPlan,
) -> None:
    _obj(result, _RESULT_KEYS)
    for key in (
        "mechanism",
        "mechanism_identity",
        "scientific_eligible",
        "source_id",
        "execution_pin_sha256",
        "attestation_sha256",
    ):
        _require(result[key] == manifest[key], "result-binding")
    _require(result["scientific_eligible"] is False)
    mrows = _rows(manifest["workloads"])
    _require(
        result["workload_digests"] == [[r["name"], r["workload_digest"]] for r in mrows]
    )
    _require(
        result["manifest_digests"]
        == [[r["name"], r["child_manifest_digest"]] for r in mrows]
    )
    status = _enum(result["status"], "complete failed")
    _bool(result["physical_closed"])
    _nullable_error(result["primary_error"])
    _validate_errors(result["cleanup_errors"])
    for exception in _arr(result["exceptions"]):
        _validate_exception(exception)
    _validate_cost(result["context_cost"], "cpu-context")
    _validate_cost(result["context_close_cost"], "cpu-context-close")
    expected_requests = _canonical_requests(manifest, source, workloads)
    allowed = {s._encode(r["origin"]) for r in expected_requests}
    requests = _rows(result["requests"])
    _require(len(requests) == len(expected_requests), "request-count")
    misses: dict[bytes, int] = {}
    published: list[object] = []
    failed_insert: list[int] = []
    for i, (row, expected) in enumerate(zip(requests, expected_requests, strict=True)):
        _obj(row, _REQUEST_KEYS)
        _require(all(row[k] == expected[k] for k in expected), "request-binding")
        _validate_origin(row["origin"], allowed)
        _int(row["represented_tokens"], 1)
        _nullable_int(row["event_index"])
        saved = _nullable_int(row["saved_by"])
        state = _enum(row["status"], "complete failed skipped unattempted")
        lookup = row["lookup"]
        _require(lookup is None or lookup in ("hit", "miss"))
        if state in ("skipped", "unattempted"):
            _require(lookup is None and saved is None)
        if state == "complete":
            _require(lookup in ("hit", "miss"))
        origin_key = s._encode(row["origin"])
        if lookup == "hit":
            _require(origin_key in misses, "hit-ancestry")
            if saved is not None:
                _require(saved == misses[origin_key] and saved < i, "saved-by")
            if state == "complete":
                _require(saved is not None, "saved-by")
        else:
            _require(saved is None)
        if state == "complete" and lookup == "miss":
            _require(origin_key not in misses, "duplicate-miss")
            misses[origin_key] = i
            published.append(row["origin"])
        if state == "failed" and lookup == "miss":
            failed_insert.append(i)
    actual_published = _arr(result["published_origins"])
    extra: int | None = None
    if actual_published != published:
        _require(
            len(actual_published) == len(published) + 1
            and actual_published[:-1] == published,
            "published-origins",
        )
        matches = [
            i for i in failed_insert if requests[i]["origin"] == actual_published[-1]
        ]
        _require(len(matches) == 1)
        extra = matches[0]
        _require(s._encode(actual_published[-1]) not in misses)
        _require(all(r["lookup"] is None for r in requests[extra + 1 :]))
        _require(
            status == "failed"
            and any(e["stage"] == "treatment" for e in _rows(result["exceptions"]))
        )
    for value in actual_published:
        _validate_origin(value, allowed)
    ledger = (
        None
        if result["context_ledger"] is None
        else _validate_ledger(result["context_ledger"], allowed, scope=False)
    )
    final_ops = [] if ledger is None else _rows(ledger["operations"])
    _require(
        [op["serial"] for op in final_ops] == list(range(len(final_ops))),
        "context-operation-order",
    )
    final_by_serial = {_int(op["serial"]): op for op in final_ops}
    histories: dict[int, list[dict[str, object]]] = {}
    owners: dict[int, str] = {}
    opened: set[str] = set()
    names = [name for name, _ in workloads]
    latest_memory: dict[str, dict[str, object]] = {}
    last_scope_ops: dict[str, set[int]] = {}
    latest_operations: dict[int, dict[str, object]] = {}
    latest_imports: dict[str, dict[str, object]] = {}

    def scope_record(
        name: str, imports: object, memory: object, *, chronological: bool
    ) -> None:
        _require(name in names)
        if imports is None and memory is None:
            return
        opened.add(name)
        if memory is not None:
            mem = _validate_memory(memory)
            if chronological and name in latest_memory:
                previous = latest_memory[name]
                _require(
                    previous["token_counts_exact"] is True
                    or mem["token_counts_exact"] is False,
                    "memory-exactness-latch",
                )
                for key in (
                    "peak_owned_bytes",
                    "input_tokens",
                    "attempted_input_tokens",
                    "emitted_tokens",
                    "logical_input_tokens",
                    "logical_attempted_input_tokens",
                    "preparation_input_tokens",
                    "preparation_attempted_input_tokens",
                    "preparation_wall_ns",
                    "preparation_reset_wall_ns",
                ):
                    _require(
                        _int(previous[key]) <= _int(mem[key]), "memory-monotonicity"
                    )
            if chronological:
                latest_memory[name] = mem
        if imports is not None:
            imp = _validate_ledger(imports, allowed, scope=True)
            if chronological and name in latest_imports:
                previous_imports = latest_imports[name]
                _require(
                    _int(previous_imports["peak_owned_bytes"])
                    <= _int(imp["peak_owned_bytes"]),
                    "import-peak-monotonicity",
                )
                _subset(previous_imports["transferred_bytes"], imp["transferred_bytes"])
            if chronological:
                latest_imports[name] = imp
            serials: set[int] = set()
            for op in _rows(imp["operations"]):
                serial = _int(op["serial"])
                _require(
                    serial not in owners or owners[serial] == name, "operation-owner"
                )
                owners[serial] = name
                histories.setdefault(serial, []).append(op)
                if chronological:
                    if serial in latest_operations:
                        _operation_history(latest_operations[serial], op)
                    latest_operations[serial] = op
                serials.add(serial)
            if chronological:
                _require(
                    last_scope_ops.get(name, set()) <= serials, "omitted-operation"
                )
                last_scope_ops[name] = serials

    observations = _rows(result["observations"])
    for obs in observations:
        _obj(obs, _OBSERVATION_KEYS)
        _require(_text(obs["stage"]) in _STAGES)
        _counts(obs["context_bytes"])
        _subset(obs["context_partial_bytes"], obs["context_bytes"])
        _int(obs["source_leases"])
        _int(obs["lent_copies"])
        scopes = _rows(obs["scopes"])
        scope_names = [_text(v["workload"]) for v in scopes]
        _require(len(scope_names) == len(set(scope_names)))
        _require(scope_names == [n for n in names if n in scope_names])
        for v in scopes:
            _obj(v, "workload memory imports")
            _require(v["memory"] is not None and v["imports"] is not None)
            scope_record(
                _text(v["workload"]), v["imports"], v["memory"], chronological=True
            )
        scope_state = sum(_int(_obj(v["memory"])["live_state_bytes"]) for v in scopes)
        readout = sum(_int(_obj(v["memory"])["live_readout_bytes"]) for v in scopes)
        shared = _int(obs["shared_weight_bytes"])
        _require(
            all(_obj(v["memory"])["shared_weight_bytes"] == shared for v in scopes)
        )
        _require(
            _int(obs["scope_state_bytes"]) == scope_state
            and _int(obs["scope_readout_bytes"]) == readout,
            "simultaneous-arithmetic",
        )
        mutable = scope_state + readout + sum(_counts(obs["context_bytes"]))
        _require(
            _int(obs["mutable_payload_bytes"]) == mutable
            and _int(obs["total_owned_bytes"]) == mutable + shared,
            "simultaneous-arithmetic",
        )
    peak = max((_int(v["total_owned_bytes"]) for v in observations), default=None)
    _require(
        _nullable_int(result["observed_peak_owned_bytes"]) == peak, "observed-peak"
    )
    scope_ledgers = _rows(result["scope_ledgers"])
    seen_scopes: list[str] = []
    total, exact = 0, True
    for row in scope_ledgers:
        _obj(row, _SCOPE_KEYS)
        name = _text(row["workload"])
        _require(name not in seen_scopes)
        seen_scopes.append(name)
        _require(_int(row["token_offset"]) == total, "token-offset")
        scope_record(name, row["imports"], row["final_memory"], chronological=False)
        attempted = _nullable_int(row["final_attempted_input_tokens"])
        if attempted is not None:
            _require(
                row["final_memory"] is not None
                and _obj(row["final_memory"])["attempted_input_tokens"] == attempted
            )
            total += attempted
        else:
            exact = False
        exact &= (
            row["final_memory"] is not None
            and _obj(row["final_memory"])["token_counts_exact"] is True
        )
    _require(seen_scopes == [n for n in names if n in seen_scopes])
    if ledger is None:
        _require(
            status == "failed" and result["physical_closed"] is False,
            "missing-context-ledger",
        )
        for serial, samples in histories.items():
            final_by_serial[serial] = max(
                samples, key=lambda op: len(_arr(op["windows_ns"]))
            )
        final_ops = [final_by_serial[key] for key in sorted(final_by_serial)]
    for serial, samples in histories.items():
        _require(serial in final_by_serial, "omitted-final-operation")
        final = final_by_serial[serial]
        for sample in samples:
            _operation_history(sample, final)
        ordered = sorted(
            samples,
            key=lambda op: (
                len(_arr(op["windows_ns"])),
                len(_arr(op["errors"])),
                len(_arr(_obj(op["copy"])["errors"])),
                _int(_obj(op["copy"])["allocation_attempts"]),
                sum(_counts(_obj(op["copy"])["allocated_bytes"])),
            ),
        )
        for a, b in zip(ordered, ordered[1:], strict=False):
            _operation_history(a, b)
    successful: set[int] = set()
    used: set[int] = set()
    previous_request = -1
    for op in final_ops:
        serial = _int(op["serial"])
        _require(serial in owners, "unknown-operation-custody")
        matching = [
            i
            for i, r in enumerate(requests)
            if r["workload"] == owners[serial]
            and r["origin"] == op["origin"]
            and r["lookup"] == ("miss" if op["kind"] == "save" else "hit")
        ]
        _require(len(matching) == 1 and matching[0] not in used, "operation-request")
        i = matching[0]
        _require(i > previous_request, "operation-request-order")
        previous_request = i
        used.add(i)
        windows = [v[0] for v in map(_arr, _arr(op["windows_ns"]))]
        samples = [op, *histories.get(serial, [])]
        cleanup_only = all(
            _obj(e)["stage"]
            in ("release", "release-completion", "close", "post-close-observation")
            for e in _arr(op["errors"])
        )
        saved_success = (
            op["kind"] == "save"
            and "save" in windows
            and (
                any(sample["status"] in ("ready", "released") for sample in samples)
                or op["status"] == "failed"
                and bool(op["errors"])
                and cleanup_only
            )
        )
        import_success = (
            op["kind"] == "import"
            and "import" in windows
            and (
                any(sample["status"] == "moved" for sample in samples)
                or sum(_counts(op["transferred_bytes"])) > 0
            )
        )
        if saved_success or import_success:
            copied = _obj(op["copy"])
            allocated = _counts(copied["allocated_bytes"])
            _require(
                all(size > 0 for size in allocated)
                and allocated
                == _counts(copied["allocation_attempted_bytes"])
                == _counts(copied["copy_attempted_bytes"])
                == _counts(copied["copy_confirmed_bytes"])
                and _counts(copied["copy_unknown_bytes"]) == (0, 0),
                "successful-copy-evidence",
            )
            if import_success:
                _require(
                    _counts(op["transferred_bytes"]) == allocated,
                    "successful-import-transfer",
                )
            successful.add(i)
    _require(
        all(
            i in successful for i, r in enumerate(requests) if r["status"] == "complete"
        ),
        "complete-demand-operation",
    )
    if extra is not None:
        _require(
            extra in successful and requests[extra]["lookup"] == "miss",
            "failed-insertion-operation",
        )
    opened |= _validate_treatments(
        result, workloads, source, plan, requests, successful
    )
    cumulative_fields = (
        "input_tokens",
        "attempted_input_tokens",
        "emitted_tokens",
        "logical_input_tokens",
        "logical_attempted_input_tokens",
        "preparation_input_tokens",
        "preparation_attempted_input_tokens",
        "preparation_wall_ns",
        "preparation_reset_wall_ns",
    )
    for row in scope_ledgers:
        if row["final_memory"] is None:
            continue
        name, final_memory = _text(row["workload"]), _obj(row["final_memory"])
        memories = [
            _obj(scope["memory"])
            for observation in observations
            for scope in _rows(observation["scopes"])
            if scope["workload"] == name
        ]
        treatment = next(t for t in _rows(result["treatments"]) if t["id"] == name)
        costs = [
            _obj(treatment[key])
            for key in ("workload_cost", "teardown_cost", "workload_plus_teardown")
        ]
        attempts = [
            *(_rows(treatment["setup_attempts"])),
            *(_rows(treatment["teardown_attempts"])),
        ]
        attempts.extend(
            attempt
            for event in _rows(treatment["events"])
            for attempt in _rows(event["attempts"])
        )
        costs.extend(_obj(attempt["cost"]) for attempt in attempts)
        memories.extend(
            _obj(cost["memory"]) for cost in costs if cost["memory"] is not None
        )
        _require(
            final_memory["token_counts_exact"] is False
            or all(memory["token_counts_exact"] is True for memory in memories),
            "final-memory-exactness",
        )
        _require(
            all(
                _int(memory[field]) <= _int(final_memory[field])
                for memory in memories
                for field in cumulative_fields
            ),
            "final-memory-counters",
        )
    for name in opened:
        name_requests = [r for r in requests if r["workload"] == name]
        _require(bool(name_requests))
    for treatment, (name, _) in zip(
        _rows(result["treatments"]), workloads, strict=True
    ):
        setup_request = next(
            r for r in requests if r["workload"] == name and r["stage"] == "setup"
        )
        if (
            treatment["setup_status"] == "succeeded"
            or treatment["final_revision"] is not None
        ):
            _require(setup_request["status"] == "complete", "setup-demand")
        if treatment["status"] == "skipped":
            _require(
                all(
                    r["status"] in ("skipped", "unattempted")
                    for r in requests
                    if r["workload"] == name
                )
            )
    exact &= opened <= set(seen_scopes)
    _require(
        _int(result["observed_attempted_input_lower_bound"]) == total,
        "attempted-lower-bound",
    )
    aggregate = _nullable_int(result["attempted_input_tokens"])
    if aggregate is not None:
        _require(exact and aggregate == total, "attempted-total")
    if not exact:
        _require(aggregate is None and status == "failed")
    if result["physical_closed"]:
        _require(ledger is not None and ledger["closed"] is True, "physical-closure")
        assert ledger is not None
        _require(
            _counts(ledger["live_bytes"]) == _counts(ledger["partial_bytes"]) == (0, 0)
        )
        _require(ledger["source_leases"] == ledger["lent_copies"] == 0)
        _require(all(_zero_copy(op["copy"]) for op in final_ops))
        _require(
            bool(observations) and observations[-1]["stage"] == "cpu-context.closed",
            "final-closure-observation",
        )
        final_obs = observations[-1]
        _require(
            _counts(final_obs["context_bytes"])
            == _counts(final_obs["context_partial_bytes"])
            == (0, 0)
        )
        _require(final_obs["source_leases"] == final_obs["lent_copies"] == 0)
        scopes = _rows(final_obs["scopes"])
        _require(
            {_text(v["workload"]) for v in scopes} == opened, "closed-scope-coverage"
        )
        for v in scopes:
            imp, mem = _obj(v["imports"]), _obj(v["memory"])
            _require(
                imp["closed"] is True
                and _counts(imp["live_bytes"])
                == _counts(imp["partial_bytes"])
                == (0, 0)
            )
            _require(
                mem["live_states"]
                == mem["live_state_bytes"]
                == mem["live_readout_bytes"]
                == 0
            )
            _require(all(_zero_copy(op["copy"]) for op in _rows(imp["operations"])))
            _require(
                {_int(op["serial"]) for op in _rows(imp["operations"])}
                == {
                    serial for serial, owner in owners.items() if owner == v["workload"]
                },
                "final-scope-operations",
            )
    if status == "complete":
        _require(result["physical_closed"] is True and aggregate is not None)
        _require(
            result["primary_error"] is None
            and not result["cleanup_errors"]
            and not result["exceptions"]
        )
        _require(all(t["status"] == "complete" for t in _rows(result["treatments"])))
        _require(all(r["status"] == "complete" for r in requests))
        _require(ledger is not None and not ledger["errors"])
        _require(
            all(
                op["status"] == ("released" if op["kind"] == "save" else "moved")
                and not op["errors"]
                and not _obj(op["copy"])["errors"]
                for op in final_ops
            ),
            "complete-operation-status",
        )
    else:
        _require(result["primary_error"] is not None, "failed-runtime-error")


def _scope_bindings(manifest: dict[str, object]) -> list[dict[str, object]]:
    return [
        {
            "mechanism_identity": manifest["mechanism_identity"],
            "ordinal": i,
            "name": row["name"],
            "workload_digest": row["workload_digest"],
            "child_manifest_digest": row["child_manifest_digest"],
        }
        for i, row in enumerate(_rows(manifest["workloads"]))
    ]


def _validate_payloads(
    manifest_bytes: bytes, attestation: bytes, report_bytes: bytes
) -> dict[str, object]:
    manifest = _load(manifest_bytes)
    _obj(
        manifest,
        "schema_version mechanism scientific_eligible source source_id plan execution_pin_sha256 attestation_sha256 workloads mechanism_identity",
    )
    _require(
        manifest["schema_version"] == MANIFEST_SCHEMA
        and manifest["mechanism"] == MECHANISM
        and manifest["scientific_eligible"] is False
    )
    source, plan = _source(manifest["source"]), _plan(manifest["plan"])
    workloads: list[tuple[str, Workload]] = []
    for row in _rows(manifest["workloads"]):
        _obj(row, "name workload workload_digest child_manifest child_manifest_digest")
        workloads.append((_text(row["name"]), _workload(row["workload"], source)))
    expected = _manifest(source, tuple(workloads), plan, attestation)
    _require(s._encode(manifest) == s._encode(expected), "manifest-binding")
    report = _load(report_bytes)
    _obj(
        report,
        "schema_version mechanism scientific_eligible mechanism_identity scope_bindings timing result",
    )
    _require(
        report["schema_version"] == REPORT_SCHEMA
        and report["mechanism"] == MECHANISM
        and report["scientific_eligible"] is False
    )
    _require(report["mechanism_identity"] == manifest["mechanism_identity"])
    _require(
        s._encode(report["scope_bindings"]) == s._encode(_scope_bindings(manifest)),
        "scope-binding",
    )
    _require(report["timing"] == _TIMING, "timing-contract")
    _validate_result(_obj(report["result"]), manifest, source, tuple(workloads), plan)
    return manifest


def _identity_object(value: ByteIdentity) -> dict[str, object]:
    return {"bytes": value.bytes, "sha256": value.sha256}


def _index(
    manifest: dict[str, object],
    identities: tuple[ByteIdentity, ...],
    decoded: ByteIdentity,
) -> bytes:
    entries: list[dict[str, object]] = []
    for name, identity in zip(
        (*_NAMES[:3], _TERMINAL), identities[:3] + (identities[4],), strict=True
    ):
        row: dict[str, object] = {
            "path": name,
            "encoding": "emend-artifact-v1" if name == "report.emend" else "raw",
            **_identity_object(identity),
        }
        if name == "report.emend":
            row["decoded"] = _identity_object(decoded)
        entries.append(row)
    return s._encode(
        {
            "schema_version": INDEX_SCHEMA,
            "mechanism": MECHANISM,
            "scientific_eligible": False,
            "mechanism_identity": manifest["mechanism_identity"],
            "publication_boundary": "payloads-and-index",
            "files": entries,
        }
    )


def _reservation(payloads: tuple[bytes, ...]) -> int:
    prior, peak = 0, 0
    for payload in payloads:
        peak = max(peak, prior + 2 * len(payload))
        prior += len(payload)
    return TERMINAL_BYTES + peak


def _limits(stored: int, decoded: int) -> tuple[int, int]:
    return _int(stored, 1), min(_int(decoded, 1), DECODED_LIMIT)


def _invalid(
    error: BaseException, result: _CpuContextResult | None
) -> CpuSnapshotProfileError:
    category = (
        "recursion"
        if isinstance(error, RecursionError)
        else error.category
        if isinstance(error, CpuSnapshotProfileError)
        else "structure-or-io"
    )
    return CpuSnapshotProfileError(category, result=result, original=error)


def prepare_cpu_snapshot_artifacts(
    *,
    source: SealedSource,
    workloads: tuple[tuple[str, Workload], ...],
    plan: s.StudyPlan,
    attestation: bytes,
    result: _CpuContextResult,
    stored_limit: int,
    decoded_limit: int,
) -> PreparedCpuSnapshotArtifacts:
    """Form and verify all finite bytes before any output store exists."""
    try:
        stored_limit, decoded_limit = _limits(stored_limit, decoded_limit)
        manifest = _manifest(source, workloads, plan, attestation)
        manifest_bytes = s._encode(manifest)
        report = s._encode(
            {
                "schema_version": REPORT_SCHEMA,
                "mechanism": MECHANISM,
                "scientific_eligible": False,
                "mechanism_identity": manifest["mechanism_identity"],
                "scope_bindings": _scope_bindings(manifest),
                "timing": _TIMING,
                "result": _result(result),
            }
        )
        _require(len(report) <= decoded_limit, "decoded-limit")
        _validate_payloads(manifest_bytes, attestation, report)
        encoded = codec.encode_artifact(
            report, stored_limit=stored_limit, decoded_limit=decoded_limit
        )
        _require(
            codec.decode_artifact(
                encoded, stored_limit=stored_limit, decoded_limit=decoded_limit
            )
            == report,
            "codec-roundtrip",
        )
        decoded = _identity(report)
        ids = tuple(
            _identity(p)
            for p in (manifest_bytes, attestation, encoded, b"", b" " * TERMINAL_BYTES)
        )
        index = _index(manifest, ids, decoded)
        _require(len(index) <= INDEX_LIMIT, "index-limit")
        identities = (*ids[:3], _identity(index), ids[4])
        peak = _reservation((manifest_bytes, attestation, encoded, index))
        _require(peak <= stored_limit, "stored-limit")
        return PreparedCpuSnapshotArtifacts(
            manifest_bytes,
            attestation,
            report,
            encoded,
            index,
            identities,
            decoded,
            peak,
            REQUIRED_ENTRIES,
            stored_limit,
            decoded_limit,
            result,
        )
    except BaseException as error:
        raise _invalid(error, result) from error


def _validate_prepared(
    prepared: PreparedCpuSnapshotArtifacts, total_limit: int
) -> None:
    _require(type(prepared) is PreparedCpuSnapshotArtifacts, "prepared-type")
    stored, decoded = _limits(prepared.stored_limit, prepared.decoded_limit)
    _require(decoded == prepared.decoded_limit)
    manifest = _validate_payloads(
        prepared.manifest, prepared.attestation, prepared.report
    )
    _require(
        s._encode(_result(prepared.result))
        == s._encode(_load(prepared.report)["result"]),
        "prepared-result",
    )
    payloads = (
        prepared.manifest,
        prepared.attestation,
        prepared.encoded_report,
        prepared.index,
    )
    expected = tuple(_identity(p) for p in (*payloads, b" " * TERMINAL_BYTES))
    _require(type(prepared.identities) is tuple and len(prepared.identities) == 5)
    _require(all(type(i) is ByteIdentity for i in prepared.identities))
    _require(
        prepared.identities == expected
        and type(prepared.decoded_identity) is ByteIdentity
        and prepared.decoded_identity == _identity(prepared.report),
        "prepared-identity",
    )
    _require(
        codec.decode_artifact(
            prepared.encoded_report, stored_limit=stored, decoded_limit=decoded
        )
        == prepared.report
    )
    _require(
        prepared.index == _index(manifest, expected, prepared.decoded_identity)
        and len(prepared.index) <= INDEX_LIMIT,
        "prepared-index",
    )
    _require(
        _int(prepared.required_peak_bytes, 1) == _reservation(payloads), "reservation"
    )
    _require(_int(prepared.required_entries, 1) == REQUIRED_ENTRIES, "entries")
    _require(
        prepared.required_peak_bytes <= stored
        and prepared.required_peak_bytes <= _int(total_limit, 1),
        "capacity",
    )


def publish_cpu_snapshot_artifacts(
    prepared: PreparedCpuSnapshotArtifacts,
    *,
    output: Path,
    total_limit: int,
) -> CpuSnapshotPublication:
    """Publish exact prepared bytes, then attempt every owned descriptor close."""
    store: ArtifactStore | None = None
    causes: list[BaseException] = []
    files: list[FileIdentity] = []
    published = closed = False
    try:
        _validate_prepared(prepared, total_limit)
        output = _absolute_path(output, "CPU snapshot output")
        store = ArtifactStore.create_output(
            output=output,
            total_limit=total_limit,
            terminal_bytes=TERMINAL_BYTES,
            max_entries=prepared.required_entries,
        )
        terminal = FileIdentity(str(output / _TERMINAL), prepared.identities[4])
        files.append(terminal)
        for i, (name, payload) in enumerate(
            zip(
                _NAMES,
                (
                    prepared.manifest,
                    prepared.attestation,
                    prepared.encoded_report,
                    prepared.index,
                ),
                strict=True,
            )
        ):
            if name == "index.json":
                _require(
                    store.inventory().files
                    == tuple(sorted(files, key=lambda f: f.path)),
                    "publication-inventory",
                )
            receipt = store.publish_raw(name, payload, stored_limit=len(payload))
            expected = FileIdentity(str(output / name), prepared.identities[i])
            _require(receipt == expected, "publication-identity")
            files.append(receipt)
            if name == "index.json":
                published = True
        _require(
            store.inventory().files == tuple(sorted(files, key=lambda f: f.path)),
            "publication-inventory",
        )
    except BaseException as error:
        causes.append(error)
        if store is not None:
            files = [file for file in files if Path(file.path).name != _TERMINAL]
            try:
                files.append(store.terminal(s._terminal_reason(error)))
            except BaseException as failure:
                causes.append(failure)
    finally:
        if store is not None:
            try:
                store.close()
                closed = True
            except BaseException as failure:
                causes.append(failure)
    publication = CpuSnapshotPublication(
        prepared, tuple(sorted(files, key=lambda f: f.path)), published, closed
    )
    if causes:
        raise CpuSnapshotPublicationError(publication, tuple(causes)) from causes[0]
    return publication


def _receipt(value: object) -> ByteIdentity:
    item = _obj(value, "bytes sha256")
    return ByteIdentity(_int(item["bytes"]), _digest(item["sha256"]))


def read_cpu_snapshot_artifacts(
    index: Path, *, stored_limit: int, decoded_limit: int
) -> CpuSnapshotArtifacts:
    """Read verified diagnostic bytes and physical identities, without admission I/O."""
    try:
        stored_limit, decoded_limit = _limits(stored_limit, decoded_limit)
        index = _absolute_path(index, "CPU snapshot index")
        _require(index.name == "index.json", "index-name")
        raw_index = _raw_bytes(index, min(stored_limit, INDEX_LIMIT))
        item = _load(raw_index)
        _obj(
            item,
            "schema_version mechanism scientific_eligible mechanism_identity publication_boundary files",
        )
        _require(
            item["schema_version"] == INDEX_SCHEMA
            and item["mechanism"] == MECHANISM
            and item["scientific_eligible"] is False
        )
        _digest(item["mechanism_identity"])
        _require(item["publication_boundary"] == "payloads-and-index")
        entries = _rows(item["files"])
        _require(len(entries) == 4)
        identities: dict[str, ByteIdentity] = {}
        decoded: ByteIdentity | None = None
        for row, expected_name in zip(entries, (*_NAMES[:3], _TERMINAL), strict=True):
            _obj(
                row,
                "path encoding bytes sha256 decoded"
                if expected_name == "report.emend"
                else "path encoding bytes sha256",
            )
            _require(row["path"] == expected_name, "index-path")
            _require(
                row["encoding"]
                == ("emend-artifact-v1" if expected_name == "report.emend" else "raw")
            )
            identity = _receipt({"bytes": row["bytes"], "sha256": row["sha256"]})
            identities[expected_name] = identity
            if expected_name == "report.emend":
                decoded = _receipt(row["decoded"])
                _require(decoded.bytes <= decoded_limit, "decoded-limit")
        _require(
            len(raw_index) + sum(v.bytes for v in identities.values()) <= stored_limit,
            "stored-limit",
        )
        _require(
            identities[_TERMINAL] == _identity(b" " * TERMINAL_BYTES),
            "terminal-identity",
        )
        manifest = _raw_bytes(
            index.parent / _NAMES[0],
            min(stored_limit, identities[_NAMES[0]].bytes),
            identities[_NAMES[0]],
        )
        attestation = _raw_bytes(
            index.parent / _NAMES[1],
            min(stored_limit, identities[_NAMES[1]].bytes),
            identities[_NAMES[1]],
        )
        terminal = _raw_bytes(
            index.parent / _TERMINAL, TERMINAL_BYTES, identities[_TERMINAL]
        )
        _require(terminal == b" " * TERMINAL_BYTES, "incomplete-terminal")
        assert decoded is not None
        receipt = StoredArtifact(
            str(index.parent / "report.emend"),
            "emend-artifact-v1",
            identities["report.emend"],
            decoded,
        )
        report = read_stored_artifact(
            receipt,
            stored_limit=identities["report.emend"].bytes,
            decoded_limit=decoded_limit,
        )
        verified = _validate_payloads(manifest, attestation, report)
        _require(
            item["mechanism_identity"] == verified["mechanism_identity"], "index-parent"
        )
        files = [
            FileIdentity(str(index.parent / name), identity)
            for name, identity in identities.items()
        ]
        files.append(FileIdentity(str(index), _identity(raw_index)))
        return CpuSnapshotArtifacts(
            manifest,
            attestation,
            report,
            raw_index,
            tuple(sorted(files, key=lambda f: f.path)),
            receipt,
        )
    except BaseException as error:
        raise _invalid(error, None) from error
