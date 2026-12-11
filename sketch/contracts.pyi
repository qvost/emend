"""Proposed declarations only. This is not an importable implementation package.

Public declarations describe context.py and study.py. Underscored declarations
describe private study.py, methods.py and backend.py. A later implementation
separates those files with imports pointing toward context. One private runtime
owns all complete states for each treatment. Adapters borrow factual observations
and return proposal values, never complete states or storage controls.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NewType, Protocol, TypeAlias

RecordId = NewType("RecordId", str)
SourceId = NewType("SourceId", str)
RevisionId = NewType("RevisionId", str)
Digest = NewType("Digest", str)
TokenIds: TypeAlias = tuple[int, ...]


@dataclass(frozen=True)
class TokenizationPin:
    artifact: Digest
    options: Digest
    policy: Literal["piecewise-record-blocks-v1", "original-token-boundaries-v1"]
    bos_id: int


@dataclass(frozen=True)
class ExecutionPin:
    model_id: str
    weight_revision: str
    source_revision: str
    configuration: Digest
    tokenization: TokenizationPin
    resolved_environment: Digest
    numerical_policy: Digest


@dataclass(frozen=True)
class TokenRecord:
    id: RecordId
    tokens: TokenIds  # Includes this record's owned separator.


@dataclass(frozen=True)
class Revision:
    source: SourceId
    id: RevisionId
    deleted: frozenset[RecordId]
    retained_tokens: int


@dataclass(frozen=True)
class DeletionRequest:
    prior: Revision
    target: Revision
    requested: frozenset[RecordId]


class SealedSource:
    @classmethod
    def seal(cls, *, prefix: TokenIds, records: tuple[TokenRecord, ...],
             tokenization: TokenizationPin) -> SealedSource:
        """Validate stable IDs, BOS, tokens and record ownership; seal original IDs."""
        ...
    @property
    def id(self) -> SourceId: ...
    @property
    def base(self) -> Revision: ...
    def delete(self, prior: Revision, records: frozenset[RecordId]) -> DeletionRequest:
        """Pure planning. Derive the cumulative set and cursor, never alter a model.

        Unknown IDs and foreign revisions fail. Repeating a deletion preserves
        revision identity. Runtime admission repeats validation under measurement.
        """
        ...


@dataclass(frozen=True)
class Query:
    id: str
    tokens: TokenIds
    max_new_tokens: int


@dataclass(frozen=True)
class Delete:
    request: DeletionRequest


@dataclass(frozen=True)
class Ask:
    revision: Revision
    query: Query


Event: TypeAlias = Delete | Ask


@dataclass(frozen=True)
class Workload:
    events: tuple[Event, ...]  # One serial chain; alternative orders use new runs.


@dataclass(frozen=True)
class ObservationPolicy:
    digest: Digest
    bytes_per_record: int  # Payload, indices, scales and provenance all count.
    max_records: int
    access: Literal["original-state-and-all-factual-record-descriptors-v1"]


@dataclass(frozen=True)
class RepairArtifact:
    digest: Digest
    execution: ExecutionPin
    observation: ObservationPolicy
    recurrent_rank: int
    convolution_policy: Literal["dense-residual-all-buffers-v1"]
    calibration: Digest


@dataclass(frozen=True)
class FullReplay:
    """Exact retained-ID treatment. Original read and every replay are charged."""
    ...


@dataclass(frozen=True)
class LearnedJoint:
    artifact: RepairArtifact


MethodPlan: TypeAlias = FullReplay | LearnedJoint


@dataclass(frozen=True)
class ReferenceAnswer:
    """Evaluator-only target. The same query can have different revision answers."""
    revision: RevisionId
    query_id: str
    tokens: TokenIds
    interpreter_answer: str


@dataclass(frozen=True)
class EvaluationPlan:
    references: tuple[ReferenceAnswer, ...]
    split_manifest: Digest
    interpreter_policy: Digest
    numeric_tolerances: Digest


@dataclass(frozen=True)
class ResourceLimits:
    host_peak_bytes: int
    device_peak_bytes: int
    retained_artifact_bytes: int
    max_total_consumed_tokens: int


@dataclass(frozen=True)
class StudyPlan:
    execution: ExecutionPin
    evaluation: EvaluationPlan  # Never passed to a method adapter.
    resources: ResourceLimits
    measurement_policy: Digest
    failure_policy: Digest
    fallback_policy: Digest
    output: Path


@dataclass(frozen=True)
class RuntimeCost:
    wall_ns: int
    cpu_ns: int
    gpu_ns: int | None  # None means unmeasured, never a claimed zero cost.
    persistent_host_bytes: int
    persistent_device_bytes: int
    peak_host_bytes: int
    peak_device_bytes: int
    descriptor_bytes: int
    stored_token_bytes: int
    checkpoint_bytes: int
    frozen_weight_bytes: int
    repair_weight_bytes: int
    # Sum non-overlapping time rows. Memory peaks combine by maximum, not sum.


@dataclass(frozen=True)
class StudyReport:
    manifest: Digest
    artifacts: Path
    complete_treatments: int
    failed_treatments: int
    evaluation_overhead: RuntimeCost


def run_study(*, source: SealedSource, workload: Workload, plan: StudyPlan,
              methods: tuple[MethodPlan, ...]) -> StudyReport:
    """Execute independent treatments; own acceptance, queries, timing and scoring.

    Construct one private state-owning runtime per treatment. Verify each request's
    prior revision before proposal. Failed edits preserve the preceding accepted
    state; dependent events become explicit skipped results. Retain all attempts
    and partial cost. Close runtime scopes on success, failure and setup errors.
    Teacher work is separate from runtime fallback and contributes to actual peak
    evaluation memory. Query and answer tokens only consume scratch branches.
    """
    ...


class _Snapshot:
    """Runtime-owned immutable complete state. Backend performs storage operations."""
    @property
    def cursor(self) -> int: ...
    @property
    def tensor_bytes(self) -> int: ...


class _Scratch:
    """Runtime-owned branch. All tensors and metadata are independent of parent."""
    ...


class _BorrowedSnapshot:
    """Read access during proposal only. No transfer, release or retained aliases.

    This distinct type prevents accidental calls to backend mutation controls.
    Python conventions cannot enforce tensor immutability or borrow lifetimes.
    Model-specific tensor feature access is not expanded in this ownership sketch.
    """
    @property
    def cursor(self) -> int: ...
    @property
    def tensor_bytes(self) -> int: ...


class _Correction:
    """Residual values. Return transfers ownership; adapter retains no aliases."""
    ...


class _RepairGraph:
    """Runtime-owned injected state retaining gradients into repair parameters."""
    ...


class _TeacherState:
    """Runtime-owned evaluator target. It is not a factual observation type."""
    ...


@dataclass(frozen=True)
class _Descriptor:
    source: SourceId
    record: RecordId
    original_start: int
    original_stop: int
    capture_policy: Digest
    payload: bytes


@dataclass(frozen=True)
class _BaseObservation:
    source: SourceId
    original: _BorrowedSnapshot
    descriptors: tuple[_Descriptor, ...]
    # No token source, questions, reference answers or record-free teacher values.


@dataclass(frozen=True)
class _CorrectionProposal:
    revision: Revision
    correction: _Correction
    deployable_score: float | None


@dataclass(frozen=True)
class _ReplayProposal:
    revision: Revision


_Proposal: TypeAlias = _CorrectionProposal | _ReplayProposal


@dataclass(frozen=True)
class _MethodFailure:
    kind: Literal["capture", "incompatible", "budget", "nonfinite", "oom", "backend",
                  "validation", "query", "cleanup", "closed"]
    detail: str


class _BoundMethod(Protocol):
    @property
    def observation_policy(self) -> ObservationPolicy | None:
        """None for replay. Runtime performs capture under the selected policy."""
        ...
    def propose(self, target: Revision, *,
                base: _BaseObservation | None) -> _Proposal | _MethodFailure:
        """Return values only. Learned repair requires a borrowed factual base.

        Predict from the unchanged original and complete target deletion set.
        Replay receives no observation and requests its target revision only.
        No backend, query, teacher, allocation or release controls are supplied.
        """
        ...
    def close(self) -> None:
        """Idempotently release method resources, never runtime-owned states."""
        ...


@dataclass(frozen=True)
class _EditAccepted:
    revision: Revision
    path: Literal["unchanged", "repair", "replay", "fallback"]


class _TreatmentRuntime:
    """Private state owner in study.py. Study never receives raw state handles.

    A treatment scope owns original, accepted, candidate, scratch and evaluator
    states. Backend tracks allocations within that scope. Adapters only borrow.
    Setup failures clean partial storage and initialized method resources.
    """
    @property
    def revision(self) -> Revision: ...
    def delete(self, request: DeletionRequest) -> _EditAccepted | _MethodFailure:
        """Keep prior live, materialize separately, validate, then adopt or dispose.

        No-op keeps identical accepted storage without calling the adapter.
        Failed repair leaves prior usable; fallback creates another candidate.
        Successful adoption releases the superseded state unless it is original.
        Every proposal uses the unchanged original anchor, with measured costs.
        Cleanup failure after adoption preserves the new revision and stops the
        treatment. Report its actual accepted revision; never claim rollback.
        """
        ...
    def answer(self, revision: Revision, query: Query) -> TokenIds | _MethodFailure:
        """Validate revision; deep fork; decode; release scratch even after error."""
        ...
    def close(self) -> None:
        """Idempotent teardown. Drop proposals and borrows, close adapter, free states.

        Attempt every cleanup even if adapter close fails. Preserve the primary
        error and record cleanup failures. No calls except close after teardown.
        """
        ...


class _StateBackend:
    """Private treatment-scoped storage implementation controlled by its runtime.

    Register allocations before fallible work. Clean partial allocations on error,
    even before returning a handle. Foreign and released handles fail. Adapters
    never receive this object. No generic multi-backend registry is planned.
    """
    def replay(self, tokens: TokenIds) -> _Snapshot: ...
    def capture(self, source: SealedSource, policy: ObservationPolicy) -> _Snapshot:
        """Capture one factual row and retain its bounded descriptor table.

        Both belong to the runtime scope. No per-record shadow execution.
        """
        ...
    def borrow(self, original: _Snapshot, *, policy: ObservationPolicy) -> _BaseObservation:
        """Borrow runtime-owned original and descriptors for one proposal call."""
        ...
    def inject(self, base: _Snapshot, correction: _Correction, *,
               retained_tokens: int) -> _Snapshot:
        """New detached storage, all fields/dtypes/cursors, no mutation of base."""
        ...
    def inject_training(self, base: _Snapshot, correction: _Correction, *,
                        retained_tokens: int) -> _RepairGraph:
        """Preserve the graph through recurrent and convolution residuals."""
        ...
    def fork(self, state: _Snapshot) -> _Scratch:
        """Recursive clones and fresh cache objects; legacy conversion is shallow."""
        ...
    def validate(self, state: _Snapshot, *, retained_tokens: int) -> None: ...
    def answer(self, state: _Scratch, query: Query) -> TokenIds:
        """Consume mutable scratch contents. Runtime still owns its cleanup."""
        ...
    def release(self, state: _Snapshot | _Scratch | _RepairGraph | _TeacherState) -> None:
        """Idempotently release owned storage; backend close catches missed handles."""
        ...
    def close(self) -> None:
        """Release all tracked state, descriptors and partial allocations once.

        Attempt every release and report failures. Reserved allocator memory and
        outstanding device work are distinct from live owned tensor storage.
        """
        ...


# Later training readouts belong to backend.py and learning.py. They freeze base
# weights, preserve injected-state gradients, and use chunk plus supported conv
# autograd. Fused recurrent backward is unavailable. The inference adapter never
# receives a training teacher or EvaluationPlan. Strict type and import checks
# are future implementation checks, not evidence supplied by this declaration.
