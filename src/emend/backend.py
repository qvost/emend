"""Pinned FLA inference and treatment-scoped complete state storage.

Import this optional module explicitly. The core context package has no tensor
runtime dependency. Only a private study runtime should receive StateBackend.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import torch
from torch import Tensor

from ._replay_origin import ReplayOrigin, token_digest
from ._snapshot_tensors import (
    ByteCounts,
    CopyFailure,
    CopyLedger,
    CopyOwner,
    ReadyCopy,
    SourceView,
    _interval,
    _overlap,
    _Record,
    _safe_error_text,
    _storage_counts,
)
from ._snapshot_tensors import _validate as _validate_snapshot
from .context import Revision, RevisionId, SealedSource, TokenIds

if TYPE_CHECKING:
    from fla.models.cache_utils import Cache

    from .context import Query

MODEL_ID = "linear-moe-hub/Gated-Deltanet-340M"
MODEL_REVISION = "c83bdada453cde56932f37be71338df22ca29b7d"
FLA_REVISION = "fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5"
WEIGHTS_SHA256 = "f599714aff09f07efce88afc4c327806c8d7082ccc4469ff4d1d1a2e707bf4f9"
CONFIG_SHA256 = "3998b15602d817966e3e7756042665fd37abc396115f3da5ecc733ddd3c37377"
TOKENIZER_SHA256 = "a2699839c243202a04a90537576fc719283f638e90fe80feb469888275289575"
CONVERSION_POLICY = "packed-gate-up-rows-and-unused-D-v1"
MLP_PARENT = "9cf5402dafe9501086ac30482479d4cf22f05c9a"
D_PARENT = "be6f0015569f1a818e5ab7e31052242ee99abed1"
LAYERS = 24
STATE_BYTES = 25_755_648
TOKEN_GRAPH_POLICY = "private-scope-token-graph-v1"


class CompatibilityError(ValueError):
    """A pinned artifact, runtime or complete state violates its contract."""

    kind = "incompatible"


class StateOwnershipError(ValueError):
    """A handle is foreign, released or unavailable after closure."""

    kind = "ownership"


class BackendError(RuntimeError):
    """Execution failed with a retained failure category and original cause."""

    def __init__(
        self,
        message: str,
        *,
        kind: Literal["oom", "device", "synchronization", "backend"],
    ) -> None:
        super().__init__(message)
        self.kind = kind


def _error_message(error: BaseException) -> str:
    try:
        return str(error)
    except BaseException:
        return "<unprintable exception>"


class AnswerError(BackendError):
    """A failed question retains every token emitted before its failure."""

    def __init__(self, cause: Exception, partial_tokens: tuple[int, ...]) -> None:
        self.partial_tokens = partial_tokens
        kind = getattr(cause, "kind", "backend")
        if kind not in ("oom", "device", "synchronization", "backend"):
            kind = "backend"
        super().__init__(
            _error_message(cause),
            kind=cast(Literal["oom", "device", "synchronization", "backend"], kind),
        )


def _execution_error(error: BaseException) -> BaseException:
    """Classify CUDA failures without changing interruption or cleanup order."""
    if isinstance(error, BaseExceptionGroup):
        children = [_execution_error(child) for child in error.exceptions]
        if all(
            child is original
            for child, original in zip(children, error.exceptions, strict=True)
        ):
            return error
        return error.derive(children)
    kind: Literal["oom", "device"]
    if isinstance(error, torch.cuda.OutOfMemoryError):
        message = _error_message(error)
        kind = "oom"
    elif isinstance(error, RuntimeError) and not isinstance(error, BackendError):
        message = _error_message(error)
        if "cuda" not in message.lower():
            return error
        kind = "device"
    else:
        return error
    classified = BackendError(message, kind=kind)
    classified.__cause__ = error
    return classified


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_digest(tensor: Tensor) -> str:
    data = tensor.detach().cpu().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(data.tobytes()).hexdigest()


def source_schema() -> dict[str, tuple[int, ...]]:
    """Exact 435-key source schema, including packed MLPs and unused D."""
    schema = {
        "model.embeddings.weight": (32000, 1024),
        "lm_head.weight": (32000, 1024),
        "model.norm.weight": (1024,),
    }
    for layer in range(LAYERS):
        prefix = f"model.layers.{layer}."
        for name in ("A_log", "D", "dt_bias"):
            schema[prefix + "attn." + name] = (4,)
        for name in ("a", "b"):
            schema[prefix + f"attn.{name}_proj.weight"] = (4, 1024)
        for name in ("q", "k", "v", "g", "o"):
            schema[prefix + f"attn.{name}_proj.weight"] = (1024, 1024)
        for name in ("q", "k", "v"):
            schema[prefix + f"attn.{name}_conv1d.weight"] = (1024, 1, 4)
        schema[prefix + "attn.o_norm.weight"] = (256,)
        for name in ("attn_norm", "mlp_norm"):
            schema[prefix + name + ".weight"] = (1024,)
        schema[prefix + "mlp.gate_proj.weight"] = (5632, 1024)
        schema[prefix + "mlp.down_proj.weight"] = (1024, 2816)
    return schema


def split_packed_mlp(packed: Tensor) -> tuple[Tensor, Tensor]:
    """Historical forward chunks gate_proj(x) into gate first, then up."""
    if tuple(packed.shape) != (5632, 1024) or packed.dtype != torch.bfloat16:
        raise CompatibilityError("Expected BF16 packed MLP [5632,1024]")
    gate, up = packed[:2816], packed[2816:]
    if not torch.equal(torch.cat((gate, up), dim=0), packed):
        raise CompatibilityError("Packed MLP reconstruction failed")
    return gate, up


def convert_checkpoint(
    source: Mapping[str, Tensor],
) -> tuple[dict[str, Tensor], list[dict[str, object]]]:
    """Account for every source key. Never infer a missing learned parameter."""
    schema = source_schema()
    if source.keys() != schema.keys():
        raise CompatibilityError(
            f"Source keys differ. Missing {sorted(schema.keys() - source.keys())}; "
            f"unexpected {sorted(source.keys() - schema.keys())}"
        )
    converted: dict[str, Tensor] = {}
    inventory: list[dict[str, object]] = []
    for name, shape in sorted(schema.items()):
        tensor = source[name]
        if tuple(tensor.shape) != shape or tensor.dtype != torch.bfloat16:
            raise CompatibilityError(f"Source shape or dtype differs for {name}")
        row: dict[str, object] = {
            "source": name,
            "shape": list(shape),
            "dtype": str(tensor.dtype),
            "bytes": tensor.numel() * tensor.element_size(),
            "sha256": tensor_digest(tensor),
        }
        if name.endswith(".attn.D"):
            row.update(
                action="quarantined-unused",
                destinations=[],
                values=tensor.float().tolist(),
            )
        elif name.endswith(".mlp.gate_proj.weight"):
            gate, up = split_packed_mlp(tensor)
            up_name = name.replace("gate_proj", "up_proj")
            converted[name], converted[up_name] = gate, up
            row.update(
                action="split-rows-0:2816,2816:5632", destinations=[name, up_name]
            )
        else:
            converted[name] = tensor
            row.update(action="copy", destinations=[name])
        inventory.append(row)
    if not torch.equal(source["model.embeddings.weight"], source["lm_head.weight"]):
        raise CompatibilityError(
            "Stored embedding and LM head differ despite configured tie"
        )
    return converted, inventory


class FrozenModel:
    """One frozen CUDA weight object shared by independent storage scopes."""

    def __init__(self, model: torch.nn.Module, provenance: dict[str, object]) -> None:
        self._model: torch.nn.Module | None = model
        self.provenance = provenance
        self.device = next(model.parameters()).device
        self.weight_bytes = _storage_bytes(model.parameters())
        self.eos_id = 2
        self._scopes: set[StateBackend] = set()
        self._snapshot_owners: set[SnapshotOwner] = set()

    @classmethod
    def load(cls, snapshot: Path) -> FrozenModel:
        from fla.models.gated_deltanet.configuration_gated_deltanet import (
            GatedDeltaNetConfig,
        )
        from fla.models.gated_deltanet.modeling_gated_deltanet import (
            GatedDeltaNetForCausalLM,
        )
        from safetensors.torch import load_file

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise CompatibilityError(
                "Pinned execution requires a BF16-capable CUDA device"
            )
        distribution = importlib.metadata.distribution("flash-linear-attention")
        direct = json.loads(distribution.read_text("direct_url.json") or "{}")
        if direct.get("vcs_info", {}).get("commit_id") != FLA_REVISION:
            raise CompatibilityError("FLA installation is not the pinned Git revision")
        for filename, expected in (
            ("model.safetensors", WEIGHTS_SHA256),
            ("config.json", CONFIG_SHA256),
            ("tokenizer.json", TOKENIZER_SHA256),
        ):
            if file_digest(snapshot / filename) != expected:
                raise CompatibilityError(
                    f"Pinned artifact digest differs for {filename}"
                )
        config_data = json.loads((snapshot / "config.json").read_text())
        original = load_file(snapshot / "model.safetensors", device="cpu")
        converted, inventory = convert_checkpoint(original)
        config = GatedDeltaNetConfig(**config_data)
        with torch.device("meta"):
            model = GatedDeltaNetForCausalLM(config)
        expected = model.state_dict()
        if expected.keys() != converted.keys():
            raise CompatibilityError(
                "Converted keys do not exactly cover destination state_dict"
            )
        for name, value in expected.items():
            if value.shape != converted[name].shape:
                raise CompatibilityError(f"Destination shape differs for {name}")
        result = model.load_state_dict(converted, strict=True, assign=True)
        if result.missing_keys or result.unexpected_keys:
            raise CompatibilityError(
                "Strict destination load did not cover all weights"
            )
        model.tie_weights()
        if model.lm_head.weight is not model.model.embeddings.weight:
            raise CompatibilityError("Configured weight tie was not restored")
        converted_inventory = [
            {
                "name": name,
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "sha256": tensor_digest(value),
            }
            for name, value in sorted(converted.items())
        ]
        provenance: dict[str, object] = {
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "fla_revision": FLA_REVISION,
            "checkpoint_sha256": WEIGHTS_SHA256,
            "config_sha256": CONFIG_SHA256,
            "tokenizer_sha256": TOKENIZER_SHA256,
            "conversion_policy": CONVERSION_POLICY,
            "converter_sha256": file_digest(Path(__file__)),
            "packed_mlp_parent": MLP_PARENT,
            "unused_D_parent": D_PARENT,
            "publisher_training_checkout": "unrecorded",
            "source_inventory": inventory,
            "destination_inventory": converted_inventory,
            "destination_inventory_sha256": hashlib.sha256(
                json.dumps(converted_inventory, sort_keys=True).encode()
            ).hexdigest(),
            "embedding_head_equal_and_tied": True,
            "eval": True,
            "all_parameters_frozen": True,
            "eos_id": 2,
            "vocabulary_size": config.vocab_size,
            "unexplained_missing_keys": [],
            "unexplained_unexpected_keys": [],
            "numerical_policy": "fixed-token-step-v1 default; BF16 weights/activations; FP32 value-first recurrent state; no autograd; whole-input and segmented FLA fused/chunk execution available only as distinct diagnostics",
            "execution_policy": TOKEN_GRAPH_POLICY,
            "execution_policy_detail": "Empty first token eager; initialized q_len=1 whole-model CUDA graph and separate 96-field state-validation CUDA graph, each with a private pool; eval/no_grad/use_cache/logits_to_keep=1; 24 FP32 recurrent outputs copied into static inputs; 72 BF16 convolution buffers updated in place; finite logits checked each token, state-validation graph replayed at replay/query/feedback boundaries; exclusive per-scope workspace; durable state and cloned readout exported once per replay or answer; three real warmups and one capture-validation replay charged as preparation inputs; state-validation warmup, capture and initialization consume no model input and are charged inside capture-recording",
            "execution_source_sha256": file_digest(Path(__file__)),
            "cache_metadata_policy": "Exact pinned Cache and FLALayer; normalize unused cache-wide _seen_tokens to the independently checked per-layer cursors",
        }
        try:
            model = (
                model.to(device="cuda", dtype=torch.bfloat16)
                .eval()
                .requires_grad_(False)
            )
            if any(
                p.device.type != "cuda" or p.dtype != torch.bfloat16 or p.requires_grad
                for p in model.parameters()
            ):
                raise CompatibilityError(
                    "Loaded weights violate frozen BF16 CUDA policy"
                )
            return cls(model, provenance)
        except BaseException as primary:
            try:
                model.to_empty(device="meta")
            except BaseException as cleanup:
                raise BaseExceptionGroup(
                    "Pinned load and partial-weight cleanup failed", [primary, cleanup]
                ) from None
            if isinstance(primary, torch.cuda.OutOfMemoryError):
                raise BackendError(str(primary), kind="oom") from primary
            if isinstance(primary, RuntimeError) and "cuda" in str(primary).lower():
                raise BackendError(str(primary), kind="device") from primary
            raise

    def scope(self, *, token_step: bool = True) -> StateBackend:
        if self._model is None:
            raise StateOwnershipError("Shared weights are closed")
        if self.device.type == "cuda" and not self._scopes:
            self.synchronize()
            torch.cuda.reset_peak_memory_stats(self.device)
        scope = StateBackend(self, token_step=token_step)
        self._scopes.add(scope)
        return scope

    def _eager_token_scope(self) -> StateBackend:
        """Validation reference on these weights, using eager fixed token steps."""
        scope = self.scope(token_step=True)
        scope._use_graph = False
        return scope

    def _cpu_snapshot_owner(
        self, source: SealedSource, *, base_origin: ReplayOrigin
    ) -> SnapshotOwner:
        """Admit an exclusive CPU context before any treatment allocation."""
        model = self._model
        if (
            model is None
            or not self.frozen_eval
            or any(module.training for module in model.modules())
            or any(parameter.requires_grad for parameter in model.parameters())
            or self.device != torch.device("cpu")
            or any(
                tensor.device.type != "cpu"
                for tensor in (*model.parameters(), *model.buffers())
            )
        ):
            raise CompatibilityError(
                "CPU snapshots require live frozen eval CPU weights"
            )
        if self._scopes or self._snapshot_owners:
            raise StateOwnershipError(
                "CPU context requires exclusive weights ownership"
            )
        owner = SnapshotOwner(source, base_origin=base_origin)
        try:
            owner._bind_weights(self)
        except BaseException as primary:
            try:
                owner.close()
            except BaseException as cleanup:
                raise BaseExceptionGroup(
                    "CPU owner registration and cleanup failed", [primary, cleanup]
                ) from None
            raise
        return owner

    @property
    def frozen_eval(self) -> bool:
        return (
            self._model is not None
            and not self._model.training
            and all(not p.requires_grad for p in self._model.parameters())
        )

    def synchronize(self) -> None:
        try:
            torch.cuda.synchronize(self.device)
        except RuntimeError as error:
            raise BackendError(str(error), kind="synchronization") from error

    def close(self) -> None:
        if self._model is None:
            return
        if self._scopes or self._snapshot_owners:
            raise StateOwnershipError(
                "Close all treatment scopes and snapshot owners before shared weights"
            )
        try:
            if self.device.type == "cuda":
                self.synchronize()
        finally:
            self._model = None
            self.weight_bytes = 0

    def _forward(self, cache: Cache, tokens: tuple[int, ...]) -> Tensor:
        if not self.frozen_eval or self._model is None:
            raise CompatibilityError("Weights must be live, frozen and in eval mode")
        try:
            ids = torch.tensor([tokens], dtype=torch.long, device=self.device)
            with torch.no_grad():
                output = self._model(
                    input_ids=ids,
                    past_key_values=cache,
                    use_cache=True,
                    return_dict=True,
                    logits_to_keep=1,
                )
        except torch.cuda.OutOfMemoryError as error:
            raise BackendError(str(error), kind="oom") from error
        except RuntimeError as error:
            kind: Literal["device", "backend"] = (
                "device" if "cuda" in str(error).lower() else "backend"
            )
            raise BackendError(str(error), kind=kind) from error
        if output.past_key_values is not cache:
            raise CompatibilityError("Model replaced the registered private Cache")
        logits = cast(Tensor, output.logits).detach()
        if tuple(logits.shape) != (1, 1, 32000) or not bool(
            torch.isfinite(logits).all()
        ):
            raise CompatibilityError("Invalid next-token logits")
        return logits


@dataclass(frozen=True)
class StateHandle:
    """Opaque scope identity. Mutable cache storage remains in StateBackend."""

    _owner: object = field(repr=False)
    _serial: int
    cursor: int


@dataclass(frozen=True)
class SnapshotHandle:
    """Registered snapshot identity without a mutable payload reference."""

    _owner: object = field(repr=False)
    _serial: int


@dataclass(frozen=True)
class SnapshotOperationLedger:
    serial: int
    kind: Literal["save", "import"]
    origin: ReplayOrigin
    status: Literal["pending", "ready", "moved", "failed", "released"]
    copy: CopyLedger
    transferred_bytes: ByteCounts
    windows_ns: tuple[tuple[str, int], ...]
    errors: tuple[CopyFailure, ...]


@dataclass(frozen=True)
class SnapshotLedger:
    operations: tuple[SnapshotOperationLedger, ...]
    live_revisions: tuple[RevisionId, ...]
    live_bytes: ByteCounts
    partial_bytes: ByteCounts
    peak_owned_bytes: int
    source_leases: int
    lent_copies: int
    closed: bool
    errors: tuple[CopyFailure, ...]


@dataclass(frozen=True)
class SnapshotImportLedger:
    operations: tuple[SnapshotOperationLedger, ...]
    live_bytes: ByteCounts
    partial_bytes: ByteCounts
    transferred_bytes: ByteCounts
    peak_owned_bytes: int
    closed: bool
    errors: tuple[CopyFailure, ...]


@dataclass
class _SnapshotSourceLease:
    scope: StateBackend
    allocation: _Allocation
    active: bool = True

    def settle(self) -> None:
        self.active = False


@dataclass
class _SnapshotBorrow:
    owner: CopyOwner
    record: _Record
    payload: SourceView
    saved: _SnapshotOperation
    ready: ReadyCopy
    active: bool = True

    def settle(self) -> None:
        if self.active:
            if self.record.borrowers <= 0:
                raise StateOwnershipError("Saved source borrow count differs")
            self.record.borrowers -= 1
            self.active = False


@dataclass(frozen=True)
class _SnapshotBinding:
    weights: FrozenModel
    model: torch.nn.Module
    device: torch.device
    scope: StateBackend
    snapshots: SnapshotOwner
    copier: CopyOwner
    allocation: _Allocation
    source_lease: _SnapshotSourceLease | None
    outer: _SnapshotBorrow | None


@dataclass
class _SnapshotOperation:
    serial: int
    kind: Literal["save", "import"]
    origin: ReplayOrigin
    copier: CopyOwner = field(default_factory=CopyOwner)
    status: Literal["pending", "ready", "moved", "failed", "released"] = "pending"
    transferred_bytes: ByteCounts = field(default_factory=lambda: ByteCounts(0, 0))
    windows_ns: list[tuple[str, int]] = field(default_factory=list)
    errors: list[CopyFailure] = field(default_factory=list)
    recorded_copy_errors: int = 0
    stage: str = "validation"
    handle: SnapshotHandle | None = None
    ready: ReadyCopy | None = None
    source_lease: _SnapshotSourceLease | None = None
    allocation: _Allocation | None = None
    scope: StateBackend | None = None
    snapshots: SnapshotOwner | None = None
    _binding: _SnapshotBinding | None = None
    _admitted: bool = False
    _captured_copier: CopyOwner | None = None
    _unresolved: list[str] = field(default_factory=list)

    def _owned_copier(self) -> CopyOwner:
        return self._captured_copier or self.copier

    def _admit(self, saved: _SnapshotOperation | None = None) -> None:
        scope, snapshots = self.scope, self.snapshots
        lease = self.source_lease
        allocation = lease.allocation if lease is not None else self.allocation
        if self._admitted or scope is None or snapshots is None or allocation is None:
            raise StateOwnershipError("Snapshot runtime admission differs")
        weights = scope._weights
        model = weights._model
        if model is None or weights.device != torch.device("cpu"):
            raise CompatibilityError("Snapshot runtime requires live CPU weights")
        outer = None
        if saved is not None:
            saved._check_saved(weights, snapshots)
            assert saved.ready is not None
            owner = saved._owned_copier()
            payload, record = owner._borrow(saved.ready)
            outer = _SnapshotBorrow(owner, record, payload, saved, saved.ready)
        self._binding = _SnapshotBinding(
            weights,
            model,
            weights.device,
            scope,
            snapshots,
            self.copier,
            allocation,
            lease,
            outer,
        )
        self._captured_copier = self.copier
        self._admitted = True
        scope._snapshot_cpu_weights = weights
        scope._snapshot_cpu_admitted = True
        self._check_work(self.copier)

    def _check_binding(self, copier: CopyOwner) -> _SnapshotBinding:
        binding = self._binding
        if (
            binding is None
            or self.scope is not binding.scope
            or self.snapshots is not binding.snapshots
            or self.copier is not binding.copier
            or copier is not binding.copier
            or copier._runtime_operation is not self
            or binding.scope._weights is not binding.weights
            or binding.snapshots._weights is not binding.weights
            or binding.snapshots._registered_weights is not binding.weights
            or binding.weights._model is not binding.model
        ):
            raise StateOwnershipError("Snapshot operation registration differs")
        if (
            binding.weights.device != binding.device
            or binding.device != torch.device("cpu")
            or not binding.weights.frozen_eval
            or any(module.training for module in binding.model.modules())
            or any(
                tensor.device != binding.device or tensor.requires_grad
                for tensor in (*binding.model.parameters(), *binding.model.buffers())
            )
        ):
            raise CompatibilityError("Admitted snapshot CPU weights changed")
        return binding

    def _check_work(self, copier: CopyOwner) -> None:
        binding = self._check_binding(copier)
        binding.scope._check_snapshot_registration(self, copier)

    def _check_saved(self, weights: FrozenModel, snapshots: SnapshotOwner) -> None:
        binding = self._check_binding(self._owned_copier())
        if (
            binding.weights is not weights
            or binding.snapshots is not snapshots
            or snapshots not in weights._snapshot_owners
            or snapshots._closed
            or self.status != "ready"
            or self.ready is None
            or self.handle is None
            or not any(self is item for item in snapshots._operations)
            or snapshots._revisions.get(self.origin.revision_id) is not self
            or snapshots._get(self.handle) is not self
            or self._unresolved
        ):
            raise StateOwnershipError("Saved snapshot registration differs")
        record = binding.copier._get(self.ready)
        if record.ready is not self.ready or record.payload is None or not record.safe:
            raise StateOwnershipError("Saved snapshot storage differs")

    def _begin_phase(self, phase: str, copier: CopyOwner) -> None:
        self._check_work(copier)
        if phase in self._unresolved:
            raise StateOwnershipError("Snapshot completion is already unresolved")
        self._unresolved.append(phase)

    def _complete_phase(self, phase: str) -> None:
        """Captured CPU work is synchronous. This method never queries a device."""
        self._check_completion_storage()

    def _check_completion_storage(self) -> None:
        binding = self._binding
        if binding is None or binding.device != torch.device("cpu"):
            raise StateOwnershipError("Snapshot completion lost its CPU binding")
        handoff = binding.allocation.handoff
        if (
            self.kind == "import"
            and handoff is not None
            and handoff.custody not in ("copier", "allocation")
        ):
            raise StateOwnershipError("Unknown snapshot transfer custody")
        tensors = (
            *binding.model.parameters(),
            *binding.model.buffers(),
            *_allocation_storage(binding.allocation),
            *_operation_storage(self),
        )
        if any(tensor.device != binding.device for tensor in tensors):
            raise CompatibilityError("Snapshot completion found non-CPU storage")

    def _finish_phase(self, phase: str, copier: CopyOwner) -> None:
        self._check_work(copier)
        self._complete_phase(phase)
        self._unresolved.remove(phase)

    def _resolve_completion(self) -> None:
        if self._binding is not None:
            self._check_completion_storage()
        failures: list[BaseException] = []
        for phase in tuple(self._unresolved):
            try:
                self._complete_phase(phase)
                self._unresolved.remove(phase)
            except BaseException as error:
                failures.append(error)
        _snapshot_raise(failures)

    def _compare_outer(self, payload: SourceView) -> None:
        binding = self._binding
        if binding is None or binding.outer is None or not binding.outer.active:
            raise StateOwnershipError("Import lost its outer saved source")
        outer = binding.outer
        outer.saved._check_saved(binding.weights, binding.snapshots)
        record = outer.owner._get(outer.ready)
        if record is not outer.record or record.payload is not outer.payload:
            raise StateOwnershipError("Saved source storage registration differs")
        source = _validate_snapshot(outer.payload)
        copied = _validate_snapshot(payload)
        if any(
            slot.tensor is not tensor
            for slot, tensor in zip(record.slots, source, strict=True)
        ):
            raise StateOwnershipError("Saved source slots differ")
        if outer.saved.origin != self.origin or any(
            not torch.equal(a.view(torch.uint8), b.view(torch.uint8))
            for a, b in zip(copied, source, strict=True)
        ):
            raise CompatibilityError("Imported bytes or saved origin changed")

    def _retire_binding(self) -> None:
        binding = self._binding
        if (
            binding is not None
            and not self._unresolved
            and not binding.copier._records
            and not (binding.source_lease is not None and binding.source_lease.active)
            and not (binding.outer is not None and binding.outer.active)
            and self.allocation is None
            and self.ready is None
        ):
            self._binding = None

    def ledger(self) -> SnapshotOperationLedger:
        return SnapshotOperationLedger(
            self.serial,
            self.kind,
            self.origin,
            self.status,
            self._owned_copier().ledger(),
            self.transferred_bytes,
            tuple(self.windows_ns),
            tuple(self.errors),
        )

    def latch(self) -> None:
        self.status = "failed"
        binding = self._binding
        scope = binding.scope if binding is not None else self.scope
        snapshots = binding.snapshots if binding is not None else self.snapshots
        if scope is not None:
            scope._snapshot_failed = True
        if snapshots is not None:
            snapshots._failed = True

    def failure(self, stage: str, error: BaseException) -> None:
        self.latch()
        copied = self._owned_copier()._errors[self.recorded_copy_errors :]
        self.recorded_copy_errors += len(copied)
        if copied:
            self.errors.extend(copied)
        else:
            self.errors.extend(
                CopyFailure(stage, type(leaf).__name__, _safe_error_text(leaf))
                for leaf in _snapshot_leaves(error)
            )


@dataclass
class _SnapshotHandoff:
    copier: CopyOwner
    payload: SourceView
    custody: Literal["copier", "allocation"] = "copier"
    runtime_operation: _SnapshotOperation | None = None


@contextmanager
def _snapshot_window(operation: _SnapshotOperation, stage: str) -> Iterator[None]:
    operation.stage = stage
    start = time.perf_counter_ns()
    try:
        yield
    finally:
        operation.windows_ns.append((stage, time.perf_counter_ns() - start))


def _copy_storage(operation: _SnapshotOperation) -> Iterator[tuple[int, Tensor]]:
    for record in operation._owned_copier()._records.values():
        for index, slot in enumerate(record.slots):
            if slot.tensor is not None:
                yield int(index == 96), slot.tensor


def _snapshot_leaves(error: BaseException) -> Iterator[BaseException]:
    if isinstance(error, BaseExceptionGroup):
        for child in error.exceptions:
            yield from _snapshot_leaves(child)
    else:
        yield error


def _snapshot_raise(failures: list[BaseException]) -> None:
    leaves = [leaf for error in failures for leaf in _snapshot_leaves(error)]
    if len(leaves) == 1:
        raise leaves[0]
    if leaves:
        raise BaseExceptionGroup("Snapshot operation and cleanup failed", leaves)


class SnapshotOwner:
    """One context's CPU snapshots bound to canonical origins and exact weights."""

    def __init__(self, source: SealedSource, *, base_origin: ReplayOrigin) -> None:
        tokens = source.retained_tokens(source.base)
        if type(base_origin) is not ReplayOrigin or base_origin != ReplayOrigin(
            source.id,
            source.base.id,
            len(tokens),
            token_digest(tokens),
            base_origin.execution_pin_sha256,
            base_origin.attestation_sha256,
        ):
            raise CompatibilityError("Base origin differs from the sealed source")
        self._source = source
        self._base_origin = replace(base_origin)
        self._owner = object()
        self._operations: list[_SnapshotOperation] = []
        self._revisions: dict[RevisionId, _SnapshotOperation] = {}
        self._weights: FrozenModel | None = None
        self._registered_weights: FrozenModel | None = None
        self._active = False
        self._failed = False
        self._closing = False
        self._closed = False
        self._peak = 0

    def _check_available(self) -> None:
        if self._active or self._failed or self._closing or self._closed:
            raise StateOwnershipError("Snapshot owner is active, failed or closed")

    def _expected(self, revision: Revision, expected: ReplayOrigin) -> None:
        tokens = self._source.retained_tokens(revision)
        canonical = ReplayOrigin(
            self._source.id,
            revision.id,
            len(tokens),
            token_digest(tokens),
            self._base_origin.execution_pin_sha256,
            self._base_origin.attestation_sha256,
        )
        if (
            type(expected) is not ReplayOrigin
            or self._source.id != self._base_origin.source_id
            or expected != canonical
        ):
            raise CompatibilityError(
                "Snapshot origin differs from the canonical revision"
            )

    def _bind_weights(self, weights: FrozenModel) -> None:
        if not weights.frozen_eval:
            raise CompatibilityError(
                "Snapshot weights must be live, frozen and in eval mode"
            )
        if (
            self._weights is not None
            and self._weights is not weights
            or self._registered_weights is not None
            and self._registered_weights is not weights
        ):
            raise StateOwnershipError("Snapshot owner is bound to different weights")
        self._weights = weights
        self._registered_weights = weights
        weights._snapshot_owners.add(self)

    def _get(
        self, handle: SnapshotHandle, *, releasing: bool = False
    ) -> _SnapshotOperation:
        if type(handle) is not SnapshotHandle or handle._owner is not self._owner:
            raise StateOwnershipError("Foreign snapshot handle")
        if not 0 <= handle._serial < len(self._operations):
            raise StateOwnershipError("Unregistered snapshot handle")
        operation = self._operations[handle._serial]
        if operation.handle is not handle or self._closed:
            raise StateOwnershipError("Forged snapshot handle or closed owner")
        if not releasing and (operation.status != "ready" or operation.ready is None):
            raise StateOwnershipError("Snapshot is not ready")
        return operation

    def _register(
        self, kind: Literal["save", "import"], origin: ReplayOrigin
    ) -> _SnapshotOperation:
        operation = _SnapshotOperation(len(self._operations), kind, replace(origin))
        operation.snapshots = self
        operation.copier._runtime_operation = operation
        self._operations.append(operation)
        if kind == "save":
            self._revisions[origin.revision_id] = operation
        return operation

    def ledger(self) -> SnapshotLedger:
        saves = [
            operation for operation in self._operations if operation.kind == "save"
        ]
        live = _storage_counts(
            item for operation in saves for item in _copy_storage(operation)
        )
        partial = _storage_counts(
            item
            for operation in saves
            if operation.status != "ready"
            for item in _copy_storage(operation)
        )
        self._peak = max(self._peak, live.total)
        return SnapshotLedger(
            tuple(operation.ledger() for operation in self._operations),
            tuple(
                key
                for key, operation in self._revisions.items()
                if operation.status != "released"
            ),
            live,
            partial,
            self._peak,
            sum(
                (
                    lease := operation._binding.source_lease
                    if operation._binding
                    else operation.source_lease
                )
                is not None
                and lease.active
                for operation in saves
            ),
            sum(operation._owned_copier().ledger().lent_copies for operation in saves),
            self._closed,
            tuple(
                error for operation in self._operations for error in operation.errors
            ),
        )

    def release(self, snapshot: SnapshotHandle) -> None:
        if self._active:
            raise StateOwnershipError("Cannot release during a snapshot operation")
        operation = self._get(snapshot, releasing=True)
        if operation.status == "released":
            return
        self._active = True
        try:
            with _snapshot_window(operation, "release"):
                scope = (
                    operation._binding.scope if operation._binding else operation.scope
                )
                if scope is not None:
                    scope._cleanup_snapshot_operation(operation)
                else:
                    operation._owned_copier().close()
            if operation.status != "failed":
                operation.status = "released"
        except BaseException as error:
            self._failed = True
            if scope is None:
                operation.failure("release", error)
            raise
        finally:
            self._active = False

    def close(self) -> None:
        if self._active:
            raise StateOwnershipError("Cannot close during a snapshot operation")
        if self._closed:
            return
        self._closing = True
        self._active = True
        failures: list[BaseException] = []
        for operation in sorted(
            self._operations, key=lambda item: item.kind != "import"
        ):
            try:
                scope = (
                    operation._binding.scope if operation._binding else operation.scope
                )
                if scope is not None:
                    scope._cleanup_snapshot_operation(operation)
                else:
                    operation._owned_copier().close()
                if operation.kind == "save":
                    operation.ready = None
                    if operation.status != "failed":
                        operation.status = "released"
            except BaseException as error:
                self._failed = True
                if scope is None:
                    operation.failure("release", error)
                failures.append(error)
        self._active = False
        ledger = self.ledger()
        if (
            not failures
            and not ledger.live_bytes.total
            and not ledger.source_leases
            and not ledger.lent_copies
            and not any(
                operation._binding is not None for operation in self._operations
            )
        ):
            self._closed = True
            if self._registered_weights is not None:
                self._registered_weights._snapshot_owners.discard(self)
                self._registered_weights = None
            if self._weights is not None:
                self._weights._snapshot_owners.discard(self)
        if failures:
            raise BaseExceptionGroup("Snapshot owner cleanup failed", failures)


@dataclass
class _Allocation:
    handle: StateHandle
    cache: Cache | None = None
    partial: list[Tensor] = field(default_factory=list)
    logits: Tensor | None = None
    scratch: bool = False
    origin: ReplayOrigin | None = None
    replay_tokens_sha256: str | None = None
    import_operation: _SnapshotOperation | None = None
    handoff: _SnapshotHandoff | None = None

    def clear_origin(self) -> None:
        self.origin = None
        self.replay_tokens_sha256 = None


@dataclass(frozen=True)
class MemoryLedger:
    live_states: int
    live_state_bytes: int
    live_readout_bytes: int
    peak_owned_bytes: int
    shared_weight_bytes: int
    cuda_allocated_bytes: int | None
    cuda_reserved_bytes: int | None
    cuda_peak_allocated_bytes: int | None
    cuda_peak_reserved_bytes: int | None
    input_tokens: int
    emitted_tokens: int
    attempted_input_tokens: int
    token_counts_exact: bool
    partial_reason: str | None
    live_workspace_bytes: int
    live_graphs: int
    graph_intermediate_bytes: int | None
    graph_intermediate_accounting: str
    logical_input_tokens: int
    logical_attempted_input_tokens: int
    preparation_input_tokens: int
    preparation_attempted_input_tokens: int
    preparation_wall_ns: int
    preparation_reset_wall_ns: int
    preparation_events: tuple[dict[str, object], ...]
    workspace_imports: int
    workspace_exports: int
    execution_policy: str


def _storage_bytes(tensors: Iterator[Tensor]) -> int:
    storage: dict[tuple[str, int], int] = {}
    for tensor in tensors:
        item = tensor.untyped_storage()
        storage[(str(tensor.device), item.data_ptr())] = item.nbytes()
    return sum(storage.values())


def _state_tensors(cache: Cache) -> Iterator[Tensor]:
    for layer in cache.layers:
        if layer.state is None:
            continue
        for value in layer.state.values():
            if isinstance(value, Tensor):
                yield value
            elif isinstance(value, (tuple, list)):
                for tensor in value:
                    if isinstance(tensor, Tensor):
                        yield tensor


def _storage_interval(tensor: Tensor) -> tuple[str, int, int]:
    return str(tensor.device), *_interval(tensor)


def _storage_overlap(first: tuple[str, int, int], second: tuple[str, int, int]) -> bool:
    return (
        first[0] == second[0]
        and first[1] < first[2]
        and second[1] < second[2]
        and _overlap((first[1], first[2]), (second[1], second[2]))
    )


def _allocation_copy_storage(allocation: _Allocation) -> Iterator[tuple[int, Tensor]]:
    yield from ((0, tensor) for tensor in allocation.partial)
    if allocation.cache is not None:
        yield from ((0, tensor) for tensor in _state_tensors(allocation.cache))
    if allocation.logits is not None:
        yield 1, allocation.logits
    if allocation.handoff is not None:
        yield from (
            (0, tensor) for tensor in _state_tensors(allocation.handoff.payload.cache)
        )
        yield 1, allocation.handoff.payload.logits


def _allocation_storage(allocation: _Allocation) -> Iterator[Tensor]:
    yield from (tensor for _, tensor in _allocation_copy_storage(allocation))


def _operation_allocation(operation: _SnapshotOperation) -> _Allocation | None:
    binding = operation._binding
    if binding is None:
        return operation.allocation
    if operation.kind == "import" or (
        binding.source_lease is not None and binding.source_lease.active
    ):
        return binding.allocation
    return None


def _operation_storage(
    operation: _SnapshotOperation,
    *,
    destination: bool = True,
    exclude_allocation: _Allocation | None = None,
) -> Iterator[Tensor]:
    records = list(operation._owned_copier()._records.values()) if destination else []
    binding = operation._binding
    allocation = _operation_allocation(operation)
    if allocation is not None and allocation is not exclude_allocation:
        yield from _allocation_storage(allocation)
    if binding is not None and binding.outer is not None and binding.outer.active:
        records.append(binding.outer.record)
        yield from _state_tensors(binding.outer.payload.cache)
        yield binding.outer.payload.logits
    seen: set[int] = set()
    while records:
        record = records.pop()
        if id(record) in seen:
            continue
        seen.add(id(record))
        yield from (slot.tensor for slot in record.slots if slot.tensor is not None)
        # Source and payload references can survive changes to ordinary owners.
        for payload in (record.payload, record.source):
            if payload is not None:
                yield from _state_tensors(payload.cache)
                yield payload.logits
        if record.source_record is not None:
            records.append(record.source_record)


class _TokenGraph:
    """One scope's static storage and graphs. Durable snapshots never borrow it."""

    def __init__(self, scope: StateBackend) -> None:
        self.scope = scope
        self.cache: Cache | None = None
        self.static: tuple[Tensor, ...] = ()
        self.partial: list[Tensor] = []
        self.recurrences: list[Tensor] = []
        self.ids: Tensor | None = None
        self.logits: Tensor | None = None
        self.finite: Tensor | None = None
        self.state_finite: Tensor | None = None
        self.graph: torch.cuda.CUDAGraph | None = None
        self.state_graph: torch.cuda.CUDAGraph | None = None
        self.stream: torch.cuda.Stream | None = None
        self.pool: tuple[int, int] | None = None
        self.state_pool: tuple[int, int] | None = None
        self.cursor = 0
        self.ready = False
        self.failed = False
        self.closed = False
        self.imports = 0
        self.exports = 0

    def tensors(self, *, readout: bool = False) -> Iterator[Tensor]:
        if readout:
            if self.logits is not None:
                yield self.logits
            return
        yield from self.static
        yield from self.partial
        yield from self.recurrences
        if self.cache is not None:
            yield from _state_tensors(self.cache)
        for tensor in (self.ids, self.finite, self.state_finite):
            if tensor is not None:
                yield tensor

    def _bind(self, cursor: int) -> None:
        assert self.cache is not None
        for index, layer in enumerate(self.cache.layers):
            layer.state["recurrent_state"] = self.static[4 * index]
            layer.state["conv_state"] = tuple(
                self.static[4 * index + 1 : 4 * index + 4]
            )
        self._set_cursor(cursor)

    def _set_cursor(self, cursor: int) -> None:
        assert self.cache is not None
        self.cursor = cursor
        self.cache._seen_tokens = cursor
        for layer in self.cache.layers:
            layer._seen_tokens = cursor

    def _restore(self, source: Cache) -> None:
        self.scope._check_workspace_storage(self)
        for destination, value in zip(self.static, _state_tensors(source), strict=True):
            destination.copy_(value)
        self._bind(source.get_seq_length())

    def _body(self) -> Tensor:
        assert self.ids is not None and self.cache is not None
        model = self.scope._weights._model
        if model is None:
            raise StateOwnershipError("Shared weights are closed")
        output = model(
            input_ids=self.ids,
            past_key_values=self.cache,
            use_cache=True,
            return_dict=True,
            logits_to_keep=1,
        )
        self.logits = cast(Tensor, output.logits).detach()
        if output.past_key_values is not self.cache:
            raise CompatibilityError("Captured model replaced the registered Cache")
        if tuple(self.logits.shape) != (1, 1, 32000):
            raise CompatibilityError("Invalid captured next-token logits")
        self.recurrences.clear()
        for index, layer in enumerate(self.cache.layers):
            recurrent = layer.state["recurrent_state"]
            self.recurrences.append(recurrent)
            original = self.static[4 * index]
            if recurrent.dtype != torch.float32 or recurrent.shape != original.shape:
                raise CompatibilityError("Captured recurrent output layout differs")
            if recurrent.data_ptr() == original.data_ptr():
                raise CompatibilityError("Pinned recurrence must return fresh storage")
            original.copy_(recurrent)
            for actual, expected in zip(
                layer.state["conv_state"],
                self.static[4 * index + 1 : 4 * index + 4],
                strict=True,
            ):
                if actual.data_ptr() != expected.data_ptr():
                    raise CompatibilityError(
                        "Pinned convolution replaced static storage"
                    )
        if len(self.recurrences) != LAYERS:
            raise CompatibilityError("Captured model did not return 24 recurrences")
        self.finite = torch.isfinite(self.logits).all()
        return self.logits

    def _finite_body(self) -> None:
        self.state_finite = torch.stack(
            [torch.isfinite(tensor).all() for tensor in self.static]
        ).all()

    def _warmup(self) -> Tensor:
        result = self._body()
        assert self.stream is not None and self.finite is not None
        self.stream.synchronize()
        if not bool(self.finite.item()):
            raise CompatibilityError("Nonfinite preparation logits")
        return result

    def _capture(self, *, validation: bool = False) -> None:
        graph = torch.cuda.CUDAGraph()  # type: ignore[no-untyped-call]
        if validation:
            self.state_graph = graph
        else:
            self.graph = graph
        assert self.stream is not None
        failures: list[BaseException] = []
        try:
            # Torch's graph context skips stream restoration if capture_end fails.
            # Keep an outer stream context and preserve the body error separately.
            with torch.no_grad(), torch.cuda.stream(self.stream):
                try:
                    with torch.cuda.graph(graph, stream=self.stream):
                        try:
                            if validation:
                                self._finite_body()
                            else:
                                self._body()
                        except BaseException as error:
                            failures.append(error)
                except BaseException as error:
                    failures.append(error)
                try:
                    # Inner stream restoration may fail after capture succeeds.
                    # Retain an exposed pool before outer stream cleanup too.
                    pool = graph.pool()  # type: ignore[no-untyped-call]
                    if validation:
                        self.state_pool = pool
                    else:
                        self.pool = pool
                except BaseException as error:
                    failures.append(error)
        except BaseException as error:
            failures.append(error)
        if len(failures) == 1:
            raise failures[0]
        if failures:
            raise BaseExceptionGroup("Graph capture and cleanup failed", failures)
        self.stream.synchronize()

    def _replay(self) -> Tensor:
        assert (
            self.graph is not None
            and self.logits is not None
            and self.finite is not None
        )
        self.graph.replay()  # type: ignore[no-untyped-call]
        if not bool(self.finite.item()):
            raise CompatibilityError("Nonfinite token logits")
        return self.logits

    def _reset_preparation(self, source: Cache) -> None:
        start = time.perf_counter_ns()
        try:
            self._restore(source)
            self.scope._weights.synchronize()
        finally:
            self.scope._preparation_reset_ns += time.perf_counter_ns() - start

    def prepare(self, source: Cache, token: int) -> None:
        from fla.models.cache_utils import Cache

        start = time.perf_counter_ns()
        try:
            self.cache = Cache()
            self.ids = torch.tensor(
                [[token]], device=self.scope._weights.device, dtype=torch.long
            )
            for index, layer in enumerate(source.layers):
                copies: list[Tensor] = []
                for tensor in _state_tensors_for_layer(layer.state):
                    clone = tensor.detach().clone()
                    self.partial.append(clone)
                    copies.append(clone)
                    self.scope._record_peak()
                self.cache.update(
                    recurrent_state=copies[0],
                    conv_state=tuple(copies[1:]),
                    layer_idx=index,
                    offset=source.get_seq_length(),
                )
            self.static = tuple(self.partial)
            self.partial.clear()
            self._bind(source.get_seq_length())
            self.scope._validate_cache(self.cache, self.cursor, check_finite=False)
            self.scope._check_workspace_storage(self)
            self.stream = torch.cuda.Stream(device=self.scope._weights.device)  # type: ignore[no-untyped-call]
            self.stream.wait_stream(
                torch.cuda.current_stream(self.scope._weights.device)
            )
            primary: BaseException | None = None
            try:
                with torch.no_grad(), torch.cuda.stream(self.stream):
                    for index in range(3):
                        self.scope._prepare_forward(f"warmup-{index + 1}", self._warmup)
                        self._reset_preparation(source)
                torch.cuda.current_stream(self.scope._weights.device).wait_stream(
                    self.stream
                )
                capture_start = time.perf_counter_ns()
                capture_row: dict[str, object] = {
                    "stage": "capture-recording",
                    "input_tokens": 0,
                    "status": "attempted",
                }
                self.scope._preparation_events.append(capture_row)
                reset_before = self.scope._preparation_reset_ns
                try:
                    self._capture()
                    self._reset_preparation(source)
                    with torch.no_grad(), torch.cuda.stream(self.stream):
                        self._finite_body()
                        self.stream.synchronize()
                    self._capture(validation=True)
                    assert self.state_graph is not None
                    self.state_graph.replay()  # type: ignore[no-untyped-call]
                    self.scope._weights.synchronize()
                    capture_row["status"] = "completed"
                finally:
                    # Restoration is already charged in the separate reset window.
                    capture_row["wall_ns"] = (
                        time.perf_counter_ns()
                        - capture_start
                        - (self.scope._preparation_reset_ns - reset_before)
                    )
                # Capture records kernels and mutates Python references/cursors.
                # Only this explicit replay executes the captured preparation token.
                self.scope._prepare_forward("capture-validation", self._replay)
            except BaseException as error:
                primary = error
                raise
            finally:
                try:
                    self._reset_preparation(source)
                except BaseException as cleanup:
                    if primary is not None:
                        raise BaseExceptionGroup(
                            "Graph preparation and state reset failed",
                            [primary, cleanup],
                        ) from None
                    raise
            self.scope._validate_cache(self.cache, self.cursor, check_finite=False)
            if not all(
                torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                for a, b in zip(self.static, _state_tensors(source), strict=True)
            ):
                raise CompatibilityError("Preparation did not restore all 96 fields")
            self.scope._check_workspace_storage(self)
            self.ready = True
        except BaseException as error:
            self.scope._partial_reason = self.scope._partial_reason or (
                f"Graph preparation failed: {type(error).__name__}; preparation completion is not fully certified"
            )
            raise
        finally:
            self.scope._preparation_ns += time.perf_counter_ns() - start

    def enter(self, source: Cache) -> None:
        if self.closed or self.failed or not self.ready:
            raise StateOwnershipError("Token graph workspace is unavailable")
        self.scope._check_workspace_storage(self)
        self._restore(source)
        self.scope._validate_cache(self.cache, self.cursor, check_finite=False)
        self.scope._check_workspace_storage(self)
        self.imports += 1

    def step(self, token: int) -> Tensor:
        assert self.ids is not None
        self.ids.fill_(token)
        result = self.scope._account_forward(1, self._replay)
        self._set_cursor(self.cursor + 1)
        return result

    def validate_boundary(self) -> None:
        assert self.state_graph is not None and self.state_finite is not None
        self.state_graph.replay()  # type: ignore[no-untyped-call]
        if not bool(self.state_finite.item()):
            raise CompatibilityError("Nonfinite persistent state")
        self.scope._validate_cache(self.cache, self.cursor, check_finite=False)
        self.scope._check_workspace_storage(self)

    def export(self, allocation: _Allocation) -> Tensor:
        self.scope._snapshot_execution_guard(allocation)
        assert self.logits is not None and allocation.cache is not None
        self.scope._validate_cache(self.cache, self.cursor, check_finite=False)
        self.scope._check_workspace_storage(self)
        allocation.clear_origin()
        # Register the durable readout before any state transfer can fail.
        allocation.logits = self.logits.detach().clone()
        self.scope._record_peak()
        for destination, source in zip(
            _state_tensors(allocation.cache), self.static, strict=True
        ):
            destination.copy_(source)
        allocation.cache._seen_tokens = self.cursor
        for layer in allocation.cache.layers:
            layer._seen_tokens = self.cursor
        self.exports += 1
        return allocation.logits

    def close(self) -> None:
        if self.closed:
            return
        self.ready = False
        failures: list[BaseException] = []
        try:
            self.scope._weights.synchronize()
        except BaseException as error:
            failures.append(error)
        for graph, validation in ((self.graph, False), (self.state_graph, True)):
            if graph is None:
                continue
            try:
                graph.reset()  # type: ignore[no-untyped-call]
                if validation:
                    self.state_graph = None
                    self.state_pool = None
                else:
                    self.graph = None
                    self.pool = None
            except BaseException as error:
                failures.append(_execution_error(error))
        if self.graph is None and self.state_graph is None:
            self.cache = None
            self.static = ()
            self.partial.clear()
            self.recurrences.clear()
            self.ids = self.logits = self.finite = self.state_finite = None
            self.stream = None
        self.closed = not failures
        if failures:
            raise BaseExceptionGroup("Token graph cleanup failed", failures)


class StateBackend:
    """A runtime's allocation scope. Closing it never releases shared weights.

    replay, consume and fork return independently owned inference snapshots.
    answer mutates a fork. Its runtime owns release in a finally path.
    Adapters must never receive this object or its handles.
    """

    def __init__(self, weights: FrozenModel, *, token_step: bool = True) -> None:
        if weights._model is None:
            raise StateOwnershipError("Shared weights are closed")
        self._weights = weights
        self.token_step = token_step
        self._owner = object()
        self._next_serial = 0
        self._live: dict[int, _Allocation] = {}
        self._released: set[int] = set()
        self._closed = False
        self._closing = False
        self._peak_bytes = 0
        self._input_tokens = 0
        self._emitted_tokens = 0
        self._attempted_input_tokens = 0
        self._partial_reason: str | None = None
        self._cuda_peak_allocated = 0
        self._cuda_peak_reserved = 0
        self._cuda_allocated: int | None = None
        self._cuda_reserved: int | None = None
        self._shared_weight_bytes = weights.weight_bytes
        self._use_graph = (
            token_step
            and weights.device.type == "cuda"
            and not weights.provenance.get("test_double", False)
        )
        self._graph: _TokenGraph | None = None
        self._leased = False
        self._preparation_attempted = 0
        self._preparation_completed = 0
        self._preparation_ns = 0
        self._preparation_reset_ns = 0
        self._preparation_events: list[dict[str, object]] = []
        self._snapshot_active = False
        self._snapshot_failed = False
        self._snapshot_operations: list[_SnapshotOperation] = []
        self._snapshot_peak = 0
        self._snapshot_cpu_weights: FrozenModel | None = None
        self._snapshot_cpu_admitted = False
        weights._scopes.add(self)

    @property
    def execution_policy(self) -> str:
        if not self.token_step:
            return "whole-or-segmented-fla-diagnostic-v1"
        return TOKEN_GRAPH_POLICY if self._use_graph else "eager-fixed-token-step-v1"

    def _register(self, cursor: int) -> _Allocation:
        self._snapshot_execution_guard()
        if self._closed or self._closing:
            raise StateOwnershipError("State scope is closed")
        if self._leased:
            raise StateOwnershipError("Token graph workspace already leased")
        handle = StateHandle(self._owner, self._next_serial, cursor)
        self._next_serial += 1
        allocation = _Allocation(handle)
        self._live[handle._serial] = allocation
        return allocation

    def _get(self, handle: StateHandle, *, for_release: bool = False) -> _Allocation:
        if handle._owner is not self._owner or handle._serial not in self._live:
            raise StateOwnershipError("Foreign or released state handle")
        allocation = self._live[handle._serial]
        if (
            allocation.handle is not handle
            or self._closed
            or (self._closing and not for_release)
        ):
            raise StateOwnershipError("Invalid state handle or closed scope")
        return allocation

    def _record_peak(self) -> None:
        state_bytes, readout_bytes = self._owned_bytes()
        self._peak_bytes = max(self._peak_bytes, state_bytes + readout_bytes)

    def _owned_bytes(self) -> tuple[int, int]:
        def tensors() -> Iterator[Tensor]:
            for allocation in self._live.values():
                yield from allocation.partial
                if allocation.cache is not None:
                    yield from _state_tensors(allocation.cache)
                if allocation.handoff is not None:
                    yield from _state_tensors(allocation.handoff.payload.cache)
            if self._graph is not None:
                yield from self._graph.tensors()

        def readouts() -> Iterator[Tensor]:
            yield from (a.logits for a in self._live.values() if a.logits is not None)
            yield from (
                a.handoff.payload.logits
                for a in self._live.values()
                if a.handoff is not None
            )
            if self._graph is not None:
                yield from self._graph.tensors(readout=True)

        storage = _storage_counts(
            (
                *((0, tensor) for tensor in tensors()),
                *((1, tensor) for tensor in readouts()),
                *(
                    item
                    for operation in self._snapshot_operations
                    if operation.kind == "import"
                    for item in _copy_storage(operation)
                ),
                *(
                    item
                    for operation in self._snapshot_operations
                    if (allocation := _operation_allocation(operation)) is not None
                    for item in _allocation_copy_storage(allocation)
                ),
            )
        )
        return storage.state, storage.readout

    def _snapshot_execution_guard(self, allocation: _Allocation | None = None) -> None:
        if self._snapshot_active or self._snapshot_failed:
            raise StateOwnershipError("Snapshot work is active or failed in this scope")
        if allocation is not None and any(
            (
                lease := operation._binding.source_lease
                if operation._binding
                else operation.source_lease
            )
            is not None
            and lease.active
            and lease.allocation is allocation
            for operation in self._snapshot_operations
        ):
            raise StateOwnershipError("Source allocation is leased by a snapshot copy")

    def _snapshot_preflight(self, snapshots: SnapshotOwner) -> None:
        # A type check on the configured device performs no device discovery.
        if self._weights.device != torch.device("cpu"):
            raise CompatibilityError("Snapshot runtime supports CPU scopes only")
        self._snapshot_execution_guard()
        if self._closed or self._closing or self._leased:
            raise StateOwnershipError("Snapshot scope is closed or leased")
        if any(
            operation.kind == "import"
            and (
                operation._owned_copier()._records
                or operation.allocation is not None
                or operation._unresolved
            )
            for operation in self._snapshot_operations
        ):
            raise StateOwnershipError("Scope has an unfinished snapshot import")
        snapshots._check_available()
        snapshots._bind_weights(self._weights)

    def _snapshot_move_target(
        self, copier: CopyOwner, state: StateHandle
    ) -> _Allocation:
        allocation = self._get(state)
        operation = allocation.import_operation
        if operation is not None and operation._admitted:
            operation._check_work(copier)
        if (
            self._weights.device != torch.device("cpu")
            or not self._weights.frozen_eval
            or not self._snapshot_active
            or operation is None
            or operation.kind != "import"
            or operation.copier is not copier
            or not any(operation is item for item in self._snapshot_operations)
            or operation.allocation is not allocation
            or operation.scope is not self
            or operation.status != "pending"
            or allocation.cache is not None
            or allocation.logits is not None
            or allocation.partial
            or allocation.handoff is not None
        ):
            raise StateOwnershipError(
                "Move requires its preregistered empty CPU import"
            )
        return allocation

    def _occupied_storage(
        self,
        *,
        operation: _SnapshotOperation | None = None,
        allocation: _Allocation | None = None,
        workspace: _TokenGraph | None = None,
    ) -> Iterator[Tensor]:
        model = self._weights._model
        if model is None:
            raise StateOwnershipError("Shared weights are closed")
        yield from model.parameters()
        yield from model.buffers()
        seen: set[int] = set()

        def pending(items: Iterable[_SnapshotOperation]) -> Iterator[Tensor]:
            for item in items:
                if id(item) in seen:
                    continue
                seen.add(id(item))
                yield from _operation_storage(
                    item,
                    destination=item is not operation,
                    exclude_allocation=allocation,
                )

        for scope in self._weights._scopes:
            for other in scope._live.values():
                if other is not allocation:
                    yield from _allocation_storage(other)
            other_workspace = scope._graph
            if other_workspace is not None and other_workspace is not workspace:
                yield from other_workspace.tensors()
                yield from other_workspace.tensors(readout=True)
            yield from pending(scope._snapshot_operations)
        for owner in self._weights._snapshot_owners:
            yield from pending(owner._operations)
            yield from pending(owner._revisions.values())

    def _check_storage_disjoint(
        self,
        tensors: Iterable[Tensor],
        *,
        operation: _SnapshotOperation | None = None,
        allocation: _Allocation | None = None,
        workspace: _TokenGraph | None = None,
    ) -> None:
        occupied = tuple(
            _storage_interval(tensor)
            for tensor in self._occupied_storage(
                operation=operation, allocation=allocation, workspace=workspace
            )
        )
        if any(
            _storage_overlap(interval, previous)
            for interval in map(_storage_interval, tensors)
            for previous in occupied
        ):
            raise StateOwnershipError("Storage aliases an unrelated live owner")

    def _check_snapshot_registration(
        self, operation: _SnapshotOperation, copier: CopyOwner
    ) -> None:
        if operation._admitted:
            binding = operation._check_binding(copier)
            if (
                operation.source_lease is not binding.source_lease
                or operation.kind == "import"
                and operation.allocation is not binding.allocation
            ):
                raise StateOwnershipError("Snapshot operation registration differs")
        snapshots = operation.snapshots
        if (
            operation.scope is not self
            or operation.copier is not copier
            or copier._runtime_operation is not operation
            or self not in self._weights._scopes
            or self._closed
            or not self._snapshot_active
            or operation.status != "pending"
            or not any(operation is item for item in self._snapshot_operations)
            or snapshots is None
            or snapshots._weights is not self._weights
            or snapshots not in self._weights._snapshot_owners
            or not snapshots._active
            or not any(operation is item for item in snapshots._operations)
        ):
            raise StateOwnershipError("Snapshot operation registration differs")
        if operation.kind == "save":
            lease = operation.source_lease
            if (
                lease is None
                or not lease.active
                or lease.scope is not self
                or self._live.get(lease.allocation.handle._serial)
                is not lease.allocation
                or snapshots._revisions.get(operation.origin.revision_id)
                is not operation
            ):
                raise StateOwnershipError("Snapshot source registration differs")
        else:
            target = operation.allocation
            if target is None:
                raise StateOwnershipError("Snapshot destination registration differs")
            registered = self._live.get(target.handle._serial)
            if registered is None or registered is not target:
                raise StateOwnershipError("Snapshot destination registration differs")
            if registered.import_operation is not operation:
                raise StateOwnershipError("Snapshot destination registration differs")

    def _check_snapshot_destination(
        self, operation: _SnapshotOperation, copier: CopyOwner, tensor: Tensor
    ) -> None:
        self._check_snapshot_registration(operation, copier)
        if not any(tensor is item for _, item in _copy_storage(operation)):
            raise StateOwnershipError("Snapshot destination is not registered")
        self._check_storage_disjoint((tensor,), operation=operation)

    def _check_snapshot_handoff(
        self, allocation: _Allocation, *, custody: Literal["copier", "allocation"]
    ) -> None:
        handoff = allocation.handoff
        operation = allocation.import_operation
        if (
            self._get(allocation.handle) is not allocation
            or handoff is None
            or operation is None
            or handoff.custody != custody
            or handoff.copier is not operation.copier
            or allocation.cache is not handoff.payload.cache
            or allocation.logits is not handoff.payload.logits
        ):
            raise StateOwnershipError("Snapshot transfer custody differs")
        if (
            handoff.runtime_operation is not None
            or operation.snapshots is not None
            or operation.copier._runtime_operation is not None
        ):
            if handoff.runtime_operation is not operation:
                raise StateOwnershipError("Snapshot handoff registration differs")
            self._check_snapshot_registration(operation, operation.copier)
        fields = _validate_snapshot(handoff.payload)
        self._validate_cache(allocation.cache, allocation.handle.cursor)
        donor = tuple(_copy_storage(operation))
        if custody == "copier":
            if len(donor) != len(fields) or any(
                tensor is not field
                for (_, tensor), field in zip(donor, fields, strict=True)
            ):
                raise StateOwnershipError("Donor does not own every transfer field")
        elif donor or operation.copier._records or operation.copier._issued:
            raise StateOwnershipError("Retired donor retains transfer references")
        self._check_storage_disjoint(fields, operation=operation, allocation=allocation)
        if operation._admitted:
            operation._compare_outer(handoff.payload)

    def _cleanup_snapshot_operation(self, operation: _SnapshotOperation) -> None:
        binding = operation._binding
        scope = binding.scope if binding is not None else self
        was_active = scope._snapshot_active
        scope._snapshot_active = True
        copier = operation._owned_copier()
        allocation = binding.allocation if binding is not None else operation.allocation
        try:
            failures: list[BaseException] = []
            completion_safe = False
            try:
                with _snapshot_window(operation, "release"):
                    operation._resolve_completion()
                    if not operation._admitted and (
                        operation.kind == "import"
                        and allocation is not None
                        and allocation.handoff is not None
                        and allocation.handoff.custody not in ("copier", "allocation")
                    ):
                        raise StateOwnershipError("Unknown snapshot transfer custody")
                    completion_safe = True
                    copier.close()
            except BaseException as error:
                operation.failure("release", error)
                failures.append(error)
            safe = (
                completion_safe
                and not operation._unresolved
                and all(
                    record.safe
                    and record.source is None
                    and record.source_record is None
                    for record in copier._records.values()
                )
            )
            lease = (
                binding.source_lease if binding is not None else operation.source_lease
            )
            if safe and lease is not None and lease.active:
                try:
                    if (
                        scope._live.get(lease.allocation.handle._serial)
                        is not lease.allocation
                    ):
                        scope._dispose(lease.allocation)
                    lease.settle()
                    operation.source_lease = None
                except BaseException as error:
                    operation.failure("release", error)
                    failures.append(error)
                    safe = False
            if (
                safe
                and operation.kind == "import"
                and operation.status != "moved"
                and allocation is not None
            ):
                handoff = allocation.handoff
                if handoff is not None and handoff.custody not in (
                    "copier",
                    "allocation",
                ):
                    custody_error = StateOwnershipError(
                        "Unknown snapshot transfer custody"
                    )
                    operation.failure("release", custody_error)
                    failures.append(custody_error)
                    safe = False
                elif (
                    handoff is None
                    or handoff.custody == "allocation"
                    or not copier._records
                ):
                    try:
                        scope._dispose(allocation)
                        if scope._live.get(allocation.handle._serial) is allocation:
                            scope._live.pop(allocation.handle._serial)
                            scope._released.add(allocation.handle._serial)
                        operation.allocation = None
                    except BaseException as error:
                        operation.failure("release", error)
                        failures.append(error)
                        safe = False
            if (
                safe
                and binding is not None
                and binding.outer is not None
                and not copier._records
                and operation.allocation is None
            ):
                try:
                    binding.outer.settle()
                except BaseException as error:
                    operation.failure("release", error)
                    failures.append(error)
            if not copier._records and not operation._unresolved:
                operation.ready = None
            operation._retire_binding()
            _snapshot_raise(failures)
        finally:
            scope._snapshot_active = was_active

    def _snapshot_failure(
        self,
        snapshots: SnapshotOwner,
        operation: _SnapshotOperation,
        primary: BaseException,
    ) -> None:
        self._snapshot_failed = snapshots._failed = True
        allocation = (
            operation._binding.allocation
            if operation._binding
            else operation.allocation
        )
        if operation.kind == "import" and allocation is not None:
            allocation.clear_origin()
        operation.failure(operation.stage, primary)
        failures = [primary]
        for observe in (snapshots.ledger, self.snapshot_ledger, self._record_peak):
            try:
                observe()
            except BaseException as error:
                operation.failure("failure-accounting", error)
                failures.append(error)
        try:
            self._cleanup_snapshot_operation(operation)
        except BaseException as error:
            failures.extend(_snapshot_leaves(error))
        _snapshot_raise(failures)

    def save_snapshot(
        self,
        state: StateHandle,
        *,
        snapshots: SnapshotOwner,
        revision: Revision,
        expected: ReplayOrigin,
        post_observation: Callable[[], None],
    ) -> SnapshotHandle:
        self._snapshot_preflight(snapshots)
        snapshots._expected(revision, expected)
        if revision.id in snapshots._revisions or len(snapshots._revisions) >= 4:
            raise StateOwnershipError(
                "Revision already reserved or four-revision limit reached"
            )
        allocation = self._get(state)
        if allocation.logits is None or allocation.cache is None:
            raise CompatibilityError("Snapshot source must have a complete readout")
        operation = snapshots._register("save", expected)
        operation.scope = self
        operation.source_lease = _SnapshotSourceLease(self, allocation)
        self._snapshot_operations.append(operation)
        self._snapshot_active = snapshots._active = True
        try:
            operation._admit()
            with _snapshot_window(operation, "save"):
                with _snapshot_window(operation, "validation"):
                    operation._begin_phase("producer", operation.copier)
                    operation._finish_phase("producer", operation.copier)
                    operation._begin_phase("source-value", operation.copier)
                    self.validate(state, retained_tokens=expected.cursor)
                    self.validate_origin(state, expected=expected)
                    operation._finish_phase("source-value", operation.copier)
                with _snapshot_window(operation, "stage"):
                    pending = operation.copier.stage(
                        SourceView(allocation.cache, allocation.logits, state.cursor)
                    )
                snapshots.ledger()
                with _snapshot_window(operation, "validation"):
                    receipt = operation.copier.complete(pending)
                with _snapshot_window(operation, "post-observation"):
                    ready = operation.copier.acknowledge(
                        pending, receipt, post_observation=post_observation
                    )
                with _snapshot_window(operation, "validation"):
                    operation._begin_phase("final-save", operation.copier)
                    self._check_snapshot_registration(operation, operation.copier)
                    snapshots._expected(revision, expected)
                    self.validate(state, retained_tokens=expected.cursor)
                    self.validate_origin(state, expected=expected)
                    assert (
                        allocation.cache is not None and allocation.logits is not None
                    )
                    original = _validate_snapshot(
                        SourceView(allocation.cache, allocation.logits, state.cursor)
                    )
                    self._check_snapshot_registration(operation, operation.copier)
                    record = operation.copier._get(ready)
                    saved = record.payload
                    assert saved is not None
                    fields = _validate_snapshot(saved)
                    if any(
                        slot.tensor is not tensor
                        for slot, tensor in zip(record.slots, fields, strict=True)
                    ):
                        raise StateOwnershipError(
                            "Saved slots differ from the validated payload"
                        )
                    self._check_storage_disjoint(fields, operation=operation)
                    if any(
                        not torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                        for a, b in zip(original, fields, strict=True)
                    ):
                        raise CompatibilityError(
                            "Source bytes changed during snapshot observation"
                        )
                    operation._finish_phase("final-save", operation.copier)
                operation.ready = ready
                operation.handle = SnapshotHandle(snapshots._owner, operation.serial)
                operation.status = "ready"
                operation.source_lease.settle()
                operation.source_lease = None
                return operation.handle
        except BaseException as error:
            self._snapshot_failure(snapshots, operation, error)
            raise
        finally:
            self._snapshot_active = snapshots._active = False

    def materialize_snapshot(
        self,
        snapshot: SnapshotHandle,
        *,
        snapshots: SnapshotOwner,
        revision: Revision,
        expected: ReplayOrigin,
        post_observation: Callable[[], None],
    ) -> StateHandle:
        self._snapshot_preflight(snapshots)
        snapshots._expected(revision, expected)
        saved = snapshots._get(snapshot)
        if saved.origin != expected or saved.ready is None:
            raise CompatibilityError("Snapshot has a different saved origin")
        saved._check_saved(self._weights, snapshots)
        allocation = self._register(expected.cursor)
        operation = snapshots._register("import", expected)
        operation.scope, operation.allocation = self, allocation
        allocation.import_operation = operation
        self._snapshot_operations.append(operation)
        self._snapshot_active = snapshots._active = True
        try:
            operation._admit(saved)
            with _snapshot_window(operation, "import"):
                with _snapshot_window(operation, "stage"):
                    pending = operation.copier.stage(saved.ready)
                self._record_peak()
                self.snapshot_ledger()
                with _snapshot_window(operation, "validation"):
                    receipt = operation.copier.complete(pending)
                with _snapshot_window(operation, "post-observation"):
                    ready = operation.copier.acknowledge(
                        pending, receipt, post_observation=post_observation
                    )
                with _snapshot_window(operation, "validation"):
                    operation._check_work(operation.copier)
                    snapshots._expected(revision, expected)
                    if saved.origin != expected:
                        raise CompatibilityError(
                            "Saved origin changed during observation"
                        )
                    if snapshots._get(snapshot) is not saved:
                        raise StateOwnershipError("Saved snapshot registration differs")
                    self._check_snapshot_registration(operation, operation.copier)
                with _snapshot_window(operation, "transfer"):
                    operation.copier._move_ready(
                        ready, scope=self, state=allocation.handle
                    )
                with _snapshot_window(operation, "validation"):
                    operation._begin_phase("final-import", operation.copier)
                    self._check_snapshot_handoff(allocation, custody="allocation")
                    self.validate(allocation.handle, retained_tokens=expected.cursor)
                    allocation.origin = saved.origin
                    self.validate_origin(allocation.handle, expected=expected)
                    operation._finish_phase("final-import", operation.copier)
                operation.transferred_bytes = operation.copier.ledger().allocated_bytes
                allocation.handoff = None
                operation.allocation = None
                assert operation._binding is not None
                assert operation._binding.outer is not None
                operation._binding.outer.settle()
                operation.status = "moved"
                operation._retire_binding()
                return allocation.handle
        except BaseException as error:
            self._snapshot_failure(snapshots, operation, error)
            raise
        finally:
            self._snapshot_active = snapshots._active = False

    def snapshot_ledger(self) -> SnapshotImportLedger:
        imports = [
            operation
            for operation in self._snapshot_operations
            if operation.kind == "import"
        ]

        def storage() -> Iterator[tuple[int, Tensor]]:
            for operation in imports:
                if operation.status == "moved":
                    continue
                yield from _copy_storage(operation)
                allocation = _operation_allocation(operation)
                if allocation is not None:
                    yield from _allocation_copy_storage(allocation)

        live = _storage_counts(storage())
        self._snapshot_peak = max(self._snapshot_peak, live.total)
        return SnapshotImportLedger(
            tuple(operation.ledger() for operation in self._snapshot_operations),
            live,
            live,
            ByteCounts(
                sum(operation.transferred_bytes.state for operation in imports),
                sum(operation.transferred_bytes.readout for operation in imports),
            ),
            self._snapshot_peak,
            self._closed,
            tuple(
                error
                for operation in self._snapshot_operations
                for error in operation.errors
            ),
        )

    def ledger(self) -> MemoryLedger:
        states, readouts = self._owned_bytes()
        self._record_peak()
        cuda = not self._snapshot_cpu_admitted and self._weights.device.type == "cuda"
        if cuda and not self._closed:
            self._cuda_peak_allocated = max(
                self._cuda_peak_allocated,
                torch.cuda.max_memory_allocated(self._weights.device),
            )
            self._cuda_peak_reserved = max(
                self._cuda_peak_reserved,
                torch.cuda.max_memory_reserved(self._weights.device),
            )
            self._cuda_allocated = torch.cuda.memory_allocated(self._weights.device)
            self._cuda_reserved = torch.cuda.memory_reserved(self._weights.device)
        return MemoryLedger(
            len(self._live),
            states,
            readouts,
            self._peak_bytes,
            self._shared_weight_bytes,
            self._cuda_allocated if cuda else None,
            self._cuda_reserved if cuda else None,
            self._cuda_peak_allocated if cuda else None,
            self._cuda_peak_reserved if cuda else None,
            self._input_tokens,
            self._emitted_tokens,
            self._attempted_input_tokens,
            self._partial_reason is None,
            self._partial_reason,
            _storage_bytes(self._graph.tensors())
            + _storage_bytes(self._graph.tensors(readout=True))
            if self._graph is not None
            else 0,
            int(self._graph.graph is not None)
            + int(self._graph.state_graph is not None)
            if self._graph is not None
            else 0,
            None if self._use_graph else 0,
            "Graph intermediates are covered by CUDA allocator allocated/reserved peaks; explicit workspace tensors are also included in owned state/readout bytes.",
            self._input_tokens - self._preparation_completed,
            self._attempted_input_tokens - self._preparation_attempted,
            self._preparation_completed,
            self._preparation_attempted,
            self._preparation_ns,
            self._preparation_reset_ns,
            tuple(dict(event) for event in self._preparation_events),
            self._graph.imports if self._graph is not None else 0,
            self._graph.exports if self._graph is not None else 0,
            self.execution_policy,
        )

    def replay(self, tokens: Sequence[int]) -> StateHandle:
        return self._consume(None, tuple(tokens))

    def consume(self, state: StateHandle, tokens: Sequence[int]) -> StateHandle:
        """Continue into fresh storage. Input state remains unchanged on error."""
        self.validate(state, retained_tokens=state.cursor)
        return self._consume(state, tuple(tokens))

    def _consume(
        self, parent: StateHandle | None, tokens: tuple[int, ...]
    ) -> StateHandle:
        if not tokens or any(type(t) is not int or not 0 <= t < 32000 for t in tokens):
            raise ValueError("Expected nonempty in-vocabulary integer token IDs")
        cursor = (parent.cursor if parent is not None else 0) + len(tokens)
        if cursor > 2048:
            raise ValueError("Execution is bounded to 2048 consumed tokens")
        allocation = self._register(cursor)
        try:
            self._initialize(allocation, parent)
            assert allocation.cache is not None
            allocation.logits = self._run_tokens(allocation, tokens)
            self._record_peak()
            self.validate(allocation.handle, retained_tokens=cursor)
            if parent is None:
                allocation.replay_tokens_sha256 = token_digest(tokens)
            return allocation.handle
        except BaseException as error:
            self._cleanup_failed(allocation, error)
            raise

    def _initialize(self, allocation: _Allocation, parent: StateHandle | None) -> None:
        self._snapshot_execution_guard(allocation)
        from fla.models.cache_utils import Cache

        allocation.cache = Cache()
        if parent is None:
            return
        source = self._get(parent)
        assert source.cache is not None
        for index, layer in enumerate(source.cache.layers):
            state = cast(dict[str, Any], layer.state)
            copies: list[Tensor] = []
            for tensor in (state["recurrent_state"], *state["conv_state"]):
                clone = tensor.detach().clone()
                allocation.partial.append(clone)
                copies.append(clone)
                self._record_peak()
            allocation.cache.update(
                recurrent_state=copies[0],
                conv_state=tuple(copies[1:]),
                layer_idx=index,
                offset=parent.cursor,
            )
        allocation.cache._seen_tokens = parent.cursor
        allocation.partial.clear()

    def fork(self, parent: StateHandle) -> StateHandle:
        self.validate(parent, retained_tokens=parent.cursor)
        allocation = self._register(parent.cursor)
        allocation.scratch = True
        try:
            self._initialize(allocation, parent)
            source = self._get(parent)
            if source.logits is not None:
                allocation.logits = source.logits.detach().clone()
            self._record_peak()
            self.validate(allocation.handle, retained_tokens=parent.cursor)
            return allocation.handle
        except BaseException as error:
            self._cleanup_failed(allocation, error)
            raise

    def validate(self, state: StateHandle, *, retained_tokens: int) -> None:
        allocation = self._get(state)
        try:
            cache = allocation.cache
            if state.cursor != retained_tokens or retained_tokens <= 0 or cache is None:
                raise CompatibilityError("State cursor differs from retained IDs")
            self._validate_cache(cache, retained_tokens)
            if self._graph is not None:
                self._check_workspace_storage(self._graph)
        except BaseException:
            allocation.clear_origin()
            raise

    def bind_origin(
        self, state: StateHandle, *, tokens: TokenIds, origin: ReplayOrigin
    ) -> None:
        """Consume a fresh replay's binding opportunity after structural validation."""
        allocation = self._get(state)
        self._snapshot_execution_guard(allocation)
        replay_digest = allocation.replay_tokens_sha256
        allocation.replay_tokens_sha256 = None
        if allocation.scratch or allocation.origin is not None or replay_digest is None:
            raise CompatibilityError("Only a fresh validated replay may bind an origin")
        if (
            type(origin) is not ReplayOrigin
            or state.cursor != origin.cursor
            or len(tokens) != origin.cursor
            or token_digest(tokens) != origin.tokens_sha256
            or replay_digest != origin.tokens_sha256
        ):
            raise CompatibilityError("Replay origin differs from the replayed tokens")
        allocation.origin = origin

    def validate_origin(self, state: StateHandle, *, expected: ReplayOrigin) -> None:
        allocation = self._get(state)
        if (
            type(expected) is not ReplayOrigin
            or allocation.scratch
            or allocation.origin != expected
            or state.cursor != expected.cursor
        ):
            raise CompatibilityError("State does not have the expected replay origin")

    def _validate_cache(
        self, cache: Cache | None, retained_tokens: int, *, check_finite: bool = True
    ) -> None:
        from fla.models.cache_utils import Cache, FLALayer

        if cache is None or type(cache) is not Cache or len(cache.layers) != LAYERS:
            raise CompatibilityError("Expected the exact pinned Cache and 24 layers")
        if (
            cache._seen_tokens != retained_tokens
            or cache.layer_class_to_replicate is not FLALayer
            or cache.offloading
            or any(
                value is not None
                for key, value in vars(cache).items()
                if key
                not in {
                    "layers",
                    "layer_class_to_replicate",
                    "offloading",
                    "_seen_tokens",
                }
            )
        ):
            raise CompatibilityError("Unknown or inconsistent cache metadata")
        pointers: set[int] = set()
        for index, layer in enumerate(cache.layers):
            if (
                type(layer) is not FLALayer
                or layer.get_seq_length() != retained_tokens
                or not layer.is_initialized
                or layer.window_size is not None
                or layer.is_sliding
            ):
                raise CompatibilityError(f"Invalid layer metadata at {index}")
            allowed_metadata = {
                "keys",
                "values",
                "is_initialized",
                "state",
                "_seen_tokens",
                "window_size",
                "is_sliding",
                "device",
            }
            if any(
                value is not None
                for key, value in vars(layer).items()
                if key not in allowed_metadata
            ):
                raise CompatibilityError(
                    f"Unknown persistent layer metadata at {index}"
                )
            if layer.keys is not None or layer.values is not None:
                raise CompatibilityError("Unexpected KV cache storage")
            fields = layer.state
            if not isinstance(fields, dict) or set(fields) != {
                "recurrent_state",
                "conv_state",
                "attn_state",
                "ffn_state",
            }:
                raise CompatibilityError(f"Unknown persistent fields at layer {index}")
            if fields["attn_state"] is not None or fields["ffn_state"] is not None:
                raise CompatibilityError("Unexpected attention or auxiliary state")
            conv = fields["conv_state"]
            if not isinstance(conv, tuple) or len(conv) != 3:
                raise CompatibilityError("Expected three convolution buffers")
            for tensor, shape, dtype in (
                (fields["recurrent_state"], (1, 4, 256, 256), torch.float32),
                *((value, (1, 1024, 4), torch.bfloat16) for value in conv),
            ):
                if (
                    not isinstance(tensor, Tensor)
                    or tuple(tensor.shape) != shape
                    or tensor.dtype != dtype
                    or tensor.device != self._weights.device
                    or not tensor.is_contiguous()
                    or tensor.requires_grad
                    or (check_finite and not bool(torch.isfinite(tensor).all()))
                ):
                    raise CompatibilityError(
                        f"Invalid persistent tensor at layer {index}"
                    )
                pointer = tensor.untyped_storage().data_ptr()
                if pointer in pointers:
                    raise CompatibilityError("Persistent fields alias each other")
                pointers.add(pointer)
            if torch.device(layer.device) != self._weights.device:
                raise CompatibilityError("Layer device metadata differs")

    def _check_workspace_storage(self, workspace: _TokenGraph) -> None:
        self._check_storage_disjoint(
            (*workspace.tensors(), *workspace.tensors(readout=True)),
            workspace=workspace,
        )

    @contextmanager
    def _lease(self, allocation: _Allocation, token: int) -> Iterator[_TokenGraph]:
        self._snapshot_execution_guard(allocation)
        self._get(allocation.handle)
        if self._leased or self._closed or self._closing:
            raise StateOwnershipError("Token graph workspace already leased or closed")
        if self._graph is not None and self._graph.failed:
            raise StateOwnershipError("Failed token graph workspace cannot be reused")
        if not self._weights.frozen_eval:
            raise CompatibilityError("Weights must be live, frozen and in eval mode")
        self._leased = True
        try:
            assert allocation.cache is not None
            self._validate_cache(
                allocation.cache, allocation.cache.get_seq_length(), check_finite=False
            )
            if self._graph is None:
                self._graph = _TokenGraph(self)
                self._graph.prepare(allocation.cache, token)
            self._graph.enter(allocation.cache)
            yield self._graph
        except BaseException as error:
            primary = _execution_error(error)
            if self._graph is not None:
                self._graph.failed = True
                failures: list[BaseException] = []
                try:
                    self._record_peak()
                except BaseException as accounting:
                    failures.append(accounting)
                try:
                    self._graph.close()
                except BaseException as cleanup:
                    failures.append(cleanup)
                if failures:
                    raise BaseExceptionGroup(
                        "Token graph operation and cleanup failed", [primary, *failures]
                    ) from None
            if primary is not error:
                raise primary from primary.__cause__
            raise
        finally:
            self._leased = False

    def fingerprint(self, state: StateHandle) -> str:
        """Hash content and cursors outside measured execution intervals."""
        self.validate(state, retained_tokens=state.cursor)
        allocation = self._get(state)
        assert allocation.cache is not None
        digest = hashlib.sha256(str(state.cursor).encode())
        digest.update(str(allocation.cache._seen_tokens).encode())
        for layer in allocation.cache.layers:
            digest.update(str(layer.get_seq_length()).encode())
        for tensor in _state_tensors(allocation.cache):
            digest.update(tensor_digest(tensor).encode())
        if allocation.logits is not None:
            digest.update(tensor_digest(allocation.logits).encode())
        return digest.hexdigest()

    def inventory(self, state: StateHandle) -> list[dict[str, object]]:
        self.validate(state, retained_tokens=state.cursor)
        allocation = self._get(state)
        assert allocation.cache is not None
        return [
            {
                "layer": i,
                "cursor": layer.get_seq_length(),
                "fields": [
                    {
                        "shape": list(t.shape),
                        "dtype": str(t.dtype),
                        "device": str(t.device),
                        "bytes": t.numel() * t.element_size(),
                    }
                    for t in _state_tensors_for_layer(layer.state)
                ],
            }
            for i, layer in enumerate(allocation.cache.layers)
        ]

    def read_logits(self, state: StateHandle) -> Tensor:
        """Return a detached CPU copy owned by the caller, outside the state ledger."""
        allocation = self._get(state)
        if allocation.logits is None:
            raise CompatibilityError("Snapshot has no readout")
        return allocation.logits.detach().to(device="cpu", copy=True)

    def answer(self, state: StateHandle, query: Query) -> tuple[int, ...]:
        """Advance a fork only. The runtime releases scratch in its finally path."""
        if (
            type(query.max_new_tokens) is not int
            or not 1 <= query.max_new_tokens <= 128
        ):
            raise ValueError("Answer length must be between 1 and 128")
        allocation = self._get(state)
        self._snapshot_execution_guard(allocation)
        if not allocation.scratch:
            raise StateOwnershipError("Only a fork may consume question tokens")
        answer: list[int] = []
        try:
            if self._use_graph:
                self._answer_graph(allocation, query, answer)
            else:
                self._advance_scratch(allocation, query.tokens)
                for index in range(query.max_new_tokens):
                    assert allocation.logits is not None
                    token = int(allocation.logits[0, -1].argmax().item())
                    answer.append(token)
                    self._emitted_tokens += 1
                    if token == 2 or index == query.max_new_tokens - 1:
                        break
                    self._advance_scratch(allocation, (token,))
        except BaseException as error:
            if isinstance(error, Exception):
                raise AnswerError(error, tuple(answer)) from error
            # Keep interruption identity and ordered grouped leaves while exposing
            # output to the runtime's partial-answer path.
            error.__dict__["partial_tokens"] = tuple(answer)
            raise
        return tuple(answer)

    def _answer_graph(
        self, allocation: _Allocation, query: Query, answer: list[int]
    ) -> None:
        self._snapshot_execution_guard(allocation)
        if not query.tokens or any(
            type(t) is not int or not 0 <= t < 32000 for t in query.tokens
        ):
            raise ValueError("Expected nonempty in-vocabulary integer token IDs")
        if allocation.handle.cursor + len(query.tokens) > 2048:
            raise ValueError("Execution is bounded to 2048 consumed tokens")
        allocation.clear_origin()
        with self._lease(allocation, query.tokens[0]) as workspace:
            for token in query.tokens:
                workspace.step(token)
            workspace.validate_boundary()
            for index in range(query.max_new_tokens):
                assert workspace.logits is not None
                token = int(workspace.logits[0, -1].argmax().item())
                answer.append(token)
                self._emitted_tokens += 1
                if token == 2 or index == query.max_new_tokens - 1:
                    break
                if workspace.cursor >= 2048:
                    raise ValueError("Execution is bounded to 2048 consumed tokens")
                workspace.step(token)
                workspace.validate_boundary()
            workspace.export(allocation)
            object.__setattr__(allocation.handle, "cursor", workspace.cursor)
            self._record_peak()
            self.validate(allocation.handle, retained_tokens=workspace.cursor)

    def _advance_scratch(
        self, allocation: _Allocation, tokens: tuple[int, ...]
    ) -> None:
        self._snapshot_execution_guard(allocation)
        if not tokens or any(type(t) is not int or not 0 <= t < 32000 for t in tokens):
            raise ValueError("Expected nonempty in-vocabulary integer token IDs")
        cursor = allocation.handle.cursor + len(tokens)
        if cursor > 2048:
            raise ValueError("Execution is bounded to 2048 consumed tokens")
        assert allocation.cache is not None
        allocation.logits = self._run_tokens(allocation, tokens)
        object.__setattr__(allocation.handle, "cursor", cursor)
        self._record_peak()
        self.validate(allocation.handle, retained_tokens=cursor)

    def _run_tokens(self, allocation: _Allocation, tokens: tuple[int, ...]) -> Tensor:
        self._snapshot_execution_guard(allocation)
        allocation.clear_origin()
        cache = allocation.cache
        assert cache is not None
        if not self.token_step:
            return self._run_forward(cache, tokens)
        if self._use_graph:
            if not cache.layers:
                allocation.logits = self._run_forward(cache, tokens[:1])
                tokens = tokens[1:]
                if not tokens:
                    return allocation.logits
            with self._lease(allocation, tokens[0]) as workspace:
                for token in tokens:
                    workspace.step(token)
                workspace.validate_boundary()
                return workspace.export(allocation)
        result: Tensor | None = None
        for token in tokens:
            result = self._run_forward(cache, (token,))
        assert result is not None
        return result

    def _run_forward(self, cache: Cache, tokens: tuple[int, ...]) -> Tensor:
        result = self._account_forward(
            len(tokens), lambda: self._weights._forward(cache, tokens)
        )
        cache._seen_tokens = cache.get_seq_length()
        return result

    def _prepare_forward(self, stage: str, operation: Callable[[], Tensor]) -> Tensor:
        row: dict[str, object] = {
            "stage": stage,
            "input_tokens": 1,
            "status": "attempted",
        }
        self._preparation_events.append(row)
        start = time.perf_counter_ns()
        try:
            result = self._account_forward(1, operation, preparation=True)
            row["status"] = "completed"
            return result
        finally:
            row["wall_ns"] = time.perf_counter_ns() - start

    def _account_forward(
        self, count: int, operation: Callable[[], Tensor], *, preparation: bool = False
    ) -> Tensor:
        self._attempted_input_tokens += count
        if preparation:
            self._preparation_attempted += count
        try:
            result = operation()
        except BaseException as error:
            primary = _execution_error(error)
            self._partial_reason = f"{'Preparation' if preparation else 'Forward'} failed after an unknown subset of {count} tokens: {type(error).__name__}"
            try:
                self._record_peak()
            except BaseException as accounting:
                raise BaseExceptionGroup(
                    "Forward and failure accounting failed", [primary, accounting]
                ) from None
            if primary is not error:
                raise primary from primary.__cause__
            raise
        self._input_tokens += count
        if preparation:
            self._preparation_completed += count
        return result

    def _cleanup_failed(self, allocation: _Allocation, primary: BaseException) -> None:
        allocation.clear_origin()
        try:
            self.release(allocation.handle)
        except BaseException as cleanup:
            raise BaseExceptionGroup(
                "State operation and cleanup failed", [primary, cleanup]
            ) from None

    def release(self, state: StateHandle) -> None:
        if self._snapshot_active:
            raise StateOwnershipError("Cannot release during a snapshot operation")
        if state._owner is not self._owner:
            raise StateOwnershipError("Cannot release a foreign handle")
        if state._serial in self._released:
            return
        if self._leased:
            raise StateOwnershipError("Cannot release state during a token graph lease")
        allocation = self._get(state, for_release=True)
        if any(
            (
                lease := operation._binding.source_lease
                if operation._binding
                else operation.source_lease
            )
            is not None
            and lease.active
            and lease.allocation is allocation
            for operation in self._snapshot_operations
        ):
            raise StateOwnershipError("Cannot release a leased snapshot source")
        operation = allocation.import_operation
        if operation is not None and operation.status != "moved":
            self._cleanup_snapshot_operation(operation)
            if state._serial in self._released:
                return
            raise StateOwnershipError("Snapshot import custody remains unresolved")
        allocation.clear_origin()
        if operation is None:
            self._dispose(allocation)
        else:
            try:
                with _snapshot_window(operation, "release"):
                    self._dispose(allocation)
            except BaseException as error:
                operation.failure("release", error)
                raise
        del self._live[state._serial]
        self._released.add(state._serial)

    def _dispose(self, allocation: _Allocation) -> None:
        allocation.clear_origin()
        allocation.cache = None
        allocation.partial.clear()
        allocation.logits = None
        allocation.handoff = None
        if allocation.import_operation is not None:
            allocation.import_operation.allocation = None

    def close(self) -> None:
        if self._snapshot_cpu_admitted:
            self._close_cpu_snapshot_storage()
        else:
            self._close_owned(self.ledger)

    def _cpu_snapshot_close(self, snapshots: SnapshotOwner) -> None:
        """Dispose admitted CPU storage without querying a changed device setting."""
        if self._closed:
            return
        bindings = [
            operation._binding
            for operation in self._snapshot_operations
            if operation._binding is not None
        ]
        weights = self._snapshot_cpu_weights or (
            bindings[0].weights if bindings else self._weights
        )
        if (
            snapshots._registered_weights is not weights
            or snapshots not in weights._snapshot_owners
        ):
            raise StateOwnershipError("CPU cleanup requires its admitted context")
        self._close_cpu_snapshot_storage()

    def _close_cpu_snapshot_storage(self) -> None:
        if self._graph is not None or self._use_graph:
            raise CompatibilityError("CPU cleanup cannot release graph storage")

        def owned_tensors() -> Iterator[Tensor]:
            for allocation in self._live.values():
                yield from allocation.partial
                if allocation.cache is not None:
                    yield from _state_tensors(allocation.cache)
                if allocation.logits is not None:
                    yield allocation.logits
                if allocation.handoff is not None:
                    yield from _state_tensors(allocation.handoff.payload.cache)
                    yield allocation.handoff.payload.logits
            for operation in self._snapshot_operations:
                yield from _operation_storage(operation)

        if any(tensor.device.type != "cpu" for tensor in owned_tensors()):
            raise CompatibilityError("CPU cleanup found non-CPU owned storage")
        self._close_owned(lambda: None)

    def _close_owned(self, observe: Callable[[], object]) -> None:
        if self._snapshot_active:
            raise StateOwnershipError("Cannot close during a snapshot operation")
        if self._closed:
            return
        if self._leased:
            raise StateOwnershipError("Cannot close a leased token graph workspace")
        self._closing = True
        registered_weights = {self._weights}
        if self._snapshot_cpu_weights is not None:
            registered_weights.add(self._snapshot_cpu_weights)
        registered_weights.update(
            operation._binding.weights
            for operation in self._snapshot_operations
            if operation._binding is not None
        )
        failures: list[BaseException] = []
        for operation in self._snapshot_operations:
            if operation.kind == "import" and operation.status != "moved":
                try:
                    self._cleanup_snapshot_operation(operation)
                except BaseException as error:
                    failures.append(error)
        try:
            observe()
        except BaseException as error:
            failures.append(error)
        if self._graph is not None:
            try:
                self._graph.close()
            except BaseException as error:
                failures.append(error)
        for allocation in tuple(self._live.values()):
            try:
                self.release(allocation.handle)
            except BaseException as error:
                failures.append(error)
        try:
            observe()
        except BaseException as error:
            failures.append(error)
        snapshot_storage = any(
            operation.kind == "import"
            and (
                operation._owned_copier().ledger().live_bytes.total
                or operation._owned_copier().ledger().borrowed_sources
                or operation._unresolved
                or operation._binding is not None
            )
            or (
                lease := operation._binding.source_lease
                if operation._binding
                else operation.source_lease
            )
            is not None
            and lease.active
            for operation in self._snapshot_operations
        )
        if (
            not self._live
            and not snapshot_storage
            and (self._graph is None or self._graph.closed)
        ):
            self._closed = True
            for weights in registered_weights:
                weights._scopes.discard(self)
            self._snapshot_cpu_weights = None
        if failures:
            raise BaseExceptionGroup("State scope cleanup failed", failures)


def _state_tensors_for_layer(state: Mapping[str, object]) -> Iterator[Tensor]:
    recurrent = state["recurrent_state"]
    assert isinstance(recurrent, Tensor)
    yield recurrent
    conv = state["conv_state"]
    assert isinstance(conv, tuple)
    yield from conv
