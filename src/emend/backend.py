"""Pinned FLA inference and treatment-scoped complete state storage.

Import this optional module explicitly. The core context package has no tensor
runtime dependency. Only a private study runtime should receive StateBackend.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import torch
from torch import Tensor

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


class AnswerError(BackendError):
    """A failed question retains every token emitted before its failure."""

    def __init__(self, cause: Exception, partial_tokens: tuple[int, ...]) -> None:
        kind = getattr(cause, "kind", "backend")
        if kind not in ("oom", "device", "synchronization", "backend"):
            kind = "backend"
        super().__init__(
            str(cause),
            kind=cast(Literal["oom", "device", "synchronization", "backend"], kind),
        )
        self.partial_tokens = partial_tokens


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
        if self._scopes:
            raise StateOwnershipError(
                "Close all treatment scopes before shared weights"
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


@dataclass
class _Allocation:
    handle: StateHandle
    cache: Cache | None = None
    partial: list[Tensor] = field(default_factory=list)
    logits: Tensor | None = None
    scratch: bool = False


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
        weights._scopes.add(self)

    def _register(self, cursor: int) -> _Allocation:
        if self._closed or self._closing:
            raise StateOwnershipError("State scope is closed")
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

        states = _storage_bytes(tensors())
        logits = _storage_bytes(
            a.logits for a in self._live.values() if a.logits is not None
        )
        return states, logits

    def ledger(self) -> MemoryLedger:
        states, readouts = self._owned_bytes()
        self._record_peak()
        cuda = self._weights.device.type == "cuda"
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
            allocation.logits = self._run_tokens(allocation.cache, tokens)
            self._record_peak()
            self.validate(allocation.handle, retained_tokens=cursor)
            return allocation.handle
        except BaseException as error:
            self._cleanup_failed(allocation, error)
            raise

    def _initialize(self, allocation: _Allocation, parent: StateHandle | None) -> None:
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
        cache = allocation.cache
        if state.cursor != retained_tokens or retained_tokens <= 0 or cache is None:
            raise CompatibilityError("State cursor differs from retained IDs")
        from fla.models.cache_utils import Cache, FLALayer

        if type(cache) is not Cache or len(cache.layers) != LAYERS:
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
                    or not bool(torch.isfinite(tensor).all())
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
        if not allocation.scratch:
            raise StateOwnershipError("Only a fork may consume question tokens")
        answer: list[int] = []
        try:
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

    def _advance_scratch(
        self, allocation: _Allocation, tokens: tuple[int, ...]
    ) -> None:
        if not tokens or any(type(t) is not int or not 0 <= t < 32000 for t in tokens):
            raise ValueError("Expected nonempty in-vocabulary integer token IDs")
        cursor = allocation.handle.cursor + len(tokens)
        if cursor > 2048:
            raise ValueError("Execution is bounded to 2048 consumed tokens")
        assert allocation.cache is not None
        allocation.logits = self._run_tokens(allocation.cache, tokens)
        object.__setattr__(allocation.handle, "cursor", cursor)
        self._record_peak()
        self.validate(allocation.handle, retained_tokens=cursor)

    def _run_tokens(self, cache: Cache, tokens: tuple[int, ...]) -> Tensor:
        if not self.token_step:
            return self._run_forward(cache, tokens)
        result: Tensor | None = None
        for token in tokens:
            result = self._run_forward(cache, (token,))
        assert result is not None
        return result

    def _run_forward(self, cache: Cache, tokens: tuple[int, ...]) -> Tensor:
        self._attempted_input_tokens += len(tokens)
        try:
            result = self._weights._forward(cache, tokens)
        except BaseException as error:
            self._partial_reason = f"Forward failed after an unknown subset of {len(tokens)} tokens: {type(error).__name__}"
            try:
                self._record_peak()
            except BaseException as accounting:
                raise BaseExceptionGroup(
                    "Forward and failure accounting failed", [error, accounting]
                ) from None
            raise
        cache._seen_tokens = cache.get_seq_length()
        self._input_tokens += len(tokens)
        return result

    def _cleanup_failed(self, allocation: _Allocation, primary: BaseException) -> None:
        try:
            self.release(allocation.handle)
        except BaseException as cleanup:
            raise BaseExceptionGroup(
                "State operation and cleanup failed", [primary, cleanup]
            ) from None

    def release(self, state: StateHandle) -> None:
        if state._owner is not self._owner:
            raise StateOwnershipError("Cannot release a foreign handle")
        if state._serial in self._released:
            return
        allocation = self._get(state, for_release=True)
        self._dispose(allocation)
        del self._live[state._serial]
        self._released.add(state._serial)

    def _dispose(self, allocation: _Allocation) -> None:
        allocation.cache = None
        allocation.partial.clear()
        allocation.logits = None

    def close(self) -> None:
        if self._closed:
            return
        self._closing = True
        failures: list[BaseException] = []
        try:
            self.ledger()
        except BaseException as error:
            failures.append(error)
        for allocation in tuple(self._live.values()):
            try:
                self.release(allocation.handle)
            except BaseException as error:
                failures.append(error)
        try:
            self.ledger()
        except BaseException as error:
            failures.append(error)
        if not self._live:
            self._closed = True
            self._weights._scopes.discard(self)
        if failures:
            raise BaseExceptionGroup("State scope cleanup failed", failures)


def _state_tensors_for_layer(state: Mapping[str, object]) -> Iterator[Tensor]:
    recurrent = state["recurrent_state"]
    assert isinstance(recurrent, Tensor)
    yield recurrent
    conv = state["conv_state"]
    assert isinstance(conv, tuple)
    yield from conv
