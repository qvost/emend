"""Opt-in pinned CUDA checks. All generated evidence stays under artifacts/."""

from __future__ import annotations

import argparse
import ast
import importlib.metadata
import json
import os
import platform
import resource
import shlex
import shutil
import subprocess
import sys
import time
import traceback
import types
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

CALIBRATION_SHA256 = "f407845890377a24d9c5213d2fd0b75826f1ea5ca151ced4b95397f755923287"


def prepare_environment(cache: Path) -> None:
    for name, directory in {
        "HF_HOME": "huggingface",
        "TRITON_CACHE_DIR": "triton",
        "TORCHINDUCTOR_CACHE_DIR": "torch",
        "TMPDIR": "tmp",
        "UV_CACHE_DIR": "uv",
    }.items():
        path = cache / directory
        path.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(name, str(path))
    for name, value in {
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MAX_JOBS": "1",
        "TRITON_NUM_THREADS": "1",
        "FLA_CONV_BACKEND": "triton",
        "FLA_USE_TMA": "0",
        "HF_HUB_DISABLE_XET": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }.items():
        os.environ.setdefault(name, value)


def save(path: Path, report: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, default=str) + "\n")


@dataclass(frozen=True)
class ResourceGate:
    host_bytes: int
    device_bytes: int

    def check(self, label: str) -> dict[str, object]:
        import torch

        torch.cuda.synchronize()
        host = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        allocated = torch.cuda.max_memory_allocated()
        reserved = torch.cuda.max_memory_reserved()
        if host > self.host_bytes or max(allocated, reserved) > self.device_bytes:
            raise MemoryError(
                f"Resource ceiling exceeded at {label}: host={host}, allocated={allocated}, reserved={reserved}"
            )
        return {
            "label": label,
            "host_lifetime_hwm_bytes": host,
            "cuda_peak_allocated_bytes": allocated,
            "cuda_peak_reserved_bytes": reserved,
        }


def resource_gate(cache: Path, report: dict[str, object]) -> ResourceGate:
    import torch

    free, total = torch.cuda.mem_get_info()
    available = next(
        int(line.split()[1]) * 1024
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemAvailable:")
    )
    margin = 512 * 1024 * 1024
    host = min(3 * 1024**3, available - margin)
    device = min(free, int(total * 0.85)) - margin
    disk = shutil.disk_usage(cache).free
    if host < 2560 * 1024**2 or device < 2 * 1024**3 or disk < 4 * 1024**3:
        raise MemoryError(
            f"Insufficient admission resources: host ceiling {host}, device ceiling {device}, disk {disk}"
        )
    report["resource_admission"] = {
        "available_host_bytes": available,
        "free_cuda_bytes": free,
        "total_cuda_bytes": total,
        "disk_free_bytes": disk,
        "margin_bytes": margin,
        "host_lifetime_hwm_ceiling_bytes": host,
        "cuda_allocated_and_reserved_ceiling_bytes": device,
        "policy": "Ceilings frozen before model load. Enforce after every phase, before continuation, and at teardown.",
        "isolated_host_peak": "unmeasured",
    }
    return ResourceGate(host, device)


def reference_files(directory: Path) -> dict[str, Path]:
    from emend.backend import file_digest

    directory.mkdir(parents=True, exist_ok=True)
    sources = {
        "original-mlp.py": (
            "9cf5402dafe9501086ac30482479d4cf22f05c9a/fla/modules/mlp.py",
            "c9341c28ca3050023947c4f881207a90b12cb5901f3afc1ce10d80c252541797",
        ),
        "original-layer.py": (
            "be6f0015569f1a818e5ab7e31052242ee99abed1/fla/layers/gated_deltanet.py",
            "701cbd7199adcb2e5400e09d244e8310c47a5be0a2d72b02ce67fb73327ac9c9",
        ),
    }
    result = {}
    for filename, (suffix, expected) in sources.items():
        path = directory / filename
        if not path.exists():
            with urllib.request.urlopen(
                "https://raw.githubusercontent.com/fla-org/flash-linear-attention/"
                + suffix,
                timeout=30,
            ) as response:
                path.write_bytes(response.read())
        if file_digest(path) != expected:
            raise ValueError(f"Historical reference hash mismatch for {filename}")
        result[filename] = path
    return result


def error_metrics(actual: Any, expected: Any) -> dict[str, float]:
    import torch

    difference = actual.float() - expected.float()
    rms = float(difference.square().mean().sqrt())
    reference_rms = float(expected.float().square().mean().sqrt())
    return {
        "max_abs": float(difference.abs().max()),
        "rms": rms,
        "relative_rms": rms / max(reference_rms, 1e-12),
        "reference_max_abs": float(expected.float().abs().max()),
        "finite": bool(torch.isfinite(actual).all() and torch.isfinite(expected).all()),
    }


def mlp_reference(
    weights: Any, snapshot: Path, refs: dict[str, Path]
) -> list[dict[str, object]]:
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open

    from emend.backend import split_packed_mlp

    source = refs["original-mlp.py"].read_text()
    tree = ast.parse(source)
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "GatedMLP"
    )
    forward = next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "forward"
    )
    # Execute the pinned original forward with its unchanged projection/chunk order.
    namespace: dict[str, Any] = {
        "torch": torch,
        "Optional": Any,
        "Any": Any,
        "Unpack": Any,
        "swiglu": lambda gate, up: F.silu(gate) * up,
    }
    namespace["swiglu_linear"] = lambda gate, up, w, bias: F.linear(
        F.silu(gate) * up, w, bias
    )
    forward.returns = None
    for arg in forward.args.args:
        arg.annotation = None
    if forward.args.kwarg is not None:
        forward.args.kwarg.annotation = None
    module = ast.Module(body=[forward], type_ignores=[])
    exec(
        compile(
            ast.fix_missing_locations(module), str(refs["original-mlp.py"]), "exec"
        ),
        namespace,
    )
    original_forward = namespace["forward"]
    rows: list[dict[str, object]] = []
    with safe_open(
        snapshot / "model.safetensors", framework="pt", device="cpu"
    ) as handle:
        for index, block in enumerate(weights._model.model.layers):
            packed = handle.get_tensor(f"model.layers.{index}.mlp.gate_proj.weight")
            gate, up = split_packed_mlp(packed)
            assert torch.equal(block.mlp.gate_proj.weight.cpu(), gate)
            assert torch.equal(block.mlp.up_proj.weight.cpu(), up)
            for length in (1, 65):
                probe = torch.sin(
                    torch.arange(length * 1024, device="cuda", dtype=torch.float32)
                    * 0.013
                    + index
                ).reshape(1, length, 1024)
                for dtype, relative, absolute in (
                    (torch.float32, 2e-5, 2e-5),
                    (torch.bfloat16, 0.02, 0.002),
                ):
                    x = probe.to(dtype)
                    w = packed.to(device="cuda", dtype=dtype)
                    down = block.mlp.down_proj.weight.to(dtype)
                    old = types.SimpleNamespace(
                        gate_proj=lambda x, w=w: F.linear(x, w),
                        down_proj=lambda x, down=down: F.linear(x, down),
                        fuse_swiglu=False,
                    )
                    expected = original_forward(old, x)
                    if dtype == torch.float32:
                        g = F.linear(x, block.mlp.gate_proj.weight.float())
                        u = F.linear(x, block.mlp.up_proj.weight.float())
                        actual = F.linear(F.silu(g) * u, down)
                    else:
                        actual = block.mlp(x)
                    metrics = error_metrics(actual, expected)
                    row: dict[str, object] = {
                        "layer": index,
                        "length": length,
                        "dtype": str(dtype),
                        **metrics,
                    }
                    rows.append(row)
                    if (
                        not metrics["finite"]
                        or metrics["relative_rms"] > relative
                        or metrics["max_abs"]
                        > absolute + relative * metrics["reference_max_abs"]
                    ):
                        raise ValueError(
                            f"Packed/split numerical reference failed: {row}"
                        )
    return rows


def layer_reference(weights: Any, refs: dict[str, Path]) -> list[dict[str, object]]:
    import torch
    from einops import rearrange
    from fla.ops.gated_delta_rule import (
        chunk_gated_delta_rule,
        fused_recurrent_gated_delta_rule,
    )
    from torch.nn import functional as F

    from emend.backend import tensor_digest

    tree = ast.parse(refs["original-layer.py"].read_text())
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "GatedDeltaNet"
    )
    references = [
        node.lineno
        for node in ast.walk(cls)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
        and node.attr == "D"
    ]
    if sorted(references) != [129, 130]:
        raise ValueError("Historical D exclusion proof changed")
    forward = next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "forward"
    )

    def wrapper(function: Callable[..., Any]) -> Callable[..., Any]:
        def run(**kwargs: Any) -> Any:
            kwargs.pop("head_first", None)
            output, state = function(**kwargs, state_v_first=False)
            return output, state

        return run

    namespace: dict[str, Any] = {
        "torch": torch,
        "F": F,
        "rearrange": rearrange,
        "chunk_gated_delta_rule": wrapper(chunk_gated_delta_rule),
        "fused_recurrent_gated_delta_rule": wrapper(fused_recurrent_gated_delta_rule),
    }
    forward.returns = None
    for arg in forward.args.args:
        arg.annotation = None
    if forward.args.kwarg is not None:
        forward.args.kwarg.annotation = None
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[forward], type_ignores=[])),
            str(refs["original-layer.py"]),
            "exec",
        ),
        namespace,
    )
    layer = weights._model.model.layers[0].attn
    old_forward = types.MethodType(namespace["forward"], layer)
    rows: list[dict[str, object]] = []
    for length in (1, 65):
        x = (
            torch.sin(
                torch.arange(length * 1024, device="cuda", dtype=torch.float32) * 0.013
            )
            .reshape(1, length, 1024)
            .bfloat16()
        )
        layer.D = torch.nn.Parameter(
            torch.full((4,), 0.94921875, device="cuda", dtype=torch.bfloat16),
            requires_grad=False,
        )
        original = old_forward(x, use_cache=False)[0]
        layer.D.zero_()
        zeroed = old_forward(x, use_cache=False)[0]
        del layer.D
        if tensor_digest(original) != tensor_digest(zeroed):
            raise ValueError("Historical layer depends on quarantined D")
        current = layer(x, use_cache=False)[0]
        metrics = error_metrics(current, original)
        rows.append(
            {"layer": 0, "length": length, "D_perturbation_exact": True, **metrics}
        )
        if (
            not metrics["finite"]
            or metrics["relative_rms"] > 0.02
            or metrics["max_abs"] > 0.002 + 0.02 * metrics["reference_max_abs"]
        ):
            raise ValueError(
                f"Changed layer path differs from historical formula: {rows[-1]}"
            )
    return rows


def run(args: argparse.Namespace, report: dict[str, object]) -> None:
    import torch
    from tokenizers import Tokenizer

    from emend.backend import (
        FLA_REVISION,
        MODEL_ID,
        MODEL_REVISION,
        FrozenModel,
        file_digest,
    )
    from emend.context import Query

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gate = resource_gate(args.cache_root, report)
    windows = [gate.check("before_load")]
    report["resource_windows"] = windows
    snapshot = args.snapshot
    if args.download:
        from huggingface_hub import snapshot_download

        snapshot = Path(
            snapshot_download(
                MODEL_ID,
                revision=MODEL_REVISION,
                max_workers=1,
                allow_patterns=[
                    "config.json",
                    "model.safetensors",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "README.md",
                ],
            )
        )
    if snapshot is None:
        raise ValueError("Pass --snapshot or --download explicitly")
    refs = reference_files(args.output.parent / "reference")
    report["fixed_reference_thresholds"] = {
        "FP32_MLP_relative_rms": 2e-5,
        "FP32_MLP_max_abs": "2e-5 + 2e-5 * reference_max",
        "BF16_MLP_and_layer_relative_rms": 0.02,
        "BF16_max_abs": "0.002 + 0.02 * reference_max",
        "reason": "FP32 roundoff and a small number of BF16 rounding steps; fixed before first probe",
    }
    report["reference_files"] = {name: file_digest(path) for name, path in refs.items()}
    report["environment"] = {
        "python": platform.python_version(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in (
                "torch",
                "triton",
                "transformers",
                "tokenizers",
                "safetensors",
                "flash-linear-attention",
            )
        },
        "fla_revision": FLA_REVISION,
        "cuda_runtime": torch.version.cuda,
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
        ).strip(),
        "gpu": str(torch.cuda.get_device_properties(0)),
        "bf16_supported": torch.cuda.is_bf16_supported(),
        "load_average": os.getloadavg(),
        "cpu_count": os.cpu_count(),
        "uv_lock_sha256": file_digest(Path(__file__).resolve().parents[1] / "uv.lock"),
        "gpu_duration": "unmeasured",
        "isolated_host_peak": "unmeasured",
    }
    save(args.output, report)
    start = time.perf_counter_ns()
    torch.cuda.reset_peak_memory_stats()
    weights = FrozenModel.load(snapshot)
    try:
        weights.synchronize()
        report["cold_load_wall_ns"] = time.perf_counter_ns() - start
        report["provenance"] = weights.provenance
        windows.append(gate.check("cold_load"))
        torch.cuda.reset_peak_memory_stats()
        save(args.output, report)
        with torch.no_grad():
            start = time.perf_counter_ns()
            report["mlp_reference"] = mlp_reference(weights, snapshot, refs)
            save(args.output, report)
            report["layer_reference"] = layer_reference(weights, refs)
            report["reference_wall_ns_including_any_compilation"] = (
                time.perf_counter_ns() - start
            )
            windows.append(gate.check("compatibility_references"))
            save(args.output, report)
        tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
        cases = ["", " hello", "a  b", "a\nb", "<s>", "café नेपाली"]
        report["tokenizer_cases"] = {
            text: tokenizer.encode(text, add_special_tokens=False).ids for text in cases
        }
        tokens = (
            1,
            *tokenizer.encode(
                "The key is blue. What is the key?", add_special_tokens=False
            ).ids,
        )
        report["token_ids"] = tokens
        scope = weights.scope(token_step=False)
        try:
            weights.synchronize()
            start = time.perf_counter_ns()
            state = scope.replay(tokens[:1])
            weights.synchronize()
            report["first_forward_wall_ns_including_compilation"] = (
                time.perf_counter_ns() - start
            )
            report["state_inventory"] = scope.inventory(state)
            report["first_forward_ledger"] = asdict(scope.ledger())
            windows.append(gate.check("first_model_forward_after_references"))
            scope.release(state)
            weights.synchronize()
            start = time.perf_counter_ns()
            state = scope.replay(tokens[:1])
            weights.synchronize()
            report["warm_single_forward_wall_ns"] = time.perf_counter_ns() - start
            report["warm_forward_samples"] = 1
            report["warm_forward_claim"] = (
                "One validation sample. No performance comparison."
            )
            parent = scope.fingerprint(state)
            answers = []
            for _ in range(2):
                scratch = scope.fork(state)
                try:
                    answers.append(
                        scope.answer(scratch, Query("probe", tokens[1:3], 2))
                    )
                finally:
                    scope.release(scratch)
                assert scope.fingerprint(state) == parent and state.cursor == 1
            assert answers[0] == answers[1]
            report["independent_answers"] = answers
            if args.continuation:
                windows.append(gate.check("before_continuation_expansion"))
                continuation: list[dict[str, object]] = []
                report["continuation"] = continuation
                report["continuation_policy"] = {
                    "canonical": "fixed-token-step-v1",
                    "canonical_acceptance": "Exact complete-state, cursor and logits equality across input groupings",
                    "diagnostics": "Whole-input and segmented FLA fused/chunk schedules",
                    "diagnostic_relative_rms_bound": 0.02,
                    "diagnostic_max_abs_bound": "0.002 + 0.02 * reference_max_abs",
                    "calibration_sha256": CALIBRATION_SHA256,
                    "bound_reason": "Frozen after calibration maximum field relative RMS 0.013091 and logit relative RMS 0.006138, before heldout execution. BF16 references independently bounded at 2%.",
                    "claim_limit": "Bounded fixtures only. Numerical bounds do not certify arbitrary assay prompts or answer quality. Future speedup claims require quality agreement against tuned efficient replay.",
                }
                save(args.output, report)
                canonical = weights.scope()
                try:
                    for split, text in (
                        ("calibration-recheck", "The key is blue. What is the key?"),
                        (
                            "heldout",
                            "Rain reached the quiet valley. Three birds returned before sunset.",
                        ),
                    ):
                        ids = tuple(
                            tokenizer.encode(text, add_special_tokens=False).ids
                        )
                        stream = (1, *(ids * 65))[:65]
                        continuation_checks(
                            scope,
                            canonical,
                            stream,
                            split,
                            continuation,
                            lambda: save(args.output, report),
                            gate,
                        )
                finally:
                    canonical.close()
                    report["canonical_teardown_ledger"] = asdict(canonical.ledger())
            scope.release(state)
        finally:
            scope.close()
            report["teardown_scope_ledger"] = asdict(scope.ledger())
            windows.append(gate.check("scope_teardown"))
            save(args.output, report)
    finally:
        weights.close()
    report["process_lifetime_host_peak_bytes"] = (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    )
    report["status"] = "passed"


def continuation_checks(
    scope: Any,
    canonical: Any,
    stream: tuple[int, ...],
    split_name: str,
    rows: list[dict[str, object]],
    checkpoint: Callable[[], None],
    gate: ResourceGate,
) -> None:
    import torch

    from emend.backend import _state_tensors
    from emend.context import Query

    def compare(actual: Any, expected: Any) -> dict[str, Any]:
        a_cache, b_cache = scope._get(actual).cache, scope._get(expected).cache
        fields = []
        for layer, (a, b) in enumerate(
            zip(a_cache.layers, b_cache.layers, strict=True)
        ):
            for name, x, y in (
                (
                    "recurrent_state",
                    a.state["recurrent_state"],
                    b.state["recurrent_state"],
                ),
                *(
                    (f"conv_state[{i}]", x, y)
                    for i, (x, y) in enumerate(
                        zip(a.state["conv_state"], b.state["conv_state"], strict=True)
                    )
                ),
            ):
                fields.append({"layer": layer, "field": name, **error_metrics(x, y)})
        logits = scope.read_logits(actual)
        reference_logits = scope.read_logits(expected)
        return {
            "fields": fields,
            "logits": error_metrics(logits, reference_logits),
            "next_token_id": int(logits[0, -1].argmax()),
            "token_step_next_token_id": int(reference_logits[0, -1].argmax()),
            "next_token_agreement": bool(logits.argmax() == reference_logits.argmax()),
        }

    def accept_diagnostic(comparison: dict[str, Any]) -> None:
        for field in (*comparison["fields"], comparison["logits"]):
            if (
                not field["finite"]
                or field["relative_rms"] > 0.02
                or field["max_abs"] > 0.002 + 0.02 * field["reference_max_abs"]
            ):
                raise ValueError(f"Frozen grouped diagnostic bound failed: {field}")
        comparison["bounded_error_gate"] = "passed"

    def segmented(owner: Any, ids: tuple[int, ...], lengths: tuple[int, ...]) -> Any:
        state = owner.replay(ids[: lengths[0]])
        offset = lengths[0]
        try:
            for length in lengths[1:]:
                child = owner.consume(state, ids[offset : offset + length])
                owner.release(state)
                state = child
                offset += length
            assert offset == len(ids)
            return state
        except BaseException:
            owner.release(state)
            raise

    for length in (1, 3, 4, 5, 63, 64, 65):
        gate.check(f"admit_{split_name}_{length}")
        ids = stream[:length]
        whole = scope.replay(ids)
        stepped = segmented(scope, ids, (1,) * length)
        try:
            parent = scope.fingerprint(whole)
            comparison = compare(whole, stepped)
            row: dict[str, object] = {
                "split": split_name,
                "length": length,
                "token_ids": ids,
                "whole_vs_token_step": comparison,
            }
            rows.append(row)
            checkpoint()
            accept_diagnostic(comparison)
            canonical_whole = canonical.replay(ids)
            try:
                row["canonical_vs_explicit_token_step_exact"] = canonical.fingerprint(
                    canonical_whole
                ) == scope.fingerprint(stepped)
                assert row["canonical_vs_explicit_token_step_exact"]
                row["canonical_policy"] = "fixed-token-step-v1"
                row["canonical_next_token_id"] = int(
                    canonical.read_logits(canonical_whole)[0, -1].argmax()
                )
            finally:
                canonical.release(canonical_whole)
            segment_rows: list[dict[str, Any]] = []
            row["segmented"] = segment_rows
            for split in (i for i in (1, 3, 4, 63, 64) if i < length):
                segment = segmented(scope, ids, (split, length - split))
                try:
                    comparison = compare(segment, stepped)
                    segment_rows.append(
                        {
                            "segments": (split, length - split),
                            "vs_token_step": comparison,
                        }
                    )
                    checkpoint()
                    accept_diagnostic(comparison)
                finally:
                    scope.release(segment)
                canonical_segment = segmented(canonical, ids, (split, length - split))
                try:
                    exact = canonical.fingerprint(
                        canonical_segment
                    ) == scope.fingerprint(stepped)
                    segment_rows[-1]["canonical_exact"] = exact
                    assert exact
                finally:
                    canonical.release(canonical_segment)
            first, second = scope.fork(whole), scope.fork(whole)
            try:
                caches = [scope._get(handle).cache for handle in (whole, first, second)]
                tensors = [tuple(_state_tensors(cache)) for cache in caches]
                pointers = [
                    [t.untyped_storage().data_ptr() for t in group] for group in tensors
                ]
                assert all(len(group) == len(set(group)) == 96 for group in pointers)
                assert len(set().union(*map(set, pointers))) == 288
                assert len({id(cache) for cache in caches}) == 3
                assert all(
                    len({id(cache.layers[i]) for cache in caches}) == 3
                    and len({id(cache.layers[i].state) for cache in caches}) == 3
                    for i in range(24)
                )
                row["two_branch_storage_proof"] = {
                    "parent": pointers[0],
                    "first": pointers[1],
                    "second": pointers[2],
                    "unique_storage_count": 288,
                    "persistent_fields_per_state": 96,
                    "pairwise_disjoint": True,
                    "fresh_cache_layer_and_state_dicts": True,
                }
                first_answer = scope.answer(first, Query("branch-one", (stream[1],), 1))
                assert scope.fingerprint(whole) == parent and whole.cursor == length
                second_answer = scope.answer(
                    second, Query("branch-two", (stream[1],), 1)
                )
                assert first_answer == second_answer
                second_before = scope.fingerprint(second)
                with torch.no_grad():
                    for tensor in _state_tensors(scope._get(first).cache):
                        tensor.add_(1)
                assert scope.fingerprint(second) == second_before
                assert scope.fingerprint(whole) == parent and whole.cursor == length
                row["independent_mutated_fields"] = 96
                row["two_branch_answer_ids"] = [first_answer, second_answer]
                row["parent_and_other_branch_unchanged"] = True
                del tensors, caches
            finally:
                scope.release(first)
                scope.release(second)
            restored = scope.fork(whole)
            direct = scope.consume(whole, (stream[1],))
            try:
                scope.answer(restored, Query("restore", (stream[1],), 1))
                row["restored_continuation_exact"] = scope.fingerprint(
                    restored
                ) == scope.fingerprint(direct)
                assert row["restored_continuation_exact"]
                assert scope.fingerprint(whole) == parent and whole.cursor == length
            finally:
                scope.release(restored)
                scope.release(direct)
            if length == 65:
                repeated = segmented(scope, ids, (1,) * length)
                try:
                    row["fixed_step_repeat_exact"] = scope.fingerprint(
                        repeated
                    ) == scope.fingerprint(stepped)
                    assert row["fixed_step_repeat_exact"]
                finally:
                    scope.release(repeated)
            row["resources"] = gate.check(f"{split_name}_{length}")
            checkpoint()
        finally:
            scope.release(whole)
            scope.release(stepped)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--continuation", action="store_true")
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/backend/preflight.json")
    )
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=Path(
            os.environ.get("EMEND_CACHE_DIR", "/home/qvost/Projects/emend/.cache")
        ),
    )
    args = parser.parse_args()
    prepare_environment(args.cache_root)
    report: dict[str, object] = {
        "status": "running",
        "command": shlex.join([sys.executable, *sys.argv]),
        "resolved_arguments": vars(args),
        "errors": 0,
    }
    try:
        run(args, report)
    except BaseException as error:
        report.update(
            status="failed",
            errors=1,
            error=repr(error),
            traceback=traceback.format_exc(),
        )
        raise
    finally:
        save(args.output, report)


if __name__ == "__main__":
    main()
