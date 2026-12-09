#!/usr/bin/env python3
"""Profile the sole predeclared SDPA backend before any formal timing audit.

This program is intentionally separate from the frozen A3 runner.  It reuses
the frozen A3 warm-up tokens and cache helpers, profiles three exact attention
shapes, and emits one append-only eligibility receipt.  It never selects a
different backend after observing dispatch.
"""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import traceback
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import torch
import torch.nn.functional as torch_functional
import transformers
from torch.profiler import ProfilerActivity, profile, record_function
from transformers import AutoModelForCausalLM, AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))


SCHEMA_VERSION = "sdpa-eligibility-receipt-v1"
PROTOCOL_PATH = EXPERIMENT_DIR / "PROTOCOL.md"
PROTOCOL_SHA256 = "48b182db7c522a70339ac695eb068ae5cdd6d7d65ffe882517376931b2e8697b"
MODEL_ID = "HuggingFaceTB/SmolLM2-1.7B"
MODEL_REVISION = "effd688a12921b4cc83e3312b6feb579f70f9c71"
EXPECTED_TRANSFORMERS_VERSION = "5.14.1"
ATTENTION_BACKEND = "sdpa"
PHYSICAL_GPU_INDEX = int(os.environ.get("KV_RELOCATION_PHYSICAL_GPU", "1"))
REGIME = "primary_n2048_l512"
N_TOKENS = 2048
L_TOKENS = 512
SOURCE_START = 128
MAPPED_TOKENS = L_TOKENS - 1

FUSED_OPERATOR_MARKERS = (
    "_scaled_dot_product_flash_attention",
    "_scaled_dot_product_efficient_attention",
    "_scaled_dot_product_cudnn_attention",
    "_scaled_dot_product_fused_attention",
)
FUSED_KERNEL_MARKERS = (
    "flash",
    "fmha",
    "fused_attention",
    "cudnn_attention",
    "efficient_attention",
)
MATH_OPERATOR_MARKERS = (
    "_scaled_dot_product_attention_math",
    "_scaled_dot_product_math_attention",
)
ATTENTION_KEY_MARKERS = (
    "scaled_dot_product",
    "flash",
    "fmha",
    "attention",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_frozen_protocol() -> None:
    observed = canonicalized_sha256_file(PROTOCOL_PATH)
    if observed != PROTOCOL_SHA256:
        raise RuntimeError(
            "frozen eligibility protocol hash mismatch: "
            f"expected {PROTOCOL_SHA256}, observed {observed}"
        )


def load_project_dependencies() -> dict[str, Any]:
    """Load Transformers-5.14-only helpers only in the remote GPU runtime."""

    import e1_oracle_benchmark as e1  # pylint: disable=import-outside-toplevel
    import e4_wikitext_replay as e4  # pylint: disable=import-outside-toplevel
    from direct_kv.hf_qwen import (  # pylint: disable=import-outside-toplevel
        cache_sequence_length,
        clone_dynamic_cache,
        remap_post_rope_keys,
    )
    from direct_kv.hf_rope import (  # pylint: disable=import-outside-toplevel
        native_rotary_cos_sin,
        rotary_family,
    )

    return {
        "e1": e1,
        "e4": e4,
        "cache_sequence_length": cache_sequence_length,
        "clone_dynamic_cache": clone_dynamic_cache,
        "remap_post_rope_keys": remap_post_rope_keys,
        "native_rotary_cos_sin": native_rotary_cos_sin,
        "rotary_family": rotary_family,
    }


def resolve_project_path(path: Path) -> Path:
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def atomic_create_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Create one durable JSON receipt and refuse to replace existing evidence."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_name = handle.name
            json.dump(
                payload,
                handle,
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary_name, path)
        Path(temporary_name).unlink()
        temporary_name = None
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)


def validate_runtime_contract(
    cuda_visible_devices: str | None,
    *,
    physical_gpu_index: int = PHYSICAL_GPU_INDEX,
    visible_device_count: int | None = None,
) -> None:
    """Reject any device exposure other than physical GPU 1 alone."""

    expected = str(physical_gpu_index)
    if cuda_visible_devices != expected:
        raise RuntimeError(
            f"eligibility stage requires CUDA_VISIBLE_DEVICES={expected}, "
            f"got {cuda_visible_devices!r}"
        )
    if visible_device_count is not None and visible_device_count != 1:
        raise RuntimeError(
            "GPU guard must expose exactly one logical CUDA device; "
            f"observed {visible_device_count}"
        )


def physical_gpu_preflight(index: int = PHYSICAL_GPU_INDEX) -> dict[str, Any]:
    """Read the physical GPU row before this process initializes CUDA."""

    query = (
        "index,uuid,name,memory.total,memory.used,utilization.gpu,"
        "temperature.gpu,power.draw"
    )
    command = [
        "nvidia-smi",
        f"--query-gpu={query}",
        "--format=csv,noheader,nounits",
    ]
    completed = subprocess.run(
        command, check=True, capture_output=True, text=True, timeout=15
    )
    rows = []
    for line in completed.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 8:
            raise RuntimeError(f"unexpected nvidia-smi GPU row: {line!r}")
        rows.append(fields)
    selected = next((row for row in rows if int(row[0]) == index), None)
    if selected is None:
        raise RuntimeError(f"physical GPU {index} was not found")

    process_command = [
        "nvidia-smi",
        "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
    ]
    processes = subprocess.run(
        process_command, check=False, capture_output=True, text=True, timeout=15
    )
    matching_processes = [
        line.strip()
        for line in processes.stdout.splitlines()
        if line.strip().split(",", maxsplit=1)[0].strip() == selected[1]
    ]
    if matching_processes:
        raise RuntimeError(f"physical GPU {index} already has a compute process")
    if int(float(selected[4])) > 256 or int(float(selected[5])) > 5:
        raise RuntimeError(
            f"physical GPU {index} is not idle: memory={selected[4]} MiB, "
            f"utilization={selected[5]}%"
        )
    return {
        "physical_index": int(selected[0]),
        "uuid": selected[1],
        "name": selected[2],
        "memory_total_mib": int(float(selected[3])),
        "memory_used_mib_before_cuda": int(float(selected[4])),
        "utilization_percent_before_cuda": int(float(selected[5])),
        "temperature_c_before_cuda": int(float(selected[6])),
        "power_draw_w_before_cuda": float(selected[7]),
        "preexisting_compute_process_count": 0,
        "query_command": command,
    }


def tensor_shape(value: Any) -> list[int] | None:
    if value is None:
        return None
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"expected Tensor or None, got {type(value).__name__}")
    return [int(dimension) for dimension in value.shape]


@contextmanager
def capture_sdpa_calls() -> Iterator[list[dict[str, Any]]]:
    """Record SDPA call signatures while forwarding arguments unchanged."""

    original = torch_functional.scaled_dot_product_attention
    records: list[dict[str, Any]] = []

    def wrapped(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        dropout_p: float = 0.0,
        is_causal: bool = False,
        scale: float | None = None,
        enable_gqa: bool = False,
    ) -> torch.Tensor:
        records.append(
            {
                "query_shape": tensor_shape(query),
                "key_shape": tensor_shape(key),
                "value_shape": tensor_shape(value),
                "mask_shape": tensor_shape(attn_mask),
                "mask_dtype": None if attn_mask is None else str(attn_mask.dtype),
                "query_dtype": str(query.dtype),
                "device_type": query.device.type,
                "dropout_p": float(dropout_p),
                "is_causal": bool(is_causal),
                "scale": None if scale is None else float(scale),
                "enable_gqa": bool(enable_gqa),
            }
        )
        return original(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )

    torch_functional.scaled_dot_product_attention = wrapped
    try:
        yield records
    finally:
        torch_functional.scaled_dot_product_attention = original


def classify_attention_dispatch(
    operator_keys: Sequence[str], kernel_keys: Sequence[str]
) -> dict[str, Any]:
    """Classify profiler names conservatively; generic SDPA is not fused proof."""

    operators = sorted(set(str(key) for key in operator_keys))
    kernels = sorted(set(str(key) for key in kernel_keys))
    fused_operators = [
        key
        for key in operators
        if any(marker in key.lower() for marker in FUSED_OPERATOR_MARKERS)
    ]
    math_operators = [
        key
        for key in operators
        if any(marker in key.lower() for marker in MATH_OPERATOR_MARKERS)
    ]
    fused_kernels = [
        key
        for key in kernels
        if any(marker in key.lower() for marker in FUSED_KERNEL_MARKERS)
    ]
    return {
        "fused_operator_keys": fused_operators,
        "math_operator_keys": math_operators,
        "fused_cuda_kernel_keys": fused_kernels,
        "has_fused_operator": bool(fused_operators),
        "has_math_operator": bool(math_operators),
        "fused_non_math_operator_pass": bool(fused_operators) and not math_operators,
    }


def summarize_sdpa_signatures(
    records: Sequence[Mapping[str, Any]],
    *,
    expected_layers: int,
    expected_query_length: int,
    expected_key_length: int,
    expected_mask_shape: Sequence[int] | None,
) -> dict[str, Any]:
    canonical_records = [dict(record) for record in records]
    counts = Counter(canonical_sha256(record) for record in canonical_records)
    by_hash = {canonical_sha256(record): record for record in canonical_records}
    unique = [
        {"count": counts[digest], "signature": by_hash[digest]}
        for digest in sorted(by_hash)
    ]
    expected_mask = None if expected_mask_shape is None else list(expected_mask_shape)
    expected_mask_dtype = None if expected_mask is None else "torch.bool"
    shape_checks = []
    for record in canonical_records:
        query_shape = record.get("query_shape")
        key_shape = record.get("key_shape")
        value_shape = record.get("value_shape")
        shape_checks.append(
            bool(
                isinstance(query_shape, list)
                and isinstance(key_shape, list)
                and isinstance(value_shape, list)
                and len(query_shape) == len(key_shape) == len(value_shape) == 4
                and query_shape[-2] == expected_query_length
                and key_shape[-2] == expected_key_length
                and value_shape[-2] == expected_key_length
                and record.get("mask_shape") == expected_mask
                and record.get("mask_dtype") == expected_mask_dtype
                and record.get("query_dtype") == "torch.bfloat16"
                and record.get("device_type") == "cuda"
                and float(record.get("dropout_p", -1.0)) == 0.0
            )
        )
    return {
        "call_count": len(canonical_records),
        "expected_layer_count": expected_layers,
        "unique_signatures": unique,
        "shape_control_passed": bool(
            len(canonical_records) == expected_layers
            and shape_checks
            and all(shape_checks)
        ),
        "expected": {
            "query_length": expected_query_length,
            "key_value_length": expected_key_length,
            "mask_shape": expected_mask,
            "mask_dtype": expected_mask_dtype,
            "dtype": "torch.bfloat16",
            "device_type": "cuda",
            "dropout_p": 0.0,
        },
    }


def extract_profiler_keys(profiler: Any) -> dict[str, Any]:
    """Extract unique attention operators and actual CUDA event names."""

    event_names = [str(event.name) for event in profiler.events()]
    operator_keys = sorted(
        {
            name
            for name in event_names
            if any(marker in name.lower() for marker in ATTENTION_KEY_MARKERS)
        }
    )
    kernel_keys = sorted(
        {
            str(event.name)
            for event in profiler.events()
            if "cuda" in str(event.device_type).lower()
        }
    )
    attention_kernel_keys = sorted(
        {
            name
            for name in kernel_keys
            if any(marker in name.lower() for marker in ATTENTION_KEY_MARKERS)
        }
    )
    return {
        "attention_operator_keys": operator_keys,
        "cuda_kernel_keys": kernel_keys,
        "attention_cuda_kernel_keys": attention_kernel_keys,
        "event_count": len(event_names),
    }


def profile_operation(
    label: str,
    operation: Callable[[], Any],
    *,
    device: torch.device,
    expected_layers: int,
    expected_query_length: int,
    expected_key_length: int,
    expected_mask_shape: Sequence[int] | None,
) -> tuple[Any, dict[str, Any]]:
    torch.cuda.synchronize(device)
    with capture_sdpa_calls() as records:
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=True,
            profile_memory=False,
            with_stack=False,
        ) as profiler:
            with record_function(f"sdpa_eligibility::{label}"):
                result = operation()
            torch.cuda.synchronize(device)
    keys = extract_profiler_keys(profiler)
    signatures = summarize_sdpa_signatures(
        records,
        expected_layers=expected_layers,
        expected_query_length=expected_query_length,
        expected_key_length=expected_key_length,
        expected_mask_shape=expected_mask_shape,
    )
    classification = classify_attention_dispatch(
        keys["attention_operator_keys"], keys["cuda_kernel_keys"]
    )
    return result, {
        "label": label,
        "profiler": keys,
        "dispatch": classification,
        "sdpa_signatures": signatures,
    }


def endpoint_controls(
    output: Any,
    *,
    expected_cache_length: int,
    expected_layers: int,
    cache_length: Callable[[Any], int],
) -> dict[str, Any]:
    cache = output.past_key_values
    logits = output.logits
    observed_cache_length = cache_length(cache)
    initialized_layers = len(getattr(cache, "layers", []))
    passed = bool(
        observed_cache_length == expected_cache_length
        and initialized_layers == expected_layers
        and isinstance(logits, torch.Tensor)
        and list(logits.shape[:2]) == [1, 1]
        and logits.dtype == torch.bfloat16
        and logits.device.type == "cuda"
        and bool(torch.isfinite(logits).all().item())
    )
    return {
        "passed": passed,
        "cache_length": observed_cache_length,
        "expected_cache_length": expected_cache_length,
        "initialized_cache_layers": initialized_layers,
        "expected_layers": expected_layers,
        "logits_shape": tensor_shape(logits),
        "logits_dtype": str(logits.dtype),
        "logits_device_type": logits.device.type,
        "logits_all_finite": bool(torch.isfinite(logits).all().item()),
    }


def evaluate_eligibility(
    profiles: Mapping[str, Mapping[str, Any]],
    controls: Mapping[str, Mapping[str, Any]],
    *,
    loaded_attention_backend: str,
    runtime_contract_passed: bool,
) -> dict[str, Any]:
    required_labels = ("pf_replay", "tx_boundary", "decode_one")
    missing_profiles = [label for label in required_labels if label not in profiles]
    missing_controls = [label for label in required_labels if label not in controls]
    reasons: list[str] = []
    if missing_profiles:
        reasons.append("missing profiles: " + ", ".join(missing_profiles))
    if missing_controls:
        reasons.append("missing endpoint controls: " + ", ".join(missing_controls))
    if loaded_attention_backend != ATTENTION_BACKEND:
        reasons.append(
            f"loaded attention backend is {loaded_attention_backend!r}, expected 'sdpa'"
        )
    if not runtime_contract_passed:
        reasons.append("GPU1 single-device runtime contract failed")

    shape_controls_passed = bool(
        not missing_profiles
        and all(
            bool(profiles[label]["sdpa_signatures"]["shape_control_passed"])
            for label in required_labels
        )
    )
    endpoint_controls_passed = bool(
        not missing_controls
        and all(bool(controls[label]["passed"]) for label in required_labels)
    )
    if not shape_controls_passed:
        reasons.append("one or more SDPA shape/mask controls failed")
    if not endpoint_controls_passed:
        reasons.append("one or more endpoint/cache controls failed")

    pf_dispatch_passed = bool(
        not missing_profiles
        and profiles["pf_replay"]["dispatch"]["fused_non_math_operator_pass"]
    )
    if not pf_dispatch_passed:
        reasons.append(
            "PF replay did not expose an exclusively non-math fused SDPA operator"
        )

    control_passed = bool(
        loaded_attention_backend == ATTENTION_BACKEND
        and runtime_contract_passed
        and shape_controls_passed
        and endpoint_controls_passed
    )
    eligible = bool(control_passed and pf_dispatch_passed)
    if eligible:
        decision = "ELIGIBLE_FOR_FORMAL_SDPA_ROBUSTNESS"
    elif control_passed:
        decision = "STOP_NO_FUSED_PF_DISPATCH"
    else:
        decision = "STOP_CONTROL_FAILURE"
    return {
        "decision": decision,
        "formal_timing_permitted": eligible,
        "pf_fused_non_math_dispatch_passed": pf_dispatch_passed,
        "shape_and_mask_controls_passed": shape_controls_passed,
        "endpoint_and_cache_controls_passed": endpoint_controls_passed,
        "runtime_and_backend_controls_passed": bool(
            loaded_attention_backend == ATTENTION_BACKEND and runtime_contract_passed
        ),
        "reasons": reasons,
        "backend_fallback_permitted": False,
    }


def source_hashes(args: argparse.Namespace) -> dict[str, str]:
    paths = {
        "protocol": PROTOCOL_PATH,
        "eligibility_driver": Path(__file__).resolve(),
        "sample_manifest": args.sample_manifest,
        "dataset_log": args.dataset_log,
        "model_manifest": args.model_manifest,
        "e4_runner_dependency": PROJECT_ROOT / "experiments/e4_wikitext_replay.py",
        "e1_runner_dependency": PROJECT_ROOT / "experiments/e1_oracle_benchmark.py",
        "rope_helper": PROJECT_ROOT / "src/direct_kv/hf_rope.py",
        "cache_helper": PROJECT_ROOT / "src/direct_kv/hf_qwen.py",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing eligibility provenance: " + ", ".join(missing))
    return {name: canonicalized_sha256_file(path) for name, path in paths.items()}


def prepare_inputs(
    args: argparse.Namespace, device: torch.device, *, e4: Any
) -> dict[str, Any]:
    manifest = e4.load_verified_sample_manifest(args.sample_manifest)
    e4.verify_dataset_log(args.dataset_log)
    model_path = args.model_root / MODEL_REVISION
    e4.verify_tokenizer_files(model_path, manifest)
    e4.verify_model_files(model_path, args.model_manifest)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    token_stream = e4.rebuild_token_stream(args.dataset_root, tokenizer, manifest)
    rebuilt = e4.reconstruct_regime_tokens(token_stream, manifest["warmup"], REGIME)
    record = manifest["warmup"]["regimes"][REGIME]
    if len(rebuilt["target_prefix"]) != N_TOKENS or len(rebuilt["A"]) != L_TOKENS:
        raise RuntimeError("frozen warm-up sample has unexpected N/L")
    tensors = {
        "prefix_ids": torch.tensor(
            [rebuilt["target_prefix"]], device=device, dtype=torch.long
        ),
        "span_ids": torch.tensor([rebuilt["A"]], device=device, dtype=torch.long),
    }
    return {
        "model_path": model_path,
        "manifest": manifest,
        "token_hashes": dict(record["token_hashes"]),
        **tensors,
    }


def run_eligibility(args: argparse.Namespace) -> dict[str, Any]:
    verify_frozen_protocol()
    if transformers.__version__ != EXPECTED_TRANSFORMERS_VERSION:
        raise RuntimeError(
            f"expected transformers {EXPECTED_TRANSFORMERS_VERSION}, "
            f"got {transformers.__version__}"
        )
    dependencies = load_project_dependencies()
    e1 = dependencies["e1"]
    e4 = dependencies["e4"]
    cache_sequence_length = dependencies["cache_sequence_length"]
    clone_dynamic_cache = dependencies["clone_dynamic_cache"]
    remap_post_rope_keys = dependencies["remap_post_rope_keys"]
    native_rotary_cos_sin = dependencies["native_rotary_cos_sin"]
    rotary_family = dependencies["rotary_family"]

    validate_runtime_contract(os.environ.get("CUDA_VISIBLE_DEVICES"))
    gpu = physical_gpu_preflight()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    validate_runtime_contract(
        os.environ.get("CUDA_VISIBLE_DEVICES"),
        visible_device_count=torch.cuda.device_count(),
    )
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.manual_seed(20260721)
    torch.cuda.manual_seed_all(20260721)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    prepared = prepare_inputs(args, device, e4=e4)
    model = (
        AutoModelForCausalLM.from_pretrained(
            prepared["model_path"],
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation=ATTENTION_BACKEND,
        )
        .to(device)
        .eval()
    )
    loaded_backend = str(model.config._attn_implementation)
    if loaded_backend != ATTENTION_BACKEND:
        raise RuntimeError(
            f"model loaded attention backend {loaded_backend!r}, expected 'sdpa'"
        )
    if rotary_family(model) != "llama":
        raise RuntimeError("eligibility stage expected model-native Llama RoPE")
    if "OptimizedModule" in type(model).__qualname__:
        raise RuntimeError("torch.compile-wrapped model is forbidden")

    prefix_ids = prepared["prefix_ids"]
    span_ids = prepared["span_ids"]
    logit_kwarg_name, logit_kwargs = e1._last_logit_kwarg(model)  # pylint: disable=protected-access
    with torch.inference_mode():
        prefix_output = model(input_ids=prefix_ids, use_cache=True, **logit_kwargs)
        prefix_cache = prefix_output.past_key_values
        if cache_sequence_length(prefix_cache) != N_TOKENS:
            raise RuntimeError("prefix cache length control failed")
        source_layers = e1._extract_prefix_layers(prefix_cache)  # pylint: disable=protected-access
        mapped = e1._map_source_segment(  # pylint: disable=protected-access
            model=model,
            source_layers=source_layers,
            source_start=SOURCE_START,
            target_start=N_TOKENS,
            length=MAPPED_TOKENS,
            qwen2_rotary_cos_sin=native_rotary_cos_sin,
            remap_post_rope_keys=remap_post_rope_keys,
            finish_phase=lambda _name: None,
        )
        tx_past = clone_dynamic_cache(prefix_cache)
        tx_past = e1._append_cache_in_place(tx_past, mapped)  # pylint: disable=protected-access
        if cache_sequence_length(tx_past) != N_TOKENS + MAPPED_TOKENS:
            raise RuntimeError("prepared TX boundary cache length control failed")

        def pf_operation() -> Any:
            return model(
                input_ids=span_ids,
                past_key_values=clone_dynamic_cache(prefix_cache),
                use_cache=True,
                **logit_kwargs,
            )

        def tx_operation() -> Any:
            return model(
                input_ids=span_ids[:, -1:],
                past_key_values=clone_dynamic_cache(tx_past),
                use_cache=True,
                **logit_kwargs,
            )

        pf_warm = pf_operation()
        tx_warm = tx_operation()
        warm_next_token = torch.argmax(pf_warm.logits[:, -1, :], dim=-1).reshape(1, 1)

        def warm_decode_operation() -> Any:
            return model(
                input_ids=warm_next_token,
                past_key_values=clone_dynamic_cache(pf_warm.past_key_values),
                use_cache=True,
                **logit_kwargs,
            )

        decode_warm = warm_decode_operation()
        torch.cuda.synchronize(device)
        del tx_warm, decode_warm

        expected_layers = int(model.config.num_hidden_layers)
        pf_output, pf_profile = profile_operation(
            "pf_replay",
            pf_operation,
            device=device,
            expected_layers=expected_layers,
            expected_query_length=L_TOKENS,
            expected_key_length=N_TOKENS + L_TOKENS,
            expected_mask_shape=(1, 1, L_TOKENS, N_TOKENS + L_TOKENS),
        )
        tx_output, tx_profile = profile_operation(
            "tx_boundary",
            tx_operation,
            device=device,
            expected_layers=expected_layers,
            expected_query_length=1,
            expected_key_length=N_TOKENS + L_TOKENS,
            expected_mask_shape=None,
        )
        decode_token = torch.argmax(pf_output.logits[:, -1, :], dim=-1).reshape(1, 1)

        def decode_operation() -> Any:
            return model(
                input_ids=decode_token,
                past_key_values=clone_dynamic_cache(pf_output.past_key_values),
                use_cache=True,
                **logit_kwargs,
            )

        decode_output, decode_profile = profile_operation(
            "decode_one",
            decode_operation,
            device=device,
            expected_layers=expected_layers,
            expected_query_length=1,
            expected_key_length=N_TOKENS + L_TOKENS + 1,
            expected_mask_shape=None,
        )

    profiles = {
        "pf_replay": pf_profile,
        "tx_boundary": tx_profile,
        "decode_one": decode_profile,
    }
    controls = {
        "pf_replay": endpoint_controls(
            pf_output,
            expected_cache_length=N_TOKENS + L_TOKENS,
            expected_layers=expected_layers,
            cache_length=cache_sequence_length,
        ),
        "tx_boundary": endpoint_controls(
            tx_output,
            expected_cache_length=N_TOKENS + L_TOKENS,
            expected_layers=expected_layers,
            cache_length=cache_sequence_length,
        ),
        "decode_one": endpoint_controls(
            decode_output,
            expected_cache_length=N_TOKENS + L_TOKENS + 1,
            expected_layers=expected_layers,
            cache_length=cache_sequence_length,
        ),
    }
    decision = evaluate_eligibility(
        profiles,
        controls,
        loaded_attention_backend=loaded_backend,
        runtime_contract_passed=True,
    )
    receipt = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "created_at": utc_now(),
        "purpose": "pre-timing optimized-backend dispatch eligibility only",
        "candidate": {
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "dtype": "torch.bfloat16",
            "attention_implementation_requested": ATTENTION_BACKEND,
            "attention_implementation_loaded": loaded_backend,
            "batch_size": 1,
            "torch_compile": False,
            "cuda_graph_capture": False,
            "backend_fallback_permitted": False,
            "tf32_allowed": bool(torch.backends.cuda.matmul.allow_tf32),
        },
        "runtime": {
            "host": platform.node(),
            "python": sys.version.replace("\n", " "),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda_runtime": torch.version.cuda,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "logical_cuda_device_count": torch.cuda.device_count(),
            "logical_device_name": torch.cuda.get_device_name(device),
            "physical_gpu": gpu,
            "sdpa_flags": {
                "flash_enabled": torch.backends.cuda.flash_sdp_enabled(),
                "memory_efficient_enabled": torch.backends.cuda.mem_efficient_sdp_enabled(),
                "math_enabled": torch.backends.cuda.math_sdp_enabled(),
                "cudnn_enabled": torch.backends.cuda.cudnn_sdp_enabled(),
            },
            "last_logit_forward_kwarg": logit_kwarg_name,
        },
        "frozen_input": {
            "regime": REGIME,
            "sample_id": prepared["manifest"]["warmup"]["sample_id"],
            "n": N_TOKENS,
            "l": L_TOKENS,
            "source_start": SOURCE_START,
            "mapped_tokens_before_boundary": MAPPED_TOKENS,
            "token_hashes": prepared["token_hashes"],
            "contains_token_id_arrays": False,
            "contains_decoded_text": False,
        },
        "profiles": profiles,
        "endpoint_controls": controls,
        "decision": decision,
        "provenance_sha256": source_hashes(args),
    }
    receipt["canonical_payload_sha256_without_this_field"] = canonical_sha256(receipt)
    return receipt


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-root",
        type=Path,
        default=Path("artifacts/models/smollm2-1.7b-base"),
    )
    parser.add_argument(
        "--dataset-root", type=Path, default=Path("artifacts/datasets/wikitext")
    )
    parser.add_argument(
        "--sample-manifest",
        type=Path,
        default=Path("results/e4/wikitext2_replay_sample_manifest.json"),
    )
    parser.add_argument(
        "--dataset-log",
        type=Path,
        default=Path("results/environment/remote/e4_wikitext_dataset_manifest.json"),
    )
    parser.add_argument(
        "--model-manifest",
        type=Path,
        default=Path("results/environment/remote/model_manifest_smollm2_1.7b.json"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    for field in (
        "model_root",
        "dataset_root",
        "sample_manifest",
        "dataset_log",
        "model_manifest",
        "output",
    ):
        setattr(args, field, resolve_project_path(getattr(args, field)))
    return args


def failure_receipt(error: BaseException) -> dict[str, Any]:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "status": "failed",
        "created_at": utc_now(),
        "candidate_backend": ATTENTION_BACKEND,
        "physical_gpu_index": PHYSICAL_GPU_INDEX,
        "decision": {
            "decision": "STOP_RUNTIME_ERROR",
            "formal_timing_permitted": False,
            "backend_fallback_permitted": False,
            "reasons": [f"{type(error).__name__}: {error}"],
        },
        "error_type": type(error).__name__,
        "error": str(error),
        "traceback": traceback.format_exc(),
    }
    payload["canonical_payload_sha256_without_this_field"] = canonical_sha256(payload)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"append-only receipt already exists: {args.output}")
    try:
        receipt = run_eligibility(args)
    except Exception as error:  # pragma: no cover - exercised only on remote runtime
        atomic_create_json(args.output, failure_receipt(error))
        raise
    atomic_create_json(args.output, receipt)
    print(json.dumps(receipt["decision"], sort_keys=True))
    return 0 if receipt["decision"]["formal_timing_permitted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
