#!/usr/bin/env python3
"""Run the formal SDPA PF-versus-TX-B1 robustness point on physical GPU 1.

The formal protocol is frozen separately after review.  This runner never
modifies A3 evidence and never selects another backend.  Raw cases are durable
append-only JSONL records; a completion receipt is created only after the exact
90-case plan validates.
"""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import random
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(EXPERIMENT_DIR))

import profile_sdpa_eligibility as eligibility  # noqa: E402


SCHEMA_VERSION = "sdpa-formal-case-v1"
RUN_SCHEMA_VERSION = "sdpa-formal-run-v1"
COMPLETION_SCHEMA_VERSION = "sdpa-formal-completion-v1"
FREEZE_SCHEMA_VERSION = "sdpa-formal-freeze-v1"
MODEL_ID = eligibility.MODEL_ID
MODEL_REVISION = eligibility.MODEL_REVISION
EXPECTED_TRANSFORMERS_VERSION = eligibility.EXPECTED_TRANSFORMERS_VERSION
ATTENTION_BACKEND = "sdpa"
PHYSICAL_GPU_INDEX = int(os.environ.get("KV_RELOCATION_PHYSICAL_GPU", "1"))
PRIMARY_REGIME = "primary_n2048_l512"
N_TOKENS = 2048
L_TOKENS = 512
CONTINUATION_TOKENS = 64
SOURCE_START = 128
METHODS = ("pf", "tx_b1")
WARMUP_BLOCKS = 10
TIMING_REPEATS = 3
ORDER_SEED = 20_260_721
BOOTSTRAP_SEED = 20_260_721
BOOTSTRAP_RESAMPLES = 10_000
EXPECTED_CASES = 90
EXPECTED_LAYERS = 24
EXPECTED_VOCAB_SIZE = 49_152
EXPECTED_ELIGIBILITY_RECEIPT_SHA256 = os.environ.get(
    "KV_RELOCATION_ELIGIBILITY_SHA256",
    "488a3764be339c8a68e58f06a8a5a7f1e42b9829ab3abc916b54f95e2feceec9",
)
EXPECTED_FORMAL_PROTOCOL_SHA256 = (
    "67fce4b1d5975008aaf68245bd4773fa4e014a62868106e4a73dbcf0c67e2c45"
)
FORMAL_PROTOCOL_PATH = EXPERIMENT_DIR / "FORMAL_PROTOCOL.md"
FORMAL_FREEZE_PATH = EXPERIMENT_DIR / "FORMAL_FREEZE.json"
FORMAL_ANALYZER_PATH = EXPERIMENT_DIR / "analyze_sdpa_robustness.py"
FORMAL_TEST_PATH = (
    PROJECT_ROOT / "tests/optimized_backend_robustness/test_formal_sdpa_robustness.py"
)
EXPECTED_PHASES = {
    "pf": {
        "prefix_cache_clone",
        "parallel_model_forward",
        "greedy_continuation_64",
    },
    "tx_b1": {
        "rope_coefficients",
        "position_map_and_value_copy",
        "prefix_cache_clone",
        "cache_concat",
        "boundary_model_forward",
        "greedy_continuation_64",
    },
}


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


def is_sha256(value: Any) -> bool:
    return bool(
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def require_sha256(value: Any, *, name: str) -> str:
    if not is_sha256(value):
        raise RuntimeError(f"{name} must be a lowercase SHA-256 digest")
    return str(value)


def resolve_project_path(path: Path) -> Path:
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def formal_binding_paths() -> dict[str, Path]:
    return {
        "formal_protocol": FORMAL_PROTOCOL_PATH,
        "formal_runner": Path(__file__).resolve(),
        "formal_analyzer": FORMAL_ANALYZER_PATH,
        "formal_tests": FORMAL_TEST_PATH,
    }


def validate_formal_freeze(path: Path) -> dict[str, Any]:
    """Reject execution until a canonical receipt binds the final formal stage."""

    if not is_sha256(EXPECTED_FORMAL_PROTOCOL_SHA256):
        raise RuntimeError(
            "formal SDPA protocol is not frozen: replace "
            "EXPECTED_FORMAL_PROTOCOL_SHA256 and create FORMAL_FREEZE.json"
        )
    if not path.is_file():
        raise FileNotFoundError(f"missing formal freeze receipt: {path}")
    protocol_sha256 = canonicalized_sha256_file(FORMAL_PROTOCOL_PATH)
    if protocol_sha256 != EXPECTED_FORMAL_PROTOCOL_SHA256:
        raise RuntimeError(
            "formal protocol SHA-256 differs from the embedded frozen digest"
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    claimed = payload.get("canonical_payload_sha256_without_this_field")
    canonical = dict(payload)
    canonical.pop("canonical_payload_sha256_without_this_field", None)
    if claimed != canonical_sha256(canonical):
        raise RuntimeError("formal freeze receipt canonical hash mismatch")
    expected_bindings = {
        name: canonicalized_sha256_file(bound_path)
        for name, bound_path in formal_binding_paths().items()
    }
    if (
        payload.get("schema_version") != FREEZE_SCHEMA_VERSION
        or payload.get("status") != "frozen"
        or payload.get("protocol_sha256") != EXPECTED_FORMAL_PROTOCOL_SHA256
        or payload.get("bound_sha256") != expected_bindings
    ):
        raise RuntimeError("formal freeze receipt does not bind the current stage")
    return payload


def atomic_create_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Create a durable JSON receipt without replacing an existing artifact."""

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


def append_jsonl(path: Path, payload: Mapping[str, Any]) -> str:
    """Append exactly one canonical line and return its content SHA-256."""

    path.parent.mkdir(parents=True, exist_ok=True)
    line_payload = dict(payload)
    if "canonical_payload_sha256_without_this_field" in line_payload:
        raise ValueError("caller must not pre-populate the canonical line hash")
    digest = canonical_sha256(line_payload)
    line_payload["canonical_payload_sha256_without_this_field"] = digest
    encoded = canonical_bytes(line_payload) + b"\n"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        written = 0
        while written < len(encoded):
            count = os.write(descriptor, encoded[written:])
            if count <= 0:
                raise OSError("append-only JSONL write made no progress")
            written += count
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return digest


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.endswith("\n") or not line.strip():
                raise RuntimeError(
                    f"append-only JSONL has malformed line {line_number}; use a new output version"
                )
            payload = json.loads(line)
            claimed = payload.pop("canonical_payload_sha256_without_this_field", None)
            actual = canonical_sha256(payload)
            if claimed != actual:
                raise RuntimeError(
                    f"JSONL canonical hash mismatch at line {line_number}"
                )
            payload["canonical_payload_sha256_without_this_field"] = claimed
            records.append(payload)
    return records


def validate_eligibility_receipt(path: Path) -> dict[str, Any]:
    actual_sha = canonicalized_sha256_file(path)
    if actual_sha != EXPECTED_ELIGIBILITY_RECEIPT_SHA256:
        raise RuntimeError(
            "eligibility receipt SHA-256 mismatch: "
            f"expected {EXPECTED_ELIGIBILITY_RECEIPT_SHA256}, got {actual_sha}"
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    claimed = payload.get("canonical_payload_sha256_without_this_field")
    canonical = dict(payload)
    canonical.pop("canonical_payload_sha256_without_this_field", None)
    if claimed != canonical_sha256(canonical):
        raise RuntimeError("eligibility receipt canonical hash mismatch")
    decision = payload.get("decision", {})
    candidate = payload.get("candidate", {})
    if (
        payload.get("status") != "complete"
        or decision.get("decision") != "ELIGIBLE_FOR_FORMAL_SDPA_ROBUSTNESS"
        or decision.get("formal_timing_permitted") is not True
        or decision.get("pf_fused_non_math_dispatch_passed") is not True
        or candidate.get("attention_implementation_loaded") != ATTENTION_BACKEND
        or candidate.get("torch_compile") is not False
        or candidate.get("cuda_graph_capture") is not False
        or candidate.get("batch_size") != 1
    ):
        raise RuntimeError("eligibility receipt does not authorize the formal SDPA run")
    return payload


def eligibility_provenance_paths(args: argparse.Namespace) -> dict[str, Path]:
    return {
        "cache_helper": PROJECT_ROOT / "src/direct_kv/hf_qwen.py",
        "dataset_log": args.dataset_log,
        "e1_runner_dependency": PROJECT_ROOT / "experiments/e1_oracle_benchmark.py",
        "e4_runner_dependency": PROJECT_ROOT / "experiments/e4_wikitext_replay.py",
        "eligibility_driver": EXPERIMENT_DIR / "profile_sdpa_eligibility.py",
        "model_manifest": args.model_manifest,
        "protocol": EXPERIMENT_DIR / "PROTOCOL.md",
        "rope_helper": PROJECT_ROOT / "src/direct_kv/hf_rope.py",
        "sample_manifest": args.sample_manifest,
    }


def validate_eligibility_provenance(
    receipt: Mapping[str, Any], paths: Mapping[str, Path]
) -> dict[str, str]:
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "missing eligibility-bound provenance: " + ", ".join(missing)
        )
    observed = {name: canonicalized_sha256_file(path) for name, path in paths.items()}
    expected = receipt.get("provenance_sha256")
    if observed != expected:
        changed = sorted(
            name
            for name in set(observed) | set(expected or {})
            if observed.get(name) != (expected or {}).get(name)
        )
        raise RuntimeError(
            "eligibility-bound source or input drift detected: " + ", ".join(changed)
        )
    return observed


def current_sdpa_flags() -> dict[str, bool]:
    return {
        "flash_enabled": bool(torch.backends.cuda.flash_sdp_enabled()),
        "memory_efficient_enabled": bool(
            torch.backends.cuda.mem_efficient_sdp_enabled()
        ),
        "math_enabled": bool(torch.backends.cuda.math_sdp_enabled()),
        "cudnn_enabled": bool(torch.backends.cuda.cudnn_sdp_enabled()),
    }


def validate_environment_against_eligibility(
    receipt: Mapping[str, Any],
    *,
    visible_device_count: int,
    physical_gpu: Mapping[str, Any],
) -> dict[str, Any]:
    runtime = receipt.get("runtime", {})
    candidate = receipt.get("candidate", {})
    current = {
        "host": platform.node(),
        "python": sys.version.replace("\n", " "),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "logical_cuda_device_count": visible_device_count,
        "logical_device_name": physical_gpu.get("name"),
        "sdpa_flags": current_sdpa_flags(),
    }
    expected = {
        name: runtime.get(name)
        for name in (
            "python",
            "host",
            "torch",
            "transformers",
            "cuda_runtime",
            "cuda_visible_devices",
            "logical_cuda_device_count",
            "logical_device_name",
            "sdpa_flags",
        )
    }
    if current != expected:
        changed = sorted(name for name in current if current[name] != expected[name])
        raise RuntimeError(
            "formal runtime differs from eligibility runtime: " + ", ".join(changed)
        )
    eligibility_gpu = runtime.get("physical_gpu", {})
    for field in ("physical_index", "uuid", "name", "memory_total_mib"):
        if physical_gpu.get(field) != eligibility_gpu.get(field):
            raise RuntimeError(
                f"formal physical GPU field {field} differs from eligibility"
            )
    if (
        candidate.get("dtype") != "torch.bfloat16"
        or candidate.get("tf32_allowed") is not False
        or bool(torch.backends.cuda.matmul.allow_tf32)
        or candidate.get("attention_implementation_loaded") != ATTENTION_BACKEND
    ):
        raise RuntimeError("formal numeric/backend contract differs from eligibility")
    return current


def build_case_plan(sample_manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    samples = sorted(
        (
            sample
            for sample in sample_manifest.get("samples", [])
            if PRIMARY_REGIME in sample.get("regimes", {})
        ),
        key=lambda sample: int(sample["global_index"]),
    )
    if len(samples) != EXPECTED_CASES:
        raise RuntimeError(
            f"expected {EXPECTED_CASES} primary samples, got {len(samples)}"
        )
    base_first = ["pf"] * (EXPECTED_CASES // 2) + ["tx_b1"] * (EXPECTED_CASES // 2)
    random.Random(ORDER_SEED).shuffle(base_first)
    plan = []
    for sample, first in zip(samples, base_first, strict=True):
        second = "tx_b1" if first == "pf" else "pf"
        repeat_orders = ([first, second], [second, first], [first, second])
        record = sample["regimes"][PRIMARY_REGIME]
        plan.append(
            {
                "case_id": f"sdpa-primary--{sample['sample_id']}",
                "sample_id": sample["sample_id"],
                "global_index": int(sample["global_index"]),
                "content_seed": int(sample["content_seed"]),
                "n": int(record["n"]),
                "l": int(record["l"]),
                "b": int(record["b"]),
                "token_hashes": dict(record["token_hashes"]),
                "repeat_method_orders": [list(order) for order in repeat_orders],
            }
        )
    if any(
        entry["n"] != N_TOKENS
        or entry["l"] != L_TOKENS
        or entry["b"] != CONTINUATION_TOKENS
        for entry in plan
    ):
        raise RuntimeError("primary sample dimensions differ from the frozen N/L/H")
    first_counts = {method: 0 for method in METHODS}
    for entry in plan:
        for order in entry["repeat_method_orders"]:
            first_counts[order[0]] += 1
    if first_counts != {"pf": 135, "tx_b1": 135}:
        raise RuntimeError(f"formal repeat schedule is unbalanced: {first_counts}")
    return plan


def warmup_orders() -> list[list[str]]:
    return [
        ["pf", "tx_b1"] if index % 2 == 0 else ["tx_b1", "pf"]
        for index in range(WARMUP_BLOCKS)
    ]


def build_run_manifest_payload(
    *,
    plan: Sequence[Mapping[str, Any]],
    provenance: Mapping[str, str],
    sample_manifest_sha256: str,
    eligibility_receipt_sha256: str,
    formal_protocol_sha256: str,
    formal_freeze_sha256: str,
    physical_gpu_uuid: str,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": RUN_SCHEMA_VERSION,
        "status": "planned",
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "dtype": "torch.bfloat16",
        "attention_implementation": ATTENTION_BACKEND,
        "batch_size": 1,
        "torch_compile": False,
        "cuda_graph_capture": False,
        "tf32_allowed": False,
        "physical_gpu_index": PHYSICAL_GPU_INDEX,
        "physical_gpu_uuid": physical_gpu_uuid,
        "logical_device": "cuda:0",
        "n": N_TOKENS,
        "l": L_TOKENS,
        "h": CONTINUATION_TOKENS,
        "source_start": SOURCE_START,
        "methods": list(METHODS),
        "warmup_blocks": WARMUP_BLOCKS,
        "warmup_orders": warmup_orders(),
        "timing_repeats_per_case": TIMING_REPEATS,
        "repeat_order_seed": ORDER_SEED,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "timing_estimand": {
            "replay": "cache-inclusive method work through copied-span endpoint",
            "task": "cache-inclusive replay plus fixed 64-token greedy continuation",
            "headline_clock": "CUDA events",
            "gate_clock": "CUDA events",
            "host_wall_role": "secondary diagnostic only",
            "input_prefill_excluded": True,
            "quality_recomputation_excluded": True,
        },
        "sample_manifest_sha256": sample_manifest_sha256,
        "eligibility_receipt_sha256": eligibility_receipt_sha256,
        "formal_protocol_sha256": formal_protocol_sha256,
        "formal_freeze_sha256": formal_freeze_sha256,
        "provenance_sha256": dict(provenance),
        "plan": [dict(entry) for entry in plan],
        "contains_token_id_arrays": False,
        "contains_decoded_text": False,
    }
    payload["run_fingerprint"] = canonical_sha256(payload)
    return payload


def ensure_run_manifest(path: Path, payload: Mapping[str, Any]) -> None:
    if not path.exists():
        atomic_create_json(path, payload)
    existing = json.loads(path.read_text(encoding="utf-8"))
    if existing != payload:
        raise RuntimeError("existing formal run manifest differs from the frozen plan")


def validate_existing_prefix(
    records: Sequence[Mapping[str, Any]],
    plan: Sequence[Mapping[str, Any]],
    *,
    run_fingerprint: str,
) -> None:
    if len(records) > len(plan):
        raise RuntimeError("JSONL contains more cases than the formal plan")
    for index, record in enumerate(records):
        expected = plan[index]
        exact = {
            "schema_version": SCHEMA_VERSION,
            "status": "complete",
            "case_id": expected["case_id"],
            "sample_id": expected["sample_id"],
            "global_index": expected["global_index"],
            "content_seed": expected["content_seed"],
            "n": N_TOKENS,
            "l": L_TOKENS,
            "h": CONTINUATION_TOKENS,
            "run_fingerprint": run_fingerprint,
            "attention_implementation": ATTENTION_BACKEND,
            "repeat_method_orders": expected["repeat_method_orders"],
            "token_hashes": expected["token_hashes"],
        }
        for name, value in exact.items():
            if record.get(name) != value:
                raise RuntimeError(
                    f"existing JSONL case {index} failed identity control {name}"
                )
        if record.get("contains_token_id_arrays") is not False:
            raise RuntimeError("existing formal case contains token-ID arrays")
        if record.get("contains_decoded_text") is not False:
            raise RuntimeError("existing formal case contains decoded text")
        validate_completed_record_controls(record)


def tensor_sha256(tensor: torch.Tensor) -> str:
    raw = tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def token_sequence_sha256(tokens: torch.Tensor) -> str:
    if tokens.ndim != 2 or tokens.shape[0] != 1:
        raise ValueError("token hash expects one [1, sequence] tensor")
    values = [int(value) for value in tokens.detach().cpu()[0].tolist()]
    return canonical_sha256(values)


def timed_sample_record(
    sample: Mapping[str, Any],
    *,
    method: str,
    repeat_index: int,
    order_index: int,
    endpoint_cache_length: int,
    generated: torch.Tensor,
) -> dict[str, Any]:
    phases = {name: float(value) for name, value in sample["phase_cuda_ms"].items()}
    if set(phases) != EXPECTED_PHASES[method]:
        raise RuntimeError(
            f"{method} emitted phase set {sorted(phases)}, expected "
            f"{sorted(EXPECTED_PHASES[method])}"
        )
    continuation_ms = phases.get("greedy_continuation_64")
    if continuation_ms is None:
        raise RuntimeError("timed task is missing the greedy_continuation_64 phase")
    task_ms = float(sample["cuda_end_to_end_ms"])
    replay_ms = task_ms - continuation_ms
    if replay_ms <= 0.0 or task_ms <= 0.0:
        raise RuntimeError("formal timing produced a non-positive duration")
    if not math.isclose(sum(phases.values()), task_ms, rel_tol=0.0, abs_tol=0.05):
        raise RuntimeError("named CUDA phases do not sum to task CUDA time")
    if generated.shape != (1, CONTINUATION_TOKENS):
        raise RuntimeError("timed path did not retain exactly 64 generated tokens")
    return {
        "method": method,
        "repeat_index": repeat_index,
        "order_index": order_index,
        "phase_cuda_ms": phases,
        "replay_completion_cuda_ms": replay_ms,
        "task_completion_cuda_ms": task_ms,
        "task_completion_host_wall_ms": float(sample["host_wall_ms"]),
        "host_minus_cuda_ms": float(sample["host_minus_cuda_ms"]),
        "peak_incremental_allocated_bytes": int(
            sample["peak_incremental_allocated_bytes"]
        ),
        "peak_incremental_reserved_bytes": int(
            sample["peak_incremental_reserved_bytes"]
        ),
        "endpoint_cache_length": endpoint_cache_length,
        "generated_shape": [1, CONTINUATION_TOKENS],
        "generated_sha256": token_sequence_sha256(generated),
    }


def endpoint_control(
    output: Any,
    *,
    cache_length: Callable[[Any], int],
    expected_layers: int,
) -> dict[str, Any]:
    logits = output.logits
    cache = output.past_key_values
    observed_cache_length = int(cache_length(cache))
    layers = len(getattr(cache, "layers", []))
    finite = bool(torch.isfinite(logits).all().item())
    passed = bool(
        observed_cache_length == N_TOKENS + L_TOKENS
        and layers == expected_layers
        and list(logits.shape[:2]) == [1, 1]
        and logits.dtype == torch.bfloat16
        and logits.device.type == "cuda"
        and finite
    )
    return {
        "passed": passed,
        "cache_length": observed_cache_length,
        "expected_cache_length": N_TOKENS + L_TOKENS,
        "initialized_layers": layers,
        "expected_layers": expected_layers,
        "logits_shape": [int(value) for value in logits.shape],
        "logits_dtype": str(logits.dtype),
        "logits_device_type": logits.device.type,
        "logits_all_finite": finite,
        "boundary_logits_sha256": tensor_sha256(logits),
    }


def verify_timing_hash_controls(
    timings: Sequence[Mapping[str, Any]], continuation: Mapping[str, Any]
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for method in METHODS:
        hashes = [
            str(timing["generated_sha256"])
            for timing in timings
            if timing["method"] == method
        ]
        quality_hash = str(continuation[method]["greedy_sha256"])
        if len(hashes) != TIMING_REPEATS:
            raise RuntimeError(f"{method} does not have exactly three timing hashes")
        stable = len(set(hashes)) == 1
        matches_quality = stable and hashes[0] == quality_hash
        result[method] = {
            "timing_repeat_hashes": hashes,
            "quality_path_greedy_sha256": quality_hash,
            "timing_repeats_stable": stable,
            "timing_hash_matches_quality_path": matches_quality,
            "passed": bool(stable and matches_quality),
        }
    result["all_passed"] = bool(all(result[method]["passed"] for method in METHODS))
    return result


def validate_completed_record_controls(record: Mapping[str, Any]) -> None:
    """Validate durable endpoint and hash structures before resume/completion."""

    endpoints = record.get("endpoint_controls")
    if not isinstance(endpoints, Mapping) or endpoints.get("all_passed") is not True:
        raise RuntimeError("formal record is missing passing endpoint controls")
    for method in METHODS:
        endpoint = endpoints.get(method)
        if not isinstance(endpoint, Mapping):
            raise RuntimeError(f"formal record is missing {method} endpoint control")
        expected = {
            "passed": True,
            "cache_length": N_TOKENS + L_TOKENS,
            "expected_cache_length": N_TOKENS + L_TOKENS,
            "initialized_layers": EXPECTED_LAYERS,
            "expected_layers": EXPECTED_LAYERS,
            "logits_shape": [1, 1, EXPECTED_VOCAB_SIZE],
            "logits_dtype": "torch.bfloat16",
            "logits_device_type": "cuda",
            "logits_all_finite": True,
        }
        if any(endpoint.get(name) != value for name, value in expected.items()):
            raise RuntimeError(f"formal {method} endpoint control is incomplete")
        require_sha256(
            endpoint.get("boundary_logits_sha256"),
            name=f"{method}.boundary_logits_sha256",
        )

    continuation = record.get("continuation")
    timings = record.get("timing_repeats")
    controls = record.get("timing_hash_controls")
    if not isinstance(continuation, Mapping) or not isinstance(timings, list):
        raise RuntimeError("formal record is missing continuation/timing evidence")
    if not isinstance(controls, Mapping) or controls.get("all_passed") is not True:
        raise RuntimeError("formal record is missing passing timing-hash controls")
    if len(timings) != len(METHODS) * TIMING_REPEATS:
        raise RuntimeError("formal record does not have six timed method calls")
    expected_orders = record.get("repeat_method_orders")
    if not isinstance(expected_orders, list) or len(expected_orders) != TIMING_REPEATS:
        raise RuntimeError("formal record is missing its repeat-order schedule")
    for repeat_index, expected_order in enumerate(expected_orders):
        repeat_rows = sorted(
            (row for row in timings if row.get("repeat_index") == repeat_index),
            key=lambda row: int(row.get("order_index", -1)),
        )
        if [row.get("order_index") for row in repeat_rows] != [0, 1] or [
            row.get("method") for row in repeat_rows
        ] != expected_order:
            raise RuntimeError("formal record timing order differs from its schedule")
    for method in METHODS:
        quality_hash = require_sha256(
            continuation.get(method, {}).get("greedy_sha256"),
            name=f"{method}.quality_greedy_sha256",
        )
        method_rows = [row for row in timings if row.get("method") == method]
        hashes = [
            require_sha256(
                row.get("generated_sha256"), name=f"{method}.timing_generated_sha256"
            )
            for row in method_rows
        ]
        for row in method_rows:
            phases = row.get("phase_cuda_ms", {})
            phase_values = list(phases.values()) if isinstance(phases, Mapping) else []
            task_ms = row.get("task_completion_cuda_ms")
            replay_ms = row.get("replay_completion_cuda_ms")
            if (
                not phase_values
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                    or float(value) < 0.0
                    for value in phase_values
                )
                or isinstance(task_ms, bool)
                or not isinstance(task_ms, (int, float))
                or not math.isfinite(float(task_ms))
                or float(task_ms) <= 0.0
                or isinstance(replay_ms, bool)
                or not isinstance(replay_ms, (int, float))
                or not math.isfinite(float(replay_ms))
                or float(replay_ms) <= 0.0
                or "greedy_continuation_64" not in phases
                or not math.isclose(
                    sum(float(value) for value in phase_values),
                    float(task_ms),
                    rel_tol=0.0,
                    abs_tol=0.05,
                )
                or not math.isclose(
                    float(task_ms) - float(phases["greedy_continuation_64"]),
                    float(replay_ms),
                    rel_tol=0.0,
                    abs_tol=1e-6,
                )
            ):
                raise RuntimeError(f"formal {method} timing values are incomplete")
        if (
            len(method_rows) != TIMING_REPEATS
            or any(
                set(row.get("phase_cuda_ms", {})) != EXPECTED_PHASES[method]
                for row in method_rows
            )
            or any(row.get("endpoint_cache_length") != 2623 for row in method_rows)
            or any(row.get("generated_shape") != [1, 64] for row in method_rows)
            or len(set(hashes)) != 1
            or hashes[0] != quality_hash
        ):
            raise RuntimeError(f"formal {method} timing/hash structure is incomplete")
        expected_control = {
            "timing_repeat_hashes": hashes,
            "quality_path_greedy_sha256": quality_hash,
            "timing_repeats_stable": True,
            "timing_hash_matches_quality_path": True,
            "passed": True,
        }
        if controls.get(method) != expected_control:
            raise RuntimeError(f"formal {method} hash-control receipt is inconsistent")


def source_hashes(args: argparse.Namespace) -> dict[str, str]:
    paths = {
        **formal_binding_paths(),
        "formal_freeze": args.formal_freeze,
        "eligibility_protocol": EXPERIMENT_DIR / "PROTOCOL.md",
        "eligibility_freeze": EXPERIMENT_DIR / "ELIGIBILITY_FREEZE.json",
        "eligibility_driver": EXPERIMENT_DIR / "profile_sdpa_eligibility.py",
        "eligibility_receipt": args.eligibility_receipt,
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
        raise FileNotFoundError("missing formal provenance: " + ", ".join(missing))
    return {name: canonicalized_sha256_file(path) for name, path in paths.items()}


def run_one_case(
    *,
    model: Any,
    e1: Any,
    e4: Any,
    cache_sequence_length: Callable[[Any], int],
    sample_manifest: Mapping[str, Any],
    token_stream: Sequence[int],
    plan_entry: Mapping[str, Any],
    run_fingerprint: str,
    device: torch.device,
    dimensions: Any,
    logit_kwargs: Mapping[str, int],
) -> dict[str, Any]:
    sample = e4.find_sample(sample_manifest, str(plan_entry["sample_id"]))
    rebuilt = e4.reconstruct_regime_tokens(token_stream, sample, PRIMARY_REGIME)
    prefix_ids = torch.tensor(
        [rebuilt["target_prefix"]], device=device, dtype=torch.long
    )
    span_ids = torch.tensor([rebuilt["A"]], device=device, dtype=torch.long)
    continuation_ids = torch.tensor([rebuilt["B"]], device=device, dtype=torch.long)

    prefix_timed = e1._measure_prefix_prefill(  # pylint: disable=protected-access
        model=model,
        prefix_ids=prefix_ids,
        device=device,
        cache_length=cache_sequence_length,
        logit_kwargs=dict(logit_kwargs),
    )
    prefix_cache = prefix_timed.result
    prefix_timed.result = None
    if prefix_cache is None or cache_sequence_length(prefix_cache) != N_TOKENS:
        raise RuntimeError("formal input prefill failed its cache control")
    source_layers = e1._extract_prefix_layers(prefix_cache)  # pylint: disable=protected-access
    timing_records: list[dict[str, Any]] = []
    expected_task_cache_length = N_TOKENS + L_TOKENS + CONTINUATION_TOKENS - 1
    for repeat_index, method_order in enumerate(plan_entry["repeat_method_orders"]):
        for order_index, method in enumerate(method_order):
            operation = e4.make_timed_task_operation(
                method,
                model=model,
                prefix_cache=prefix_cache,
                source_layers=source_layers,
                source_start=SOURCE_START,
                n_value=N_TOKENS,
                span_ids=span_ids,
                logit_kwargs=dict(logit_kwargs),
            )
            timed = e1._timed_cuda_run(  # pylint: disable=protected-access
                operation,
                device=device,
                validator=e4._validate_output_cache_length(  # pylint: disable=protected-access
                    expected_task_cache_length
                ),
                retain_result=True,
            )
            endpoint_cache, generated = timed.result
            timing_records.append(
                timed_sample_record(
                    timed.sample,
                    method=method,
                    repeat_index=repeat_index,
                    order_index=order_index,
                    endpoint_cache_length=cache_sequence_length(endpoint_cache),
                    generated=generated,
                )
            )
            del timed, endpoint_cache, generated

    def no_phase(_name: str) -> None:
        return None

    pf_output = e4._replay_output(  # pylint: disable=protected-access
        "pf",
        model=model,
        prefix_cache=prefix_cache,
        source_layers=source_layers,
        source_start=SOURCE_START,
        n_value=N_TOKENS,
        span_ids=span_ids,
        logit_kwargs=dict(logit_kwargs),
        finish_phase=no_phase,
    )
    tx_output = e4._replay_output(  # pylint: disable=protected-access
        "tx_b1",
        model=model,
        prefix_cache=prefix_cache,
        source_layers=source_layers,
        source_start=SOURCE_START,
        n_value=N_TOKENS,
        span_ids=span_ids,
        logit_kwargs=dict(logit_kwargs),
        finish_phase=no_phase,
    )
    continuation = e4.build_continuation_quality(
        model,
        pf_output,
        tx_output,
        continuation_ids,
        logit_kwargs=dict(logit_kwargs),
    )
    endpoint_controls = {
        "pf": endpoint_control(
            pf_output,
            cache_length=cache_sequence_length,
            expected_layers=int(model.config.num_hidden_layers),
        ),
        "tx_b1": endpoint_control(
            tx_output,
            cache_length=cache_sequence_length,
            expected_layers=int(model.config.num_hidden_layers),
        ),
    }
    endpoint_controls["all_passed"] = bool(
        endpoint_controls["pf"]["passed"] and endpoint_controls["tx_b1"]["passed"]
    )
    timing_hash_controls = verify_timing_hash_controls(timing_records, continuation)
    if not endpoint_controls["all_passed"] or not timing_hash_controls["all_passed"]:
        raise RuntimeError("formal case failed endpoint or deterministic-hash controls")

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "case_id": plan_entry["case_id"],
        "sample_id": plan_entry["sample_id"],
        "global_index": int(plan_entry["global_index"]),
        "content_seed": int(plan_entry["content_seed"]),
        "regime": PRIMARY_REGIME,
        "n": N_TOKENS,
        "l": L_TOKENS,
        "h": CONTINUATION_TOKENS,
        "run_fingerprint": run_fingerprint,
        "attention_implementation": ATTENTION_BACKEND,
        "repeat_method_orders": plan_entry["repeat_method_orders"],
        "token_hashes": plan_entry["token_hashes"],
        "input_prefill_timing": prefix_timed.sample,
        "timing_repeats": timing_records,
        "continuation": continuation,
        "endpoint_controls": endpoint_controls,
        "timing_hash_controls": timing_hash_controls,
        "timing_scope": {
            "input_prefill_separate_and_excluded": True,
            "replay_includes_method_owned_cache_materialization": True,
            "task_includes_fixed_64_greedy_continuation": True,
            "quality_recomputation_excluded": True,
            "fixed_horizon_ignores_eos": True,
        },
        "workload_accounting": {
            method: e1.workload_accounting(
                method, n=N_TOKENS, span_length=L_TOKENS, dimensions=dimensions
            )
            for method in METHODS
        },
        "contains_token_id_arrays": False,
        "contains_decoded_text": False,
        "completed_at": utc_now(),
    }
    del (
        prefix_timed,
        prefix_cache,
        source_layers,
        pf_output,
        tx_output,
        prefix_ids,
        span_ids,
        continuation_ids,
    )
    gc.collect()
    torch.cuda.empty_cache()
    return payload


def warmup(
    *,
    model: Any,
    e1: Any,
    e4: Any,
    cache_sequence_length: Callable[[Any], int],
    sample_manifest: Mapping[str, Any],
    token_stream: Sequence[int],
    device: torch.device,
    logit_kwargs: Mapping[str, int],
) -> None:
    rebuilt = e4.reconstruct_regime_tokens(
        token_stream, sample_manifest["warmup"], PRIMARY_REGIME
    )
    prefix_ids = torch.tensor(
        [rebuilt["target_prefix"]], device=device, dtype=torch.long
    )
    span_ids = torch.tensor([rebuilt["A"]], device=device, dtype=torch.long)
    prefix_output = model(input_ids=prefix_ids, use_cache=True, **dict(logit_kwargs))
    prefix_cache = prefix_output.past_key_values
    if cache_sequence_length(prefix_cache) != N_TOKENS:
        raise RuntimeError("formal warm-up prefix cache length mismatch")
    source_layers = e1._extract_prefix_layers(prefix_cache)  # pylint: disable=protected-access
    for order in warmup_orders():
        for method in order:
            operation = e4.make_timed_task_operation(
                method,
                model=model,
                prefix_cache=prefix_cache,
                source_layers=source_layers,
                source_start=SOURCE_START,
                n_value=N_TOKENS,
                span_ids=span_ids,
                logit_kwargs=dict(logit_kwargs),
            )
            cache, generated = operation(lambda _name: None)
            if cache_sequence_length(
                cache
            ) != N_TOKENS + L_TOKENS + CONTINUATION_TOKENS - 1 or generated.shape != (
                1,
                CONTINUATION_TOKENS,
            ):
                raise RuntimeError("formal warm-up endpoint control failed")
            del cache, generated
            torch.cuda.synchronize(device)
    del prefix_output, prefix_cache, source_layers, prefix_ids, span_ids
    gc.collect()
    torch.cuda.empty_cache()


def completion_receipt(
    *,
    raw_jsonl: Path,
    records: Sequence[Mapping[str, Any]],
    run_manifest_path: Path,
    eligibility_receipt_path: Path,
    formal_freeze_path: Path,
) -> dict[str, Any]:
    if len(records) != EXPECTED_CASES:
        raise RuntimeError("completion receipt requires exactly 90 cases")
    for record in records:
        validate_completed_record_controls(record)
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    first_counts = {method: 0 for method in METHODS}
    for record in records:
        for order in record["repeat_method_orders"]:
            first_counts[str(order[0])] += 1
    payload: dict[str, Any] = {
        "schema_version": COMPLETION_SCHEMA_VERSION,
        "status": "complete",
        "completed_at": utc_now(),
        "case_count": len(records),
        "expected_case_count": EXPECTED_CASES,
        "first_case_id": records[0]["case_id"],
        "last_case_id": records[-1]["case_id"],
        "run_fingerprint": run_manifest["run_fingerprint"],
        "timed_method_invocations": len(records) * len(METHODS) * TIMING_REPEATS,
        "warmup_method_invocations": WARMUP_BLOCKS * len(METHODS),
        "method_first_counts": first_counts,
        "raw_jsonl": raw_jsonl.relative_to(PROJECT_ROOT).as_posix(),
        "raw_jsonl_sha256": canonicalized_sha256_file(raw_jsonl),
        "run_manifest": run_manifest_path.relative_to(PROJECT_ROOT).as_posix(),
        "run_manifest_sha256": canonicalized_sha256_file(run_manifest_path),
        "eligibility_receipt": eligibility_receipt_path.relative_to(
            PROJECT_ROOT
        ).as_posix(),
        "eligibility_receipt_sha256": canonicalized_sha256_file(eligibility_receipt_path),
        "formal_protocol_sha256": canonicalized_sha256_file(FORMAL_PROTOCOL_PATH),
        "formal_freeze": formal_freeze_path.relative_to(PROJECT_ROOT).as_posix(),
        "formal_freeze_sha256": canonicalized_sha256_file(formal_freeze_path),
        "all_endpoint_controls_passed": True,
        "all_timing_hash_controls_passed": True,
        "contains_token_id_arrays": False,
        "contains_decoded_text": False,
    }
    payload["canonical_payload_sha256_without_this_field"] = canonical_sha256(payload)
    return payload


def run(args: argparse.Namespace) -> dict[str, Any]:
    validate_formal_freeze(args.formal_freeze)
    eligibility_receipt = validate_eligibility_receipt(args.eligibility_receipt)
    validate_eligibility_provenance(
        eligibility_receipt, eligibility_provenance_paths(args)
    )
    eligibility.validate_runtime_contract(os.environ.get("CUDA_VISIBLE_DEVICES"))
    gpu_preflight = eligibility.physical_gpu_preflight(PHYSICAL_GPU_INDEX)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    validate_environment_against_eligibility(
        eligibility_receipt,
        visible_device_count=torch.cuda.device_count(),
        physical_gpu=gpu_preflight,
    )
    dependencies = eligibility.load_project_dependencies()
    e1 = dependencies["e1"]
    e4 = dependencies["e4"]
    cache_sequence_length = dependencies["cache_sequence_length"]
    rotary_family = dependencies["rotary_family"]

    sample_manifest = e4.load_verified_sample_manifest(args.sample_manifest)
    e4.verify_dataset_log(args.dataset_log)
    plan = build_case_plan(sample_manifest)
    provenance = source_hashes(args)
    run_manifest_payload = build_run_manifest_payload(
        plan=plan,
        provenance=provenance,
        sample_manifest_sha256=canonicalized_sha256_file(args.sample_manifest),
        eligibility_receipt_sha256=canonicalized_sha256_file(args.eligibility_receipt),
        formal_protocol_sha256=canonicalized_sha256_file(FORMAL_PROTOCOL_PATH),
        formal_freeze_sha256=canonicalized_sha256_file(args.formal_freeze),
        physical_gpu_uuid=str(gpu_preflight["uuid"]),
    )
    args.output_root.mkdir(parents=True, exist_ok=True)
    run_manifest_path = args.output_root / "run_manifest.json"
    raw_jsonl = args.output_root / "cases.jsonl"
    final_receipt_path = args.output_root / "completion_receipt.json"
    if final_receipt_path.exists():
        raise FileExistsError(
            f"formal completion receipt already exists: {final_receipt_path}"
        )
    ensure_run_manifest(run_manifest_path, run_manifest_payload)
    existing = load_jsonl(raw_jsonl)
    validate_existing_prefix(
        existing,
        plan,
        run_fingerprint=str(run_manifest_payload["run_fingerprint"]),
    )

    eligibility.validate_runtime_contract(
        os.environ.get("CUDA_VISIBLE_DEVICES"),
        visible_device_count=torch.cuda.device_count(),
    )
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.manual_seed(ORDER_SEED)
    torch.cuda.manual_seed_all(ORDER_SEED)
    torch.set_grad_enabled(False)

    model_path = args.model_root / MODEL_REVISION
    e4.verify_tokenizer_files(model_path, sample_manifest)
    e4.verify_model_files(model_path, args.model_manifest)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    token_stream = e4.rebuild_token_stream(
        args.dataset_root, tokenizer, sample_manifest
    )
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation=ATTENTION_BACKEND,
        )
        .to(device)
        .eval()
    )
    if str(model.config._attn_implementation) != ATTENTION_BACKEND:
        raise RuntimeError("formal model did not retain SDPA attention")
    if rotary_family(model) != "llama":
        raise RuntimeError("formal model did not retain native Llama RoPE")
    if (
        int(model.config.num_hidden_layers) != EXPECTED_LAYERS
        or int(model.config.vocab_size) != EXPECTED_VOCAB_SIZE
    ):
        raise RuntimeError(
            "formal model architecture differs from the frozen checkpoint"
        )
    if "OptimizedModule" in type(model).__qualname__:
        raise RuntimeError("torch.compile-wrapped model is forbidden")
    dimensions = e1._model_dimensions(model)  # pylint: disable=protected-access
    logit_kwarg_name, logit_kwargs = e1._last_logit_kwarg(model)  # pylint: disable=protected-access

    runtime_receipt = {
        "host": platform.node(),
        "python": sys.version.replace("\n", " "),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "logical_cuda_device_count": torch.cuda.device_count(),
        "logical_device_name": torch.cuda.get_device_name(device),
        "physical_gpu": gpu_preflight,
        "attention_implementation_loaded": str(model.config._attn_implementation),
        "torch_compile": False,
        "cuda_graph_capture": False,
        "tf32_allowed": bool(torch.backends.cuda.matmul.allow_tf32),
        "last_logit_forward_kwarg": logit_kwarg_name,
        "sdpa_flags": current_sdpa_flags(),
    }

    with torch.inference_mode():
        warmup(
            model=model,
            e1=e1,
            e4=e4,
            cache_sequence_length=cache_sequence_length,
            sample_manifest=sample_manifest,
            token_stream=token_stream,
            device=device,
            logit_kwargs=logit_kwargs,
        )
        for plan_entry in plan[len(existing) :]:
            payload = run_one_case(
                model=model,
                e1=e1,
                e4=e4,
                cache_sequence_length=cache_sequence_length,
                sample_manifest=sample_manifest,
                token_stream=token_stream,
                plan_entry=plan_entry,
                run_fingerprint=str(run_manifest_payload["run_fingerprint"]),
                device=device,
                dimensions=dimensions,
                logit_kwargs=logit_kwargs,
            )
            payload["runtime"] = runtime_receipt
            line_hash = append_jsonl(raw_jsonl, payload)
            print(
                json.dumps(
                    {
                        "case_id": payload["case_id"],
                        "line_sha256": line_hash,
                        "completed_cases": len(load_jsonl(raw_jsonl)),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

    completed = load_jsonl(raw_jsonl)
    validate_existing_prefix(
        completed,
        plan,
        run_fingerprint=str(run_manifest_payload["run_fingerprint"]),
    )
    receipt = completion_receipt(
        raw_jsonl=raw_jsonl,
        records=completed,
        run_manifest_path=run_manifest_path,
        eligibility_receipt_path=args.eligibility_receipt,
        formal_freeze_path=args.formal_freeze,
    )
    atomic_create_json(final_receipt_path, receipt)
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
    parser.add_argument(
        "--eligibility-receipt",
        type=Path,
        default=Path(
            "runs/a10/eligibility_receipt.json"
        ),
    )
    parser.add_argument(
        "--formal-freeze",
        type=Path,
        default=Path("runs/a10/formal_freeze.json"),
    )
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args(argv)
    for field in (
        "model_root",
        "dataset_root",
        "sample_manifest",
        "dataset_log",
        "model_manifest",
        "eligibility_receipt",
        "formal_freeze",
        "output_root",
    ):
        setattr(args, field, resolve_project_path(getattr(args, field)))
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        receipt = run(args)
    except Exception as error:  # pragma: no cover - remote append-only evidence path
        args.output_root.mkdir(parents=True, exist_ok=True)
        failure_path = args.output_root / f"failure_{utc_now().replace(':', '')}.json"
        failure: dict[str, Any] = {
            "schema_version": "sdpa-formal-failure-v1",
            "status": "failed",
            "failed_at": utc_now(),
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
            "backend_fallback_permitted": False,
        }
        failure["canonical_payload_sha256_without_this_field"] = canonical_sha256(
            failure
        )
        atomic_create_json(failure_path, failure)
        raise
    print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
