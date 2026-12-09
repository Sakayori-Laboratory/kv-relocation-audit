#!/usr/bin/env python3
"""Frozen E4e SmolLM2 quality-only replay on real code-diff cases.

Preparation reconstructs all public Git blobs and token hashes and writes an
immutable execution plan before any model is loaded.  Execution records only
hashes, booleans, and numeric quality metrics; it intentionally has no timing
path or timing claim.
"""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import gc
import hashlib
import json
import math
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from prepare_e4e_code_diff import (  # noqa: E402
    B_TOKENS,
    EXPECTED_ELIGIBLE_POOL_COUNTS,
    EXPECTED_SELECTED_IDENTITY_SHA256,
    L_TOKENS,
    MODEL_ID,
    MODEL_REVISION,
    N_TOKENS,
    PROTOCOL_PATH,
    PROTOCOL_SHA256,
    PROTOCOL_VERSION,
    REPOSITORIES,
    SCHEMA_VERSION as SAMPLE_SCHEMA_VERSION,
    build_manifest,
    canonical_sha256,
    json_bytes,
    pinned_runtime_evidence,
    reconstruct_selected_sample,
    sha256_file,
    tokenizer_evidence,
    verify_repository,
)


CASE_SCHEMA_VERSION = "e4e-code-diff-replay-case-v1"
RUN_SCHEMA_VERSION = "e4e-code-diff-replay-run-v1"
SHARD_SCHEMA_VERSION = "e4e-code-diff-replay-shard-v1"
COMPLETION_SCHEMA_VERSION = "e4e-code-diff-replay-completion-v1"
FAILURE_SCHEMA_VERSION = "e4e-code-diff-replay-failure-v1"
METHODS = ("pf", "tx_b1")
ORDER_SEED = 20260722
EXPECTED_TRANSFORMERS_VERSION = "5.14.1"
EXPECTED_TORCH_VERSION = "2.12.1+cu130"
EXPECTED_CUDA_BUILD = "13.0"
EXPECTED_PYTHON = (3, 12, 3)
EXPECTED_CUBLAS_WORKSPACE_CONFIG = ":4096:8"
PREFLIGHT_MAX_AGE_SECONDS = 300
EXPECTED_NUM_SHARDS = 2
DEFAULT_RAW_ROOT = Path("results/raw/remote/e4e/code_diff_replay_v1")
DEFAULT_MANIFEST = Path("results/e4e/code_diff_replay_v1/sample_manifest.json")

EXPECTED_CHECKPOINT_FILES: dict[str, tuple[int, str]] = {
    ".gitattributes": (
        1519,
        "11ad7efa24975ee4b0c3c3a38ed18737f0658a5f75a0a96787b576a78a023361",
    ),
    "README.md": (
        7201,
        "83c5404c1162e01c59e08fec9e8233b357ecf0ca3249e78f4b1ee13c5b3c320c",
    ),
    "config.json": (
        635,
        "33397f6af8090f7290f27ce6fb1cd23a95fd0915a5c648dfd10b6002aaf7fc48",
    ),
    "generation_config.json": (
        111,
        "2056c988e990b0d13670f63f2f3b87b3b6d07edaf7a3416998ba27dab2d8a059",
    ),
    "merges.txt": (
        466391,
        "0b54e8aa4e53d5383e2e4bc635a56b43f9647f7b13832d5d9ecd8f82dac4f510",
    ),
    "model.safetensors": (
        3422777952,
        "1193528982f4ac0c0b707ce36fd7dc03a0ef6f3e1a432deb886dce2e90c300c0",
    ),
    "special_tokens_map.json": (
        831,
        "e786b595b9a23148bf1630df78d9037a048ea671e48bfd3549a1e3c233742bb3",
    ),
    "tokenizer.json": (
        2104556,
        "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    ),
    "tokenizer_config.json": (
        3658,
        "4bb9af56a342753d39374f4016a16574cab299fe088e896f425ce3c433f61424",
    ),
    "vocab.json": (
        800662,
        "82b84012e3add4d01d12ba14442026e49b8cbbaead1f79ecf3d919784f82dc79",
    ),
}
EXPECTED_MODEL_CONFIG = {
    "architectures": ["LlamaForCausalLM"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": 0,
    "eos_token_id": 0,
    "hidden_act": "silu",
    "hidden_size": 2048,
    "initializer_range": 0.02,
    "intermediate_size": 8192,
    "max_position_embeddings": 8192,
    "model_type": "llama",
    "num_attention_heads": 32,
    "num_hidden_layers": 24,
    "num_key_value_heads": 32,
    "pretraining_tp": 1,
    "rms_norm_eps": 1e-5,
    "rope_scaling": None,
    "rope_theta": 130000,
    "tie_word_embeddings": True,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.40.1",
    "use_cache": True,
    "vocab_size": 49152,
}
EXPECTED_PARAMETER_COUNT = 1_711_376_384
EXPECTED_TENSOR_COUNT = 218
EXPECTED_SAFETENSORS_HEADER_BYTES = 25_176
E0_EVIDENCE_PATH = PROJECT_ROOT / "results/raw/remote/e0/smollm2_e0_correctness_v2.json"
EXPECTED_E0_EVIDENCE_SHA256 = (
    "89f8d428d3908127c4e594cfe00caaf2363b16b365b671a9bf734b1824a55b2f"
)
EXPECTED_E0_CHECK_NAMES = (
    "chunk_vs_serial_logits_finite",
    "coordinate_shift_logits_finite",
    "roundtrip_logits_finite",
    "chunk_vs_serial_all_span_top1",
    "chunk_vs_serial_final_top1",
    "chunk_vs_serial_cache_not_gross",
    "chunk_vs_serial_logits_not_gross",
    "coordinate_shift_remapped_keys_within_calibrated_tolerance",
    "coordinate_shift_values_within_calibrated_tolerance",
    "coordinate_shift_logits_within_calibrated_tolerance",
    "coordinate_shift_top1_agrees_or_numeric_near_ties_explained",
    "coordinate_shift_final_logits_top1_or_numeric_near_tie_explained",
    "roundtrip_independent_storage",
    "roundtrip_prefix_cache_exact",
    "roundtrip_next_computation_exact",
    "same_schedule_repeats_exact",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def require_sha256(value: Any, *, name: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise RuntimeError(f"{name} must be a lowercase SHA-256 digest")
    return value


def validate_e0_evidence(path: Path = E0_EVIDENCE_PATH) -> str:
    if not path.is_file() or canonicalized_sha256_file(path) != EXPECTED_E0_EVIDENCE_SHA256:
        raise RuntimeError("E4e exact SmolLM2 E0 evidence hash mismatch")
    payload = json.loads(path.read_text(encoding="utf-8"))
    model = payload.get("model")
    checks = payload.get("checks")
    if (
        payload.get("status") != "pass"
        or not isinstance(model, Mapping)
        or model.get("id") != MODEL_ID
        or model.get("revision") != MODEL_REVISION
        or model.get("dtype") != "torch.bfloat16"
        or model.get("attention_implementation") != "eager"
        or not isinstance(checks, list)
        or tuple(check.get("name") for check in checks if isinstance(check, Mapping))
        != EXPECTED_E0_CHECK_NAMES
        or any(
            not isinstance(check, Mapping) or check.get("passed") is not True
            for check in checks
        )
    ):
        raise RuntimeError("E4e SmolLM2 E0 evidence does not contain exact passing checks")
    return EXPECTED_E0_EVIDENCE_SHA256


def resolve_project_path(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def atomic_replace_json(path: Path, payload: Any) -> None:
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
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
        temporary_name = None
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)


def atomic_create_json(path: Path, payload: Any) -> None:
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
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary_name, path)
        Path(temporary_name).unlink()
        temporary_name = None
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)


def sanitized_failure_payload(
    error: BaseException,
    *,
    case_id: str | None,
    run_fingerprint: str | None,
    failed_at: str | None = None,
) -> dict[str, Any]:
    """Return public failure evidence without diagnostic text or host paths."""

    private_diagnostic = f"{type(error).__name__}:{error}"
    return {
        "schema_version": FAILURE_SCHEMA_VERSION,
        "status": "failed",
        "case_id": case_id,
        "run_fingerprint": run_fingerprint,
        "error_type": type(error).__name__,
        "private_diagnostic_sha256": hashlib.sha256(
            private_diagnostic.encode("utf-8", errors="replace")
        ).hexdigest(),
        "contains_error_message": False,
        "contains_traceback": False,
        "contains_host_or_command": False,
        "contains_source_code_text": False,
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
        "failed_at": failed_at or utc_now(),
    }


def load_sample_manifest(path: Path) -> tuple[dict[str, Any], str]:
    file_hash = canonicalized_sha256_file(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != SAMPLE_SCHEMA_VERSION:
        raise RuntimeError("E4e sample manifest has an unexpected schema")
    if payload.get("status") != "frozen_before_e4e_model_forward":
        raise RuntimeError("E4e sample manifest was not frozen before model forward")
    canonical = payload.get("canonical_payload_sha256_without_this_field")
    without = dict(payload)
    without.pop("canonical_payload_sha256_without_this_field", None)
    if canonical_sha256(without) != canonical:
        raise RuntimeError("E4e sample manifest canonical hash mismatch")
    if payload.get("protocol") != {
        "path": "experiments/E4E_PROTOCOL.md",
        "version": PROTOCOL_VERSION,
        "sha256": PROTOCOL_SHA256,
    }:
        raise RuntimeError("E4e sample manifest protocol binding mismatch")
    if payload.get("model") != {
        "id": MODEL_ID,
        "revision": MODEL_REVISION,
        "dtype": "bfloat16",
        "attention_implementation": "eager",
    }:
        raise RuntimeError("E4e sample manifest model binding mismatch")
    selection = payload.get("selection")
    if (
        not isinstance(selection, Mapping)
        or selection.get("pre_freeze_eligible_pool_counts")
        != EXPECTED_ELIGIBLE_POOL_COUNTS
        or selection.get("selected_identity_sha256")
        != EXPECTED_SELECTED_IDENTITY_SHA256
        or selection.get("maximum_cases_per_path") != 3
    ):
        raise RuntimeError("E4e sample manifest feasibility binding mismatch")
    builder = payload.get("builder")
    if (
        not isinstance(builder, Mapping)
        or builder.get("path") != "scripts/prepare_e4e_code_diff.py"
        or builder.get("sha256")
        != canonicalized_sha256_file(PROJECT_ROOT / "scripts/prepare_e4e_code_diff.py")
        or builder.get("model_forward_executed") is not False
    ):
        raise RuntimeError("E4e sample manifest builder binding mismatch")
    samples = payload.get("samples")
    if not isinstance(samples, list) or len(samples) != 30:
        raise RuntimeError("E4e sample manifest must contain exactly 30 cases")
    if Counter(sample.get("identity", {}).get("repo") for sample in samples) != Counter(
        {"flask": 10, "requests": 10, "httpx": 10}
    ):
        raise RuntimeError("E4e sample manifest is not stratified 10/10/10")
    if len({sample.get("case_id") for sample in samples}) != 30:
        raise RuntimeError("E4e case identifiers are not unique")
    if [sample.get("global_index") for sample in samples] != list(range(30)):
        raise RuntimeError("E4e global indices must be exactly 0..29")
    serialized = path.read_text(encoding="utf-8")
    for prohibited in ("source_code_text", "decoded_prompt", "token_ids"):
        if f'"{prohibited}"' in serialized:
            raise RuntimeError(
                f"E4e sample manifest contains prohibited field {prohibited}"
            )
    return payload, file_hash


def verify_tokenizer_files(model_path: Path, manifest: Mapping[str, Any]) -> None:
    tokenizer = manifest.get("tokenizer")
    if not isinstance(tokenizer, Mapping):
        raise RuntimeError("E4e manifest lacks tokenizer evidence")
    for record in tokenizer.get("files", []):
        path = model_path / str(record["path"])
        if not path.is_file() or path.stat().st_size != int(record["bytes"]):
            raise RuntimeError(f"E4e tokenizer file size mismatch: {path}")
        if canonicalized_sha256_file(path) != record["sha256"]:
            raise RuntimeError(f"E4e tokenizer file hash mismatch: {path}")


def verify_strict_checkpoint(
    model_path: Path, model_manifest_path: Path
) -> dict[str, Any]:
    """Verify exact repository files, config, and safetensors inventory."""

    manifest = json.loads(model_manifest_path.read_text(encoding="utf-8"))
    if set(manifest) != {
        "files",
        "license",
        "model_id",
        "model_revision",
        "resolved_local_path",
        "tokenizer_id",
        "tokenizer_revision",
    }:
        raise RuntimeError("SmolLM2 checkpoint manifest has unexpected fields")
    if (
        manifest.get("model_id") != MODEL_ID
        or manifest.get("tokenizer_id") != MODEL_ID
        or manifest.get("model_revision") != MODEL_REVISION
        or manifest.get("tokenizer_revision") != MODEL_REVISION
        or manifest.get("license") != "Apache-2.0"
    ):
        raise RuntimeError("SmolLM2 checkpoint manifest identity mismatch")
    records = manifest.get("files")
    if not isinstance(records, list) or len(records) != len(EXPECTED_CHECKPOINT_FILES):
        raise RuntimeError("SmolLM2 checkpoint manifest file record count mismatch")
    declared_files: dict[str, tuple[int, str]] = {}
    for record in records:
        if not isinstance(record, Mapping) or set(record) != {
            "path",
            "sha256",
            "size_bytes",
        }:
            raise RuntimeError("SmolLM2 checkpoint manifest file record malformed")
        name = str(record["path"])
        if name in declared_files:
            raise RuntimeError("SmolLM2 checkpoint manifest contains duplicate paths")
        declared_files[name] = (int(record["size_bytes"]), str(record["sha256"]))
    if declared_files != EXPECTED_CHECKPOINT_FILES:
        raise RuntimeError("SmolLM2 checkpoint manifest file inventory mismatch")
    actual_files = {
        path.relative_to(model_path).as_posix()
        for path in model_path.rglob("*")
        if path.is_file() and path.relative_to(model_path).parts[0] != ".cache"
    }
    if actual_files != set(EXPECTED_CHECKPOINT_FILES):
        raise RuntimeError(
            "SmolLM2 local checkpoint exact file set mismatch: "
            f"missing={sorted(set(EXPECTED_CHECKPOINT_FILES) - actual_files)}, "
            f"extra={sorted(actual_files - set(EXPECTED_CHECKPOINT_FILES))}"
        )
    for name, (expected_bytes, expected_sha) in EXPECTED_CHECKPOINT_FILES.items():
        path = model_path / name
        if path.stat().st_size != expected_bytes or canonicalized_sha256_file(path) != expected_sha:
            raise RuntimeError(f"SmolLM2 checkpoint file mismatch: {name}")

    config = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    if config != EXPECTED_MODEL_CONFIG:
        raise RuntimeError("SmolLM2 config.json differs from the exact frozen config")

    tensor_path = model_path / "model.safetensors"
    with tensor_path.open("rb") as handle:
        header_bytes = handle.read(8)
        if len(header_bytes) != 8:
            raise RuntimeError("truncated SmolLM2 safetensors length prefix")
        header_length = struct.unpack("<Q", header_bytes)[0]
        if header_length != EXPECTED_SAFETENSORS_HEADER_BYTES:
            raise RuntimeError("SmolLM2 safetensors header length mismatch")
        header = json.loads(handle.read(header_length))
    metadata = header.pop("__metadata__", None)
    if metadata != {"format": "pt"} or len(header) != EXPECTED_TENSOR_COUNT:
        raise RuntimeError("SmolLM2 safetensors metadata/tensor count mismatch")
    parameter_count = 0
    dtype_counts: Counter[str] = Counter()
    intervals = []
    for name, record in header.items():
        if set(record) != {"dtype", "shape", "data_offsets"}:
            raise RuntimeError(f"unexpected safetensors record fields for {name}")
        shape = record["shape"]
        offsets = record["data_offsets"]
        if (
            not isinstance(shape, list)
            or any(not isinstance(value, int) or value < 0 for value in shape)
            or not isinstance(offsets, list)
            or len(offsets) != 2
            or any(not isinstance(value, int) or value < 0 for value in offsets)
            or offsets[1] < offsets[0]
        ):
            raise RuntimeError(f"invalid safetensors shape/offsets for {name}")
        count = math.prod(shape)
        parameter_count += count
        dtype_counts[str(record["dtype"])] += count
        intervals.append((int(offsets[0]), int(offsets[1]), name))
    intervals.sort()
    cursor = 0
    for start, end, name in intervals:
        if start != cursor:
            raise RuntimeError(f"non-contiguous safetensors data before {name}")
        cursor = end
    expected_data_bytes = tensor_path.stat().st_size - 8 - header_length
    if cursor != expected_data_bytes:
        raise RuntimeError("safetensors data extent differs from file length")
    if (
        parameter_count != EXPECTED_PARAMETER_COUNT
        or dtype_counts != Counter({"BF16": EXPECTED_PARAMETER_COUNT})
        or cursor != 2 * EXPECTED_PARAMETER_COUNT
    ):
        raise RuntimeError("SmolLM2 safetensors parameter/dtype inventory mismatch")
    return {
        "model_manifest_sha256": canonicalized_sha256_file(model_manifest_path),
        "exact_file_count": len(actual_files),
        "config_sha256": EXPECTED_CHECKPOINT_FILES["config.json"][1],
        "safetensors_sha256": EXPECTED_CHECKPOINT_FILES["model.safetensors"][1],
        "safetensors_header_bytes": header_length,
        "tensor_count": len(header),
        "parameter_count": parameter_count,
        "dtype_parameter_counts": dict(dtype_counts),
    }


def validate_loaded_model(model: Any, torch_module: Any) -> dict[str, Any]:
    """Reject architecture, dtype, parameter, device, or RoPE drift."""

    config = model.config
    exact_config = {
        "hidden_size": 2048,
        "intermediate_size": 8192,
        "num_hidden_layers": 24,
        "num_attention_heads": 32,
        "num_key_value_heads": 32,
        "head_dim": 64,
        "max_position_embeddings": 8192,
        "vocab_size": 49152,
        "tie_word_embeddings": True,
        "use_cache": True,
    }
    if (
        type(model).__name__ != "LlamaForCausalLM"
        or type(config).__name__ != "LlamaConfig"
    ):
        raise RuntimeError("loaded SmolLM2 class/config class mismatch")
    for name, expected in exact_config.items():
        if getattr(config, name, None) != expected:
            raise RuntimeError(
                f"loaded SmolLM2 config mismatch for {name}: "
                f"expected {expected!r}, got {getattr(config, name, None)!r}"
            )
    rope = {"rope_theta": 130000, "rope_type": "default"}
    if (
        getattr(config, "rope_parameters", None) != rope
        or getattr(config, "rope_scaling", None) != rope
        or getattr(config, "_attn_implementation", None) != "eager"
    ):
        raise RuntimeError("loaded SmolLM2 RoPE/eager implementation mismatch")
    parameters = list(model.parameters())
    parameter_count = sum(parameter.numel() for parameter in parameters)
    if parameter_count != EXPECTED_PARAMETER_COUNT:
        raise RuntimeError("loaded SmolLM2 unique parameter count mismatch")
    if any(parameter.dtype != torch_module.bfloat16 for parameter in parameters):
        raise RuntimeError("loaded SmolLM2 contains a non-BF16 parameter")
    if any(
        parameter.device.type != "cuda" or parameter.device.index != 0
        for parameter in parameters
    ):
        raise RuntimeError("loaded SmolLM2 parameters are not exclusively on cuda:0")
    if model.get_input_embeddings().weight is not model.get_output_embeddings().weight:
        raise RuntimeError("loaded SmolLM2 input/output embeddings are not tied")
    return {
        "model_class": type(model).__name__,
        "config_class": type(config).__name__,
        "parameter_count": parameter_count,
        "parameter_dtype": "torch.bfloat16",
        "num_hidden_layers": config.num_hidden_layers,
        "num_attention_heads": config.num_attention_heads,
        "num_key_value_heads": config.num_key_value_heads,
        "head_dim": config.head_dim,
        "rope_parameters": rope,
        "attention_implementation": config._attn_implementation,
        "tied_embeddings": True,
    }


def frozen_case_plan(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    rng = random.Random(ORDER_SEED)
    plan = []
    for sample in manifest["samples"]:
        order = list(METHODS)
        rng.shuffle(order)
        plan.append(
            {
                "case_id": sample["case_id"],
                "global_index": int(sample["global_index"]),
                "repository": sample["identity"]["repo"],
                "method_order": order,
            }
        )
    if len(plan) != 30 or len({entry["case_id"] for entry in plan}) != 30:
        raise RuntimeError("frozen E4e execution plan must contain 30 unique cases")
    return plan


def shard_case_plan(
    plan: Sequence[Mapping[str, Any]], *, shard_index: int, num_shards: int
) -> list[dict[str, Any]]:
    if num_shards <= 0 or not 0 <= shard_index < num_shards:
        raise ValueError("invalid E4e shard index/count")
    return [
        dict(entry)
        for entry in plan
        if int(entry["global_index"]) % num_shards == shard_index
    ]


def _find_sample(manifest: Mapping[str, Any], case_id: str) -> Mapping[str, Any]:
    matches = [sample for sample in manifest["samples"] if sample["case_id"] == case_id]
    if len(matches) != 1:
        raise RuntimeError(f"E4e sample lookup is not unique for {case_id}")
    return matches[0]


def reconstruct_all_cases(
    *,
    manifest: Mapping[str, Any],
    tokenizer: Any,
    repository_roots: Mapping[str, Path],
) -> dict[str, dict[str, tuple[int, ...]]]:
    reconstructed = {}
    for spec in REPOSITORIES:
        repo = repository_roots[spec.stratum]
        observed = verify_repository(repo, spec)
        declared = next(
            item for item in manifest["repositories"] if item["stratum"] == spec.stratum
        )
        for field in (
            "official_remote",
            "pin",
            "resolved_pin",
            "allowed_root",
            "history_limit",
            "traversed_commits",
            "history_order_sha256",
            "license",
        ):
            if observed[field] != declared[field]:
                raise RuntimeError(
                    f"E4e repository evidence drift for {spec.stratum}.{field}"
                )
        for sample in manifest["samples"]:
            if sample["identity"]["repo"] != spec.stratum:
                continue
            reconstructed[sample["case_id"]] = reconstruct_selected_sample(
                tokenizer=tokenizer, repo=repo, spec=spec, sample=sample
            )
    if set(reconstructed) != {sample["case_id"] for sample in manifest["samples"]}:
        raise RuntimeError("E4e did not reconstruct every selected case")
    return reconstructed


def provenance_hashes(
    *, sample_manifest_path: Path, config_path: Path, model_manifest_path: Path
) -> dict[str, str]:
    validate_e0_evidence()
    paths = {
        "protocol": PROTOCOL_PATH,
        "sample_manifest": sample_manifest_path,
        "builder": PROJECT_ROOT / "scripts/prepare_e4e_code_diff.py",
        "runner": Path(__file__),
        "analyzer": PROJECT_ROOT / "experiments/e4e_analyze.py",
        "builder_tests": PROJECT_ROOT / "tests/test_e4e_manifest_builder.py",
        "runner_tests": PROJECT_ROOT / "tests/test_e4e_runner_helpers.py",
        "analyzer_tests": PROJECT_ROOT / "tests/test_e4e_analyze.py",
        "model_config": config_path,
        "model_manifest": model_manifest_path,
        "gpu_guard_script": PROJECT_ROOT / "scripts/run_with_gpu_guard.sh",
        "environment_python_torch": PROJECT_ROOT
        / "results/environment/remote/python_torch.txt",
        "environment_pip_freeze": PROJECT_ROOT
        / "results/environment/remote/pip_freeze.txt",
        "requirements_data": PROJECT_ROOT / "requirements/data.txt",
        "requirements_experiment": PROJECT_ROOT / "requirements/experiment.txt",
        "requirements_torch_cu130": PROJECT_ROOT / "requirements/torch-cu130.txt",
        "e4_runner_dependency": PROJECT_ROOT / "experiments/e4_wikitext_replay.py",
        "e1_dependency": PROJECT_ROOT / "experiments/e1_oracle_benchmark.py",
        "e0_correctness_runner": PROJECT_ROOT / "experiments/e0_correctness.py",
        "e0_smollm2_correctness_evidence": E0_EVIDENCE_PATH,
        "rope_helper": PROJECT_ROOT / "src/direct_kv/hf_rope.py",
        "cache_helper": PROJECT_ROOT / "src/direct_kv/hf_qwen.py",
        "rope_helper_tests": PROJECT_ROOT / "tests/test_hf_rope_utils.py",
        "cache_helper_tests": PROJECT_ROOT / "tests/test_hf_qwen_utils.py",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing E4e provenance files: " + ", ".join(missing))
    return {name: canonicalized_sha256_file(path) for name, path in paths.items()}


def build_prepared_run_payload(
    *,
    plan: Sequence[Mapping[str, Any]],
    provenance: Mapping[str, str],
    runtime: Mapping[str, Any],
    checkpoint: Mapping[str, Any],
    num_shards: int,
) -> dict[str, Any]:
    return {
        "schema_version": RUN_SCHEMA_VERSION,
        "status": "prepared_before_e4e_model_execution",
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "dtype": "torch.bfloat16",
        "attention_implementation": "eager",
        "runtime": dict(runtime),
        "checkpoint": dict(checkpoint),
        "determinism": {
            "cublas_workspace_config": EXPECTED_CUBLAS_WORKSPACE_CONFIG,
            "tf32": False,
            "float32_matmul_precision": "highest",
            "deterministic_algorithms": True,
        },
        "quality_only": True,
        "timing_reportable": False,
        "methods": list(METHODS),
        "method_semantics": {
            "pf": "clone target-prefix cache and parallel-forward all 512 copied tokens",
            "tx_b1": "position-map source KV for 511 tokens and forward copied boundary token",
        },
        "geometry": {"n": N_TOKENS, "l": L_TOKENS, "b": B_TOKENS},
        "order_seed": ORDER_SEED,
        "order_generation": "one Python random.Random stream over sample-manifest order",
        "num_shards": num_shards,
        "shard_assignment": "global_index modulo num_shards",
        "plan": [dict(entry) for entry in plan],
        "provenance_sha256": dict(provenance),
        "contains_source_code_text": False,
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
    }


def prepare_run_manifest(
    raw_root: Path, payload_without_fingerprint: Mapping[str, Any]
) -> tuple[dict[str, Any], Path]:
    fingerprint = canonical_sha256(payload_without_fingerprint)
    payload = {
        **payload_without_fingerprint,
        "run_fingerprint": fingerprint,
        "prepared_at": utc_now(),
    }
    path = raw_root / "manifest.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        comparable = dict(existing)
        comparable.pop("prepared_at", None)
        if comparable != {
            key: value for key, value in payload.items() if key != "prepared_at"
        }:
            raise RuntimeError(
                "existing E4e prepared run manifest differs from current contract"
            )
    else:
        atomic_create_json(path, payload)
    return json.loads(path.read_text(encoding="utf-8")), path


def load_prepared_run_manifest(
    raw_root: Path, expected_without_fingerprint: Mapping[str, Any]
) -> tuple[dict[str, Any], Path]:
    path = raw_root / "manifest.json"
    if not path.is_file():
        raise RuntimeError("run --prepare-only before any E4e GPU execution")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "prepared_before_e4e_model_execution":
        raise RuntimeError("E4e run manifest lacks pre-execution prepared status")
    expected_fingerprint = canonical_sha256(expected_without_fingerprint)
    if payload.get("run_fingerprint") != expected_fingerprint:
        raise RuntimeError("E4e run manifest fingerprint differs from current sources")
    comparable = dict(payload)
    comparable.pop("run_fingerprint", None)
    comparable.pop("prepared_at", None)
    if comparable != dict(expected_without_fingerprint):
        raise RuntimeError("E4e run manifest content differs from current contract")
    return payload, path


def shard_directory(raw_root: Path, *, shard_index: int, num_shards: int) -> Path:
    return raw_root / f"shard_{shard_index:03d}_of_{num_shards:03d}"


def case_artifact_path(
    raw_root: Path,
    plan_entry: Mapping[str, Any],
    *,
    shard_index: int,
    num_shards: int,
) -> Path:
    return (
        shard_directory(raw_root, shard_index=shard_index, num_shards=num_shards)
        / "cases"
        / f"{plan_entry['case_id']}.json"
    )


def validate_existing_case_identity(
    payload: Mapping[str, Any],
    *,
    plan_entry: Mapping[str, Any],
    sample: Mapping[str, Any],
    run_fingerprint: str,
    sample_manifest_sha256: str,
    shard_index: int,
    num_shards: int,
) -> None:
    expected = {
        "schema_version": CASE_SCHEMA_VERSION,
        "status": "complete",
        "case_id": plan_entry["case_id"],
        "global_index": plan_entry["global_index"],
        "repository": plan_entry["repository"],
        "method_order": plan_entry["method_order"],
        "run_fingerprint": run_fingerprint,
        "sample_manifest_sha256": sample_manifest_sha256,
        "protocol_sha256": PROTOCOL_SHA256,
        "shard": {"index": shard_index, "count": num_shards},
        "oracle_address": True,
        "quality_only": True,
        "timing_reportable": False,
        "contains_source_code_text": False,
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
        "token_hashes": sample["token_hashes"],
    }
    for name, value in expected.items():
        if payload.get(name) != value:
            raise RuntimeError(f"existing E4e case identity mismatch: {name}")
    if not isinstance(payload.get("continuation"), Mapping):
        raise RuntimeError("existing E4e case lacks continuation evidence")
    if "timing" in payload:
        raise RuntimeError("E4e case illegally contains timing evidence")


def load_and_validate_existing_case(
    path: Path, **kwargs: Any
) -> tuple[dict[str, Any], str]:
    before = canonicalized_sha256_file(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    after = canonicalized_sha256_file(path)
    if before != after:
        raise RuntimeError("existing E4e case changed while being validated")
    validate_existing_case_identity(payload, **kwargs)
    from e4e_analyze import flatten_case  # pylint: disable=import-outside-toplevel

    flatten_case(
        payload,
        sample=kwargs["sample"],
        entry=kwargs["plan_entry"],
        case_path=path,
        run_fingerprint=kwargs["run_fingerprint"],
        sample_sha256=kwargs["sample_manifest_sha256"],
    )
    return payload, before


def validate_shard_runtime_evidence(
    value: Any,
    *,
    prepared_runtime: Mapping[str, Any],
    expected_physical_gpu: int | None = None,
) -> Mapping[str, Any]:
    """Validate all deterministic, model, guard, and device evidence in a shard."""

    if not isinstance(value, Mapping):
        raise RuntimeError("E4e shard runtime evidence must be a mapping")
    expected_keys = {
        "python",
        "python_full_sha256",
        "torch",
        "cuda_build",
        "transformers",
        "tokenizers",
        "cublas_workspace_config",
        "deterministic_algorithms",
        "tf32",
        "float32_matmul_precision",
        "physical_gpu_index",
        "visible_gpu",
        "guard_preflight",
        "entry_nvidia_smi",
        "loaded_model",
    }
    if set(value) != expected_keys:
        raise RuntimeError("E4e shard runtime evidence has missing or extra fields")
    for name, expected in prepared_runtime.items():
        if value.get(name) != expected:
            raise RuntimeError(f"E4e shard runtime drift for {name}")
    if (
        value.get("cublas_workspace_config") != EXPECTED_CUBLAS_WORKSPACE_CONFIG
        or value.get("deterministic_algorithms") is not True
        or value.get("tf32") is not False
        or value.get("float32_matmul_precision") != "highest"
    ):
        raise RuntimeError("E4e shard deterministic controls differ")
    physical_gpu = value.get("physical_gpu_index")
    if (
        isinstance(physical_gpu, bool)
        or not isinstance(physical_gpu, int)
        or physical_gpu not in (0, 1)
        or (expected_physical_gpu is not None and physical_gpu != expected_physical_gpu)
    ):
        raise RuntimeError("E4e shard physical GPU evidence differs")
    visible_gpu = value.get("visible_gpu")
    if (
        not isinstance(visible_gpu, str)
        or not visible_gpu.startswith("NVIDIA RTX PRO 6000")
        or "\n" in visible_gpu
    ):
        raise RuntimeError("E4e visible GPU is not an RTX PRO 6000")
    for field in ("entry_nvidia_smi",):
        snapshot = value.get(field)
        if not isinstance(snapshot, Mapping) or set(snapshot) != {"rows_sha256"}:
            raise RuntimeError(f"E4e {field} snapshot schema differs")
        require_sha256(snapshot.get("rows_sha256"), name=f"runtime.{field}")

    guard = value.get("guard_preflight")
    if not isinstance(guard, Mapping) or set(guard) != {
        "path",
        "sha256",
        "recorded_at",
        "age_seconds_at_validation",
        "mtime_age_seconds_at_validation",
        "physical_gpu_index",
        "preexisting_compute_process_count",
    }:
        raise RuntimeError("E4e guard-preflight evidence schema differs")
    guard_path = guard.get("path")
    expected_guard_pattern = (
        rf"results/environment/remote/preflight/"
        rf"\d{{8}}T\d{{6}}Z_gpu{physical_gpu}\.txt"
    )
    if (
        not isinstance(guard_path, str)
        or re.fullmatch(expected_guard_pattern, guard_path) is None
    ):
        raise RuntimeError("E4e guard-preflight path is outside the frozen directory")
    require_sha256(guard.get("sha256"), name="runtime.guard_preflight.sha256")
    try:
        recorded = datetime.strptime(
            str(guard.get("recorded_at")), "%Y-%m-%dT%H:%M:%SZ"
        ).replace(tzinfo=timezone.utc)
        filename_time = datetime.strptime(
            Path(guard_path).name.split("_gpu", maxsplit=1)[0], "%Y%m%dT%H%M%SZ"
        ).replace(tzinfo=timezone.utc)
    except (ValueError, IndexError) as error:
        raise RuntimeError("E4e guard-preflight timestamp is malformed") from error
    if recorded != filename_time:
        raise RuntimeError("E4e guard-preflight filename/timestamp mismatch")
    for field in ("age_seconds_at_validation", "mtime_age_seconds_at_validation"):
        age = guard.get(field)
        if (
            isinstance(age, bool)
            or not isinstance(age, (int, float))
            or not math.isfinite(float(age))
            or not -5 <= float(age) <= PREFLIGHT_MAX_AGE_SECONDS
        ):
            raise RuntimeError(f"E4e guard-preflight {field} is invalid")
    if (
        guard.get("physical_gpu_index") != physical_gpu
        or guard.get("preexisting_compute_process_count") != 0
    ):
        raise RuntimeError("E4e guard-preflight device/process evidence differs")

    loaded = value.get("loaded_model")
    expected_loaded = {
        "model_class": "LlamaForCausalLM",
        "config_class": "LlamaConfig",
        "parameter_count": EXPECTED_PARAMETER_COUNT,
        "parameter_dtype": "torch.bfloat16",
        "num_hidden_layers": 24,
        "num_attention_heads": 32,
        "num_key_value_heads": 32,
        "head_dim": 64,
        "rope_parameters": {"rope_theta": 130000, "rope_type": "default"},
        "attention_implementation": "eager",
        "tied_embeddings": True,
    }
    if loaded != expected_loaded:
        raise RuntimeError("E4e loaded-model shard evidence differs")
    return value


def validate_complete_shard_resume(
    *,
    shard_path: Path,
    raw_root: Path,
    run_manifest: Mapping[str, Any],
    run_manifest_path: Path,
    sample_manifest: Mapping[str, Any],
    sample_manifest_sha256: str,
    shard_plan: Sequence[Mapping[str, Any]],
    shard_index: int,
    num_shards: int,
) -> dict[str, Any]:
    """Accept only an already complete, byte-consistent shard resume."""

    if not shard_path.is_file():
        existing_cases = list(
            shard_directory(
                raw_root, shard_index=shard_index, num_shards=num_shards
            ).glob("cases/*.json")
        )
        if existing_cases:
            raise RuntimeError(
                "incomplete E4e resume is unsupported: case files exist without "
                "a complete shard manifest; use a new empty output root"
            )
        raise FileNotFoundError(shard_path)
    state = json.loads(shard_path.read_text(encoding="utf-8"))
    if state.get("status") != "complete":
        raise RuntimeError(
            "incomplete/running/failed E4e resume is explicitly unsupported; "
            "use a new empty output root"
        )
    if set(state) != {
        "schema_version",
        "status",
        "run_fingerprint",
        "shard_index",
        "num_shards",
        "planned_case_ids",
        "run_manifest",
        "runtime",
        "completed_cases",
        "resume_skipped_cases",
        "failures",
        "started_at",
        "completed_at",
        "final_nvidia_smi",
    }:
        raise RuntimeError("complete E4e shard resume schema differs")
    expected_ids = [str(entry["case_id"]) for entry in shard_plan]
    if (
        state.get("schema_version") != SHARD_SCHEMA_VERSION
        or state.get("run_fingerprint") != run_manifest["run_fingerprint"]
        or state.get("shard_index") != shard_index
        or state.get("num_shards") != num_shards
        or state.get("planned_case_ids") != expected_ids
        or state.get("failures") != []
        or state.get("run_manifest")
        != {
            "path": run_manifest_path.relative_to(PROJECT_ROOT).as_posix(),
            "sha256": canonicalized_sha256_file(run_manifest_path),
        }
    ):
        raise RuntimeError("complete E4e shard resume metadata mismatch")
    if state.get("resume_skipped_cases") != []:
        raise RuntimeError("v1 E4e does not permit partial-case resume evidence")
    runtime = validate_shard_runtime_evidence(
        state.get("runtime"), prepared_runtime=run_manifest["runtime"]
    )
    guard = runtime["guard_preflight"]
    guard_path = PROJECT_ROOT / str(guard["path"])
    if not guard_path.is_file() or canonicalized_sha256_file(guard_path) != guard["sha256"]:
        raise RuntimeError("complete E4e resume guard artifact hash mismatch")
    for field in ("started_at", "completed_at"):
        try:
            datetime.fromisoformat(str(state.get(field)).replace("Z", "+00:00"))
        except ValueError as error:
            raise RuntimeError(f"complete E4e shard {field} is malformed") from error
    final_snapshot = state.get("final_nvidia_smi")
    if not isinstance(final_snapshot, Mapping) or set(final_snapshot) != {
        "rows_sha256"
    }:
        raise RuntimeError("complete E4e final nvidia-smi snapshot schema differs")
    require_sha256(
        final_snapshot.get("rows_sha256"), name="shard.final_nvidia_smi.rows_sha256"
    )
    completed_cases = state.get("completed_cases")
    if not isinstance(completed_cases, list) or any(
        not isinstance(item, Mapping) or set(item) != {"case_id", "path", "sha256"}
        for item in completed_cases
    ):
        raise RuntimeError("complete E4e resume case evidence schema differs")
    artifacts = list(completed_cases)
    if Counter(item.get("case_id") for item in artifacts) != Counter(expected_ids):
        raise RuntimeError("complete E4e shard resume does not cover its exact plan")
    by_id = {str(item["case_id"]): item for item in artifacts}
    expected_paths = set()
    for entry in shard_plan:
        sample = _find_sample(sample_manifest, str(entry["case_id"]))
        case_path = case_artifact_path(
            raw_root,
            entry,
            shard_index=shard_index,
            num_shards=num_shards,
        )
        expected_paths.add(case_path.resolve())
        _, case_sha = load_and_validate_existing_case(
            case_path,
            plan_entry=entry,
            sample=sample,
            run_fingerprint=str(run_manifest["run_fingerprint"]),
            sample_manifest_sha256=sample_manifest_sha256,
            shard_index=shard_index,
            num_shards=num_shards,
        )
        evidence = by_id[str(entry["case_id"])]
        if evidence != {
            "case_id": entry["case_id"],
            "path": case_path.relative_to(PROJECT_ROOT).as_posix(),
            "sha256": case_sha,
        }:
            raise RuntimeError(
                f"complete E4e resume evidence mismatch for {entry['case_id']}"
            )
    observed_paths = {
        path.resolve()
        for path in shard_directory(
            raw_root, shard_index=shard_index, num_shards=num_shards
        ).glob("cases/*.json")
    }
    if observed_paths != expected_paths:
        raise RuntimeError("complete E4e resume contains missing or extra case files")
    failure_directory = (
        shard_directory(raw_root, shard_index=shard_index, num_shards=num_shards)
        / "failures"
    )
    if failure_directory.exists() and any(failure_directory.iterdir()):
        raise RuntimeError("complete E4e resume contains failure artifacts")
    return state


def capture_nvidia_snapshot() -> dict[str, Any]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    return {"rows_sha256": hashlib.sha256(completed.stdout.encode()).hexdigest()}


def latest_guard_preflight(physical_gpu_index: int) -> dict[str, Any]:
    directory = PROJECT_ROOT / "results/environment/remote/preflight"
    candidates = sorted(directory.glob(f"*_gpu{physical_gpu_index}.txt"))
    if not candidates:
        raise RuntimeError(
            f"no GPU guard preflight found for physical GPU {physical_gpu_index}"
        )
    path = candidates[-1]
    now = datetime.now(timezone.utc)
    content = path.read_text(encoding="utf-8")
    lines = content.splitlines()
    if len(lines) < 4:
        raise RuntimeError("newest GPU guard preflight is truncated")
    try:
        recorded = datetime.strptime(lines[0], "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=timezone.utc
        )
        filename_time = datetime.strptime(
            path.name.split("_gpu", maxsplit=1)[0], "%Y%m%dT%H%M%SZ"
        ).replace(tzinfo=timezone.utc)
    except (ValueError, IndexError) as error:
        raise RuntimeError(
            "newest GPU guard preflight timestamp is malformed"
        ) from error
    age_seconds = (now - recorded).total_seconds()
    mtime_age_seconds = now.timestamp() - path.stat().st_mtime
    if (
        recorded != filename_time
        or age_seconds < -5
        or age_seconds > PREFLIGHT_MAX_AGE_SECONDS
        or mtime_age_seconds < -5
        or mtime_age_seconds > PREFLIGHT_MAX_AGE_SECONDS
    ):
        raise RuntimeError("newest GPU guard preflight is stale or future-dated")
    if lines[1] != f"selected_physical_gpu={physical_gpu_index}":
        raise RuntimeError("newest GPU guard selected the wrong physical GPU")
    if not lines[2].startswith("gpu_row=") or not lines[2].split("=", maxsplit=1)[
        1
    ].lstrip().startswith(f"{physical_gpu_index},"):
        raise RuntimeError("newest GPU guard row names the wrong physical GPU")
    if lines[3] != "preexisting_compute_process_count=0":
        raise RuntimeError("fresh GPU guard did not observe process count zero")
    evidence = {
        "path": path.relative_to(PROJECT_ROOT).as_posix(),
        "sha256": canonicalized_sha256_file(path),
        "recorded_at": lines[0],
        "age_seconds_at_validation": age_seconds,
        "mtime_age_seconds_at_validation": mtime_age_seconds,
        "physical_gpu_index": physical_gpu_index,
        "preexisting_compute_process_count": 0,
    }
    return evidence


def run_one_case(
    model: Any,
    reconstructed: Mapping[str, Sequence[int]],
    sample: Mapping[str, Any],
    plan_entry: Mapping[str, Any],
    *,
    run_fingerprint: str,
    sample_manifest_sha256: str,
    shard_index: int,
    num_shards: int,
    device: Any,
    logit_kwargs: Mapping[str, int],
) -> dict[str, Any]:
    import torch  # pylint: disable=import-outside-toplevel

    import e1_oracle_benchmark as e1  # pylint: disable=import-outside-toplevel
    import e4_wikitext_replay as e4  # pylint: disable=import-outside-toplevel
    from direct_kv.hf_qwen import cache_sequence_length  # pylint: disable=import-outside-toplevel

    prefix_ids = torch.tensor(
        [reconstructed["prefix"]], device=device, dtype=torch.long
    )
    span_ids = torch.tensor([reconstructed["A"]], device=device, dtype=torch.long)
    continuation_ids = torch.tensor(
        [reconstructed["B"]], device=device, dtype=torch.long
    )
    prefix_cache = e4.untimed_prefix_cache(model, prefix_ids, dict(logit_kwargs))
    source_layers = e1._extract_prefix_layers(prefix_cache)  # pylint: disable=protected-access
    method_quality: dict[str, dict[str, Any]] = {}
    source_start = int(sample["token_geometry"]["source_start"])
    for method in plan_entry["method_order"]:
        output = e4._replay_output(  # pylint: disable=protected-access
            method,
            model=model,
            prefix_cache=prefix_cache,
            source_layers=source_layers,
            source_start=source_start,
            n_value=N_TOKENS,
            span_ids=span_ids,
            logit_kwargs=dict(logit_kwargs),
            finish_phase=lambda _name: None,
        )
        if cache_sequence_length(output.past_key_values) != N_TOKENS + L_TOKENS:
            raise RuntimeError(f"{method} produced an unexpected replay cache length")
        teacher = model(
            input_ids=continuation_ids[:, :-1],
            past_key_values=e4.clone_dynamic_cache(output.past_key_values),
            use_cache=True,
        )
        if cache_sequence_length(teacher.past_key_values) != (
            N_TOKENS + L_TOKENS + B_TOKENS - 1
        ):
            raise RuntimeError(
                f"{method} produced an unexpected teacher-forced cache length"
            )
        logits = torch.cat((output.logits[:, -1:, :], teacher.logits), dim=1)
        if logits.shape[1] != B_TOKENS:
            raise RuntimeError(f"{method} did not yield 64 aligned predictions")
        greedy = e4.greedy_continuation_64(
            model, output, logit_kwargs=dict(logit_kwargs)
        )
        method_quality[method] = {"logits": logits, "greedy": greedy}
        del teacher, output

    continuation = e4.corpus_distribution_metrics(
        method_quality["pf"]["logits"],
        method_quality["tx_b1"]["logits"],
        continuation_ids,
    )
    corpus = [int(value) for value in continuation_ids[0].cpu().tolist()]
    continuation["horizon"] = B_TOKENS
    for method in METHODS:
        greedy = method_quality[method]["greedy"]
        continuation[method].update(
            {
                "greedy_sha256": e4.token_hash(greedy),
                "greedy_vs_corpus": e4.sequence_comparison(greedy, corpus),
            }
        )
    paired_greedy = e4.sequence_comparison(
        method_quality["tx_b1"]["greedy"], method_quality["pf"]["greedy"]
    )
    continuation["pf_vs_tx_b1"].update(
        {
            "greedy_exact_match": paired_greedy["exact_match"],
            "greedy_token_agreement": paired_greedy["token_agreement"],
            "greedy_token_agreement_rate": paired_greedy["token_agreement_rate"],
            "greedy_first_mismatch": paired_greedy["first_mismatch"],
        }
    )
    payload = {
        "schema_version": CASE_SCHEMA_VERSION,
        "status": "complete",
        "case_id": plan_entry["case_id"],
        "global_index": int(plan_entry["global_index"]),
        "repository": plan_entry["repository"],
        "method_order": list(plan_entry["method_order"]),
        "run_fingerprint": run_fingerprint,
        "sample_manifest_sha256": sample_manifest_sha256,
        "protocol_sha256": PROTOCOL_SHA256,
        "shard": {"index": shard_index, "count": num_shards},
        "oracle_address": True,
        "quality_only": True,
        "timing_reportable": False,
        "geometry": {
            "n": N_TOKENS,
            "l": L_TOKENS,
            "b": B_TOKENS,
            "source_start": source_start,
            "target_start": N_TOKENS,
        },
        "new_hunk_overlap": {
            "new_hunk_overlap_token_count": int(
                sample["token_geometry"]["new_hunk_overlap_token_count"]
            ),
            "new_hunk_overlap_tokens_in_first_b": int(
                sample["token_geometry"]["new_hunk_overlap_tokens_in_first_b"]
            ),
            "fraction_of_b": float(
                sample["token_geometry"]["new_hunk_overlap_tokens_in_first_b"] / B_TOKENS
            ),
        },
        "token_hashes": sample["token_hashes"],
        "continuation": continuation,
        "correctness_gates": {
            "all_repository_blob_and_token_hashes_reconstructed_before_model_load": True,
            "pf_replay_cache_length": N_TOKENS + L_TOKENS,
            "tx_replay_cache_length": N_TOKENS + L_TOKENS,
            "pf_teacher_cache_length": N_TOKENS + L_TOKENS + B_TOKENS - 1,
            "tx_teacher_cache_length": N_TOKENS + L_TOKENS + B_TOKENS - 1,
            "prediction_horizon": B_TOKENS,
            "alignment_first_logit_predicts_b0": True,
            "complete_method_paths_follow_frozen_order": True,
        },
        "contains_source_code_text": False,
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
        "completed_at": utc_now(),
    }
    del (
        method_quality,
        source_layers,
        prefix_cache,
        prefix_ids,
        span_ids,
        continuation_ids,
    )
    gc.collect()
    torch.cuda.empty_cache()
    return payload


def finalize_if_complete(
    raw_root: Path, run_manifest: Mapping[str, Any]
) -> dict[str, Any] | None:
    num_shards = int(run_manifest["num_shards"])
    run_path = raw_root / "manifest.json"
    for shard_index in range(num_shards):
        shard_path = (
            raw_root / "shards" / f"shard-{shard_index:03d}-of-{num_shards:03d}.json"
        )
        if not shard_path.is_file():
            return None
        shard = json.loads(shard_path.read_text(encoding="utf-8"))
        expected_ids = [
            entry["case_id"]
            for entry in run_manifest["plan"]
            if int(entry["global_index"]) % num_shards == shard_index
        ]
        if (
            shard.get("schema_version") != SHARD_SCHEMA_VERSION
            or shard.get("run_fingerprint") != run_manifest["run_fingerprint"]
            or shard.get("shard_index") != shard_index
            or shard.get("num_shards") != num_shards
            or shard.get("planned_case_ids") != expected_ids
            or shard.get("resume_skipped_cases") != []
            or shard.get("run_manifest")
            != {
                "path": run_path.relative_to(PROJECT_ROOT).as_posix(),
                "sha256": canonicalized_sha256_file(run_path),
            }
        ):
            raise RuntimeError("cannot finalize from an invalid E4e shard manifest")
        completed = shard.get("completed_cases")
        if shard.get("status") == "running":
            if (
                shard.get("failures") != []
                or not isinstance(completed, list)
                or any(
                    not isinstance(item, Mapping)
                    or set(item) != {"case_id", "path", "sha256"}
                    or item.get("case_id") not in expected_ids
                    for item in completed
                )
                or len({item["case_id"] for item in completed}) != len(completed)
            ):
                raise RuntimeError("cannot defer an invalid running E4e shard")
            for item in completed:
                case_path = PROJECT_ROOT / str(item["path"])
                if not case_path.is_file() or canonicalized_sha256_file(case_path) != item["sha256"]:
                    raise RuntimeError("cannot defer drifted running E4e evidence")
            return None
        if shard.get("status") != "complete" or shard.get("failures") != []:
            raise RuntimeError("cannot finalize from an invalid E4e shard status")
        if (
            not isinstance(completed, list)
            or Counter(
                item.get("case_id") for item in completed if isinstance(item, Mapping)
            )
            != Counter(expected_ids)
            or any(
                not isinstance(item, Mapping)
                or set(item) != {"case_id", "path", "sha256"}
                for item in completed
            )
        ):
            raise RuntimeError("cannot finalize incomplete E4e shard evidence")
        for item in completed:
            case_path = PROJECT_ROOT / str(item["path"])
            if not case_path.is_file() or canonicalized_sha256_file(case_path) != item["sha256"]:
                raise RuntimeError("cannot finalize drifted E4e case evidence")
    evidence = []
    for entry in run_manifest["plan"]:
        shard_index = int(entry["global_index"]) % num_shards
        path = case_artifact_path(
            raw_root,
            entry,
            shard_index=shard_index,
            num_shards=num_shards,
        )
        if not path.is_file():
            return None
        evidence.append(
            {
                "case_id": entry["case_id"],
                "path": path.relative_to(PROJECT_ROOT).as_posix(),
                "sha256": canonicalized_sha256_file(path),
            }
        )
    completion = {
        "schema_version": COMPLETION_SCHEMA_VERSION,
        "status": "complete",
        "run_fingerprint": run_manifest["run_fingerprint"],
        "case_count": 30,
        "case_artifacts": evidence,
        "contains_source_code_text": False,
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
        "completed_at": utc_now(),
    }
    path = raw_root / "completion.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        old = dict(existing)
        old.pop("completed_at", None)
        new = dict(completion)
        new.pop("completed_at", None)
        if old != new:
            raise RuntimeError("existing E4e completion evidence differs")
    else:
        try:
            atomic_create_json(path, completion)
        except FileExistsError:  # the other complete shard won the publication race
            existing = json.loads(path.read_text(encoding="utf-8"))
            old = dict(existing)
            old.pop("completed_at", None)
            new = dict(completion)
            new.pop("completed_at", None)
            if old != new:
                raise RuntimeError("racing E4e completion evidence differs")
    return completion


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=Path("configs/models/smollm2-1.7b-base.yaml")
    )
    parser.add_argument(
        "--model-root", type=Path, default=Path("artifacts/models/smollm2-1.7b-base")
    )
    parser.add_argument(
        "--model-manifest",
        type=Path,
        default=Path("results/environment/remote/model_manifest_smollm2_1.7b.json"),
    )
    parser.add_argument("--sample-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--flask-root", type=Path, required=True)
    parser.add_argument("--requests-root", type=Path, required=True)
    parser.add_argument("--httpx-root", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--num-shards", type=int, default=EXPECTED_NUM_SHARDS)
    parser.add_argument("--physical-gpu-index", type=int, choices=(0, 1))
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for field in (
        "config",
        "model_root",
        "model_manifest",
        "sample_manifest",
        "raw_root",
        "flask_root",
        "requests_root",
        "httpx_root",
    ):
        setattr(args, field, resolve_project_path(getattr(args, field)))
    if args.num_shards != EXPECTED_NUM_SHARDS:
        raise RuntimeError("reportable E4e requires exactly two shards")
    exact_paths = {
        "config": PROJECT_ROOT / "configs/models/smollm2-1.7b-base.yaml",
        "model_root": PROJECT_ROOT / "artifacts/models/smollm2-1.7b-base",
        "model_manifest": PROJECT_ROOT
        / "results/environment/remote/model_manifest_smollm2_1.7b.json",
        "sample_manifest": PROJECT_ROOT / DEFAULT_MANIFEST,
        "raw_root": PROJECT_ROOT / DEFAULT_RAW_ROOT,
    }
    for field, expected in exact_paths.items():
        if getattr(args, field) != expected.resolve():
            raise RuntimeError(f"E4e {field} must use the frozen repository path")
    if not args.prepare_only:
        if args.physical_gpu_index is None:
            raise RuntimeError("execution requires --physical-gpu-index")
        if os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.physical_gpu_index):
            raise RuntimeError(
                "run E4e through GPU guard with the declared physical GPU"
            )
        if (
            os.environ.get("CUBLAS_WORKSPACE_CONFIG")
            != EXPECTED_CUBLAS_WORKSPACE_CONFIG
        ):
            raise RuntimeError(
                "E4e requires CUBLAS_WORKSPACE_CONFIG="
                f"{EXPECTED_CUBLAS_WORKSPACE_CONFIG} before importing PyTorch"
            )
    if canonicalized_sha256_file(PROTOCOL_PATH) != PROTOCOL_SHA256:
        raise RuntimeError("E4e frozen protocol hash mismatch")
    runtime_evidence = pinned_runtime_evidence()
    manifest, manifest_sha256 = load_sample_manifest(args.sample_manifest)
    model_path = args.model_root / MODEL_REVISION
    checkpoint_evidence = verify_strict_checkpoint(model_path, args.model_manifest)
    verify_tokenizer_files(model_path, manifest)
    from transformers import AutoTokenizer  # pylint: disable=import-outside-toplevel

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer_evidence(tokenizer, model_path) != manifest["tokenizer"]:
        raise RuntimeError("loaded E4e tokenizer differs from frozen manifest")
    repository_roots = {
        "flask": args.flask_root,
        "requests": args.requests_root,
        "httpx": args.httpx_root,
    }
    plan = frozen_case_plan(manifest)
    provenance = provenance_hashes(
        sample_manifest_path=args.sample_manifest,
        config_path=args.config,
        model_manifest_path=args.model_manifest,
    )
    if provenance["sample_manifest"] != manifest_sha256:
        raise RuntimeError("E4e sample manifest changed during reconstruction")
    expected_run = build_prepared_run_payload(
        plan=plan,
        provenance=provenance,
        runtime=runtime_evidence,
        checkpoint=checkpoint_evidence,
        num_shards=args.num_shards,
    )
    if args.prepare_only:
        rebuilt_manifest = build_manifest(
            tokenizer=tokenizer,
            model_path=model_path,
            repository_roots=repository_roots,
            builder_sha256=canonicalized_sha256_file(
                PROJECT_ROOT / "scripts/prepare_e4e_code_diff.py"
            ),
        )
        if json_bytes(rebuilt_manifest) != args.sample_manifest.read_bytes():
            raise RuntimeError(
                "complete E4e candidate-pool reconstruction is not byte-identical "
                "to the frozen sample manifest"
            )
        prepared, path = prepare_run_manifest(args.raw_root, expected_run)
        print(
            json.dumps(
                {
                    "status": prepared["status"],
                    "run_fingerprint": prepared["run_fingerprint"],
                    "manifest": path.relative_to(PROJECT_ROOT).as_posix(),
                    "model_forward_executed": False,
                },
                sort_keys=True,
            )
        )
        return
    if args.shard_index is None or args.physical_gpu_index is None:
        raise RuntimeError("execution requires --shard-index and --physical-gpu-index")
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("invalid E4e shard index")
    prepared, run_path = load_prepared_run_manifest(args.raw_root, expected_run)
    shard_plan = shard_case_plan(
        plan, shard_index=args.shard_index, num_shards=args.num_shards
    )
    shard_path = (
        args.raw_root
        / "shards"
        / f"shard-{args.shard_index:03d}-of-{args.num_shards:03d}.json"
    )
    existing_case_paths = list(
        shard_directory(
            args.raw_root,
            shard_index=args.shard_index,
            num_shards=args.num_shards,
        ).glob("cases/*.json")
    )
    if shard_path.exists() or existing_case_paths:
        if not args.resume:
            raise RuntimeError("E4e output shard already exists and resume is disabled")
        validate_complete_shard_resume(
            shard_path=shard_path,
            raw_root=args.raw_root,
            run_manifest=prepared,
            run_manifest_path=run_path,
            sample_manifest=manifest,
            sample_manifest_sha256=manifest_sha256,
            shard_plan=shard_plan,
            shard_index=args.shard_index,
            num_shards=args.num_shards,
        )
        finalize_if_complete(args.raw_root, prepared)
        print(
            json.dumps(
                {
                    "status": "already_complete",
                    "shard": args.shard_index,
                    "shard_manifest_sha256": canonicalized_sha256_file(shard_path),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return
    reconstructed = reconstruct_all_cases(
        manifest=manifest, tokenizer=tokenizer, repository_roots=repository_roots
    )
    import torch  # pylint: disable=import-outside-toplevel
    import transformers  # pylint: disable=import-outside-toplevel
    import yaml  # pylint: disable=import-outside-toplevel
    from transformers import AutoModelForCausalLM  # pylint: disable=import-outside-toplevel

    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
    import e1_oracle_benchmark as e1  # pylint: disable=import-outside-toplevel
    from direct_kv.hf_rope import rotary_family  # pylint: disable=import-outside-toplevel

    if (
        tuple(sys.version_info[:3]) != EXPECTED_PYTHON
        or torch.__version__ != EXPECTED_TORCH_VERSION
        or torch.version.cuda != EXPECTED_CUDA_BUILD
        or transformers.__version__ != EXPECTED_TRANSFORMERS_VERSION
    ):
        raise RuntimeError("E4e execution runtime differs from the pinned environment")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if (
        config.get("model_revision") != MODEL_REVISION
        or config.get("torch_dtype") != "bfloat16"
        or config.get("attention_implementation") != "eager"
    ):
        raise RuntimeError("E4e model config differs from frozen BF16 eager contract")
    guard = latest_guard_preflight(args.physical_gpu_index)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    if (
        not torch.are_deterministic_algorithms_enabled()
        or torch.backends.cuda.matmul.allow_tf32
        or torch.get_float32_matmul_precision() != "highest"
    ):
        raise RuntimeError("E4e deterministic PyTorch controls did not take effect")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("GPU guard must expose exactly one CUDA device")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.manual_seed(ORDER_SEED + args.shard_index)
    torch.cuda.manual_seed_all(ORDER_SEED + args.shard_index)
    entry_snapshot = capture_nvidia_snapshot()
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="eager",
        )
        .to(device)
        .eval()
    )
    if (
        rotary_family(model) != "llama"
        or str(model.config._attn_implementation) != "eager"
    ):
        raise RuntimeError("loaded E4e model differs from frozen RoPE/eager contract")
    loaded_model_evidence = validate_loaded_model(model, torch)
    _, logit_kwargs = e1._last_logit_kwarg(model)  # pylint: disable=protected-access
    state = {
        "schema_version": SHARD_SCHEMA_VERSION,
        "status": "running",
        "run_fingerprint": prepared["run_fingerprint"],
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "planned_case_ids": [entry["case_id"] for entry in shard_plan],
        "run_manifest": {
            "path": run_path.relative_to(PROJECT_ROOT).as_posix(),
            "sha256": canonicalized_sha256_file(run_path),
        },
        "runtime": {
            **runtime_evidence,
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "tf32": torch.backends.cuda.matmul.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "physical_gpu_index": args.physical_gpu_index,
            "visible_gpu": torch.cuda.get_device_name(device),
            "guard_preflight": guard,
            "entry_nvidia_smi": entry_snapshot,
            "loaded_model": loaded_model_evidence,
        },
        "completed_cases": [],
        "resume_skipped_cases": [],
        "failures": [],
        "started_at": utc_now(),
    }
    atomic_replace_json(shard_path, state)
    failures = []
    with torch.inference_mode():
        for entry in shard_plan:
            sample = _find_sample(manifest, entry["case_id"])
            case_path = case_artifact_path(
                args.raw_root,
                entry,
                shard_index=args.shard_index,
                num_shards=args.num_shards,
            )
            if case_path.exists():
                raise RuntimeError(
                    "incomplete E4e resume is unsupported; a case appeared after "
                    "the fresh-shard preflight"
                )
            try:
                payload = run_one_case(
                    model,
                    reconstructed[entry["case_id"]],
                    sample,
                    entry,
                    run_fingerprint=prepared["run_fingerprint"],
                    sample_manifest_sha256=manifest_sha256,
                    shard_index=args.shard_index,
                    num_shards=args.num_shards,
                    device=device,
                    logit_kwargs=logit_kwargs,
                )
                atomic_create_json(case_path, payload)
                evidence = {
                    "case_id": entry["case_id"],
                    "path": case_path.relative_to(PROJECT_ROOT).as_posix(),
                    "sha256": canonicalized_sha256_file(case_path),
                }
                state["completed_cases"].append(evidence)
                atomic_replace_json(shard_path, state)
                print(
                    json.dumps(
                        {
                            "action": "complete",
                            "case_id": entry["case_id"],
                            "artifact_sha256": evidence["sha256"],
                        }
                    ),
                    flush=True,
                )
            except Exception as error:  # pragma: no cover - remote failure evidence
                failure = sanitized_failure_payload(
                    error,
                    case_id=str(entry["case_id"]),
                    run_fingerprint=str(prepared["run_fingerprint"]),
                )
                failure_path = (
                    shard_directory(
                        args.raw_root,
                        shard_index=args.shard_index,
                        num_shards=args.num_shards,
                    )
                    / "failures"
                    / f"{entry['case_id']}.{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}.json"
                )
                atomic_create_json(failure_path, failure)
                evidence = {
                    "case_id": entry["case_id"],
                    "path": failure_path.relative_to(PROJECT_ROOT).as_posix(),
                    "sha256": canonicalized_sha256_file(failure_path),
                }
                failures.append(evidence)
                state["failures"].append(evidence)
                atomic_replace_json(shard_path, state)
    state["status"] = "failed" if failures else "complete"
    state["completed_at"] = utc_now()
    state["final_nvidia_smi"] = capture_nvidia_snapshot()
    atomic_replace_json(shard_path, state)
    if not failures:
        finalize_if_complete(args.raw_root, prepared)
    print(
        json.dumps(
            {
                "status": state["status"],
                "shard": args.shard_index,
                "completed": len(state["completed_cases"]),
                "resumed": len(state["resume_skipped_cases"]),
                "failures": len(failures),
            }
        ),
        flush=True,
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as error:  # pragma: no cover - CLI privacy boundary
        sanitized = sanitized_failure_payload(
            error,
            case_id=None,
            run_fingerprint=None,
        )
        print(json.dumps(sanitized, sort_keys=True), file=sys.stderr, flush=True)
        raise SystemExit(1) from None
