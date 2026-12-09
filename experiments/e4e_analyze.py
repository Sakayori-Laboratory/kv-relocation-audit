#!/usr/bin/env python3
"""Strict CPU-only analyzer for the frozen E4e code-diff replay audit."""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import csv
import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = PROJECT_ROOT / "experiments/E4E_PROTOCOL.md"
PROTOCOL_VERSION = "e4e-code-diff-replay-v1"
PROTOCOL_SHA256 = "097d871b728d1c47148284f68976377452d57ae93604423da4227ca4d167f8f7"
SAMPLE_SCHEMA_VERSION = "e4e-code-diff-samples-v1"
RUN_SCHEMA_VERSION = "e4e-code-diff-replay-run-v1"
CASE_SCHEMA_VERSION = "e4e-code-diff-replay-case-v1"
SHARD_SCHEMA_VERSION = "e4e-code-diff-replay-shard-v1"
COMPLETION_SCHEMA_VERSION = "e4e-code-diff-replay-completion-v1"
ANALYSIS_SCHEMA_VERSION = "e4e-code-diff-replay-analysis-v1"
MODEL_ID = "HuggingFaceTB/SmolLM2-1.7B"
MODEL_REVISION = "effd688a12921b4cc83e3312b6feb579f70f9c71"
REPOSITORIES = ("flask", "requests", "httpx")
EXPECTED_ELIGIBLE_POOL_COUNTS = {"flask": 23, "requests": 18, "httpx": 88}
EXPECTED_SELECTED_IDENTITY_SHA256 = (
    "0e1684df882fe9abc544d66f34f19ec743306410cf18165b4e9b915ca15c126c"
)
METHODS = ("pf", "tx_b1")
N_TOKENS = 2048
L_TOKENS = 512
B_TOKENS = 64
ORDER_SEED = 20260722
BOOTSTRAP_SEED = 20260722
BOOTSTRAP_RESAMPLES = 10_000
CONFIDENCE = 0.95
EXPECTED_RUNTIME = {
    "python": [3, 12, 3],
    "torch": "2.12.1+cu130",
    "cuda_build": "13.0",
    "transformers": "5.14.1",
    "tokenizers": "0.22.2",
}
EXPECTED_CUBLAS_WORKSPACE_CONFIG = ":4096:8"
EXPECTED_PARAMETER_COUNT = 1_711_376_384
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
EXPECTED_CHECKPOINT = {
    "model_manifest_sha256": (
        "490003f2f98ef7a0eac0847dd9cdf3e0108cc49089dc263522453f8e1250e5a2"
    ),
    "exact_file_count": 10,
    "config_sha256": (
        "33397f6af8090f7290f27ce6fb1cd23a95fd0915a5c648dfd10b6002aaf7fc48"
    ),
    "safetensors_sha256": (
        "1193528982f4ac0c0b707ce36fd7dc03a0ef6f3e1a432deb886dce2e90c300c0"
    ),
    "safetensors_header_bytes": 25_176,
    "tensor_count": 218,
    "parameter_count": EXPECTED_PARAMETER_COUNT,
    "dtype_parameter_counts": {"BF16": EXPECTED_PARAMETER_COUNT},
}
PROHIBITED_FIELDS = {
    "source_code",
    "source_code_text",
    "decoded_text",
    "decoded_prompt",
    "token_ids",
    "gold_token_ids",
    "top1_token_ids",
    "greedy_token_ids",
    "commit_message",
    "author_name",
    "author_email",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
    ).hexdigest()


def repository_relative_or_input(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def atomic_write_json(path: Path, payload: Any) -> None:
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


def atomic_write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({str(key) for row in rows for key in row})
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_name = handle.name
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
        temporary_name = None
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)


def _require_mapping(value: Any, *, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise RuntimeError(f"{name} must be a mapping")
    return value


def _require_exact_keys(
    value: Mapping[str, Any], allowed: set[str], *, name: str
) -> None:
    observed = set(value)
    if observed != allowed:
        raise RuntimeError(
            f"{name} keys differ: missing={sorted(allowed - observed)}, "
            f"extra={sorted(observed - allowed)}"
        )


def _require_sha(value: Any, *, name: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise RuntimeError(f"{name} must be a lowercase SHA-256 hex digest")
    return value


def _require_timestamp(value: Any, *, name: str) -> datetime:
    if not isinstance(value, str):
        raise RuntimeError(f"{name} must be an ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise RuntimeError(f"{name} must be an ISO-8601 timestamp") from error
    if parsed.tzinfo is None:
        raise RuntimeError(f"{name} must include a timezone")
    return parsed.astimezone(timezone.utc)


def _validate_runtime_contract(value: Any, *, name: str) -> Mapping[str, Any]:
    runtime = _require_mapping(value, name=name)
    _require_exact_keys(
        runtime,
        {*EXPECTED_RUNTIME, "python_full_sha256"},
        name=name,
    )
    for field, expected in EXPECTED_RUNTIME.items():
        if runtime.get(field) != expected:
            raise RuntimeError(f"{name}.{field} differs from frozen runtime")
    _require_sha(runtime.get("python_full_sha256"), name=f"{name}.python_full_sha256")
    return runtime


def _validate_checkpoint(value: Any, *, name: str) -> Mapping[str, Any]:
    checkpoint = _require_mapping(value, name=name)
    if dict(checkpoint) != EXPECTED_CHECKPOINT:
        raise RuntimeError(f"{name} differs from exact frozen checkpoint evidence")
    return checkpoint


def _validate_loaded_model(value: Any, *, name: str) -> Mapping[str, Any]:
    expected = {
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
    loaded = _require_mapping(value, name=name)
    if dict(loaded) != expected:
        raise RuntimeError(f"{name} differs from frozen loaded-model evidence")
    return loaded


def _float(
    value: Any, *, name: str, minimum: float | None = None, maximum: float | None = None
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise RuntimeError(f"{name} must be finite")
    if minimum is not None and result < minimum:
        raise RuntimeError(f"{name} is below {minimum}")
    if maximum is not None and result > maximum:
        raise RuntimeError(f"{name} exceeds {maximum}")
    return result


def _vector(
    value: Any,
    *,
    name: str,
    boolean: bool = False,
    minimum: float | None = None,
    maximum: float | None = None,
) -> list[Any]:
    if not isinstance(value, list) or len(value) != B_TOKENS:
        raise RuntimeError(f"{name} must have exactly {B_TOKENS} entries")
    if boolean:
        if any(not isinstance(item, bool) for item in value):
            raise RuntimeError(f"{name} must be boolean")
        return list(value)
    return [
        _float(item, name=f"{name}[{index}]", minimum=minimum, maximum=maximum)
        for index, item in enumerate(value)
    ]


def _reject_private_fields(value: Any, *, path: str = "root") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            if key in PROHIBITED_FIELDS:
                # Required public privacy flags are permitted only when false.
                if key in {"source_code_text", "decoded_text"} and child is False:
                    continue
                raise RuntimeError(f"prohibited field {path}.{key}")
            _reject_private_fields(child, path=f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _reject_private_fields(child, path=f"{path}[{index}]")


def load_sample_manifest(
    path: Path,
) -> tuple[dict[str, Any], dict[str, Mapping[str, Any]], str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    _reject_private_fields(payload)
    _require_exact_keys(
        payload,
        {
            "schema_version",
            "status",
            "protocol",
            "builder",
            "model",
            "tokenizer",
            "geometry",
            "repositories",
            "filter_count_log",
            "selection",
            "samples",
            "assertions",
            "privacy",
            "canonical_payload_sha256_without_this_field",
        },
        name="sample_manifest",
    )
    if (
        payload.get("schema_version") != SAMPLE_SCHEMA_VERSION
        or payload.get("status") != "frozen_before_e4e_model_forward"
    ):
        raise RuntimeError("invalid E4e sample manifest schema/status")
    without = dict(payload)
    claimed = without.pop("canonical_payload_sha256_without_this_field", None)
    if canonical_sha256(without) != claimed:
        raise RuntimeError("E4e sample manifest canonical hash mismatch")
    if payload.get("protocol") != {
        "path": "experiments/E4E_PROTOCOL.md",
        "version": PROTOCOL_VERSION,
        "sha256": PROTOCOL_SHA256,
    }:
        raise RuntimeError("E4e sample manifest protocol mismatch")
    builder = payload.get("builder")
    if not isinstance(builder, Mapping) or set(builder) != {
        "path",
        "sha256",
        "python",
        "runtime",
        "model_forward_executed",
    }:
        raise RuntimeError("E4e sample manifest builder mismatch")
    builder_runtime = _validate_runtime_contract(
        builder.get("runtime"), name="sample_manifest.builder.runtime"
    )
    builder_python = builder.get("python")
    if (
        builder.get("path") != "scripts/prepare_e4e_code_diff.py"
        or builder.get("sha256")
        != canonicalized_sha256_file(PROJECT_ROOT / "scripts/prepare_e4e_code_diff.py")
        or builder.get("model_forward_executed") is not False
        or not isinstance(builder_python, str)
        or hashlib.sha256(builder_python.encode("utf-8")).hexdigest()
        != builder_runtime["python_full_sha256"]
    ):
        raise RuntimeError("E4e sample manifest builder binding mismatch")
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
    if payload.get("geometry") != {
        "n": N_TOKENS,
        "l": L_TOKENS,
        "b": B_TOKENS,
        "maximum_model_input_position_id": 2622,
        "maximum_predicted_position_id": 2623,
    }:
        raise RuntimeError("E4e sample manifest geometry differs")
    samples = payload.get("samples")
    if not isinstance(samples, list) or len(samples) != 30:
        raise RuntimeError("E4e sample manifest must contain 30 cases")
    by_case = {}
    for index, sample in enumerate(samples):
        case_id = sample.get("case_id")
        if not isinstance(case_id, str) or case_id in by_case:
            raise RuntimeError("invalid or duplicate E4e case id")
        if sample.get("global_index") != index:
            raise RuntimeError("E4e sample indices differ from 0..29")
        repo = sample.get("identity", {}).get("repo")
        if repo not in REPOSITORIES:
            raise RuntimeError("unknown E4e repository stratum")
        geometry = sample.get("token_geometry")
        if not isinstance(geometry, Mapping) or any(
            geometry.get(name) != expected
            for name, expected in (
                ("n", N_TOKENS),
                ("l", L_TOKENS),
                ("b", B_TOKENS),
                ("target_start", N_TOKENS),
                ("maximum_model_input_position_id", 2622),
                ("maximum_predicted_position_id", 2623),
            )
        ):
            raise RuntimeError(f"{case_id} geometry differs from frozen E4e cell")
        for name in (
            "A",
            "B",
            "prefix",
            "old_window",
            "source_header",
            "target_header",
        ):
            _require_sha(
                sample.get("token_hashes", {}).get(name), name=f"{case_id}.{name}"
            )
        by_case[case_id] = sample
    if Counter(sample["identity"]["repo"] for sample in samples) != Counter(
        {repo: 10 for repo in REPOSITORIES}
    ):
        raise RuntimeError("E4e manifest is not 10/10/10 by repository")
    if (
        len({sample["token_hashes"]["A"] for sample in samples}) != 30
        or len({sample["token_hashes"]["B"] for sample in samples}) != 30
    ):
        raise RuntimeError("E4e manifest violates global A/B uniqueness")
    return payload, by_case, canonicalized_sha256_file(path)


def expected_plan(samples: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    import random

    rng = random.Random(ORDER_SEED)
    plan = []
    for sample in samples:
        methods = list(METHODS)
        rng.shuffle(methods)
        plan.append(
            {
                "case_id": sample["case_id"],
                "global_index": sample["global_index"],
                "repository": sample["identity"]["repo"],
                "method_order": methods,
            }
        )
    return plan


def expected_provenance(
    sample_manifest_path: Path,
    *,
    config_path: Path = PROJECT_ROOT / "configs/models/smollm2-1.7b-base.yaml",
    model_manifest_path: Path = PROJECT_ROOT
    / "results/environment/remote/model_manifest_smollm2_1.7b.json",
) -> dict[str, str]:
    validate_e0_evidence()
    paths = {
        "protocol": PROTOCOL_PATH,
        "sample_manifest": sample_manifest_path,
        "builder": PROJECT_ROOT / "scripts/prepare_e4e_code_diff.py",
        "runner": PROJECT_ROOT / "experiments/e4e_code_diff_replay.py",
        "analyzer": Path(__file__),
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


def validate_run_manifest(
    path: Path,
    *,
    sample_manifest: Mapping[str, Any],
    sample_manifest_path: Path,
    sample_sha256: str,
) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    _reject_private_fields(payload)
    _require_exact_keys(
        payload,
        {
            "schema_version",
            "status",
            "model_id",
            "model_revision",
            "dtype",
            "attention_implementation",
            "runtime",
            "checkpoint",
            "determinism",
            "quality_only",
            "timing_reportable",
            "methods",
            "method_semantics",
            "geometry",
            "order_seed",
            "order_generation",
            "num_shards",
            "shard_assignment",
            "plan",
            "provenance_sha256",
            "contains_source_code_text",
            "contains_decoded_text",
            "contains_token_id_arrays",
            "run_fingerprint",
            "prepared_at",
        },
        name="run_manifest",
    )
    if (
        payload.get("schema_version") != RUN_SCHEMA_VERSION
        or payload.get("status") != "prepared_before_e4e_model_execution"
    ):
        raise RuntimeError("invalid E4e run-manifest schema/status")
    if (
        payload.get("model_id") != MODEL_ID
        or payload.get("model_revision") != MODEL_REVISION
        or payload.get("dtype") != "torch.bfloat16"
        or payload.get("attention_implementation") != "eager"
    ):
        raise RuntimeError("E4e run manifest names the wrong model")
    _validate_runtime_contract(payload.get("runtime"), name="run_manifest.runtime")
    _validate_checkpoint(payload.get("checkpoint"), name="run_manifest.checkpoint")
    if payload.get("determinism") != {
        "cublas_workspace_config": EXPECTED_CUBLAS_WORKSPACE_CONFIG,
        "tf32": False,
        "float32_matmul_precision": "highest",
        "deterministic_algorithms": True,
    }:
        raise RuntimeError("E4e run manifest deterministic contract differs")
    if (
        payload.get("quality_only") is not True
        or payload.get("timing_reportable") is not False
    ):
        raise RuntimeError("E4e run manifest must be quality-only")
    if payload.get("geometry") != {"n": N_TOKENS, "l": L_TOKENS, "b": B_TOKENS}:
        raise RuntimeError("E4e run manifest geometry differs")
    if (
        payload.get("methods") != list(METHODS)
        or payload.get("method_semantics")
        != {
            "pf": "clone target-prefix cache and parallel-forward all 512 copied tokens",
            "tx_b1": "position-map source KV for 511 tokens and forward copied boundary token",
        }
        or payload.get("order_seed") != ORDER_SEED
        or payload.get("order_generation")
        != "one Python random.Random stream over sample-manifest order"
        or payload.get("num_shards") != 2
        or payload.get("shard_assignment") != "global_index modulo num_shards"
    ):
        raise RuntimeError("E4e run manifest order/shard contract differs")
    if any(
        payload.get(name) is not expected
        for name, expected in (
            ("quality_only", True),
            ("timing_reportable", False),
            ("contains_source_code_text", False),
            ("contains_decoded_text", False),
            ("contains_token_id_arrays", False),
        )
    ):
        raise RuntimeError("E4e run manifest scope/privacy flags differ")
    if payload.get("plan") != expected_plan(sample_manifest["samples"]):
        raise RuntimeError("E4e run plan differs from frozen order")
    provenance = _require_mapping(payload.get("provenance_sha256"), name="provenance")
    observed_provenance = expected_provenance(sample_manifest_path)
    if observed_provenance["sample_manifest"] != sample_sha256:
        raise RuntimeError("E4e sample manifest changed during provenance validation")
    if dict(provenance) != observed_provenance:
        raise RuntimeError("E4e run manifest provenance mismatch")
    comparable = dict(payload)
    fingerprint = comparable.pop("run_fingerprint", None)
    comparable.pop("prepared_at", None)
    if canonical_sha256(comparable) != fingerprint:
        raise RuntimeError("E4e run fingerprint mismatch")
    _require_timestamp(payload.get("prepared_at"), name="run_manifest.prepared_at")
    return payload


def _greedy(value: Any, *, name: str) -> dict[str, Any]:
    payload = _require_mapping(value, name=name)
    _require_exact_keys(
        payload,
        {"exact_match", "token_agreement", "token_agreement_rate", "first_mismatch"},
        name=name,
    )
    agreements = _vector(
        payload.get("token_agreement"), name=f"{name}.token_agreement", boolean=True
    )
    exact = payload.get("exact_match")
    if not isinstance(exact, bool) or exact != all(agreements):
        raise RuntimeError(f"{name}.exact_match inconsistent")
    rate = _float(
        payload.get("token_agreement_rate"),
        name=f"{name}.rate",
        minimum=0.0,
        maximum=1.0,
    )
    if not math.isclose(rate, sum(agreements) / B_TOKENS, abs_tol=1e-15):
        raise RuntimeError(f"{name}.token_agreement_rate inconsistent")
    expected_first = next(
        (index for index, flag in enumerate(agreements) if not flag), None
    )
    if payload.get("first_mismatch") != expected_first:
        raise RuntimeError(f"{name}.first_mismatch inconsistent")
    return {
        "exact": exact,
        "rate": rate,
        "agreements": agreements,
        "first": expected_first,
    }


def flatten_case(
    payload: Mapping[str, Any],
    *,
    sample: Mapping[str, Any],
    entry: Mapping[str, Any],
    case_path: Path,
    run_fingerprint: str,
    sample_sha256: str,
) -> dict[str, Any]:
    _reject_private_fields(payload)
    case_id = entry["case_id"]
    _require_exact_keys(
        payload,
        {
            "schema_version",
            "status",
            "case_id",
            "global_index",
            "repository",
            "method_order",
            "run_fingerprint",
            "sample_manifest_sha256",
            "protocol_sha256",
            "shard",
            "oracle_address",
            "quality_only",
            "timing_reportable",
            "geometry",
            "new_hunk_overlap",
            "token_hashes",
            "continuation",
            "correctness_gates",
            "contains_source_code_text",
            "contains_decoded_text",
            "contains_token_id_arrays",
            "completed_at",
        },
        name=case_id,
    )
    exact = {
        "schema_version": CASE_SCHEMA_VERSION,
        "status": "complete",
        "case_id": case_id,
        "global_index": entry["global_index"],
        "repository": entry["repository"],
        "method_order": entry["method_order"],
        "run_fingerprint": run_fingerprint,
        "sample_manifest_sha256": sample_sha256,
        "protocol_sha256": PROTOCOL_SHA256,
        "shard": {"index": int(entry["global_index"]) % 2, "count": 2},
        "oracle_address": True,
        "quality_only": True,
        "timing_reportable": False,
        "geometry": {
            "n": N_TOKENS,
            "l": L_TOKENS,
            "b": B_TOKENS,
            "source_start": sample["token_geometry"]["source_start"],
            "target_start": N_TOKENS,
        },
        "token_hashes": sample["token_hashes"],
        "contains_source_code_text": False,
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
    }
    for field, expected in exact.items():
        if payload.get(field) != expected:
            raise RuntimeError(f"{case_id}.{field} differs from frozen identity")
    _require_timestamp(payload.get("completed_at"), name=f"{case_id}.completed_at")
    if "timing" in payload:
        raise RuntimeError(f"{case_id} contains forbidden timing evidence")
    coverage = _require_mapping(
        payload.get("new_hunk_overlap"), name=f"{case_id}.coverage"
    )
    _require_exact_keys(
        coverage,
        {
            "new_hunk_overlap_token_count",
            "new_hunk_overlap_tokens_in_first_b",
            "fraction_of_b",
        },
        name=f"{case_id}.coverage",
    )
    expected_changed = int(sample["token_geometry"]["new_hunk_overlap_tokens_in_first_b"])
    if (
        coverage.get("new_hunk_overlap_token_count")
        != sample["token_geometry"]["new_hunk_overlap_token_count"]
        or coverage.get("new_hunk_overlap_tokens_in_first_b") != expected_changed
        or not math.isclose(
            _float(coverage.get("fraction_of_b"), name=f"{case_id}.coverage.fraction"),
            expected_changed / B_TOKENS,
            abs_tol=1e-15,
        )
    ):
        raise RuntimeError(f"{case_id} new-hunk overlap mismatch")
    gates = _require_mapping(payload.get("correctness_gates"), name=f"{case_id}.gates")
    if gates != {
        "all_repository_blob_and_token_hashes_reconstructed_before_model_load": True,
        "pf_replay_cache_length": N_TOKENS + L_TOKENS,
        "tx_replay_cache_length": N_TOKENS + L_TOKENS,
        "pf_teacher_cache_length": N_TOKENS + L_TOKENS + B_TOKENS - 1,
        "tx_teacher_cache_length": N_TOKENS + L_TOKENS + B_TOKENS - 1,
        "prediction_horizon": B_TOKENS,
        "alignment_first_logit_predicts_b0": True,
        "complete_method_paths_follow_frozen_order": True,
    }:
        raise RuntimeError(f"{case_id} correctness gates failed")
    continuation = _require_mapping(
        payload.get("continuation"), name=f"{case_id}.continuation"
    )
    _require_exact_keys(
        continuation,
        {"horizon", "pf", "tx_b1", "pf_vs_tx_b1"},
        name=f"{case_id}.continuation",
    )
    if continuation.get("horizon") != B_TOKENS:
        raise RuntimeError(f"{case_id} continuation horizon differs")
    methods = {}
    for method in METHODS:
        value = _require_mapping(continuation.get(method), name=f"{case_id}.{method}")
        _require_exact_keys(
            value,
            {
                "corpus_top1_correct",
                "corpus_nll_nats",
                "greedy_sha256",
                "greedy_vs_corpus",
            },
            name=f"{case_id}.{method}",
        )
        correct = _vector(
            value.get("corpus_top1_correct"),
            name=f"{case_id}.{method}.correct",
            boolean=True,
        )
        nll = _vector(
            value.get("corpus_nll_nats"), name=f"{case_id}.{method}.nll", minimum=0.0
        )
        greedy = _greedy(
            value.get("greedy_vs_corpus"), name=f"{case_id}.{method}.greedy_vs_corpus"
        )
        _require_sha(
            value.get("greedy_sha256"), name=f"{case_id}.{method}.greedy_sha256"
        )
        methods[method] = {
            "correct": correct,
            "nll": nll,
            "greedy": greedy,
            "greedy_sha": value["greedy_sha256"],
        }
    paired = _require_mapping(continuation.get("pf_vs_tx_b1"), name=f"{case_id}.paired")
    _require_exact_keys(
        paired,
        {
            "kl_pf_to_tx_nats",
            "js_nats",
            "total_variation",
            "top1_agreement",
            "greedy_exact_match",
            "greedy_token_agreement",
            "greedy_token_agreement_rate",
            "greedy_first_mismatch",
        },
        name=f"{case_id}.paired",
    )
    kl = _vector(paired.get("kl_pf_to_tx_nats"), name=f"{case_id}.kl", minimum=0.0)
    js = _vector(
        paired.get("js_nats"),
        name=f"{case_id}.js",
        minimum=0.0,
        maximum=math.log(2.0) + 1e-12,
    )
    tv = _vector(
        paired.get("total_variation"), name=f"{case_id}.tv", minimum=0.0, maximum=1.0
    )
    agreement = _vector(
        paired.get("top1_agreement"), name=f"{case_id}.agreement", boolean=True
    )
    paired_greedy = _greedy(
        {
            "exact_match": paired.get("greedy_exact_match"),
            "token_agreement": paired.get("greedy_token_agreement"),
            "token_agreement_rate": paired.get("greedy_token_agreement_rate"),
            "first_mismatch": paired.get("greedy_first_mismatch"),
        },
        name=f"{case_id}.paired_greedy",
    )
    if paired_greedy["exact"] != (
        methods["pf"]["greedy_sha"] == methods["tx_b1"]["greedy_sha"]
    ):
        raise RuntimeError(f"{case_id} paired greedy hash/exact mismatch")
    for index, (pf_correct, tx_correct, agrees) in enumerate(
        zip(
            methods["pf"]["correct"],
            methods["tx_b1"]["correct"],
            agreement,
            strict=True,
        )
    ):
        if pf_correct and tx_correct and not agrees:
            raise RuntimeError(
                f"{case_id}[{index}] both gold-correct predictions disagree"
            )
        if pf_correct != tx_correct and agrees:
            raise RuntimeError(f"{case_id}[{index}] unequal correctness but same top1")
    return {
        "case_id": case_id,
        "global_index": entry["global_index"],
        "repository": entry["repository"],
        "method_order": ">".join(entry["method_order"]),
        "new_hunk_overlap_token_count": coverage["new_hunk_overlap_token_count"],
        "new_hunk_overlap_tokens_in_first_b": coverage["new_hunk_overlap_tokens_in_first_b"],
        "new_hunk_overlap_fraction_of_b": coverage["fraction_of_b"],
        "pf_accuracy": float(np.mean(methods["pf"]["correct"])),
        "tx_accuracy": float(np.mean(methods["tx_b1"]["correct"])),
        "tx_minus_pf_accuracy": float(
            np.mean(methods["tx_b1"]["correct"]) - np.mean(methods["pf"]["correct"])
        ),
        "pf_nll_nats": float(np.mean(methods["pf"]["nll"])),
        "tx_nll_nats": float(np.mean(methods["tx_b1"]["nll"])),
        "pf_to_tx_kl_nats": float(np.mean(kl)),
        "pf_tx_js_nats": float(np.mean(js)),
        "pf_tx_total_variation": float(np.mean(tv)),
        "teacher_top1_agreement": float(np.mean(agreement)),
        "teacher_top1_disagreement": float(1.0 - np.mean(agreement)),
        "immediate_top1_agreement": float(agreement[0]),
        "pf_tx_greedy_em64": float(paired_greedy["exact"]),
        "pf_greedy_vs_b_em64": float(methods["pf"]["greedy"]["exact"]),
        "tx_greedy_vs_b_em64": float(methods["tx_b1"]["greedy"]["exact"]),
        "pf_correct_vector": methods["pf"]["correct"],
        "tx_correct_vector": methods["tx_b1"]["correct"],
        "teacher_agreement_vector": agreement,
        "source_case_artifact": repository_relative_or_input(case_path),
        "source_case_sha256": canonicalized_sha256_file(case_path),
        "run_fingerprint": run_fingerprint,
    }


def bootstrap_indices(
    strata: Sequence[str],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> np.ndarray:
    labels = np.asarray(list(strata), dtype=object)
    if labels.size == 0 or resamples <= 0:
        raise ValueError("bootstrap needs cases and positive resamples")
    generator = np.random.default_rng(seed)
    output = np.empty((resamples, labels.size), dtype=np.int64)
    cursor = 0
    for label in REPOSITORIES:
        positions = np.flatnonzero(labels == label)
        if positions.size != 10:
            raise RuntimeError(f"bootstrap stratum {label} must contain ten cases")
        draws = generator.integers(0, positions.size, size=(resamples, positions.size))
        output[:, cursor : cursor + positions.size] = positions[draws]
        cursor += positions.size
    return output


def _summary(values: Sequence[float], indices: np.ndarray) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (indices.shape[1],) or not np.isfinite(array).all():
        raise ValueError("invalid bootstrap values")
    estimates = array[indices].mean(axis=1)
    lower, upper = np.quantile(estimates, [0.025, 0.975], method="linear")
    return {
        "point": float(array.mean()),
        "ci95_low": float(lower),
        "ci95_high": float(upper),
    }


def _point(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    metrics = (
        "pf_accuracy",
        "tx_accuracy",
        "tx_minus_pf_accuracy",
        "pf_nll_nats",
        "tx_nll_nats",
        "pf_to_tx_kl_nats",
        "pf_tx_js_nats",
        "pf_tx_total_variation",
        "teacher_top1_agreement",
        "teacher_top1_disagreement",
        "immediate_top1_agreement",
        "pf_tx_greedy_em64",
        "pf_greedy_vs_b_em64",
        "tx_greedy_vs_b_em64",
        "new_hunk_overlap_tokens_in_first_b",
        "new_hunk_overlap_fraction_of_b",
    )
    return {
        name: float(np.mean([float(row[name]) for row in rows])) for name in metrics
    }


def build_statistics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    ordered = sorted(rows, key=lambda row: int(row["global_index"]))
    if len(ordered) != 30 or Counter(row["repository"] for row in ordered) != Counter(
        {repo: 10 for repo in REPOSITORIES}
    ):
        raise RuntimeError("E4e analysis requires its exact 10/10/10 plan")
    indices = bootstrap_indices([str(row["repository"]) for row in ordered])
    summary_names = (
        "pf_accuracy",
        "tx_accuracy",
        "tx_minus_pf_accuracy",
        "pf_nll_nats",
        "tx_nll_nats",
        "pf_to_tx_kl_nats",
        "pf_tx_js_nats",
        "pf_tx_total_variation",
        "teacher_top1_agreement",
        "teacher_top1_disagreement",
        "immediate_top1_agreement",
        "pf_tx_greedy_em64",
        "pf_greedy_vs_b_em64",
        "tx_greedy_vs_b_em64",
        "new_hunk_overlap_tokens_in_first_b",
        "new_hunk_overlap_fraction_of_b",
    )
    summaries = {
        name: _summary([float(row[name]) for row in ordered], indices)
        for name in summary_names
    }
    per_repository = {}
    for repo in REPOSITORIES:
        subset = [row for row in ordered if row["repository"] == repo]
        repo_indices = np.random.default_rng(BOOTSTRAP_SEED).integers(
            0, 10, size=(BOOTSTRAP_RESAMPLES, 10)
        )
        per_repository[repo] = {
            "count": 10,
            "point_estimates": _point(subset),
            "tx_minus_pf_accuracy": _summary(
                [float(row["tx_minus_pf_accuracy"]) for row in subset], repo_indices
            ),
            "teacher_top1_disagreement": _summary(
                [float(row["teacher_top1_disagreement"]) for row in subset],
                repo_indices,
            ),
            "pf_tx_greedy_em64": _summary(
                [float(row["pf_tx_greedy_em64"]) for row in subset], repo_indices
            ),
        }
    leave_one_out = {}
    for omitted in REPOSITORIES:
        subset = [row for row in ordered if row["repository"] != omitted]
        leave_one_out[omitted] = {
            "included_repositories": [repo for repo in REPOSITORIES if repo != omitted],
            "count": 20,
            "point_estimates": _point(subset),
        }
    per_step = []
    for step in range(B_TOKENS):
        per_step.append(
            {
                "step": step,
                "pf_accuracy": float(
                    np.mean([row["pf_correct_vector"][step] for row in ordered])
                ),
                "tx_accuracy": float(
                    np.mean([row["tx_correct_vector"][step] for row in ordered])
                ),
                "pf_tx_top1_agreement": float(
                    np.mean([row["teacher_agreement_vector"][step] for row in ordered])
                ),
            }
        )
    point_loss = summaries["pf_accuracy"]["point"] - summaries["tx_accuracy"]["point"]
    greedy_numerator = int(sum(float(row["pf_tx_greedy_em64"]) for row in ordered))
    gates = {
        "point_loss_at_most_one_percentage_point": point_loss <= 0.01,
        "delta_accuracy_lower_ci_at_least_minus_one_percentage_point": summaries[
            "tx_minus_pf_accuracy"
        ]["ci95_low"]
        >= -0.01,
        "teacher_disagreement_point_at_most_one_percentage_point": summaries[
            "teacher_top1_disagreement"
        ]["point"]
        <= 0.01,
        "teacher_disagreement_upper_ci_at_most_one_percentage_point": summaries[
            "teacher_top1_disagreement"
        ]["ci95_high"]
        <= 0.01,
        "immediate_top1_agreement_at_least_0_99": summaries["immediate_top1_agreement"][
            "point"
        ]
        >= 0.99,
        "greedy_em64_at_least_29_of_30": greedy_numerator >= 29,
    }
    gates["passed"] = bool(all(gates.values()))
    return {
        "metric_summaries": summaries,
        "quality_gate": {
            **gates,
            "pf_minus_tx_point_accuracy": point_loss,
            "greedy_em64_numerator": greedy_numerator,
            "greedy_em64_denominator": 30,
            "outcome": "PASS_CODE_DIFF_QUALITY_SIDE_ONLY"
            if gates["passed"]
            else "NO_GO_CODE_DIFF_QUALITY",
            "passing_does_not_establish_timing_or_system_utility": True,
        },
        "per_repository": per_repository,
        "leave_one_repository_out": leave_one_out,
        "per_step_teacher_forced_curves": per_step,
    }


def _validate_shard_runtime(
    value: Any,
    *,
    run_runtime: Mapping[str, Any],
    artifact_root: Path,
    shard_index: int,
) -> dict[str, datetime]:
    runtime = _require_mapping(value, name=f"shard_{shard_index}.runtime")
    _require_exact_keys(
        runtime,
        {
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
        },
        name=f"shard_{shard_index}.runtime",
    )
    for field, expected in run_runtime.items():
        if runtime.get(field) != expected:
            raise RuntimeError(f"E4e shard {shard_index} runtime drift for {field}")
    if (
        runtime.get("cublas_workspace_config") != EXPECTED_CUBLAS_WORKSPACE_CONFIG
        or runtime.get("deterministic_algorithms") is not True
        or runtime.get("tf32") is not False
        or runtime.get("float32_matmul_precision") != "highest"
    ):
        raise RuntimeError(f"E4e shard {shard_index} deterministic controls differ")
    physical_gpu = runtime.get("physical_gpu_index")
    if (
        isinstance(physical_gpu, bool)
        or not isinstance(physical_gpu, int)
        or physical_gpu not in (0, 1)
    ):
        raise RuntimeError(f"E4e shard {shard_index} physical GPU evidence differs")
    visible_gpu = runtime.get("visible_gpu")
    if (
        not isinstance(visible_gpu, str)
        or not visible_gpu.startswith("NVIDIA RTX PRO 6000")
        or "\n" in visible_gpu
    ):
        raise RuntimeError(f"E4e shard {shard_index} visible GPU differs")
    snapshot = _require_mapping(
        runtime.get("entry_nvidia_smi"),
        name=f"shard_{shard_index}.runtime.entry_nvidia_smi",
    )
    _require_exact_keys(
        snapshot,
        {"rows_sha256"},
        name=f"shard_{shard_index}.runtime.entry_nvidia_smi",
    )
    _require_sha(
        snapshot.get("rows_sha256"),
        name=f"shard_{shard_index}.runtime.entry_nvidia_smi.rows_sha256",
    )
    _validate_loaded_model(
        runtime.get("loaded_model"), name=f"shard_{shard_index}.runtime.loaded_model"
    )

    guard = _require_mapping(
        runtime.get("guard_preflight"),
        name=f"shard_{shard_index}.runtime.guard_preflight",
    )
    _require_exact_keys(
        guard,
        {
            "path",
            "sha256",
            "recorded_at",
            "age_seconds_at_validation",
            "mtime_age_seconds_at_validation",
            "physical_gpu_index",
            "preexisting_compute_process_count",
        },
        name=f"shard_{shard_index}.runtime.guard_preflight",
    )
    guard_path_text = guard.get("path")
    pattern = (
        rf"results/environment/remote/preflight/"
        rf"\d{{8}}T\d{{6}}Z_gpu{physical_gpu}\.txt"
    )
    if (
        not isinstance(guard_path_text, str)
        or re.fullmatch(pattern, guard_path_text) is None
    ):
        raise RuntimeError(f"E4e shard {shard_index} guard path differs")
    guard_sha = _require_sha(
        guard.get("sha256"), name=f"shard_{shard_index}.guard.sha256"
    )
    guard_path = artifact_root / guard_path_text
    if not guard_path.is_file() or canonicalized_sha256_file(guard_path) != guard_sha:
        raise RuntimeError(f"E4e shard {shard_index} guard artifact hash mismatch")
    try:
        recorded = datetime.strptime(
            str(guard.get("recorded_at")), "%Y-%m-%dT%H:%M:%SZ"
        ).replace(tzinfo=timezone.utc)
        filename_time = datetime.strptime(
            Path(guard_path_text).name.split("_gpu", maxsplit=1)[0],
            "%Y%m%dT%H%M%SZ",
        ).replace(tzinfo=timezone.utc)
    except (ValueError, IndexError) as error:
        raise RuntimeError(
            f"E4e shard {shard_index} guard timestamp malformed"
        ) from error
    if recorded != filename_time:
        raise RuntimeError(f"E4e shard {shard_index} guard timestamp/path mismatch")
    ages = {}
    for field in ("age_seconds_at_validation", "mtime_age_seconds_at_validation"):
        ages[field] = _float(
            guard.get(field),
            name=f"shard_{shard_index}.guard.{field}",
            minimum=-5.0,
            maximum=300.0,
        )
    if (
        guard.get("physical_gpu_index") != physical_gpu
        or guard.get("preexisting_compute_process_count") != 0
    ):
        raise RuntimeError(f"E4e shard {shard_index} guard device/process mismatch")
    return {
        "recorded": recorded,
        "validated": recorded
        + timedelta(seconds=ages["age_seconds_at_validation"]),
    }


def validate_shards_and_completion(
    raw_root: Path,
    run: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    *,
    artifact_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    run_path = raw_root / "manifest.json"
    prepared = _require_timestamp(
        run.get("prepared_at"), name="run_manifest.prepared_at"
    )
    evidence_by_case = {str(row["case_id"]): row for row in rows}
    for shard_index in range(2):
        path = raw_root / "shards" / f"shard-{shard_index:03d}-of-002.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        _reject_private_fields(payload, path=f"shard_{shard_index}")
        _require_exact_keys(
            payload,
            {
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
            },
            name=f"shard_{shard_index}",
        )
        if (
            payload.get("schema_version") != SHARD_SCHEMA_VERSION
            or payload.get("status") != "complete"
            or payload.get("run_fingerprint") != run["run_fingerprint"]
            or payload.get("shard_index") != shard_index
            or payload.get("num_shards") != 2
            or payload.get("failures") != []
        ):
            raise RuntimeError(f"invalid E4e shard completion {shard_index}")
        expected_ids = [
            entry["case_id"]
            for entry in run["plan"]
            if entry["global_index"] % 2 == shard_index
        ]
        if payload.get("planned_case_ids") != expected_ids:
            raise RuntimeError(f"E4e shard {shard_index} plan mismatch")
        if payload.get("resume_skipped_cases") != []:
            raise RuntimeError(
                f"E4e shard {shard_index} contains partial-resume evidence"
            )
        guard_times = _validate_shard_runtime(
            payload.get("runtime"),
            run_runtime=run["runtime"],
            artifact_root=artifact_root,
            shard_index=shard_index,
        )
        started = _require_timestamp(
            payload.get("started_at"), name=f"shard_{shard_index}.started_at"
        )
        completed = _require_timestamp(
            payload.get("completed_at"), name=f"shard_{shard_index}.completed_at"
        )
        if started < prepared:
            raise RuntimeError(
                f"E4e shard {shard_index} started before run preparation"
            )
        if guard_times["recorded"] > started:
            raise RuntimeError(
                f"E4e shard {shard_index} guard was recorded after shard start"
            )
        if guard_times["validated"] > started + timedelta(seconds=1.0):
            raise RuntimeError(
                f"E4e shard {shard_index} guard validation postdates shard start"
            )
        if completed < started:
            raise RuntimeError(f"E4e shard {shard_index} completed before it started")
        final_snapshot = _require_mapping(
            payload.get("final_nvidia_smi"),
            name=f"shard_{shard_index}.final_nvidia_smi",
        )
        _require_exact_keys(
            final_snapshot,
            {"rows_sha256"},
            name=f"shard_{shard_index}.final_nvidia_smi",
        )
        _require_sha(
            final_snapshot.get("rows_sha256"),
            name=f"shard_{shard_index}.final_nvidia_smi.rows_sha256",
        )
        if payload.get("run_manifest") != {
            "path": repository_relative_or_input(run_path),
            "sha256": canonicalized_sha256_file(run_path),
        }:
            raise RuntimeError(f"E4e shard {shard_index} run-manifest binding mismatch")
        artifacts = payload.get("completed_cases")
        if not isinstance(artifacts, list) or any(
            not isinstance(item, Mapping) or set(item) != {"case_id", "path", "sha256"}
            for item in artifacts
        ):
            raise RuntimeError(f"E4e shard {shard_index} case evidence schema differs")
        if Counter(item.get("case_id") for item in artifacts) != Counter(expected_ids):
            raise RuntimeError(
                f"E4e shard {shard_index} evidence does not cover exact plan"
            )
        for item in artifacts:
            row = evidence_by_case[item["case_id"]]
            if (
                item.get("sha256") != row["source_case_sha256"]
                or item.get("path") != row["source_case_artifact"]
            ):
                raise RuntimeError(f"E4e shard hash mismatch for {item['case_id']}")
        expected_case_paths = {
            (
                raw_root
                / f"shard_{shard_index:03d}_of_002"
                / "cases"
                / f"{case_id}.json"
            ).resolve()
            for case_id in expected_ids
        }
        observed_case_paths = {
            case_path.resolve()
            for case_path in (
                raw_root / f"shard_{shard_index:03d}_of_002" / "cases"
            ).glob("*.json")
        }
        if observed_case_paths != expected_case_paths:
            raise RuntimeError(f"E4e shard {shard_index} has missing/extra case files")
        failure_dir = raw_root / f"shard_{shard_index:03d}_of_002" / "failures"
        if failure_dir.exists() and any(failure_dir.iterdir()):
            raise RuntimeError(
                f"complete E4e shard {shard_index} has failure artifacts"
            )
    completion_path = raw_root / "completion.json"
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    _reject_private_fields(completion, path="completion")
    _require_exact_keys(
        completion,
        {
            "schema_version",
            "status",
            "run_fingerprint",
            "case_count",
            "case_artifacts",
            "contains_source_code_text",
            "contains_decoded_text",
            "contains_token_id_arrays",
            "completed_at",
        },
        name="completion",
    )
    if (
        completion.get("schema_version") != COMPLETION_SCHEMA_VERSION
        or completion.get("status") != "complete"
        or completion.get("run_fingerprint") != run["run_fingerprint"]
        or completion.get("case_count") != 30
        or completion.get("contains_source_code_text") is not False
        or completion.get("contains_decoded_text") is not False
        or completion.get("contains_token_id_arrays") is not False
    ):
        raise RuntimeError("invalid E4e global completion artifact")
    _require_timestamp(completion.get("completed_at"), name="completion.completed_at")
    artifacts = completion.get("case_artifacts")
    if not isinstance(artifacts, list) or any(
        not isinstance(item, Mapping) or set(item) != {"case_id", "path", "sha256"}
        for item in artifacts
    ):
        raise RuntimeError("E4e completion case-artifact schema differs")
    if Counter(item.get("case_id") for item in artifacts) != Counter(
        list(evidence_by_case)
    ):
        raise RuntimeError("E4e completion artifact does not cover 30 cases")
    for item in completion["case_artifacts"]:
        if (
            item.get("sha256")
            != evidence_by_case[item["case_id"]]["source_case_sha256"]
            or item.get("path")
            != evidence_by_case[item["case_id"]]["source_case_artifact"]
        ):
            raise RuntimeError(f"E4e completion hash mismatch for {item['case_id']}")
    return {
        "shards_complete": 2,
        "global_completion_sha256": canonicalized_sha256_file(completion_path),
        "all_case_hashes_bound": True,
    }


def analyze(
    *,
    raw_root: Path,
    sample_manifest_path: Path,
    protocol_path: Path,
    output_root: Path,
    guard_artifact_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    if canonicalized_sha256_file(protocol_path) != PROTOCOL_SHA256:
        raise RuntimeError("E4e protocol file differs from frozen hash")
    manifest, by_case, sample_sha = load_sample_manifest(sample_manifest_path)
    run_path = raw_root / "manifest.json"
    run = validate_run_manifest(
        run_path,
        sample_manifest=manifest,
        sample_manifest_path=sample_manifest_path,
        sample_sha256=sample_sha,
    )
    rows = []
    for entry in run["plan"]:
        shard_index = int(entry["global_index"]) % 2
        case_path = (
            raw_root
            / f"shard_{shard_index:03d}_of_002"
            / "cases"
            / f"{entry['case_id']}.json"
        )
        payload = json.loads(case_path.read_text(encoding="utf-8"))
        rows.append(
            flatten_case(
                payload,
                sample=by_case[entry["case_id"]],
                entry=entry,
                case_path=case_path,
                run_fingerprint=run["run_fingerprint"],
                sample_sha256=sample_sha,
            )
        )
    completion = validate_shards_and_completion(
        raw_root, run, rows, artifact_root=guard_artifact_root
    )
    statistics = build_statistics(rows)
    analysis = {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "status": "complete",
        "verdict": statistics["quality_gate"]["outcome"],
        "scope": "quality-only oracle-address E4e code-diff replay; no timing claim",
        "counts": {
            "cases": 30,
            "repositories": 3,
            "cases_per_repository": 10,
            "tokens_per_case": B_TOKENS,
            "paired_token_predictions": 30 * B_TOKENS,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        },
        "statistics_contract": {
            "independent_unit": "complete case",
            "paired_cluster": "all 64 tokens and PF/TX methods",
            "stratification": "resample ten cases within each repository",
            "seed": BOOTSTRAP_SEED,
            "resamples": BOOTSTRAP_RESAMPLES,
            "confidence": CONFIDENCE,
            "interval": "two-sided percentile",
        },
        **statistics,
        "correctness_gates": {
            "protocol_hash_exact": True,
            "sample_manifest_canonical_and_hash_bound": True,
            "run_prepared_before_execution": True,
            "all_case_privacy_and_numeric_checks_passed": True,
            **completion,
        },
        "provenance": {
            "protocol_path": repository_relative_or_input(protocol_path),
            "protocol_sha256": canonicalized_sha256_file(protocol_path),
            "sample_manifest_path": repository_relative_or_input(sample_manifest_path),
            "sample_manifest_sha256": sample_sha,
            "run_manifest_path": repository_relative_or_input(run_path),
            "run_manifest_sha256": canonicalized_sha256_file(run_path),
            "run_fingerprint": run["run_fingerprint"],
        },
        "limitations": [
            "quality pass without matched timing is not a deployable GO result",
            "older public commits may have appeared in pretraining",
            "thirty cases from three Python repositories do not establish unseen-code generalization",
            "E4e does not test whether E5 tail localization is workload-independent",
        ],
    }
    public_rows = [
        {key: value for key, value in row.items() if not key.endswith("_vector")}
        for row in rows
    ]
    atomic_write_json(output_root / "analysis.json", analysis)
    atomic_write_csv(output_root / "case_rows.csv", public_rows)
    atomic_write_csv(
        output_root / "per_step_rows.csv", statistics["per_step_teacher_forced_curves"]
    )
    return analysis


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path("results/raw/remote/e4e/code_diff_replay_v1"),
    )
    parser.add_argument(
        "--sample-manifest",
        type=Path,
        default=Path("results/e4e/code_diff_replay_v1/sample_manifest.json"),
    )
    parser.add_argument(
        "--protocol", type=Path, default=Path("experiments/E4E_PROTOCOL.md")
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("results/e4e/code_diff_replay_v1")
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    def resolve(path: Path) -> Path:
        return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()

    result = analyze(
        raw_root=resolve(args.raw_root),
        sample_manifest_path=resolve(args.sample_manifest),
        protocol_path=resolve(args.protocol),
        output_root=resolve(args.output_root),
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "verdict": result["verdict"],
                "analysis_sha256": canonicalized_sha256_file(
                    resolve(args.output_root) / "analysis.json"
                ),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
