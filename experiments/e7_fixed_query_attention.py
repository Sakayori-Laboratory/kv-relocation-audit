#!/usr/bin/env python3
"""Frozen E7 fixed-query boundary-attention mechanism audit.

The module is deliberately CPU-safe at import and during ``--prepare-only``.
CUDA, PyTorch, Transformers, model weights, and corpus reconstruction are
loaded only after the prepared-manifest gate.  E7 stores scalar diagnostics
and evidence hashes, never attention tensors, text, or token-ID arrays.
"""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

import e6_factorial_anatomy as e6  # noqa: E402


CASE_SCHEMA_VERSION = "e7-fixed-query-attention-case-v1"
RUN_SCHEMA_VERSION = "e7-fixed-query-attention-run-v1"
SHARD_SCHEMA_VERSION = "e7-fixed-query-attention-shard-v1"
COMPLETION_SCHEMA_VERSION = "e7-fixed-query-attention-completion-v1"
PROTOCOL_VERSION = "e7-fixed-query-attention-v1.0"
PROTOCOL_SHA256 = "5e72a3eac5c5cb6821c20b038ec26e42015cac17bf569d4e7fe4498a32378e37"
FROZEN_AT_UTC = "2026-07-20T11:10:43Z"

MODEL_ID = e6.MODEL_ID
MODEL_REVISION = e6.MODEL_REVISION
EXPECTED_TRANSFORMERS_VERSION = e6.EXPECTED_TRANSFORMERS_VERSION
EXPECTED_TORCH_VERSION = e6.EXPECTED_TORCH_VERSION
EXPECTED_CUDA_RUNTIME = e6.EXPECTED_CUDA_RUNTIME
EXPECTED_CUBLAS_WORKSPACE_CONFIG = e6.EXPECTED_CUBLAS_WORKSPACE_CONFIG
EXPECTED_NUMPY_VERSION = "2.5.1"
EXPECTED_PYARROW_VERSION = "25.0.0"
PRIMARY_REGIME = e6.PRIMARY_REGIME
N_TOKENS = e6.N_TOKENS
L_TOKENS = e6.L_TOKENS
MAPPED_TOKENS = e6.MAPPED_TOKENS
B_TOKENS = e6.B_TOKENS
SOURCE_START = e6.SOURCE_START
BOUNDARY_POSITION = N_TOKENS + MAPPED_TOKENS
TOTAL_BOUNDARY_KEYS = BOUNDARY_POSITION + 1
CONTENT_SEEDS = e6.CONTENT_SEEDS
EXPECTED_CASES = e6.EXPECTED_CASES
CASES_PER_SEED = e6.CASES_PER_SEED
EXPECTED_LAYERS = e6.EXPECTED_LAYERS
EXPECTED_QUERY_HEADS = 32
EXPECTED_KV_HEADS = e6.EXPECTED_KV_HEADS
EXPECTED_HEAD_DIM = e6.EXPECTED_HEAD_DIM
NUM_SHARDS = e6.NUM_SHARDS
QUERY_ANCHORS = ("gold", "raw")
PRIMARY_QUERY_ANCHOR = "gold"
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20_260_727
NEAR_GOLD_NORMALIZED_JS_MARGIN = 0.01
DECOMPOSITION_RELATIVE_TOLERANCE = 1e-5
EPSILON = 1e-12
ENERGY_DENOMINATOR_MIN = EPSILON**2
POSTRUN_FREEZE_SHA256 = (
    "3f5f31113056c6d989e78e3b3ba0aa61744475a2750833d49fe634ac25efe88b"
)
PUBLIC_PROVENANCE_ID = "public-artifact-a6"
LAYER_PROFILE_METRICS = (
    "mean_full_js_over_ln2",
    "delta_k_relative_to_gold_output",
    "delta_v_relative_to_gold_output",
)
STATE_ERROR_LAYER_PROFILE_METRICS = ("key_relative_l2", "value_relative_l2")

FROZEN_PARENT_FILES = {
    **e6.FROZEN_PARENT_FILES,
    "e6_protocol": (
        "experiments/E6_PROTOCOL.md",
        "49921ed0c9d9fa3c4160c60db2216dbf222fc6b12210db6eea495e404fe4a8d5",
    ),
    "e6_runner": (
        "experiments/e6_factorial_anatomy.py",
        "00cb5edfb6e8a22bd3cfda998b13d119702d7d63c412e846c717c9570f6ade90",
    ),
    "e6_analyzer": (
        "experiments/e6_analyze.py",
        "5ce221be82cf0b1df22897567ca4d2c790a42d5cea4cdae1dd23d466154053e3",
    ),
    "e6_manifest": (
        "results/raw/remote/e6/factorial_anatomy_v1/manifest.json",
        "0ae91a1d029f4eaf5763c41d94c9113c11801ceb0a7c37588b6d67842dcbe9f7",
    ),
    "e6_completion": (
        "results/raw/remote/e6/factorial_anatomy_v1/completion.json",
        "4e7faf41b1c8c09f7635d9e15be133b2b5d15890b8f566fc4388a9a5d017a740",
    ),
    "e6_analysis": (
        "results/e6/factorial_anatomy_v1/analysis.json",
        "b22a6ce83ac572bc685ce24d4b523d16c11f7c3b217948a48d39b068548b2c34",
    ),
    "e6_postrun_environment_audit": (
        "results/environment/remote/e6_postrun_environment_audit_v1.json",
        "554baae14eb0b76f6f0770cf6a782f92819dc25bc4d477ae4e086531019b4809",
    ),
}

FROZEN_LIVE_IMPORT_FILES = {
    **e6.FROZEN_LIVE_IMPORT_FILES,
    "e5_failure_anatomy": (
        "experiments/e5_failure_anatomy.py",
        "ffe4b3e29e0419548a0de155713c57d46fc487e1a69543633cad58fafb0bb409",
    ),
    "cache_helper": (
        "src/direct_kv/hf_qwen.py",
        "9c6fd921319cb54ae1bf5c2265c2714cb44de0cd77baa68cb6dbba20bdea8982",
    ),
    "rope_helper": (
        "src/direct_kv/hf_rope.py",
        "89422a67247c0ed50dc492f62184a678c409edf9a196ee6c19a033ad28e3026c",
    ),
    "complete_postrun_pip_freeze": (
        "results/environment/remote/e6_postrun_pip_freeze.txt",
        "3f5f31113056c6d989e78e3b3ba0aa61744475a2750833d49fe634ac25efe88b",
    ),
}


sha256_file = e6.sha256_file
canonical_bytes = e6.canonical_bytes
canonical_sha256 = e6.canonical_sha256
utc_now = e6.utc_now
parse_utc_timestamp = e6.parse_utc_timestamp
resolve_project_path = e6.resolve_project_path
atomic_create_json = e6.atomic_create_json
atomic_create_bytes = e6.atomic_create_bytes
atomic_replace_json = e6.atomic_replace_json
assert_public_payload = e6.assert_public_payload


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return value


def _validate_sha256(value: Any, *, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise RuntimeError(f"{name} is not a lowercase SHA-256")
    return value


def _require_finite_number(
    value: Any,
    *,
    name: str,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError(f"{name} is not numeric")
    result = float(value)
    if not math.isfinite(result):
        raise RuntimeError(f"{name} is not finite")
    if minimum is not None and result < minimum:
        raise RuntimeError(f"{name} is below {minimum}")
    if maximum is not None and result > maximum:
        raise RuntimeError(f"{name} exceeds {maximum}")
    return result


def _require_numeric_vector(
    value: Any,
    *,
    name: str,
    length: int,
    minimum: float | None = None,
    maximum: float | None = None,
) -> list[float]:
    if not isinstance(value, list) or len(value) != length:
        raise RuntimeError(f"{name} must contain exactly {length} scalars")
    return [
        _require_finite_number(
            item, name=f"{name}[{index}]", minimum=minimum, maximum=maximum
        )
        for index, item in enumerate(value)
    ]


def verify_parent_files() -> dict[str, str]:
    observed: dict[str, str] = {}
    for group_name, group in (
        ("parent", FROZEN_PARENT_FILES),
        ("live", FROZEN_LIVE_IMPORT_FILES),
    ):
        for name, (relative, expected) in group.items():
            actual = canonicalized_sha256_file(PROJECT_ROOT / relative)
            if actual != expected:
                raise RuntimeError(
                    f"frozen E7 {group_name} hash mismatch for {name}: "
                    f"expected {expected}, got {actual}"
                )
            observed[name] = actual
    freeze_path = (
        PROJECT_ROOT / FROZEN_LIVE_IMPORT_FILES["complete_postrun_pip_freeze"][0]
    )
    lines = {
        line.strip()
        for line in freeze_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    required = {
        f"numpy=={EXPECTED_NUMPY_VERSION}",
        f"pyarrow=={EXPECTED_PYARROW_VERSION}",
        f"torch=={EXPECTED_TORCH_VERSION}",
        f"transformers=={EXPECTED_TRANSFORMERS_VERSION}",
    }
    if not required <= lines:
        raise RuntimeError("E7 complete running-environment freeze lacks core versions")
    return observed


def verify_running_environment_freeze() -> str:
    """Require the active venv's complete pip freeze to equal the E6 snapshot."""

    expected_path = (
        PROJECT_ROOT / FROZEN_LIVE_IMPORT_FILES["complete_postrun_pip_freeze"][0]
    )
    expected_lines = [
        line.strip()
        for line in expected_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    completed = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"],
        check=True,
        capture_output=True,
        text=True,
    )
    observed_lines = [
        line.strip() for line in completed.stdout.splitlines() if line.strip()
    ]
    if observed_lines != expected_lines:
        raise RuntimeError("active E7 pip freeze differs from the complete E6 snapshot")
    canonical = ("\n".join(observed_lines) + "\n").encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    if digest != POSTRUN_FREEZE_SHA256:
        raise RuntimeError("active E7 pip-freeze canonical hash differs")
    return digest


def load_verified_sample_manifest(path: Path) -> dict[str, Any]:
    return e6.load_verified_sample_manifest(path)


def primary_case_plan(sample_manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Reuse the fully validated E5 lineage, without the E6 outcome grid."""

    parent_plan = e6.primary_case_plan(sample_manifest)
    plan = []
    for item in parent_plan:
        plan.append(
            {
                "case_id": f"e7--{item['sample_id']}",
                "sample_id": item["sample_id"],
                "global_index": item["global_index"],
                "content_seed": item["content_seed"],
                "regime": item["regime"],
                "token_hashes": item["token_hashes"],
                "e5_case": item["e5_case"],
            }
        )
    counts = Counter(item["content_seed"] for item in plan)
    if len(plan) != EXPECTED_CASES or counts != Counter(
        {seed: CASES_PER_SEED for seed in CONTENT_SEEDS}
    ):
        raise RuntimeError("E7 must retain all 90 E5 cases and all three strata")
    if [item["global_index"] for item in plan] != list(range(EXPECTED_CASES)):
        raise RuntimeError("E7 case order differs from the frozen E5 order")
    return plan


def provenance_hashes(config_path: Path, dataset_log: Path) -> dict[str, str]:
    observed = verify_parent_files()
    paths = {
        "e7_protocol": PROJECT_ROOT / "experiments/E7_PROTOCOL.md",
        "e7_runner": Path(__file__),
        "e7_analyzer": PROJECT_ROOT / "experiments/e7_analyze.py",
        "e7_runner_tests": PROJECT_ROOT / "tests/test_e7_fixed_query_attention.py",
        "e7_analyzer_tests": PROJECT_ROOT / "tests/test_e7_analyze.py",
        "model_config": config_path,
        "dataset_log": dataset_log,
        "model_manifest": PROJECT_ROOT
        / "results/environment/remote/model_manifest_smollm2_1.7b.json",
    }
    current = {name: canonicalized_sha256_file(path) for name, path in paths.items()}
    if current["e7_protocol"] != PROTOCOL_SHA256:
        raise RuntimeError("E7 protocol hash differs from the runner constant")
    expected_current = {
        "model_config": "eb3b4a2c15466a2cd5851799531689c8af4a7b1bbdce98d4cf98e939fc2c32fe",
        "dataset_log": "b0f60b1132215968813ae0c88ab397674f7b11764c6b770bc4bb7be1bbc52ce4",
        "model_manifest": "490003f2f98ef7a0eac0847dd9cdf3e0108cc49089dc263522453f8e1250e5a2",
    }
    for name, expected in expected_current.items():
        if current[name] != expected:
            raise RuntimeError(f"E7 frozen {name} differs")
    return {**observed, **current}


def build_fingerprint_payload(
    plan: Sequence[Mapping[str, Any]], provenance: Mapping[str, str]
) -> dict[str, Any]:
    return {
        "schema_version": RUN_SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "protocol_sha256": PROTOCOL_SHA256,
        "protocol_frozen_at_utc": FROZEN_AT_UTC,
        "designed_after_e5_outcomes_known": True,
        "designed_after_e6_outcomes_known": True,
        "axes_selected_after_e5_component_outcome": True,
        "conditional_same_case_mechanistic_followup": True,
        "selection_adjusted_confirmatory_inference": False,
        "e7_outcomes_seen_before_freeze": False,
        "e6_outcomes_used_to_select_layers_heads_cases_or_metrics": False,
        "selection_basis": (
            "post-marginal-anatomy fixed-query K-attention/V-injection "
            "diagnostic; all cases, layers, and heads retained"
        ),
        "public_provenance_id": PUBLIC_PROVENANCE_ID,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "dtype": "torch.bfloat16",
        "attention_implementation": "eager",
        "workload": {
            "regime": PRIMARY_REGIME,
            "n": N_TOKENS,
            "l": L_TOKENS,
            "mapped_tokens": MAPPED_TOKENS,
            "source_start": SOURCE_START,
            "boundary_position": BOUNDARY_POSITION,
            "total_boundary_keys": TOTAL_BOUNDARY_KEYS,
        },
        "query_anchors": list(QUERY_ANCHORS),
        "primary_query_anchor": PRIMARY_QUERY_ANCHOR,
        "layer_indices": list(range(EXPECTED_LAYERS)),
        "heads_per_layer": EXPECTED_QUERY_HEADS,
        "counterfactual_cells": [
            "Kgold_Vgold",
            "Kraw_Vgold",
            "Kgold_Vraw",
            "Kraw_Vraw",
        ],
        "statistics": {
            "cluster_unit": "complete case",
            "stratification": list(CONTENT_SEEDS),
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "near_gold_normalized_js_margin": NEAR_GOLD_NORMALIZED_JS_MARGIN,
            "primary_directional_contrast": "mean log(D_V/D_K) lower CI > 0",
            "directional_contrast_role": (
                "predeclared conditional operational diagnostic; not an independent "
                "selection-adjusted confirmatory test"
            ),
            "energy_denominator_abort_at_or_below": ENERGY_DENOMINATOR_MIN,
            "layer_profile_families": {
                "anchor_metrics": list(LAYER_PROFILE_METRICS),
                "anchors": list(QUERY_ANCHORS),
                "state_error_metrics": list(STATE_ERROR_LAYER_PROFILE_METRICS),
                "multiplicity": (
                    "one separate 24-way max-T family per anchor x anchor-metric, "
                    "plus one separate 24-way family per state-error metric; no "
                    "between-family adjustment"
                ),
            },
        },
        "num_shards": NUM_SHARDS,
        "shard_assignment": "sample_global_index modulo 2",
        "plan": [dict(item) for item in plan],
        "fixed_query_local_operator_diagnostic_not_a_model_path_or_repair": True,
        "performance_claim_allowed": False,
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
        "provenance_sha256": dict(provenance),
    }


def validate_prepared_manifest(
    manifest: Mapping[str, Any], fingerprint_payload: Mapping[str, Any]
) -> None:
    dynamic = {"run_fingerprint", "prepared_at", "status"}
    if set(manifest) != set(fingerprint_payload) | dynamic:
        raise RuntimeError("E7 prepared manifest schema differs")
    if {key: manifest.get(key) for key in fingerprint_payload} != dict(
        fingerprint_payload
    ):
        raise RuntimeError("E7 prepared manifest payload differs")
    if manifest.get("run_fingerprint") != canonical_sha256(fingerprint_payload):
        raise RuntimeError("E7 prepared manifest fingerprint differs")
    if manifest.get("status") != "prepared_before_e7_model_execution":
        raise RuntimeError("E7 prepared manifest status differs")
    prepared = parse_utc_timestamp(
        manifest.get("prepared_at"), name="manifest.prepared_at"
    )
    frozen = parse_utc_timestamp(FROZEN_AT_UTC, name="protocol.frozen_at")
    if prepared < frozen:
        raise RuntimeError("E7 manifest predates protocol freeze")


def ensure_prepared_manifest(
    output_root: Path, fingerprint_payload: Mapping[str, Any]
) -> tuple[dict[str, Any], Path]:
    path = output_root / "manifest.json"
    payload = {
        **dict(fingerprint_payload),
        "run_fingerprint": canonical_sha256(fingerprint_payload),
        "prepared_at": utc_now(),
        "status": "prepared_before_e7_model_execution",
    }
    if not path.exists():
        if output_root.exists() and any(output_root.iterdir()):
            raise RuntimeError(
                "first E7 prepare requires an otherwise empty output root"
            )
        try:
            atomic_create_json(path, payload)
        except FileExistsError:
            pass
        if any(candidate != path for candidate in output_root.iterdir()):
            raise RuntimeError("E7 output appeared concurrently during first prepare")
    existing = _load_json(path)
    validate_prepared_manifest(existing, fingerprint_payload)
    return existing, path


def require_prepared_manifest(
    output_root: Path, fingerprint_payload: Mapping[str, Any]
) -> tuple[dict[str, Any], Path]:
    path = output_root / "manifest.json"
    if not path.is_file():
        raise RuntimeError("run --prepare-only before any E7 model execution")
    manifest = _load_json(path)
    validate_prepared_manifest(manifest, fingerprint_payload)
    return manifest, path


def shard_plan(
    plan: Sequence[Mapping[str, Any]], *, shard_index: int, num_shards: int
) -> list[dict[str, Any]]:
    if num_shards != NUM_SHARDS or shard_index not in (0, 1):
        raise ValueError("reportable E7 requires exactly two shards")
    return [
        dict(item)
        for item in plan
        if int(item["global_index"]) % NUM_SHARDS == shard_index
    ]


def case_artifact_path(
    output_root: Path, entry: Mapping[str, Any], *, shard_index: int
) -> Path:
    return (
        output_root
        / f"shard_{shard_index:03d}_of_{NUM_SHARDS:03d}"
        / "cases"
        / f"{entry['case_id']}.json"
    )


def _relative_l2(torch: Any, actual: Any, expected: Any) -> float:
    left = actual.detach().to(dtype=torch.float32)
    right = expected.detach().to(dtype=torch.float32)
    denominator = torch.linalg.vector_norm(right)
    numerator = torch.linalg.vector_norm(left - right)
    return float((numerator / torch.clamp(denominator, min=EPSILON)).item())


def _tensor_error_summary(torch: Any, actual: Any, expected: Any) -> dict[str, Any]:
    left = actual.detach().to(dtype=torch.float32)
    right = expected.detach().to(dtype=torch.float32)
    difference = left - right
    return {
        "shape": list(actual.shape),
        "dtype": str(actual.dtype),
        "max_abs": float(difference.abs().max().item()),
        "mean_abs": float(difference.abs().mean().item()),
        "relative_l2": _relative_l2(torch, left, right),
        "actual_finite": bool(torch.isfinite(left).all().item()),
        "expected_finite": bool(torch.isfinite(right).all().item()),
    }


def _normalize_probabilities(torch: Any, weights: Any) -> Any:
    probabilities = weights.detach().to(dtype=torch.float64)
    if not bool(torch.isfinite(probabilities).all().item()):
        raise RuntimeError("attention probabilities are non-finite")
    if bool((probabilities < 0).any().item()):
        raise RuntimeError("attention probabilities are negative")
    denominator = probabilities.sum(dim=-1, keepdim=True)
    if bool((denominator <= 0).any().item()):
        raise RuntimeError("attention probabilities have zero mass")
    return probabilities / denominator


def _distribution_metrics(
    torch: Any, gold_weights: Any, raw_weights: Any
) -> dict[str, Any]:
    gold = _normalize_probabilities(torch, gold_weights)
    raw = _normalize_probabilities(torch, raw_weights)
    if tuple(gold.shape) != (1, EXPECTED_QUERY_HEADS, 1, TOTAL_BOUNDARY_KEYS):
        raise RuntimeError(f"unexpected E7 attention shape: {tuple(gold.shape)}")
    if tuple(raw.shape) != tuple(gold.shape):
        raise RuntimeError(f"unexpected E7 raw attention shape: {tuple(raw.shape)}")
    mixture = 0.5 * (gold + raw)

    def xlog_ratio(left: Any, right: Any) -> Any:
        safe = torch.where(left > 0, left * (torch.log(left) - torch.log(right)), 0.0)
        return safe.sum(dim=-1)

    js = 0.5 * xlog_ratio(gold, mixture) + 0.5 * xlog_ratio(raw, mixture)
    tv = 0.5 * (gold - raw).abs().sum(dim=-1)
    mapped = slice(N_TOKENS, N_TOKENS + MAPPED_TOKENS)
    gold_mass = gold[..., mapped].sum(dim=-1)
    raw_mass = raw[..., mapped].sum(dim=-1)
    if bool((gold_mass <= 0).any().item()) or bool((raw_mass <= 0).any().item()):
        raise RuntimeError("E7 mapped-span attention mass is zero")
    gold_conditional = gold[..., mapped] / gold_mass.unsqueeze(-1)
    raw_conditional = raw[..., mapped] / raw_mass.unsqueeze(-1)
    conditional_mixture = 0.5 * (gold_conditional + raw_conditional)
    conditional_js = 0.5 * xlog_ratio(
        gold_conditional, conditional_mixture
    ) + 0.5 * xlog_ratio(raw_conditional, conditional_mixture)

    def head_values(tensor: Any) -> list[float]:
        return [float(value) for value in tensor[0, :, 0].detach().cpu().tolist()]

    return {
        "full_js_nats_by_head": head_values(js),
        "full_js_over_ln2_by_head": head_values(js / math.log(2.0)),
        "full_tv_by_head": head_values(tv),
        "mapped_gold_mass_by_head": head_values(gold_mass),
        "mapped_raw_mass_by_head": head_values(raw_mass),
        "mapped_abs_mass_delta_by_head": head_values((gold_mass - raw_mass).abs()),
        "mapped_conditional_js_nats_by_head": head_values(conditional_js),
    }


def _natural_anchor_cell(
    anchor: str,
    gold_weights: Any,
    raw_weights: Any,
    gold_values: Any,
    raw_values: Any,
) -> tuple[Any, Any]:
    if anchor == "gold":
        return gold_weights, gold_values
    if anchor == "raw":
        return raw_weights, raw_values
    raise ValueError(f"unknown E7 query anchor: {anchor}")


def _repeat_kv(torch: Any, states: Any, groups: int) -> Any:
    if groups == 1:
        return states
    batch, heads, sequence, dim = states.shape
    return (
        states[:, :, None, :, :]
        .expand(batch, heads, groups, sequence, dim)
        .reshape(batch, heads * groups, sequence, dim)
    )


def _attention_probabilities(
    torch: Any,
    module: Any,
    query: Any,
    keys: Any,
    attention_mask: Any | None,
) -> Any:
    expanded = _repeat_kv(torch, keys, int(module.num_key_value_groups))
    scores = torch.matmul(query, expanded.transpose(2, 3)) * float(module.scaling)
    if attention_mask is not None:
        scores = scores + attention_mask
    return torch.nn.functional.softmax(scores, dim=-1, dtype=torch.float32).to(
        query.dtype
    )


def _project_attention_exec(
    torch: Any, module: Any, probabilities: Any, values: Any
) -> Any:
    expanded = _repeat_kv(torch, values, int(module.num_key_value_groups))
    output = torch.matmul(probabilities, expanded)
    output = output.transpose(1, 2).contiguous()
    output = output.reshape(output.shape[0], output.shape[1], -1)
    return module.o_proj(output)


def _project_attention_fp32(
    torch: Any, module: Any, probabilities: Any, values: Any
) -> Any:
    probs = _normalize_probabilities(torch, probabilities).to(dtype=torch.float32)
    expanded = _repeat_kv(torch, values, int(module.num_key_value_groups)).to(
        dtype=torch.float32
    )
    output = torch.matmul(probs, expanded)
    output = output.transpose(1, 2).contiguous()
    output = output.reshape(output.shape[0], output.shape[1], -1)
    weight = module.o_proj.weight.detach().to(dtype=torch.float32)
    bias = module.o_proj.bias
    bias_fp32 = None if bias is None else bias.detach().to(dtype=torch.float32)
    return torch.nn.functional.linear(output, weight, bias_fp32)


def _effect_metrics(
    torch: Any,
    module: Any,
    gold_probs: Any,
    raw_probs: Any,
    gold_values: Any,
    raw_values: Any,
) -> dict[str, Any]:
    y_gg = _project_attention_fp32(torch, module, gold_probs, gold_values)
    y_rg = _project_attention_fp32(torch, module, raw_probs, gold_values)
    y_gr = _project_attention_fp32(torch, module, gold_probs, raw_values)
    y_rr = _project_attention_fp32(torch, module, raw_probs, raw_values)
    delta_k = y_rg - y_gg
    delta_v = y_gr - y_gg
    delta_i = y_rr - y_rg - y_gr + y_gg
    delta_joint = y_rr - y_gg
    residual = delta_joint - delta_k - delta_v - delta_i

    def norm(value: Any) -> float:
        return float(torch.linalg.vector_norm(value).item())

    y_norm = norm(y_gg)
    k_norm = norm(delta_k)
    v_norm = norm(delta_v)
    i_norm = norm(delta_i)
    joint_norm = norm(delta_joint)
    residual_norm = norm(residual)
    denominator = max(y_norm, EPSILON)
    residual_denominator = max(joint_norm, EPSILON)
    return {
        "gold_output_l2": y_norm,
        "delta_k_l2": k_norm,
        "delta_v_l2": v_norm,
        "delta_interaction_l2": i_norm,
        "delta_joint_l2": joint_norm,
        "delta_k_relative_to_gold_output": k_norm / denominator,
        "delta_v_relative_to_gold_output": v_norm / denominator,
        "delta_interaction_relative_to_gold_output": i_norm / denominator,
        "delta_joint_relative_to_gold_output": joint_norm / denominator,
        "log_v_to_k_l2_ratio": math.log((v_norm + EPSILON) / (k_norm + EPSILON)),
        "decomposition_residual_l2": residual_norm,
        "decomposition_residual_relative_to_joint": residual_norm
        / residual_denominator,
    }


def _rotate_half(torch: Any, tensor: Any) -> Any:
    first, second = tensor.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


class _BoundaryCollector:
    """Capture only one-token Llama attention calls and remove hooks eagerly."""

    def __init__(self, torch: Any, model: Any) -> None:
        self.torch = torch
        self.model = model
        self.records: dict[int, dict[str, Any]] = {}
        self.handles: list[Any] = []

    def __enter__(self) -> "_BoundaryCollector":
        for layer_index, decoder_layer in enumerate(self.model.model.layers):
            module = decoder_layer.self_attn

            def pre_hook(
                current: Any,
                args: tuple[Any, ...],
                kwargs: dict[str, Any],
                *,
                index: int = layer_index,
            ) -> None:
                if index in self.records:
                    raise RuntimeError("E7 boundary attention layer executed twice")
                hidden = kwargs.get("hidden_states", args[0] if args else None)
                position_embeddings = kwargs.get("position_embeddings")
                if (
                    hidden is None
                    or position_embeddings is None
                    or hidden.shape[1] != 1
                ):
                    raise RuntimeError(
                        "E7 hooks may capture only one-token boundary calls"
                    )
                input_shape = hidden.shape[:-1]
                query = (
                    current.q_proj(hidden)
                    .view(*input_shape, -1, int(current.head_dim))
                    .transpose(1, 2)
                )
                cos, sin = position_embeddings
                query = query * cos.unsqueeze(1) + _rotate_half(
                    self.torch, query
                ) * sin.unsqueeze(1)
                mask = kwargs.get("attention_mask")
                self.records[index] = {
                    "query": query.detach().clone(),
                    "attention_mask": None if mask is None else mask.detach().clone(),
                }

            def post_hook(
                current: Any,
                args: tuple[Any, ...],
                kwargs: dict[str, Any],
                output: Any,
                *,
                index: int = layer_index,
            ) -> None:
                if not isinstance(output, tuple) or len(output) != 2:
                    raise RuntimeError("E7 eager attention output schema differs")
                projected, weights = output
                if weights is None:
                    raise RuntimeError(
                        "E7 eager boundary call returned no attention weights"
                    )
                self.records[index]["projected_output"] = projected.detach().clone()
                self.records[index]["attention_weights"] = weights.detach().clone()

            self.handles.append(
                module.register_forward_pre_hook(pre_hook, with_kwargs=True)
            )
            self.handles.append(
                module.register_forward_hook(post_hook, with_kwargs=True)
            )
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        if exc_type is None and set(self.records) != set(range(EXPECTED_LAYERS)):
            raise RuntimeError("E7 boundary hooks did not capture all layers")


def _runtime_imports() -> dict[str, Any]:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    import torch
    import transformers
    import numpy
    import pyarrow
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import e1_oracle_benchmark as e1
    import e4_wikitext_replay as e4
    import e5_failure_anatomy as e5
    from direct_kv.hf_qwen import (
        cache_sequence_length,
        clone_dynamic_cache,
        dynamic_cache_to_tensors,
    )
    from direct_kv.hf_rope import native_rotary_cos_sin, rotary_family

    return {
        "torch": torch,
        "transformers": transformers,
        "numpy": numpy,
        "pyarrow": pyarrow,
        "AutoModelForCausalLM": AutoModelForCausalLM,
        "AutoTokenizer": AutoTokenizer,
        "e1": e1,
        "e4": e4,
        "e5": e5,
        "cache_sequence_length": cache_sequence_length,
        "clone_dynamic_cache": clone_dynamic_cache,
        "dynamic_cache_to_tensors": dynamic_cache_to_tensors,
        "native_rotary_cos_sin": native_rotary_cos_sin,
        "rotary_family": rotary_family,
    }


def _full_anchor_tensors(
    torch: Any,
    prefix_layers: Sequence[tuple[Any, Any]],
    mapped_segment: Sequence[tuple[Any, Any]],
    boundary_cache_layers: Sequence[tuple[Any, Any]],
    *,
    layer_index: int,
) -> tuple[Any, Any]:
    prefix_key, prefix_value = prefix_layers[layer_index]
    mapped_key, mapped_value = mapped_segment[layer_index]
    boundary_key, boundary_value = boundary_cache_layers[layer_index]
    keys = torch.cat(
        (
            prefix_key[..., :N_TOKENS, :],
            mapped_key,
            boundary_key[..., BOUNDARY_POSITION : BOUNDARY_POSITION + 1, :],
        ),
        dim=-2,
    )
    values = torch.cat(
        (
            prefix_value[..., :N_TOKENS, :],
            mapped_value,
            boundary_value[..., BOUNDARY_POSITION : BOUNDARY_POSITION + 1, :],
        ),
        dim=-2,
    )
    if keys.shape[-2] != TOTAL_BOUNDARY_KEYS or values.shape != keys.shape:
        raise RuntimeError("E7 full attention support differs")
    return keys, values


def _load_bound_e5_case(entry: Mapping[str, Any]) -> dict[str, Any]:
    evidence = entry["e5_case"]
    path = PROJECT_ROOT / str(evidence["path"])
    if canonicalized_sha256_file(path) != evidence["sha256"]:
        raise RuntimeError(f"frozen E5 case changed: {entry['sample_id']}")
    payload = _load_json(path)
    if (
        payload.get("case_id") != evidence["case_id"]
        or payload.get("sample_id") != entry["sample_id"]
        or payload.get("status") != "complete"
    ):
        raise RuntimeError("bound E5 case identity differs")
    return payload


def _segment_unchanged(
    torch: Any,
    actual: Sequence[tuple[Any, Any]],
    snapshot: Sequence[tuple[Any, Any]],
) -> bool:
    return all(
        bool(torch.equal(left, right))
        for actual_pair, snapshot_pair in zip(actual, snapshot, strict=True)
        for left, right in zip(actual_pair, snapshot_pair, strict=True)
    )


def _anchor_layer_diagnostics(
    runtime: Mapping[str, Any],
    model: Any,
    collector: _BoundaryCollector,
    prefix_layers: Sequence[tuple[Any, Any]],
    raw_segment: Sequence[tuple[Any, Any]],
    gold_segment: Sequence[tuple[Any, Any]],
    boundary_layers: Sequence[tuple[Any, Any]],
    *,
    anchor: str,
) -> tuple[list[dict[str, Any]], dict[str, bool]]:
    if anchor not in QUERY_ANCHORS:
        raise ValueError(f"unknown E7 query anchor: {anchor}")
    torch = runtime["torch"]
    layers: list[dict[str, Any]] = []
    all_attention_exact = True
    all_output_exact = True
    all_probability_gates = True
    all_decomposition_gates = True
    for layer_index in range(EXPECTED_LAYERS):
        module = model.model.layers[layer_index].self_attn
        capture = collector.records[layer_index]
        query = capture["query"]
        mask = capture["attention_mask"]
        captured_weights = capture["attention_weights"]
        captured_output = capture["projected_output"]
        gold_keys, gold_values = _full_anchor_tensors(
            torch,
            prefix_layers,
            gold_segment,
            boundary_layers,
            layer_index=layer_index,
        )
        raw_keys, raw_values = _full_anchor_tensors(
            torch,
            prefix_layers,
            raw_segment,
            boundary_layers,
            layer_index=layer_index,
        )
        manual_gold_weights = _attention_probabilities(
            torch, module, query, gold_keys, mask
        )
        raw_weights = _attention_probabilities(torch, module, query, raw_keys, mask)
        natural_weights, natural_values = _natural_anchor_cell(
            anchor,
            manual_gold_weights,
            raw_weights,
            gold_values,
            raw_values,
        )
        attention_exact = bool(torch.equal(natural_weights, captured_weights))
        manual_natural_output = _project_attention_exec(
            torch, module, natural_weights, natural_values
        )
        output_exact = bool(torch.equal(manual_natural_output, captured_output))
        probability_gate = all(
            bool(torch.isfinite(weights).all().item())
            and not bool((weights < 0).any().item())
            and bool(
                torch.allclose(
                    weights.to(torch.float32).sum(dim=-1),
                    torch.ones_like(weights[..., 0], dtype=torch.float32),
                    rtol=0.0,
                    atol=5e-3,
                )
            )
            for weights in (manual_gold_weights, raw_weights)
        )
        distributions = _distribution_metrics(torch, manual_gold_weights, raw_weights)
        effects = _effect_metrics(
            torch,
            module,
            manual_gold_weights,
            raw_weights,
            gold_values,
            raw_values,
        )
        residual_relative = effects["decomposition_residual_relative_to_joint"]
        residual_absolute = effects["decomposition_residual_l2"]
        joint_norm = effects["delta_joint_l2"]
        decomposition_gate = (
            residual_relative <= DECOMPOSITION_RELATIVE_TOLERANCE
            if joint_norm > EPSILON
            else residual_absolute <= DECOMPOSITION_RELATIVE_TOLERANCE
        )
        all_attention_exact = all_attention_exact and attention_exact
        all_output_exact = all_output_exact and output_exact
        all_probability_gates = all_probability_gates and probability_gate
        all_decomposition_gates = all_decomposition_gates and decomposition_gate
        layers.append(
            {
                "layer": layer_index,
                "attention": distributions,
                "effects": effects,
                "correctness": {
                    "manual_natural_attention_weights_exact": attention_exact,
                    "manual_natural_projected_output_exact": output_exact,
                    "probabilities_finite_nonnegative_normalized": probability_gate,
                    "decomposition_residual_within_tolerance": decomposition_gate,
                },
            }
        )
    return layers, {
        "manual_natural_attention_weights_exact_all_layers": all_attention_exact,
        "manual_natural_projected_output_exact_all_layers": all_output_exact,
        "probabilities_finite_nonnegative_normalized_all_layers": all_probability_gates,
        "decomposition_residual_within_tolerance_all_layers": all_decomposition_gates,
    }


def run_one_case(
    runtime: Mapping[str, Any],
    model: Any,
    sample_manifest: Mapping[str, Any],
    token_stream: Sequence[int],
    entry: Mapping[str, Any],
    *,
    run_fingerprint: str,
    shard_index: int,
    logit_kwargs: Mapping[str, int],
) -> dict[str, Any]:
    torch = runtime["torch"]
    e1 = runtime["e1"]
    e4 = runtime["e4"]
    e5 = runtime["e5"]
    clone_cache = runtime["clone_dynamic_cache"]
    started = time.perf_counter()

    sample = e4.find_sample(sample_manifest, entry["sample_id"])
    rebuilt = e4.reconstruct_regime_tokens(token_stream, sample, PRIMARY_REGIME)
    prefix_ids = torch.tensor(
        [rebuilt["target_prefix"]], device="cuda:0", dtype=torch.long
    )
    span_ids = torch.tensor([rebuilt["A"]], device="cuda:0", dtype=torch.long)
    boundary_ids = span_ids[:, -1:]

    prefix_output = model(input_ids=prefix_ids, use_cache=True, **dict(logit_kwargs))
    prefix_cache = prefix_output.past_key_values
    if runtime["cache_sequence_length"](prefix_cache) != N_TOKENS:
        raise RuntimeError("E7 prefix-cache length differs")
    prefix_layers = e1._extract_prefix_layers(prefix_cache)  # pylint: disable=protected-access
    pf_body = model(
        input_ids=span_ids[:, :-1],
        past_key_values=clone_cache(prefix_cache),
        use_cache=True,
        **dict(logit_kwargs),
    )
    gold_segment = e5._slice_segment(  # pylint: disable=protected-access
        pf_body.past_key_values, N_TOKENS, N_TOKENS + MAPPED_TOKENS
    )
    raw_segment = e1._map_source_segment(  # pylint: disable=protected-access
        model=model,
        source_layers=prefix_layers,
        source_start=SOURCE_START,
        target_start=N_TOKENS,
        length=MAPPED_TOKENS,
        qwen2_rotary_cos_sin=runtime["native_rotary_cos_sin"],
        remap_post_rope_keys=e4.remap_post_rope_keys,
        finish_phase=lambda _name: None,
    )
    raw_snapshot = tuple((key.clone(), value.clone()) for key, value in raw_segment)
    gold_snapshot = tuple((key.clone(), value.clone()) for key, value in gold_segment)

    with _BoundaryCollector(torch, model) as gold_collector:
        gold_output = model(
            input_ids=boundary_ids,
            past_key_values=clone_cache(pf_body.past_key_values),
            use_cache=True,
            **dict(logit_kwargs),
        )
    raw_cache = e5._append_segment(  # pylint: disable=protected-access
        prefix_cache, raw_segment
    )
    with _BoundaryCollector(torch, model) as raw_collector:
        raw_output = model(
            input_ids=boundary_ids,
            past_key_values=raw_cache,
            use_cache=True,
            **dict(logit_kwargs),
        )
    gold_boundary_layers = runtime["dynamic_cache_to_tensors"](
        gold_output.past_key_values
    )
    raw_boundary_layers = runtime["dynamic_cache_to_tensors"](
        raw_output.past_key_values
    )

    gold_layers, gold_gates = _anchor_layer_diagnostics(
        runtime,
        model,
        gold_collector,
        prefix_layers,
        raw_segment,
        gold_segment,
        gold_boundary_layers,
        anchor="gold",
    )
    raw_layers, raw_gates = _anchor_layer_diagnostics(
        runtime,
        model,
        raw_collector,
        prefix_layers,
        raw_segment,
        gold_segment,
        raw_boundary_layers,
        anchor="raw",
    )
    state_errors = []
    for layer_index, (raw_pair, gold_pair) in enumerate(
        zip(raw_segment, gold_segment, strict=True)
    ):
        state_errors.append(
            {
                "layer": layer_index,
                "key": _tensor_error_summary(torch, raw_pair[0], gold_pair[0]),
                "value": _tensor_error_summary(torch, raw_pair[1], gold_pair[1]),
            }
        )

    parent = _load_bound_e5_case(entry)
    parent_raw = parent["paths"]["tx_raw"]
    current_logits = e5._safe_logits_metrics(  # pylint: disable=protected-access
        raw_output.logits[:, -1, :], gold_output.logits[:, -1, :]
    )
    current_cache = e5._boundary_cache_metrics(  # pylint: disable=protected-access
        raw_output.past_key_values,
        gold_output.past_key_values,
        BOUNDARY_POSITION,
    )
    logits_exact = current_logits == parent_raw["boundary_logits_vs_pf_split"]
    cache_exact = current_cache == parent_raw["boundary_cache_vs_pf_split"]
    unchanged = _segment_unchanged(
        torch, raw_segment, raw_snapshot
    ) and _segment_unchanged(torch, gold_segment, gold_snapshot)
    all_gates = (
        logits_exact
        and cache_exact
        and unchanged
        and all(gold_gates.values())
        and all(raw_gates.values())
    )
    if not all_gates:
        raise RuntimeError("E7 case failed a frozen correctness gate")

    payload = {
        "schema_version": CASE_SCHEMA_VERSION,
        "status": "complete",
        "case_id": entry["case_id"],
        "sample_id": entry["sample_id"],
        "global_index": entry["global_index"],
        "content_seed": entry["content_seed"],
        "regime": PRIMARY_REGIME,
        "n": N_TOKENS,
        "l": L_TOKENS,
        "mapped_tokens": MAPPED_TOKENS,
        "boundary_position": BOUNDARY_POSITION,
        "run_fingerprint": run_fingerprint,
        "protocol_sha256": PROTOCOL_SHA256,
        "shard": {"index": shard_index, "count": NUM_SHARDS},
        "token_hashes": entry["token_hashes"],
        "e5_case": entry["e5_case"],
        "designed_after_e6_outcomes_known": True,
        "axes_selected_after_e5_component_outcome": True,
        "conditional_same_case_mechanistic_followup": True,
        "selection_adjusted_confirmatory_inference": False,
        "e6_outcomes_used_to_select_layers_heads_cases_or_metrics": False,
        "fixed_query_local_operator_diagnostic_not_a_model_path_or_repair": True,
        "query_anchor_order": list(QUERY_ANCHORS),
        "mapped_state_errors": state_errors,
        "anchors": {
            "gold": {"role": "primary_recipient_prefix_query", "layers": gold_layers},
            "raw": {"role": "secondary_raw_query_sensitivity", "layers": raw_layers},
        },
        "correctness_gates": {
            "fresh_raw_boundary_logits_exact_e5": logits_exact,
            "fresh_raw_boundary_cache_exact_e5": cache_exact,
            "raw_and_gold_segments_unchanged": unchanged,
            "gold_anchor": gold_gates,
            "raw_anchor": raw_gates,
            "all_passed": all_gates,
        },
        "e5_raw_boundary_anchor": {
            "fresh_logits_canonical_sha256": canonical_sha256(current_logits),
            "parent_logits_canonical_sha256": canonical_sha256(
                parent_raw["boundary_logits_vs_pf_split"]
            ),
            "fresh_cache_canonical_sha256": canonical_sha256(current_cache),
            "parent_cache_canonical_sha256": canonical_sha256(
                parent_raw["boundary_cache_vs_pf_split"]
            ),
        },
        "instrumented_wall_seconds_not_a_performance_metric": float(
            time.perf_counter() - started
        ),
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
        "completed_at": utc_now(),
    }
    assert_public_payload(payload)
    del (
        prefix_output,
        prefix_cache,
        prefix_layers,
        pf_body,
        gold_output,
        raw_output,
        raw_cache,
        gold_boundary_layers,
        raw_boundary_layers,
        prefix_ids,
        span_ids,
        boundary_ids,
    )
    gc.collect()
    torch.cuda.empty_cache()
    return payload


def _validate_tensor_error(value: Any, *, name: str) -> None:
    expected = {
        "shape",
        "dtype",
        "max_abs",
        "mean_abs",
        "relative_l2",
        "actual_finite",
        "expected_finite",
    }
    if not isinstance(value, Mapping) or set(value) != expected:
        raise RuntimeError(f"{name} tensor-error schema differs")
    if value["shape"] != [1, EXPECTED_KV_HEADS, MAPPED_TOKENS, EXPECTED_HEAD_DIM]:
        raise RuntimeError(f"{name} tensor shape differs")
    if value["dtype"] != "torch.bfloat16":
        raise RuntimeError(f"{name} tensor dtype differs")
    if value["actual_finite"] is not True or value["expected_finite"] is not True:
        raise RuntimeError(f"{name} tensor finiteness gate failed")
    for metric in ("max_abs", "mean_abs", "relative_l2"):
        _require_finite_number(value[metric], name=f"{name}.{metric}", minimum=0.0)


def _validate_attention_metrics(value: Any, *, name: str) -> None:
    expected = {
        "full_js_nats_by_head",
        "full_js_over_ln2_by_head",
        "full_tv_by_head",
        "mapped_gold_mass_by_head",
        "mapped_raw_mass_by_head",
        "mapped_abs_mass_delta_by_head",
        "mapped_conditional_js_nats_by_head",
    }
    if not isinstance(value, Mapping) or set(value) != expected:
        raise RuntimeError(f"{name} attention-metric schema differs")
    js = _require_numeric_vector(
        value["full_js_nats_by_head"],
        name=f"{name}.js",
        length=EXPECTED_QUERY_HEADS,
        minimum=0.0,
        maximum=math.log(2.0) + 1e-12,
    )
    normalized = _require_numeric_vector(
        value["full_js_over_ln2_by_head"],
        name=f"{name}.normalized_js",
        length=EXPECTED_QUERY_HEADS,
        minimum=0.0,
        maximum=1.0 + 1e-12,
    )
    for actual, source in zip(normalized, js, strict=True):
        if not math.isclose(
            actual, source / math.log(2.0), rel_tol=1e-12, abs_tol=1e-12
        ):
            raise RuntimeError(f"{name} normalized JS is inconsistent")
    vectors = {}
    for key in (
        "full_tv_by_head",
        "mapped_gold_mass_by_head",
        "mapped_raw_mass_by_head",
        "mapped_abs_mass_delta_by_head",
    ):
        vectors[key] = _require_numeric_vector(
            value[key],
            name=f"{name}.{key}",
            length=EXPECTED_QUERY_HEADS,
            minimum=0.0,
            maximum=1.0 + 1e-12,
        )
    for gold_mass, raw_mass, delta in zip(
        vectors["mapped_gold_mass_by_head"],
        vectors["mapped_raw_mass_by_head"],
        vectors["mapped_abs_mass_delta_by_head"],
        strict=True,
    ):
        if gold_mass <= 0.0 or raw_mass <= 0.0:
            raise RuntimeError(f"{name} mapped attention mass is zero")
        if not math.isclose(
            delta, abs(gold_mass - raw_mass), rel_tol=1e-12, abs_tol=1e-12
        ):
            raise RuntimeError(f"{name} mapped mass delta is inconsistent")
    _require_numeric_vector(
        value["mapped_conditional_js_nats_by_head"],
        name=f"{name}.conditional_js",
        length=EXPECTED_QUERY_HEADS,
        minimum=0.0,
        maximum=math.log(2.0) + 1e-12,
    )


def _validate_effect_metrics(value: Any, *, name: str) -> None:
    expected = {
        "gold_output_l2",
        "delta_k_l2",
        "delta_v_l2",
        "delta_interaction_l2",
        "delta_joint_l2",
        "delta_k_relative_to_gold_output",
        "delta_v_relative_to_gold_output",
        "delta_interaction_relative_to_gold_output",
        "delta_joint_relative_to_gold_output",
        "log_v_to_k_l2_ratio",
        "decomposition_residual_l2",
        "decomposition_residual_relative_to_joint",
    }
    if not isinstance(value, Mapping) or set(value) != expected:
        raise RuntimeError(f"{name} effect schema differs")
    for key in expected - {"log_v_to_k_l2_ratio"}:
        _require_finite_number(value[key], name=f"{name}.{key}", minimum=0.0)
    _require_finite_number(
        value["log_v_to_k_l2_ratio"], name=f"{name}.log_v_to_k_l2_ratio"
    )
    gold_norm = float(value["gold_output_l2"])
    denominator = max(gold_norm, EPSILON)
    pairs = {
        "delta_k_relative_to_gold_output": "delta_k_l2",
        "delta_v_relative_to_gold_output": "delta_v_l2",
        "delta_interaction_relative_to_gold_output": "delta_interaction_l2",
        "delta_joint_relative_to_gold_output": "delta_joint_l2",
    }
    for relative, absolute in pairs.items():
        expected_value = float(value[absolute]) / denominator
        if not math.isclose(
            float(value[relative]), expected_value, rel_tol=1e-12, abs_tol=1e-12
        ):
            raise RuntimeError(f"{name}.{relative} is inconsistent")
    expected_log = math.log(
        (float(value["delta_v_l2"]) + EPSILON) / (float(value["delta_k_l2"]) + EPSILON)
    )
    if not math.isclose(
        float(value["log_v_to_k_l2_ratio"]), expected_log, rel_tol=1e-12, abs_tol=1e-12
    ):
        raise RuntimeError(f"{name} V/K log ratio is inconsistent")
    joint = float(value["delta_joint_l2"])
    residual = float(value["decomposition_residual_l2"])
    expected_relative = residual / max(joint, EPSILON)
    if not math.isclose(
        float(value["decomposition_residual_relative_to_joint"]),
        expected_relative,
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        raise RuntimeError(f"{name} decomposition residual is inconsistent")


def _validate_anchor(value: Any, *, anchor: str) -> None:
    expected_role = (
        "primary_recipient_prefix_query"
        if anchor == "gold"
        else "secondary_raw_query_sensitivity"
    )
    if not isinstance(value, Mapping) or set(value) != {"role", "layers"}:
        raise RuntimeError(f"E7 {anchor} anchor schema differs")
    if value["role"] != expected_role:
        raise RuntimeError(f"E7 {anchor} anchor role differs")
    layers = value["layers"]
    if not isinstance(layers, list) or len(layers) != EXPECTED_LAYERS:
        raise RuntimeError(f"E7 {anchor} must contain all layers")
    for layer_index, layer in enumerate(layers):
        if not isinstance(layer, Mapping) or set(layer) != {
            "layer",
            "attention",
            "effects",
            "correctness",
        }:
            raise RuntimeError(f"E7 {anchor} layer schema differs")
        if layer["layer"] != layer_index:
            raise RuntimeError(f"E7 {anchor} layer order differs")
        _validate_attention_metrics(
            layer["attention"], name=f"anchors.{anchor}.layer{layer_index}"
        )
        _validate_effect_metrics(
            layer["effects"], name=f"anchors.{anchor}.layer{layer_index}"
        )
        correctness = layer["correctness"]
        expected_correctness = {
            "manual_natural_attention_weights_exact",
            "manual_natural_projected_output_exact",
            "probabilities_finite_nonnegative_normalized",
            "decomposition_residual_within_tolerance",
        }
        if (
            not isinstance(correctness, Mapping)
            or set(correctness) != expected_correctness
            or any(correctness[key] is not True for key in expected_correctness)
        ):
            raise RuntimeError(f"E7 {anchor} layer correctness gate failed")
        effect = layer["effects"]
        residual_pass = (
            effect["decomposition_residual_relative_to_joint"]
            <= DECOMPOSITION_RELATIVE_TOLERANCE
            if effect["delta_joint_l2"] > EPSILON
            else effect["decomposition_residual_l2"] <= DECOMPOSITION_RELATIVE_TOLERANCE
        )
        if not residual_pass:
            raise RuntimeError(f"E7 {anchor} layer decomposition exceeds tolerance")


def validate_existing_case(
    payload: Mapping[str, Any],
    entry: Mapping[str, Any],
    *,
    run_fingerprint: str,
    shard_index: int,
) -> None:
    expected_identity = {
        "schema_version": CASE_SCHEMA_VERSION,
        "status": "complete",
        "case_id": entry["case_id"],
        "sample_id": entry["sample_id"],
        "global_index": entry["global_index"],
        "content_seed": entry["content_seed"],
        "regime": PRIMARY_REGIME,
        "n": N_TOKENS,
        "l": L_TOKENS,
        "mapped_tokens": MAPPED_TOKENS,
        "boundary_position": BOUNDARY_POSITION,
        "run_fingerprint": run_fingerprint,
        "protocol_sha256": PROTOCOL_SHA256,
        "shard": {"index": shard_index, "count": NUM_SHARDS},
        "token_hashes": entry["token_hashes"],
        "e5_case": entry["e5_case"],
        "designed_after_e6_outcomes_known": True,
        "axes_selected_after_e5_component_outcome": True,
        "conditional_same_case_mechanistic_followup": True,
        "selection_adjusted_confirmatory_inference": False,
        "e6_outcomes_used_to_select_layers_heads_cases_or_metrics": False,
        "fixed_query_local_operator_diagnostic_not_a_model_path_or_repair": True,
        "query_anchor_order": list(QUERY_ANCHORS),
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
    }
    for key, expected in expected_identity.items():
        if payload.get(key) != expected:
            raise RuntimeError(f"existing E7 case identity differs: {key}")
    allowed = set(expected_identity) | {
        "mapped_state_errors",
        "anchors",
        "correctness_gates",
        "e5_raw_boundary_anchor",
        "instrumented_wall_seconds_not_a_performance_metric",
        "completed_at",
    }
    if set(payload) != allowed:
        raise RuntimeError("existing E7 case top-level schema differs")
    parse_utc_timestamp(payload.get("completed_at"), name="case.completed_at")
    _require_finite_number(
        payload.get("instrumented_wall_seconds_not_a_performance_metric"),
        name="case.wall_seconds",
        minimum=0.0,
    )
    state_errors = payload.get("mapped_state_errors")
    if not isinstance(state_errors, list) or len(state_errors) != EXPECTED_LAYERS:
        raise RuntimeError("E7 mapped-state error layers differ")
    for layer_index, row in enumerate(state_errors):
        if (
            not isinstance(row, Mapping)
            or set(row) != {"layer", "key", "value"}
            or row["layer"] != layer_index
        ):
            raise RuntimeError("E7 mapped-state error schema differs")
        _validate_tensor_error(row["key"], name=f"state.layer{layer_index}.key")
        _validate_tensor_error(row["value"], name=f"state.layer{layer_index}.value")
    anchors = payload.get("anchors")
    if not isinstance(anchors, Mapping) or list(anchors) != list(QUERY_ANCHORS):
        raise RuntimeError("E7 query-anchor grid differs")
    for anchor in QUERY_ANCHORS:
        _validate_anchor(anchors[anchor], anchor=anchor)
    gates = payload.get("correctness_gates")
    expected_gate_keys = {
        "fresh_raw_boundary_logits_exact_e5",
        "fresh_raw_boundary_cache_exact_e5",
        "raw_and_gold_segments_unchanged",
        "gold_anchor",
        "raw_anchor",
        "all_passed",
    }
    if not isinstance(gates, Mapping) or set(gates) != expected_gate_keys:
        raise RuntimeError("E7 case correctness-gate schema differs")
    anchor_gate_keys = {
        "manual_natural_attention_weights_exact_all_layers",
        "manual_natural_projected_output_exact_all_layers",
        "probabilities_finite_nonnegative_normalized_all_layers",
        "decomposition_residual_within_tolerance_all_layers",
    }
    for key in ("gold_anchor", "raw_anchor"):
        if (
            not isinstance(gates[key], Mapping)
            or set(gates[key]) != anchor_gate_keys
            or any(gates[key][item] is not True for item in anchor_gate_keys)
        ):
            raise RuntimeError(f"E7 {key} aggregate gates failed")
    for key in expected_gate_keys - {"gold_anchor", "raw_anchor"}:
        if gates[key] is not True:
            raise RuntimeError(f"E7 correctness gate failed: {key}")
    parent_anchor = payload.get("e5_raw_boundary_anchor")
    anchor_keys = {
        "fresh_logits_canonical_sha256",
        "parent_logits_canonical_sha256",
        "fresh_cache_canonical_sha256",
        "parent_cache_canonical_sha256",
    }
    if not isinstance(parent_anchor, Mapping) or set(parent_anchor) != anchor_keys:
        raise RuntimeError("E7 E5 anchor schema differs")
    for key in anchor_keys:
        _validate_sha256(parent_anchor[key], name=f"e5_anchor.{key}")
    if (
        parent_anchor["fresh_logits_canonical_sha256"]
        != parent_anchor["parent_logits_canonical_sha256"]
        or parent_anchor["fresh_cache_canonical_sha256"]
        != parent_anchor["parent_cache_canonical_sha256"]
    ):
        raise RuntimeError("E7 fresh boundary anchor differs from E5")
    parent = _load_bound_e5_case(entry)
    parent_raw = parent["paths"]["tx_raw"]
    if parent_anchor["parent_logits_canonical_sha256"] != canonical_sha256(
        parent_raw["boundary_logits_vs_pf_split"]
    ) or parent_anchor["parent_cache_canonical_sha256"] != canonical_sha256(
        parent_raw["boundary_cache_vs_pf_split"]
    ):
        raise RuntimeError("E7 stored parent scientific anchor differs physically")
    assert_public_payload(payload)


def public_evidence_path(output_root: Path, path: Path) -> str:
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.relative_to(output_root).as_posix()


def _resolve_public_path(output_root: Path, public_path: str) -> Path:
    if public_path.startswith("results/"):
        return (PROJECT_ROOT / public_path).resolve()
    return (output_root / public_path).resolve()


def _validate_runtime_evidence(
    runtime: Any,
    *,
    manifest_path: Path,
    shard_index: int,
) -> None:
    expected_keys = {
        "python",
        "torch",
        "transformers",
        "numpy",
        "pyarrow",
        "cuda_runtime",
        "visible_gpu",
        "physical_gpu_index",
        "cuda_visible_devices",
        "cublas_workspace_config",
        "last_logit_forward_kwarg",
        "manifest_sha256",
        "complete_environment_freeze_sha256",
        "gpu_guard_preflight",
    }
    if not isinstance(runtime, Mapping) or set(runtime) != expected_keys:
        raise RuntimeError("E7 shard runtime schema differs")
    exact = {
        "torch": EXPECTED_TORCH_VERSION,
        "transformers": EXPECTED_TRANSFORMERS_VERSION,
        "numpy": EXPECTED_NUMPY_VERSION,
        "pyarrow": EXPECTED_PYARROW_VERSION,
        "cuda_runtime": EXPECTED_CUDA_RUNTIME,
        "physical_gpu_index": shard_index,
        "cuda_visible_devices": str(shard_index),
        "cublas_workspace_config": EXPECTED_CUBLAS_WORKSPACE_CONFIG,
        "last_logit_forward_kwarg": "logits_to_keep",
        "manifest_sha256": canonicalized_sha256_file(manifest_path),
        "complete_environment_freeze_sha256": POSTRUN_FREEZE_SHA256,
    }
    for key, expected in exact.items():
        if runtime.get(key) != expected:
            raise RuntimeError(f"E7 shard runtime identity differs: {key}")
    if not isinstance(runtime.get("python"), str) or not runtime["python"].startswith(
        "3.12.3 "
    ):
        raise RuntimeError("E7 shard Python runtime differs")
    if runtime.get("visible_gpu") != (
        "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition"
    ):
        raise RuntimeError("E7 shard GPU identity differs")
    preflight = runtime.get("gpu_guard_preflight")
    if not isinstance(preflight, Mapping) or set(preflight) != {"path", "sha256"}:
        raise RuntimeError("E7 shard GPU preflight schema differs")
    preflight_path = PROJECT_ROOT / str(preflight["path"])
    if (
        not str(preflight["path"]).startswith("results/environment/remote/preflight/")
        or not str(preflight["path"]).endswith(f"_gpu{shard_index}.txt")
        or not preflight_path.is_file()
    ):
        raise RuntimeError("E7 shard GPU preflight path differs")
    digest = _validate_sha256(preflight["sha256"], name="preflight.sha256")
    if canonicalized_sha256_file(preflight_path) != digest:
        raise RuntimeError("E7 shard GPU preflight physical hash differs")
    text = preflight_path.read_text(encoding="utf-8")
    if (
        f"selected_physical_gpu={shard_index}" not in text
        or "preexisting_compute_process_count=0" not in text
    ):
        raise RuntimeError("E7 shard GPU preflight idle gate differs")


def _validate_shard_manifest(
    value: Mapping[str, Any],
    manifest: Mapping[str, Any],
    output_root: Path,
    *,
    shard_index: int,
    allow_running: bool,
    allow_retryable_failures: bool = False,
) -> dict[str, str] | None:
    selected = shard_plan(
        manifest["plan"], shard_index=shard_index, num_shards=NUM_SHARDS
    )
    planned = [str(entry["case_id"]) for entry in selected]
    by_id = {str(entry["case_id"]): entry for entry in selected}
    expected_identity = {
        "schema_version": SHARD_SCHEMA_VERSION,
        "run_fingerprint": manifest["run_fingerprint"],
        "shard_index": shard_index,
        "num_shards": NUM_SHARDS,
        "planned_case_ids": planned,
    }
    for key, expected in expected_identity.items():
        if value.get(key) != expected:
            raise RuntimeError(f"E7 shard identity differs: {key}")
    base_keys = {
        *expected_identity,
        "status",
        "completed_cases",
        "resume_skipped_cases",
        "failures",
        "failure_history",
        "attempt_index",
        "attempt_history",
        "runtime",
        "started_at",
        "attempt_started_at",
    }
    optional = {
        "resumed_from_shard_sha256",
        "prior_recorded_case_hashes",
        "completed_at",
        "attempt_finished_at",
    }
    if set(value) - base_keys - optional or not base_keys <= set(value):
        raise RuntimeError("E7 shard top-level schema differs")
    prepared_at = parse_utc_timestamp(
        manifest.get("prepared_at"), name="manifest.prepared_at"
    )
    started_at = parse_utc_timestamp(value.get("started_at"), name="shard.started_at")
    attempt_started = parse_utc_timestamp(
        value.get("attempt_started_at"), name="shard.attempt_started_at"
    )
    if started_at < prepared_at or attempt_started < started_at:
        raise RuntimeError("E7 shard chronology differs")
    completed_at = (
        parse_utc_timestamp(value["completed_at"], name="shard.completed_at")
        if "completed_at" in value
        else None
    )
    attempt_finished = (
        parse_utc_timestamp(
            value["attempt_finished_at"], name="shard.attempt_finished_at"
        )
        if "attempt_finished_at" in value
        else None
    )
    if completed_at is not None and completed_at < attempt_started:
        raise RuntimeError("E7 shard completed before its current attempt")
    if attempt_finished is not None and attempt_finished < attempt_started:
        raise RuntimeError("E7 shard attempt finished before it started")
    attempt_index = value.get("attempt_index")
    if (
        isinstance(attempt_index, bool)
        or not isinstance(attempt_index, int)
        or attempt_index < 0
    ):
        raise RuntimeError("E7 shard attempt index differs")
    _validate_runtime_evidence(
        value.get("runtime"),
        manifest_path=output_root / "manifest.json",
        shard_index=shard_index,
    )

    attempt_history = value.get("attempt_history")
    if not isinstance(attempt_history, list) or len(attempt_history) != attempt_index:
        raise RuntimeError("E7 shard attempt history differs")
    for expected_attempt, record in enumerate(attempt_history):
        if not isinstance(record, Mapping) or set(record) != {
            "attempt_index",
            "status",
            "path",
            "sha256",
        }:
            raise RuntimeError("E7 attempt-history schema differs")
        if record["attempt_index"] != expected_attempt or record["status"] not in {
            "running",
            "retryable_failed",
        }:
            raise RuntimeError("E7 attempt-history identity differs")
        archive = (
            output_root
            / "shards/history"
            / f"shard-{shard_index:03d}"
            / f"attempt-{expected_attempt:03d}.json"
        )
        if record["path"] != public_evidence_path(output_root, archive):
            raise RuntimeError("E7 attempt-history path differs")
        digest = _validate_sha256(record["sha256"], name="attempt_history.sha256")
        if not archive.is_file() or canonicalized_sha256_file(archive) != digest:
            raise RuntimeError("E7 archived attempt differs physically")
        archived = _load_json(archive)
        if (
            archived.get("attempt_index") != expected_attempt
            or archived.get("status") != record["status"]
            or archived.get("run_fingerprint") != manifest["run_fingerprint"]
        ):
            raise RuntimeError("E7 archived attempt identity differs")
    if attempt_index == 0:
        if (
            "resumed_from_shard_sha256" in value
            or "prior_recorded_case_hashes" in value
        ):
            raise RuntimeError("initial E7 attempt claims resume evidence")
    else:
        if value.get("resumed_from_shard_sha256") != attempt_history[-1]["sha256"]:
            raise RuntimeError("E7 resumed-from hash differs")
        if "prior_recorded_case_hashes" not in value:
            raise RuntimeError("resumed E7 attempt lacks prior evidence")

    complete_records = value.get("completed_cases")
    skipped_records = value.get("resume_skipped_cases")
    if not isinstance(complete_records, list) or not isinstance(skipped_records, list):
        raise RuntimeError("E7 shard successful-case evidence differs")
    case_hashes: dict[str, str] = {}
    seen_by_origin: dict[str, set[str]] = {"complete": set(), "skipped": set()}
    for origin, records in (
        ("complete", complete_records),
        ("skipped", skipped_records),
    ):
        for record in records:
            if not isinstance(record, Mapping) or set(record) != {"case_id", "sha256"}:
                raise RuntimeError("E7 shard case-evidence schema differs")
            case_id = str(record["case_id"])
            if case_id not in by_id or case_id in seen_by_origin[origin]:
                raise RuntimeError("E7 shard case evidence is duplicate or out of plan")
            seen_by_origin[origin].add(case_id)
            digest = _validate_sha256(record["sha256"], name=f"case.{case_id}.sha256")
            if case_id in case_hashes and case_hashes[case_id] != digest:
                raise RuntimeError("E7 shard case hashes conflict")
            case_hashes[case_id] = digest
            path = case_artifact_path(
                output_root, by_id[case_id], shard_index=shard_index
            )
            if not path.is_file() or canonicalized_sha256_file(path) != digest:
                raise RuntimeError("E7 shard case differs physically")
            case = _load_json(path)
            validate_existing_case(
                case,
                by_id[case_id],
                run_fingerprint=str(manifest["run_fingerprint"]),
                shard_index=shard_index,
            )
            case_time = parse_utc_timestamp(
                case.get("completed_at"), name=f"case.{case_id}.completed_at"
            )
            terminal = completed_at or attempt_finished
            if case_time < started_at or (
                terminal is not None and case_time > terminal
            ):
                raise RuntimeError("E7 case timestamp lies outside shard interval")
    if seen_by_origin["complete"] & seen_by_origin["skipped"]:
        raise RuntimeError("E7 complete/resume evidence overlaps")
    prior = value.get("prior_recorded_case_hashes", {})
    if not isinstance(prior, Mapping):
        raise RuntimeError("E7 prior-recorded case evidence differs")
    for case_id, digest_value in prior.items():
        if case_id not in by_id:
            raise RuntimeError("E7 prior-recorded case is out of plan")
        digest = _validate_sha256(digest_value, name=f"prior.{case_id}")
        path = case_artifact_path(output_root, by_id[case_id], shard_index=shard_index)
        if not path.is_file() or canonicalized_sha256_file(path) != digest:
            raise RuntimeError("E7 prior-recorded case differs physically")

    failures = value.get("failures")
    failure_history = value.get("failure_history")
    if not isinstance(failures, list) or not isinstance(failure_history, list):
        raise RuntimeError("E7 failure evidence differs")
    validated_failures: dict[tuple[str, int], dict[str, Any]] = {}
    physical_paths: set[Path] = set()
    for record in failure_history:
        if not isinstance(record, Mapping) or set(record) != {
            "case_id",
            "attempt_index",
            "path",
            "sha256",
        }:
            raise RuntimeError("E7 failure-history schema differs")
        case_id = str(record["case_id"])
        failure_attempt = record["attempt_index"]
        if case_id not in by_id or not isinstance(failure_attempt, int):
            raise RuntimeError("E7 failure history is out of plan")
        path = _resolve_public_path(output_root, str(record["path"]))
        expected_path = (
            case_artifact_path(
                output_root, by_id[case_id], shard_index=shard_index
            ).parent.parent
            / "failures"
            / case_id
            / f"attempt-{failure_attempt:03d}.json"
        ).resolve()
        if path != expected_path:
            raise RuntimeError("E7 failure path differs")
        digest = _validate_sha256(record["sha256"], name="failure.sha256")
        if not path.is_file() or canonicalized_sha256_file(path) != digest:
            raise RuntimeError("E7 failure evidence differs physically")
        failure = _load_json(path)
        expected_failure = {
            "case_id": case_id,
            "attempt_index": failure_attempt,
            "error_type": failure.get("error_type"),
            "sanitized_error_code": "e7_case_execution_failed",
            "contains_decoded_text": False,
            "contains_token_id_arrays": False,
            "failed_at": failure.get("failed_at"),
        }
        if failure != expected_failure or not isinstance(failure["error_type"], str):
            raise RuntimeError("E7 failure payload differs")
        parse_utc_timestamp(failure["failed_at"], name="failure.failed_at")
        key = (case_id, failure_attempt)
        if key in validated_failures:
            raise RuntimeError("E7 failure history duplicates an attempt")
        validated_failures[key] = dict(record)
        physical_paths.add(path)
    expected_physical = set(
        (output_root / f"shard_{shard_index:03d}_of_{NUM_SHARDS:03d}").glob(
            "failures/*/attempt-*.json"
        )
    )
    if {path.resolve() for path in expected_physical} != physical_paths:
        raise RuntimeError("E7 physical failure files differ from immutable history")
    unresolved: set[str] = set()
    for record in failures:
        if not isinstance(record, Mapping):
            raise RuntimeError("E7 unresolved failure differs")
        key = (str(record.get("case_id")), record.get("attempt_index"))
        if validated_failures.get(key) != dict(record) or key[1] != attempt_index:
            raise RuntimeError(
                "E7 unresolved failure is not current immutable evidence"
            )
        if key[0] in unresolved:
            raise RuntimeError("E7 unresolved failure duplicates a case")
        unresolved.add(key[0])

    status = value.get("status")
    allowed = {"complete"}
    if allow_running:
        allowed.add("running")
    if allow_retryable_failures:
        allowed.add("retryable_failed")
    if status not in allowed:
        raise RuntimeError("E7 shard status is not allowed")
    if status == "running":
        if completed_at is not None or attempt_finished is not None:
            raise RuntimeError("running E7 shard has terminal timestamp")
        return None
    if status == "retryable_failed":
        if not failures or attempt_finished is None or completed_at is not None:
            raise RuntimeError("retryable E7 shard terminal evidence differs")
        return None
    if failures or attempt_finished is not None or completed_at is None:
        raise RuntimeError("complete E7 shard terminal evidence differs")
    if set(case_hashes) != set(planned):
        raise RuntimeError("complete E7 shard lacks exact planned cases")
    return case_hashes


def _archive_previous_shard_attempt(
    output_root: Path, shard_path: Path, previous: Mapping[str, Any]
) -> dict[str, Any]:
    attempt_index = int(previous["attempt_index"])
    shard_index = int(previous["shard_index"])
    archive = (
        output_root
        / "shards/history"
        / f"shard-{shard_index:03d}"
        / f"attempt-{attempt_index:03d}.json"
    )
    payload = shard_path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if not archive.exists():
        try:
            atomic_create_bytes(archive, payload)
        except FileExistsError:
            pass
    if canonicalized_sha256_file(archive) != digest:
        raise RuntimeError("E7 archived prior shard attempt differs")
    return {
        "attempt_index": attempt_index,
        "status": previous["status"],
        "path": public_evidence_path(output_root, archive),
        "sha256": digest,
    }


def adopt_orphan_failure_evidence(
    output_root: Path,
    previous: Mapping[str, Any],
    selected: Sequence[Mapping[str, Any]],
    *,
    shard_index: int,
) -> tuple[dict[str, Any], int]:
    """Recover an immutable failure file created just before a shard-state crash."""

    recovered = json.loads(json.dumps(previous))
    if recovered.get("status") != "running":
        return recovered, 0
    attempt_index = recovered.get("attempt_index")
    if isinstance(attempt_index, bool) or not isinstance(attempt_index, int):
        raise RuntimeError("E7 orphan recovery lacks a valid current attempt")
    by_id = {str(entry["case_id"]): entry for entry in selected}
    known = {
        _resolve_public_path(output_root, str(record["path"])).resolve()
        for record in recovered.get("failure_history", [])
    }
    failure_root = (
        output_root / f"shard_{shard_index:03d}_of_{NUM_SHARDS:03d}" / "failures"
    )
    adopted = 0
    for path in sorted(failure_root.glob("*/attempt-*.json")):
        resolved = path.resolve()
        if resolved in known:
            continue
        failure = _load_json(path)
        case_id = str(failure.get("case_id"))
        expected = {
            "case_id": case_id,
            "attempt_index": attempt_index,
            "error_type": failure.get("error_type"),
            "sanitized_error_code": "e7_case_execution_failed",
            "contains_decoded_text": False,
            "contains_token_id_arrays": False,
            "failed_at": failure.get("failed_at"),
        }
        entry = by_id.get(case_id)
        expected_path = (
            (
                case_artifact_path(
                    output_root, entry, shard_index=shard_index
                ).parent.parent
                / "failures"
                / case_id
                / f"attempt-{attempt_index:03d}.json"
            )
            if entry is not None
            else None
        )
        if (
            entry is None
            or failure != expected
            or not isinstance(failure.get("error_type"), str)
            or expected_path is None
            or resolved != expected_path.resolve()
            or case_artifact_path(output_root, entry, shard_index=shard_index).exists()
        ):
            raise RuntimeError("unsafe or ambiguous E7 orphan failure evidence")
        failed_at = parse_utc_timestamp(
            failure.get("failed_at"), name="orphan.failed_at"
        )
        started_at = parse_utc_timestamp(
            recovered.get("attempt_started_at"), name="orphan.attempt_started_at"
        )
        if failed_at < started_at:
            raise RuntimeError("E7 orphan failure predates the current attempt")
        record = {
            "case_id": case_id,
            "attempt_index": attempt_index,
            "path": public_evidence_path(output_root, path),
            "sha256": canonicalized_sha256_file(path),
        }
        recovered["failure_history"].append(record)
        recovered["failures"].append(record)
        known.add(resolved)
        adopted += 1
    return recovered, adopted


def build_shard_attempt_state(
    *,
    output_root: Path,
    shard_path: Path,
    manifest: Mapping[str, Any],
    selected: Sequence[Mapping[str, Any]],
    shard_index: int,
    runtime: Mapping[str, Any],
    previous: Mapping[str, Any] | None,
    attempt_started_at: str,
) -> tuple[dict[str, Any], dict[str, str]]:
    attempt_time = parse_utc_timestamp(
        attempt_started_at, name="new_attempt.started_at"
    )
    if attempt_time < parse_utc_timestamp(
        manifest.get("prepared_at"), name="manifest.prepared_at"
    ):
        raise RuntimeError("new E7 attempt predates preparation")
    prior_hashes: dict[str, str] = {}
    if previous is None:
        attempt_index = 0
        started_at = attempt_started_at
        attempt_history: list[dict[str, Any]] = []
        failure_history: list[dict[str, Any]] = []
    else:
        if previous.get("status") == "complete":
            raise RuntimeError("complete E7 shard cannot start another attempt")
        previous, adopted = adopt_orphan_failure_evidence(
            output_root, previous, selected, shard_index=shard_index
        )
        if adopted:
            atomic_replace_json(shard_path, previous)
        _validate_shard_manifest(
            previous,
            manifest,
            output_root,
            shard_index=shard_index,
            allow_running=True,
            allow_retryable_failures=True,
        )
        prior_terminal = parse_utc_timestamp(
            previous.get(
                "attempt_finished_at"
                if previous.get("status") == "retryable_failed"
                else "attempt_started_at"
            ),
            name="previous_attempt.terminal",
        )
        if attempt_time < prior_terminal:
            raise RuntimeError("new E7 attempt predates previous attempt")
        archive_record = _archive_previous_shard_attempt(
            output_root, shard_path, previous
        )
        attempt_index = int(previous["attempt_index"]) + 1
        started_at = str(previous["started_at"])
        attempt_history = [dict(record) for record in previous["attempt_history"]] + [
            archive_record
        ]
        failure_history = [dict(record) for record in previous["failure_history"]]
        for field in ("completed_cases", "resume_skipped_cases"):
            for record in previous[field]:
                case_id = str(record["case_id"])
                digest = str(record["sha256"])
                if case_id in prior_hashes and prior_hashes[case_id] != digest:
                    raise RuntimeError("E7 resumed successful-case hashes conflict")
                prior_hashes[case_id] = digest
    state: dict[str, Any] = {
        "schema_version": SHARD_SCHEMA_VERSION,
        "status": "running",
        "run_fingerprint": manifest["run_fingerprint"],
        "shard_index": shard_index,
        "num_shards": NUM_SHARDS,
        "planned_case_ids": [str(entry["case_id"]) for entry in selected],
        "completed_cases": [],
        "resume_skipped_cases": [],
        "failures": [],
        "failure_history": failure_history,
        "attempt_index": attempt_index,
        "attempt_history": attempt_history,
        "runtime": dict(runtime),
        "started_at": started_at,
        "attempt_started_at": attempt_started_at,
    }
    if previous is not None:
        state["resumed_from_shard_sha256"] = archive_record["sha256"]
        state["prior_recorded_case_hashes"] = prior_hashes
    return state, prior_hashes


def finalize_if_complete(
    output_root: Path, manifest: Mapping[str, Any], *, require_complete: bool
) -> dict[str, Any] | None:
    shard_hashes: dict[int, dict[str, str]] = {}
    shard_times: dict[int, datetime] = {}
    shard_evidence: list[dict[str, Any]] = []
    for shard_index in range(NUM_SHARDS):
        path = output_root / "shards" / f"shard-{shard_index:03d}-of-002.json"
        if not path.is_file():
            if require_complete:
                raise RuntimeError(f"missing E7 shard manifest: {shard_index}")
            return None
        shard = _load_json(path)
        ready = _validate_shard_manifest(
            shard,
            manifest,
            output_root,
            shard_index=shard_index,
            allow_running=not require_complete,
        )
        if ready is None:
            return None
        shard_hashes[shard_index] = ready
        shard_evidence.append(
            {
                "shard_index": shard_index,
                "path": public_evidence_path(output_root, path),
                "sha256": canonicalized_sha256_file(path),
            }
        )
        shard_times[shard_index] = parse_utc_timestamp(
            shard["completed_at"], name=f"shard.{shard_index}.completed_at"
        )
    evidence = []
    cases = []
    for entry in manifest["plan"]:
        shard_index = int(entry["global_index"]) % NUM_SHARDS
        path = case_artifact_path(output_root, entry, shard_index=shard_index)
        digest = canonicalized_sha256_file(path)
        if shard_hashes[shard_index].get(str(entry["case_id"])) != digest:
            raise RuntimeError("E7 case hash differs from completed shard evidence")
        case = _load_json(path)
        validate_existing_case(
            case,
            entry,
            run_fingerprint=str(manifest["run_fingerprint"]),
            shard_index=shard_index,
        )
        cases.append(case)
        evidence.append(
            {
                "case_id": entry["case_id"],
                "path": public_evidence_path(output_root, path),
                "sha256": digest,
            }
        )
    completion = {
        "schema_version": COMPLETION_SCHEMA_VERSION,
        "status": "complete",
        "run_fingerprint": manifest["run_fingerprint"],
        "complete_cases": len(cases),
        "query_anchors_per_case": len(QUERY_ANCHORS),
        "layers_per_anchor": EXPECTED_LAYERS,
        "heads_per_layer": EXPECTED_QUERY_HEADS,
        "all_correctness_gates_passed": all(
            bool(case["correctness_gates"]["all_passed"]) for case in cases
        ),
        "designed_after_e6_outcomes_known": True,
        "axes_selected_after_e5_component_outcome": True,
        "conditional_same_case_mechanistic_followup": True,
        "selection_adjusted_confirmatory_inference": False,
        "e6_outcomes_used_to_select_layers_heads_cases_or_metrics": False,
        "manifest_evidence": {
            "path": public_evidence_path(output_root, output_root / "manifest.json"),
            "sha256": canonicalized_sha256_file(output_root / "manifest.json"),
        },
        "shard_evidence": shard_evidence,
        "case_evidence": evidence,
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
        "completed_at": utc_now(),
    }
    if len(cases) != EXPECTED_CASES or not completion["all_correctness_gates_passed"]:
        raise RuntimeError("E7 completion counts or correctness gates differ")
    path = output_root / "completion.json"
    if not path.exists():
        try:
            atomic_create_json(path, completion)
        except FileExistsError:
            pass
    existing = _load_json(path)
    if {k: v for k, v in existing.items() if k != "completed_at"} != {
        k: v for k, v in completion.items() if k != "completed_at"
    }:
        raise RuntimeError("existing E7 completion differs from physical evidence")
    completed_at = parse_utc_timestamp(
        existing.get("completed_at"), name="completion.completed_at"
    )
    if completed_at < max(shard_times.values()):
        raise RuntimeError("E7 completion predates a completed shard")
    assert_public_payload(existing)
    return existing


def complete_shard_noop_if_present(
    output_root: Path,
    manifest: Mapping[str, Any],
    *,
    shard_index: int,
    resume: bool,
) -> dict[str, Any] | None:
    path = output_root / "shards" / f"shard-{shard_index:03d}-of-002.json"
    if not path.is_file():
        return None
    previous = _load_json(path)
    if previous.get("status") != "complete":
        return None
    if not resume:
        raise FileExistsError(f"E7 shard already complete: {path}")
    before = canonicalized_sha256_file(path)
    _validate_shard_manifest(
        previous,
        manifest,
        output_root,
        shard_index=shard_index,
        allow_running=False,
    )
    finalize_if_complete(output_root, manifest, require_complete=False)
    if canonicalized_sha256_file(path) != before:
        raise RuntimeError("complete E7 shard changed during no-op")
    return {"action": "already_complete_noop", "shard": shard_index, "sha256": before}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--finalize-only", action="store_true")
    parser.add_argument(
        "--config", type=Path, default=Path("configs/models/smollm2-1.7b-base.yaml")
    )
    parser.add_argument(
        "--model-root", type=Path, default=Path("artifacts/models/smollm2-1.7b-base")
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
        "--output-root",
        type=Path,
        default=Path("results/raw/remote/e7/fixed_query_attention_v1"),
    )
    parser.add_argument("--shard-index", type=int, choices=(0, 1))
    parser.add_argument("--num-shards", type=int, default=2)
    parser.add_argument("--physical-gpu-index", type=int, choices=(0, 1))
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    for field in (
        "config",
        "model_root",
        "dataset_root",
        "sample_manifest",
        "dataset_log",
        "output_root",
    ):
        setattr(args, field, resolve_project_path(getattr(args, field)))
    if args.prepare_only and args.finalize_only:
        raise ValueError("--prepare-only and --finalize-only are mutually exclusive")
    if args.num_shards != NUM_SHARDS:
        raise ValueError("reportable E7 requires exactly two shards")

    active_environment_freeze_sha256 = verify_running_environment_freeze()

    sample_manifest = load_verified_sample_manifest(args.sample_manifest)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config.get("model_revision") != MODEL_REVISION:
        raise RuntimeError("E7 model revision differs from protocol")
    if (
        config.get("torch_dtype") != "bfloat16"
        or config.get("attention_implementation") != "eager"
    ):
        raise RuntimeError("E7 is frozen to BF16 eager attention")
    provenance = provenance_hashes(args.config, args.dataset_log)
    plan = primary_case_plan(sample_manifest)
    fingerprint = build_fingerprint_payload(plan, provenance)
    if args.prepare_only:
        manifest, path = ensure_prepared_manifest(args.output_root, fingerprint)
        print(
            json.dumps(
                {
                    "action": "prepared",
                    "path": str(path),
                    "planned_cases": len(plan),
                    "query_anchors": len(QUERY_ANCHORS),
                    "run_fingerprint": manifest["run_fingerprint"],
                }
            )
        )
        return
    manifest, manifest_path = require_prepared_manifest(args.output_root, fingerprint)
    if args.finalize_only:
        completion = finalize_if_complete(
            args.output_root, manifest, require_complete=True
        )
        print(
            json.dumps(
                {"action": "finalized", "complete_cases": completion["complete_cases"]}
            )
        )
        return
    if args.shard_index is not None:
        noop = complete_shard_noop_if_present(
            args.output_root,
            manifest,
            shard_index=args.shard_index,
            resume=bool(args.resume),
        )
        if noop is not None:
            print(json.dumps(noop))
            return

    runtime = _runtime_imports()
    torch = runtime["torch"]
    transformers = runtime["transformers"]
    numpy = runtime["numpy"]
    pyarrow = runtime["pyarrow"]
    e1 = runtime["e1"]
    e4 = runtime["e4"]
    if transformers.__version__ != EXPECTED_TRANSFORMERS_VERSION:
        raise RuntimeError("E7 Transformers version differs")
    if (
        numpy.__version__ != EXPECTED_NUMPY_VERSION
        or pyarrow.__version__ != EXPECTED_PYARROW_VERSION
    ):
        raise RuntimeError("E7 NumPy/PyArrow version differs")
    if (
        torch.__version__ != EXPECTED_TORCH_VERSION
        or torch.version.cuda != EXPECTED_CUDA_RUNTIME
    ):
        raise RuntimeError("E7 PyTorch/CUDA runtime differs")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != EXPECTED_CUBLAS_WORKSPACE_CONFIG:
        raise RuntimeError("E7 CUBLAS workspace configuration differs")
    if args.shard_index is None or args.physical_gpu_index is None:
        raise ValueError("E7 GPU execution requires shard and physical GPU indices")
    if args.physical_gpu_index != args.shard_index:
        raise RuntimeError("E7 maps shard 0/1 to physical GPU 0/1")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.physical_gpu_index):
        raise RuntimeError("run E7 through the GPU guard")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("E7 GPU guard must expose exactly one device")
    guard_preflight = e4.latest_guard_preflight(args.physical_gpu_index)
    e4.verify_dataset_log(args.dataset_log)

    model_path = args.model_root / MODEL_REVISION
    e4.verify_tokenizer_files(model_path, sample_manifest)
    e4.verify_model_files(
        model_path,
        PROJECT_ROOT / "results/environment/remote/model_manifest_smollm2_1.7b.json",
    )
    tokenizer = runtime["AutoTokenizer"].from_pretrained(
        model_path, local_files_only=True
    )
    token_stream = e4.rebuild_token_stream(
        args.dataset_root, tokenizer, sample_manifest
    )
    e4.verify_all_manifest_token_hashes(token_stream, sample_manifest)

    torch.manual_seed(20_260_727 + args.shard_index)
    torch.cuda.set_device(torch.device("cuda:0"))
    torch.cuda.manual_seed_all(20_260_727 + args.shard_index)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    model = (
        runtime["AutoModelForCausalLM"]
        .from_pretrained(
            model_path,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="eager",
        )
        .to(torch.device("cuda:0"))
        .eval()
    )
    architecture = (
        int(model.config.num_hidden_layers),
        int(model.config.num_attention_heads),
        int(model.config.num_key_value_heads),
        int(model.config.hidden_size) // int(model.config.num_attention_heads),
    )
    if architecture != (
        EXPECTED_LAYERS,
        EXPECTED_QUERY_HEADS,
        EXPECTED_KV_HEADS,
        EXPECTED_HEAD_DIM,
    ):
        raise RuntimeError(f"E7 architecture differs: {architecture}")
    if (
        runtime["rotary_family"](model) != "llama"
        or int(model.config.max_position_embeddings) != 8192
        or str(model.config._attn_implementation) != "eager"
    ):
        raise RuntimeError("E7 position/attention configuration differs")
    logit_name, logit_kwargs = e1._last_logit_kwarg(model)  # pylint: disable=protected-access

    selected = shard_plan(
        plan, shard_index=args.shard_index, num_shards=args.num_shards
    )
    shard_path = (
        args.output_root / "shards" / f"shard-{args.shard_index:03d}-of-002.json"
    )
    runtime_evidence = {
        "python": sys.version.replace("\n", " "),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": numpy.__version__,
        "pyarrow": pyarrow.__version__,
        "cuda_runtime": torch.version.cuda,
        "visible_gpu": torch.cuda.get_device_name(torch.device("cuda:0")),
        "physical_gpu_index": args.physical_gpu_index,
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "last_logit_forward_kwarg": logit_name,
        "manifest_sha256": canonicalized_sha256_file(manifest_path),
        "complete_environment_freeze_sha256": active_environment_freeze_sha256,
        "gpu_guard_preflight": {
            "path": guard_preflight["path"],
            "sha256": guard_preflight["sha256"],
        },
    }
    previous = _load_json(shard_path) if shard_path.exists() else None
    if previous is not None and not args.resume:
        raise FileExistsError(f"E7 shard already exists: {shard_path}")
    state, prior_hashes = build_shard_attempt_state(
        output_root=args.output_root,
        shard_path=shard_path,
        manifest=manifest,
        selected=selected,
        shard_index=args.shard_index,
        runtime=runtime_evidence,
        previous=previous,
        attempt_started_at=utc_now(),
    )
    atomic_replace_json(shard_path, state)

    with torch.inference_mode():
        for entry in selected:
            case_path = case_artifact_path(
                args.output_root, entry, shard_index=args.shard_index
            )
            recorded = prior_hashes.get(str(entry["case_id"]))
            if case_path.exists():
                if not args.resume:
                    raise FileExistsError(f"E7 case already exists: {case_path}")
                digest = canonicalized_sha256_file(case_path)
                validate_existing_case(
                    _load_json(case_path),
                    entry,
                    run_fingerprint=str(manifest["run_fingerprint"]),
                    shard_index=args.shard_index,
                )
                if recorded is not None and recorded != digest:
                    raise RuntimeError("E7 resumed case hash differs")
                state["resume_skipped_cases"].append(
                    {"case_id": entry["case_id"], "sha256": digest}
                )
                atomic_replace_json(shard_path, state)
                continue
            if recorded is not None:
                raise RuntimeError("E7 recorded case disappeared before resume")
            try:
                payload = run_one_case(
                    runtime,
                    model,
                    sample_manifest,
                    token_stream,
                    entry,
                    run_fingerprint=str(manifest["run_fingerprint"]),
                    shard_index=args.shard_index,
                    logit_kwargs=logit_kwargs,
                )
                validate_existing_case(
                    payload,
                    entry,
                    run_fingerprint=str(manifest["run_fingerprint"]),
                    shard_index=args.shard_index,
                )
                atomic_create_json(case_path, payload)
                state["completed_cases"].append(
                    {"case_id": entry["case_id"], "sha256": canonicalized_sha256_file(case_path)}
                )
                print(json.dumps({"action": "complete", "case_id": entry["case_id"]}))
            except Exception as error:
                failure = {
                    "case_id": entry["case_id"],
                    "attempt_index": state["attempt_index"],
                    "error_type": type(error).__name__,
                    "sanitized_error_code": "e7_case_execution_failed",
                    "contains_decoded_text": False,
                    "contains_token_id_arrays": False,
                    "failed_at": utc_now(),
                }
                failure_path = (
                    case_path.parent.parent
                    / "failures"
                    / str(entry["case_id"])
                    / f"attempt-{state['attempt_index']:03d}.json"
                )
                atomic_create_json(failure_path, failure)
                record = {
                    "case_id": entry["case_id"],
                    "attempt_index": state["attempt_index"],
                    "path": public_evidence_path(args.output_root, failure_path),
                    "sha256": canonicalized_sha256_file(failure_path),
                }
                state["failures"].append(record)
                state["failure_history"].append(record)
                print(
                    json.dumps(
                        {
                            "action": "failure",
                            "case_id": entry["case_id"],
                            "error_type": type(error).__name__,
                        }
                    ),
                    file=sys.stderr,
                )
            finally:
                atomic_replace_json(shard_path, state)
    if state["failures"]:
        state["status"] = "retryable_failed"
        state["attempt_finished_at"] = utc_now()
    else:
        state["status"] = "complete"
        state["completed_at"] = utc_now()
    atomic_replace_json(shard_path, state)
    if state["failures"]:
        raise RuntimeError(f"E7 shard completed with {len(state['failures'])} failures")
    finalize_if_complete(args.output_root, manifest, require_complete=False)


if __name__ == "__main__":
    main()
