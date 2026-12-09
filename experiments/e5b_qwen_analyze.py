#!/usr/bin/env python3
"""Analyze the frozen Qwen E5b/E4c/E5c quality replications.

This CPU-only analyzer implements the statistics frozen in
``E5B_E4C_E5C_PROTOCOL.md``.  It deliberately has its own schemas and does not
modify or reinterpret the frozen E4/E5 analyzers.  Oracle gold-state patches
are causal probes, not executable repairs, and no timing claim is produced.
"""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import csv
import hashlib
import json
import math
import os
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]

ANALYSIS_SCHEMA_VERSION = "qwen-kv-relocation-replication-analysis-v1"
CASE_SCHEMA_VERSION = "qwen-kv-relocation-replication-case-v1"
RUN_SCHEMA_VERSION = "qwen-kv-relocation-replication-run-v1"
COMPLETION_SCHEMA_VERSION = "qwen-kv-relocation-replication-completion-v1"
CROSS_MODEL_SCHEMA_VERSION = "qwen-kv-relocation-cross-model-secondary-v1"
PROTOCOL_VERSION = "qwen-kv-relocation-replication-v1.0"
PROTOCOL_SHA256 = "62cce47ac8e1f23d97f3033771bc4de5bc930818a3ab7883964cd584e11eb7f7"

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "qwen2p5_1p5b_base": {
        "experiment_labels": ["E5b"],
        "model_id": "Qwen/Qwen2.5-1.5B",
        "model_revision": "8faed761d45a263340a0528343f099c05c9a4323",
        "kv_heads": 2,
        "head_dim": 128,
        "layers": 28,
        "hidden_size": 1536,
        "query_heads": 12,
        "max_position_embeddings": 131072,
        "rope_theta": 1_000_000.0,
        "parameter_count": 1_543_714_304,
        "memory_ceiling_bytes": None,
        "local_slug": "qwen2.5-1.5b-base",
        "config_relative": "configs/models/qwen2.5-1.5b-base.yaml",
        "model_manifest_relative": (
            "results/environment/remote/model_manifest_qwen2.5_1.5b_replication.json"
        ),
        "output_relative": "results/raw/remote/e5b/qwen_replication_v1",
    },
    "qwen2p5_7b_instruct": {
        "experiment_labels": ["E4c", "E5c"],
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "model_revision": "a09a35458c702b33eeacc393d103063234e8bc28",
        "kv_heads": 4,
        "head_dim": 128,
        "layers": 28,
        "hidden_size": 3584,
        "query_heads": 28,
        "max_position_embeddings": 32768,
        "rope_theta": 1_000_000.0,
        "parameter_count": 7_615_616_512,
        "memory_ceiling_bytes": 32 * 1024**3,
        "local_slug": "qwen2.5-7b-instruct",
        "config_relative": "configs/models/qwen2.5-7b-instruct.yaml",
        "model_manifest_relative": (
            "results/environment/remote/model_manifest_qwen2.5_7b_instruct.json"
        ),
        "output_relative": "results/raw/remote/e4c_e5c/qwen7b_replication_v1",
    },
}

EXPECTED_CASES = 90
CONTENT_SEEDS = (11, 23, 47)
CASES_PER_SEED = 30
ALL_PATH_GREEDY_PER_SEED = 10
CONTINUATION_TOKENS = 64
MAPPED_TOKENS = 511
EXPECTED_LAYERS = 28
HEAD_DIM = 128
BF16_BYTES = 2
PRIMARY_REGIME = "primary_n2048_l512"

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20_260_722
BOOTSTRAP_CONFIDENCE = 0.95
NORMALIZED_DENOMINATOR_FLOOR = 1e-12
TASK_ACCURACY_LIMIT = 0.01

PF_CHUNK_PATH = "pf_chunk_qwen_anchor"
GOLD_PATH = "pf_split_gold"
RAW_PATH = "tx_raw"
BOUNDARY_PATH = "tx_raw_gold_boundary_kv"
K_PATCH_PATH = "gold_K_raw_V"
V_PATCH_PATH = "raw_K_gold_V"
MIDDLE_PATH = "layers_norm_08_11_of_24__qwen_09_13"


def intervention_specs() -> list[dict[str, Any]]:
    """Return the exact ordered 12-path grid in frozen protocol section 6."""

    return [
        {"path": PF_CHUNK_PATH, "axis": "control", "oracle_fraction": 1.0},
        {"path": GOLD_PATH, "axis": "control", "oracle_fraction": 1.0},
        {"path": RAW_PATH, "axis": "control", "oracle_fraction": 0.0},
        {"path": BOUNDARY_PATH, "axis": "boundary_control", "oracle_fraction": None},
        {
            "path": "token_tail_q05",
            "axis": "token",
            "strategy": "tail",
            "budget_label": "0.05",
            "token_count": 26,
            "oracle_fraction": 26 / MAPPED_TOKENS,
        },
        {
            "path": "token_front_q15",
            "axis": "token",
            "strategy": "front",
            "budget_label": "0.15",
            "token_count": 77,
            "oracle_fraction": 77 / MAPPED_TOKENS,
        },
        {
            "path": "token_tail_q15",
            "axis": "token",
            "strategy": "tail",
            "budget_label": "0.15",
            "token_count": 77,
            "oracle_fraction": 77 / MAPPED_TOKENS,
        },
        {
            "path": "token_top_state_error_oracle_q15",
            "axis": "token",
            "strategy": "top_state_error_oracle",
            "budget_label": "0.15",
            "token_count": 77,
            "oracle_fraction": 77 / MAPPED_TOKENS,
        },
        {
            "path": "token_tail_q30",
            "axis": "token",
            "strategy": "tail",
            "budget_label": "0.30",
            "token_count": 154,
            "oracle_fraction": 154 / MAPPED_TOKENS,
        },
        {
            "path": MIDDLE_PATH,
            "axis": "layer",
            "layer_indices": [9, 10, 11, 12, 13],
            "oracle_fraction": 5 / EXPECTED_LAYERS,
        },
        {
            "path": K_PATCH_PATH,
            "axis": "component",
            "components": "key",
            "oracle_fraction": 0.5,
        },
        {
            "path": V_PATCH_PATH,
            "axis": "component",
            "components": "value",
            "oracle_fraction": 0.5,
        },
    ]


PATH_SPECS = tuple(intervention_specs())
PATH_IDS = tuple(str(spec["path"]) for spec in PATH_SPECS)
PATH_INDEX = {path: index for index, path in enumerate(PATH_IDS)}
PARTIAL_PATHS = (BOUNDARY_PATH, *PATH_IDS[4:])
CONTRAST_SPECS = (
    (
        "tail_q15_minus_front_q15",
        "token_tail_q15",
        "token_front_q15",
    ),
    (
        "tail_q15_minus_top_state_error_q15",
        "token_tail_q15",
        "token_top_state_error_oracle_q15",
    ),
    ("value_patch_minus_key_patch", V_PATCH_PATH, K_PATCH_PATH),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _repository_relative_or_input_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError("refusing to write an empty CSV")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({field for row in rows for field in row})
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _require_mapping(value: Any, *, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise RuntimeError(f"{name} must be a mapping")
    return value


def _require_int(value: Any, *, name: str, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RuntimeError(f"{name} must be an integer")
    if minimum is not None and value < minimum:
        raise RuntimeError(f"{name} must be at least {minimum}")
    return value


def _require_float(
    value: Any,
    *,
    name: str,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError(f"{name} must be numeric")
    output = float(value)
    if not math.isfinite(output):
        raise RuntimeError(f"{name} must be finite")
    if minimum is not None and output < minimum:
        raise RuntimeError(f"{name} must be at least {minimum}")
    if maximum is not None and output > maximum:
        raise RuntimeError(f"{name} must be at most {maximum}")
    return output


def _require_sha256(value: Any, *, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise RuntimeError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _boolean_vector(
    value: Any, *, name: str, length: int = CONTINUATION_TOKENS
) -> list[bool]:
    if not isinstance(value, list) or len(value) != length:
        raise RuntimeError(f"{name} must contain exactly {length} booleans")
    if any(not isinstance(item, bool) for item in value):
        raise RuntimeError(f"{name} must contain booleans only")
    return list(value)


def _numeric_vector(
    value: Any,
    *,
    name: str,
    length: int = CONTINUATION_TOKENS,
    minimum: float | None = None,
    maximum: float | None = None,
) -> list[float]:
    if not isinstance(value, list) or len(value) != length:
        raise RuntimeError(f"{name} must contain exactly {length} numbers")
    return [
        _require_float(
            item,
            name=f"{name}[{index}]",
            minimum=minimum,
            maximum=maximum,
        )
        for index, item in enumerate(value)
    ]


def _assert_close(
    actual: float,
    expected: float,
    *,
    name: str,
    tolerance: float = 1e-12,
) -> None:
    if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=tolerance):
        raise RuntimeError(
            f"{name}={actual} disagrees with recomputed value {expected}"
        )


def stratified_bootstrap_indices(
    strata: Sequence[int],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    cases_per_seed: int = CASES_PER_SEED,
) -> np.ndarray:
    """Resample paired cases independently inside the frozen 30/30/30 strata."""

    labels = np.asarray(strata)
    if labels.ndim != 1 or labels.size == 0 or resamples <= 0:
        raise ValueError("invalid stratified bootstrap request")
    if Counter(labels.tolist()) != Counter(
        {seed_label: cases_per_seed for seed_label in CONTENT_SEEDS}
    ):
        raise ValueError(
            "bootstrap strata do not have the required equal 11/23/47 counts"
        )
    generator = np.random.default_rng(seed)
    output = np.empty((resamples, labels.size), dtype=np.int64)
    cursor = 0
    for label in CONTENT_SEEDS:
        positions = np.flatnonzero(labels == label)
        draws = generator.integers(0, positions.size, size=(resamples, positions.size))
        output[:, cursor : cursor + positions.size] = positions[draws]
        cursor += positions.size
    return output


def _percentile_interval(values: np.ndarray) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0 or not np.isfinite(array).all():
        raise ValueError("percentile interval requires a finite vector")
    alpha = (1.0 - BOOTSTRAP_CONFIDENCE) / 2.0
    low, high = np.quantile(array, (alpha, 1.0 - alpha), method="linear")
    return float(low), float(high)


def _summary_interval(point: float, bootstrap_values: np.ndarray) -> dict[str, float]:
    low, high = _percentile_interval(bootstrap_values)
    return {
        "point_estimate": float(point),
        "percentile_ci95_low": low,
        "percentile_ci95_high": high,
    }


def max_t_simultaneous_intervals(
    point_estimates: Sequence[float], bootstrap_estimates: np.ndarray
) -> dict[str, Any]:
    """Construct a 95% max-T family using NumPy linear quantiles."""

    points = np.asarray(point_estimates, dtype=np.float64)
    estimates = np.asarray(bootstrap_estimates, dtype=np.float64)
    if (
        points.ndim != 1
        or estimates.ndim != 2
        or estimates.shape[1] != points.size
        or estimates.shape[0] == 0
        or not np.isfinite(points).all()
        or not np.isfinite(estimates).all()
    ):
        raise ValueError("max-T inputs are non-finite or shape-incompatible")
    standard_errors = estimates.std(axis=0, ddof=1)
    active = standard_errors > 0.0
    if np.any(active):
        standardized = np.abs(
            (estimates[:, active] - points[active]) / standard_errors[active]
        )
        critical = float(np.quantile(standardized.max(axis=1), 0.95, method="linear"))
    else:
        critical = 0.0
    low = points - critical * standard_errors
    high = points + critical * standard_errors
    low[~active] = points[~active]
    high[~active] = points[~active]
    return {
        "critical_value": critical,
        "bootstrap_standard_error": [float(value) for value in standard_errors],
        "ci95_low": [float(value) for value in low],
        "ci95_high": [float(value) for value in high],
        "degenerate": [bool(value) for value in ~active],
        "active_conditions": int(active.sum()),
        "bootstrap_resamples": int(estimates.shape[0]),
    }


def centered_bootstrap_p_value(
    point: float, bootstrap_estimates: Sequence[float]
) -> float:
    theta = _require_float(point, name="contrast.point")
    estimates = np.asarray(bootstrap_estimates, dtype=np.float64)
    if estimates.ndim != 1 or estimates.size == 0 or not np.isfinite(estimates).all():
        raise ValueError("contrast bootstrap estimates must be a finite vector")
    extreme = np.count_nonzero(np.abs(estimates - theta) >= abs(theta))
    return float((1 + extreme) / (estimates.size + 1))


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    values = np.asarray(p_values, dtype=np.float64)
    if (
        values.ndim != 1
        or values.size == 0
        or not np.isfinite(values).all()
        or np.any(values < 0.0)
        or np.any(values > 1.0)
    ):
        raise ValueError("Holm inputs must be finite p-values in [0,1]")
    order = np.argsort(values, kind="stable")
    adjusted_sorted = np.empty(values.size, dtype=np.float64)
    running = 0.0
    for rank, original_index in enumerate(order):
        candidate = min(1.0, float((values.size - rank) * values[original_index]))
        running = max(running, candidate)
        adjusted_sorted[rank] = running
    adjusted = np.empty(values.size, dtype=np.float64)
    adjusted[order] = adjusted_sorted
    return [float(value) for value in adjusted]


def _expected_all_path_greedy_subset(
    plan: Sequence[Mapping[str, Any]],
) -> list[str]:
    selected: list[str] = []
    for seed in CONTENT_SEEDS:
        group = [entry for entry in plan if int(entry["content_seed"]) == seed]
        if len(group) != CASES_PER_SEED:
            raise RuntimeError(f"content seed {seed} does not contain 30 cases")
        ranked = sorted(
            group,
            key=lambda entry: (
                hashlib.sha256(
                    f"qwen-anatomy-greedy-v1|{entry['sample_id']}".encode("utf-8")
                ).digest(),
                str(entry["sample_id"]),
            ),
        )
        selected.extend(
            str(entry["sample_id"]) for entry in ranked[:ALL_PATH_GREEDY_PER_SEED]
        )
    return selected


def _validate_sequence_comparison(value: Any, *, name: str) -> dict[str, Any]:
    comparison = _require_mapping(value, name=name)
    agreements = _boolean_vector(
        comparison.get("token_agreement"), name=f"{name}.token_agreement"
    )
    exact = comparison.get("exact_match")
    if not isinstance(exact, bool):
        raise RuntimeError(f"{name}.exact_match must be boolean")
    rate = _require_float(
        comparison.get("token_agreement_rate"),
        name=f"{name}.token_agreement_rate",
        minimum=0.0,
        maximum=1.0,
    )
    first_mismatch = comparison.get("first_mismatch")
    if first_mismatch is not None:
        first_mismatch = _require_int(
            first_mismatch, name=f"{name}.first_mismatch", minimum=0
        )
        if first_mismatch >= CONTINUATION_TOKENS:
            raise RuntimeError(f"{name}.first_mismatch lies outside the horizon")
    expected_exact = bool(all(agreements))
    expected_rate = float(sum(agreements) / CONTINUATION_TOKENS)
    expected_first = next(
        (index for index, agreement in enumerate(agreements) if not agreement), None
    )
    if exact != expected_exact or first_mismatch != expected_first:
        raise RuntimeError(f"{name} summary disagrees with its agreement vector")
    _assert_close(rate, expected_rate, name=f"{name}.token_agreement_rate")
    return {
        "exact_match": expected_exact,
        "token_agreement_rate": expected_rate,
        "first_mismatch": expected_first,
    }


def _validate_tensor_error(value: Any, *, name: str) -> dict[str, float]:
    error = _require_mapping(value, name=name)
    output = {
        metric: _require_float(error.get(metric), name=f"{name}.{metric}", minimum=0.0)
        for metric in ("max_abs", "mean_abs", "relative_l2", "cosine_error")
    }
    if (
        error.get("actual_finite") is not True
        or error.get("expected_finite") is not True
    ):
        raise RuntimeError(f"{name} reports non-finite tensors")
    return output


def _validate_logits_metrics(value: Any, *, name: str) -> dict[str, float]:
    metrics = _require_mapping(value, name=name)
    output = {
        "kl_nats": _require_float(
            metrics.get("kl_nats"), name=f"{name}.kl_nats", minimum=0.0
        ),
        "js_nats": _require_float(
            metrics.get("js_nats"),
            name=f"{name}.js_nats",
            minimum=0.0,
            maximum=math.log(2.0) + 1e-12,
        ),
        "total_variation": _require_float(
            metrics.get("total_variation"),
            name=f"{name}.total_variation",
            minimum=0.0,
            maximum=1.0,
        ),
        "top1_agreement": _require_float(
            metrics.get("top1_agreement"),
            name=f"{name}.top1_agreement",
            minimum=0.0,
            maximum=1.0,
        ),
    }
    if "candidate_vs_gold_tensor" in metrics:
        output["relative_l2"] = _validate_tensor_error(
            metrics["candidate_vs_gold_tensor"], name=f"{name}.tensor"
        )["relative_l2"]
    return output


def _expected_mask(spec: Mapping[str, Any]) -> tuple[list[int], list[int], str]:
    path_id = str(spec["path"])
    if path_id == GOLD_PATH:
        return list(range(MAPPED_TOKENS)), list(range(EXPECTED_LAYERS)), "both"
    if path_id == RAW_PATH:
        return [], list(range(EXPECTED_LAYERS)), "both"
    if spec["axis"] == "token":
        count = int(spec["token_count"])
        strategy = str(spec["strategy"])
        if strategy == "front":
            tokens = list(range(count))
        elif strategy == "tail":
            tokens = list(range(MAPPED_TOKENS - count, MAPPED_TOKENS))
        else:
            tokens = []  # top-error indices are case-dependent and checked by count.
        return tokens, list(range(EXPECTED_LAYERS)), "both"
    if spec["axis"] == "layer":
        return list(range(MAPPED_TOKENS)), list(spec["layer_indices"]), "both"
    if spec["axis"] == "component":
        return (
            list(range(MAPPED_TOKENS)),
            list(range(EXPECTED_LAYERS)),
            str(spec["components"]),
        )
    raise RuntimeError(f"{path_id} has no mapped-segment mask")


def _validate_budget(
    value: Any,
    *,
    case_id: str,
    spec: Mapping[str, Any],
    kv_heads: int,
) -> dict[str, Any]:
    path_id = str(spec["path"])
    if path_id == PF_CHUNK_PATH:
        if value is not None:
            raise RuntimeError(f"{case_id}.{path_id} must not report an oracle budget")
        return {"scope": "pf_chunk_control", "fraction": None}
    budget = _require_mapping(value, name=f"{case_id}.{path_id}.oracle_state_budget")
    if path_id == BOUNDARY_PATH:
        expected = {
            "scope": "boundary token outside mapped L-1 denominator",
            "selected_boundary_tokens": 1,
            "components": "both",
            "selected_layers": EXPECTED_LAYERS,
        }
        if dict(budget) != expected:
            raise RuntimeError(f"{case_id}.{path_id} boundary budget is invalid")
        return {"scope": "post_boundary", "fraction": None}

    tokens = budget.get("selected_token_indices")
    layers = budget.get("selected_layer_indices")
    if not isinstance(tokens, list) or any(
        isinstance(item, bool) or not isinstance(item, int) for item in tokens
    ):
        raise RuntimeError(f"{case_id}.{path_id} token indices must be integers")
    if not isinstance(layers, list) or any(
        isinstance(item, bool) or not isinstance(item, int) for item in layers
    ):
        raise RuntimeError(f"{case_id}.{path_id} layer indices must be integers")
    if tokens != sorted(set(tokens)) or any(
        not 0 <= token < MAPPED_TOKENS for token in tokens
    ):
        raise RuntimeError(f"{case_id}.{path_id} has invalid token indices")
    if layers != sorted(set(layers)) or any(
        not 0 <= layer < EXPECTED_LAYERS for layer in layers
    ):
        raise RuntimeError(f"{case_id}.{path_id} has invalid layer indices")
    components = budget.get("components")
    component_count = {"key": 1, "value": 1, "both": 2}.get(components)
    if component_count is None:
        raise RuntimeError(f"{case_id}.{path_id} has invalid components")

    expected_tokens, expected_layers, expected_components = _expected_mask(spec)
    if spec.get("strategy") == "top_state_error_oracle":
        if len(tokens) != int(spec["token_count"]):
            raise RuntimeError(f"{case_id}.{path_id} top-error count is invalid")
    elif tokens != expected_tokens:
        raise RuntimeError(f"{case_id}.{path_id} token mask changed")
    if layers != expected_layers or components != expected_components:
        raise RuntimeError(f"{case_id}.{path_id} layer/component mask changed")

    total_elements = 2 * EXPECTED_LAYERS * kv_heads * HEAD_DIM * MAPPED_TOKENS
    restored_elements = (
        len(tokens) * len(layers) * component_count * kv_heads * HEAD_DIM
    )
    expected_ints = {
        "total_tokens": MAPPED_TOKENS,
        "selected_tokens": len(tokens),
        "total_layers": EXPECTED_LAYERS,
        "selected_layers": len(layers),
        "selected_component_count": component_count,
        "logical_restored_elements": restored_elements,
        "logical_total_segment_elements": total_elements,
        "logical_restored_bytes": restored_elements * BF16_BYTES,
        "logical_total_segment_bytes": total_elements * BF16_BYTES,
    }
    for field, expected in expected_ints.items():
        if budget.get(field) != expected:
            raise RuntimeError(f"{case_id}.{path_id}.{field} is invalid")
    fraction = restored_elements / total_elements
    for field, expected in (
        ("token_fraction", len(tokens) / MAPPED_TOKENS),
        ("layer_fraction", len(layers) / EXPECTED_LAYERS),
        ("restored_element_fraction", fraction),
        ("restored_byte_fraction", fraction),
    ):
        actual = _require_float(budget.get(field), name=f"{case_id}.{path_id}.{field}")
        _assert_close(actual, expected, name=f"{case_id}.{path_id}.{field}")
    if path_id not in {GOLD_PATH, RAW_PATH}:
        if budget.get("selected_token_indices_sha256") != canonical_sha256(tokens):
            raise RuntimeError(f"{case_id}.{path_id} selected-token hash mismatch")
    return {
        "scope": "mapped_segment",
        "fraction": fraction,
        "logical_restored_elements": restored_elements,
        "logical_restored_bytes": restored_elements * BF16_BYTES,
        "selected_tokens": len(tokens),
        "selected_layers": len(layers),
        "components": components,
    }


def _validate_path_result(
    result_value: Any,
    *,
    case_id: str,
    spec: Mapping[str, Any],
    kv_heads: int,
    run_all_path_greedy: bool,
) -> dict[str, Any]:
    path_id = str(spec["path"])
    name = f"{case_id}.{path_id}"
    result = _require_mapping(result_value, name=name)
    expected_keys = {
        "boundary_logits_vs_pf_split",
        "boundary_cache_vs_pf_split",
        "continuation",
        "oracle_state_budget",
        "greedy_64",
    }
    if set(result) != expected_keys:
        raise RuntimeError(f"{name} must contain the exact five path-result fields")
    continuation = _require_mapping(result["continuation"], name=f"{name}.continuation")
    if set(continuation) != {
        "horizon",
        "gold",
        "candidate",
        "gold_vs_candidate",
        "b0",
        "b1_to_b63",
    }:
        raise RuntimeError(f"{name}.continuation fields changed")
    if continuation.get("horizon") != CONTINUATION_TOKENS:
        raise RuntimeError(f"{name} continuation horizon is not 64")
    gold = _require_mapping(continuation.get("gold"), name=f"{name}.gold")
    candidate = _require_mapping(
        continuation.get("candidate"), name=f"{name}.candidate"
    )
    comparison = _require_mapping(
        continuation.get("gold_vs_candidate"), name=f"{name}.gold_vs_candidate"
    )
    if set(gold) != {"corpus_top1_correct", "corpus_nll_nats"}:
        raise RuntimeError(f"{name}.gold fields changed")
    if set(candidate) != {"corpus_top1_correct", "corpus_nll_nats"}:
        raise RuntimeError(f"{name}.candidate fields changed")
    if set(comparison) != {
        "kl_pf_to_tx_nats",
        "js_nats",
        "total_variation",
        "top1_agreement",
    }:
        raise RuntimeError(f"{name}.gold_vs_candidate fields changed")
    gold_correct = _boolean_vector(
        gold.get("corpus_top1_correct"), name=f"{name}.gold.correct"
    )
    gold_nll = _numeric_vector(
        gold.get("corpus_nll_nats"), name=f"{name}.gold.nll", minimum=0.0
    )
    candidate_correct = _boolean_vector(
        candidate.get("corpus_top1_correct"), name=f"{name}.candidate.correct"
    )
    candidate_nll = _numeric_vector(
        candidate.get("corpus_nll_nats"), name=f"{name}.candidate.nll", minimum=0.0
    )
    kl = _numeric_vector(
        comparison.get("kl_pf_to_tx_nats"), name=f"{name}.kl", minimum=0.0
    )
    js = _numeric_vector(
        comparison.get("js_nats"),
        name=f"{name}.js",
        minimum=0.0,
        maximum=math.log(2.0) + 1e-12,
    )
    tv = _numeric_vector(
        comparison.get("total_variation"),
        name=f"{name}.tv",
        minimum=0.0,
        maximum=1.0,
    )
    top1 = _boolean_vector(comparison.get("top1_agreement"), name=f"{name}.top1")
    for summary_name, subset, token_count in (
        ("b0", slice(0, 1), 1),
        ("b1_to_b63", slice(1, CONTINUATION_TOKENS), 63),
    ):
        summary = _require_mapping(
            continuation.get(summary_name), name=f"{name}.{summary_name}"
        )
        if summary.get("tokens") != token_count:
            raise RuntimeError(f"{name}.{summary_name} token count changed")
        expected_values = {
            "candidate_accuracy": sum(candidate_correct[subset]) / token_count,
            "candidate_mean_nll_nats": sum(candidate_nll[subset]) / token_count,
            "mean_kl_gold_to_candidate_nats": sum(kl[subset]) / token_count,
        }
        for field, expected in expected_values.items():
            actual = _require_float(
                summary.get(field), name=f"{name}.{summary_name}.{field}"
            )
            _assert_close(actual, expected, name=f"{name}.{summary_name}.{field}")

    boundary = _validate_logits_metrics(
        result["boundary_logits_vs_pf_split"], name=f"{name}.boundary_logits"
    )
    if "relative_l2" not in boundary:
        raise RuntimeError(f"{name} boundary logits omit required relative L2")
    cache = _require_mapping(
        result["boundary_cache_vs_pf_split"], name=f"{name}.boundary_cache"
    )
    if cache.get("position") != 2559:
        raise RuntimeError(f"{name} boundary cache position is not 2559")
    layers = cache.get("layers")
    if not isinstance(layers, list) or len(layers) != EXPECTED_LAYERS:
        raise RuntimeError(f"{name} boundary cache must report 28 layers")
    key_errors: list[float] = []
    value_errors: list[float] = []
    for layer_index, layer_value in enumerate(layers):
        layer = _require_mapping(layer_value, name=f"{name}.layer[{layer_index}]")
        if layer.get("layer") != layer_index:
            raise RuntimeError(f"{name} cache layers are not ordered 0..27")
        key_errors.append(
            _validate_tensor_error(
                layer.get("key"), name=f"{name}.layer{layer_index}.key"
            )["relative_l2"]
        )
        value_errors.append(
            _validate_tensor_error(
                layer.get("value"), name=f"{name}.layer{layer_index}.value"
            )["relative_l2"]
        )

    greedy_summary: dict[str, Any] | None = None
    greedy_value = result["greedy_64"]
    if run_all_path_greedy:
        greedy = _require_mapping(greedy_value, name=f"{name}.greedy_64")
        if set(greedy) != {
            "candidate_sha256",
            "pf_split_gold_sha256",
            "candidate_vs_pf_split_gold",
            "candidate_vs_corpus",
        }:
            raise RuntimeError(f"{name}.greedy_64 fields differ from the frozen schema")
        _require_sha256(greedy["candidate_sha256"], name=f"{name}.candidate_sha")
        _require_sha256(greedy["pf_split_gold_sha256"], name=f"{name}.pf_split_sha")
        vs_gold = _validate_sequence_comparison(
            greedy["candidate_vs_pf_split_gold"], name=f"{name}.greedy_vs_gold"
        )
        vs_corpus = _validate_sequence_comparison(
            greedy["candidate_vs_corpus"], name=f"{name}.greedy_vs_corpus"
        )
        greedy_summary = {
            "greedy_vs_gold_exact_match": vs_gold["exact_match"],
            "greedy_vs_gold_token_agreement": vs_gold["token_agreement_rate"],
            "greedy_vs_corpus_exact_match": vs_corpus["exact_match"],
            "greedy_candidate_sha256": greedy["candidate_sha256"],
            "greedy_pf_split_gold_sha256": greedy["pf_split_gold_sha256"],
        }
    elif greedy_value is not None:
        raise RuntimeError(f"{name} has all-path greedy outside the frozen subset")

    budget = _validate_budget(
        result["oracle_state_budget"],
        case_id=case_id,
        spec=spec,
        kv_heads=kv_heads,
    )
    row: dict[str, Any] = {
        "path_id": path_id,
        "axis": spec["axis"],
        "corpus_top1_accuracy": float(sum(candidate_correct) / CONTINUATION_TOKENS),
        "corpus_nll_nats": float(sum(candidate_nll) / CONTINUATION_TOKENS),
        "gold_corpus_top1_accuracy": float(sum(gold_correct) / CONTINUATION_TOKENS),
        "gold_corpus_nll_nats": float(sum(gold_nll) / CONTINUATION_TOKENS),
        "gold_to_candidate_kl_nats": float(sum(kl) / CONTINUATION_TOKENS),
        "gold_candidate_js_nats": float(sum(js) / CONTINUATION_TOKENS),
        "gold_candidate_total_variation": float(sum(tv) / CONTINUATION_TOKENS),
        "gold_candidate_top1_agreement": float(sum(top1) / CONTINUATION_TOKENS),
        "b0_corpus_top1_accuracy": float(candidate_correct[0]),
        "b1_to_b63_corpus_top1_accuracy": float(sum(candidate_correct[1:]) / 63),
        "b0_kl_nats": kl[0],
        "b1_to_b63_kl_nats": float(sum(kl[1:]) / 63),
        "boundary_kl_nats": boundary["kl_nats"],
        "boundary_js_nats": boundary["js_nats"],
        "boundary_total_variation": boundary["total_variation"],
        "boundary_top1_agreement": boundary["top1_agreement"],
        "boundary_logits_relative_l2": boundary.get("relative_l2", 0.0),
        "boundary_key_relative_l2_by_layer": key_errors,
        "boundary_value_relative_l2_by_layer": value_errors,
        "oracle_budget": budget,
        "candidate_correct_vector": candidate_correct,
        "gold_correct_vector": gold_correct,
    }
    if greedy_summary is not None:
        row.update(greedy_summary)
    return row


def _validate_run_manifest(
    path: Path,
    *,
    variant: str,
) -> tuple[dict[str, Any], dict[str, Mapping[str, Any]]]:
    if variant not in MODEL_SPECS:
        raise ValueError(f"unknown frozen model variant {variant!r}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    expected_manifest_keys = {
        "schema_version",
        "protocol_version",
        "protocol_sha256",
        "variant",
        "experiment_labels",
        "model",
        "dtype",
        "attention_implementation",
        "batch_size",
        "workload",
        "num_shards",
        "shard_assignment",
        "paths",
        "plan",
        "greedy_plan",
        "contains_decoded_text",
        "contains_token_id_arrays",
        "timing_claim_allowed",
        "oracle_interventions_are_not_repairs",
        "provenance_sha256",
        "run_fingerprint",
        "prepared_at",
        "status",
    }
    if set(manifest) != expected_manifest_keys:
        raise RuntimeError("Qwen run manifest fields differ from the frozen schema")
    if manifest.get("schema_version") != RUN_SCHEMA_VERSION:
        raise RuntimeError("Qwen replication run manifest has an unexpected schema")
    expected_top = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_sha256": PROTOCOL_SHA256,
        "variant": variant,
        "experiment_labels": MODEL_SPECS[variant]["experiment_labels"],
        "dtype": "torch.bfloat16",
        "attention_implementation": "eager",
        "batch_size": 1,
        "num_shards": 2,
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
        "timing_claim_allowed": False,
        "oracle_interventions_are_not_repairs": True,
    }
    for field, expected in expected_top.items():
        if manifest.get(field) != expected:
            raise RuntimeError(f"Qwen manifest {field} differs from the protocol")
    model = _require_mapping(manifest.get("model"), name="manifest.model")
    frozen_model = MODEL_SPECS[variant]
    expected_model = {
        "variant": variant,
        "experiment_labels": frozen_model["experiment_labels"],
        "model_id": frozen_model["model_id"],
        "revision": frozen_model["model_revision"],
        "local_slug": frozen_model["local_slug"],
        "config_relative": frozen_model["config_relative"],
        "model_manifest_relative": frozen_model["model_manifest_relative"],
        "output_relative": frozen_model["output_relative"],
        "hidden_size": frozen_model["hidden_size"],
        "query_heads": frozen_model["query_heads"],
        "kv_heads": frozen_model["kv_heads"],
        "layers": frozen_model["layers"],
        "head_dim": frozen_model["head_dim"],
        "max_position_embeddings": frozen_model["max_position_embeddings"],
        "rope_theta": frozen_model["rope_theta"],
        "parameter_count": frozen_model["parameter_count"],
        "memory_ceiling_bytes": frozen_model["memory_ceiling_bytes"],
    }
    if set(model) != set(expected_model):
        raise RuntimeError("manifest.model fields differ from the frozen schema")
    for field, expected in expected_model.items():
        if model.get(field) != expected:
            raise RuntimeError(f"manifest.model.{field} differs from the protocol")
    workload = _require_mapping(manifest.get("workload"), name="manifest.workload")
    for field, expected in (
        ("regime", PRIMARY_REGIME),
        ("n", 2048),
        ("l", 512),
        ("mapped_tokens", MAPPED_TOKENS),
        ("b", 64),
        ("source_start", 128),
    ):
        if workload.get(field) != expected:
            raise RuntimeError(f"manifest.workload.{field} changed")
    _require_sha256(
        workload.get("sample_manifest_canonical_sha256"),
        name="manifest.workload.sample_manifest_canonical_sha256",
    )
    if manifest.get("paths") != list(PATH_SPECS):
        raise RuntimeError("manifest path grid differs from the frozen 12 paths")
    if manifest.get("shard_assignment") != "sample global_index modulo 2":
        raise RuntimeError("manifest shard assignment changed")

    fingerprint_payload = dict(manifest)
    for field in ("run_fingerprint", "prepared_at", "status"):
        fingerprint_payload.pop(field, None)
    if manifest.get("run_fingerprint") != canonical_sha256(fingerprint_payload):
        raise RuntimeError("Qwen run manifest fingerprint mismatch")
    if manifest.get("status") != "prepared_before_protocol_model_forward":
        raise RuntimeError("Qwen run was not prepared before model forward")
    if not isinstance(manifest.get("prepared_at"), str) or not manifest["prepared_at"]:
        raise RuntimeError("Qwen run manifest lacks a preparation timestamp")

    provenance = _require_mapping(
        manifest.get("provenance_sha256"), name="manifest.provenance_sha256"
    )
    required_provenance = {
        "protocol",
        "runner",
        "builder",
        "sample_manifest",
        "dataset_log",
        "tokenizer_identity",
        "analyzer",
        "cache_interventions",
        "cache_helper",
        "rope_helper",
        "e1_execution_helper",
        "model_config_yaml",
        "checkpoint_manifest",
        "checkpoint_manifest_builder",
        "environment_00_pip_freeze.txt",
        "environment_01_python_torch.txt",
        "environment_02_experiment.txt",
        "environment_03_torch-cu130.txt",
        "e4_protocol",
        "e4_runner",
        "e5_protocol",
        "e5_runner",
        "e5_analyzer",
        "e5_completion",
        "e5_analysis",
    }
    if not required_provenance.issubset(provenance):
        missing = sorted(required_provenance - set(provenance))
        raise RuntimeError(f"manifest provenance is incomplete: {missing}")
    for name, digest in provenance.items():
        _require_sha256(digest, name=f"manifest.provenance.{name}")
    if provenance.get("protocol") != PROTOCOL_SHA256:
        raise RuntimeError("manifest protocol provenance hash mismatch")
    if provenance.get("analyzer") != canonicalized_sha256_file(Path(__file__)):
        raise RuntimeError("manifest analyzer provenance does not bind this file")

    plan = manifest.get("plan")
    if not isinstance(plan, list) or len(plan) != EXPECTED_CASES:
        raise RuntimeError("Qwen run manifest must contain exactly 90 cases")
    entries: dict[str, Mapping[str, Any]] = {}
    sample_ids: set[str] = set()
    seed_counts: Counter[int] = Counter()
    expected_plan_keys = {
        "case_id",
        "sample_id",
        "global_index",
        "content_seed",
        "regime",
        "run_raw_control_greedy_64",
        "run_all_path_greedy_64",
        "token_hashes",
    }
    for expected_index, value in enumerate(plan):
        entry = _require_mapping(value, name=f"manifest.plan[{expected_index}]")
        if set(entry) != expected_plan_keys:
            raise RuntimeError("plan entry fields differ from the frozen schema")
        case_id = entry.get("case_id")
        sample_id = entry.get("sample_id")
        if not isinstance(case_id, str) or not case_id or case_id in entries:
            raise RuntimeError("plan has an invalid or duplicate case_id")
        if not isinstance(sample_id, str) or not sample_id or sample_id in sample_ids:
            raise RuntimeError("plan has an invalid or duplicate sample_id")
        if not case_id.startswith(f"{variant}--"):
            raise RuntimeError(f"{case_id} does not use its model-variant namespace")
        if not sample_id.startswith("qwen25-wt2-"):
            raise RuntimeError(f"{case_id} does not use a Qwen cohort sample ID")
        if entry.get("global_index") != expected_index:
            raise RuntimeError("plan global indices must be the ordered range 0..89")
        seed = _require_int(entry.get("content_seed"), name=f"{case_id}.seed")
        seed_counts[seed] += 1
        if entry.get("regime") != PRIMARY_REGIME:
            raise RuntimeError(f"{case_id} has the wrong regime")
        if entry.get("run_raw_control_greedy_64") is not True:
            raise RuntimeError(f"{case_id} must run raw-control greedy")
        if not isinstance(entry.get("run_all_path_greedy_64"), bool):
            raise RuntimeError(f"{case_id} all-path greedy flag is not Boolean")
        token_hashes = _require_mapping(
            entry.get("token_hashes"), name=f"{case_id}.token_hashes"
        )
        for token_name, digest in token_hashes.items():
            _require_sha256(digest, name=f"{case_id}.token_hashes.{token_name}")
        entries[case_id] = entry
        sample_ids.add(sample_id)
    if seed_counts != Counter({11: 30, 23: 30, 47: 30}):
        raise RuntimeError("plan strata differ from 30/30/30")

    expected_subset = _expected_all_path_greedy_subset(plan)
    declared_subset = [
        str(entry["sample_id"])
        for entry in plan
        if bool(entry["run_all_path_greedy_64"])
    ]
    if set(declared_subset) != set(expected_subset) or len(declared_subset) != 30:
        raise RuntimeError("plan all-path greedy subset differs from the frozen rank")
    greedy_plan = _require_mapping(
        manifest.get("greedy_plan"), name="manifest.greedy_plan"
    )
    expected_greedy_plan = {
        "raw_control_paths": [PF_CHUNK_PATH, RAW_PATH],
        "raw_control_case_count": 90,
        "oracle_all_path_case_count": 30,
        "oracle_all_path_sample_ids": declared_subset,
        "oracle_all_path_sample_ids_canonical_sha256": canonical_sha256(
            declared_subset
        ),
        "oracle_subset_selection": (
            "lowest SHA256(qwen-anatomy-greedy-v1|sample_id), ten per seed"
        ),
        "horizon": 64,
        "ignore_eos": True,
    }
    if dict(greedy_plan) != expected_greedy_plan:
        raise RuntimeError("manifest greedy plan differs from the frozen contract")
    return manifest, entries


def _validate_raw_quality_pair(
    value: Any,
    *,
    case_id: str,
    pf_row: Mapping[str, Any],
    raw_row: Mapping[str, Any],
) -> dict[str, Any]:
    pair = _require_mapping(value, name=f"{case_id}.raw_quality_pair")
    expected_keys = {
        "boundary_pf_chunk_vs_tx_raw",
        "teacher_forced_pf_chunk_vs_tx_raw",
        "greedy_64",
    }
    if set(pair) != expected_keys:
        raise RuntimeError(f"{case_id}.raw_quality_pair fields changed")
    boundary = _validate_logits_metrics(
        pair["boundary_pf_chunk_vs_tx_raw"],
        name=f"{case_id}.raw_quality_pair.boundary",
    )
    teacher = _require_mapping(
        pair["teacher_forced_pf_chunk_vs_tx_raw"],
        name=f"{case_id}.raw_quality_pair.teacher",
    )
    if set(teacher) != {"horizon", "pf_chunk", "tx_raw", "paired"}:
        raise RuntimeError(f"{case_id} raw teacher fields changed")
    if teacher.get("horizon") != CONTINUATION_TOKENS:
        raise RuntimeError(f"{case_id} raw teacher horizon is not 64")
    pf = _require_mapping(teacher["pf_chunk"], name=f"{case_id}.raw_teacher.pf")
    tx = _require_mapping(teacher["tx_raw"], name=f"{case_id}.raw_teacher.tx")
    if set(pf) != {"corpus_top1_correct", "corpus_nll_nats"} or set(tx) != set(pf):
        raise RuntimeError(f"{case_id} raw teacher path fields changed")
    pf_correct = _boolean_vector(
        pf["corpus_top1_correct"], name=f"{case_id}.raw_teacher.pf.correct"
    )
    tx_correct = _boolean_vector(
        tx["corpus_top1_correct"], name=f"{case_id}.raw_teacher.tx.correct"
    )
    pf_nll = _numeric_vector(
        pf["corpus_nll_nats"], name=f"{case_id}.raw_teacher.pf.nll", minimum=0.0
    )
    tx_nll = _numeric_vector(
        tx["corpus_nll_nats"], name=f"{case_id}.raw_teacher.tx.nll", minimum=0.0
    )
    if pf_correct != pf_row["candidate_correct_vector"]:
        raise RuntimeError(f"{case_id} raw pair PF correctness differs from PF path")
    if tx_correct != raw_row["candidate_correct_vector"]:
        raise RuntimeError(f"{case_id} raw pair TX correctness differs from raw path")
    _assert_close(
        sum(pf_nll) / 64,
        float(pf_row["corpus_nll_nats"]),
        name=f"{case_id}.raw_pair.pf_nll",
    )
    _assert_close(
        sum(tx_nll) / 64,
        float(raw_row["corpus_nll_nats"]),
        name=f"{case_id}.raw_pair.tx_nll",
    )
    paired = _require_mapping(teacher["paired"], name=f"{case_id}.raw_teacher.paired")
    if set(paired) != {
        "kl_pf_to_tx_nats",
        "js_nats",
        "total_variation",
        "top1_agreement",
    }:
        raise RuntimeError(f"{case_id} raw teacher paired fields changed")
    _numeric_vector(
        paired["kl_pf_to_tx_nats"], name=f"{case_id}.raw_pair.kl", minimum=0.0
    )
    _numeric_vector(
        paired["js_nats"],
        name=f"{case_id}.raw_pair.js",
        minimum=0.0,
        maximum=math.log(2.0) + 1e-12,
    )
    _numeric_vector(
        paired["total_variation"],
        name=f"{case_id}.raw_pair.tv",
        minimum=0.0,
        maximum=1.0,
    )
    teacher_top1 = _boolean_vector(
        paired["top1_agreement"], name=f"{case_id}.raw_pair.top1"
    )
    greedy = _require_mapping(pair["greedy_64"], name=f"{case_id}.raw_pair.greedy")
    if set(greedy) != {
        "pf_chunk_sha256",
        "tx_raw_sha256",
        "tx_raw_vs_pf_chunk",
    }:
        raise RuntimeError(f"{case_id} raw greedy fields changed")
    pf_sha = _require_sha256(greedy["pf_chunk_sha256"], name=f"{case_id}.raw.pf_sha")
    tx_sha = _require_sha256(greedy["tx_raw_sha256"], name=f"{case_id}.raw.tx_sha")
    greedy_comparison = _validate_sequence_comparison(
        greedy["tx_raw_vs_pf_chunk"], name=f"{case_id}.raw.greedy_comparison"
    )
    if greedy_comparison["exact_match"] != (pf_sha == tx_sha):
        raise RuntimeError(f"{case_id} raw greedy hashes disagree with exact_match")
    return {
        "boundary_top1_agreement": boundary["top1_agreement"],
        "teacher_top1_agreement": float(sum(teacher_top1) / 64),
        "greedy_exact_match": greedy_comparison["exact_match"],
        "pf_chunk_sha256": pf_sha,
        "tx_raw_sha256": tx_sha,
    }


def _validate_completion(
    raw_root: Path,
    *,
    variant: str,
    manifest: Mapping[str, Any],
    case_paths: Mapping[str, Path],
) -> dict[str, Any]:
    path = raw_root / "completion.json"
    if not path.is_file():
        raise RuntimeError("Qwen replication completion.json is missing")
    completion = json.loads(path.read_text(encoding="utf-8"))
    expected_keys = {
        "schema_version",
        "status",
        "variant",
        "model_id",
        "model_revision",
        "run_fingerprint",
        "complete_cases",
        "raw_control_greedy_cases",
        "all_path_greedy_cases",
        "correctness_gates",
        "aggregate_accuracy",
        "case_evidence",
        "contains_decoded_text",
        "contains_token_id_arrays",
        "completed_at",
    }
    if set(completion) != expected_keys:
        raise RuntimeError("completion fields differ from the frozen schema")
    frozen_model = MODEL_SPECS[variant]
    expected_scalars = {
        "schema_version": COMPLETION_SCHEMA_VERSION,
        "status": "complete",
        "variant": variant,
        "model_id": frozen_model["model_id"],
        "model_revision": frozen_model["model_revision"],
        "run_fingerprint": manifest["run_fingerprint"],
        "complete_cases": 90,
        "raw_control_greedy_cases": 90,
        "all_path_greedy_cases": 30,
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
    }
    for field, expected in expected_scalars.items():
        if completion.get(field) != expected:
            raise RuntimeError(f"completion.{field} differs from the frozen contract")
    if (
        not isinstance(completion.get("completed_at"), str)
        or not completion["completed_at"]
    ):
        raise RuntimeError("completion lacks completed_at")
    gates = _require_mapping(
        completion.get("correctness_gates"), name="completion.correctness_gates"
    )
    if dict(gates) != {
        "all_case_gates_passed": True,
        "pf_split_schedule_gate_at_most_0_01": True,
        "memory_ceiling_all_passed": True,
    }:
        raise RuntimeError("completion correctness gates did not all pass")
    aggregate = _require_mapping(
        completion.get("aggregate_accuracy"), name="completion.aggregate_accuracy"
    )
    if set(aggregate) != {
        PF_CHUNK_PATH,
        GOLD_PATH,
        RAW_PATH,
        "absolute_pf_split_minus_pf_chunk",
    }:
        raise RuntimeError("completion aggregate-accuracy fields changed")
    evidence = completion.get("case_evidence")
    if not isinstance(evidence, list) or len(evidence) != EXPECTED_CASES:
        raise RuntimeError("completion must contain exactly 90 case evidence rows")
    seen: set[str] = set()
    expected_case_order = [str(entry["case_id"]) for entry in manifest["plan"]]
    observed_case_order: list[str] = []
    for value in evidence:
        item = _require_mapping(value, name="completion.case_evidence")
        if set(item) != {"case_id", "path", "sha256"}:
            raise RuntimeError("completion case evidence fields changed")
        case_id = item.get("case_id")
        if case_id not in case_paths or case_id in seen:
            raise RuntimeError("completion has duplicate or off-plan case evidence")
        if not isinstance(item.get("path"), str):
            raise RuntimeError("completion case evidence path must be a string")
        if item.get("sha256") != canonicalized_sha256_file(case_paths[str(case_id)]):
            raise RuntimeError(f"completion case hash mismatch for {case_id}")
        seen.add(str(case_id))
        observed_case_order.append(str(case_id))
    if seen != set(case_paths):
        raise RuntimeError("completion case evidence is incomplete")
    if observed_case_order != expected_case_order:
        raise RuntimeError("completion case evidence is not in frozen plan order")
    return completion


def _load_and_flatten_cases(
    raw_root: Path,
    *,
    variant: str,
    manifest: Mapping[str, Any],
    plan_by_case: Mapping[str, Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Path], dict[str, Any]]:
    case_files = sorted(raw_root.glob("shard_*/cases/*.json"))
    if len(case_files) != EXPECTED_CASES:
        raise RuntimeError(
            f"expected exactly 90 Qwen case files, found {len(case_files)}"
        )
    model_spec = MODEL_SPECS[variant]
    kv_heads = int(model_spec["kv_heads"])
    case_paths: dict[str, Path] = {}
    rows: list[dict[str, Any]] = []
    spec_by_path = {str(spec["path"]): spec for spec in PATH_SPECS}
    case_top_keys = {
        "schema_version",
        "status",
        "case_id",
        "sample_id",
        "global_index",
        "content_seed",
        "regime",
        "variant",
        "model_id",
        "model_revision",
        "n",
        "l",
        "b",
        "run_fingerprint",
        "protocol_sha256",
        "shard",
        "oracle_address",
        "oracle_causal_intervention_not_a_deployable_repair",
        "greedy_plan",
        "token_hashes",
        "correctness_gates",
        "raw_quality_pair",
        "paths",
        "resource_accounting",
        "contains_decoded_text",
        "contains_token_id_arrays",
        "completed_at",
    }
    for case_path in case_files:
        case = json.loads(case_path.read_text(encoding="utf-8"))
        if set(case) != case_top_keys:
            raise RuntimeError(f"case fields differ from frozen schema: {case_path}")
        case_id = case.get("case_id")
        if not isinstance(case_id, str) or case_id not in plan_by_case:
            raise RuntimeError(f"off-plan Qwen case file: {case_path}")
        if case_id in case_paths:
            raise RuntimeError(f"duplicate Qwen case ID {case_id}")
        entry = plan_by_case[case_id]
        expected_identity = {
            "schema_version": CASE_SCHEMA_VERSION,
            "status": "complete",
            "case_id": case_id,
            "sample_id": entry["sample_id"],
            "global_index": entry["global_index"],
            "content_seed": entry["content_seed"],
            "regime": PRIMARY_REGIME,
            "variant": variant,
            "model_id": model_spec["model_id"],
            "model_revision": model_spec["model_revision"],
            "n": 2048,
            "l": 512,
            "b": 64,
            "run_fingerprint": manifest["run_fingerprint"],
            "protocol_sha256": PROTOCOL_SHA256,
            "shard": {"index": int(entry["global_index"]) % 2, "count": 2},
            "oracle_address": True,
            "oracle_causal_intervention_not_a_deployable_repair": True,
            "greedy_plan": {
                "raw_control_greedy_64": True,
                "all_path_greedy_64": entry["run_all_path_greedy_64"],
            },
            "token_hashes": entry["token_hashes"],
            "contains_decoded_text": False,
            "contains_token_id_arrays": False,
        }
        for field, expected in expected_identity.items():
            if case.get(field) != expected:
                raise RuntimeError(f"{case_id} identity mismatch: {field}")
        if not isinstance(case.get("completed_at"), str) or not case["completed_at"]:
            raise RuntimeError(f"{case_id} lacks completed_at")
        gates = _require_mapping(
            case["correctness_gates"], name=f"{case_id}.correctness_gates"
        )
        expected_gate_keys = {
            "independent_raw_anchor_boundary_logits_exact",
            "independent_raw_anchor_cache_exact",
            "independent_raw_anchor_boolean_correctness_exact",
            "full_gold_hybrid_equals_pf_split",
            "immutable_segments_unchanged_across_conditions",
            "cache_lengths",
        }
        if set(gates) != expected_gate_keys:
            raise RuntimeError(f"{case_id} correctness-gate fields changed")
        for field in expected_gate_keys - {"cache_lengths"}:
            if gates.get(field) is not True:
                raise RuntimeError(f"{case_id} correctness gate {field} failed")
        if gates.get("cache_lengths") != {
            "prefix": 2048,
            "pf_body": 2559,
            "boundary": 2560,
            "teacher_final": 2623,
        }:
            raise RuntimeError(f"{case_id} cache lengths differ from the protocol")

        resource = _require_mapping(
            case["resource_accounting"], name=f"{case_id}.resource_accounting"
        )
        if set(resource) != {
            "instrumented_wall_seconds_not_a_performance_metric",
            "peak_allocated_bytes_not_a_timing_metric",
            "memory_ceiling_bytes",
            "memory_ceiling_passed",
        }:
            raise RuntimeError(f"{case_id} resource-accounting fields changed")
        _require_float(
            resource["instrumented_wall_seconds_not_a_performance_metric"],
            name=f"{case_id}.instrumented_wall_seconds",
            minimum=0.0,
        )
        peak_bytes = _require_int(
            resource["peak_allocated_bytes_not_a_timing_metric"],
            name=f"{case_id}.peak_allocated_bytes",
            minimum=0,
        )
        if variant == "qwen2p5_7b_instruct":
            ceiling = 32 * 1024**3
            if (
                resource["memory_ceiling_bytes"] != ceiling
                or resource["memory_ceiling_passed"] is not True
                or peak_bytes > ceiling
            ):
                raise RuntimeError(f"{case_id} failed the frozen 32-GiB ceiling")
        elif (
            resource["memory_ceiling_bytes"] is not None
            or resource["memory_ceiling_passed"] is not True
        ):
            raise RuntimeError(f"{case_id} 1.5B memory-ceiling fields changed")

        paths = _require_mapping(case["paths"], name=f"{case_id}.paths")
        if set(paths) != set(PATH_IDS) or len(paths) != len(PATH_IDS):
            raise RuntimeError(f"{case_id} does not contain the exact 12 paths")
        flattened: dict[str, dict[str, Any]] = {}
        for path_id in PATH_IDS:
            row = _validate_path_result(
                paths[path_id],
                case_id=case_id,
                spec=spec_by_path[path_id],
                kv_heads=kv_heads,
                run_all_path_greedy=bool(entry["run_all_path_greedy_64"]),
            )
            row.update(
                {
                    "case_id": case_id,
                    "sample_id": entry["sample_id"],
                    "global_index": entry["global_index"],
                    "content_seed": entry["content_seed"],
                    "variant": variant,
                    "source_case_path": _repository_relative_or_input_path(case_path),
                    "source_case_sha256": canonicalized_sha256_file(case_path),
                }
            )
            flattened[path_id] = row

        gold = flattened[GOLD_PATH]
        if gold["candidate_correct_vector"] != gold["gold_correct_vector"]:
            raise RuntimeError(f"{case_id} PF-split candidate differs from gold")
        gold_vector = gold["gold_correct_vector"]
        for path_id, row in flattened.items():
            if row["gold_correct_vector"] != gold_vector:
                raise RuntimeError(f"{case_id}.{path_id} uses a different gold path")
        raw = flattened[RAW_PATH]
        boundary = flattened[BOUNDARY_PATH]
        for field in (
            "boundary_kl_nats",
            "boundary_js_nats",
            "boundary_total_variation",
            "boundary_top1_agreement",
            "boundary_logits_relative_l2",
            "b0_corpus_top1_accuracy",
            "b0_kl_nats",
        ):
            _assert_close(
                float(boundary[field]),
                float(raw[field]),
                name=f"{case_id}.boundary_control.{field}",
            )
        raw_pair = _validate_raw_quality_pair(
            case["raw_quality_pair"],
            case_id=case_id,
            pf_row=flattened[PF_CHUNK_PATH],
            raw_row=raw,
        )
        raw["raw_boundary_vs_pf_chunk_top1_agreement"] = raw_pair[
            "boundary_top1_agreement"
        ]
        raw["raw_teacher_vs_pf_chunk_top1_agreement"] = raw_pair[
            "teacher_top1_agreement"
        ]
        raw["raw_greedy_vs_pf_chunk_exact_match"] = raw_pair["greedy_exact_match"]

        if bool(entry["run_all_path_greedy_64"]):
            declared_gold_hashes = {
                row["greedy_pf_split_gold_sha256"] for row in flattened.values()
            }
            if len(declared_gold_hashes) != 1:
                raise RuntimeError(
                    f"{case_id} all-path greedy uses multiple gold hashes"
                )
            if (
                flattened[GOLD_PATH]["greedy_candidate_sha256"]
                != flattened[GOLD_PATH]["greedy_pf_split_gold_sha256"]
                or flattened[GOLD_PATH]["greedy_vs_gold_exact_match"] is not True
            ):
                raise RuntimeError(f"{case_id} PF-split greedy self-control failed")
            if (
                flattened[PF_CHUNK_PATH]["greedy_candidate_sha256"]
                != raw_pair["pf_chunk_sha256"]
                or flattened[RAW_PATH]["greedy_candidate_sha256"]
                != raw_pair["tx_raw_sha256"]
            ):
                raise RuntimeError(f"{case_id} raw/all-path greedy hashes disagree")
        rows.extend(flattened[path_id] for path_id in PATH_IDS)
        case_paths[case_id] = case_path
    if set(case_paths) != set(plan_by_case):
        raise RuntimeError("Qwen case plan is incomplete")
    completion = _validate_completion(
        raw_root,
        variant=variant,
        manifest=manifest,
        case_paths=case_paths,
    )
    return rows, case_paths, completion


def _matrix_from_rows(
    rows: Sequence[Mapping[str, Any]], field: str, ordered_case_ids: Sequence[str]
) -> np.ndarray:
    by_key = {(str(row["case_id"]), str(row["path_id"])): row for row in rows}
    matrix = np.asarray(
        [
            [float(by_key[(case_id, path_id)][field]) for path_id in PATH_IDS]
            for case_id in ordered_case_ids
        ],
        dtype=np.float64,
    )
    if matrix.shape != (EXPECTED_CASES, len(PATH_IDS)) or not np.isfinite(matrix).all():
        raise RuntimeError(f"case/path matrix {field} is incomplete or non-finite")
    return matrix


def _bootstrap_mean_matrix(matrix: np.ndarray, indices: np.ndarray) -> np.ndarray:
    return matrix[indices].mean(axis=1)


def _seed_estimates(
    accuracy: np.ndarray,
    strata: np.ndarray,
    path_index: int,
    *,
    normalized_defined: bool,
) -> dict[str, dict[str, float | None]]:
    raw_index = PATH_INDEX[RAW_PATH]
    gold_index = PATH_INDEX[GOLD_PATH]
    output: dict[str, dict[str, float | None]] = {}
    for seed in CONTENT_SEEDS:
        selected = strata == seed
        value = float(accuracy[selected, path_index].mean())
        raw = float(accuracy[selected, raw_index].mean())
        gold = float(accuracy[selected, gold_index].mean())
        gap = gold - raw
        recovery = (
            (value - raw) / gap
            if normalized_defined and gap > NORMALIZED_DENOMINATOR_FLOOR
            else None
        )
        output[str(seed)] = {
            "A_j": value,
            "A_raw": raw,
            "A_gold": gold,
            "A_j_minus_A_raw": value - raw,
            "A_j_minus_A_gold": value - gold,
            "raw_to_gold_gap": gap,
            "normalized_recovery_R": recovery,
        }
    return output


def _greedy_statistics(
    rows: Sequence[Mapping[str, Any]],
    *,
    ordered_plan: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    by_key = {(str(row["case_id"]), str(row["path_id"])): row for row in rows}
    strata_by_case = {
        str(entry["case_id"]): int(entry["content_seed"]) for entry in ordered_plan
    }
    ordered_case_ids = [str(entry["case_id"]) for entry in ordered_plan]
    subset = [
        case_id
        for case_id in ordered_case_ids
        if bool(
            next(e for e in ordered_plan if e["case_id"] == case_id)[
                "run_all_path_greedy_64"
            ]
        )
    ]
    if Counter(strata_by_case[case_id] for case_id in subset) != Counter(
        {11: 10, 23: 10, 47: 10}
    ):
        raise RuntimeError("all-path greedy subset is not the frozen 10/10/10 plan")

    subset_indices = stratified_bootstrap_indices(
        [strata_by_case[case_id] for case_id in subset],
        resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
        cases_per_seed=ALL_PATH_GREEDY_PER_SEED,
    )
    diagnostics: dict[str, Any] = {}
    for path_id in PATH_IDS:
        values = np.asarray(
            [
                float(bool(by_key[(case_id, path_id)]["greedy_vs_gold_exact_match"]))
                for case_id in subset
            ],
            dtype=np.float64,
        )
        bootstrap = values[subset_indices].mean(axis=1)
        diagnostics[path_id] = {
            "exact_match_numerator": int(values.sum()),
            "exact_match_denominator": 30,
            "exact_match_rate": float(values.mean()),
            "example_bootstrap_ci95_low": _percentile_interval(bootstrap)[0],
            "example_bootstrap_ci95_high": _percentile_interval(bootstrap)[1],
            "seed_stratum_numerators": {
                str(seed): int(
                    sum(
                        bool(by_key[(case_id, path_id)]["greedy_vs_gold_exact_match"])
                        for case_id in subset
                        if strata_by_case[case_id] == seed
                    )
                )
                for seed in CONTENT_SEEDS
            },
        }

    raw_pair = np.asarray(
        [
            float(
                bool(by_key[(case_id, RAW_PATH)]["raw_greedy_vs_pf_chunk_exact_match"])
            )
            for case_id in ordered_case_ids
        ],
        dtype=np.float64,
    )
    all_indices = stratified_bootstrap_indices(
        [strata_by_case[case_id] for case_id in ordered_case_ids]
    )
    raw_bootstrap = raw_pair[all_indices].mean(axis=1)
    raw_gate = {
        "exact_match_numerator": int(raw_pair.sum()),
        "exact_match_denominator": 90,
        "exact_match_rate": float(raw_pair.mean()),
        "example_bootstrap_ci95_low": _percentile_interval(raw_bootstrap)[0],
        "example_bootstrap_ci95_high": _percentile_interval(raw_bootstrap)[1],
        "passed_at_least_86_of_90": bool(raw_pair.sum() >= 86),
    }
    return diagnostics, raw_gate


def _replication_labels(
    summaries: Mapping[str, Mapping[str, Any]],
    contrasts: Sequence[Mapping[str, Any]],
    *,
    anatomy_eligible: bool,
    normalized_defined: bool,
) -> dict[str, Any]:
    contrast_by_id = {str(item["contrast_id"]): item for item in contrasts}

    def recovery(path: str) -> float:
        value = summaries[path]["normalized_recovery_R"]
        if not normalized_defined or value is None:
            raise RuntimeError("normalized recovery was requested while undefined")
        return float(value["point_estimate"])

    if not anatomy_eligible:
        return {
            name: {
                "label": "not_evaluable_no_failure_target",
                "criteria": {},
            }
            for name in (
                "v_dominance",
                "tail_localization",
                "error_magnitude_misranking",
                "normalized_middle_block_sufficiency",
            )
        }
    if not normalized_defined:
        return {
            name: {
                "label": "not_evaluable_undefined_normalized_recovery",
                "criteria": {},
            }
            for name in (
                "v_dominance",
                "tail_localization",
                "error_magnitude_misranking",
                "normalized_middle_block_sufficiency",
            )
        }

    component = contrast_by_id["value_patch_minus_key_patch"]
    v_seed = component["seed_stratum_accuracy_differences"]
    v_minus_k = recovery(V_PATCH_PATH) - recovery(K_PATCH_PATH)
    v_criteria = {
        "R_V_at_least_0_75": recovery(V_PATCH_PATH) >= 0.75,
        "R_V_minus_R_K_at_least_0_25": v_minus_k >= 0.25,
        "holm_rejects": bool(component["holm_reject_alpha_0_05"]),
        "V_exceeds_K_all_strata": all(float(value) > 0.0 for value in v_seed.values()),
    }
    if all(v_criteria.values()):
        v_label = "replicated"
    elif (
        -v_minus_k >= 0.25
        and component["holm_reject_alpha_0_05"]
        and all(float(value) < 0.0 for value in v_seed.values())
    ):
        v_label = "reversed"
    elif v_minus_k > 0.0:
        v_label = "weakened"
    else:
        v_label = "not_replicated"

    tail = summaries["token_tail_q15"]
    tail_contrast = contrast_by_id["tail_q15_minus_front_q15"]
    tail_seed_recovery = tail["seed_stratum_point_estimates"]
    tail_criteria = {
        "R_tail_at_least_0_50": recovery("token_tail_q15") >= 0.50,
        "simultaneous_lower_at_least_0_25": float(
            tail["simultaneous_normalized_recovery_ci95"]["low"]
        )
        >= 0.25,
        "positive_recovery_all_strata": all(
            value["normalized_recovery_R"] is not None
            and float(value["normalized_recovery_R"]) > 0.0
            for value in tail_seed_recovery.values()
        ),
        "holm_rejects_tail_vs_front": bool(tail_contrast["holm_reject_alpha_0_05"]),
        "tail_exceeds_front_all_strata": all(
            float(value) > 0.0
            for value in tail_contrast["seed_stratum_accuracy_differences"].values()
        ),
    }
    if all(tail_criteria.values()):
        tail_label = "replicated"
    elif tail_contrast["holm_reject_alpha_0_05"] and all(
        float(value) < 0.0
        for value in tail_contrast["seed_stratum_accuracy_differences"].values()
    ):
        tail_label = "reversed"
    elif recovery("token_tail_q15") > 0.0:
        tail_label = "weakened"
    else:
        tail_label = "not_replicated"

    error_contrast = contrast_by_id["tail_q15_minus_top_state_error_q15"]
    error_criteria = {
        "tail_exceeds_top_error": recovery("token_tail_q15")
        > recovery("token_top_state_error_oracle_q15"),
        "holm_rejects": bool(error_contrast["holm_reject_alpha_0_05"]),
        "same_positive_sign_all_strata": all(
            float(value) > 0.0
            for value in error_contrast["seed_stratum_accuracy_differences"].values()
        ),
    }
    if all(error_criteria.values()):
        error_label = "replicated"
    elif error_contrast["holm_reject_alpha_0_05"] and all(
        float(value) < 0.0
        for value in error_contrast["seed_stratum_accuracy_differences"].values()
    ):
        error_label = "reversed"
    elif error_criteria["tail_exceeds_top_error"]:
        error_label = "weakened"
    else:
        error_label = "not_replicated"

    middle = summaries[MIDDLE_PATH]
    middle_criteria = {
        "R_middle_at_least_0_50": recovery(MIDDLE_PATH) >= 0.50,
        "simultaneous_lower_at_least_0_25": float(
            middle["simultaneous_normalized_recovery_ci95"]["low"]
        )
        >= 0.25,
        "positive_recovery_all_strata": all(
            value["normalized_recovery_R"] is not None
            and float(value["normalized_recovery_R"]) > 0.0
            for value in middle["seed_stratum_point_estimates"].values()
        ),
    }
    if all(middle_criteria.values()):
        middle_label = "replicated"
    elif recovery(MIDDLE_PATH) > 0.0:
        middle_label = "weakened"
    else:
        middle_label = "not_replicated"

    return {
        "v_dominance": {"label": v_label, "criteria": v_criteria},
        "tail_localization": {"label": tail_label, "criteria": tail_criteria},
        "error_magnitude_misranking": {
            "label": error_label,
            "criteria": error_criteria,
        },
        "normalized_middle_block_sufficiency": {
            "label": middle_label,
            "criteria": middle_criteria,
        },
    }


def build_statistics(
    rows: Sequence[Mapping[str, Any]],
    *,
    plan: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build all frozen per-model absolute and conditional normalized results."""

    ordered_plan = sorted(plan, key=lambda entry: int(entry["global_index"]))
    if len(ordered_plan) != EXPECTED_CASES:
        raise RuntimeError("statistics require exactly 90 plan entries")
    ordered_case_ids = [str(entry["case_id"]) for entry in ordered_plan]
    strata = np.asarray([int(entry["content_seed"]) for entry in ordered_plan])
    indices = stratified_bootstrap_indices(strata.tolist())

    accuracy = _matrix_from_rows(rows, "corpus_top1_accuracy", ordered_case_ids)
    kl = _matrix_from_rows(rows, "gold_to_candidate_kl_nats", ordered_case_ids)
    bootstrap_accuracy = _bootstrap_mean_matrix(accuracy, indices)
    point_accuracy = accuracy.mean(axis=0)
    raw_index = PATH_INDEX[RAW_PATH]
    gold_index = PATH_INDEX[GOLD_PATH]
    pf_chunk_index = PATH_INDEX[PF_CHUNK_PATH]

    point_improvement = point_accuracy - point_accuracy[raw_index]
    point_vs_gold = point_accuracy - point_accuracy[gold_index]
    bootstrap_improvement = bootstrap_accuracy - bootstrap_accuracy[:, raw_index, None]
    bootstrap_vs_gold = bootstrap_accuracy - bootstrap_accuracy[:, gold_index, None]
    point_gap = float(point_accuracy[gold_index] - point_accuracy[raw_index])
    bootstrap_gap = bootstrap_accuracy[:, gold_index] - bootstrap_accuracy[:, raw_index]
    normalized_defined = bool(
        point_gap > NORMALIZED_DENOMINATOR_FLOOR
        and np.all(bootstrap_gap > NORMALIZED_DENOMINATOR_FLOOR)
    )
    point_recovery: np.ndarray | None = None
    bootstrap_recovery: np.ndarray | None = None
    if normalized_defined:
        point_recovery = point_improvement / point_gap
        bootstrap_recovery = bootstrap_improvement / bootstrap_gap[:, None]

    point_kl = kl.mean(axis=0)
    raw_kl = float(point_kl[raw_index])
    summaries: dict[str, dict[str, Any]] = {}
    for path_index, path_id in enumerate(PATH_IDS):
        recovery_summary = (
            _summary_interval(
                float(point_recovery[path_index]),
                bootstrap_recovery[:, path_index],
            )
            if normalized_defined
            and point_recovery is not None
            and bootstrap_recovery is not None
            else None
        )
        summaries[path_id] = {
            "path_id": path_id,
            "axis": PATH_SPECS[path_index]["axis"],
            "A_j": float(point_accuracy[path_index]),
            "A_raw": float(point_accuracy[raw_index]),
            "A_gold": float(point_accuracy[gold_index]),
            "raw_to_gold_gap": point_gap,
            "A_j_minus_A_raw": _summary_interval(
                float(point_improvement[path_index]),
                bootstrap_improvement[:, path_index],
            ),
            "A_j_minus_A_gold": _summary_interval(
                float(point_vs_gold[path_index]),
                bootstrap_vs_gold[:, path_index],
            ),
            "normalized_recovery_R": recovery_summary,
            "seed_stratum_point_estimates": _seed_estimates(
                accuracy,
                strata,
                path_index,
                normalized_defined=normalized_defined,
            ),
            "continuous_kl_recovery": (
                {
                    "R_KL": float(1.0 - point_kl[path_index] / raw_kl),
                    "numerator_mean_KL_pf_split_to_j": float(point_kl[path_index]),
                    "denominator_mean_KL_pf_split_to_raw": raw_kl,
                }
                if raw_kl > NORMALIZED_DENOMINATOR_FLOOR
                else None
            ),
        }

    secondary_fields = (
        "corpus_nll_nats",
        "gold_to_candidate_kl_nats",
        "gold_candidate_js_nats",
        "gold_candidate_total_variation",
        "gold_candidate_top1_agreement",
        "b0_corpus_top1_accuracy",
        "b1_to_b63_corpus_top1_accuracy",
        "b0_kl_nats",
        "b1_to_b63_kl_nats",
        "boundary_kl_nats",
        "boundary_js_nats",
        "boundary_total_variation",
        "boundary_top1_agreement",
        "boundary_logits_relative_l2",
    )
    for field in secondary_fields:
        matrix = _matrix_from_rows(rows, field, ordered_case_ids)
        bootstrap_matrix = _bootstrap_mean_matrix(matrix, indices)
        points = matrix.mean(axis=0)
        for path_index, path_id in enumerate(PATH_IDS):
            summaries[path_id].setdefault("secondary_quality_summaries", {})[field] = (
                _summary_interval(
                    float(points[path_index]), bootstrap_matrix[:, path_index]
                )
            )

    by_key = {(str(row["case_id"]), str(row["path_id"])): row for row in rows}
    for path_id in PATH_IDS:
        key_layers = np.asarray(
            [
                by_key[(case_id, path_id)]["boundary_key_relative_l2_by_layer"]
                for case_id in ordered_case_ids
            ],
            dtype=np.float64,
        )
        value_layers = np.asarray(
            [
                by_key[(case_id, path_id)]["boundary_value_relative_l2_by_layer"]
                for case_id in ordered_case_ids
            ],
            dtype=np.float64,
        )
        if key_layers.shape != (EXPECTED_CASES, EXPECTED_LAYERS):
            raise RuntimeError(f"{path_id} has an invalid key layer-error matrix")
        if (
            value_layers.shape != key_layers.shape
            or not np.isfinite(value_layers).all()
        ):
            raise RuntimeError(f"{path_id} has an invalid value layer-error matrix")
        summaries[path_id]["boundary_cache_relative_l2_by_layer"] = {
            "layers": list(range(EXPECTED_LAYERS)),
            "mean_key": [float(value) for value in key_layers.mean(axis=0)],
            "mean_value": [float(value) for value in value_layers.mean(axis=0)],
        }
        summaries[path_id]["oracle_state_budget"] = dict(
            by_key[(ordered_case_ids[0], path_id)]["oracle_budget"]
        )

    partial_indices = np.asarray(
        [PATH_INDEX[path] for path in PARTIAL_PATHS], dtype=np.int64
    )
    improvement_family = max_t_simultaneous_intervals(
        point_improvement[partial_indices], bootstrap_improvement[:, partial_indices]
    )
    improvement_family["paths"] = list(PARTIAL_PATHS)
    recovery_family: dict[str, Any] | None = None
    if (
        normalized_defined
        and point_recovery is not None
        and bootstrap_recovery is not None
    ):
        recovery_family = max_t_simultaneous_intervals(
            point_recovery[partial_indices], bootstrap_recovery[:, partial_indices]
        )
        recovery_family["paths"] = list(PARTIAL_PATHS)
    for local_index, path_id in enumerate(PARTIAL_PATHS):
        summaries[path_id]["simultaneous_accuracy_improvement_ci95"] = {
            "low": improvement_family["ci95_low"][local_index],
            "high": improvement_family["ci95_high"][local_index],
            "bootstrap_standard_error": improvement_family["bootstrap_standard_error"][
                local_index
            ],
            "degenerate": improvement_family["degenerate"][local_index],
        }
        summaries[path_id]["simultaneous_normalized_recovery_ci95"] = (
            {
                "low": recovery_family["ci95_low"][local_index],
                "high": recovery_family["ci95_high"][local_index],
                "bootstrap_standard_error": recovery_family["bootstrap_standard_error"][
                    local_index
                ],
                "degenerate": recovery_family["degenerate"][local_index],
            }
            if recovery_family is not None
            else None
        )

    contrasts: list[dict[str, Any]] = []
    p_values: list[float] = []
    for contrast_id, left, right in CONTRAST_SPECS:
        case_values = accuracy[:, PATH_INDEX[left]] - accuracy[:, PATH_INDEX[right]]
        point = float(case_values.mean())
        bootstrap = case_values[indices].mean(axis=1)
        p_value = centered_bootstrap_p_value(point, bootstrap)
        p_values.append(p_value)
        contrasts.append(
            {
                "contrast_id": contrast_id,
                "left": left,
                "right": right,
                "accuracy_difference": _summary_interval(point, bootstrap),
                "normalized_recovery_difference": (
                    point / point_gap if normalized_defined else None
                ),
                "seed_stratum_accuracy_differences": {
                    str(seed): float(case_values[strata == seed].mean())
                    for seed in CONTENT_SEEDS
                },
                "centered_bootstrap_p_value": p_value,
            }
        )
    for contrast, adjusted in zip(contrasts, holm_adjust(p_values), strict=True):
        contrast["holm_adjusted_p_value"] = adjusted
        contrast["holm_reject_alpha_0_05"] = bool(adjusted <= 0.05)

    pf_minus_raw = float(point_accuracy[pf_chunk_index] - point_accuracy[raw_index])
    raw_minus_pf_bootstrap = (
        bootstrap_accuracy[:, raw_index] - bootstrap_accuracy[:, pf_chunk_index]
    )
    raw_delta_ci = _percentile_interval(raw_minus_pf_bootstrap)
    raw_boundary_agreement = np.asarray(
        [
            float(
                by_key[(case_id, RAW_PATH)]["raw_boundary_vs_pf_chunk_top1_agreement"]
            )
            for case_id in ordered_case_ids
        ],
        dtype=np.float64,
    )
    raw_teacher_agreement = np.asarray(
        [
            float(by_key[(case_id, RAW_PATH)]["raw_teacher_vs_pf_chunk_top1_agreement"])
            for case_id in ordered_case_ids
        ],
        dtype=np.float64,
    )
    all_path_greedy, raw_greedy = _greedy_statistics(rows, ordered_plan=ordered_plan)
    raw_quality_components = {
        "point_pf_minus_tx_loss": pf_minus_raw,
        "point_loss_at_most_one_percentage_point": pf_minus_raw <= TASK_ACCURACY_LIMIT,
        "tx_minus_pf_percentile_ci95_low": raw_delta_ci[0],
        "tx_minus_pf_percentile_ci95_high": raw_delta_ci[1],
        "lower_ci_at_least_minus_one_percentage_point": raw_delta_ci[0]
        >= -TASK_ACCURACY_LIMIT,
        "boundary_immediate_top1_agreement": float(raw_boundary_agreement.mean()),
        "boundary_immediate_top1_agreement_at_least_0_99": bool(
            raw_boundary_agreement.mean() >= 0.99
        ),
        "teacher_forced_64_token_top1_agreement": _summary_interval(
            float(raw_teacher_agreement.mean()),
            raw_teacher_agreement[indices].mean(axis=1),
        ),
        "greedy_64_pf_chunk_vs_tx_raw": raw_greedy,
    }
    raw_quality_components["passed"] = bool(
        raw_quality_components["point_loss_at_most_one_percentage_point"]
        and raw_quality_components["lower_ci_at_least_minus_one_percentage_point"]
        and raw_quality_components["boundary_immediate_top1_agreement_at_least_0_99"]
        and raw_greedy["passed_at_least_86_of_90"]
    )
    anatomy_eligible = bool(
        pf_minus_raw > TASK_ACCURACY_LIMIT or raw_delta_ci[0] < -TASK_ACCURACY_LIMIT
    )
    labels = _replication_labels(
        summaries,
        contrasts,
        anatomy_eligible=anatomy_eligible,
        normalized_defined=normalized_defined,
    )
    for path_id in PATH_IDS:
        summaries[path_id]["greedy_64_vs_pf_split_30_case_diagnostic"] = (
            all_path_greedy[path_id]
        )

    return {
        "path_statistics": [summaries[path] for path in PATH_IDS],
        "normalized_recovery_contract": {
            "defined": normalized_defined,
            "observed_raw_to_gold_gap": point_gap,
            "minimum_bootstrap_raw_to_gold_gap": float(bootstrap_gap.min()),
            "floor": NORMALIZED_DENOMINATOR_FLOOR,
            "undefined_reason": (
                None
                if normalized_defined
                else "observed or at least one bootstrap denominator is <= 1e-12"
            ),
        },
        "simultaneous_inference": {
            "accuracy_improvement_over_raw": improvement_family,
            "normalized_recovery": recovery_family,
        },
        "preregistered_contrasts": contrasts,
        "raw_quality_equivalence": raw_quality_components,
        "anatomy_eligibility": {
            "eligible": anatomy_eligible,
            "rule": ("point PF-TX > 0.01 or lower 95% CI(TX-PF) < -0.01"),
        },
        "replication_labels": labels,
        "bootstrap_indices_sha256": hashlib.sha256(indices.tobytes()).hexdigest(),
    }


def build_cross_model_secondary(
    first_rows: Sequence[Mapping[str, Any]],
    first_plan: Sequence[Mapping[str, Any]],
    second_rows: Sequence[Mapping[str, Any]],
    second_plan: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build paired 7B-minus-1.5B secondary differences on identical Qwen cases."""

    first_order = sorted(first_plan, key=lambda item: int(item["global_index"]))
    second_order = sorted(second_plan, key=lambda item: int(item["global_index"]))
    identities_first = [
        (
            item["sample_id"],
            item["global_index"],
            item["content_seed"],
            item.get("token_hashes"),
        )
        for item in first_order
    ]
    identities_second = [
        (
            item["sample_id"],
            item["global_index"],
            item["content_seed"],
            item.get("token_hashes"),
        )
        for item in second_order
    ]
    if identities_first != identities_second or len(first_order) != EXPECTED_CASES:
        raise RuntimeError(
            "cross-model secondary requires identical ordered Qwen cases"
        )
    first_ids = [str(item["case_id"]) for item in first_order]
    second_ids = [str(item["case_id"]) for item in second_order]
    first_accuracy = _matrix_from_rows(first_rows, "corpus_top1_accuracy", first_ids)
    second_accuracy = _matrix_from_rows(second_rows, "corpus_top1_accuracy", second_ids)
    strata = [int(item["content_seed"]) for item in first_order]
    indices = stratified_bootstrap_indices(strata)

    def raw_loss(matrix: np.ndarray) -> np.ndarray:
        return matrix[:, PATH_INDEX[PF_CHUNK_PATH]] - matrix[:, PATH_INDEX[RAW_PATH]]

    def component_contrast(matrix: np.ndarray) -> np.ndarray:
        return matrix[:, PATH_INDEX[V_PATCH_PATH]] - matrix[:, PATH_INDEX[K_PATCH_PATH]]

    metrics: dict[str, Any] = {}
    for name, first_values, second_values in (
        ("raw_task_loss", raw_loss(first_accuracy), raw_loss(second_accuracy)),
        (
            "value_patch_minus_key_patch_accuracy",
            component_contrast(first_accuracy),
            component_contrast(second_accuracy),
        ),
    ):
        paired = second_values - first_values
        bootstrap = paired[indices].mean(axis=1)
        metrics[name] = {
            "direction": "Qwen2.5-7B-Instruct minus Qwen2.5-1.5B",
            "qwen1p5b_point": float(first_values.mean()),
            "qwen7b_point": float(second_values.mean()),
            "paired_difference": _summary_interval(float(paired.mean()), bootstrap),
            "seed_stratum_paired_differences": {
                str(seed): float(
                    paired[np.asarray(strata, dtype=np.int64) == seed].mean()
                )
                for seed in CONTENT_SEEDS
            },
        }
    return {
        "schema_version": CROSS_MODEL_SCHEMA_VERSION,
        "status": "complete",
        "secondary_descriptive_only": True,
        "paired_same_qwen_token_cases": True,
        "metrics": metrics,
        "interpretation_limit": (
            "Scale, instruction tuning, and KV-head count change together; no "
            "single causal explanation is assigned."
        ),
        "bootstrap_indices_sha256": hashlib.sha256(indices.tobytes()).hexdigest(),
    }


def _csv_case_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    excluded = {"candidate_correct_vector", "gold_correct_vector"}
    output: list[dict[str, Any]] = []
    for row in rows:
        flattened: dict[str, Any] = {}
        for key, value in row.items():
            if key in excluded:
                continue
            flattened[key] = (
                json.dumps(value, sort_keys=True, separators=(",", ":"))
                if isinstance(value, (list, dict))
                else value
            )
        output.append(flattened)
    return output


def _csv_group_rows(
    path_statistics: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for summary in path_statistics:
        row: dict[str, Any] = {
            "path_id": summary["path_id"],
            "axis": summary["axis"],
            "A_j": summary["A_j"],
            "A_raw": summary["A_raw"],
            "A_gold": summary["A_gold"],
            "raw_to_gold_gap": summary["raw_to_gold_gap"],
        }
        for name in ("A_j_minus_A_raw", "A_j_minus_A_gold"):
            for statistic, value in summary[name].items():
                row[f"{name}_{statistic}"] = value
        normalized = summary.get("normalized_recovery_R")
        if normalized is not None:
            for statistic, value in normalized.items():
                row[f"normalized_recovery_R_{statistic}"] = value
        simultaneous_absolute = summary.get("simultaneous_accuracy_improvement_ci95")
        if simultaneous_absolute is not None:
            row["simultaneous_accuracy_ci95_low"] = simultaneous_absolute["low"]
            row["simultaneous_accuracy_ci95_high"] = simultaneous_absolute["high"]
        simultaneous_normalized = summary.get("simultaneous_normalized_recovery_ci95")
        if simultaneous_normalized is not None:
            row["simultaneous_recovery_ci95_low"] = simultaneous_normalized["low"]
            row["simultaneous_recovery_ci95_high"] = simultaneous_normalized["high"]
        row["oracle_state_budget"] = json.dumps(
            summary["oracle_state_budget"],
            sort_keys=True,
            separators=(",", ":"),
        )
        output.append(row)
    return output


def _analyze_run(
    *,
    raw_root: Path,
    variant: str,
    protocol_path: Path,
    output_root: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    if canonicalized_sha256_file(protocol_path) != PROTOCOL_SHA256:
        raise RuntimeError("joint Qwen replication protocol hash mismatch")
    manifest_path = raw_root / "manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError("Qwen replication run manifest is missing")
    manifest, plan_by_case = _validate_run_manifest(manifest_path, variant=variant)
    rows, case_paths, completion = _load_and_flatten_cases(
        raw_root,
        variant=variant,
        manifest=manifest,
        plan_by_case=plan_by_case,
    )
    statistics = build_statistics(rows, plan=manifest["plan"])

    aggregate = {
        path_id: float(
            np.mean(
                [
                    row["corpus_top1_accuracy"]
                    for row in rows
                    if row["path_id"] == path_id
                ]
            )
        )
        for path_id in (PF_CHUNK_PATH, GOLD_PATH, RAW_PATH)
    }
    schedule_difference = abs(aggregate[GOLD_PATH] - aggregate[PF_CHUNK_PATH])
    if schedule_difference > TASK_ACCURACY_LIMIT + 1e-15:
        raise RuntimeError("PF-split versus PF-chunk exceeds one percentage point")
    aggregate["absolute_pf_split_minus_pf_chunk"] = schedule_difference
    completion_accuracy = _require_mapping(
        completion["aggregate_accuracy"], name="completion.aggregate_accuracy"
    )
    for field, expected in aggregate.items():
        actual = _require_float(
            completion_accuracy.get(field), name=f"completion.aggregate.{field}"
        )
        _assert_close(
            actual, expected, name=f"completion.aggregate.{field}", tolerance=1e-15
        )

    model_spec = MODEL_SPECS[variant]
    analysis: dict[str, Any] = {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "status": "complete",
        "protocol_version": PROTOCOL_VERSION,
        "protocol_sha256": PROTOCOL_SHA256,
        "variant": variant,
        "experiment_labels": model_spec["experiment_labels"],
        "model_id": model_spec["model_id"],
        "model_revision": model_spec["model_revision"],
        "counts": {
            "complete_cases": 90,
            "case_path_rows": len(rows),
            "paths_per_case": 12,
            "partial_interventions": 9,
            "raw_control_greedy_cases": 90,
            "all_path_greedy_cases": 30,
            "all_path_greedy_case_path_evaluations": 30 * 12,
        },
        "statistics_contract": {
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "confidence_interval": BOOTSTRAP_CONFIDENCE,
            "independent_unit": "one complete 64-token Qwen WikiText case",
            "paired_paths_within_cluster": True,
            "stratification": "30 cases independently resampled within seeds 11,23,47",
            "absolute_accuracy_max_t_family_size": 9,
            "conditional_normalized_recovery_max_t_family_size": 9,
            "preregistered_holm_family_size": 3,
            "centered_bootstrap_p_value": (
                "(1 + count(abs(theta_b-theta)>=abs(theta))) / 10001"
            ),
            "normalized_recovery_denominator_recomputed_per_replicate": True,
        },
        "correctness_gates": {
            "protocol_and_manifest_hashes_bound_before_execution": True,
            "cross_revision_qwen_token_stream_identity_bound": True,
            "independent_raw_anchor_exact": True,
            "full_gold_hybrid_reproduces_pf_split": True,
            "pf_split_vs_pf_chunk_absolute_accuracy_difference": schedule_difference,
            "pf_split_schedule_gate_at_most_0_01": True,
            "all_masks_and_role_specific_budgets_validated": True,
            "raw_control_greedy_present_on_all_90": True,
            "all_path_greedy_present_only_on_frozen_30": True,
            "no_case_omitted_replaced_or_duplicated": True,
            "memory_ceiling_gate_passed": True,
            "all_gates_passed": True,
        },
        **statistics,
        "source_evidence": {
            "raw_root": _repository_relative_or_input_path(raw_root),
            "manifest": _repository_relative_or_input_path(manifest_path),
            "manifest_sha256": canonicalized_sha256_file(manifest_path),
            "completion": _repository_relative_or_input_path(
                raw_root / "completion.json"
            ),
            "completion_sha256": canonicalized_sha256_file(raw_root / "completion.json"),
            "protocol": _repository_relative_or_input_path(protocol_path),
            "run_fingerprint": manifest["run_fingerprint"],
            "case_sha256": {
                case_id: canonicalized_sha256_file(path)
                for case_id, path in sorted(case_paths.items())
            },
        },
        "interpretation_limits": [
            "Gold-state patches are oracle interventions, not deployable repairs.",
            "Oracle state-cell fraction is not recomputation, traffic, or latency.",
            "These quality-only runs cannot reverse the system-level E4 NO-GO.",
            "Cross-model differences confound scale, tuning, and KV-head count.",
        ],
    }
    atomic_write_json(output_root / "analysis.json", analysis)
    atomic_write_csv(output_root / "case_rows.csv", _csv_case_rows(rows))
    atomic_write_csv(
        output_root / "group_rows.csv", _csv_group_rows(analysis["path_statistics"])
    )
    return analysis, rows, manifest


def analyze(
    *,
    raw_root: Path,
    variant: str,
    protocol_path: Path,
    output_root: Path,
) -> dict[str, Any]:
    """Validate and publish one complete frozen Qwen replication run."""

    analysis, _, _ = _analyze_run(
        raw_root=raw_root,
        variant=variant,
        protocol_path=protocol_path,
        output_root=output_root,
    )
    return analysis


def analyze_pair(
    *,
    qwen1p5b_raw_root: Path,
    qwen7b_raw_root: Path,
    protocol_path: Path,
    qwen1p5b_output_root: Path,
    qwen7b_output_root: Path,
    cross_output_path: Path,
) -> dict[str, Any]:
    """Analyze both runs and publish the preregistered cross-model secondary."""

    small_analysis, small_rows, small_manifest = _analyze_run(
        raw_root=qwen1p5b_raw_root,
        variant="qwen2p5_1p5b_base",
        protocol_path=protocol_path,
        output_root=qwen1p5b_output_root,
    )
    large_analysis, large_rows, large_manifest = _analyze_run(
        raw_root=qwen7b_raw_root,
        variant="qwen2p5_7b_instruct",
        protocol_path=protocol_path,
        output_root=qwen7b_output_root,
    )
    cross = build_cross_model_secondary(
        small_rows,
        small_manifest["plan"],
        large_rows,
        large_manifest["plan"],
    )
    cross["source_evidence"] = {
        "qwen1p5b_analysis_sha256": canonicalized_sha256_file(qwen1p5b_output_root / "analysis.json"),
        "qwen7b_analysis_sha256": canonicalized_sha256_file(qwen7b_output_root / "analysis.json"),
        "qwen1p5b_run_fingerprint": small_manifest["run_fingerprint"],
        "qwen7b_run_fingerprint": large_manifest["run_fingerprint"],
        "qwen1p5b_raw_quality_passed": small_analysis["raw_quality_equivalence"][
            "passed"
        ],
        "qwen7b_raw_quality_passed": large_analysis["raw_quality_equivalence"][
            "passed"
        ],
    }
    atomic_write_json(cross_output_path, cross)
    return cross


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        type=Path,
        default=PROJECT_ROOT / "experiments/E5B_E4C_E5C_PROTOCOL.md",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    single = subparsers.add_parser("single", help="analyze one model run")
    single.add_argument("--variant", choices=sorted(MODEL_SPECS), required=True)
    single.add_argument("--raw-root", type=Path, required=True)
    single.add_argument("--output-root", type=Path, required=True)
    pair = subparsers.add_parser("pair", help="analyze both runs and compare")
    pair.add_argument("--qwen1p5b-raw-root", type=Path, required=True)
    pair.add_argument("--qwen7b-raw-root", type=Path, required=True)
    pair.add_argument("--qwen1p5b-output-root", type=Path, required=True)
    pair.add_argument("--qwen7b-output-root", type=Path, required=True)
    pair.add_argument("--cross-output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "single":
        result = analyze(
            raw_root=args.raw_root,
            variant=args.variant,
            protocol_path=args.protocol,
            output_root=args.output_root,
        )
    else:
        result = analyze_pair(
            qwen1p5b_raw_root=args.qwen1p5b_raw_root,
            qwen7b_raw_root=args.qwen7b_raw_root,
            protocol_path=args.protocol,
            qwen1p5b_output_root=args.qwen1p5b_output_root,
            qwen7b_output_root=args.qwen7b_output_root,
            cross_output_path=args.cross_output,
        )
    print(
        json.dumps(
            {
                "status": result["status"],
                "schema_version": result["schema_version"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
