#!/usr/bin/env python3
"""Analyze the frozen E5 copied-span KV causal-patching audit.

The analyzer is intentionally CPU-only and independent of the model runner.  It
accepts exactly 90 complete atomic cases, keeps every 64-token continuation and
all 27 paths for a case in one paired cluster, and implements the frozen E5
statistics literally: seed-stratified 10,000-replicate bootstrap, two 24-path
max-T families, and eight centered-bootstrap contrasts with Holm correction.

Gold cache patches are oracle interventions.  Nothing emitted by this script is
an executable repair or a latency/quality Pareto result.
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

ANALYSIS_SCHEMA_VERSION = "e5-causal-patching-analysis-v1"
CASE_SCHEMA_VERSION = "e5-failure-anatomy-case-v1"
RUN_SCHEMA_VERSION = "e5-failure-anatomy-run-v1"
COMPLETION_SCHEMA_VERSION = "e5-failure-anatomy-completion-v1"
PROTOCOL_VERSION = "e5-kv-causal-patching-v1.0"
PROTOCOL_SHA256 = "7132dc95374e4f7d61d5038058b6ecc501f3f4e5afdacd8c7ef3c65d2ef335a4"

MODEL_ID = "HuggingFaceTB/SmolLM2-1.7B"
MODEL_REVISION = "effd688a12921b4cc83e3312b6feb579f70f9c71"
PRIMARY_REGIME = "primary_n2048_l512"
EXPECTED_CASES = 90
CONTENT_SEEDS = (11, 23, 47)
CASES_PER_SEED = 30
GREEDY_CASES_PER_SEED = 10
CONTINUATION_TOKENS = 64
MAPPED_TOKENS = 511
EXPECTED_LAYERS = 24
EXPECTED_KV_HEADS = 32
EXPECTED_HEAD_DIM = 64
BF16_BYTES = 2

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20_260_721
BOOTSTRAP_CONFIDENCE = 0.95
NORMALIZED_DENOMINATOR_FLOOR = 1e-12
TASK_ACCURACY_LIMIT = 0.01

CONTROL_PATHS = (
    "pf_chunk_e4",
    "pf_split_gold",
    "tx_raw",
    "tx_raw_gold_boundary_kv",
)
RAW_PATH = "tx_raw"
GOLD_PATH = "pf_split_gold"
BOUNDARY_PATH = "tx_raw_gold_boundary_kv"
COMPONENT_PATHS = ("gold_K_raw_V", "raw_K_gold_V")
TOKEN_BUDGETS = (("0.05", "q05", 26), ("0.15", "q15", 77), ("0.30", "q30", 154))
TOKEN_STRATEGIES = (
    "front",
    "center",
    "tail",
    "random",
    "top_state_error_oracle",
)
LAYER_PATHS = tuple(f"layers_{start:02d}_{start + 3:02d}" for start in range(0, 24, 4))

FROZEN_E4_HASHES = {
    "e4_protocol": "f880b82e8dc28d56287986f9337e629223a014b1ec207c8093da306d51bbbb7c",
    "e4_runner": "4f9db4747b4640227155304767f07c9514c24c66c2912a6c9f19f464206e3b2e",
    "e4_analyzer": "3b0ac0c86ea4315157ca6f6f0deecc75fa211c1eab851fba79832b800067e3bf",
    "e4_sample_manifest": "a5c268fe349d038f70821bef051cc1a2114e06f2f8bcf74250014917ecd220e8",
    "e4_run_manifest": "0312bc495eba553958617f73cdeccb95a4828adea1c090c4ca6f7475d53de66f",
    "e4_analysis": "30123314a4ff78c07036354bf97b213f975c87962c9d0230d41b0e9c90dddc37",
}


def intervention_specs() -> list[dict[str, Any]]:
    """Return the runner-independent frozen ordered 27-path grid."""

    specs: list[dict[str, Any]] = [
        {"path": "pf_chunk_e4", "axis": "control", "oracle_fraction": 1.0},
        {"path": "pf_split_gold", "axis": "control", "oracle_fraction": 1.0},
        {"path": "tx_raw", "axis": "control", "oracle_fraction": 0.0},
        {
            "path": BOUNDARY_PATH,
            "axis": "boundary_control",
            "oracle_fraction": None,
        },
    ]
    for budget_label, suffix, token_count in TOKEN_BUDGETS:
        for strategy in TOKEN_STRATEGIES:
            specs.append(
                {
                    "path": f"token_{strategy}_{suffix}",
                    "axis": "token",
                    "strategy": strategy,
                    "budget_label": budget_label,
                    "token_count": token_count,
                    "oracle_fraction": token_count / MAPPED_TOKENS,
                }
            )
    for start in range(0, EXPECTED_LAYERS, 4):
        specs.append(
            {
                "path": f"layers_{start:02d}_{start + 3:02d}",
                "axis": "layer",
                "layer_start": start,
                "layer_end_exclusive": start + 4,
                "oracle_fraction": 4 / EXPECTED_LAYERS,
            }
        )
    specs.extend(
        [
            {
                "path": "gold_K_raw_V",
                "axis": "component",
                "components": "key",
                "oracle_fraction": 0.5,
            },
            {
                "path": "raw_K_gold_V",
                "axis": "component",
                "components": "value",
                "oracle_fraction": 0.5,
            },
        ]
    )
    if len(specs) != 27 or len({spec["path"] for spec in specs}) != 27:
        raise AssertionError("the frozen E5 grid must contain 27 unique paths")
    return specs


PATH_SPECS = tuple(intervention_specs())
PATH_IDS = tuple(str(spec["path"]) for spec in PATH_SPECS)
PATH_INDEX = {path: index for index, path in enumerate(PATH_IDS)}
PARTIAL_PATHS = tuple(
    path for path in PATH_IDS if path not in {"pf_chunk_e4", GOLD_PATH, RAW_PATH}
)
TOKEN_PATHS = tuple(path for path in PATH_IDS if path.startswith("token_"))

CONTRAST_SPECS = (
    ("front_vs_tail_q05", "token_front_q05", "token_tail_q05"),
    ("front_vs_tail_q15", "token_front_q15", "token_tail_q15"),
    ("front_vs_tail_q30", "token_front_q30", "token_tail_q30"),
    ("front_vs_random_q05", "token_front_q05", "token_random_q05"),
    ("front_vs_random_q15", "token_front_q15", "token_random_q15"),
    ("front_vs_random_q30", "token_front_q30", "token_random_q30"),
    ("gold_K_raw_V_vs_raw_K_gold_V", "gold_K_raw_V", "raw_K_gold_V"),
    ("layers_00_03_vs_layers_20_23", "layers_00_03", "layers_20_23"),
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
    result = float(value)
    if not math.isfinite(result):
        raise RuntimeError(f"{name} must be finite")
    if minimum is not None and result < minimum:
        raise RuntimeError(f"{name} must be at least {minimum}")
    if maximum is not None and result > maximum:
        raise RuntimeError(f"{name} must be at most {maximum}")
    return result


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
    actual: float, expected: float, *, name: str, tolerance: float = 1e-12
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
) -> np.ndarray:
    """Return paired example indices, resampled independently within strata."""

    if resamples <= 0:
        raise ValueError("bootstrap resamples must be positive")
    if not strata:
        raise ValueError("bootstrap strata cannot be empty")
    labels = np.asarray(strata)
    if labels.ndim != 1:
        raise ValueError("bootstrap strata must be one-dimensional")
    generator = np.random.default_rng(seed)
    output = np.empty((resamples, labels.size), dtype=np.int64)
    cursor = 0
    for label in sorted(set(labels.tolist())):
        positions = np.flatnonzero(labels == label)
        draws = generator.integers(0, positions.size, size=(resamples, positions.size))
        output[:, cursor : cursor + positions.size] = positions[draws]
        cursor += positions.size
    if cursor != labels.size:
        raise AssertionError("stratified bootstrap did not cover every example")
    return output


def _percentile_interval(values: np.ndarray) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0 or not np.isfinite(array).all():
        raise ValueError("percentile interval input must be a finite vector")
    alpha = (1.0 - BOOTSTRAP_CONFIDENCE) / 2.0
    low, high = np.quantile(array, (alpha, 1.0 - alpha), method="linear")
    return float(low), float(high)


def max_t_simultaneous_intervals(
    point_estimates: Sequence[float],
    bootstrap_estimates: np.ndarray,
) -> dict[str, Any]:
    """Construct the frozen max-T family, including degenerate conditions."""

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
        raise ValueError("max-T inputs have incompatible or non-finite shapes")
    standard_errors = estimates.std(axis=0, ddof=1)
    active = standard_errors > 0.0
    if np.any(active):
        standardized = np.abs(
            (estimates[:, active] - points[active]) / standard_errors[active]
        )
        replicate_maximum = standardized.max(axis=1)
        critical = float(np.quantile(replicate_maximum, 0.95, method="linear"))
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
    """Return the exact frozen two-sided centered-bootstrap p-value."""

    theta = _require_float(point, name="contrast.point")
    estimates = np.asarray(bootstrap_estimates, dtype=np.float64)
    if estimates.ndim != 1 or estimates.size == 0 or not np.isfinite(estimates).all():
        raise ValueError("contrast bootstrap estimates must be a finite vector")
    extreme = np.count_nonzero(np.abs(estimates - theta) >= abs(theta))
    return float((1 + extreme) / (estimates.size + 1))


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm step-down adjustment with cap and sorted-order monotonicity."""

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


def _resolve_evidence_path(path_value: str, *, source_root: Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else source_root / path


def _expected_greedy_subset(plan: Sequence[Mapping[str, Any]]) -> list[str]:
    selected: list[str] = []
    for seed in CONTENT_SEEDS:
        group = [entry for entry in plan if int(entry["content_seed"]) == seed]
        if len(group) != CASES_PER_SEED:
            raise RuntimeError(f"content seed {seed} does not contain 30 plan entries")
        ranked = sorted(
            group,
            key=lambda entry: (
                hashlib.sha256(
                    f"e5-greedy-subset-v1|{entry['sample_id']}".encode("utf-8")
                ).digest(),
                str(entry["sample_id"]),
            ),
        )
        selected.extend(str(entry["sample_id"]) for entry in ranked[:10])
    return selected


def _validate_run_manifest(
    path: Path,
) -> tuple[dict[str, Any], dict[str, Mapping[str, Any]]]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != RUN_SCHEMA_VERSION:
        raise RuntimeError("E5 run manifest has an unexpected schema")
    expected_scalars = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_sha256": PROTOCOL_SHA256,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "dtype": "torch.bfloat16",
        "attention_implementation": "eager",
        "num_shards": 2,
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
        "performance_claim_allowed": False,
    }
    for field, expected in expected_scalars.items():
        if manifest.get(field) != expected:
            raise RuntimeError(f"E5 manifest {field} differs from the frozen contract")
    if manifest.get("workload") != {
        "regime": PRIMARY_REGIME,
        "n": 2048,
        "l": 512,
        "b": 64,
    }:
        raise RuntimeError("E5 manifest workload differs from the frozen contract")
    if manifest.get("paths") != list(PATH_SPECS):
        raise RuntimeError("E5 manifest path grid differs from the frozen 27 paths")

    run_fingerprint = manifest.get("run_fingerprint")
    if not isinstance(run_fingerprint, str) or not run_fingerprint:
        raise RuntimeError("E5 manifest lacks a run fingerprint")
    fingerprint_payload = dict(manifest)
    for field in ("run_fingerprint", "prepared_at", "status"):
        fingerprint_payload.pop(field, None)
    if canonical_sha256(fingerprint_payload) != run_fingerprint:
        raise RuntimeError("E5 run manifest fingerprint mismatch")
    if manifest.get("status") != "prepared_before_e5_model_execution":
        raise RuntimeError("E5 run manifest was not frozen before model execution")
    if not isinstance(manifest.get("prepared_at"), str) or not manifest["prepared_at"]:
        raise RuntimeError("E5 run manifest lacks its preparation timestamp")

    provenance = _require_mapping(manifest.get("provenance_sha256"), name="provenance")
    for name, expected in FROZEN_E4_HASHES.items():
        if provenance.get(name) != expected:
            raise RuntimeError(f"manifest does not preserve frozen E4 hash {name}")
    if provenance.get("e5_protocol") != PROTOCOL_SHA256:
        raise RuntimeError("manifest E5 protocol provenance hash mismatch")
    for name, digest in provenance.items():
        _require_sha256(digest, name=f"provenance.{name}")

    plan = manifest.get("plan")
    if not isinstance(plan, list) or len(plan) != EXPECTED_CASES:
        raise RuntimeError("E5 manifest must contain exactly 90 plan entries")
    entries: dict[str, Mapping[str, Any]] = {}
    seen_samples: set[str] = set()
    seed_counts: Counter[int] = Counter()
    for expected_index, raw_entry in enumerate(plan):
        entry = _require_mapping(raw_entry, name=f"plan[{expected_index}]")
        case_id = entry.get("case_id")
        sample_id = entry.get("sample_id")
        if not isinstance(case_id, str) or not case_id or case_id in entries:
            raise RuntimeError("E5 plan contains an invalid or duplicate case_id")
        if not isinstance(sample_id, str) or not sample_id or sample_id in seen_samples:
            raise RuntimeError("E5 plan contains an invalid or duplicate sample_id")
        if (
            _require_int(entry.get("global_index"), name=f"{case_id}.global_index")
            != expected_index
        ):
            raise RuntimeError("E5 plan global indices must be the ordered range 0..89")
        seed = _require_int(entry.get("content_seed"), name=f"{case_id}.content_seed")
        seed_counts[seed] += 1
        if entry.get("regime") != PRIMARY_REGIME:
            raise RuntimeError(f"{case_id} is not in the frozen primary regime")
        if not isinstance(entry.get("run_greedy_64"), bool):
            raise RuntimeError(f"{case_id}.run_greedy_64 must be boolean")
        evidence = _require_mapping(entry.get("e4_case"), name=f"{case_id}.e4_case")
        if not isinstance(evidence.get("path"), str):
            raise RuntimeError(f"{case_id}.e4_case.path must be a string")
        _require_sha256(evidence.get("sha256"), name=f"{case_id}.e4_case.sha256")
        entries[case_id] = entry
        seen_samples.add(sample_id)
    if seed_counts != Counter({11: 30, 23: 30, 47: 30}):
        raise RuntimeError("E5 plan content-seed strata differ from 30/30/30")

    greedy = _require_mapping(manifest.get("greedy_subset"), name="greedy_subset")
    expected_greedy = _expected_greedy_subset(plan)
    declared_greedy = [
        str(entry["sample_id"]) for entry in plan if entry["run_greedy_64"]
    ]
    if set(declared_greedy) != set(expected_greedy) or len(declared_greedy) != 30:
        raise RuntimeError(
            "E5 plan run_greedy_64 flags disagree with the frozen subset"
        )
    if (
        greedy.get("count") != 30
        or greedy.get("sample_ids") != declared_greedy
        or greedy.get("canonical_sha256") != canonical_sha256(declared_greedy)
    ):
        raise RuntimeError(
            "E5 manifest greedy subset differs from its frozen plan order"
        )
    return manifest, entries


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
        (index for index, item in enumerate(agreements) if not item), None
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


def _validate_budget(
    value: Any,
    *,
    case_id: str,
    spec: Mapping[str, Any],
) -> dict[str, Any]:
    path_id = str(spec["path"])
    if path_id == "pf_chunk_e4":
        if value is not None:
            raise RuntimeError("pf_chunk_e4 must not report an oracle state budget")
        return {"scope": "pf_chunk_control", "fraction": 1.0}
    budget = _require_mapping(value, name=f"{case_id}.{path_id}.oracle_state_budget")
    if path_id == BOUNDARY_PATH:
        if budget != {
            "scope": "boundary token outside mapped L-1 denominator",
            "selected_boundary_tokens": 1,
            "components": "both",
            "selected_layers": EXPECTED_LAYERS,
        }:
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
        not 0 <= item < MAPPED_TOKENS for item in tokens
    ):
        raise RuntimeError(
            f"{case_id}.{path_id} has duplicate/out-of-range token indices"
        )
    if layers != sorted(set(layers)) or any(
        not 0 <= item < EXPECTED_LAYERS for item in layers
    ):
        raise RuntimeError(
            f"{case_id}.{path_id} has duplicate/out-of-range layer indices"
        )

    components = budget.get("components")
    component_count = {"key": 1, "value": 1, "both": 2}.get(components)
    if component_count is None:
        raise RuntimeError(f"{case_id}.{path_id} has an invalid component selection")
    expected_tokens: list[int] | None
    expected_layers: list[int]
    expected_components: str
    axis = str(spec["axis"])
    if path_id == GOLD_PATH:
        expected_tokens = list(range(MAPPED_TOKENS))
        expected_layers = list(range(EXPECTED_LAYERS))
        expected_components = "both"
    elif path_id == RAW_PATH:
        expected_tokens = []
        expected_layers = list(range(EXPECTED_LAYERS))
        expected_components = "both"
    elif axis == "token":
        count = int(spec["token_count"])
        strategy = str(spec["strategy"])
        if strategy == "front":
            expected_tokens = list(range(count))
        elif strategy == "center":
            start = (MAPPED_TOKENS - count) // 2
            expected_tokens = list(range(start, start + count))
        elif strategy == "tail":
            expected_tokens = list(range(MAPPED_TOKENS - count, MAPPED_TOKENS))
        elif strategy == "random":
            ranked = sorted(
                range(MAPPED_TOKENS),
                key=lambda token: (
                    hashlib.sha256(
                        (
                            f"e5-token-random-v1|{case_id}|"
                            f"{spec['budget_label']}|{token}"
                        ).encode("utf-8")
                    ).digest(),
                    token,
                ),
            )
            expected_tokens = sorted(ranked[:count])
        else:
            expected_tokens = None
            if len(tokens) != count:
                raise RuntimeError(
                    f"{case_id}.{path_id} top-error mask has wrong count"
                )
        expected_layers = list(range(EXPECTED_LAYERS))
        expected_components = "both"
    elif axis == "layer":
        expected_tokens = list(range(MAPPED_TOKENS))
        expected_layers = list(
            range(int(spec["layer_start"]), int(spec["layer_end_exclusive"]))
        )
        expected_components = "both"
    elif axis == "component":
        expected_tokens = list(range(MAPPED_TOKENS))
        expected_layers = list(range(EXPECTED_LAYERS))
        expected_components = str(spec["components"])
    else:
        raise RuntimeError(f"{case_id}.{path_id} has an unknown budget axis")
    if expected_tokens is not None and tokens != expected_tokens:
        raise RuntimeError(
            f"{case_id}.{path_id} token mask differs from its frozen definition"
        )
    if layers != expected_layers or components != expected_components:
        raise RuntimeError(f"{case_id}.{path_id} layer/component mask is invalid")

    expected_total_elements = (
        2 * EXPECTED_LAYERS * EXPECTED_KV_HEADS * EXPECTED_HEAD_DIM * MAPPED_TOKENS
    )
    expected_restored_elements = (
        len(tokens)
        * len(layers)
        * component_count
        * EXPECTED_KV_HEADS
        * EXPECTED_HEAD_DIM
    )
    integer_expectations = {
        "total_tokens": MAPPED_TOKENS,
        "selected_tokens": len(tokens),
        "total_layers": EXPECTED_LAYERS,
        "selected_layers": len(layers),
        "selected_component_count": component_count,
        "logical_restored_elements": expected_restored_elements,
        "logical_total_segment_elements": expected_total_elements,
        "logical_restored_bytes": expected_restored_elements * BF16_BYTES,
        "logical_total_segment_bytes": expected_total_elements * BF16_BYTES,
    }
    for field, expected in integer_expectations.items():
        if budget.get(field) != expected:
            raise RuntimeError(
                f"{case_id}.{path_id}.{field} has an invalid budget value"
            )
    expected_fraction = expected_restored_elements / expected_total_elements
    for field, expected in (
        ("token_fraction", len(tokens) / MAPPED_TOKENS),
        ("layer_fraction", len(layers) / EXPECTED_LAYERS),
        ("restored_element_fraction", expected_fraction),
        ("restored_byte_fraction", expected_fraction),
    ):
        actual = _require_float(budget.get(field), name=f"{case_id}.{path_id}.{field}")
        _assert_close(actual, expected, name=f"{case_id}.{path_id}.{field}")
    if path_id not in CONTROL_PATHS:
        expected_hash = canonical_sha256(tokens)
        if budget.get("selected_token_indices_sha256") != expected_hash:
            raise RuntimeError(f"{case_id}.{path_id} selected-token hash mismatch")
    return {
        "scope": "mapped_segment",
        "fraction": expected_fraction,
        "logical_restored_elements": expected_restored_elements,
        "logical_restored_bytes": expected_restored_elements * BF16_BYTES,
        "selected_tokens": len(tokens),
        "selected_layers": len(layers),
        "components": components,
    }


def _validate_path_result(
    result_value: Any,
    *,
    case_id: str,
    spec: Mapping[str, Any],
    run_greedy: bool,
) -> dict[str, Any]:
    path_id = str(spec["path"])
    name = f"{case_id}.{path_id}"
    result = _require_mapping(result_value, name=name)
    continuation = _require_mapping(
        result.get("continuation"), name=f"{name}.continuation"
    )
    if continuation.get("horizon") != CONTINUATION_TOKENS:
        raise RuntimeError(f"{name} continuation horizon is not 64")
    gold = _require_mapping(continuation.get("gold"), name=f"{name}.continuation.gold")
    candidate = _require_mapping(
        continuation.get("candidate"), name=f"{name}.continuation.candidate"
    )
    comparison = _require_mapping(
        continuation.get("gold_vs_candidate"),
        name=f"{name}.continuation.gold_vs_candidate",
    )
    gold_correct = _boolean_vector(
        gold.get("corpus_top1_correct"), name=f"{name}.gold.corpus_top1_correct"
    )
    gold_nll = _numeric_vector(
        gold.get("corpus_nll_nats"), name=f"{name}.gold.corpus_nll_nats", minimum=0.0
    )
    candidate_correct = _boolean_vector(
        candidate.get("corpus_top1_correct"),
        name=f"{name}.candidate.corpus_top1_correct",
    )
    candidate_nll = _numeric_vector(
        candidate.get("corpus_nll_nats"),
        name=f"{name}.candidate.corpus_nll_nats",
        minimum=0.0,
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
        name=f"{name}.total_variation",
        minimum=0.0,
        maximum=1.0,
    )
    top1 = _boolean_vector(
        comparison.get("top1_agreement"), name=f"{name}.top1_agreement"
    )

    b0 = _require_mapping(continuation.get("b0"), name=f"{name}.b0")
    b1 = _require_mapping(continuation.get("b1_to_b63"), name=f"{name}.b1_to_b63")
    if b0.get("tokens") != 1 or b1.get("tokens") != 63:
        raise RuntimeError(f"{name} B[0]/B[1:64] token counts are invalid")
    summaries = (
        (b0, slice(0, 1), "b0"),
        (b1, slice(1, CONTINUATION_TOKENS), "b1_to_b63"),
    )
    for summary, subset, label in summaries:
        expected_values = {
            "candidate_accuracy": sum(candidate_correct[subset])
            / len(candidate_correct[subset]),
            "candidate_mean_nll_nats": sum(candidate_nll[subset])
            / len(candidate_nll[subset]),
            "mean_kl_gold_to_candidate_nats": sum(kl[subset]) / len(kl[subset]),
        }
        for field, expected in expected_values.items():
            actual = _require_float(summary.get(field), name=f"{name}.{label}.{field}")
            _assert_close(actual, expected, name=f"{name}.{label}.{field}")

    boundary_logits = _require_mapping(
        result.get("boundary_logits_vs_pf_split"), name=f"{name}.boundary_logits"
    )
    boundary_values = {
        "boundary_kl_nats": _require_float(
            boundary_logits.get("kl_nats"), name=f"{name}.boundary.kl", minimum=0.0
        ),
        "boundary_js_nats": _require_float(
            boundary_logits.get("js_nats"), name=f"{name}.boundary.js", minimum=0.0
        ),
        "boundary_total_variation": _require_float(
            boundary_logits.get("total_variation"),
            name=f"{name}.boundary.tv",
            minimum=0.0,
            maximum=1.0,
        ),
        "boundary_top1_agreement": _require_float(
            boundary_logits.get("top1_agreement"),
            name=f"{name}.boundary.top1",
            minimum=0.0,
            maximum=1.0,
        ),
    }
    tensor_error = _validate_tensor_error(
        boundary_logits.get("candidate_vs_gold_tensor"), name=f"{name}.boundary.tensor"
    )
    boundary_values["boundary_logits_relative_l2"] = tensor_error["relative_l2"]

    cache = _require_mapping(
        result.get("boundary_cache_vs_pf_split"), name=f"{name}.boundary_cache"
    )
    if cache.get("position") != 2559:
        raise RuntimeError(f"{name} boundary cache position is not N+L-1")
    layer_values = cache.get("layers")
    if not isinstance(layer_values, list) or len(layer_values) != EXPECTED_LAYERS:
        raise RuntimeError(f"{name} boundary cache must report 24 layers")
    key_relative_l2: list[float] = []
    value_relative_l2: list[float] = []
    for expected_layer, raw_layer in enumerate(layer_values):
        layer = _require_mapping(
            raw_layer, name=f"{name}.boundary_cache.layer[{expected_layer}]"
        )
        if layer.get("layer") != expected_layer:
            raise RuntimeError(f"{name} boundary cache layers are not ordered 0..23")
        key_relative_l2.append(
            _validate_tensor_error(
                layer.get("key"), name=f"{name}.layer{expected_layer}.key"
            )["relative_l2"]
        )
        value_relative_l2.append(
            _validate_tensor_error(
                layer.get("value"), name=f"{name}.layer{expected_layer}.value"
            )["relative_l2"]
        )

    greedy_value = result.get("greedy_64")
    greedy_summary: dict[str, Any] | None = None
    if run_greedy:
        greedy = _require_mapping(greedy_value, name=f"{name}.greedy_64")
        _require_sha256(
            greedy.get("candidate_sha256"), name=f"{name}.greedy.candidate_sha256"
        )
        _require_sha256(greedy.get("gold_sha256"), name=f"{name}.greedy.gold_sha256")
        vs_gold = _validate_sequence_comparison(
            greedy.get("candidate_vs_gold"), name=f"{name}.greedy.candidate_vs_gold"
        )
        vs_corpus = _validate_sequence_comparison(
            greedy.get("candidate_vs_corpus"), name=f"{name}.greedy.candidate_vs_corpus"
        )
        greedy_summary = {
            "greedy_vs_gold_exact_match": vs_gold["exact_match"],
            "greedy_vs_gold_token_agreement": vs_gold["token_agreement_rate"],
            "greedy_vs_corpus_exact_match": vs_corpus["exact_match"],
            "greedy_vs_corpus_token_agreement": vs_corpus["token_agreement_rate"],
        }
    elif greedy_value is not None:
        raise RuntimeError(
            f"{name} has greedy output outside the frozen 30-case subset"
        )

    budget = _validate_budget(
        result.get("oracle_state_budget"), case_id=case_id, spec=spec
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
        "boundary_key_relative_l2_by_layer": key_relative_l2,
        "boundary_value_relative_l2_by_layer": value_relative_l2,
        "oracle_budget": budget,
        "candidate_correct_vector": candidate_correct,
        "gold_correct_vector": gold_correct,
        **boundary_values,
    }
    if greedy_summary is not None:
        row.update(greedy_summary)
    return row


def _validate_completion(
    raw_root: Path,
    *,
    run_fingerprint: str,
    case_paths: Mapping[str, Path],
) -> dict[str, Any]:
    path = raw_root / "completion.json"
    if not path.is_file():
        raise RuntimeError(
            "E5 completion.json is missing; the 90-case run is incomplete"
        )
    completion = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "schema_version": COMPLETION_SCHEMA_VERSION,
        "status": "complete",
        "run_fingerprint": run_fingerprint,
        "complete_cases": EXPECTED_CASES,
        "greedy_cases": 30,
        "e4_reproduction_all_exact": True,
        "full_gold_hybrid_all_equal_pf_split": True,
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
    }
    for field, value in expected.items():
        if completion.get(field) != value:
            raise RuntimeError(f"E5 completion gate {field} is invalid")
    evidence = completion.get("case_evidence")
    if not isinstance(evidence, list) or len(evidence) != EXPECTED_CASES:
        raise RuntimeError("E5 completion must contain 90 case evidence rows")
    seen: set[str] = set()
    for item_value in evidence:
        item = _require_mapping(item_value, name="completion.case_evidence")
        case_id = item.get("case_id")
        if case_id not in case_paths or case_id in seen:
            raise RuntimeError("completion has off-plan or duplicate case evidence")
        seen.add(str(case_id))
        if item.get("sha256") != canonicalized_sha256_file(case_paths[str(case_id)]):
            raise RuntimeError(f"completion case hash mismatch for {case_id}")
    return completion


def _load_and_flatten_cases(
    raw_root: Path,
    *,
    manifest: Mapping[str, Any],
    plan_by_case: Mapping[str, Mapping[str, Any]],
    source_root: Path,
) -> tuple[list[dict[str, Any]], dict[str, Path], dict[str, Any]]:
    case_paths_list = sorted(raw_root.glob("shard_*/cases/*.json"))
    if len(case_paths_list) != EXPECTED_CASES:
        raise RuntimeError(
            f"expected exactly 90 complete E5 case files, found {len(case_paths_list)}"
        )
    case_paths: dict[str, Path] = {}
    rows: list[dict[str, Any]] = []
    case_payloads: dict[str, Any] = {}
    spec_by_path = {str(spec["path"]): spec for spec in PATH_SPECS}
    for path in case_paths_list:
        case = json.loads(path.read_text(encoding="utf-8"))
        case_id = case.get("case_id")
        if not isinstance(case_id, str) or case_id not in plan_by_case:
            raise RuntimeError(f"off-plan E5 case file: {path}")
        if case_id in case_paths:
            raise RuntimeError(f"duplicate E5 case_id {case_id}")
        entry = plan_by_case[case_id]
        expected_identity = {
            "schema_version": CASE_SCHEMA_VERSION,
            "status": "complete",
            "case_id": case_id,
            "sample_id": entry["sample_id"],
            "global_index": entry["global_index"],
            "content_seed": entry["content_seed"],
            "regime": PRIMARY_REGIME,
            "n": 2048,
            "l": 512,
            "b": 64,
            "run_fingerprint": manifest["run_fingerprint"],
            "protocol_sha256": PROTOCOL_SHA256,
            "shard": {"index": int(entry["global_index"]) % 2, "count": 2},
            "oracle_address": True,
            "oracle_causal_intervention_not_a_deployable_repair": True,
            "run_greedy_64": entry["run_greedy_64"],
            "contains_decoded_text": False,
            "contains_token_id_arrays": False,
        }
        for field, expected in expected_identity.items():
            if case.get(field) != expected:
                raise RuntimeError(f"{case_id} identity/gate mismatch: {field}")
        if case.get("token_hashes") != entry.get("token_hashes"):
            raise RuntimeError(f"{case_id} token hashes differ from the frozen plan")
        if case.get("full_gold_hybrid_equals_pf_split") is not True:
            raise RuntimeError(
                f"{case_id} failed the full-gold PF-split reproduction gate"
            )
        if case.get("immutable_segments_unchanged_across_conditions") is not True:
            raise RuntimeError(f"{case_id} lacks the immutable-segment gate assertion")

        reproduction = _require_mapping(
            case.get("e4_reproduction"), name=f"{case_id}.e4_reproduction"
        )
        if (
            reproduction.get("pf_chunk_boolean_correctness_exact") is not True
            or reproduction.get("tx_raw_boolean_correctness_exact") is not True
            or reproduction.get("aggregate_accuracy_tolerance_implied_by_exact_arrays")
            != 1e-6
            or reproduction.get("expected_case") != entry["e4_case"]
        ):
            raise RuntimeError(f"{case_id} failed its E4 reproduction declaration")
        expected_evidence = _require_mapping(
            entry["e4_case"], name=f"{case_id}.e4_case"
        )
        expected_path = _resolve_evidence_path(
            str(expected_evidence["path"]), source_root=source_root
        )
        if (
            not expected_path.is_file()
            or canonicalized_sha256_file(expected_path) != expected_evidence["sha256"]
        ):
            raise RuntimeError(f"{case_id} frozen E4 expected-case evidence changed")
        expected_e4 = json.loads(expected_path.read_text(encoding="utf-8"))
        if expected_e4.get("sample_id") != entry["sample_id"]:
            raise RuntimeError(f"{case_id} frozen E4 evidence names another sample")

        paths = _require_mapping(case.get("paths"), name=f"{case_id}.paths")
        if set(paths) != set(PATH_IDS) or len(paths) != len(PATH_IDS):
            raise RuntimeError(f"{case_id} does not contain the exact frozen 27 paths")
        flattened: dict[str, dict[str, Any]] = {}
        for path_id in PATH_IDS:
            path_row = _validate_path_result(
                paths[path_id],
                case_id=case_id,
                spec=spec_by_path[path_id],
                run_greedy=bool(entry["run_greedy_64"]),
            )
            path_row.update(
                {
                    "case_id": case_id,
                    "sample_id": entry["sample_id"],
                    "global_index": entry["global_index"],
                    "content_seed": entry["content_seed"],
                    "source_case_path": _repository_relative_or_input_path(path),
                    "source_case_sha256": canonicalized_sha256_file(path),
                }
            )
            flattened[path_id] = path_row
            rows.append(path_row)

        pf_vector = flattened["pf_chunk_e4"]["candidate_correct_vector"]
        tx_vector = flattened[RAW_PATH]["candidate_correct_vector"]
        expected_pf = (
            expected_e4.get("continuation", {}).get("pf", {}).get("corpus_top1_correct")
        )
        expected_tx = (
            expected_e4.get("continuation", {})
            .get("tx_b1", {})
            .get("corpus_top1_correct")
        )
        if pf_vector != expected_pf or tx_vector != expected_tx:
            raise RuntimeError(
                f"{case_id} does not exactly reproduce frozen E4 Boolean outcomes"
            )

        split_gold = flattened[GOLD_PATH]
        gold_vector = split_gold["gold_correct_vector"]
        if split_gold["candidate_correct_vector"] != gold_vector:
            raise RuntimeError(
                f"{case_id} PF-split candidate differs from its gold outcomes"
            )
        for path_id, path_row in flattened.items():
            if path_row["gold_correct_vector"] != gold_vector:
                raise RuntimeError(
                    f"{case_id}.{path_id} uses a different gold continuation"
                )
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
        case_paths[case_id] = path
        case_payloads[case_id] = case
    if set(case_paths) != set(plan_by_case):
        raise RuntimeError("E5 case plan is incomplete")
    completion = _validate_completion(
        raw_root,
        run_fingerprint=str(manifest["run_fingerprint"]),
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


def _seed_point_estimates(
    matrix: np.ndarray,
    strata: np.ndarray,
    path_index: int,
) -> dict[str, dict[str, float]]:
    output: dict[str, dict[str, float]] = {}
    raw_index = PATH_INDEX[RAW_PATH]
    gold_index = PATH_INDEX[GOLD_PATH]
    for seed in CONTENT_SEEDS:
        selected = strata == seed
        point = float(matrix[selected, path_index].mean())
        raw = float(matrix[selected, raw_index].mean())
        gold = float(matrix[selected, gold_index].mean())
        gap = gold - raw
        if gap <= NORMALIZED_DENOMINATOR_FLOOR:
            raise RuntimeError(f"seed {seed} raw-to-gold denominator is non-positive")
        output[str(seed)] = {
            "A_j": point,
            "A_raw": raw,
            "A_gold": gold,
            "A_j_minus_A_raw": point - raw,
            "A_j_minus_A_gold": point - gold,
            "raw_to_gold_gap": gap,
            "normalized_recovery_R": (point - raw) / gap,
        }
    return output


def _bootstrap_mean_matrix(matrix: np.ndarray, indices: np.ndarray) -> np.ndarray:
    return matrix[indices].mean(axis=1)


def _summary_interval(point: float, bootstrap_values: np.ndarray) -> dict[str, float]:
    low, high = _percentile_interval(bootstrap_values)
    return {
        "point_estimate": float(point),
        "percentile_ci95_low": low,
        "percentile_ci95_high": high,
    }


def _greedy_statistics(
    rows: Sequence[Mapping[str, Any]],
    *,
    ordered_case_ids: Sequence[str],
    strata_by_case: Mapping[str, int],
) -> dict[str, dict[str, Any]]:
    by_key = {(str(row["case_id"]), str(row["path_id"])): row for row in rows}
    greedy_cases = [
        case_id
        for case_id in ordered_case_ids
        if "greedy_vs_gold_exact_match" in by_key[(case_id, GOLD_PATH)]
    ]
    counts = Counter(strata_by_case[case_id] for case_id in greedy_cases)
    if len(greedy_cases) != 30 or counts != Counter({11: 10, 23: 10, 47: 10}):
        raise RuntimeError(
            "greedy analysis does not contain the frozen 10/10/10 subset"
        )
    indices = stratified_bootstrap_indices(
        [strata_by_case[case_id] for case_id in greedy_cases]
    )
    output: dict[str, dict[str, Any]] = {}
    for path_id in PATH_IDS:
        values = np.asarray(
            [
                float(bool(by_key[(case_id, path_id)]["greedy_vs_gold_exact_match"]))
                for case_id in greedy_cases
            ],
            dtype=np.float64,
        )
        estimates = values[indices].mean(axis=1)
        low, high = _percentile_interval(estimates)
        output[path_id] = {
            "exact_match_numerator": int(values.sum()),
            "exact_match_denominator": int(values.size),
            "exact_match_rate": float(values.mean()),
            "example_bootstrap_ci95_low": low,
            "example_bootstrap_ci95_high": high,
            "seed_stratum_numerators": {
                str(seed): int(
                    sum(
                        bool(by_key[(case_id, path_id)]["greedy_vs_gold_exact_match"])
                        for case_id in greedy_cases
                        if strata_by_case[case_id] == seed
                    )
                )
                for seed in CONTENT_SEEDS
            },
        }
    return output


def build_statistics(
    rows: Sequence[Mapping[str, Any]],
    *,
    plan: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build all frozen E5 estimates from already validated case/path rows."""

    ordered_plan = sorted(plan, key=lambda entry: int(entry["global_index"]))
    ordered_case_ids = [str(entry["case_id"]) for entry in ordered_plan]
    strata = np.asarray([int(entry["content_seed"]) for entry in ordered_plan])
    indices = stratified_bootstrap_indices(strata.tolist())
    accuracy = _matrix_from_rows(rows, "corpus_top1_accuracy", ordered_case_ids)
    kl = _matrix_from_rows(rows, "gold_to_candidate_kl_nats", ordered_case_ids)
    bootstrap_accuracy = _bootstrap_mean_matrix(accuracy, indices)

    raw_index = PATH_INDEX[RAW_PATH]
    gold_index = PATH_INDEX[GOLD_PATH]
    point_accuracy = accuracy.mean(axis=0)
    point_gap = float(point_accuracy[gold_index] - point_accuracy[raw_index])
    bootstrap_gap = bootstrap_accuracy[:, gold_index] - bootstrap_accuracy[:, raw_index]
    if point_gap <= NORMALIZED_DENOMINATOR_FLOOR or np.any(
        bootstrap_gap <= NORMALIZED_DENOMINATOR_FLOOR
    ):
        raise RuntimeError(
            "observed or bootstrap raw-to-gold denominator is non-positive or <=1e-12"
        )
    point_improvement = point_accuracy - point_accuracy[raw_index]
    point_vs_gold = point_accuracy - point_accuracy[gold_index]
    point_recovery = point_improvement / point_gap
    bootstrap_improvement = bootstrap_accuracy - bootstrap_accuracy[:, raw_index, None]
    bootstrap_vs_gold = bootstrap_accuracy - bootstrap_accuracy[:, gold_index, None]
    bootstrap_recovery = bootstrap_improvement / bootstrap_gap[:, None]

    point_kl = kl.mean(axis=0)
    raw_kl = float(point_kl[raw_index])
    if raw_kl <= NORMALIZED_DENOMINATOR_FLOOR:
        raise RuntimeError("PF-split-to-raw mean KL denominator is non-positive")

    summaries: dict[str, dict[str, Any]] = {}
    for path_index, path_id in enumerate(PATH_IDS):
        seed_points = _seed_point_estimates(accuracy, strata, path_index)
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
                float(point_vs_gold[path_index]), bootstrap_vs_gold[:, path_index]
            ),
            "normalized_recovery_R": _summary_interval(
                float(point_recovery[path_index]), bootstrap_recovery[:, path_index]
            ),
            "continuous_kl_recovery": {
                "R_KL": float(1.0 - point_kl[path_index] / raw_kl),
                "numerator_mean_KL_pf_split_to_j": float(point_kl[path_index]),
                "denominator_mean_KL_pf_split_to_raw": raw_kl,
            },
            "seed_stratum_point_estimates": seed_points,
            "task_accuracy_component": {
                "A_gold_minus_A_j": float(-point_vs_gold[path_index]),
                "maximum_allowed_loss": TASK_ACCURACY_LIMIT,
                "A_j_minus_A_gold_ci95_low": _percentile_interval(
                    bootstrap_vs_gold[:, path_index]
                )[0],
                "point_loss_at_most_one_percentage_point": bool(
                    -point_vs_gold[path_index] <= TASK_ACCURACY_LIMIT
                ),
                "lower_ci_at_least_minus_one_percentage_point": bool(
                    _percentile_interval(bootstrap_vs_gold[:, path_index])[0]
                    >= -TASK_ACCURACY_LIMIT
                ),
            },
        }
        summaries[path_id]["task_accuracy_component"]["passed"] = bool(
            summaries[path_id]["task_accuracy_component"][
                "point_loss_at_most_one_percentage_point"
            ]
            and summaries[path_id]["task_accuracy_component"][
                "lower_ci_at_least_minus_one_percentage_point"
            ]
        )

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
        if (
            key_layers.shape != (EXPECTED_CASES, EXPECTED_LAYERS)
            or value_layers.shape != key_layers.shape
            or not np.isfinite(key_layers).all()
            or not np.isfinite(value_layers).all()
        ):
            raise RuntimeError(f"{path_id} boundary-cache layer matrix is invalid")
        first_budget = by_key[(ordered_case_ids[0], path_id)]["oracle_budget"]
        summaries[path_id]["oracle_state_budget"] = {
            key: first_budget.get(key)
            for key in (
                "scope",
                "fraction",
                "logical_restored_elements",
                "logical_restored_bytes",
                "selected_tokens",
                "selected_layers",
                "components",
            )
            if key in first_budget
        }
        summaries[path_id]["boundary_cache_relative_l2_by_layer"] = {
            "layers": list(range(EXPECTED_LAYERS)),
            "mean_key": [float(value) for value in key_layers.mean(axis=0)],
            "mean_value": [float(value) for value in value_layers.mean(axis=0)],
        }

    partial_indices = np.asarray(
        [PATH_INDEX[path] for path in PARTIAL_PATHS], dtype=np.int64
    )
    improvement_family = max_t_simultaneous_intervals(
        point_improvement[partial_indices], bootstrap_improvement[:, partial_indices]
    )
    recovery_family = max_t_simultaneous_intervals(
        point_recovery[partial_indices], bootstrap_recovery[:, partial_indices]
    )
    for family in (improvement_family, recovery_family):
        family["paths"] = list(PARTIAL_PATHS)
    for local_index, path_id in enumerate(PARTIAL_PATHS):
        summaries[path_id]["simultaneous_accuracy_improvement_ci95"] = {
            "low": improvement_family["ci95_low"][local_index],
            "high": improvement_family["ci95_high"][local_index],
            "bootstrap_standard_error": improvement_family["bootstrap_standard_error"][
                local_index
            ],
            "degenerate": improvement_family["degenerate"][local_index],
        }
        summaries[path_id]["simultaneous_normalized_recovery_ci95"] = {
            "low": recovery_family["ci95_low"][local_index],
            "high": recovery_family["ci95_high"][local_index],
            "bootstrap_standard_error": recovery_family["bootstrap_standard_error"][
                local_index
            ],
            "degenerate": recovery_family["degenerate"][local_index],
        }

    contrasts: list[dict[str, Any]] = []
    raw_p_values: list[float] = []
    for contrast_id, left, right in CONTRAST_SPECS:
        case_values = accuracy[:, PATH_INDEX[left]] - accuracy[:, PATH_INDEX[right]]
        point = float(case_values.mean())
        bootstrap_values = case_values[indices].mean(axis=1)
        p_value = centered_bootstrap_p_value(point, bootstrap_values)
        raw_p_values.append(p_value)
        seed_points = {
            str(seed): float(case_values[strata == seed].mean())
            for seed in CONTENT_SEEDS
        }
        contrasts.append(
            {
                "contrast_id": contrast_id,
                "left": left,
                "right": right,
                "accuracy_difference": _summary_interval(point, bootstrap_values),
                "normalized_recovery_difference": point / point_gap,
                "seed_stratum_accuracy_differences": seed_points,
                "centered_bootstrap_p_value": p_value,
            }
        )
    adjusted = holm_adjust(raw_p_values)
    for contrast, adjusted_value in zip(contrasts, adjusted, strict=True):
        contrast["holm_adjusted_p_value"] = adjusted_value
        contrast["holm_reject_alpha_0_05"] = bool(adjusted_value <= 0.05)

    localized_candidates: list[str] = []
    eligible_localization = (
        tuple(path for path in TOKEN_PATHS if path.endswith(("q05", "q15")))
        + LAYER_PATHS
    )
    for path_id in eligible_localization:
        summary = summaries[path_id]
        if (
            summary["normalized_recovery_R"]["point_estimate"] >= 0.50
            and summary["simultaneous_normalized_recovery_ci95"]["low"] >= 0.25
            and all(
                seed_summary["normalized_recovery_R"] > 0.0
                for seed_summary in summary["seed_stratum_point_estimates"].values()
            )
        ):
            localized_candidates.append(path_id)

    component_contrast = next(
        contrast
        for contrast in contrasts
        if contrast["contrast_id"] == "gold_K_raw_V_vs_raw_K_gold_V"
    )
    dominant_components: list[str] = []
    for path_id, other, expected_sign in (
        ("gold_K_raw_V", "raw_K_gold_V", 1),
        ("raw_K_gold_V", "gold_K_raw_V", -1),
    ):
        recovery_difference = (
            summaries[path_id]["normalized_recovery_R"]["point_estimate"]
            - summaries[other]["normalized_recovery_R"]["point_estimate"]
        )
        seed_signs = component_contrast["seed_stratum_accuracy_differences"].values()
        if (
            summaries[path_id]["normalized_recovery_R"]["point_estimate"] >= 0.75
            and recovery_difference >= 0.25
            and component_contrast["holm_reject_alpha_0_05"]
            and all(expected_sign * value > 0.0 for value in seed_signs)
        ):
            dominant_components.append(path_id)

    distributed = bool(
        all(
            summaries[path]["simultaneous_normalized_recovery_ci95"]["high"] < 0.50
            for path in TOKEN_PATHS
        )
        and all(
            summaries[path]["simultaneous_normalized_recovery_ci95"]["high"] < 0.50
            for path in LAYER_PATHS
        )
        and all(
            summaries[path]["simultaneous_normalized_recovery_ci95"]["high"] < 0.75
            for path in COMPONENT_PATHS
        )
    )

    strata_by_case = {
        str(entry["case_id"]): int(entry["content_seed"]) for entry in ordered_plan
    }
    greedy = _greedy_statistics(
        rows, ordered_case_ids=ordered_case_ids, strata_by_case=strata_by_case
    )
    for path_id in PATH_IDS:
        summaries[path_id]["greedy_64_vs_pf_split"] = greedy[path_id]

    return {
        "path_statistics": [summaries[path_id] for path_id in PATH_IDS],
        "simultaneous_inference": {
            "accuracy_improvement_over_raw": improvement_family,
            "normalized_recovery": recovery_family,
        },
        "preregistered_contrasts": contrasts,
        "frozen_interpretation": {
            "localized_effect": bool(localized_candidates),
            "localized_paths": localized_candidates,
            "dominant_component": dominant_components[0]
            if dominant_components
            else None,
            "marginally_distributed_under_tested_interventions": distributed,
            "interaction_scope_limit": (
                "The frozen marginal masks do not rule out an untested "
                "token-by-layer-by-component interaction."
            ),
        },
        "bootstrap_indices_sha256": hashlib.sha256(indices.tobytes()).hexdigest(),
    }


def _csv_case_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    excluded = {"candidate_correct_vector", "gold_correct_vector"}
    for row in rows:
        flat: dict[str, Any] = {}
        for key, value in row.items():
            if key in excluded:
                continue
            if isinstance(value, (list, dict)):
                flat[key] = json.dumps(value, sort_keys=True, separators=(",", ":"))
            else:
                flat[key] = value
        output.append(flat)
    return output


def _csv_group_rows(
    path_statistics: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for summary in path_statistics:
        row: dict[str, Any] = {
            "path_id": summary["path_id"],
            "axis": summary["axis"],
            "A_j": summary["A_j"],
            "A_raw": summary["A_raw"],
            "A_gold": summary["A_gold"],
            "raw_to_gold_gap": summary["raw_to_gold_gap"],
        }
        for name in ("A_j_minus_A_raw", "A_j_minus_A_gold", "normalized_recovery_R"):
            for statistic, value in summary[name].items():
                row[f"{name}_{statistic}"] = value
        for name, value in summary["continuous_kl_recovery"].items():
            row[f"continuous_kl_{name}"] = value
        row["oracle_state_budget"] = json.dumps(
            summary["oracle_state_budget"], sort_keys=True, separators=(",", ":")
        )
        row["secondary_quality_summaries"] = json.dumps(
            summary["secondary_quality_summaries"],
            sort_keys=True,
            separators=(",", ":"),
        )
        row["boundary_cache_relative_l2_by_layer"] = json.dumps(
            summary["boundary_cache_relative_l2_by_layer"],
            sort_keys=True,
            separators=(",", ":"),
        )
        row["seed_stratum_point_estimates"] = json.dumps(
            summary["seed_stratum_point_estimates"],
            sort_keys=True,
            separators=(",", ":"),
        )
        row["task_accuracy_component_passed"] = summary["task_accuracy_component"][
            "passed"
        ]
        row["greedy_exact_match_numerator"] = summary["greedy_64_vs_pf_split"][
            "exact_match_numerator"
        ]
        row["greedy_exact_match_denominator"] = summary["greedy_64_vs_pf_split"][
            "exact_match_denominator"
        ]
        for interval_name in (
            "simultaneous_accuracy_improvement_ci95",
            "simultaneous_normalized_recovery_ci95",
        ):
            if interval_name in summary:
                for statistic, value in summary[interval_name].items():
                    row[f"{interval_name}_{statistic}"] = value
        rows.append(row)
    return rows


def analyze(
    *,
    raw_root: Path,
    protocol_path: Path,
    output_root: Path,
    source_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Validate, analyze, and atomically publish the complete frozen E5 run."""

    if canonicalized_sha256_file(protocol_path) != PROTOCOL_SHA256:
        raise RuntimeError(
            "E5 protocol file does not match the frozen analysis protocol"
        )
    manifest_path = raw_root / "manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError("E5 run manifest is missing")
    manifest, plan_by_case = _validate_run_manifest(manifest_path)
    rows, case_paths, completion = _load_and_flatten_cases(
        raw_root,
        manifest=manifest,
        plan_by_case=plan_by_case,
        source_root=source_root,
    )
    statistics = build_statistics(rows, plan=manifest["plan"])

    pf_chunk_accuracy = float(
        np.mean(
            [
                row["corpus_top1_accuracy"]
                for row in rows
                if row["path_id"] == "pf_chunk_e4"
            ]
        )
    )
    pf_split_accuracy = float(
        np.mean(
            [row["corpus_top1_accuracy"] for row in rows if row["path_id"] == GOLD_PATH]
        )
    )
    schedule_difference = abs(pf_split_accuracy - pf_chunk_accuracy)
    if schedule_difference > TASK_ACCURACY_LIMIT + 1e-15:
        raise RuntimeError("PF-split versus PF-chunk exceeds one percentage point")
    completion_accuracy = _require_mapping(
        completion.get("aggregate_accuracy"), name="completion.aggregate_accuracy"
    )
    aggregate_expected = {
        "pf_chunk_e4": pf_chunk_accuracy,
        "pf_split_gold": pf_split_accuracy,
        "tx_raw": float(
            np.mean(
                [
                    row["corpus_top1_accuracy"]
                    for row in rows
                    if row["path_id"] == RAW_PATH
                ]
            )
        ),
        "absolute_pf_split_minus_pf_chunk": schedule_difference,
    }
    for field, expected in aggregate_expected.items():
        actual = _require_float(
            completion_accuracy.get(field), name=f"completion.{field}"
        )
        _assert_close(actual, expected, name=f"completion.{field}", tolerance=1e-15)
    if completion_accuracy.get("pf_split_schedule_gate_at_most_0.01") is not True:
        raise RuntimeError("completion does not record the PF schedule gate as passed")

    analysis: dict[str, Any] = {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "status": "complete",
        "counts": {
            "complete_cases": EXPECTED_CASES,
            "case_path_rows": len(rows),
            "paths_per_case": len(PATH_IDS),
            "partial_interventions": len(PARTIAL_PATHS),
            "greedy_cases": 30,
            "greedy_case_path_evaluations": 30 * len(PATH_IDS),
        },
        "statistics_contract": {
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "confidence_interval": BOOTSTRAP_CONFIDENCE,
            "independent_unit": "one complete 64-token E4 example",
            "paired_paths_within_cluster": True,
            "stratification": "30 cases resampled independently within each of seeds 11,23,47",
            "accuracy_max_t_family_size": len(PARTIAL_PATHS),
            "normalized_recovery_max_t_family_size": len(PARTIAL_PATHS),
            "preregistered_holm_family_size": len(CONTRAST_SPECS),
            "centered_bootstrap_p_value": (
                "(1 + count(abs(theta_b-theta)>=abs(theta))) / 10001"
            ),
            "normalized_recovery_denominator_recomputed_per_replicate": True,
        },
        "correctness_gates": {
            "frozen_e4_hashes_bound_in_pre_execution_manifest": True,
            "model_revision_dtype_attention_architecture_frozen": True,
            "tx_raw_reproduces_e4_boolean_correctness_exactly": True,
            "pf_chunk_reproduces_e4_boolean_correctness_exactly": True,
            "full_gold_hybrid_reproduces_pf_split": True,
            "pf_split_vs_pf_chunk_absolute_accuracy_difference": schedule_difference,
            "pf_split_schedule_gate_at_most_0_01": True,
            "all_masks_validated_for_count_range_uniqueness_and_frozen_hash": True,
            "immutable_raw_gold_segments_asserted_unchanged": True,
            "no_case_omitted_replaced_or_duplicated": True,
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
            "protocol_sha256": PROTOCOL_SHA256,
            "run_fingerprint": manifest["run_fingerprint"],
            "case_sha256": {
                case_id: canonicalized_sha256_file(path)
                for case_id, path in sorted(case_paths.items())
            },
        },
        "interpretation_limits": [
            "Gold-state patches are oracle mechanistic interventions, not deployable repairs.",
            "Oracle state fraction is not recomputation FLOPs, measured HBM traffic, or latency.",
            "E5 makes no speed claim and does not alter the frozen E4 NO-GO.",
            "Marginal masks do not rule out untested token-by-layer-by-component interactions.",
        ],
    }
    csv_rows = _csv_case_rows(rows)
    group_rows = _csv_group_rows(analysis["path_statistics"])
    atomic_write_json(output_root / "analysis.json", analysis)
    atomic_write_csv(output_root / "case_rows.csv", csv_rows)
    atomic_write_csv(output_root / "group_rows.csv", group_rows)
    return analysis


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=PROJECT_ROOT / "results/raw/remote/e5/causal_patching_v1",
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=PROJECT_ROOT / "experiments/E5_PROTOCOL.md",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "results/e5/causal_patching_v1",
    )
    args = parser.parse_args()
    analysis = analyze(
        raw_root=args.raw_root,
        protocol_path=args.protocol,
        output_root=args.output_root,
    )
    print(
        json.dumps(
            {
                "status": analysis["status"],
                "schema_version": analysis["schema_version"],
                "localized_effect": analysis["frozen_interpretation"][
                    "localized_effect"
                ],
                "dominant_component": analysis["frozen_interpretation"][
                    "dominant_component"
                ],
                "marginally_distributed": analysis["frozen_interpretation"][
                    "marginally_distributed_under_tested_interventions"
                ],
                "analysis_sha256": canonicalized_sha256_file(args.output_root / "analysis.json"),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
