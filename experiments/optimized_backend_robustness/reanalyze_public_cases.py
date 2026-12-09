#!/usr/bin/env python3
"""Recompute A10 aggregates and gates from public case rows."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from project_public_cases import SCHEMA_VERSION, canonical_sha256


ANALYSIS_SCHEMA_VERSION = "sdpa-public-reanalysis-v1"
EXPECTED_CASES = 90
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20_260_721
TASK_LOSS_LIMIT = 0.01
IMMEDIATE_TOP1_GATE = 0.99
GREEDY_EM64_GATE = 0.95
CONFIDENCE = 0.95

MEAN_FIELDS = (
    "pf_accuracy",
    "tx_accuracy",
    "tx_minus_pf_accuracy",
    "pf_nll",
    "tx_nll",
    "kl_pf_to_tx",
    "js",
    "tv",
    "top1_agreement",
    "immediate_top1_agreement",
    "greedy_token_agreement",
    "greedy_em64",
    "pf_replay_completion_cuda_ms",
    "tx_b1_replay_completion_cuda_ms",
    "pf_minus_tx_replay_cuda_ms",
    "pf_task_completion_cuda_ms",
    "tx_b1_task_completion_cuda_ms",
    "pf_minus_tx_task_cuda_ms",
    "pf_task_completion_host_wall_ms",
    "tx_b1_task_completion_host_wall_ms",
    "pf_minus_tx_task_host_ms",
    "pf_peak_incremental_allocated_bytes",
    "tx_b1_peak_incremental_allocated_bytes",
    "pf_minus_tx_peak_incremental_allocated_bytes",
    "pf_peak_incremental_reserved_bytes",
    "tx_b1_peak_incremental_reserved_bytes",
    "pf_minus_tx_peak_incremental_reserved_bytes",
)


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise RuntimeError(f"{path}:{line_number} is not a JSON object")
            claimed = row.get("canonical_payload_sha256_without_this_field")
            canonical = dict(row)
            canonical.pop("canonical_payload_sha256_without_this_field", None)
            if claimed != canonical_sha256(canonical):
                raise RuntimeError(f"{path}:{line_number} failed its row digest")
            if row.get("schema_version") != SCHEMA_VERSION:
                raise RuntimeError(f"{path}:{line_number} has the wrong schema")
            if row.get("endpoint_controls_passed") is not True:
                raise RuntimeError(f"{path}:{line_number} failed endpoint controls")
            if row.get("timing_hash_controls_passed") is not True:
                raise RuntimeError(f"{path}:{line_number} failed timing hash controls")
            rows.append(row)
    if len(rows) != EXPECTED_CASES:
        raise RuntimeError(f"expected {EXPECTED_CASES} compact rows, found {len(rows)}")
    rows.sort(key=lambda row: int(row["case_index"]))
    if [int(row["case_index"]) for row in rows] != list(range(EXPECTED_CASES)):
        raise RuntimeError("compact case indices must be exactly 0..89")
    if Counter(int(row["content_seed"]) for row in rows) != Counter(
        {11: 30, 23: 30, 47: 30}
    ):
        raise RuntimeError("compact content-seed strata mismatch")
    for index, row in enumerate(rows):
        for field in MEAN_FIELDS:
            require_finite(row.get(field), name=f"row {index}.{field}")
    return rows


def require_finite(value: Any, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise RuntimeError(f"{name} must be finite")
    return result


def bootstrap_indices(strata: Sequence[int]) -> np.ndarray:
    labels = np.asarray(strata)
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    output = np.empty((BOOTSTRAP_RESAMPLES, labels.size), dtype=np.int64)
    cursor = 0
    for label in sorted(set(labels.tolist())):
        positions = np.flatnonzero(labels == label)
        draws = generator.integers(
            0, positions.size, size=(BOOTSTRAP_RESAMPLES, positions.size)
        )
        output[:, cursor : cursor + positions.size] = positions[draws]
        cursor += positions.size
    return output


def _interval(estimates: np.ndarray) -> tuple[float, float]:
    alpha = (1.0 - CONFIDENCE) / 2.0
    low, high = np.quantile(estimates, [alpha, 1.0 - alpha], method="linear")
    return float(low), float(high)


def bootstrap_mean_summary(
    values: Sequence[float], indices: np.ndarray
) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    sampled = array[indices]
    means = sampled.mean(axis=1)
    medians = np.median(sampled, axis=1)
    p95s = np.quantile(sampled, 0.95, axis=1, method="linear")
    mean_low, mean_high = _interval(means)
    median_low, median_high = _interval(medians)
    p95_low, p95_high = _interval(p95s)
    return {
        "n_examples": int(array.size),
        "mean": float(array.mean()),
        "median_across_examples": float(np.median(array)),
        "p95_across_examples": float(np.quantile(array, 0.95, method="linear")),
        "min_example": float(array.min()),
        "max_example": float(array.max()),
        "bootstrap_mean_ci95_low": mean_low,
        "bootstrap_mean_ci95_high": mean_high,
        "bootstrap_median_ci95_low": median_low,
        "bootstrap_median_ci95_high": median_high,
        "bootstrap_p95_ci95_low": p95_low,
        "bootstrap_p95_ci95_high": p95_high,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "bootstrap_unit": "complete 64-token example cluster",
        "bootstrap_stratification": "content_seed",
    }


def bootstrap_ratio_summary(
    numerator: Sequence[float],
    denominator: Sequence[float],
    indices: np.ndarray,
) -> dict[str, Any]:
    first = np.asarray(numerator, dtype=np.float64)
    second = np.asarray(denominator, dtype=np.float64)
    estimates = first[indices].mean(axis=1) / second[indices].mean(axis=1)
    low, high = _interval(estimates)
    return {
        "ratio_of_means": float(first.mean() / second.mean()),
        "bootstrap_ratio_of_means_ci95_low": low,
        "bootstrap_ratio_of_means_ci95_high": high,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "bootstrap_unit": "complete 64-token example cluster",
        "bootstrap_stratification": "content_seed",
    }


def quantile_summary(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "minimum": float(array.min()),
        "p05": float(np.quantile(array, 0.05, method="linear")),
        "median": float(np.median(array)),
        "p95": float(np.quantile(array, 0.95, method="linear")),
        "maximum": float(array.max()),
    }


def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    strata = [int(row["content_seed"]) for row in rows]
    indices = bootstrap_indices(strata)
    phase_fields = sorted(
        field
        for field in set.intersection(*(set(row) for row in rows))
        if "_phase_" in field and field.endswith("_cuda_ms")
    )
    summaries = {
        field: bootstrap_mean_summary(
            [require_finite(row[field], name=field) for row in rows], indices
        )
        for field in (*MEAN_FIELDS, *phase_fields)
    }
    replay_ratio = bootstrap_ratio_summary(
        [float(row["pf_replay_completion_cuda_ms"]) for row in rows],
        [float(row["tx_b1_replay_completion_cuda_ms"]) for row in rows],
        indices,
    )
    task_ratio = bootstrap_ratio_summary(
        [float(row["pf_task_completion_cuda_ms"]) for row in rows],
        [float(row["tx_b1_task_completion_cuda_ms"]) for row in rows],
        indices,
    )
    host_ratio = bootstrap_ratio_summary(
        [float(row["pf_task_completion_host_wall_ms"]) for row in rows],
        [float(row["tx_b1_task_completion_host_wall_ms"]) for row in rows],
        indices,
    )
    accuracy_delta = summaries["tx_minus_pf_accuracy"]
    task_delta = summaries["pf_minus_tx_task_cuda_ms"]
    quality_gate = {
        "point_loss_at_most_one_percentage_point": bool(
            -accuracy_delta["mean"] <= TASK_LOSS_LIMIT + 1e-12
        ),
        "lower_ci_at_least_minus_one_percentage_point": bool(
            accuracy_delta["bootstrap_mean_ci95_low"]
            >= -TASK_LOSS_LIMIT - 1e-12
        ),
        "immediate_top1_at_least_0_99": bool(
            summaries["immediate_top1_agreement"]["mean"] >= IMMEDIATE_TOP1_GATE
        ),
        "greedy_em64_at_least_0_95": bool(
            summaries["greedy_em64"]["mean"] >= GREEDY_EM64_GATE
        ),
    }
    quality_gate["passed"] = bool(all(quality_gate.values()))
    task_speed_gate = {
        "positive_mean_pf_minus_tx_task_ms": bool(task_delta["mean"] > 0.0),
        "positive_lower_ci_pf_minus_tx_task_ms": bool(
            task_delta["bootstrap_mean_ci95_low"] > 0.0
        ),
    }
    task_speed_gate["passed"] = bool(all(task_speed_gate.values()))

    pf_replay = summaries["pf_replay_completion_cuda_ms"]["mean"]
    tx_replay = summaries["tx_b1_replay_completion_cuda_ms"]["mean"]
    mapping = summaries[
        "tx_b1_phase_position_map_and_value_copy_cuda_ms"
    ]["mean"]
    parity_gap = tx_replay - pf_replay
    output: dict[str, Any] = {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "status": "complete",
        "population": {
            "cases": len(rows),
            "continuation_tokens_per_method": len(rows) * 64,
            "content_seed_counts": {"11": 30, "23": 30, "47": 30},
            "timing_repeats_per_case_method": 3,
        },
        "statistics_contract": {
            "case_latency_estimator": "arithmetic mean of three paired repeats",
            "headline_speed_estimator": "ratio of 90 case-level means",
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_unit": "complete 64-token case",
            "bootstrap_stratification": "content_seed",
            "confidence": CONFIDENCE,
        },
        "metric_summaries": summaries,
        "replay_pf_over_tx_ratio_of_means": replay_ratio,
        "task_pf_over_tx_ratio_of_means": task_ratio,
        "secondary_host_task_pf_over_tx_ratio_of_means": host_ratio,
        "casewise_ratio_summaries": {
            "replay": quantile_summary(
                [float(row["pf_over_tx_replay_casewise_ratio"]) for row in rows]
            ),
            "task": quantile_summary(
                [float(row["pf_over_tx_task_casewise_ratio"]) for row in rows]
            ),
        },
        "quality_gate": quality_gate,
        "task_speed_gate": task_speed_gate,
        "joint_contract_passed": bool(
            quality_gate["passed"] and task_speed_gate["passed"]
        ),
        "cell_specific_parity_sensitivity": {
            "tx_b1_minus_pf_replay_cuda_ms": parity_gap,
            "required_fraction_of_tx_b1_replay": parity_gap / tx_replay,
            "required_fraction_of_mapping_copy_if_only_that_phase_changes": (
                parity_gap / mapping
            ),
            "scope": "descriptive sensitivity for this A10 cell only",
        },
    }
    output["canonical_payload_sha256_without_this_field"] = canonical_sha256(output)
    return output


def compare_retained(
    reanalysis: Mapping[str, Any], retained: Mapping[str, Any]
) -> dict[str, Any]:
    paths = (
        "population",
        "statistics_contract",
        "metric_summaries",
        "replay_pf_over_tx_ratio_of_means",
        "task_pf_over_tx_ratio_of_means",
        "secondary_host_task_pf_over_tx_ratio_of_means",
        "casewise_ratio_summaries",
        "quality_gate",
        "task_speed_gate",
        "joint_contract_passed",
    )
    mismatches = [name for name in paths if reanalysis.get(name) != retained.get(name)]
    return {
        "checked_sections": list(paths),
        "matches_retained_analysis": not mismatches,
        "mismatches": mismatches,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case-rows",
        type=Path,
        default=Path(
            "results/optimized_backend_robustness/sdpa_formal_v1/"
            "public_case_rows.jsonl"
        ),
    )
    parser.add_argument(
        "--reference-analysis",
        type=Path,
        default=Path(
            "results/optimized_backend_robustness/sdpa_formal_v1/"
            "analysis/analysis.json"
        ),
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    rows = load_rows(args.case_rows)
    result = summarize(rows)
    reference = json.loads(args.reference_analysis.read_text(encoding="utf-8"))
    comparison = compare_retained(result, reference)
    result["retained_analysis_check"] = comparison
    result.pop("canonical_payload_sha256_without_this_field")
    result["canonical_payload_sha256_without_this_field"] = canonical_sha256(result)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    print(
        json.dumps(
            {
                "joint_contract_passed": result["joint_contract_passed"],
                "matches_retained_analysis": comparison[
                    "matches_retained_analysis"
                ],
                "replay_ratio": result["replay_pf_over_tx_ratio_of_means"],
                "task_ratio": result["task_pf_over_tx_ratio_of_means"],
            },
            sort_keys=True,
        )
    )
    return 0 if comparison["matches_retained_analysis"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
