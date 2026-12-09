#!/usr/bin/env python3
"""Reanalyze Audit A4 from public derived case rows.

This public entry point is intentionally independent of the historical A4
runner, raw per-case JSON, and private execution protocol.  It recomputes the
paired case bootstrap, max-T intervals, planned contrasts, and frozen anatomy
decisions from ``case_rows.csv`` and checks them against ``analysis.json``.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from direct_kv.compact_reanalysis import (  # noqa: E402
    CompactReanalysisError,
    assert_close,
    assert_equal,
    centered_bootstrap_p_value,
    exact_int,
    finite_float,
    holm_adjust,
    load_csv_rows,
    load_json_object,
    max_t_simultaneous_intervals,
    percentile_summary,
    stratified_bootstrap_group_major,
    write_json_or_stdout,
)


BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20_260_721
CONTENT_SEEDS = (11, 23, 47)
RAW_PATH = "tx_raw"
GOLD_PATH = "pf_split_gold"
COMPONENT_PATHS = ("gold_K_raw_V", "raw_K_gold_V")
TOKEN_BUDGETS = ("q05", "q15", "q30")
TOKEN_STRATEGIES = (
    "front",
    "center",
    "tail",
    "random",
    "top_state_error_oracle",
)
TOKEN_PATHS = tuple(
    f"token_{strategy}_{budget}"
    for budget in TOKEN_BUDGETS
    for strategy in TOKEN_STRATEGIES
)
LAYER_PATHS = tuple(f"layers_{start:02d}_{start + 3:02d}" for start in range(0, 24, 4))
PATH_IDS = (
    "pf_chunk_e4",
    GOLD_PATH,
    RAW_PATH,
    "tx_raw_gold_boundary_kv",
    *TOKEN_PATHS,
    *LAYER_PATHS,
    *COMPONENT_PATHS,
)
PARTIAL_PATHS = tuple(
    path for path in PATH_IDS if path not in {"pf_chunk_e4", GOLD_PATH, RAW_PATH}
)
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


def _ordered_case_table(
    rows: Sequence[Mapping[str, str]],
) -> tuple[list[str], list[int], dict[tuple[str, str], Mapping[str, str]]]:
    by_global: dict[int, tuple[str, str, int]] = {}
    by_key: dict[tuple[str, str], Mapping[str, str]] = {}
    for row_number, row in enumerate(rows, start=2):
        case_id = row["case_id"]
        path_id = row["path_id"]
        global_index = exact_int(row["global_index"], name=f"row {row_number}.global_index")
        content_seed = exact_int(row["content_seed"], name=f"row {row_number}.content_seed")
        identity = (case_id, row["sample_id"], content_seed)
        previous = by_global.setdefault(global_index, identity)
        if previous != identity:
            raise CompactReanalysisError(
                f"global index {global_index} has inconsistent case identity"
            )
        key = (case_id, path_id)
        if key in by_key:
            raise CompactReanalysisError(f"duplicate A4 case/path row: {key}")
        by_key[key] = row
    if sorted(by_global) != list(range(90)):
        raise CompactReanalysisError("A4 case rows must contain global indices 0--89")
    ordered_cases = [by_global[index][0] for index in range(90)]
    if len(set(ordered_cases)) != 90:
        raise CompactReanalysisError("A4 case identifiers are not unique")
    expected_keys = {(case_id, path_id) for case_id in ordered_cases for path_id in PATH_IDS}
    if set(by_key) != expected_keys:
        missing = len(expected_keys - set(by_key))
        extra = len(set(by_key) - expected_keys)
        raise CompactReanalysisError(
            f"A4 case/path grid is incomplete: missing={missing}, extra={extra}"
        )
    strata = [by_global[index][2] for index in range(90)]
    if Counter(strata) != Counter({seed: 30 for seed in CONTENT_SEEDS}):
        raise CompactReanalysisError("A4 case rows differ from the 30/30/30 strata")
    return ordered_cases, strata, by_key


def _matrix(
    by_key: Mapping[tuple[str, str], Mapping[str, str]],
    ordered_cases: Sequence[str],
    field: str,
) -> np.ndarray:
    matrix = np.asarray(
        [
            [
                finite_float(
                    by_key[(case_id, path_id)][field],
                    name=f"{case_id}.{path_id}.{field}",
                )
                for path_id in PATH_IDS
            ]
            for case_id in ordered_cases
        ],
        dtype=np.float64,
    )
    if matrix.shape != (90, 27) or not np.isfinite(matrix).all():
        raise CompactReanalysisError(f"A4 {field} matrix is incomplete")
    return matrix


def _submitted_paths(analysis: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    values = analysis.get("path_statistics")
    if not isinstance(values, list):
        raise CompactReanalysisError("A4 analysis lacks path_statistics")
    by_path = {
        str(row.get("path_id")): row for row in values if isinstance(row, Mapping)
    }
    if tuple(row.get("path_id") for row in values if isinstance(row, Mapping)) != PATH_IDS:
        raise CompactReanalysisError("A4 submitted path order differs from the frozen grid")
    return by_path


def reanalyze(case_rows: Path, analysis_path: Path) -> dict[str, Any]:
    """Recompute A4 headline statistics and validate submitted aggregates."""

    rows = load_csv_rows(
        case_rows,
        (
            "case_id",
            "sample_id",
            "global_index",
            "content_seed",
            "path_id",
            "corpus_top1_accuracy",
            "greedy_vs_gold_exact_match",
        ),
    )
    if len(rows) != 90 * len(PATH_IDS):
        raise CompactReanalysisError(
            f"A4 expects 2430 case/path rows, observed {len(rows)}"
        )
    ordered_cases, strata, by_key = _ordered_case_table(rows)
    accuracy = _matrix(by_key, ordered_cases, "corpus_top1_accuracy")
    indices = stratified_bootstrap_group_major(
        strata, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
    )
    bootstrap_accuracy = accuracy[indices].mean(axis=1)
    point_accuracy = accuracy.mean(axis=0)
    path_index = {path: index for index, path in enumerate(PATH_IDS)}
    raw_index = path_index[RAW_PATH]
    gold_index = path_index[GOLD_PATH]
    point_gap = float(point_accuracy[gold_index] - point_accuracy[raw_index])
    bootstrap_gap = bootstrap_accuracy[:, gold_index] - bootstrap_accuracy[:, raw_index]
    if point_gap <= 1e-12 or np.any(bootstrap_gap <= 1e-12):
        raise CompactReanalysisError("A4 raw-to-gold recovery denominator is non-positive")
    point_improvement = point_accuracy - point_accuracy[raw_index]
    bootstrap_improvement = bootstrap_accuracy - bootstrap_accuracy[:, raw_index, None]
    point_recovery = point_improvement / point_gap
    bootstrap_recovery = bootstrap_improvement / bootstrap_gap[:, None]

    partial_indices = np.asarray([path_index[path] for path in PARTIAL_PATHS])
    improvement_family = max_t_simultaneous_intervals(
        point_improvement[partial_indices], bootstrap_improvement[:, partial_indices]
    )
    recovery_family = max_t_simultaneous_intervals(
        point_recovery[partial_indices], bootstrap_recovery[:, partial_indices]
    )

    seed_recovery: dict[str, dict[int, float]] = {}
    labels = np.asarray(strata, dtype=np.int64)
    for path in PATH_IDS:
        index = path_index[path]
        seed_recovery[path] = {}
        for seed in CONTENT_SEEDS:
            selected = labels == seed
            seed_accuracy = accuracy[selected].mean(axis=0)
            seed_gap = seed_accuracy[gold_index] - seed_accuracy[raw_index]
            seed_recovery[path][seed] = float(
                (seed_accuracy[index] - seed_accuracy[raw_index]) / seed_gap
            )

    contrasts: list[dict[str, Any]] = []
    raw_p_values: list[float] = []
    for contrast_id, left, right in CONTRAST_SPECS:
        case_values = accuracy[:, path_index[left]] - accuracy[:, path_index[right]]
        point = float(case_values.mean())
        draws = case_values[indices].mean(axis=1)
        p_value = centered_bootstrap_p_value(point, draws)
        raw_p_values.append(p_value)
        contrasts.append(
            {
                "contrast_id": contrast_id,
                "left": left,
                "right": right,
                "accuracy_difference": percentile_summary(point, draws),
                "normalized_recovery_difference": point / point_gap,
                "seed_stratum_accuracy_differences": {
                    str(seed): float(case_values[labels == seed].mean())
                    for seed in CONTENT_SEEDS
                },
                "centered_bootstrap_p_value": p_value,
            }
        )
    adjusted = holm_adjust(raw_p_values)
    for contrast, value in zip(contrasts, adjusted, strict=True):
        contrast["holm_adjusted_p_value"] = value
        contrast["holm_reject_alpha_0_05"] = bool(value <= 0.05)

    simultaneous_by_path = {
        path: {
            "improvement_low": improvement_family["ci95_low"][index],
            "improvement_high": improvement_family["ci95_high"][index],
            "recovery_low": recovery_family["ci95_low"][index],
            "recovery_high": recovery_family["ci95_high"][index],
        }
        for index, path in enumerate(PARTIAL_PATHS)
    }
    eligible_localization = tuple(
        path for path in TOKEN_PATHS if path.endswith(("q05", "q15"))
    ) + LAYER_PATHS
    localized = [
        path
        for path in eligible_localization
        if point_recovery[path_index[path]] >= 0.50
        and simultaneous_by_path[path]["recovery_low"] >= 0.25
        and all(seed_recovery[path][seed] > 0.0 for seed in CONTENT_SEEDS)
    ]
    component_contrast = next(
        row
        for row in contrasts
        if row["contrast_id"] == "gold_K_raw_V_vs_raw_K_gold_V"
    )
    dominant: list[str] = []
    for path, other, sign in (
        ("gold_K_raw_V", "raw_K_gold_V", 1),
        ("raw_K_gold_V", "gold_K_raw_V", -1),
    ):
        difference = point_recovery[path_index[path]] - point_recovery[path_index[other]]
        if (
            point_recovery[path_index[path]] >= 0.75
            and difference >= 0.25
            and component_contrast["holm_reject_alpha_0_05"]
            and all(
                sign * value > 0.0
                for value in component_contrast[
                    "seed_stratum_accuracy_differences"
                ].values()
            )
        ):
            dominant.append(path)
    distributed = bool(
        all(simultaneous_by_path[path]["recovery_high"] < 0.50 for path in TOKEN_PATHS)
        and all(
            simultaneous_by_path[path]["recovery_high"] < 0.50 for path in LAYER_PATHS
        )
        and all(
            simultaneous_by_path[path]["recovery_high"] < 0.75
            for path in COMPONENT_PATHS
        )
    )
    frozen = {
        "localized_effect": bool(localized),
        "localized_paths": localized,
        "dominant_component": dominant[0] if dominant else None,
        "marginally_distributed_under_tested_interventions": distributed,
    }

    submitted = load_json_object(analysis_path)
    submitted_by_path = _submitted_paths(submitted)
    for path in PATH_IDS:
        index = path_index[path]
        record = submitted_by_path[path]
        assert_close(point_accuracy[index], record["A_j"], name=f"A4.{path}.A_j")
        recovery_record = record["normalized_recovery_R"]
        summary = percentile_summary(
            float(point_recovery[index]), bootstrap_recovery[:, index]
        )
        for field in (
            "point_estimate",
            "percentile_ci95_low",
            "percentile_ci95_high",
        ):
            assert_close(
                summary[field],
                recovery_record[field],
                name=f"A4.{path}.normalized_recovery.{field}",
            )
        if path in simultaneous_by_path:
            simultaneous = record["simultaneous_normalized_recovery_ci95"]
            assert_close(
                simultaneous_by_path[path]["recovery_low"],
                simultaneous["low"],
                name=f"A4.{path}.simultaneous_recovery.low",
            )
            assert_close(
                simultaneous_by_path[path]["recovery_high"],
                simultaneous["high"],
                name=f"A4.{path}.simultaneous_recovery.high",
            )
    submitted_contrasts = {
        row["contrast_id"]: row for row in submitted["preregistered_contrasts"]
    }
    for contrast in contrasts:
        record = submitted_contrasts[contrast["contrast_id"]]
        assert_close(
            contrast["holm_adjusted_p_value"],
            record["holm_adjusted_p_value"],
            name=f"A4.{contrast['contrast_id']}.holm_p",
        )
        assert_equal(
            contrast["holm_reject_alpha_0_05"],
            record["holm_reject_alpha_0_05"],
            name=f"A4.{contrast['contrast_id']}.holm_decision",
        )
    submitted_frozen = submitted["frozen_interpretation"]
    for key, value in frozen.items():
        assert_equal(value, submitted_frozen[key], name=f"A4.frozen.{key}")

    greedy_counts: dict[str, str] = {}
    for path in (RAW_PATH, "token_tail_q05", "token_tail_q15", "raw_K_gold_V"):
        values = [
            by_key[(case_id, path)]["greedy_vs_gold_exact_match"]
            for case_id in ordered_cases
            if by_key[(case_id, path)]["greedy_vs_gold_exact_match"] != ""
        ]
        if len(values) != 30 or not set(values) <= {"True", "False"}:
            raise CompactReanalysisError(f"A4 {path} greedy subset is malformed")
        numerator = sum(value == "True" for value in values)
        expected = submitted_by_path[path]["greedy_64_vs_pf_split"]
        assert_equal(numerator, expected["exact_match_numerator"], name=f"A4.{path}.EM64")
        assert_equal(30, expected["exact_match_denominator"], name=f"A4.{path}.EM64_n")
        greedy_counts[path] = f"{numerator}/30"

    def headline(path: str) -> dict[str, float]:
        index = path_index[path]
        summary = percentile_summary(
            float(point_recovery[index]), bootstrap_recovery[:, index]
        )
        result = {
            "recovery": summary["point_estimate"],
            "percentile_ci95_low": summary["percentile_ci95_low"],
            "percentile_ci95_high": summary["percentile_ci95_high"],
        }
        if path in simultaneous_by_path:
            result["simultaneous_ci95_low"] = simultaneous_by_path[path][
                "recovery_low"
            ]
            result["simultaneous_ci95_high"] = simultaneous_by_path[path][
                "recovery_high"
            ]
        return result

    return {
        "schema_version": "a4-compact-reanalysis-v1",
        "status": "pass",
        "inputs": {
            "case_rows": str(case_rows),
            "submitted_analysis": str(analysis_path),
            "raw_case_json_required": False,
            "private_protocol_required": False,
        },
        "counts": {"cases": 90, "paths": 27, "case_path_rows": len(rows)},
        "bootstrap": {
            "resamples": BOOTSTRAP_RESAMPLES,
            "seed": BOOTSTRAP_SEED,
            "paired_within_case": True,
            "strata": list(CONTENT_SEEDS),
        },
        "headline_recovery": {
            path: headline(path)
            for path in (
                "token_tail_q05",
                "token_tail_q15",
                "token_tail_q30",
                "layers_08_11",
                "gold_K_raw_V",
                "raw_K_gold_V",
            )
        },
        "greedy_em64": greedy_counts,
        "frozen_interpretation": frozen,
        "verified_against_submitted_analysis": True,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case-rows",
        type=Path,
        default=PROJECT_ROOT / "results/e5/causal_patching_v1/case_rows.csv",
    )
    parser.add_argument(
        "--analysis",
        type=Path,
        default=PROJECT_ROOT / "results/e5/causal_patching_v1/analysis.json",
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = reanalyze(args.case_rows, args.analysis)
    write_json_or_stdout(payload, args.output)


if __name__ == "__main__":
    main()
