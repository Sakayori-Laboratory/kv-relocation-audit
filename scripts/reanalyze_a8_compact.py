#!/usr/bin/env python3
"""Reanalyze Audit A8 from public Qwen case-level derived tables.

The entry point reconstructs both model-specific recovery curves, the joint
12-condition max-T family, planned middle-block contrasts, and frozen depth
labels.  It consumes only compact CSV tables and final aggregate JSON files;
raw model outputs and private execution records are not required.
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


VARIANTS = ("qwen2p5_1p5b_base", "qwen2p5_7b_instruct")
CONTENT_SEEDS = (11, 23, 47)
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20_260_730
GOLD_PATH = "pf_split_gold"
RAW_PATH = "tx_raw"
MIDDLE_PATH = "layers_norm_08_11_of_24__qwen_09_13"
SHIFTED_PATH = "layers_norm_12_15_of_24__qwen_14_18"
BLOCK_PATHS = (
    "layers_norm_00_03_of_24__qwen_00_04",
    "layers_norm_04_07_of_24__qwen_05_08",
    MIDDLE_PATH,
    SHIFTED_PATH,
    "layers_norm_16_19_of_24__qwen_19_22",
    "layers_norm_20_23_of_24__qwen_23_27",
)
PATH_IDS = (GOLD_PATH, RAW_PATH, *BLOCK_PATHS)
SUFFICIENT_POINT = 0.50
SUFFICIENT_SIMULTANEOUS_LOW = 0.25


def _load_variant_grid(
    path: Path, expected_variant: str
) -> tuple[list[str], list[str], list[int], dict[tuple[str, str], Mapping[str, str]]]:
    rows = load_csv_rows(
        path,
        (
            "case_id",
            "sample_id",
            "global_index",
            "content_seed",
            "variant",
            "path_id",
            "corpus_top1_accuracy",
        ),
    )
    if len(rows) != 90 * len(PATH_IDS):
        raise CompactReanalysisError(
            f"A8 {expected_variant} expects 720 rows, observed {len(rows)}"
        )
    by_global: dict[int, tuple[str, str, int]] = {}
    by_key: dict[tuple[str, str], Mapping[str, str]] = {}
    for row_number, row in enumerate(rows, start=2):
        if row["variant"] != expected_variant:
            raise CompactReanalysisError(
                f"A8 row {row_number} variant differs: {row['variant']}"
            )
        global_index = exact_int(row["global_index"], name=f"row {row_number}.global_index")
        content_seed = exact_int(row["content_seed"], name=f"row {row_number}.content_seed")
        identity = (row["case_id"], row["sample_id"], content_seed)
        previous = by_global.setdefault(global_index, identity)
        if previous != identity:
            raise CompactReanalysisError(
                f"A8 {expected_variant} index {global_index} has inconsistent identity"
            )
        key = (row["case_id"], row["path_id"])
        if key in by_key:
            raise CompactReanalysisError(f"duplicate A8 case/path row: {key}")
        by_key[key] = row
    if sorted(by_global) != list(range(90)):
        raise CompactReanalysisError(
            f"A8 {expected_variant} must contain global indices 0--89"
        )
    case_ids = [by_global[index][0] for index in range(90)]
    sample_ids = [by_global[index][1] for index in range(90)]
    strata = [by_global[index][2] for index in range(90)]
    expected_keys = {(case_id, path_id) for case_id in case_ids for path_id in PATH_IDS}
    if set(by_key) != expected_keys:
        raise CompactReanalysisError(f"A8 {expected_variant} case/path grid is incomplete")
    if len(set(case_ids)) != 90 or Counter(strata) != Counter(
        {seed: 30 for seed in CONTENT_SEEDS}
    ):
        raise CompactReanalysisError(f"A8 {expected_variant} case population differs")
    return case_ids, sample_ids, strata, by_key


def _accuracy_matrix(
    case_ids: Sequence[str],
    by_key: Mapping[tuple[str, str], Mapping[str, str]],
) -> np.ndarray:
    matrix = np.asarray(
        [
            [
                finite_float(
                    by_key[(case_id, path_id)]["corpus_top1_accuracy"],
                    name=f"{case_id}.{path_id}.accuracy",
                )
                for path_id in PATH_IDS
            ]
            for case_id in case_ids
        ],
        dtype=np.float64,
    )
    if matrix.shape != (90, 8) or not np.isfinite(matrix).all():
        raise CompactReanalysisError("A8 accuracy matrix is incomplete")
    return matrix


def _submitted_by_path(analysis: Mapping[str, Any], variant: str) -> dict[str, Mapping[str, Any]]:
    records = analysis.get("path_statistics")
    if not isinstance(records, list):
        raise CompactReanalysisError(f"A8 {variant} analysis lacks path statistics")
    order = tuple(row.get("path_id") for row in records if isinstance(row, Mapping))
    if order != PATH_IDS:
        raise CompactReanalysisError(f"A8 {variant} submitted path order differs")
    return {str(row["path_id"]): row for row in records}


def reanalyze(
    qwen1p5b_rows: Path,
    qwen7b_rows: Path,
    qwen1p5b_analysis: Path,
    qwen7b_analysis: Path,
    cross_model_analysis: Path,
) -> dict[str, Any]:
    """Recompute A8's joint depth inference and validate final aggregates."""

    table_paths = {
        "qwen2p5_1p5b_base": qwen1p5b_rows,
        "qwen2p5_7b_instruct": qwen7b_rows,
    }
    analysis_paths = {
        "qwen2p5_1p5b_base": qwen1p5b_analysis,
        "qwen2p5_7b_instruct": qwen7b_analysis,
    }
    grids = {
        variant: _load_variant_grid(table_paths[variant], variant)
        for variant in VARIANTS
    }
    if grids[VARIANTS[0]][1] != grids[VARIANTS[1]][1]:
        raise CompactReanalysisError("A8 model tables do not share the same sample order")
    if grids[VARIANTS[0]][2] != grids[VARIANTS[1]][2]:
        raise CompactReanalysisError("A8 model tables do not share bootstrap strata")
    strata = grids[VARIANTS[0]][2]
    indices = stratified_bootstrap_group_major(
        strata, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
    )
    path_index = {path: index for index, path in enumerate(PATH_IDS)}
    block_indices = np.asarray([path_index[path] for path in BLOCK_PATHS])

    intermediate: dict[str, dict[str, Any]] = {}
    submitted_model: dict[str, dict[str, Any]] = {}
    for variant in VARIANTS:
        case_ids, _sample_ids, variant_strata, by_key = grids[variant]
        accuracy = _accuracy_matrix(case_ids, by_key)
        bootstrap_accuracy = accuracy[indices].mean(axis=1)
        points = accuracy.mean(axis=0)
        gold_index = path_index[GOLD_PATH]
        raw_index = path_index[RAW_PATH]
        gap = float(points[gold_index] - points[raw_index])
        bootstrap_gap = bootstrap_accuracy[:, gold_index] - bootstrap_accuracy[:, raw_index]
        if gap <= 1e-12 or np.any(bootstrap_gap <= 1e-12):
            raise CompactReanalysisError(f"A8 {variant} recovery denominator is non-positive")
        improvement = points - points[raw_index]
        bootstrap_improvement = bootstrap_accuracy - bootstrap_accuracy[:, raw_index, None]
        recovery = improvement / gap
        bootstrap_recovery = bootstrap_improvement / bootstrap_gap[:, None]
        labels = np.asarray(variant_strata, dtype=np.int64)
        seed_improvement = {
            path: {
                seed: float(
                    accuracy[labels == seed, path_index[path]].mean()
                    - accuracy[labels == seed, raw_index].mean()
                )
                for seed in CONTENT_SEEDS
            }
            for path in BLOCK_PATHS
        }
        intermediate[variant] = {
            "points": points,
            "improvement": improvement,
            "bootstrap_improvement": bootstrap_improvement,
            "recovery": recovery,
            "bootstrap_recovery": bootstrap_recovery,
            "seed_improvement": seed_improvement,
        }
        submitted_model[variant] = load_json_object(analysis_paths[variant])

    point_improvement = np.concatenate(
        [intermediate[variant]["improvement"][block_indices] for variant in VARIANTS]
    )
    bootstrap_improvement = np.concatenate(
        [
            intermediate[variant]["bootstrap_improvement"][:, block_indices]
            for variant in VARIANTS
        ],
        axis=1,
    )
    point_recovery = np.concatenate(
        [intermediate[variant]["recovery"][block_indices] for variant in VARIANTS]
    )
    bootstrap_recovery = np.concatenate(
        [
            intermediate[variant]["bootstrap_recovery"][:, block_indices]
            for variant in VARIANTS
        ],
        axis=1,
    )
    improvement_family = max_t_simultaneous_intervals(
        point_improvement, bootstrap_improvement
    )
    recovery_family = max_t_simultaneous_intervals(point_recovery, bootstrap_recovery)

    contrasts: list[dict[str, Any]] = []
    raw_p_values: list[float] = []
    for variant in VARIANTS:
        for path in BLOCK_PATHS:
            if path == MIDDLE_PATH:
                continue
            estimate = float(
                intermediate[variant]["improvement"][path_index[path]]
                - intermediate[variant]["improvement"][path_index[MIDDLE_PATH]]
            )
            draws = (
                intermediate[variant]["bootstrap_improvement"][:, path_index[path]]
                - intermediate[variant]["bootstrap_improvement"][:, path_index[MIDDLE_PATH]]
            )
            raw_p_value = centered_bootstrap_p_value(estimate, draws)
            raw_p_values.append(raw_p_value)
            contrasts.append(
                {
                    "variant": variant,
                    "path": path,
                    "reference": MIDDLE_PATH,
                    "estimate_accuracy": estimate,
                    "raw_p_value": raw_p_value,
                    "percentile_ci95": percentile_summary(estimate, draws),
                }
            )
    adjusted = holm_adjust(raw_p_values)
    for record, value in zip(contrasts, adjusted, strict=True):
        record["holm_adjusted_p_value"] = value
        record["holm_reject_alpha_0_05"] = bool(value < 0.05)

    interpretations: dict[str, Any] = {}
    condition_cursor = 0
    path_results: dict[str, dict[str, dict[str, Any]]] = {}
    for variant in VARIANTS:
        path_results[variant] = {}
        sufficient: list[str] = []
        for path in BLOCK_PATHS:
            index = path_index[path]
            recovery_value = float(intermediate[variant]["recovery"][index])
            recovery_draws = intermediate[variant]["bootstrap_recovery"][:, index]
            simultaneous_low = recovery_family["ci95_low"][condition_cursor]
            simultaneous_high = recovery_family["ci95_high"][condition_cursor]
            positive_all_strata = all(
                intermediate[variant]["seed_improvement"][path][seed] > 0.0
                for seed in CONTENT_SEEDS
            )
            qualifies = bool(
                recovery_value >= SUFFICIENT_POINT
                and simultaneous_low >= SUFFICIENT_SIMULTANEOUS_LOW
                and positive_all_strata
            )
            if qualifies:
                sufficient.append(path)
            path_results[variant][path] = {
                "A_j": float(intermediate[variant]["points"][index]),
                "normalized_recovery": percentile_summary(recovery_value, recovery_draws),
                "simultaneous_recovery_low": simultaneous_low,
                "simultaneous_recovery_high": simultaneous_high,
                "positive_improvement_all_strata": positive_all_strata,
                "meets_frozen_recovery_rule": qualifies,
            }
            condition_cursor += 1
        nonmiddle = [path for path in sufficient if path != MIDDLE_PATH]
        significant_shifted = [
            record["path"]
            for record in contrasts
            if record["variant"] == variant
            and record["path"] in nonmiddle
            and record["estimate_accuracy"] > 0.0
            and record["holm_reject_alpha_0_05"]
        ]
        middle_sufficient = MIDDLE_PATH in sufficient
        if middle_sufficient and nonmiddle:
            label = "multiple_blocks_meet_frozen_recovery_rule"
        elif middle_sufficient:
            label = "predefined_middle_meets_frozen_recovery_rule"
        elif significant_shifted:
            label = "confirmed_shifted_block_meets_frozen_recovery_rule"
        elif nonmiddle:
            label = "nonmiddle_meets_rule_without_confirmed_shift"
        else:
            label = "no_single_block_meets_frozen_recovery_rule"
        interpretations[variant] = {
            "label": label,
            "blocks_meeting_frozen_recovery_rule": sufficient,
            "holm_confirmed_shifted_blocks": significant_shifted,
            "inference_defined": True,
        }

    for variant in VARIANTS:
        submitted = submitted_model[variant]
        submitted_by_path = _submitted_by_path(submitted, variant)
        for path in BLOCK_PATHS:
            recomputed = path_results[variant][path]
            record = submitted_by_path[path]
            assert_close(recomputed["A_j"], record["A_j"], name=f"A8.{variant}.{path}.A_j")
            for source_field, submitted_field in (
                ("point_estimate", "point_estimate"),
                ("percentile_ci95_low", "percentile_ci95_low"),
                ("percentile_ci95_high", "percentile_ci95_high"),
            ):
                assert_close(
                    recomputed["normalized_recovery"][source_field],
                    record["normalized_recovery_R"][submitted_field],
                    name=f"A8.{variant}.{path}.recovery.{source_field}",
                )
            assert_close(
                recomputed["simultaneous_recovery_low"],
                record["simultaneous_normalized_recovery_ci95"]["low"],
                name=f"A8.{variant}.{path}.simultaneous.low",
            )
            assert_close(
                recomputed["simultaneous_recovery_high"],
                record["simultaneous_normalized_recovery_ci95"]["high"],
                name=f"A8.{variant}.{path}.simultaneous.high",
            )
            assert_equal(
                recomputed["meets_frozen_recovery_rule"],
                record["meets_frozen_recovery_rule"],
                name=f"A8.{variant}.{path}.frozen_rule",
            )
        submitted_interpretation = submitted["frozen_interpretation"]
        for key, value in interpretations[variant].items():
            assert_equal(value, submitted_interpretation[key], name=f"A8.{variant}.{key}")

    cross = load_json_object(cross_model_analysis)
    assert_close(
        improvement_family["critical_value"],
        cross["simultaneous_accuracy_improvement"]["critical_value"],
        name="A8.cross.accuracy_max_t_critical",
    )
    assert_close(
        recovery_family["critical_value"],
        cross["simultaneous_normalized_recovery"]["critical_value"],
        name="A8.cross.max_t_critical",
    )
    expected_conditions = [
        {"variant": variant, "path": path}
        for variant in VARIANTS
        for path in BLOCK_PATHS
    ]
    assert_equal(
        expected_conditions,
        cross["simultaneous_normalized_recovery"]["conditions"],
        name="A8.cross.conditions",
    )
    for index, condition in enumerate(expected_conditions):
        label = f"A8.cross.{condition['variant']}.{condition['path']}"
        assert_close(
            improvement_family["ci95_low"][index],
            cross["simultaneous_accuracy_improvement"]["ci95_low"][index],
            name=f"{label}.accuracy_low",
        )
        assert_close(
            improvement_family["ci95_high"][index],
            cross["simultaneous_accuracy_improvement"]["ci95_high"][index],
            name=f"{label}.accuracy_high",
        )
        assert_close(
            recovery_family["ci95_low"][index],
            cross["simultaneous_normalized_recovery"]["ci95_low"][index],
            name=f"{label}.low",
        )
        assert_close(
            recovery_family["ci95_high"][index],
            cross["simultaneous_normalized_recovery"]["ci95_high"][index],
            name=f"{label}.high",
        )
    submitted_contrasts = {
        (row["variant"], row["path"]): row
        for row in cross["planned_nonmiddle_minus_middle_contrasts"]
    }
    for record in contrasts:
        submitted_record = submitted_contrasts[(record["variant"], record["path"])]
        assert_close(
            record["holm_adjusted_p_value"],
            submitted_record["holm_adjusted_p_value"],
            name=f"A8.{record['variant']}.{record['path']}.holm_p",
        )
        assert_equal(
            record["holm_reject_alpha_0_05"],
            submitted_record["holm_reject_alpha_0_05"],
            name=f"A8.{record['variant']}.{record['path']}.holm_decision",
        )
    for variant in VARIANTS:
        for key, value in interpretations[variant].items():
            assert_equal(
                value,
                cross["interpretation_labels"][variant][key],
                name=f"A8.cross.interpretation.{variant}.{key}",
            )

    return {
        "schema_version": "a8-compact-reanalysis-v1",
        "status": "pass",
        "inputs": {
            "qwen1p5b_case_rows": str(qwen1p5b_rows),
            "qwen7b_case_rows": str(qwen7b_rows),
            "submitted_qwen1p5b_analysis": str(qwen1p5b_analysis),
            "submitted_qwen7b_analysis": str(qwen7b_analysis),
            "submitted_cross_model_analysis": str(cross_model_analysis),
            "raw_case_json_required": False,
            "private_protocol_required": False,
        },
        "counts": {
            "cases_per_model": 90,
            "paths_per_case": 8,
            "models": 2,
            "joint_max_t_conditions": 12,
            "planned_contrasts": 10,
        },
        "bootstrap": {
            "resamples": BOOTSTRAP_RESAMPLES,
            "seed": BOOTSTRAP_SEED,
            "paired_models_and_paths_within_case": True,
            "strata": list(CONTENT_SEEDS),
        },
        "headline": {
            variant: {
                "mapped_layers_09_13_recovery": path_results[variant][MIDDLE_PATH][
                    "normalized_recovery"
                ]["point_estimate"],
                "layers_14_18_recovery": path_results[variant][SHIFTED_PATH][
                    "normalized_recovery"
                ]["point_estimate"],
                "layers_14_18_simultaneous_ci95_low": path_results[variant][
                    SHIFTED_PATH
                ]["simultaneous_recovery_low"],
                "layers_14_18_simultaneous_ci95_high": path_results[variant][
                    SHIFTED_PATH
                ]["simultaneous_recovery_high"],
            }
            for variant in VARIANTS
        },
        "frozen_interpretation": interpretations,
        "verified_against_submitted_analyses": True,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--qwen1p5b-case-rows",
        type=Path,
        default=PROJECT_ROOT
        / "results/e10/qwen1p5b_layer_sweep_v1_1_2/case_rows.csv",
    )
    parser.add_argument(
        "--qwen7b-case-rows",
        type=Path,
        default=PROJECT_ROOT
        / "results/e10/qwen7b_layer_sweep_v1_1_2/case_rows.csv",
    )
    parser.add_argument(
        "--qwen1p5b-analysis",
        type=Path,
        default=PROJECT_ROOT
        / "results/e10/qwen1p5b_layer_sweep_v1_1_2/analysis.json",
    )
    parser.add_argument(
        "--qwen7b-analysis",
        type=Path,
        default=PROJECT_ROOT
        / "results/e10/qwen7b_layer_sweep_v1_1_2/analysis.json",
    )
    parser.add_argument(
        "--cross-model-analysis",
        type=Path,
        default=PROJECT_ROOT
        / "results/e10/qwen_layer_sweep_v1_1_2/cross_model_analysis.json",
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = reanalyze(
        args.qwen1p5b_case_rows,
        args.qwen7b_case_rows,
        args.qwen1p5b_analysis,
        args.qwen7b_analysis,
        args.cross_model_analysis,
    )
    write_json_or_stdout(payload, args.output)


if __name__ == "__main__":
    main()
