#!/usr/bin/env python3
"""Reanalyze Audit A6 from public derived case and layer tables.

The script uses no raw attention tensors, historical runner, or private
protocol.  It recomputes all case-level scalar bootstrap summaries and frozen
descriptors from ``case_rows.csv``, then checks the retained layer table and
submitted ``analysis.json`` for consistency.
"""

from __future__ import annotations

import argparse
import math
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
    exact_int,
    finite_float,
    load_csv_rows,
    load_json_object,
    percentile_summary,
    stratified_bootstrap_replicate_major,
    write_json_or_stdout,
)


ANCHORS = ("gold", "raw")
CONTENT_SEEDS = (11, 23, 47)
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20_260_727
NEAR_GOLD_NORMALIZED_JS_MARGIN = 0.01
CASE_METRICS = (
    "mean_full_js_nats",
    "mean_full_js_over_ln2",
    "mean_full_tv",
    "mean_mapped_abs_mass_delta",
    "mean_mapped_gold_mass",
    "mean_mapped_raw_mass",
    "mean_mapped_conditional_js_nats",
    "D_K",
    "D_V",
    "D_interaction",
    "D_joint",
    "log_DV_over_DK",
)


def _case_grid(
    rows: Sequence[Mapping[str, str]],
) -> tuple[list[str], list[int], dict[tuple[str, str], Mapping[str, str]]]:
    case_order: list[str] = []
    identity: dict[str, tuple[str, int]] = {}
    by_key: dict[tuple[str, str], Mapping[str, str]] = {}
    for row_number, row in enumerate(rows, start=2):
        case_id = row["case_id"]
        anchor = row["anchor"]
        if anchor not in ANCHORS:
            raise CompactReanalysisError(f"A6 row {row_number} has unknown anchor {anchor}")
        content_seed = exact_int(row["content_seed"], name=f"row {row_number}.content_seed")
        observed_identity = (row["sample_id"], content_seed)
        if case_id not in identity:
            identity[case_id] = observed_identity
            case_order.append(case_id)
        elif identity[case_id] != observed_identity:
            raise CompactReanalysisError(f"A6 case {case_id} has inconsistent identity")
        key = (case_id, anchor)
        if key in by_key:
            raise CompactReanalysisError(f"duplicate A6 case/anchor row: {key}")
        by_key[key] = row
    if len(case_order) != 90 or len(set(case_order)) != 90:
        raise CompactReanalysisError("A6 compact table must contain 90 unique cases")
    expected = {(case_id, anchor) for case_id in case_order for anchor in ANCHORS}
    if set(by_key) != expected:
        raise CompactReanalysisError("A6 case/anchor grid is incomplete")
    strata = [identity[case_id][1] for case_id in case_order]
    if Counter(strata) != Counter({seed: 30 for seed in CONTENT_SEEDS}):
        raise CompactReanalysisError("A6 case rows differ from the 30/30/30 strata")
    return case_order, strata, by_key


def _verify_layer_rows(
    layer_rows_path: Path, statistics: Mapping[str, Any]
) -> int:
    rows = load_csv_rows(
        layer_rows_path,
        (
            "anchor",
            "metric",
            "layer",
            "mean",
            "simultaneous_ci95_low",
            "simultaneous_ci95_high",
        ),
    )
    expected: dict[tuple[str, str, int], Mapping[str, Any]] = {}
    for anchor, metrics in statistics["layer_profiles"].items():
        for metric, records in metrics.items():
            for record in records:
                expected[(anchor, metric, int(record["layer"]))] = record
    for metric, records in statistics["state_error_layer_profiles"].items():
        for record in records:
            expected[("shared_mapped_state", metric, int(record["layer"]))] = record
    if len(rows) != len(expected) or len(rows) != 192:
        raise CompactReanalysisError(
            f"A6 layer table size differs: rows={len(rows)}, expected={len(expected)}"
        )
    seen: set[tuple[str, str, int]] = set()
    for row_number, row in enumerate(rows, start=2):
        key = (
            row["anchor"],
            row["metric"],
            exact_int(row["layer"], name=f"layer row {row_number}.layer"),
        )
        if key in seen or key not in expected:
            raise CompactReanalysisError(f"unexpected or duplicate A6 layer row: {key}")
        seen.add(key)
        submitted = expected[key]
        for field, submitted_field in (
            ("mean", "mean"),
            ("simultaneous_ci95_low", "simultaneous_ci95_low"),
            ("simultaneous_ci95_high", "simultaneous_ci95_high"),
        ):
            assert_close(
                row[field],
                submitted[submitted_field],
                name=f"A6.layer.{key}.{field}",
            )
    return len(rows)


def reanalyze(case_rows: Path, layer_rows: Path, analysis_path: Path) -> dict[str, Any]:
    """Recompute A6 scalar statistics and validate all retained summaries."""

    rows = load_csv_rows(
        case_rows,
        ("case_id", "sample_id", "content_seed", "anchor", *CASE_METRICS),
    )
    if len(rows) != 180:
        raise CompactReanalysisError(f"A6 expects 180 case/anchor rows, observed {len(rows)}")
    case_order, strata, by_key = _case_grid(rows)
    indices = stratified_bootstrap_replicate_major(
        strata, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
    )

    recomputed: dict[str, dict[str, dict[str, float]]] = {}
    for anchor in ANCHORS:
        recomputed[anchor] = {}
        for metric in CASE_METRICS:
            values = np.asarray(
                [
                    finite_float(
                        by_key[(case_id, anchor)][metric],
                        name=f"{case_id}.{anchor}.{metric}",
                    )
                    for case_id in case_order
                ],
                dtype=np.float64,
            )
            draws = values[indices].mean(axis=1)
            summary = percentile_summary(float(values.mean()), draws)
            recomputed[anchor][metric] = {
                "mean": summary["point_estimate"],
                "ci95_low": summary["percentile_ci95_low"],
                "ci95_high": summary["percentile_ci95_high"],
                "bootstrap_standard_error": summary["bootstrap_standard_error"],
            }

    submitted = load_json_object(analysis_path)
    statistics = submitted.get("statistics")
    if not isinstance(statistics, Mapping):
        raise CompactReanalysisError("A6 analysis lacks statistics")
    submitted_summaries = statistics["anchor_summaries"]
    for anchor in ANCHORS:
        for metric in CASE_METRICS:
            for field in ("mean", "ci95_low", "ci95_high", "bootstrap_standard_error"):
                assert_close(
                    recomputed[anchor][metric][field],
                    submitted_summaries[anchor][metric][field],
                    name=f"A6.{anchor}.{metric}.{field}",
                )

    gold = recomputed["gold"]
    decisions = {
        "conditional_v_larger_than_k_ci_excludes_zero": bool(
            gold["log_DV_over_DK"]["ci95_low"] > 0.0
        ),
        "near_gold_attention_operational_descriptor_allowed": bool(
            gold["mean_full_js_over_ln2"]["ci95_high"]
            < NEAR_GOLD_NORMALIZED_JS_MARGIN
        ),
        "primary_anchor": "gold",
        "raw_anchor_is_secondary_sensitivity": True,
        "neither_gate_is_task_quality_or_distribution_equivalence": True,
    }
    assert_equal(decisions, statistics["frozen_decisions"], name="A6.frozen_decisions")
    bootstrap_contract = statistics["bootstrap"]
    assert_equal(BOOTSTRAP_RESAMPLES, bootstrap_contract["resamples"], name="A6.bootstrap.resamples")
    assert_equal(BOOTSTRAP_SEED, bootstrap_contract["seed"], name="A6.bootstrap.seed")
    assert_equal(list(CONTENT_SEEDS), bootstrap_contract["strata"], name="A6.bootstrap.strata")

    layer_row_count = _verify_layer_rows(layer_rows, statistics)
    gold_rows = [by_key[(case_id, "gold")] for case_id in case_order]
    v_larger_count = sum(
        finite_float(row["D_V"], name="gold.D_V")
        > finite_float(row["D_K"], name="gold.D_K")
        for row in gold_rows
    )
    geometric_ratio = math.exp(gold["log_DV_over_DK"]["mean"])
    geometric_low = math.exp(gold["log_DV_over_DK"]["ci95_low"])
    geometric_high = math.exp(gold["log_DV_over_DK"]["ci95_high"])

    return {
        "schema_version": "a6-compact-reanalysis-v1",
        "status": "pass",
        "inputs": {
            "case_rows": str(case_rows),
            "layer_rows": str(layer_rows),
            "submitted_analysis": str(analysis_path),
            "raw_attention_tensors_required": False,
            "private_protocol_required": False,
        },
        "counts": {
            "cases": 90,
            "anchors": 2,
            "case_anchor_rows": len(rows),
            "layer_rows_verified": layer_row_count,
            "gold_anchor_cases_with_D_V_greater_than_D_K": v_larger_count,
        },
        "bootstrap": {
            "resamples": BOOTSTRAP_RESAMPLES,
            "seed": BOOTSTRAP_SEED,
            "paired_within_case": True,
            "strata": list(CONTENT_SEEDS),
        },
        "headline": {
            "gold_anchor_geometric_mean_D_V_over_D_K": geometric_ratio,
            "geometric_mean_ci95_low": geometric_low,
            "geometric_mean_ci95_high": geometric_high,
            "gold_anchor_normalized_attention_JS_mean": gold[
                "mean_full_js_over_ln2"
            ]["mean"],
            "D_K_mean": gold["D_K"]["mean"],
            "D_V_mean": gold["D_V"]["mean"],
            "D_interaction_mean": gold["D_interaction"]["mean"],
            "D_joint_mean": gold["D_joint"]["mean"],
            "raw_anchor_geometric_mean_D_V_over_D_K": math.exp(
                recomputed["raw"]["log_DV_over_DK"]["mean"]
            ),
        },
        "frozen_decisions": decisions,
        "verified_against_submitted_analysis": True,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case-rows",
        type=Path,
        default=PROJECT_ROOT / "results/e7/fixed_query_attention_v1/case_rows.csv",
    )
    parser.add_argument(
        "--layer-rows",
        type=Path,
        default=PROJECT_ROOT / "results/e7/fixed_query_attention_v1/layer_rows.csv",
    )
    parser.add_argument(
        "--analysis",
        type=Path,
        default=PROJECT_ROOT / "results/e7/fixed_query_attention_v1/analysis.json",
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = reanalyze(args.case_rows, args.layer_rows, args.analysis)
    write_json_or_stdout(payload, args.output)


if __name__ == "__main__":
    main()
