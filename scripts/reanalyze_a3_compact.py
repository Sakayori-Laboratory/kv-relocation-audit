#!/usr/bin/env python3
"""CPU-only reanalysis of the four submitted task-viability cells.

The script consumes privacy-safe case tables rather than historical machine
manifests.  It independently recomputes the reported continuation accuracies,
paired confidence intervals, greedy exact matches, and the primary replay/task
ratios, then checks them against the submitted analysis JSON files.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from direct_kv.compact_reanalysis import (
    CompactReanalysisError,
    assert_close,
    assert_equal,
    load_csv_rows,
    load_json_object,
    write_json_or_stdout,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESAMPLES = 10_000


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def _bool(value: Any, *, name: str) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "1.0"}:
        return True
    if normalized in {"false", "0", "0.0"}:
        return False
    raise CompactReanalysisError(f"{name} is not boolean: {value!r}")


def _bootstrap_indices(
    labels: Sequence[Any], *, expected: Mapping[Any, int], seed: int
) -> np.ndarray:
    values = np.asarray(list(labels), dtype=object)
    if Counter(values.tolist()) != Counter(expected):
        raise CompactReanalysisError(
            f"bootstrap strata differ: {dict(Counter(values.tolist()))}"
        )
    generator = np.random.default_rng(seed)
    output = np.empty((RESAMPLES, len(values)), dtype=np.int64)
    cursor = 0
    for label in expected:
        positions = np.flatnonzero(values == label)
        draws = generator.integers(0, positions.size, size=(RESAMPLES, positions.size))
        output[:, cursor : cursor + positions.size] = positions[draws]
        cursor += positions.size
    return output


def _ci(values: np.ndarray, indices: np.ndarray) -> tuple[float, float]:
    draws = values[indices].mean(axis=1)
    low, high = np.quantile(draws, (0.025, 0.975), method="linear")
    return float(low), float(high)


def _smol_wikitext(case_path: Path, analysis_path: Path) -> dict[str, Any]:
    rows = [
        row
        for row in load_csv_rows(
            case_path,
            [
                "regime",
                "content_seed",
                "pf_corpus_top1_accuracy",
                "tx_b1_corpus_top1_accuracy",
                "pf_tx_greedy_em64",
                "pf_replay_completion_cuda_ms",
                "tx_b1_replay_completion_cuda_ms",
                "pf_task_completion_cuda_ms",
                "tx_b1_task_completion_cuda_ms",
            ],
        )
        if row["regime"] == "primary_n2048_l512"
    ]
    if len(rows) != 90:
        raise CompactReanalysisError("A3 primary SmolLM2 case table is incomplete")
    pf = np.asarray([float(row["pf_corpus_top1_accuracy"]) for row in rows])
    tx = np.asarray([float(row["tx_b1_corpus_top1_accuracy"]) for row in rows])
    delta = tx - pf
    indices = _bootstrap_indices(
        [int(row["content_seed"]) for row in rows],
        expected={11: 30, 23: 30, 47: 30},
        seed=20_260_720,
    )
    delta_low, delta_high = _ci(delta, indices)
    pf_task = np.asarray([float(row["pf_task_completion_cuda_ms"]) for row in rows])
    tx_task = np.asarray([float(row["tx_b1_task_completion_cuda_ms"]) for row in rows])
    task_ratio = float(pf_task.mean() / tx_task.mean())
    task_ratio_draws = pf_task[indices].mean(axis=1) / tx_task[indices].mean(axis=1)
    task_low, task_high = np.quantile(
        task_ratio_draws, (0.025, 0.975), method="linear"
    )
    pf_replay = np.asarray([float(row["pf_replay_completion_cuda_ms"]) for row in rows])
    tx_replay = np.asarray([float(row["tx_b1_replay_completion_cuda_ms"]) for row in rows])

    analysis = load_json_object(analysis_path)
    group = next(
        row
        for row in analysis["group_statistics"]
        if row["regime"] == "primary_n2048_l512"
    )
    summaries = group["metric_summaries"]
    assert_close(pf.mean(), summaries["pf_corpus_top1_accuracy"]["mean"], name="A3.smol.pf")
    assert_close(tx.mean(), summaries["tx_b1_corpus_top1_accuracy"]["mean"], name="A3.smol.tx")
    assert_close(delta_low, summaries["tx_minus_pf_corpus_top1_accuracy"]["bootstrap_mean_ci95_low"], name="A3.smol.delta_low")
    assert_close(delta_high, summaries["tx_minus_pf_corpus_top1_accuracy"]["bootstrap_mean_ci95_high"], name="A3.smol.delta_high")
    assert_close(task_ratio, group["pf_over_tx_b1_cuda_speedup"]["ratio_of_means"], name="A3.smol.task_ratio")
    assert_close(float(task_low), group["pf_over_tx_b1_cuda_speedup"]["bootstrap_ratio_of_means_ci95_low"], name="A3.smol.task_low")
    assert_close(float(task_high), group["pf_over_tx_b1_cuda_speedup"]["bootstrap_ratio_of_means_ci95_high"], name="A3.smol.task_high")
    em = sum(_bool(row["pf_tx_greedy_em64"], name="A3.smol.em") for row in rows)
    assert_equal(em, 0, name="A3.smol.em_numerator")
    return {
        "model_workload": "SmolLM2-1.7B / natural text",
        "cases": 90,
        "pf_accuracy": float(pf.mean()),
        "candidate_accuracy": float(tx.mean()),
        "pf_minus_candidate_loss_pp": float(100.0 * (pf.mean() - tx.mean())),
        "loss_ci95_pp": [float(-100.0 * delta_high), float(-100.0 * delta_low)],
        "greedy_em64": [em, 90],
        "replay_pf_over_candidate": float(pf_replay.mean() / tx_replay.mean()),
        "task_pf_over_candidate": task_ratio,
        "task_ratio_ci95": [float(task_low), float(task_high)],
    }


def _qwen(case_path: Path, analysis_path: Path, label: str) -> dict[str, Any]:
    rows = load_csv_rows(
        case_path,
        [
            "case_id",
            "content_seed",
            "path_id",
            "corpus_top1_accuracy",
            "raw_greedy_vs_pf_chunk_exact_match",
        ],
    )
    by_case: dict[str, dict[str, dict[str, str]]] = {}
    for row in rows:
        if row["path_id"] in {"pf_chunk_qwen_anchor", "tx_raw"}:
            by_case.setdefault(row["case_id"], {})[row["path_id"]] = row
    if len(by_case) != 90 or any(set(value) != {"pf_chunk_qwen_anchor", "tx_raw"} for value in by_case.values()):
        raise CompactReanalysisError(f"A3 {label} PF/raw pairs are incomplete")
    ordered = [by_case[key] for key in sorted(by_case)]
    pf = np.asarray(
        [float(pair["pf_chunk_qwen_anchor"]["corpus_top1_accuracy"]) for pair in ordered]
    )
    tx = np.asarray([float(pair["tx_raw"]["corpus_top1_accuracy"]) for pair in ordered])
    seeds = [int(pair["tx_raw"]["content_seed"]) for pair in ordered]
    indices = _bootstrap_indices(
        seeds, expected={11: 30, 23: 30, 47: 30}, seed=20_260_722
    )
    delta_low, delta_high = _ci(tx - pf, indices)
    em = sum(
        _bool(
            pair["tx_raw"]["raw_greedy_vs_pf_chunk_exact_match"],
            name=f"A3.{label}.em",
        )
        for pair in ordered
    )
    analysis = load_json_object(analysis_path)["raw_quality_equivalence"]
    assert_close(pf.mean() - tx.mean(), analysis["point_pf_minus_tx_loss"], name=f"A3.{label}.loss")
    assert_close(delta_low, analysis["tx_minus_pf_percentile_ci95_low"], name=f"A3.{label}.delta_low")
    assert_close(delta_high, analysis["tx_minus_pf_percentile_ci95_high"], name=f"A3.{label}.delta_high")
    assert_equal(em, analysis["greedy_64_pf_chunk_vs_tx_raw"]["exact_match_numerator"], name=f"A3.{label}.em_numerator")
    return {
        "model_workload": label,
        "cases": 90,
        "pf_accuracy": float(pf.mean()),
        "candidate_accuracy": float(tx.mean()),
        "pf_minus_candidate_loss_pp": float(100.0 * (pf.mean() - tx.mean())),
        "loss_ci95_pp": [float(-100.0 * delta_high), float(-100.0 * delta_low)],
        "greedy_em64": [em, 90],
    }


def _code_diff(case_path: Path, analysis_path: Path) -> dict[str, Any]:
    rows = load_csv_rows(
        case_path,
        [
            "repository",
            "pf_accuracy",
            "tx_accuracy",
            "tx_minus_pf_accuracy",
            "pf_tx_greedy_em64",
        ],
    )
    if len(rows) != 30:
        raise CompactReanalysisError("A3 code-diff table is incomplete")
    indices = _bootstrap_indices(
        [row["repository"] for row in rows],
        expected={"flask": 10, "requests": 10, "httpx": 10},
        seed=20_260_722,
    )
    pf = np.asarray([float(row["pf_accuracy"]) for row in rows])
    tx = np.asarray([float(row["tx_accuracy"]) for row in rows])
    delta = np.asarray([float(row["tx_minus_pf_accuracy"]) for row in rows])
    delta_low, delta_high = _ci(delta, indices)
    em = sum(_bool(row["pf_tx_greedy_em64"], name="A3.code_diff.em") for row in rows)
    analysis = load_json_object(analysis_path)
    summaries = analysis["metric_summaries"]
    assert_close(pf.mean(), summaries["pf_accuracy"]["point"], name="A3.code_diff.pf")
    assert_close(tx.mean(), summaries["tx_accuracy"]["point"], name="A3.code_diff.tx")
    assert_close(delta_low, summaries["tx_minus_pf_accuracy"]["ci95_low"], name="A3.code_diff.delta_low")
    assert_close(delta_high, summaries["tx_minus_pf_accuracy"]["ci95_high"], name="A3.code_diff.delta_high")
    assert_equal(em, analysis["quality_gate"]["greedy_em64_numerator"], name="A3.code_diff.em_numerator")
    return {
        "model_workload": "SmolLM2-1.7B / code diff",
        "cases": 30,
        "pf_accuracy": float(pf.mean()),
        "candidate_accuracy": float(tx.mean()),
        "pf_minus_candidate_loss_pp": float(100.0 * (pf.mean() - tx.mean())),
        "loss_ci95_pp": [float(-100.0 * delta_high), float(-100.0 * delta_low)],
        "greedy_em64": [em, 30],
    }


def analyze(
    *,
    smol_cases: Path,
    smol_analysis: Path,
    qwen1p5b_cases: Path,
    qwen1p5b_analysis: Path,
    qwen7b_cases: Path,
    qwen7b_analysis: Path,
    code_diff_cases: Path,
    code_diff_analysis: Path,
) -> dict[str, Any]:
    cells = [
        _smol_wikitext(smol_cases, smol_analysis),
        _qwen(qwen1p5b_cases, qwen1p5b_analysis, "Qwen2.5-1.5B / natural text"),
        _qwen(qwen7b_cases, qwen7b_analysis, "Qwen2.5-7B-Instruct / natural text"),
        _code_diff(code_diff_cases, code_diff_analysis),
    ]
    losses = [cell["pf_minus_candidate_loss_pp"] for cell in cells]
    return {
        "schema_version": "a3-compact-reanalysis-v1",
        "status": "pass",
        "cells": cells,
        "reported_loss_range_pp": [min(losses), max(losses)],
        "all_cells_exceed_one_point_margin": all(loss > 1.0 for loss in losses),
        "verified_against_submitted_analyses": True,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smol-cases", type=Path, default=Path("results/e4/analysis_v1/case_rows.csv"))
    parser.add_argument("--smol-analysis", type=Path, default=Path("results/e4/analysis_v1/analysis.json"))
    parser.add_argument("--qwen1p5b-cases", type=Path, default=Path("results/e5b/qwen_replication_v1/case_rows.csv"))
    parser.add_argument("--qwen1p5b-analysis", type=Path, default=Path("results/e5b/qwen_replication_v1/analysis.json"))
    parser.add_argument("--qwen7b-cases", type=Path, default=Path("results/e4c_e5c/qwen7b_replication_v1/case_rows.csv"))
    parser.add_argument("--qwen7b-analysis", type=Path, default=Path("results/e4c_e5c/qwen7b_replication_v1/analysis.json"))
    parser.add_argument("--code-diff-cases", type=Path, default=Path("results/e4e/code_diff_replay_v1/case_rows.csv"))
    parser.add_argument("--code-diff-analysis", type=Path, default=Path("results/e4e/code_diff_replay_v1/analysis.json"))
    parser.add_argument("--output", type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    fields = (
        "smol_cases",
        "smol_analysis",
        "qwen1p5b_cases",
        "qwen1p5b_analysis",
        "qwen7b_cases",
        "qwen7b_analysis",
        "code_diff_cases",
        "code_diff_analysis",
    )
    write_json_or_stdout(
        analyze(**{field: _resolve(getattr(args, field)) for field in fields}),
        args.output,
    )


if __name__ == "__main__":
    main()
