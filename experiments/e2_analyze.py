#!/usr/bin/env python3
"""Aggregate E2 quality evidence with seed CIs and coordinate controls."""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np


COORDINATE_RELATION = "coordinate_shift_identical_prefix"
ANALYSIS_SCHEMA_VERSION = "e2-analysis-v1"
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_CONFIDENCE = 0.95
IMMEDIATE_TOP1_GATE = 0.99
GREEDY_EM64_GATE = 0.95


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_seed(*parts: object) -> int:
    digest = hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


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
        if temporary.exists():
            temporary.unlink()


def atomic_write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    fieldnames = sorted({name for row in rows for name in row})
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_complete_cases(root: Path, *, expected: int) -> list[dict[str, Any]]:
    paths = sorted((root / "cases").glob("*.json"))
    payloads = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    complete = [payload for payload in payloads if payload.get("status") == "complete"]
    if len(complete) != expected:
        raise RuntimeError(
            f"expected {expected} complete cases under {root}, got {len(complete)}"
        )
    case_ids = [payload["case_id"] for payload in complete]
    if len(case_ids) != len(set(case_ids)):
        raise RuntimeError(f"duplicate case IDs under {root}")
    return complete


def load_teacher_cases(root: Path, *, expected: int) -> dict[tuple[str, str], dict[str, Any]]:
    paths = sorted((root / "cases").glob("*.json"))
    payloads = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    complete = [payload for payload in payloads if payload.get("status") == "complete"]
    if len(complete) != expected:
        raise RuntimeError(
            f"expected {expected} teacher diagnostics under {root}, got {len(complete)}"
        )
    mapping = {(payload["dataset"], payload["case_id"]): payload for payload in complete}
    if len(mapping) != expected:
        raise RuntimeError("duplicate teacher diagnostic keys")
    return mapping


def _teacher_fields(payload: dict[str, Any]) -> dict[str, float]:
    output: dict[str, float] = {}
    for horizon, metrics in payload["metrics"]["horizon_aggregates"].items():
        for metric_name, statistics in metrics.items():
            for statistic_name, value in statistics.items():
                output[
                    f"teacher_h{horizon}_{metric_name}_{statistic_name}"
                ] = float(value)
    return output


def flatten_case(
    payload: dict[str, Any],
    *,
    dataset: str,
    teacher: dict[str, Any],
) -> dict[str, Any]:
    immediate = payload["immediate_logits_vs_pf"]
    cache = payload["cache_quality_vs_pf"]
    mapped = cache["mapped_L_minus_1"]["maxima"]
    boundary = cache["recomputed_boundary_token"]["maxima"]
    prefix = payload["prefix_features"]
    representation = payload["representation_similarity"]
    exact = payload["greedy_continuation_vs_pf"]["exact_match"]
    stress = payload.get("matched_context_stress")
    row: dict[str, Any] = {
        "dataset": dataset,
        "case_id": payload["case_id"],
        "seed": int(payload["seed"]),
        "relation": payload["relation"],
        "span_length": int(payload["span_length"]),
        "target_prefix_length_N": int(
            stress["target_prefix_length_exact_N"]
            if stress
            else prefix["target_prefix_tokens"]
        ),
        "source_target_distance": int(prefix["physical_source_target_start_distance"]),
        "normalized_prefix_edit_distance": float(
            prefix["normalized_token_prefix_edit_distance"]
        ),
        "local_context_similarity": float(prefix["local_context_edit_similarity"]),
        "prefix_endpoint_hidden_cosine": float(
            representation["last_hidden_prefix_endpoint_source_vs_target"][
                "cosine_similarity"
            ]
        ),
        "same_token_first_hidden_cosine": float(
            representation["last_hidden_same_first_copied_token_source_vs_target"][
                "cosine_similarity"
            ]
        ),
        "mapped_key_relative_l2_max": float(mapped["max_key_relative_l2"]),
        "mapped_value_relative_l2_max": float(mapped["max_value_relative_l2"]),
        "mapped_key_cosine_error_max": float(mapped["max_key_cosine_error"]),
        "mapped_value_cosine_error_max": float(mapped["max_value_cosine_error"]),
        "boundary_key_relative_l2_max": float(boundary["max_key_relative_l2"]),
        "boundary_value_relative_l2_max": float(boundary["max_value_relative_l2"]),
        "boundary_key_cosine_error_max": float(boundary["max_key_cosine_error"]),
        "boundary_value_cosine_error_max": float(boundary["max_value_cosine_error"]),
        "immediate_kl_nats": float(immediate["kl_nats"]),
        "immediate_js_nats": float(immediate["js_nats"]),
        "immediate_total_variation": float(immediate["total_variation"]),
        "immediate_logits_relative_l2": float(
            immediate["candidate_vs_gold_tensor"]["relative_l2"]
        ),
        "immediate_top1_agreement": float(immediate["top1_agreement"]),
        "immediate_top5_set_agreement": float(immediate["top5_set_agreement"]),
        "greedy_em1": float(exact["1"]),
        "greedy_em4": float(exact["4"]),
        "greedy_em16": float(exact["16"]),
        "greedy_em64": float(exact["64"]),
    }
    row.update(_teacher_fields(teacher))
    return row


ERROR_METRICS = (
    "mapped_key_relative_l2_max",
    "mapped_value_relative_l2_max",
    "boundary_key_relative_l2_max",
    "boundary_value_relative_l2_max",
    "immediate_kl_nats",
    "immediate_js_nats",
    "immediate_total_variation",
    "immediate_logits_relative_l2",
    "teacher_h64_kl_nats_mean",
    "teacher_h64_js_nats_mean",
    "teacher_h64_total_variation_mean",
    "teacher_h64_logits_relative_l2_mean",
)


QUALITY_METRICS = (
    "immediate_top1_agreement",
    "immediate_top5_set_agreement",
    "greedy_em1",
    "greedy_em4",
    "greedy_em16",
    "greedy_em64",
    "teacher_h64_top1_agreement_mean",
    "teacher_h64_top5_set_agreement_mean",
)


def attach_coordinate_controls(rows: list[dict[str, Any]]) -> None:
    controls = {
        (row["seed"], row["span_length"]): row
        for row in rows
        if row["dataset"] == "standard" and row["relation"] == COORDINATE_RELATION
    }
    if len(controls) != 24:
        raise RuntimeError(f"expected 24 seed-by-length coordinate controls, got {len(controls)}")
    for row in rows:
        control = controls[(row["seed"], row["span_length"])]
        row["coordinate_control_case_id"] = control["case_id"]
        row["coordinate_control_context_matched"] = bool(row["dataset"] == "standard")
        for metric in ERROR_METRICS:
            value = float(row[metric])
            floor = float(control[metric])
            row[f"{metric}_minus_coordinate"] = float(value - floor)
            row[f"{metric}_noise_subtracted"] = float(max(0.0, value - floor))
            row[f"{metric}_over_coordinate"] = (
                float(value / floor) if floor > 0.0 else None
            )
        for metric in QUALITY_METRICS:
            row[f"{metric}_minus_coordinate"] = float(
                float(row[metric]) - float(control[metric])
            )


def bootstrap_mean(values: Sequence[float], *, seed: int) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0 or not np.isfinite(array).all():
        raise ValueError("bootstrap values must be finite and one-dimensional")
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, array.size, size=(BOOTSTRAP_RESAMPLES, array.size))
    estimates = array[indices].mean(axis=1)
    lower, upper = np.quantile(estimates, [0.025, 0.975], method="linear")
    return {
        "n_seeds": int(array.size),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "min": float(array.min()),
        "max": float(array.max()),
        "bootstrap_mean_ci95_low": float(lower),
        "bootstrap_mean_ci95_high": float(upper),
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "bootstrap_unit": "seed",
    }


GROUP_METRICS = (
    "normalized_prefix_edit_distance",
    "local_context_similarity",
    "prefix_endpoint_hidden_cosine",
    "same_token_first_hidden_cosine",
    *ERROR_METRICS,
    *QUALITY_METRICS,
    *(f"{metric}_noise_subtracted" for metric in ERROR_METRICS),
    *(f"{metric}_minus_coordinate" for metric in QUALITY_METRICS),
)


def group_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["dataset"] == "standard":
            key = ("standard", row["relation"], row["span_length"], None)
        else:
            key = ("stress", row["relation"], row["span_length"], row["target_prefix_length_N"])
        groups[key].append(row)
    output = []
    for key, group in sorted(groups.items(), key=lambda item: tuple(str(value) for value in item[0])):
        dataset, relation, length, n_value = key
        if len(group) != 3:
            raise RuntimeError(f"group {key} does not have three independent seeds")
        record: dict[str, Any] = {
            "dataset": dataset,
            "relation": relation,
            "span_length": length,
            "target_prefix_length_N": n_value,
            "seeds": sorted(int(row["seed"]) for row in group),
        }
        for metric in GROUP_METRICS:
            record[metric] = bootstrap_mean(
                [float(row[metric]) for row in group],
                seed=stable_seed(key, metric),
            )
        top1_rate = record["immediate_top1_agreement"]["mean"]
        em64_rate = record["greedy_em64"]["mean"]
        record["preregistered_quality_gate"] = {
            "immediate_top1_threshold": IMMEDIATE_TOP1_GATE,
            "greedy_em64_threshold": GREEDY_EM64_GATE,
            "immediate_top1_rate": top1_rate,
            "greedy_em64_rate": em64_rate,
            "passed": bool(
                top1_rate >= IMMEDIATE_TOP1_GATE and em64_rate >= GREEDY_EM64_GATE
            ),
        }
        output.append(record)
    return output


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(values.size, dtype=np.float64)
    start = 0
    while start < values.size:
        stop = start + 1
        while stop < values.size and sorted_values[stop] == sorted_values[start]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * ((start + 1) + stop)
        start = stop
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    first = _average_ranks(np.asarray(x, dtype=np.float64))
    second = _average_ranks(np.asarray(y, dtype=np.float64))
    first -= first.mean()
    second -= second.mean()
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denominator == 0.0:
        return None
    return float(np.clip(np.dot(first, second) / denominator, -1.0, 1.0))


def correlations(rows: Sequence[dict[str, Any]], *, dataset: str) -> dict[str, Any]:
    selected = [
        row
        for row in rows
        if row["dataset"] == dataset
        and (dataset == "stress" or row["relation"] != COORDINATE_RELATION)
    ]
    features = (
        "normalized_prefix_edit_distance",
        "source_target_distance",
        "local_context_similarity",
        "prefix_endpoint_hidden_cosine",
        "same_token_first_hidden_cosine",
    )
    outcomes = (
        "mapped_key_relative_l2_max",
        "mapped_value_relative_l2_max",
        "boundary_key_relative_l2_max",
        "boundary_value_relative_l2_max",
        "immediate_kl_nats",
        "immediate_total_variation",
        "immediate_logits_relative_l2",
        "immediate_top1_agreement",
        "greedy_em64",
        "teacher_h64_kl_nats_mean",
        "teacher_h64_top1_agreement_mean",
    )
    return {
        "dataset": dataset,
        "n_case_observations": len(selected),
        "inference_status": (
            "exploratory pooled-case Spearman; repeated measures across seed/length "
            "are not independent, so no p-values or causal claim"
        ),
        "rho": {
            feature: {
                outcome: spearman(
                    [float(row[feature]) for row in selected],
                    [float(row[outcome]) for row in selected],
                )
                for outcome in outcomes
            }
            for feature in features
        },
    }


def extract_e1_latency(path: Path) -> dict[tuple[int, int], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    output = {}
    for case in payload["cases"]:
        if case.get("status") != "complete" or "pf" not in case.get("summary", {}) or "tx_b1" not in case["summary"]:
            continue
        pf = case["summary"]["pf"]["metrics"]["execution_only_cuda_ms"]
        tx = case["summary"]["tx_b1"]["metrics"]["execution_only_cuda_ms"]
        output[(int(case["n"]), int(case["span_length"]))] = {
            "pf_execution_median_ms": float(pf["median"]),
            "pf_execution_median_ci95": [
                float(pf["bootstrap_median_ci95_low"]),
                float(pf["bootstrap_median_ci95_high"]),
            ],
            "tx_b1_execution_median_ms": float(tx["median"]),
            "tx_b1_execution_median_ci95": [
                float(tx["bootstrap_median_ci95_low"]),
                float(tx["bootstrap_median_ci95_high"]),
            ],
            "pf_over_tx_b1_median_speedup": float(pf["median"] / tx["median"]),
            "latency_source": str(path),
            "latency_source_sha256": canonicalized_sha256_file(path),
        }
    return output


def repeated_graft_evidence(standard_payloads: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for payload in standard_payloads:
        scan = payload.get("repeated_graft_scan")
        if scan is None:
            continue
        for checkpoint in scan["checkpoints"]:
            output.append(
                {
                    "case_id": payload["case_id"],
                    "seed": payload["seed"],
                    "span_length": payload["span_length"],
                    "graft_count": checkpoint["graft_count"],
                    "source_target_distance": checkpoint["source_target_distance"],
                    "mapped_key_relative_l2_max": checkpoint["mapped_L_minus_1"]["maxima"]["max_key_relative_l2"],
                    "mapped_value_relative_l2_max": checkpoint["mapped_L_minus_1"]["maxima"]["max_value_relative_l2"],
                    "immediate_kl_nats": checkpoint["immediate_logits"]["kl_nats"],
                    "immediate_total_variation": checkpoint["immediate_logits"]["total_variation"],
                    "immediate_top1_agreement": checkpoint["immediate_logits"]["top1_agreement"],
                    "greedy_em64": checkpoint["greedy_continuation"]["exact_match"]["64"],
                    "protocol": scan["protocol"],
                }
            )
    if len(output) != 6:
        raise RuntimeError(f"expected six repeated-graft checkpoints, got {len(output)}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--standard-root",
        type=Path,
        default=Path("results/raw/remote/e2/full_v1/shard_000_of_001"),
    )
    parser.add_argument(
        "--stress-root",
        type=Path,
        default=Path("results/raw/remote/e2/matched_context_stress_v1/shard_000_of_001"),
    )
    parser.add_argument(
        "--teacher-root",
        type=Path,
        default=Path("results/raw/remote/e2/teacher_forced_v1"),
    )
    parser.add_argument(
        "--e0-result",
        type=Path,
        default=Path("results/raw/remote/e0/e0_correctness.json"),
    )
    parser.add_argument(
        "--e1-result",
        type=Path,
        default=Path("results/raw/remote/e1/oracle_decisive_seed20260720.json"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("results/raw/remote/e2/analysis_v1"),
    )
    args = parser.parse_args()

    standard_payloads = load_complete_cases(args.standard_root, expected=144)
    stress_payloads = load_complete_cases(args.stress_root, expected=18)
    teacher = load_teacher_cases(args.teacher_root, expected=162)
    rows = [
        flatten_case(
            payload,
            dataset="standard",
            teacher=teacher[("standard", payload["case_id"])],
        )
        for payload in standard_payloads
    ] + [
        flatten_case(
            payload,
            dataset="stress",
            teacher=teacher[("stress", payload["case_id"])],
        )
        for payload in stress_payloads
    ]
    attach_coordinate_controls(rows)
    groups = group_rows(rows)
    e1_latency = extract_e1_latency(args.e1_result)
    pareto = []
    for group in groups:
        if group["dataset"] != "stress":
            continue
        key = (int(group["target_prefix_length_N"]), int(group["span_length"]))
        latency = e1_latency.get(key)
        quality = group["preregistered_quality_gate"]
        pareto.append(
            {
                "target_prefix_length_N": key[0],
                "span_length": key[1],
                "latency": latency,
                "quality": quality,
                "actual_speed_window": bool(
                    latency is not None
                    and latency["pf_over_tx_b1_median_speedup"] > 1.0
                ),
                "matched_pareto_qualifies": bool(
                    latency is not None
                    and latency["pf_over_tx_b1_median_speedup"] > 1.0
                    and quality["passed"]
                ),
            }
        )

    qualifying_groups = [
        {
            "dataset": group["dataset"],
            "relation": group["relation"],
            "span_length": group["span_length"],
            "target_prefix_length_N": group["target_prefix_length_N"],
        }
        for group in groups
        if group["preregistered_quality_gate"]["passed"]
    ]
    matched_qualifying = [entry for entry in pareto if entry["matched_pareto_qualifies"]]
    e0 = json.loads(args.e0_result.read_text(encoding="utf-8"))
    analysis = {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "status": "complete",
        "counts": {
            "standard_cases": len(standard_payloads),
            "stress_cases": len(stress_payloads),
            "teacher_diagnostics": len(teacher),
            "seed_bootstrap_groups": len(groups),
        },
        "statistics_contract": {
            "independent_unit": "seed",
            "seeds": [11, 23, 47],
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_ci": BOOTSTRAP_CONFIDENCE,
            "coordinate_pairing": (
                "same seed and span length; standard cases are context-matched by "
                "case construction, stress cases use the shorter standard coordinate "
                "control and are explicitly marked context-unmatched"
            ),
            "greedy_warning": (
                "greedy EM is a closed-loop chaotic-sensitivity metric: a numerical "
                "near-tie can alter later input tokens. Teacher-forced gold-path "
                "metrics isolate open-loop state/distribution error."
            ),
        },
        "e0_calibration": {
            "source": str(args.e0_result),
            "sha256": canonicalized_sha256_file(args.e0_result),
            "tolerances": e0["tolerances"],
        },
        "group_statistics": groups,
        "correlations": {
            "standard_changed_prefix": correlations(rows, dataset="standard"),
            "stress": correlations(rows, dataset="stress"),
        },
        "repeated_graft": repeated_graft_evidence(standard_payloads),
        "matched_quality_latency_pareto": pareto,
        "falsifier_assessment": {
            "preregistered_quality_gate": {
                "immediate_top1_rate_at_least": IMMEDIATE_TOP1_GATE,
                "greedy_em64_rate_at_least": GREEDY_EM64_GATE,
            },
            "quality_qualifying_groups": qualifying_groups,
            "matched_speed_and_quality_qualifying_groups": matched_qualifying,
            "no_stable_matched_pareto_region": len(matched_qualifying) == 0,
            "interpretation": (
                "Direct KV Transplant is falsified for the tested copied-output "
                "workload if no exact-N actual TX-B1 speed window also passes the "
                "pre-registered continuation-quality gate across three seeds."
            ),
        },
        "source_hashes": {
            "standard_summary": canonicalized_sha256_file(args.standard_root / "summary.json"),
            "stress_summary": canonicalized_sha256_file(args.stress_root / "summary.json"),
            "teacher_summary": canonicalized_sha256_file(args.teacher_root / "summary.json"),
            "e1_decisive": canonicalized_sha256_file(args.e1_result),
        },
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.output_root / "analysis.json", analysis)
    atomic_write_csv(args.output_root / "case_rows.csv", rows)
    flat_groups = []
    for group in groups:
        flat = {
            "dataset": group["dataset"],
            "relation": group["relation"],
            "span_length": group["span_length"],
            "target_prefix_length_N": group["target_prefix_length_N"],
            "quality_gate_passed": group["preregistered_quality_gate"]["passed"],
        }
        for metric in GROUP_METRICS:
            for statistic_name, value in group[metric].items():
                if statistic_name != "bootstrap_unit":
                    flat[f"{metric}_{statistic_name}"] = value
        flat_groups.append(flat)
    atomic_write_csv(args.output_root / "group_rows.csv", flat_groups)
    manifest = {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "analysis_sha256": canonicalized_sha256_file(args.output_root / "analysis.json"),
        "case_rows_sha256": canonicalized_sha256_file(args.output_root / "case_rows.csv"),
        "group_rows_sha256": canonicalized_sha256_file(args.output_root / "group_rows.csv"),
        "script_sha256": canonicalized_sha256_file(Path(__file__)),
    }
    atomic_write_json(args.output_root / "manifest.json", manifest)
    print(json.dumps({"status": "complete", **manifest}, sort_keys=True))


if __name__ == "__main__":
    main()
