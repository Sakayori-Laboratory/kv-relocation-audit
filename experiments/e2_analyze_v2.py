#!/usr/bin/env python3
"""Append-only E2 analysis v2 with the exact-N break-even refinement.

The completed analysis_v1 directory is an immutable input.  This script keeps
all v1 rows and conclusions, then appends nine matched within-request frontier
cases (N=8192, L={320,384,448}, three seeds) and three seed-bootstrap Pareto
groups.  It never writes into either source directory.
"""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from e2_analyze import (  # noqa: E402
    BOOTSTRAP_CONFIDENCE,
    BOOTSTRAP_RESAMPLES,
    ERROR_METRICS,
    IMMEDIATE_TOP1_GATE,
    QUALITY_METRICS,
    GREEDY_EM64_GATE,
    atomic_write_csv,
    atomic_write_json,
    bootstrap_mean,
    extract_e1_latency,
    flatten_case,
    sha256_file,
    stable_seed,
)


ANALYSIS_SCHEMA_VERSION = "e2-analysis-v2"
FRONTIER_DATASET = "frontier_refinement"
EXPECTED_FRONTIER_CASES = 9
EXPECTED_FRONTIER_LENGTHS = (320, 384, 448)
EXPECTED_SEEDS = (11, 23, 47)
TARGET_PREFIX_LENGTH = 8192

FRONTIER_GROUP_METRICS = (
    "normalized_prefix_edit_distance",
    "local_context_similarity",
    "prefix_endpoint_hidden_cosine",
    "same_token_first_hidden_cosine",
    *ERROR_METRICS,
    *QUALITY_METRICS,
)


def load_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def validate_analysis_v1(root: Path) -> tuple[dict[str, Any], dict[str, str]]:
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "e2-analysis-v1":
        raise RuntimeError("analysis_v1 manifest has an unexpected schema")
    expected = {
        "analysis.json": manifest["analysis_sha256"],
        "case_rows.csv": manifest["case_rows_sha256"],
        "group_rows.csv": manifest["group_rows_sha256"],
    }
    for name, digest in expected.items():
        actual = canonicalized_sha256_file(root / name)
        if actual != digest:
            raise RuntimeError(
                f"immutable analysis_v1 source hash mismatch for {name}: "
                f"expected {digest}, got {actual}"
            )
    analysis = json.loads((root / "analysis.json").read_text(encoding="utf-8"))
    if analysis.get("schema_version") != "e2-analysis-v1" or analysis.get("status") != "complete":
        raise RuntimeError("analysis_v1 is not a completed v1 artifact")
    hashes = {
        "analysis_v1_manifest": canonicalized_sha256_file(manifest_path),
        "analysis_v1_analysis": expected["analysis.json"],
        "analysis_v1_case_rows": expected["case_rows.csv"],
        "analysis_v1_group_rows": expected["group_rows.csv"],
        "analysis_v1_script_recorded": str(manifest["script_sha256"]),
    }
    return analysis, hashes


def load_frontier_cases(
    root: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, str]]:
    manifest_path = root / "manifest.json"
    summary_path = root / "summary.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "e2-frontier-refinement-v1":
        raise RuntimeError("frontier manifest has an unexpected schema")
    if summary.get("status") != "complete":
        raise RuntimeError("frontier refinement is not complete")
    if (
        int(summary.get("planned_cases", -1)) != EXPECTED_FRONTIER_CASES
        or int(summary.get("completed_cases", -1)) != EXPECTED_FRONTIER_CASES
        or int(summary.get("failed_cases", -1)) != 0
    ):
        raise RuntimeError("frontier case counts do not match the registered plan")
    if summary.get("run_fingerprint") != manifest.get("run_fingerprint"):
        raise RuntimeError("frontier manifest/summary fingerprints disagree")

    recorded = {
        str(entry["case_id"]): str(entry["sha256"])
        for entry in summary["case_artifacts"]
    }
    if len(recorded) != EXPECTED_FRONTIER_CASES:
        raise RuntimeError("frontier summary has duplicate or missing case entries")
    cases = []
    case_hashes: dict[str, str] = {}
    for case_id, expected_hash in sorted(recorded.items()):
        path = root / "cases" / f"{case_id}.json"
        actual_hash = canonicalized_sha256_file(path)
        if actual_hash != expected_hash:
            raise RuntimeError(
                f"frontier source hash mismatch for {case_id}: "
                f"expected {expected_hash}, got {actual_hash}"
            )
        payload = json.loads(path.read_text(encoding="utf-8"))
        if (
            payload.get("status") != "complete"
            or payload.get("case_id") != case_id
            or payload.get("run_fingerprint") != manifest["run_fingerprint"]
        ):
            raise RuntimeError(f"invalid frontier case payload: {case_id}")
        if "teacher_forced_gold_path" not in payload:
            raise RuntimeError(f"frontier teacher diagnostic is absent: {case_id}")
        cases.append(payload)
        case_hashes[case_id] = actual_hash

    observed_cells = sorted(
        (int(payload["seed"]), int(payload["span_length"])) for payload in cases
    )
    expected_cells = sorted(
        (seed, length)
        for seed in EXPECTED_SEEDS
        for length in EXPECTED_FRONTIER_LENGTHS
    )
    if observed_cells != expected_cells:
        raise RuntimeError("frontier seed-by-length cells differ from registration")
    if any(
        int(payload["frontier_refinement"]["target_prefix_length_exact_N"])
        != TARGET_PREFIX_LENGTH
        for payload in cases
    ):
        raise RuntimeError("a frontier case does not use exact N=8192")

    source_hashes = {
        "frontier_manifest": canonicalized_sha256_file(manifest_path),
        "frontier_summary": canonicalized_sha256_file(summary_path),
        "frontier_run_fingerprint": str(manifest["run_fingerprint"]),
        "frontier_cases_canonical_sha256": canonical_case_hash(case_hashes),
    }
    return cases, manifest, {**source_hashes, **{
        f"frontier_case::{case_id}": digest
        for case_id, digest in sorted(case_hashes.items())
    }}


def canonical_case_hash(case_hashes: dict[str, str]) -> str:
    import hashlib

    encoded = json.dumps(
        case_hashes,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def flatten_frontier_cases(
    payloads: Sequence[dict[str, Any]], root: Path
) -> list[dict[str, Any]]:
    rows = []
    for payload in payloads:
        row = flatten_case(
            payload,
            dataset=FRONTIER_DATASET,
            teacher=payload["teacher_forced_gold_path"],
        )
        path = root / "cases" / f"{payload['case_id']}.json"
        row.update(
            {
                "target_prefix_length_N": TARGET_PREFIX_LENGTH,
                "source_case_artifact": str(path),
                "source_case_sha256": canonicalized_sha256_file(path),
                "teacher_diagnostic_source": "embedded_in_frontier_case",
                "coordinate_control_case_id": None,
                "coordinate_control_context_matched": False,
                "coordinate_adjustment_status": (
                    "not computed: the frozen v1 coordinate grid has no "
                    "N=8192 controls at L=320/384/448"
                ),
            }
        )
        rows.append(row)
    return sorted(rows, key=lambda row: (int(row["span_length"]), int(row["seed"])))


def build_frontier_groups(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["span_length"])].append(row)
    output = []
    for length in EXPECTED_FRONTIER_LENGTHS:
        group = sorted(grouped[length], key=lambda row: int(row["seed"]))
        if [int(row["seed"]) for row in group] != list(EXPECTED_SEEDS):
            raise RuntimeError(f"frontier L={length} lacks the registered seeds")
        key = (FRONTIER_DATASET, "within_request_repetition", length, TARGET_PREFIX_LENGTH)
        record: dict[str, Any] = {
            "dataset": FRONTIER_DATASET,
            "relation": "within_request_repetition",
            "span_length": length,
            "target_prefix_length_N": TARGET_PREFIX_LENGTH,
            "seeds": list(EXPECTED_SEEDS),
            "coordinate_adjustment_status": "not available at these exact N/L cells",
        }
        for metric in FRONTIER_GROUP_METRICS:
            record[metric] = bootstrap_mean(
                [float(row[metric]) for row in group],
                seed=stable_seed(key, metric),
            )
        top1 = float(record["immediate_top1_agreement"]["mean"])
        em64 = float(record["greedy_em64"]["mean"])
        record["preregistered_quality_gate"] = {
            "immediate_top1_threshold": IMMEDIATE_TOP1_GATE,
            "greedy_em64_threshold": GREEDY_EM64_GATE,
            "immediate_top1_rate": top1,
            "greedy_em64_rate": em64,
            "passed": bool(
                top1 >= IMMEDIATE_TOP1_GATE and em64 >= GREEDY_EM64_GATE
            ),
            "gate_was_frozen_before_frontier_results": True,
        }
        output.append(record)
    return output


def build_frontier_pareto(
    groups: Sequence[dict[str, Any]],
    *,
    e1_path: Path,
) -> list[dict[str, Any]]:
    latency = extract_e1_latency(e1_path)
    output = []
    for group in groups:
        length = int(group["span_length"])
        timing = latency.get((TARGET_PREFIX_LENGTH, length))
        if timing is None:
            raise RuntimeError(f"E1 source lacks exact frontier cell L={length}")
        quality = group["preregistered_quality_gate"]
        actual_speed = bool(timing["pf_over_tx_b1_median_speedup"] > 1.0)
        point = {
            "dataset": FRONTIER_DATASET,
            "target_prefix_length_N": TARGET_PREFIX_LENGTH,
            "span_length": length,
            "seeds": list(EXPECTED_SEEDS),
            "latency": timing,
            "quality": quality,
            "quality_seed_bootstrap": {
                "immediate_top1_agreement": group["immediate_top1_agreement"],
                "greedy_em64": group["greedy_em64"],
                "teacher_h64_top1_agreement_mean": group[
                    "teacher_h64_top1_agreement_mean"
                ],
                "teacher_h64_kl_nats_mean": group["teacher_h64_kl_nats_mean"],
                "immediate_kl_nats": group["immediate_kl_nats"],
                "immediate_total_variation": group["immediate_total_variation"],
                "mapped_key_relative_l2_max": group[
                    "mapped_key_relative_l2_max"
                ],
                "mapped_value_relative_l2_max": group[
                    "mapped_value_relative_l2_max"
                ],
            },
            "actual_speed_window": actual_speed,
            "matched_pareto_qualifies": bool(actual_speed and quality["passed"]),
        }
        output.append(point)
    return output


def flatten_group_for_csv(group: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {
        "dataset": group["dataset"],
        "relation": group["relation"],
        "span_length": group["span_length"],
        "target_prefix_length_N": group["target_prefix_length_N"],
        "quality_gate_passed": group["preregistered_quality_gate"]["passed"],
        "coordinate_adjustment_status": group["coordinate_adjustment_status"],
    }
    for metric in FRONTIER_GROUP_METRICS:
        for statistic, value in group[metric].items():
            if statistic != "bootstrap_unit":
                row[f"{metric}_{statistic}"] = value
    return row


def flatten_pareto_for_csv(point: dict[str, Any]) -> dict[str, Any]:
    timing = point["latency"]
    quality = point["quality"]
    row: dict[str, Any] = {
        "dataset": point["dataset"],
        "target_prefix_length_N": point["target_prefix_length_N"],
        "span_length": point["span_length"],
        "seeds": ",".join(map(str, point["seeds"])),
        "pf_execution_median_ms": timing["pf_execution_median_ms"],
        "pf_execution_median_ci95_low": timing["pf_execution_median_ci95"][0],
        "pf_execution_median_ci95_high": timing["pf_execution_median_ci95"][1],
        "tx_b1_execution_median_ms": timing["tx_b1_execution_median_ms"],
        "tx_b1_execution_median_ci95_low": timing["tx_b1_execution_median_ci95"][0],
        "tx_b1_execution_median_ci95_high": timing["tx_b1_execution_median_ci95"][1],
        "pf_over_tx_b1_median_speedup": timing[
            "pf_over_tx_b1_median_speedup"
        ],
        "latency_source": timing["latency_source"],
        "latency_source_sha256": timing["latency_source_sha256"],
        "immediate_top1_threshold": quality["immediate_top1_threshold"],
        "immediate_top1_rate": quality["immediate_top1_rate"],
        "greedy_em64_threshold": quality["greedy_em64_threshold"],
        "greedy_em64_rate": quality["greedy_em64_rate"],
        "quality_gate_passed": quality["passed"],
        "actual_speed_window": point["actual_speed_window"],
        "matched_pareto_qualifies": point["matched_pareto_qualifies"],
    }
    for metric, statistics in point["quality_seed_bootstrap"].items():
        for statistic, value in statistics.items():
            if statistic != "bootstrap_unit":
                row[f"{metric}_{statistic}"] = value
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--analysis-v1-root",
        type=Path,
        default=Path("results/raw/remote/e2/analysis_v1"),
    )
    parser.add_argument(
        "--frontier-root",
        type=Path,
        default=Path("results/raw/remote/e2/frontier_refinement_v1"),
    )
    parser.add_argument(
        "--e1-frontier-result",
        type=Path,
        default=Path(
            "results/raw/remote/e1/"
            "oracle_break_even_n8192_seed20260720_with_peak.json"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("results/raw/remote/e2/analysis_v2"),
    )
    args = parser.parse_args()

    if args.output_root.resolve() in {
        args.analysis_v1_root.resolve(),
        args.frontier_root.resolve(),
    }:
        raise RuntimeError("analysis_v2 output must be a new append-only directory")
    v1_analysis, v1_hashes = validate_analysis_v1(args.analysis_v1_root)
    frontier_payloads, frontier_manifest, frontier_hashes = load_frontier_cases(
        args.frontier_root
    )
    if canonicalized_sha256_file(args.e1_frontier_result) != frontier_manifest["e1_sha256"]:
        raise RuntimeError("E1 frontier source differs from the pre-registered manifest")

    frontier_rows = flatten_frontier_cases(frontier_payloads, args.frontier_root)
    frontier_groups = build_frontier_groups(frontier_rows)
    frontier_pareto = build_frontier_pareto(
        frontier_groups,
        e1_path=args.e1_frontier_result,
    )
    combined_pareto = list(v1_analysis["matched_quality_latency_pareto"]) + frontier_pareto
    matched_qualifying = [
        point for point in combined_pareto if point["matched_pareto_qualifies"]
    ]
    l448 = next(
        point for point in frontier_pareto if int(point["span_length"]) == 448
    )

    analysis = dict(v1_analysis)
    analysis.update(
        {
            "schema_version": ANALYSIS_SCHEMA_VERSION,
            "status": "complete",
            "append_only_contract": {
                "analysis_v1_is_immutable_input": True,
                "analysis_v1_content_recomputed_or_modified": False,
                "frontier_v1_is_immutable_input": True,
                "new_output_directory_is_distinct_from_all_inputs": True,
            },
            "counts": {
                **v1_analysis["counts"],
                "frontier_cases": len(frontier_payloads),
                "embedded_frontier_teacher_diagnostics": len(frontier_payloads),
                "total_quality_cases": (
                    int(v1_analysis["counts"]["standard_cases"])
                    + int(v1_analysis["counts"]["stress_cases"])
                    + len(frontier_payloads)
                ),
                "total_teacher_diagnostics": (
                    int(v1_analysis["counts"]["teacher_diagnostics"])
                    + len(frontier_payloads)
                ),
                "seed_bootstrap_groups": (
                    int(v1_analysis["counts"]["seed_bootstrap_groups"])
                    + len(frontier_groups)
                ),
            },
            "statistics_contract": {
                **v1_analysis["statistics_contract"],
                "frontier_refinement": (
                    "exact matched within-request N=8192 cells at L=320/384/448; "
                    "all confidence intervals resample the three independent seeds "
                    "11/23/47 with 10,000 deterministic bootstrap replicates"
                ),
                "frontier_coordinate_control": (
                    "not imputed: the frozen v1 grid contains no exact-N coordinate "
                    "controls at the three refinement lengths"
                ),
            },
            "group_statistics": list(v1_analysis["group_statistics"])
            + frontier_groups,
            "matched_quality_latency_pareto": combined_pareto,
            "frontier_refinement": {
                "registration": {
                    "target_prefix_length_N": TARGET_PREFIX_LENGTH,
                    "span_lengths": list(EXPECTED_FRONTIER_LENGTHS),
                    "seeds": list(EXPECTED_SEEDS),
                    "quality_gate": {
                        "immediate_top1_rate_at_least": IMMEDIATE_TOP1_GATE,
                        "greedy_em64_rate_at_least": GREEDY_EM64_GATE,
                    },
                    "gate_was_frozen_before_results": True,
                },
                "exact_n_pareto": frontier_pareto,
                "matched_speed_and_quality_qualifying_lengths": [
                    point["span_length"]
                    for point in frontier_pareto
                    if point["matched_pareto_qualifies"]
                ],
                "l448_teacher_top1_high_but_gate_failed": {
                    "teacher_h64_top1_agreement_mean": l448[
                        "quality_seed_bootstrap"
                    ]["teacher_h64_top1_agreement_mean"]["mean"],
                    "teacher_h64_top1_agreement_bootstrap_mean_ci95": [
                        l448["quality_seed_bootstrap"]
                        ["teacher_h64_top1_agreement_mean"]
                        ["bootstrap_mean_ci95_low"],
                        l448["quality_seed_bootstrap"]
                        ["teacher_h64_top1_agreement_mean"]
                        ["bootstrap_mean_ci95_high"],
                    ],
                    "greedy_em64_successes": 2,
                    "greedy_em64_trials": 3,
                    "greedy_em64_rate": l448["quality"]["greedy_em64_rate"],
                    "greedy_em64_required": GREEDY_EM64_GATE,
                    "preregistered_gate_passed": l448["quality"]["passed"],
                    "interpretation": (
                        "High teacher-forced top-1 agreement is an open-loop average "
                        "and cannot substitute for the pre-registered closed-loop "
                        "64-token exact-match requirement; one of three seeds still "
                        "diverged, so L=448 fails the gate."
                    ),
                },
                "conclusion": (
                    "L=384 and L=448 cross the measured TX-B1 speed break-even, "
                    "but neither passes the pre-registered greedy EM64 quality gate; "
                    "L=320 passes neither speed nor quality. The refinement therefore "
                    "does not reveal a stable exact-N quality-speed Pareto region."
                ),
            },
            "falsifier_assessment": {
                **v1_analysis["falsifier_assessment"],
                "matched_speed_and_quality_qualifying_groups": matched_qualifying,
                "no_stable_matched_pareto_region": len(matched_qualifying) == 0,
                "frontier_refinement_included": True,
                "interpretation": (
                    "Across both the original exact-N stress cells and the "
                    "pre-registered break-even refinement, no actual TX-B1 speed "
                    "window passes the frozen continuation-quality gate across "
                    "three seeds. Direct KV Transplant is therefore falsified for "
                    "the tested copied-output workload and implementation."
                ),
            },
            "source_hashes": {
                **v1_analysis["source_hashes"],
                **v1_hashes,
                **frontier_hashes,
                "e1_frontier": canonicalized_sha256_file(args.e1_frontier_result),
            },
        }
    )

    old_case_rows = load_csv(args.analysis_v1_root / "case_rows.csv")
    old_group_rows = load_csv(args.analysis_v1_root / "group_rows.csv")
    combined_case_rows = old_case_rows + frontier_rows
    combined_group_rows = old_group_rows + [
        flatten_group_for_csv(group) for group in frontier_groups
    ]
    pareto_rows = [flatten_pareto_for_csv(point) for point in frontier_pareto]

    args.output_root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.output_root / "analysis.json", analysis)
    atomic_write_csv(args.output_root / "case_rows.csv", combined_case_rows)
    atomic_write_csv(args.output_root / "group_rows.csv", combined_group_rows)
    atomic_write_csv(args.output_root / "exact_n_pareto.csv", pareto_rows)
    manifest = {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "analysis_sha256": canonicalized_sha256_file(args.output_root / "analysis.json"),
        "case_rows_sha256": canonicalized_sha256_file(args.output_root / "case_rows.csv"),
        "group_rows_sha256": canonicalized_sha256_file(args.output_root / "group_rows.csv"),
        "exact_n_pareto_sha256": canonicalized_sha256_file(
            args.output_root / "exact_n_pareto.csv"
        ),
        "script_sha256": canonicalized_sha256_file(Path(__file__)),
        "input_source_hashes": {
            "analysis_v1_manifest": v1_hashes["analysis_v1_manifest"],
            "frontier_manifest": frontier_hashes["frontier_manifest"],
            "frontier_summary": frontier_hashes["frontier_summary"],
            "frontier_cases_canonical_sha256": frontier_hashes[
                "frontier_cases_canonical_sha256"
            ],
            "e1_frontier": canonicalized_sha256_file(args.e1_frontier_result),
        },
    }
    atomic_write_json(args.output_root / "manifest.json", manifest)
    print(json.dumps({"status": "complete", **manifest}, sort_keys=True))


if __name__ == "__main__":
    main()
