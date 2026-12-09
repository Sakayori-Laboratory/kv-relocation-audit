#!/usr/bin/env python3
"""Verify A12 means and gates from the published compact case tables.

The case table contains the H=64 per-case inputs needed for the paper's
frontier.  The frontier table retains the predeclared simultaneous max-T
bounds from the full four-horizon family.  This verifier recomputes every H=64
point estimate, checks those retained bounds against the published analysis,
and then independently reevaluates the quality, speed, and joint gates.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


PATHS = ("suffix10", "suffix30", "suffix50", "suffix70", "suffix90")
FRACTIONS = {
    "suffix10": 0.1,
    "suffix30": 0.3,
    "suffix50": 0.5,
    "suffix70": 0.7,
    "suffix90": 0.9,
}


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"empty CSV: {path}")
    return rows


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return payload


def _as_bool(value: str) -> bool:
    if value == "True":
        return True
    if value == "False":
        return False
    raise RuntimeError(f"invalid Boolean CSV value: {value!r}")


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> float:
    if np.any(numerator <= 0) or np.any(denominator <= 0):
        raise RuntimeError("latency ratios require positive values")
    return float(np.exp(np.log(numerator / denominator).mean()))


def recompute_case_means(case_rows: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    """Recompute the A12 H=64 point estimates for all five paths."""

    ordinals = [int(row["formal_ordinal"]) for row in case_rows]
    if sorted(ordinals) != list(range(len(case_rows))):
        raise RuntimeError("A12 compact case ordinals are not contiguous and unique")
    pf = np.asarray([float(row["pf_task_h64_ms"]) for row in case_rows])
    paths: dict[str, Any] = {}
    for path in PATHS:
        candidate = np.asarray(
            [float(row[f"{path}_task_h64_ms"]) for row in case_rows]
        )
        paths[path] = {
            "suffix_fraction": FRACTIONS[path],
            "mean_forwarded_tokens": float(
                np.mean([float(row[f"{path}_k"]) for row in case_rows])
            ),
            "loss_h64_pp": 100.0
            * float(np.mean([float(row[f"{path}_loss_h64"]) for row in case_rows])),
            "em64": float(
                np.mean([float(row[f"{path}_em64"]) for row in case_rows])
            ),
            "closed_loop_token_agreement": float(
                np.mean(
                    [float(row[f"{path}_token_agreement"]) for row in case_rows]
                )
            ),
            "first_divergence_c65_mean": float(
                np.mean(
                    [
                        float(row[f"{path}_first_divergence_c65"])
                        for row in case_rows
                    ]
                )
            ),
            "pf_over_candidate": _ratio(pf, candidate),
            "pf_minus_candidate_mean_ms": float((pf - candidate).mean()),
        }
    return {"formal_cases": len(case_rows), "paths": paths}


def verify(
    computed: Mapping[str, Any],
    frontier_rows: Sequence[Mapping[str, str]],
    analysis: Mapping[str, Any],
) -> tuple[list[str], dict[str, Any]]:
    """Cross-check point estimates, retained bounds, and gate decisions."""

    mismatches: list[str] = []

    def check(name: str, observed: float, expected: float) -> None:
        if not math.isclose(
            float(observed), float(expected), rel_tol=1e-10, abs_tol=1e-10
        ):
            mismatches.append(f"{name}: computed={observed!r}, published={expected!r}")

    by_path = {row["path"]: row for row in frontier_rows}
    if set(by_path) != set(PATHS) or len(frontier_rows) != len(PATHS):
        raise RuntimeError("A12 frontier table must contain exactly five paths")
    published_paths = analysis["frontier"]["paths"]
    gates: dict[str, Any] = {}
    for path in PATHS:
        observed = computed["paths"][path]
        frontier = by_path[path]
        published = published_paths[path]
        for name in (
            "suffix_fraction",
            "mean_forwarded_tokens",
            "loss_h64_pp",
            "em64",
            "closed_loop_token_agreement",
            "first_divergence_c65_mean",
            "pf_over_candidate",
        ):
            check(f"{path}.{name}", observed[name], float(frontier[name]))
        check(
            f"{path}.analysis.loss_h64_pp",
            observed["loss_h64_pp"],
            published["by_horizon"]["64"]["open_loop"]["top1_loss_pp"]["mean"],
        )
        check(
            f"{path}.analysis.em64",
            observed["em64"],
            published["by_horizon"]["64"]["greedy_em"]["mean"],
        )
        check(
            f"{path}.analysis.token_agreement",
            observed["closed_loop_token_agreement"],
            published["by_horizon"]["64"]["greedy_token_agreement"]["mean"],
        )
        check(
            f"{path}.analysis.pf_over_candidate",
            observed["pf_over_candidate"],
            published["by_horizon"]["64"]["timing"]["pf_over_candidate"][
                "geometric_mean_ratio"
            ],
        )
        sim_loss_upper = float(frontier["loss_h64_sim_upper_pp"])
        sim_latency_lower = float(frontier["pf_minus_candidate_sim_lower_ms"])
        check(
            f"{path}.loss_h64_sim_upper_pp",
            sim_loss_upper,
            published["by_horizon"]["64"]["open_loop"]["top1_loss_pp"][
                "simultaneous_upper95"
            ],
        )
        check(
            f"{path}.pf_minus_candidate_sim_lower_ms",
            sim_latency_lower,
            published["by_horizon"]["64"]["timing"][
                "pf_minus_candidate_cuda_ms"
            ]["simultaneous_lower95"],
        )
        ratio_lower = float(
            published["by_horizon"]["64"]["timing"]["pf_over_candidate"][
                "ci95"
            ][0]
        )
        quality_checks = {
            "h64_loss_point_le_1pp": observed["loss_h64_pp"] <= 1.0,
            "h64_simultaneous_upper_le_1pp": sim_loss_upper <= 1.0,
            "em64_ge_95pct": observed["em64"] >= 0.95,
        }
        speed_checks = {
            "task_difference_point_positive": observed[
                "pf_minus_candidate_mean_ms"
            ]
            > 0,
            "task_difference_simultaneous_lower_positive": sim_latency_lower > 0,
            "task_ratio_lower_gt_1": ratio_lower > 1.0,
        }
        quality_pass = all(quality_checks.values())
        speed_pass = all(speed_checks.values())
        joint_pass = quality_pass and speed_pass
        if quality_checks != published["quality_gate_checks"]:
            mismatches.append(f"{path}.quality_gate_checks differ")
        if speed_checks != published["speed_gate_checks"]:
            mismatches.append(f"{path}.speed_gate_checks differ")
        for name, observed_gate, expected_gate in (
            ("quality_pass", quality_pass, _as_bool(frontier["quality_pass"])),
            ("speed_pass", speed_pass, _as_bool(frontier["speed_pass"])),
            ("joint_pass", joint_pass, _as_bool(frontier["joint_pass"])),
        ):
            if observed_gate != expected_gate or observed_gate != published[name]:
                mismatches.append(f"{path}.{name} differs")
        gates[path] = {
            "quality_pass": quality_pass,
            "speed_pass": speed_pass,
            "joint_pass": joint_pass,
        }
    any_joint = any(result["joint_pass"] for result in gates.values())
    if any_joint != analysis["frontier"]["tested_joint_operating_point_present"]:
        mismatches.append("A12 tested-joint-operating-point verdict differs")
    return mismatches, gates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-rows", required=True, type=Path)
    parser.add_argument("--frontier-rows", required=True, type=Path)
    parser.add_argument("--analysis", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    case_rows = _load_csv(args.case_rows)
    computed = recompute_case_means(case_rows)
    mismatches, gates = verify(
        computed, _load_csv(args.frontier_rows), _load_json(args.analysis)
    )
    report = {
        "schema_version": "a12-compact-reanalysis-report-v1",
        "status": "pass" if not mismatches else "fail",
        "formal_cases": computed["formal_cases"],
        "mismatches": mismatches,
        "gates": gates,
        "tested_joint_operating_point_present": any(
            result["joint_pass"] for result in gates.values()
        ),
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
