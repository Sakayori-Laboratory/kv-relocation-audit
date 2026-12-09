#!/usr/bin/env python3
"""Export and verify privacy-safe A11 casewise reanalysis rows.

The compact rows retain only the per-case quantities needed to reproduce the
paper's three-path contract comparison.  They deliberately omit timestamps,
machine receipts, GPU identifiers, source-code text, token hashes, and private
protocol administration.  The ``export`` command can be applied either to the
canonical run or to a fresh public run; the ``verify`` command needs only
the compact rows and the published aggregate analysis.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


SCHEMA_VERSION = "a11-public-case-rows-v1"
PATHS = ("pie_released", "pie_b1", "suffix30")
HORIZONS = (1, 4, 16, 64)
ANALYSIS_SEED = 20260722
BOOTSTRAP_RESAMPLES = 10_000


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return payload


def _median_timing(case: Mapping[str, Any], path: str, field: str) -> float:
    values = [float(row[field]) for row in case["timing"] if row.get("path") == path]
    if not values:
        raise RuntimeError(f"missing timing value {path}/{field}")
    return float(statistics.median(values))


def _trajectory_mean(
    steps: Sequence[Mapping[str, Any]], metric: str, horizon: int
) -> float:
    values = [float(step[metric]) for step in steps[:horizon]]
    if len(values) != horizon:
        raise RuntimeError("aligned trajectory is shorter than the requested horizon")
    return float(np.mean(values))


def compact_row(case: Mapping[str, Any], path: str) -> dict[str, Any]:
    """Reduce one canonical case/path payload to public reanalysis inputs."""

    candidate = case["quality"]["paths"][path]
    reference = case["quality"]["paths"]["pf"]
    steps = candidate["aligned"]["steps"]
    equal_by_step = candidate["closed_loop"]["equal_by_step"]
    if len(steps) != 64 or len(equal_by_step) != 64:
        raise RuntimeError("A11 compact export requires a 64-step trajectory")

    horizons: dict[str, Any] = {}
    for horizon in HORIZONS:
        horizons[str(horizon)] = {
            "top1_loss": 1.0
            - float(np.mean([bool(step["top1_agreement"]) for step in steps[:horizon]])),
            "kl_reference_to_candidate": _trajectory_mean(
                steps, "kl_reference_to_candidate", horizon
            ),
            "js": _trajectory_mean(steps, "js", horizon),
            "total_variation": _trajectory_mean(
                steps, "total_variation", horizon
            ),
            "greedy_em": int(candidate["closed_loop"]["em"][str(horizon)]),
            "greedy_token_agreement": float(
                np.mean([bool(value) for value in equal_by_step[:horizon]])
            ),
            "pf_task_cuda_ms": _median_timing(
                case, "pf", f"task_h{horizon}_cuda_ms"
            ),
            "candidate_task_cuda_ms": _median_timing(
                case, path, f"task_h{horizon}_cuda_ms"
            ),
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "case_ordinal": int(case["formal_ordinal"]),
        "path": path,
        "released_line": {
            "pf_em": int(reference["original_line"]["em"]),
            "pf_edit_similarity": float(
                reference["original_line"]["edit_similarity"]
            ),
            "candidate_em": int(candidate["original_line"]["em"]),
            "candidate_edit_similarity": float(
                candidate["original_line"]["edit_similarity"]
            ),
        },
        "update_timing": {
            "pf_cuda_ms": _median_timing(case, "pf", "update_cuda_ms"),
            "candidate_cuda_ms": _median_timing(case, path, "update_cuda_ms"),
        },
        "horizons": horizons,
    }


def build_compact_rows(
    stage2_cases: Sequence[Mapping[str, Any]],
    suffix30_cases: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Build the three-path compact table while checking stage identity."""

    stage2 = {int(case["formal_ordinal"]): case for case in stage2_cases}
    suffix30 = {int(case["formal_ordinal"]): case for case in suffix30_cases}
    if set(stage2) != set(suffix30) or len(stage2) != len(stage2_cases):
        raise RuntimeError("A11 Stage 2 and suffix30 case identities differ")
    rows: list[dict[str, Any]] = []
    for ordinal in sorted(stage2):
        left = stage2[ordinal]
        right = suffix30[ordinal]
        if int(left["dataset_index"]) != int(right["dataset_index"]):
            raise RuntimeError("A11 Stage 2 and suffix30 dataset identities differ")
        rows.extend(compact_row(left, path) for path in PATHS[:2])
        rows.append(compact_row(right, "suffix30"))
    return rows


def write_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")))
            handle.write("\n")


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        payload = json.loads(line)
        if not isinstance(payload, dict) or payload.get("schema_version") != SCHEMA_VERSION:
            raise RuntimeError(f"invalid compact row at line {line_number}")
        rows.append(payload)
    grouped: dict[int, set[str]] = defaultdict(set)
    for row in rows:
        grouped[int(row["case_ordinal"])].add(str(row["path"]))
    if not grouped or any(paths != set(PATHS) for paths in grouped.values()):
        raise RuntimeError("every compact A11 case must contain exactly three paths")
    if len(rows) != len(grouped) * len(PATHS):
        raise RuntimeError("compact A11 rows contain duplicate case/path pairs")
    return rows


def _bootstrap_indices(n: int) -> np.ndarray:
    rng = np.random.default_rng(ANALYSIS_SEED)
    return rng.integers(0, n, size=(BOOTSTRAP_RESAMPLES, n), endpoint=False)


def _percentile_interval(samples: np.ndarray) -> list[float]:
    return [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))]


def _ratio_summary(
    numerator: np.ndarray, denominator: np.ndarray, indices: np.ndarray
) -> dict[str, Any]:
    logs = np.log(numerator / denominator)
    boots = np.exp(logs[indices].mean(axis=1))
    return {
        "geometric_mean_ratio": float(np.exp(logs.mean())),
        "ci95": _percentile_interval(boots),
    }


def _simultaneous_bounds(
    arrays: Mapping[str, np.ndarray], indices: np.ndarray, side: str
) -> dict[str, float]:
    points = {name: float(values.mean()) for name, values in arrays.items()}
    boots = {name: values[indices].mean(axis=1) for name, values in arrays.items()}
    ses = {name: float(np.std(values, ddof=1)) for name, values in boots.items()}
    standardized = []
    for name in arrays:
        if ses[name] == 0:
            standardized.append(np.zeros(indices.shape[0], dtype=np.float64))
        elif side == "upper":
            standardized.append((boots[name] - points[name]) / ses[name])
        else:
            standardized.append((points[name] - boots[name]) / ses[name])
    critical = float(np.quantile(np.max(np.stack(standardized, axis=1), axis=1), 0.95))
    sign = 1.0 if side == "upper" else -1.0
    return {name: points[name] + sign * critical * ses[name] for name in arrays}


def reanalyze(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Recompute A11 headline means, simultaneous bounds, and gates."""

    by_path = {
        path: sorted(
            (row for row in rows if row["path"] == path),
            key=lambda row: int(row["case_ordinal"]),
        )
        for path in PATHS
    }
    n = len(by_path[PATHS[0]])
    if n == 0 or any(len(values) != n for values in by_path.values()):
        raise RuntimeError("A11 compact path counts differ")
    indices = _bootstrap_indices(n)
    losses: dict[str, np.ndarray] = {}
    differences: dict[str, np.ndarray] = {}
    for path in PATHS:
        for horizon in HORIZONS:
            key = f"{path}_h{horizon}"
            losses[key] = np.asarray(
                [float(row["horizons"][str(horizon)]["top1_loss"]) for row in by_path[path]]
            )
            differences[key] = np.asarray(
                [
                    float(row["horizons"][str(horizon)]["pf_task_cuda_ms"])
                    - float(row["horizons"][str(horizon)]["candidate_task_cuda_ms"])
                    for row in by_path[path]
                ]
            )
    loss_upper = _simultaneous_bounds(losses, indices, "upper")
    latency_lower = _simultaneous_bounds(differences, indices, "lower")

    path_results: dict[str, Any] = {}
    for path in PATHS:
        path_rows = by_path[path]
        horizons: dict[str, Any] = {}
        for horizon in HORIZONS:
            key = f"{path}_h{horizon}"
            items = [row["horizons"][str(horizon)] for row in path_rows]
            pf = np.asarray([float(item["pf_task_cuda_ms"]) for item in items])
            candidate = np.asarray(
                [float(item["candidate_task_cuda_ms"]) for item in items]
            )
            horizons[str(horizon)] = {
                "top1_loss_pp": 100.0 * float(losses[key].mean()),
                "top1_loss_simultaneous_upper95_pp": 100.0 * float(loss_upper[key]),
                "kl_reference_to_candidate": float(
                    np.mean([float(item["kl_reference_to_candidate"]) for item in items])
                ),
                "js": float(np.mean([float(item["js"]) for item in items])),
                "total_variation": float(
                    np.mean([float(item["total_variation"]) for item in items])
                ),
                "greedy_em": float(np.mean([float(item["greedy_em"]) for item in items])),
                "greedy_token_agreement": float(
                    np.mean([float(item["greedy_token_agreement"]) for item in items])
                ),
                "pf_task_cuda_ms": float(pf.mean()),
                "candidate_task_cuda_ms": float(candidate.mean()),
                "pf_minus_candidate_cuda_ms": float((pf - candidate).mean()),
                "pf_minus_candidate_simultaneous_lower95_ms": float(
                    latency_lower[key]
                ),
                "pf_over_candidate": _ratio_summary(pf, candidate, indices),
            }
        h64 = horizons["64"]
        quality_checks = {
            "h64_loss_point_le_1pp": h64["top1_loss_pp"] <= 1.0,
            "h64_simultaneous_upper_le_1pp": h64[
                "top1_loss_simultaneous_upper95_pp"
            ]
            <= 1.0,
            "em64_ge_95pct": h64["greedy_em"] >= 0.95,
        }
        speed_checks = {
            "task_difference_point_positive": h64["pf_minus_candidate_cuda_ms"] > 0,
            "task_difference_simultaneous_lower_positive": h64[
                "pf_minus_candidate_simultaneous_lower95_ms"
            ]
            > 0,
            "task_ratio_lower_gt_1": h64["pf_over_candidate"]["ci95"][0] > 1.0,
        }
        pf_update = np.asarray(
            [float(row["update_timing"]["pf_cuda_ms"]) for row in path_rows]
        )
        candidate_update = np.asarray(
            [float(row["update_timing"]["candidate_cuda_ms"]) for row in path_rows]
        )
        path_results[path] = {
            "by_horizon": horizons,
            "pf_over_candidate_update": _ratio_summary(
                pf_update, candidate_update, indices
            ),
            "quality_gate_checks": quality_checks,
            "speed_gate_checks": speed_checks,
            "quality_pass": all(quality_checks.values()),
            "speed_pass": all(speed_checks.values()),
            "joint_pass": all(quality_checks.values()) and all(speed_checks.values()),
        }

    released_rows = by_path["pie_released"]
    pf_em = np.asarray([float(row["released_line"]["pf_em"]) for row in released_rows])
    candidate_em = np.asarray(
        [float(row["released_line"]["candidate_em"]) for row in released_rows]
    )
    pf_es = np.asarray(
        [float(row["released_line"]["pf_edit_similarity"]) for row in released_rows]
    )
    candidate_es = np.asarray(
        [float(row["released_line"]["candidate_edit_similarity"]) for row in released_rows]
    )
    em_diff = 100.0 * (pf_em - candidate_em)
    es_diff = pf_es - candidate_es
    em_upper = float(np.quantile(em_diff[indices].mean(axis=1), 0.975))
    es_upper = float(np.quantile(es_diff[indices].mean(axis=1), 0.975))
    update_ratio = path_results["pie_released"]["pf_over_candidate_update"]
    update_reduction = 1.0 - 1.0 / update_ratio["geometric_mean_ratio"]
    released_checks = {
        "em_point_le_1pp": float(em_diff.mean()) <= 1.0,
        "em_adjusted_upper_le_2pp": em_upper <= 2.0,
        "es_point_le_1": float(es_diff.mean()) <= 1.0,
        "es_adjusted_upper_le_2": es_upper <= 2.0,
        "update_ratio_lower_gt_1": update_ratio["ci95"][0] > 1.0,
        "update_reduction_ge_50pct": update_reduction >= 0.5,
    }
    return {
        "formal_cases": n,
        "released_contract": {
            "pf_em_percent": 100.0 * float(pf_em.mean()),
            "pie_em_percent": 100.0 * float(candidate_em.mean()),
            "pf_minus_pie_em_pp": float(em_diff.mean()),
            "pf_minus_pie_em_adjusted_upper95_pp": em_upper,
            "pf_es": float(pf_es.mean()),
            "pie_es": float(candidate_es.mean()),
            "pf_minus_pie_es": float(es_diff.mean()),
            "pf_minus_pie_es_adjusted_upper95": es_upper,
            "pf_over_pie_update": update_ratio,
            "gate_checks": released_checks,
            "pass": all(released_checks.values()),
        },
        "paths": path_results,
        "positive_operating_point_present": any(
            path_results[path]["joint_pass"] for path in ("pie_b1", "suffix30")
        ),
    }


def _close(observed: float, expected: float, *, tolerance: float = 1e-10) -> bool:
    return math.isclose(observed, expected, rel_tol=tolerance, abs_tol=tolerance)


def verify(computed: Mapping[str, Any], analysis: Mapping[str, Any]) -> list[str]:
    """Return human-readable mismatches against the published A11 analysis."""

    mismatches: list[str] = []

    def check(name: str, observed: float, expected: float) -> None:
        if not _close(float(observed), float(expected)):
            mismatches.append(f"{name}: computed={observed!r}, published={expected!r}")

    if int(analysis["formal_cases"]) != int(computed["formal_cases"]):
        mismatches.append("formal case count differs")
    published_released = analysis["stage2"]["released_contract"]
    compact_released = computed["released_contract"]
    for name in (
        "pf_em_percent",
        "pie_em_percent",
        "pf_minus_pie_em_adjusted_upper95_pp",
        "pf_es",
        "pie_es",
        "pf_minus_pie_es_adjusted_upper95",
    ):
        check(f"released_contract.{name}", compact_released[name], published_released[name])
    check(
        "released_contract.pf_minus_pie_em_pp",
        compact_released["pf_minus_pie_em_pp"],
        published_released["pf_minus_pie_em_pp"]["mean"],
    )
    check(
        "released_contract.pf_minus_pie_es",
        compact_released["pf_minus_pie_es"],
        published_released["pf_minus_pie_es"]["mean"],
    )
    for name in ("geometric_mean_ratio",):
        check(
            f"released_contract.pf_over_pie_update.{name}",
            compact_released["pf_over_pie_update"][name],
            published_released["pf_over_pie_update"][name],
        )
    for index in range(2):
        check(
            f"released_contract.pf_over_pie_update.ci95[{index}]",
            compact_released["pf_over_pie_update"]["ci95"][index],
            published_released["pf_over_pie_update"]["ci95"][index],
        )
    if compact_released["gate_checks"] != published_released["gate_checks"]:
        mismatches.append("released-contract gate checks differ")
    if compact_released["pass"] != published_released["pass"]:
        mismatches.append("released-contract verdict differs")

    published_paths = analysis["final"]["paths"]
    for path in PATHS:
        observed_path = computed["paths"][path]
        published_path = published_paths[path]
        for horizon in HORIZONS:
            observed = observed_path["by_horizon"][str(horizon)]
            published = published_path["by_horizon"][str(horizon)]
            comparisons = {
                "top1_loss_pp": published["open_loop"]["top1_loss_pp"]["mean"],
                "top1_loss_simultaneous_upper95_pp": published["open_loop"][
                    "top1_loss_pp"
                ]["simultaneous_upper95"],
                "kl_reference_to_candidate": published["open_loop"][
                    "kl_reference_to_candidate"
                ]["mean"],
                "js": published["open_loop"]["js"]["mean"],
                "total_variation": published["open_loop"]["total_variation"]["mean"],
                "greedy_em": published["greedy_em"]["mean"],
                "greedy_token_agreement": published["greedy_token_agreement"]["mean"],
                "pf_task_cuda_ms": published["timing"]["pf_cuda_ms"]["mean"],
                "candidate_task_cuda_ms": published["timing"]["candidate_cuda_ms"][
                    "mean"
                ],
                "pf_minus_candidate_cuda_ms": published["timing"][
                    "pf_minus_candidate_cuda_ms"
                ]["mean"],
                "pf_minus_candidate_simultaneous_lower95_ms": published["timing"][
                    "pf_minus_candidate_cuda_ms"
                ]["simultaneous_lower95"],
            }
            for name, expected in comparisons.items():
                check(f"{path}.h{horizon}.{name}", observed[name], expected)
            check(
                f"{path}.h{horizon}.pf_over_candidate",
                observed["pf_over_candidate"]["geometric_mean_ratio"],
                published["timing"]["pf_over_candidate"]["geometric_mean_ratio"],
            )
        for name in ("quality_gate_checks", "speed_gate_checks"):
            if observed_path[name] != published_path[name]:
                mismatches.append(f"{path}.{name} differs")
        for name in ("quality_pass", "speed_pass", "joint_pass"):
            if observed_path[name] != published_path[name]:
                mismatches.append(f"{path}.{name} differs")
    if computed["positive_operating_point_present"] != analysis["final"][
        "positive_operating_point_present"
    ]:
        mismatches.append("final positive-operating-point verdict differs")
    return mismatches


def _case_files(directory: Path) -> list[dict[str, Any]]:
    paths = sorted(directory.glob("case-*.json"))
    if not paths:
        raise RuntimeError(f"no case JSON files found in {directory}")
    return [load_json(path) for path in paths]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    export = subparsers.add_parser("export", help="create privacy-safe case rows")
    export.add_argument("--stage2-cases", required=True, type=Path)
    export.add_argument("--suffix30-cases", required=True, type=Path)
    export.add_argument("--output", required=True, type=Path)
    verify_parser = subparsers.add_parser("verify", help="recompute published results")
    verify_parser.add_argument("--rows", required=True, type=Path)
    verify_parser.add_argument("--analysis", required=True, type=Path)
    verify_parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "export":
        rows = build_compact_rows(
            _case_files(args.stage2_cases), _case_files(args.suffix30_cases)
        )
        write_rows(args.output, rows)
        print(json.dumps({"status": "pass", "rows": len(rows)}, sort_keys=True))
        return
    rows = load_rows(args.rows)
    computed = reanalyze(rows)
    mismatches = verify(computed, load_json(args.analysis))
    report = {
        "schema_version": "a11-compact-reanalysis-report-v1",
        "status": "pass" if not mismatches else "fail",
        "formal_cases": computed["formal_cases"],
        "rows": len(rows),
        "mismatches": mismatches,
        "released_contract_pass": computed["released_contract"]["pass"],
        "positive_operating_point_present": computed[
            "positive_operating_point_present"
        ],
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
