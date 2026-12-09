#!/usr/bin/env python3
"""CPU-only paired quality--speed analyzer for frozen E8 artifacts."""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import csv
import json
import os
import sys
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

import e8_reachable_tail_replay as e8  # noqa: E402


ANALYSIS_SCHEMA_VERSION = "e8-reachable-tail-analysis-v1"
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20_260_728
CONFIDENCE = 0.95
PF_PATH = e8.PATH_IDS[-1]


def _resolve(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return value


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
        raise ValueError("refusing to write an empty E8 CSV")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def stratified_bootstrap_indices(
    labels: Sequence[int],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> np.ndarray:
    labels_array = np.asarray(labels, dtype=np.int64)
    if labels_array.ndim != 1 or labels_array.size == 0:
        raise ValueError("bootstrap labels must be a nonempty vector")
    if isinstance(resamples, bool) or resamples <= 0:
        raise ValueError("bootstrap resamples must be positive")
    groups = [
        np.flatnonzero(labels_array == content_seed)
        for content_seed in e8.CONTENT_SEEDS
    ]
    if any(group.size == 0 for group in groups):
        raise ValueError("every E8 content-seed stratum must be represented")
    rng = np.random.default_rng(seed)
    blocks = [
        group[rng.integers(0, group.size, size=(resamples, group.size))]
        for group in groups
    ]
    result = np.concatenate(blocks, axis=1)
    if result.shape != (resamples, labels_array.size):
        raise AssertionError("stratified bootstrap shape differs")
    return result


def percentile_interval(values: np.ndarray) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("interval values must be a finite nonempty vector")
    alpha = (1.0 - CONFIDENCE) / 2.0
    low, high = np.quantile(values, [alpha, 1.0 - alpha])
    return float(low), float(high)


def max_t_simultaneous_intervals(
    point: np.ndarray, bootstrap: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    point = np.asarray(point, dtype=np.float64)
    bootstrap = np.asarray(bootstrap, dtype=np.float64)
    if bootstrap.ndim != 2 or bootstrap.shape[1] != point.size:
        raise ValueError("max-T input shape differs")
    if not np.isfinite(point).all() or not np.isfinite(bootstrap).all():
        raise ValueError("max-T inputs must be finite")
    standard_error = np.std(bootstrap, axis=0, ddof=1)
    active = standard_error > 0
    critical = 0.0
    if active.any():
        standardized = np.abs(
            (bootstrap[:, active] - point[None, active]) / standard_error[None, active]
        )
        critical = float(np.quantile(np.max(standardized, axis=1), CONFIDENCE))
    low = point - critical * standard_error
    high = point + critical * standard_error
    low[~active] = point[~active]
    high[~active] = point[~active]
    return low, high, critical


def _matrix(cases: Sequence[Mapping[str, Any]], field: str) -> np.ndarray:
    rows = []
    for case in cases:
        row = []
        for path_id in e8.PATH_IDS:
            if field == "accuracy":
                correct = case["paths"][path_id]["continuation"]["candidate"][
                    "corpus_top1_correct"
                ]
                row.append(sum(correct) / e8.B_TOKENS)
            elif field == "task_ms":
                row.append(case["timing"][path_id]["task_completion_cuda_ms"])
            elif field == "replay_ms":
                row.append(case["timing"][path_id]["replay_completion_cuda_ms"])
            elif field == "peak_allocated":
                row.append(case["timing"][path_id]["peak_incremental_allocated_bytes"])
            else:  # pragma: no cover - internal assertion
                raise AssertionError(field)
        rows.append(row)
    result = np.asarray(rows, dtype=np.float64)
    if result.shape != (len(cases), len(e8.PATH_IDS)) or not np.isfinite(result).all():
        raise RuntimeError(f"invalid E8 {field} matrix")
    return result


def pareto_flags(accuracy_loss_pp: np.ndarray, task_ms: np.ndarray) -> list[bool]:
    """Return nondominance under lower quality loss and lower task time."""

    quality = np.asarray(accuracy_loss_pp, dtype=np.float64)
    speed = np.asarray(task_ms, dtype=np.float64)
    if quality.shape != speed.shape or quality.ndim != 1:
        raise ValueError("Pareto inputs must be aligned vectors")
    result = []
    for index in range(quality.size):
        dominated = any(
            other != index
            and quality[other] <= quality[index]
            and speed[other] <= speed[index]
            and (quality[other] < quality[index] or speed[other] < speed[index])
            for other in range(quality.size)
        )
        result.append(not dominated)
    return result


def analyze_cases(
    cases: Sequence[Mapping[str, Any]],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Compute the frozen paired bootstrap, Pareto curve, and decision."""

    if len(cases) != 90:
        raise RuntimeError("reportable E8 analysis requires exactly 90 cases")
    ordered = sorted(cases, key=lambda row: int(row["global_index"]))
    if [int(row["global_index"]) for row in ordered] != list(range(90)):
        raise RuntimeError("E8 global indices must be exactly 0..89")
    labels = [int(row["content_seed"]) for row in ordered]
    if Counter(labels) != Counter({11: 30, 23: 30, 47: 30}):
        raise RuntimeError("E8 content-seed strata differ")

    accuracy = _matrix(ordered, "accuracy")
    task = _matrix(ordered, "task_ms")
    replay = _matrix(ordered, "replay_ms")
    peak = _matrix(ordered, "peak_allocated")
    pf_index = len(e8.PATH_IDS) - 1
    loss_case = 100.0 * (accuracy[:, [pf_index]] - accuracy)
    task_diff_case = task[:, [pf_index]] - task
    indices = stratified_bootstrap_indices(labels, resamples=resamples, seed=seed)

    accuracy_point = np.mean(accuracy, axis=0)
    loss_point = np.mean(loss_case, axis=0)
    task_mean_point = np.mean(task, axis=0)
    task_median_point = np.median(task, axis=0)
    replay_median_point = np.median(replay, axis=0)
    diff_point = np.mean(task_diff_case, axis=0)
    peak_point = np.max(peak, axis=0)

    accuracy_boot = np.mean(accuracy[indices], axis=1)
    loss_boot = np.mean(loss_case[indices], axis=1)
    task_mean_boot = np.mean(task[indices], axis=1)
    task_median_boot = np.median(task[indices], axis=1)
    replay_median_boot = np.median(replay[indices], axis=1)
    diff_boot = np.mean(task_diff_case[indices], axis=1)
    ratio_boot = task_mean_boot[:, [pf_index]] / task_mean_boot
    ratio_point = task_mean_point[pf_index] / task_mean_point

    loss_sim_low, loss_sim_high, loss_critical = max_t_simultaneous_intervals(
        loss_point, loss_boot
    )
    diff_sim_low, diff_sim_high, diff_critical = max_t_simultaneous_intervals(
        diff_point, diff_boot
    )

    greedy_cases = [row for row in ordered if bool(row["run_greedy_64"])]
    if len(greedy_cases) != 30 or Counter(
        int(row["content_seed"]) for row in greedy_cases
    ) != Counter({11: 10, 23: 10, 47: 10}):
        raise RuntimeError("E8 greedy subset differs from the frozen strata")
    greedy_em = np.asarray(
        [
            np.mean(
                [
                    bool(
                        case["paths"][path_id]["greedy_64"]["candidate_vs_gold"][
                            "exact_match"
                        ]
                    )
                    for case in greedy_cases
                ]
            )
            for path_id in e8.PATH_IDS
        ],
        dtype=np.float64,
    )
    greedy_agreement = np.asarray(
        [
            np.mean(
                [
                    float(
                        case["paths"][path_id]["greedy_64"]["candidate_vs_gold"][
                            "token_agreement_rate"
                        ]
                    )
                    for case in greedy_cases
                ]
            )
            for path_id in e8.PATH_IDS
        ],
        dtype=np.float64,
    )

    pareto = pareto_flags(loss_point, task_mean_point)
    rows = []
    for index, (path_id, k) in enumerate(zip(e8.PATH_IDS, e8.K_VALUES, strict=True)):
        accuracy_ci = percentile_interval(accuracy_boot[:, index])
        loss_ci = percentile_interval(loss_boot[:, index])
        task_median_ci = percentile_interval(task_median_boot[:, index])
        replay_median_ci = percentile_interval(replay_median_boot[:, index])
        ratio_ci = percentile_interval(ratio_boot[:, index])
        diff_ci = percentile_interval(diff_boot[:, index])
        quality_gate = bool(
            k < e8.L_TOKENS
            and loss_point[index] <= 1.0
            and loss_sim_high[index] <= 1.0
            and greedy_em[index] >= 0.95
        )
        speed_gate = bool(
            k < e8.L_TOKENS
            and diff_point[index] > 0.0
            and diff_sim_low[index] > 0.0
            and ratio_ci[0] > 1.0
        )
        rows.append(
            {
                "path_id": path_id,
                "k": k,
                "mapped_tokens": e8.L_TOKENS - k,
                "accuracy": float(accuracy_point[index]),
                "accuracy_ci95_low": accuracy_ci[0],
                "accuracy_ci95_high": accuracy_ci[1],
                "pf_relative_accuracy_loss_pp": float(loss_point[index]),
                "loss_pointwise_ci95_low": loss_ci[0],
                "loss_pointwise_ci95_high": loss_ci[1],
                "loss_simultaneous_ci95_low": float(loss_sim_low[index]),
                "loss_simultaneous_ci95_high": float(loss_sim_high[index]),
                "greedy_pf_relative_em64": float(greedy_em[index]),
                "greedy_pf_relative_token_agreement": float(greedy_agreement[index]),
                "task_mean_cuda_ms": float(task_mean_point[index]),
                "task_median_cuda_ms": float(task_median_point[index]),
                "task_median_ci95_low": task_median_ci[0],
                "task_median_ci95_high": task_median_ci[1],
                "replay_median_cuda_ms": float(replay_median_point[index]),
                "replay_median_ci95_low": replay_median_ci[0],
                "replay_median_ci95_high": replay_median_ci[1],
                "paired_pf_minus_candidate_task_ms": float(diff_point[index]),
                "paired_task_difference_pointwise_ci95_low": diff_ci[0],
                "paired_task_difference_pointwise_ci95_high": diff_ci[1],
                "paired_task_difference_simultaneous_ci95_low": float(
                    diff_sim_low[index]
                ),
                "paired_task_difference_simultaneous_ci95_high": float(
                    diff_sim_high[index]
                ),
                "pf_over_candidate_task_ratio": float(ratio_point[index]),
                "task_ratio_ci95_low": ratio_ci[0],
                "task_ratio_ci95_high": ratio_ci[1],
                "peak_incremental_allocated_bytes_max": int(peak_point[index]),
                "pareto_nondominated": bool(pareto[index]),
                "quality_gate_pass": quality_gate,
                "speed_gate_pass": speed_gate,
                "joint_gate_pass": bool(quality_gate and speed_gate),
            }
        )

    surviving = [row["path_id"] for row in rows if row["joint_gate_pass"]]
    return {
        "bootstrap": {
            "unit": "case",
            "pairing": "all paths within case",
            "stratification": "content_seed",
            "resamples": resamples,
            "seed": seed,
            "confidence": CONFIDENCE,
            "loss_max_t_critical": loss_critical,
            "task_difference_max_t_critical": diff_critical,
        },
        "path_statistics": rows,
        "pareto_path_ids": [
            row["path_id"] for row in rows if row["pareto_nondominated"]
        ],
        "decision": {
            "reachable_quality_speed_interval_present": bool(surviving),
            "surviving_non_pf_paths": surviving,
            "verdict": "GO" if surviving else "NO-GO",
            "scope": "frozen SmolLM2 E8 primary cell only",
        },
    }


def _validated_manifest(
    raw_root: Path, config: Path, dataset_log: Path
) -> dict[str, Any]:
    manifest = _load_json(raw_root / "manifest.json")
    sample_manifest = e8.e4.load_verified_sample_manifest(
        PROJECT_ROOT / e8.E4_SAMPLE_MANIFEST
    )
    plan = e8.primary_case_plan(sample_manifest, bind_e4_cases=True)
    provenance = e8.provenance_hashes(config, dataset_log)
    fingerprint = e8.build_fingerprint_payload(plan, provenance)
    e8.validate_prepared_manifest(manifest, fingerprint)
    return manifest


def _load_cases(
    raw_root: Path, manifest: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    completion = _load_json(raw_root / "completion.json")
    if (
        completion.get("status") != "complete"
        or completion.get("run_fingerprint") != manifest["run_fingerprint"]
        or completion.get("complete_cases") != 90
        or completion.get("greedy_cases") != 30
        or completion.get("all_k1_exact_frozen_e4_tx_b1") is not True
        or completion.get("all_k512_logits_and_cache_exact_pf") is not True
    ):
        raise RuntimeError("E8 completion contract differs")
    cases = []
    evidence = []
    for entry in manifest["plan"]:
        shard = int(entry["global_index"]) % e8.NUM_SHARDS
        path = e8.case_artifact_path(raw_root, entry, shard_index=shard)
        payload = _load_json(path)
        e8.validate_existing_case(
            payload,
            entry,
            run_fingerprint=str(manifest["run_fingerprint"]),
            shard_index=shard,
        )
        cases.append(payload)
        evidence.append(
            {
                "case_id": str(entry["case_id"]),
                "path": str(path.relative_to(PROJECT_ROOT)),
                "sha256": canonicalized_sha256_file(path),
            }
        )
    if evidence != completion.get("case_evidence"):
        raise RuntimeError("E8 completion evidence differs from raw cases")
    return cases, evidence


def analyze(
    *, raw_root: Path, output_root: Path, config: Path, dataset_log: Path
) -> dict[str, Any]:
    manifest = _validated_manifest(raw_root, config, dataset_log)
    cases, evidence = _load_cases(raw_root, manifest)
    statistics = analyze_cases(cases)
    result = {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "status": "complete",
        "protocol_sha256": e8.PROTOCOL_SHA256,
        "run_fingerprint": manifest["run_fingerprint"],
        "sources": {
            "manifest": {
                "path": str((raw_root / "manifest.json").relative_to(PROJECT_ROOT)),
                "sha256": canonicalized_sha256_file(raw_root / "manifest.json"),
            },
            "completion": {
                "path": str((raw_root / "completion.json").relative_to(PROJECT_ROOT)),
                "sha256": canonicalized_sha256_file(raw_root / "completion.json"),
            },
            "cases": evidence,
        },
        "results": statistics,
        "claim_scope": {
            "oracle_address": True,
            "reachable_suffix_forward": True,
            "input_prefill_not_improved": True,
            "oracle_state_fraction_not_recomputation_cost": True,
            "generalization_beyond_frozen_cell_allowed": False,
        },
    }
    atomic_write_json(output_root / "analysis.json", result)
    atomic_write_csv(output_root / "path_rows.csv", statistics["path_statistics"])
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, default=e8.DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--output-root", type=Path, default=Path("results/e8/reachable_tail_v1")
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/models/smollm2-1.7b-base.yaml")
    )
    parser.add_argument(
        "--dataset-log",
        type=Path,
        default=Path("results/environment/remote/e4_wikitext_dataset_manifest.json"),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    for field in ("raw_root", "output_root", "config", "dataset_log"):
        setattr(args, field, _resolve(getattr(args, field)))
    result = analyze(
        raw_root=args.raw_root,
        output_root=args.output_root,
        config=args.config,
        dataset_log=args.dataset_log,
    )
    print(
        json.dumps(
            {
                "action": "analyzed",
                "analysis": str(args.output_root / "analysis.json"),
                "verdict": result["results"]["decision"]["verdict"],
            }
        )
    )


if __name__ == "__main__":
    main()
