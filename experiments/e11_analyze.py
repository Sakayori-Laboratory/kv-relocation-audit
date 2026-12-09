#!/usr/bin/env python3
"""CPU-only analyzer for the frozen E11 horizon and ceiling audit."""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import csv
import json
import math
import os
import sys
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

import e11_continuation_horizon as e11  # noqa: E402


ANALYSIS_SCHEMA_VERSION = "e11-continuation-horizon-analysis-v1.4"
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20_260_729
CONFIDENCE = 0.95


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
        raise ValueError("refusing to write empty E11 CSV")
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
        for content_seed in e11.CONTENT_SEEDS
    ]
    if any(group.size == 0 for group in groups):
        raise ValueError("every E11 content stratum must be represented")
    rng = np.random.default_rng(seed)
    blocks = [
        group[rng.integers(0, group.size, size=(resamples, group.size))]
        for group in groups
    ]
    result = np.concatenate(blocks, axis=1)
    if result.shape != (resamples, labels_array.size):
        raise AssertionError("E11 bootstrap shape differs")
    return result


def percentile_interval(values: np.ndarray) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("interval values must be finite")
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
            (bootstrap[:, active] - point[None, active])
            / standard_error[None, active]
        )
        critical = float(np.quantile(np.max(standardized, axis=1), CONFIDENCE))
    low = point - critical * standard_error
    high = point + critical * standard_error
    low[~active] = point[~active]
    high[~active] = point[~active]
    return low, high, critical


def _prefix_mean(values: Sequence[Any], horizon: int) -> float:
    prefix = values[:horizon]
    if len(prefix) != horizon:
        raise RuntimeError("E11 vector shorter than requested horizon")
    return float(sum(float(value) for value in prefix) / horizon)


def _case_matrices(
    cases: Sequence[Mapping[str, Any]],
) -> dict[str, np.ndarray]:
    case_count = len(cases)
    path_count = len(e11.PATH_IDS)
    horizon_count = len(e11.HORIZONS)
    task = np.empty((case_count, path_count, horizon_count), dtype=np.float64)
    continuation = np.empty_like(task)
    replay = np.empty((case_count, path_count), dtype=np.float64)
    aligned_kl = np.empty_like(task)
    aligned_js = np.empty_like(task)
    aligned_tv = np.empty_like(task)
    aligned_top1 = np.empty_like(task)
    greedy_em = np.empty_like(task)
    greedy_agreement = np.empty_like(task)
    boundary = np.full((case_count,), np.nan, dtype=np.float64)

    for case_index, case in enumerate(cases):
        for path_index, path_id in enumerate(e11.PATH_IDS):
            timing = case["timing"][path_id]
            replay[case_index, path_index] = float(
                timing["replay_completion_cuda_ms"]
            )
            phases = timing["phase_cuda_ms"]
            if path_id == "tx_b1":
                boundary[case_index] = float(phases["boundary_model_forward"])
            path = case["paths"][path_id]
            aligned = path["pf_trajectory_alignment"]
            greedy = path["greedy_256"]["candidate_vs_pf"]["token_agreement"]
            for horizon_index, horizon in enumerate(e11.HORIZONS):
                key = str(horizon)
                task[case_index, path_index, horizon_index] = float(
                    timing["task_completion_cuda_ms_by_horizon"][key]
                )
                continuation[case_index, path_index, horizon_index] = float(
                    timing["continuation_cuda_ms_by_horizon"][key]
                )
                aligned_kl[case_index, path_index, horizon_index] = _prefix_mean(
                    aligned["kl_pf_to_candidate_nats"], horizon
                )
                aligned_js[case_index, path_index, horizon_index] = _prefix_mean(
                    aligned["js_nats"], horizon
                )
                aligned_tv[case_index, path_index, horizon_index] = _prefix_mean(
                    aligned["total_variation"], horizon
                )
                aligned_top1[case_index, path_index, horizon_index] = _prefix_mean(
                    aligned["top1_agreement"], horizon
                )
                greedy_em[case_index, path_index, horizon_index] = float(
                    all(greedy[:horizon])
                )
                greedy_agreement[case_index, path_index, horizon_index] = _prefix_mean(
                    greedy, horizon
                )
    result = {
        "task": task,
        "continuation": continuation,
        "replay": replay,
        "aligned_kl": aligned_kl,
        "aligned_js": aligned_js,
        "aligned_tv": aligned_tv,
        "aligned_top1": aligned_top1,
        "greedy_em": greedy_em,
        "greedy_agreement": greedy_agreement,
        "tx_boundary": boundary,
    }
    if any(not np.isfinite(matrix).all() for matrix in result.values()):
        raise RuntimeError("E11 case matrices contain non-finite values")
    return result


def _e4_quality_matrices(
    cases: Sequence[Mapping[str, Any]],
) -> dict[str, np.ndarray]:
    horizons = e11.HORIZONS[:-1]
    pf_accuracy = np.empty((len(cases), len(horizons)), dtype=np.float64)
    tx_accuracy = np.empty_like(pf_accuracy)
    greedy_em = np.empty_like(pf_accuracy)
    greedy_agreement = np.empty_like(pf_accuracy)
    for case_index, case in enumerate(cases):
        binding = case["e4_case"]
        source = _load_json(PROJECT_ROOT / binding["path"])
        if canonicalized_sha256_file(PROJECT_ROOT / binding["path"]) != binding["sha256"]:
            raise RuntimeError("E11-bound E4 source hash changed")
        continuation = source["continuation"]
        greedy = continuation["pf_vs_tx_b1"]["greedy_token_agreement"]
        for horizon_index, horizon in enumerate(horizons):
            pf_accuracy[case_index, horizon_index] = _prefix_mean(
                continuation["pf"]["corpus_top1_correct"], horizon
            )
            tx_accuracy[case_index, horizon_index] = _prefix_mean(
                continuation["tx_b1"]["corpus_top1_correct"], horizon
            )
            greedy_em[case_index, horizon_index] = float(all(greedy[:horizon]))
            greedy_agreement[case_index, horizon_index] = _prefix_mean(
                greedy, horizon
            )
    return {
        "pf_accuracy": pf_accuracy,
        "tx_accuracy": tx_accuracy,
        "loss_pp": 100.0 * (pf_accuracy - tx_accuracy),
        "greedy_em": greedy_em,
        "greedy_agreement": greedy_agreement,
    }


def analyze_cases(
    cases: Sequence[Mapping[str, Any]],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    if len(cases) != 90:
        raise RuntimeError("reportable E11 analysis requires exactly 90 cases")
    ordered = sorted(cases, key=lambda row: int(row["global_index"]))
    if [int(row["global_index"]) for row in ordered] != list(range(90)):
        raise RuntimeError("E11 global indices must be exactly 0..89")
    labels = [int(row["content_seed"]) for row in ordered]
    if Counter(labels) != Counter({11: 30, 23: 30, 47: 30}):
        raise RuntimeError("E11 content strata differ")
    indices = stratified_bootstrap_indices(labels, resamples=resamples, seed=seed)
    matrices = _case_matrices(ordered)
    e4_quality = _e4_quality_matrices(ordered)
    pf_index = e11.PATH_IDS.index("pf")
    tx_index = e11.PATH_IDS.index("tx_b1")

    task = matrices["task"]
    task_mean = np.mean(task, axis=0)
    task_median = np.median(task, axis=0)
    task_boot_mean = np.mean(task[indices], axis=1)
    task_boot_median = np.median(task[indices], axis=1)
    task_p95 = np.quantile(task, 0.95, axis=0)
    task_boot_p95 = np.quantile(task[indices], 0.95, axis=1)
    raw_diff_case = task[:, pf_index, :] - task[:, tx_index, :]
    raw_diff_point = np.mean(raw_diff_case, axis=0)
    raw_diff_boot = np.mean(raw_diff_case[indices], axis=1)
    raw_diff_low, raw_diff_high, raw_diff_critical = max_t_simultaneous_intervals(
        raw_diff_point, raw_diff_boot
    )
    raw_ratio_point = task_mean[pf_index] / task_mean[tx_index]
    raw_ratio_boot = (
        task_boot_mean[:, pf_index, :] / task_boot_mean[:, tx_index, :]
    )
    log_ratio_point = np.log(raw_ratio_point)
    log_ratio_boot = np.log(raw_ratio_boot)
    log_low, log_high, log_critical = max_t_simultaneous_intervals(
        log_ratio_point, log_ratio_boot
    )

    e4_loss_point = np.mean(e4_quality["loss_pp"], axis=0)
    e4_loss_boot = np.mean(e4_quality["loss_pp"][indices], axis=1)
    loss_low, loss_high, loss_critical = max_t_simultaneous_intervals(
        e4_loss_point, e4_loss_boot
    )
    e4_greedy_em = np.mean(e4_quality["greedy_em"], axis=0)
    e4_greedy_agreement = np.mean(e4_quality["greedy_agreement"], axis=0)
    e4_greedy_em_boot = np.mean(e4_quality["greedy_em"][indices], axis=1)
    e4_greedy_agreement_boot = np.mean(
        e4_quality["greedy_agreement"][indices], axis=1
    )

    horizon_rows: list[dict[str, Any]] = []
    fallback_rows: list[dict[str, Any]] = []
    for path_index, path_id in enumerate(e11.PATH_IDS):
        ratio_point = task_mean[pf_index] / task_mean[path_index]
        ratio_boot = task_boot_mean[:, pf_index, :] / task_boot_mean[:, path_index, :]
        path_diff_case = task[:, pf_index, :] - task[:, path_index, :]
        path_diff_point = np.mean(path_diff_case, axis=0)
        path_diff_boot = np.mean(path_diff_case[indices], axis=1)
        for horizon_index, horizon in enumerate(e11.HORIZONS):
            task_mean_ci = percentile_interval(
                task_boot_mean[:, path_index, horizon_index]
            )
            task_median_ci = percentile_interval(
                task_boot_median[:, path_index, horizon_index]
            )
            task_p95_ci = percentile_interval(
                task_boot_p95[:, path_index, horizon_index]
            )
            ratio_ci = percentile_interval(ratio_boot[:, horizon_index])
            difference_ci = percentile_interval(path_diff_boot[:, horizon_index])
            quality_intervals: dict[str, tuple[float, float]] = {}
            for field in (
                "aligned_kl",
                "aligned_js",
                "aligned_tv",
                "aligned_top1",
                "greedy_em",
                "greedy_agreement",
            ):
                matrix = matrices[field][:, path_index, horizon_index]
                quality_intervals[field] = percentile_interval(
                    np.mean(matrix[indices], axis=1)
                )
            first_mismatch = 1.0 - matrices["greedy_em"][:, path_index, horizon_index]
            first_mismatch_point = float(np.mean(first_mismatch))
            first_mismatch_ci = percentile_interval(
                np.mean(first_mismatch[indices], axis=1)
            )
            row: dict[str, Any] = {
                "path_id": path_id,
                "horizon": horizon,
                "task_mean_cuda_ms": float(task_mean[path_index, horizon_index]),
                "task_mean_ci95_low": task_mean_ci[0],
                "task_mean_ci95_high": task_mean_ci[1],
                "task_median_cuda_ms": float(task_median[path_index, horizon_index]),
                "task_median_ci95_low": task_median_ci[0],
                "task_median_ci95_high": task_median_ci[1],
                "task_case_p95_cuda_ms": float(task_p95[path_index, horizon_index]),
                "task_case_p95_ci95_low": task_p95_ci[0],
                "task_case_p95_ci95_high": task_p95_ci[1],
                "task_case_p95_scope": (
                    "95th percentile across frozen workload cases; not a repeated-"
                    "kernel or production-scheduler tail claim"
                ),
                "pf_over_path_task_ratio": float(ratio_point[horizon_index]),
                "task_ratio_ci95_low": ratio_ci[0],
                "task_ratio_ci95_high": ratio_ci[1],
                "paired_pf_minus_path_task_ms": float(
                    path_diff_point[horizon_index]
                ),
                "paired_task_difference_ci95_low": difference_ci[0],
                "paired_task_difference_ci95_high": difference_ci[1],
                "aligned_mean_kl": float(
                    np.mean(matrices["aligned_kl"][:, path_index, horizon_index])
                ),
                "aligned_mean_kl_ci95_low": quality_intervals["aligned_kl"][0],
                "aligned_mean_kl_ci95_high": quality_intervals["aligned_kl"][1],
                "aligned_mean_js": float(
                    np.mean(matrices["aligned_js"][:, path_index, horizon_index])
                ),
                "aligned_mean_js_ci95_low": quality_intervals["aligned_js"][0],
                "aligned_mean_js_ci95_high": quality_intervals["aligned_js"][1],
                "aligned_mean_tv": float(
                    np.mean(matrices["aligned_tv"][:, path_index, horizon_index])
                ),
                "aligned_mean_tv_ci95_low": quality_intervals["aligned_tv"][0],
                "aligned_mean_tv_ci95_high": quality_intervals["aligned_tv"][1],
                "aligned_top1_agreement": float(
                    np.mean(matrices["aligned_top1"][:, path_index, horizon_index])
                ),
                "aligned_top1_agreement_ci95_low": quality_intervals[
                    "aligned_top1"
                ][0],
                "aligned_top1_agreement_ci95_high": quality_intervals[
                    "aligned_top1"
                ][1],
                "greedy_em_h": float(
                    np.mean(matrices["greedy_em"][:, path_index, horizon_index])
                ),
                "greedy_em_h_ci95_low": quality_intervals["greedy_em"][0],
                "greedy_em_h_ci95_high": quality_intervals["greedy_em"][1],
                "greedy_token_agreement": float(
                    np.mean(
                        matrices["greedy_agreement"][:, path_index, horizon_index]
                    )
                ),
                "greedy_token_agreement_ci95_low": quality_intervals[
                    "greedy_agreement"
                ][0],
                "greedy_token_agreement_ci95_high": quality_intervals[
                    "greedy_agreement"
                ][1],
                "first_mismatch_by_h_rate": first_mismatch_point,
                "first_mismatch_by_h_rate_ci95_low": first_mismatch_ci[0],
                "first_mismatch_by_h_rate_ci95_high": first_mismatch_ci[1],
                "candidate_for_decision": path_id == "tx_b1",
                "oracle_ceiling": path_id == "ideal_b1",
            }
            if path_id == "tx_b1":
                row.update(
                    {
                        "paired_task_difference_simultaneous_ci95_low": float(
                            raw_diff_low[horizon_index]
                        ),
                        "paired_task_difference_simultaneous_ci95_high": float(
                            raw_diff_high[horizon_index]
                        ),
                        "task_ratio_simultaneous_ci95_low": float(
                            math.exp(log_low[horizon_index])
                        ),
                        "task_ratio_simultaneous_ci95_high": float(
                            math.exp(log_high[horizon_index])
                        ),
                    }
                )
                if horizon < e11.MAX_HORIZON:
                    row.update(
                        {
                            "e4_pf_relative_accuracy_loss_pp": float(
                                e4_loss_point[horizon_index]
                            ),
                            "e4_loss_simultaneous_ci95_low": float(
                                loss_low[horizon_index]
                            ),
                            "e4_loss_simultaneous_ci95_high": float(
                                loss_high[horizon_index]
                            ),
                            "e4_greedy_em_h": float(e4_greedy_em[horizon_index]),
                            "e4_greedy_em_h_ci95_low": percentile_interval(
                                e4_greedy_em_boot[:, horizon_index]
                            )[0],
                            "e4_greedy_em_h_ci95_high": percentile_interval(
                                e4_greedy_em_boot[:, horizon_index]
                            )[1],
                            "e4_greedy_token_agreement": float(
                                e4_greedy_agreement[horizon_index]
                            ),
                            "e4_greedy_token_agreement_ci95_low": percentile_interval(
                                e4_greedy_agreement_boot[:, horizon_index]
                            )[0],
                            "e4_greedy_token_agreement_ci95_high": percentile_interval(
                                e4_greedy_agreement_boot[:, horizon_index]
                            )[1],
                        }
                    )
                    quality_pass = bool(
                        e4_loss_point[horizon_index] <= 1.0
                        and loss_high[horizon_index] <= 1.0
                        and e4_greedy_em[horizon_index] >= 0.95
                    )
                    speed_pass = bool(
                        raw_diff_point[horizon_index] > 0.0
                        and raw_diff_low[horizon_index] > 0.0
                        and math.exp(log_low[horizon_index]) > 1.0
                    )
                    row["quality_gate_pass"] = quality_pass
                    row["speed_gate_pass"] = speed_pass
                    row["joint_gate_pass"] = quality_pass and speed_pass
                else:
                    row["quality_gate_pass"] = None
                    row["speed_gate_pass"] = bool(
                        raw_diff_point[horizon_index] > 0.0
                        and raw_diff_low[horizon_index] > 0.0
                        and math.exp(log_low[horizon_index]) > 1.0
                    )
                    row["joint_gate_pass"] = None
            horizon_rows.append(row)

            fallback_case = np.maximum(
                0.0,
                1.0
                - task[:, path_index, horizon_index]
                / task[:, pf_index, horizon_index],
            )
            fallback_boot = np.mean(fallback_case[indices], axis=1)
            fallback_ci = percentile_interval(fallback_boot)
            fallback_rows.append(
                {
                    "path_id": path_id,
                    "horizon": horizon,
                    "post_task_full_pf_fallback_headroom": float(
                        max(
                            0.0,
                            1.0
                            - task_mean[path_index, horizon_index]
                            / task_mean[pf_index, horizon_index],
                        )
                    ),
                    "case_mean_fallback_headroom": float(np.mean(fallback_case)),
                    "case_mean_ci95_low": fallback_ci[0],
                    "case_mean_ci95_high": fallback_ci[1],
                    "formula": "max(0, 1 - T_path(H)/T_PF(H))",
                    "scope": "post-task full-PF fallback ceiling; excludes gate cost",
                }
            )

    ceiling_rows: list[dict[str, Any]] = []
    for horizon_index, horizon in enumerate(e11.HORIZONS):
        raw_zero = (
            matrices["tx_boundary"]
            + matrices["continuation"][:, tx_index, horizon_index]
        )
        absolute_zero = matrices["continuation"][:, pf_index, horizon_index]
        for ceiling_id, values in (
            ("raw_zero_preparation", raw_zero),
            ("absolute_zero_replay", absolute_zero),
        ):
            value_boot = np.mean(values[indices], axis=1)
            ratio_boot = task_boot_mean[:, pf_index, horizon_index] / value_boot
            value_ci = percentile_interval(value_boot)
            ratio_ci = percentile_interval(ratio_boot)
            ceiling_rows.append(
                {
                    "ceiling_id": ceiling_id,
                    "horizon": horizon,
                    "task_mean_cuda_ms_composite": float(np.mean(values)),
                    "task_mean_ci95_low": value_ci[0],
                    "task_mean_ci95_high": value_ci[1],
                    "pf_over_ceiling_ratio": float(
                        task_mean[pf_index, horizon_index] / np.mean(values)
                    ),
                    "ratio_ci95_low": ratio_ci[0],
                    "ratio_ci95_high": ratio_ci[1],
                    "measured_path": False,
                    "scope": "analytical composite from measured phases",
                }
            )

    surviving = [
        row["horizon"]
        for row in horizon_rows
        if row["path_id"] == "tx_b1" and row.get("joint_gate_pass") is True
    ]
    return {
        "bootstrap": {
            "unit": "complete case",
            "pairing": "all paths, horizons, and continuation steps",
            "stratification": "content_seed",
            "resamples": resamples,
            "seed": seed,
            "confidence": CONFIDENCE,
            "raw_task_difference_max_t_critical": raw_diff_critical,
            "raw_log_ratio_max_t_critical": log_critical,
            "e4_accuracy_loss_max_t_critical": loss_critical,
        },
        "horizon_rows": horizon_rows,
        "ceiling_rows": ceiling_rows,
        "fallback_rows": fallback_rows,
        "decision": {
            "raw_tx_joint_pass_horizons_le_64": surviving,
            "raw_tx_reopens_e4_decision": False,
            "ideal_b1_is_candidate": False,
            "verdict": "CHARACTERIZATION",
            "scope": "frozen SmolLM2 E11 cell only",
        },
    }


def _validated_manifest(
    raw_root: Path, config: Path, dataset_log: Path
) -> dict[str, Any]:
    manifest = _load_json(raw_root / "manifest.json")
    sample_manifest = e11.e4.load_verified_sample_manifest(
        PROJECT_ROOT / e11.E4_SAMPLE_MANIFEST
    )
    plan = e11.primary_case_plan(sample_manifest, bind_e4_cases=True)
    provenance = e11.provenance_hashes(config, dataset_log)
    fingerprint = e11.build_fingerprint_payload(plan, provenance)
    e11.validate_prepared_manifest(manifest, fingerprint)
    return manifest


def _load_cases(
    raw_root: Path, manifest: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    completion = _load_json(raw_root / "completion.json")
    if (
        completion.get("status") != "complete"
        or completion.get("run_fingerprint") != manifest["run_fingerprint"]
        or completion.get("complete_cases") != 90
        or completion.get("all_correctness_gates_passed") is not True
    ):
        raise RuntimeError("E11 completion contract differs")
    cases = []
    evidence = []
    for entry in manifest["plan"]:
        shard = int(entry["global_index"]) % e11.NUM_SHARDS
        path = e11.case_artifact_path(raw_root, entry, shard_index=shard)
        payload = _load_json(path)
        e11.validate_existing_case(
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
        raise RuntimeError("E11 completion evidence differs")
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
        "protocol_sha256": e11.PROTOCOL_SHA256,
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
            "input_prefill_not_improved": True,
            "ideal_b1_non_deployable": True,
            "analytical_composites_not_measured_kernels": True,
            "h256_has_no_new_corpus_accuracy_gate": True,
            "generalization_beyond_frozen_cell_allowed": False,
        },
    }
    atomic_write_json(output_root / "analysis.json", result)
    atomic_write_csv(output_root / "horizon_rows.csv", statistics["horizon_rows"])
    atomic_write_csv(output_root / "ceiling_rows.csv", statistics["ceiling_rows"])
    atomic_write_csv(output_root / "fallback_rows.csv", statistics["fallback_rows"])
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, default=e11.DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=Path("results/e11/continuation_horizon_v1_4"))
    parser.add_argument("--config", type=Path, default=Path("configs/models/smollm2-1.7b-base.yaml"))
    parser.add_argument("--dataset-log", type=Path, default=Path("results/environment/remote/e4_wikitext_dataset_manifest.json"))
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
