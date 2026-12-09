#!/usr/bin/env python3
"""CPU-only analyzer for the frozen E6 factorial oracle interaction audit."""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import csv
import json
import math
import os
import sys
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

import e6_factorial_anatomy as e6  # noqa: E402


ANALYSIS_SCHEMA_VERSION = "e6-factorial-anatomy-analysis-v1"
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20_260_726
CONFIDENCE = 0.95
DENOMINATOR_FLOOR = 1e-12

RAW_PATH = e6.RAW_PATH
GOLD_PATH = e6.GOLD_PATH
TINY_PATH = e6.TINY_PATH
PATH_IDS = e6.PATH_IDS
PATH_INDEX = {path: index for index, path in enumerate(PATH_IDS)}
ORACLE_PATHS = tuple(path for path in PATH_IDS if path != RAW_PATH)

TAIL05_MID_BOTH = "tokens_tail05__layers_mid08_11__component_both"
TAIL15_MID_VALUE = "tokens_tail15__layers_mid08_11__component_value"
TAIL05_ALL_VALUE = "tokens_tail05__layers_all__component_value"
ALL_MID_VALUE = "tokens_all__layers_mid08_11__component_value"
TAIL05_ALL_BOTH = "tokens_tail05__layers_all__component_both"
ALL_MID_BOTH = "tokens_all__layers_mid08_11__component_both"
ALL_ALL_VALUE = "tokens_all__layers_all__component_value"


def sha256_file(path: Path) -> str:
    return canonicalized_sha256_file(path)


def canonical_sha256(value: Any) -> str:
    return e6.canonical_sha256(value)


def _resolve_project_path(path: Path) -> Path:
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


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
        raise ValueError("refusing to write an empty E6 CSV")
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
    seed_labels: Sequence[int],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> np.ndarray:
    labels = np.asarray(seed_labels, dtype=np.int64)
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("seed labels must be a nonempty vector")
    groups = [np.flatnonzero(labels == content_seed) for content_seed in e6.CONTENT_SEEDS]
    if any(group.size == 0 for group in groups):
        raise ValueError("every frozen content-seed stratum must be represented")
    rng = np.random.default_rng(seed)
    blocks = [
        group[rng.integers(0, group.size, size=(resamples, group.size))]
        for group in groups
    ]
    result = np.concatenate(blocks, axis=1)
    if result.shape != (resamples, labels.size):
        raise AssertionError("stratified bootstrap shape differs")
    return result


def percentile_interval(values: np.ndarray) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("percentile input must be a finite vector")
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
    if active.any():
        standardized = np.abs(
            (bootstrap[:, active] - point[None, active]) / standard_error[None, active]
        )
        critical = float(np.quantile(np.max(standardized, axis=1), CONFIDENCE))
    else:
        critical = 0.0
    low = point - critical * standard_error
    high = point + critical * standard_error
    low[~active] = point[~active]
    high[~active] = point[~active]
    return low, high, critical


def centered_bootstrap_p_value(point: float, bootstrap: np.ndarray) -> float:
    values = np.asarray(bootstrap, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all() or not math.isfinite(point):
        raise ValueError("centered-bootstrap inputs must be finite")
    count = int(np.count_nonzero(np.abs(values - point) >= abs(point)))
    return float((1 + count) / (values.size + 1))


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    values = np.asarray(p_values, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or np.any((values < 0) | (values > 1)):
        raise ValueError("Holm p-values must be a nonempty [0,1] vector")
    order = np.argsort(values, kind="stable")
    adjusted_sorted = np.empty(values.size, dtype=np.float64)
    running = 0.0
    for rank, index in enumerate(order):
        candidate = min(1.0, float((values.size - rank) * values[index]))
        running = max(running, candidate)
        adjusted_sorted[rank] = running
    adjusted = np.empty(values.size, dtype=np.float64)
    for rank, index in enumerate(order):
        adjusted[index] = adjusted_sorted[rank]
    return [float(value) for value in adjusted]


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return value


def _validate_manifest(
    raw_root: Path, config: Path, dataset_log: Path
) -> dict[str, Any]:
    manifest_path = raw_root / "manifest.json"
    manifest = _load_json(manifest_path)
    sample_manifest = e6.load_verified_sample_manifest(
        PROJECT_ROOT / e6.FROZEN_PARENT_FILES["e4_sample_manifest"][0]
    )
    plan = e6.primary_case_plan(sample_manifest)
    provenance = e6.provenance_hashes(config, dataset_log)
    payload = e6.build_fingerprint_payload(plan, provenance)
    e6.validate_prepared_manifest(manifest, payload)
    return manifest


def _validate_completion_and_load_cases(
    raw_root: Path, manifest: Mapping[str, Any]
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    shard_case_hashes: dict[int, dict[str, str]] = {}
    shard_completed_at = {}
    for shard_index in range(e6.NUM_SHARDS):
        shard_path = raw_root / "shards" / f"shard-{shard_index:03d}-of-002.json"
        if not shard_path.is_file():
            raise RuntimeError(f"missing E6 shard manifest {shard_index}")
        shard_payload = _load_json(shard_path)
        shard_hashes = e6._validate_shard_manifest(  # pylint: disable=protected-access
            shard_payload,
            manifest,
            raw_root,
            shard_index=shard_index,
            allow_running=False,
        )
        if shard_hashes is None:  # pragma: no cover - allow_running=False
            raise AssertionError("complete E6 shard unexpectedly returned no hashes")
        shard_case_hashes[shard_index] = shard_hashes
        shard_completed_at[shard_index] = e6.parse_utc_timestamp(
            shard_payload["completed_at"],
            name=f"shard.{shard_index}.completed_at",
        )
    completion_path = raw_root / "completion.json"
    if not completion_path.is_file():
        raise RuntimeError("E6 analysis requires a pre-existing completion artifact")
    completion = _load_json(completion_path)
    expected_keys = {
        "schema_version",
        "status",
        "run_fingerprint",
        "complete_cases",
        "paths_per_case",
        "greedy_cases",
        "all_e5_anchors_reproduced",
        "full_gold_hybrid_all_equal_pf_split",
        "case_evidence",
        "contains_decoded_text",
        "contains_token_id_arrays",
        "completed_at",
    }
    if set(completion) != expected_keys:
        raise RuntimeError("E6 completion schema differs")
    expected_identity = {
        "schema_version": e6.COMPLETION_SCHEMA_VERSION,
        "status": "complete",
        "run_fingerprint": manifest["run_fingerprint"],
        "complete_cases": e6.EXPECTED_CASES,
        "paths_per_case": len(PATH_IDS),
        "greedy_cases": 30,
        "all_e5_anchors_reproduced": True,
        "full_gold_hybrid_all_equal_pf_split": True,
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
    }
    for key, expected in expected_identity.items():
        if completion.get(key) != expected:
            raise RuntimeError(f"E6 completion identity differs: {key}")
    completion_at = e6.parse_utc_timestamp(
        completion.get("completed_at"), name="completion.completed_at"
    )
    if completion_at < max(shard_completed_at.values()):
        raise RuntimeError("E6 completion predates a completed shard")
    evidence = completion.get("case_evidence")
    if not isinstance(evidence, list) or len(evidence) != e6.EXPECTED_CASES:
        raise RuntimeError("E6 completion case evidence differs")
    for record in evidence:
        if not isinstance(record, Mapping) or set(record) != {
            "case_id",
            "path",
            "sha256",
        }:
            raise RuntimeError("E6 completion case-evidence record differs")
    evidence_by_id = {str(item["case_id"]): item for item in evidence}
    if len(evidence_by_id) != e6.EXPECTED_CASES:
        raise RuntimeError("E6 completion case evidence has duplicates")

    cases: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    boundary_layer_rows: list[dict[str, Any]] = []
    for entry in manifest["plan"]:
        shard = int(entry["global_index"]) % e6.NUM_SHARDS
        case_path = e6.case_artifact_path(raw_root, entry, shard_index=shard)
        case = _load_json(case_path)
        e6.validate_existing_case(
            case,
            entry,
            run_fingerprint=str(manifest["run_fingerprint"]),
            shard_index=shard,
        )
        record = evidence_by_id.get(str(entry["case_id"]))
        e6.validate_case_evidence_record(
            record,
            output_root=raw_root,
            case_path=case_path,
            entry=entry,
            shard_digest=shard_case_hashes[shard][str(entry["case_id"])],
        )
        cases.append(case)
        for path_id in PATH_IDS:
            result = case["paths"][path_id]
            continuation = result["continuation"]
            candidate_correct = continuation["candidate"]["corpus_top1_correct"]
            gold_correct = continuation["gold"]["corpus_top1_correct"]
            paired = continuation["gold_vs_candidate"]
            boundary_logits = result["boundary_logits_vs_pf_split"]
            boundary_tensor = boundary_logits["candidate_vs_gold_tensor"]
            budget = result["oracle_state_budget"]
            rows.append(
                {
                    "case_id": case["case_id"],
                    "sample_id": case["sample_id"],
                    "global_index": case["global_index"],
                    "content_seed": case["content_seed"],
                    "run_greedy_64": case["run_greedy_64"],
                    "path_id": path_id,
                    "corpus_top1_accuracy": float(np.mean(candidate_correct)),
                    "gold_corpus_top1_accuracy": float(np.mean(gold_correct)),
                    "mean_corpus_nll_nats": float(
                        np.mean(continuation["candidate"]["corpus_nll_nats"])
                    ),
                    "mean_kl_gold_to_candidate_nats": float(
                        np.mean(paired["kl_pf_to_tx_nats"])
                    ),
                    "mean_js_nats": float(np.mean(paired["js_nats"])),
                    "mean_total_variation": float(np.mean(paired["total_variation"])),
                    "top1_agreement_rate": float(np.mean(paired["top1_agreement"])),
                    "b0_accuracy": float(continuation["b0"]["candidate_accuracy"]),
                    "b1_to_b63_accuracy": float(
                        continuation["b1_to_b63"]["candidate_accuracy"]
                    ),
                    "b0_candidate_mean_nll_nats": float(
                        continuation["b0"]["candidate_mean_nll_nats"]
                    ),
                    "b1_to_b63_candidate_mean_nll_nats": float(
                        continuation["b1_to_b63"]["candidate_mean_nll_nats"]
                    ),
                    "b0_mean_kl_gold_to_candidate_nats": float(
                        continuation["b0"]["mean_kl_gold_to_candidate_nats"]
                    ),
                    "b1_to_b63_mean_kl_gold_to_candidate_nats": float(
                        continuation["b1_to_b63"][
                            "mean_kl_gold_to_candidate_nats"
                        ]
                    ),
                    "boundary_logits_kl_nats": float(boundary_logits["kl_nats"]),
                    "boundary_logits_js_nats": float(boundary_logits["js_nats"]),
                    "boundary_logits_total_variation": float(
                        boundary_logits["total_variation"]
                    ),
                    "boundary_logits_top1_agreement": float(
                        boundary_logits["top1_agreement"]
                    ),
                    "boundary_logits_top5_set_agreement": float(
                        boundary_logits["top5_set_agreement"]
                    ),
                    "boundary_logits_relative_l2": float(
                        boundary_tensor["relative_l2"]
                    ),
                    "boundary_logits_max_abs": float(boundary_tensor["max_abs"]),
                    "boundary_logits_mean_abs": float(boundary_tensor["mean_abs"]),
                    "boundary_logits_cosine_error": float(
                        boundary_tensor["cosine_error"]
                    ),
                    "oracle_state_fraction": float(
                        budget["restored_element_fraction"]
                    ),
                    "oracle_state_elements": int(budget["logical_restored_elements"]),
                    "oracle_state_bytes": int(budget["logical_restored_bytes"]),
                    "greedy_vs_gold_exact_match": (
                        bool(result["greedy_64"]["candidate_vs_gold"]["exact_match"])
                        if case["run_greedy_64"]
                        else None
                    ),
                    "greedy_vs_corpus_exact_match": (
                        bool(
                            result["greedy_64"]["candidate_vs_corpus"]["exact_match"]
                        )
                        if case["run_greedy_64"]
                        else None
                    ),
                }
            )
            for layer in result["boundary_cache_vs_pf_split"]["layers"]:
                boundary_layer_rows.append(
                    {
                        "case_id": case["case_id"],
                        "sample_id": case["sample_id"],
                        "global_index": case["global_index"],
                        "content_seed": case["content_seed"],
                        "path_id": path_id,
                        "layer": int(layer["layer"]),
                        "key_max_abs": float(layer["key"]["max_abs"]),
                        "key_mean_abs": float(layer["key"]["mean_abs"]),
                        "key_relative_l2": float(layer["key"]["relative_l2"]),
                        "key_cosine_error": float(layer["key"]["cosine_error"]),
                        "value_max_abs": float(layer["value"]["max_abs"]),
                        "value_mean_abs": float(layer["value"]["mean_abs"]),
                        "value_relative_l2": float(layer["value"]["relative_l2"]),
                        "value_cosine_error": float(layer["value"]["cosine_error"]),
                    }
                )
    e6.assert_public_payload(completion)
    if len(boundary_layer_rows) != e6.EXPECTED_CASES * len(PATH_IDS) * e6.EXPECTED_LAYERS:
        raise RuntimeError("E6 boundary-layer evidence row count differs")
    return completion, cases, rows, boundary_layer_rows


def _matrix(
    rows: Sequence[Mapping[str, Any]], plan: Sequence[Mapping[str, Any]], field: str
) -> np.ndarray:
    by_key = {(row["case_id"], row["path_id"]): row for row in rows}
    result = np.asarray(
        [
            [float(by_key[(entry["case_id"], path_id)][field]) for path_id in PATH_IDS]
            for entry in plan
        ],
        dtype=np.float64,
    )
    if result.shape != (e6.EXPECTED_CASES, len(PATH_IDS)) or not np.isfinite(result).all():
        raise RuntimeError(f"E6 {field} matrix differs")
    return result


def _bootstrap_means(matrix: np.ndarray, indices: np.ndarray) -> np.ndarray:
    return matrix[indices].mean(axis=1)


def _summary(point: float, bootstrap: np.ndarray) -> dict[str, float]:
    low, high = percentile_interval(bootstrap)
    return {"point": float(point), "ci95_low": low, "ci95_high": high}


def _recoveries(means: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    raw = means[..., PATH_INDEX[RAW_PATH]]
    gold = means[..., PATH_INDEX[GOLD_PATH]]
    gap = gold - raw
    if np.any(gap <= DENOMINATOR_FLOOR):
        raise RuntimeError("E6 raw-to-gold denominator is non-positive in a bootstrap")
    return (means - raw[..., None]) / gap[..., None], gap


def _contrast_functions() -> list[tuple[str, str, Callable[[np.ndarray], np.ndarray]]]:
    def difference(left: str, right: str) -> Callable[[np.ndarray], np.ndarray]:
        return lambda means: means[..., PATH_INDEX[left]] - means[..., PATH_INDEX[right]]

    def product_residual(means: np.ndarray) -> np.ndarray:
        recovery, _ = _recoveries(means)
        return recovery[..., PATH_INDEX[TINY_PATH]] - (
            recovery[..., PATH_INDEX[TAIL05_ALL_BOTH]]
            * recovery[..., PATH_INDEX[ALL_MID_BOTH]]
            * recovery[..., PATH_INDEX[ALL_ALL_VALUE]]
        )

    return [
        ("tiny_vs_raw", "accuracy_difference", difference(TINY_PATH, RAW_PATH)),
        ("full_gold_vs_tiny", "accuracy_difference", difference(GOLD_PATH, TINY_PATH)),
        (
            "tiny_both_vs_tiny_value",
            "accuracy_difference",
            difference(TAIL05_MID_BOTH, TINY_PATH),
        ),
        (
            "tail15_mid_value_vs_tail05_mid_value",
            "accuracy_difference",
            difference(TAIL15_MID_VALUE, TINY_PATH),
        ),
        (
            "tail05_all_value_vs_tail05_mid_value",
            "accuracy_difference",
            difference(TAIL05_ALL_VALUE, TINY_PATH),
        ),
        (
            "all_mid_value_vs_tail05_mid_value",
            "accuracy_difference",
            difference(ALL_MID_VALUE, TINY_PATH),
        ),
        (
            "tiny_recovery_minus_product_of_marginal_recoveries",
            "normalized_recovery_composition_residual",
            product_residual,
        ),
    ]


def build_statistics(
    rows: Sequence[Mapping[str, Any]],
    plan: Sequence[Mapping[str, Any]],
    boundary_layer_rows: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    accuracy = _matrix(rows, plan, "corpus_top1_accuracy")
    nll = _matrix(rows, plan, "mean_corpus_nll_nats")
    kl = _matrix(rows, plan, "mean_kl_gold_to_candidate_nats")
    js = _matrix(rows, plan, "mean_js_nats")
    tv = _matrix(rows, plan, "mean_total_variation")
    agreement = _matrix(rows, plan, "top1_agreement_rate")
    b0_accuracy = _matrix(rows, plan, "b0_accuracy")
    b1_accuracy = _matrix(rows, plan, "b1_to_b63_accuracy")
    b0_nll = _matrix(rows, plan, "b0_candidate_mean_nll_nats")
    b1_nll = _matrix(rows, plan, "b1_to_b63_candidate_mean_nll_nats")
    b0_kl = _matrix(rows, plan, "b0_mean_kl_gold_to_candidate_nats")
    b1_kl = _matrix(rows, plan, "b1_to_b63_mean_kl_gold_to_candidate_nats")
    boundary_metric_matrices = {
        metric: _matrix(rows, plan, metric)
        for metric in (
            "boundary_logits_kl_nats",
            "boundary_logits_js_nats",
            "boundary_logits_total_variation",
            "boundary_logits_top1_agreement",
            "boundary_logits_top5_set_agreement",
            "boundary_logits_relative_l2",
            "boundary_logits_max_abs",
            "boundary_logits_mean_abs",
            "boundary_logits_cosine_error",
        )
    }
    seed_labels = np.asarray([int(item["content_seed"]) for item in plan])
    bootstrap_indices = stratified_bootstrap_indices(seed_labels)
    secondary_matrices = {
        "b0_accuracy": b0_accuracy,
        "b1_accuracy": b1_accuracy,
        "b0_nll": b0_nll,
        "b1_nll": b1_nll,
        "b0_kl": b0_kl,
        "b1_kl": b1_kl,
        **boundary_metric_matrices,
    }
    secondary_bootstrap = {
        name: _bootstrap_means(matrix, bootstrap_indices)
        for name, matrix in secondary_matrices.items()
    }
    accuracy_point = accuracy.mean(axis=0)
    accuracy_boot = _bootstrap_means(accuracy, bootstrap_indices)
    recovery_point, gap_point = _recoveries(accuracy_point)
    recovery_boot, gap_boot = _recoveries(accuracy_boot)
    raw_index = PATH_INDEX[RAW_PATH]
    gold_index = PATH_INDEX[GOLD_PATH]
    delta_point = accuracy_point - accuracy_point[raw_index]
    delta_boot = accuracy_boot - accuracy_boot[:, raw_index, None]
    gold_difference_point = accuracy_point - accuracy_point[gold_index]
    gold_difference_boot = accuracy_boot - accuracy_boot[:, gold_index, None]

    oracle_indices = np.asarray([PATH_INDEX[path] for path in ORACLE_PATHS], dtype=np.int64)
    delta_low, delta_high, delta_critical = max_t_simultaneous_intervals(
        delta_point[oracle_indices], delta_boot[:, oracle_indices]
    )
    recovery_low, recovery_high, recovery_critical = max_t_simultaneous_intervals(
        recovery_point[oracle_indices], recovery_boot[:, oracle_indices]
    )
    simultaneous = {
        path: {
            "delta_ci95_low": float(delta_low[index]),
            "delta_ci95_high": float(delta_high[index]),
            "recovery_ci95_low": float(recovery_low[index]),
            "recovery_ci95_high": float(recovery_high[index]),
        }
        for index, path in enumerate(ORACLE_PATHS)
    }

    path_summaries: list[dict[str, Any]] = []
    raw_kl_point = float(kl[:, raw_index].mean())
    if raw_kl_point <= DENOMINATOR_FLOOR:
        raise RuntimeError("E6 raw KL denominator is non-positive")
    for index, path in enumerate(PATH_IDS):
        spec = e6.PATH_SPECS[index]
        seed_points: dict[str, Any] = {}
        for seed in e6.CONTENT_SEEDS:
            mask = seed_labels == seed
            seed_means = accuracy[mask].mean(axis=0)
            seed_recovery, seed_gap = _recoveries(seed_means)
            seed_points[str(seed)] = {
                "accuracy": float(seed_means[index]),
                "delta_vs_raw": float(seed_means[index] - seed_means[raw_index]),
                "recovery": float(seed_recovery[index]),
                "raw_to_gold_gap": float(seed_gap),
            }
        accuracy_ci = _summary(float(accuracy_point[index]), accuracy_boot[:, index])
        delta_ci = _summary(float(delta_point[index]), delta_boot[:, index])
        gold_ci = _summary(
            float(gold_difference_point[index]), gold_difference_boot[:, index]
        )
        recovery_ci = _summary(float(recovery_point[index]), recovery_boot[:, index])
        budget_rows = [
            row for row in rows if row["path_id"] == path
        ]
        fractions = {float(row["oracle_state_fraction"]) for row in budget_rows}
        elements = {int(row["oracle_state_elements"]) for row in budget_rows}
        payload_bytes = {int(row["oracle_state_bytes"]) for row in budget_rows}
        if len(fractions) != 1 or len(elements) != 1 or len(payload_bytes) != 1:
            raise RuntimeError(f"E6 budget varies across cases for {path}")
        summary = {
            "path_id": path,
            "token_scope": spec["token_scope"],
            "layer_scope": spec["layer_scope"],
            "components": spec["components"],
            "oracle_state_fraction": fractions.pop(),
            "oracle_state_elements": elements.pop(),
            "oracle_state_bytes": payload_bytes.pop(),
            "accuracy": accuracy_ci,
            "delta_vs_raw": delta_ci,
            "difference_vs_gold": gold_ci,
            "normalized_recovery": recovery_ci,
            "mean_corpus_nll_nats": float(nll[:, index].mean()),
            "mean_kl_gold_to_path_nats": float(kl[:, index].mean()),
            "mean_js_nats": float(js[:, index].mean()),
            "mean_total_variation": float(tv[:, index].mean()),
            "top1_agreement_rate": float(agreement[:, index].mean()),
            "b0": {
                "accuracy": _summary(
                    float(b0_accuracy[:, index].mean()),
                    secondary_bootstrap["b0_accuracy"][:, index],
                ),
                "candidate_mean_nll_nats": _summary(
                    float(b0_nll[:, index].mean()),
                    secondary_bootstrap["b0_nll"][:, index],
                ),
                "mean_kl_gold_to_candidate_nats": _summary(
                    float(b0_kl[:, index].mean()),
                    secondary_bootstrap["b0_kl"][:, index],
                ),
            },
            "b1_to_b63": {
                "accuracy": _summary(
                    float(b1_accuracy[:, index].mean()),
                    secondary_bootstrap["b1_accuracy"][:, index],
                ),
                "candidate_mean_nll_nats": _summary(
                    float(b1_nll[:, index].mean()),
                    secondary_bootstrap["b1_nll"][:, index],
                ),
                "mean_kl_gold_to_candidate_nats": _summary(
                    float(b1_kl[:, index].mean()),
                    secondary_bootstrap["b1_kl"][:, index],
                ),
            },
            "boundary_logits_vs_pf_split": {
                metric.removeprefix("boundary_logits_"): _summary(
                    float(matrix[:, index].mean()),
                    secondary_bootstrap[metric][:, index],
                )
                for metric, matrix in boundary_metric_matrices.items()
            },
            "kl_recovery": float(1.0 - kl[:, index].mean() / raw_kl_point),
            "kl_recovery_numerator_kl_gold_to_path_nats": float(
                kl[:, index].mean()
            ),
            "kl_recovery_denominator_kl_gold_to_raw_nats": raw_kl_point,
            "seed_stratum_points": seed_points,
            "task_accuracy_only_condition": {
                "point_loss_at_most_0.01": bool(
                    accuracy_point[gold_index] - accuracy_point[index] <= 0.01 + 1e-15
                ),
                "percentile_lower_difference_at_least_minus_0.01": bool(
                    gold_ci["ci95_low"] >= -0.01 - 1e-15
                ),
                "passed": bool(
                    accuracy_point[gold_index] - accuracy_point[index] <= 0.01 + 1e-15
                    and gold_ci["ci95_low"] >= -0.01 - 1e-15
                ),
            },
        }
        if path in simultaneous:
            summary["max_t_simultaneous"] = simultaneous[path]
        path_summaries.append(summary)

    contrast_rows: list[dict[str, Any]] = []
    raw_p_values: list[float] = []
    for contrast_id, scale, function in _contrast_functions():
        point_value = float(function(accuracy_point))
        boot_values = np.asarray(function(accuracy_boot), dtype=np.float64)
        if boot_values.shape != (BOOTSTRAP_RESAMPLES,):
            raise AssertionError(f"E6 contrast shape differs: {contrast_id}")
        low, high = percentile_interval(boot_values)
        raw_p = centered_bootstrap_p_value(point_value, boot_values)
        raw_p_values.append(raw_p)
        contrast_rows.append(
            {
                "contrast_id": contrast_id,
                "scale": scale,
                "point": point_value,
                "ci95_low": low,
                "ci95_high": high,
                "centered_bootstrap_p_raw": raw_p,
            }
        )
    for row, adjusted in zip(contrast_rows, holm_adjust(raw_p_values), strict=True):
        row["holm_adjusted_p"] = adjusted
        row["holm_reject_alpha_0.05"] = bool(adjusted <= 0.05)

    greedy_plan = [item for item in plan if item["run_greedy_64"]]
    greedy_labels = [int(item["content_seed"]) for item in greedy_plan]
    greedy_indices = stratified_bootstrap_indices(
        greedy_labels, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
    )
    by_key = {(row["case_id"], row["path_id"]): row for row in rows}
    greedy_stats: dict[str, Any] = {}
    for path in PATH_IDS:
        greedy_stats[path] = {}
        for reference, field in (
            ("candidate_vs_pf_split_gold", "greedy_vs_gold_exact_match"),
            ("candidate_vs_corpus", "greedy_vs_corpus_exact_match"),
        ):
            vector = np.asarray(
                [float(by_key[(entry["case_id"], path)][field]) for entry in greedy_plan],
                dtype=np.float64,
            )
            boot = vector[greedy_indices].mean(axis=1)
            low, high = percentile_interval(boot)
            greedy_stats[path][reference] = {
                "exact_match_numerator": int(vector.sum()),
                "exact_match_denominator": int(vector.size),
                "exact_match_rate": float(vector.mean()),
                "ci95_low": low,
                "ci95_high": high,
            }

    boundary_cache_summary: list[dict[str, Any]] = []
    if boundary_layer_rows is not None:
        boundary_by_key = {
            (row["case_id"], row["path_id"], int(row["layer"])): row
            for row in boundary_layer_rows
        }
        expected_rows = e6.EXPECTED_CASES * len(PATH_IDS) * e6.EXPECTED_LAYERS
        if len(boundary_by_key) != expected_rows:
            raise RuntimeError("E6 paired boundary-cache rows are incomplete or duplicated")
        boundary_metrics = (
            "key_max_abs",
            "key_mean_abs",
            "key_relative_l2",
            "key_cosine_error",
            "value_max_abs",
            "value_mean_abs",
            "value_relative_l2",
            "value_cosine_error",
        )
        boundary_values = np.asarray(
            [
                [
                    [
                        [
                            float(
                                boundary_by_key[(entry["case_id"], path, layer)][
                                    metric
                                ]
                            )
                            for metric in boundary_metrics
                        ]
                        for layer in range(e6.EXPECTED_LAYERS)
                    ]
                    for path in PATH_IDS
                ]
                for entry in plan
            ],
            dtype=np.float64,
        )
        expected_shape = (
            e6.EXPECTED_CASES,
            len(PATH_IDS),
            e6.EXPECTED_LAYERS,
            len(boundary_metrics),
        )
        if boundary_values.shape != expected_shape or not np.isfinite(
            boundary_values
        ).all():
            raise RuntimeError("E6 paired boundary-cache metric tensor differs")
        bootstrap_weights = np.zeros(
            (BOOTSTRAP_RESAMPLES, e6.EXPECTED_CASES), dtype=np.float64
        )
        bootstrap_rows = np.repeat(
            np.arange(BOOTSTRAP_RESAMPLES, dtype=np.int64), e6.EXPECTED_CASES
        )
        np.add.at(
            bootstrap_weights,
            (bootstrap_rows, bootstrap_indices.reshape(-1)),
            1.0 / e6.EXPECTED_CASES,
        )
        boundary_bootstrap = (
            bootstrap_weights @ boundary_values.reshape(e6.EXPECTED_CASES, -1)
        ).reshape(
            BOOTSTRAP_RESAMPLES,
            len(PATH_IDS),
            e6.EXPECTED_LAYERS,
            len(boundary_metrics),
        )
        boundary_point = boundary_values.mean(axis=0)
        for path_index, path in enumerate(PATH_IDS):
            for layer in range(e6.EXPECTED_LAYERS):
                record: dict[str, Any] = {"path_id": path, "layer": layer}
                for metric_index, metric in enumerate(boundary_metrics):
                    record[metric] = _summary(
                        float(boundary_point[path_index, layer, metric_index]),
                        boundary_bootstrap[:, path_index, layer, metric_index],
                    )
                boundary_cache_summary.append(record)

    tiny_index = PATH_INDEX[TINY_PATH]
    tiny_simultaneous = simultaneous[TINY_PATH]
    tiny_seed_positive = all(
        next(item for item in path_summaries if item["path_id"] == TINY_PATH)[
            "seed_stratum_points"
        ][str(seed)]["delta_vs_raw"]
        > 0
        for seed in e6.CONTENT_SEEDS
    )
    tiny_vs_raw = next(row for row in contrast_rows if row["contrast_id"] == "tiny_vs_raw")
    concentrated = bool(
        recovery_point[tiny_index] >= 0.50
        and tiny_simultaneous["recovery_ci95_low"] >= 0.25
        and tiny_seed_positive
        and tiny_vs_raw["holm_reject_alpha_0.05"]
    )
    strongly_concentrated = bool(
        recovery_point[tiny_index] >= 0.75
        and tiny_simultaneous["recovery_ci95_low"] >= 0.50
        and tiny_seed_positive
        and tiny_vs_raw["holm_reject_alpha_0.05"]
    )
    not_composable = bool(tiny_simultaneous["recovery_ci95_high"] < 0.50)
    return {
        "raw_to_gold_gap": _summary(float(gap_point), gap_boot),
        "path_statistics": path_summaries,
        "greedy_64": greedy_stats,
        "boundary_cache_per_layer": boundary_cache_summary,
        "preregistered_contrasts": contrast_rows,
        "simultaneous_inference": {
            "oracle_family_size": len(ORACLE_PATHS),
            "delta_max_t_critical": delta_critical,
            "recovery_max_t_critical": recovery_critical,
        },
        "frozen_interpretation": {
            "tiny_path": TINY_PATH,
            "tiny_logical_state_fraction": float(
                e6.PATH_SPECS[PATH_INDEX[TINY_PATH]]["oracle_fraction"]
            ),
            "tiny_recovery": float(recovery_point[tiny_index]),
            "tiny_seed_improvement_positive_all_strata": tiny_seed_positive,
            "causally_concentrated": concentrated,
            "strongly_concentrated": strongly_concentrated,
            "marginal_localization_not_composable_into_tiny_intersection": not_composable,
            "oracle_anatomy_not_a_repair_or_performance_result": True,
        },
    }


def analyze(
    *, raw_root: Path, output_root: Path, config: Path, dataset_log: Path
) -> dict[str, Any]:
    manifest = _validate_manifest(raw_root, config, dataset_log)
    completion, cases, rows, boundary_layer_rows = _validate_completion_and_load_cases(
        raw_root, manifest
    )
    statistics = build_statistics(rows, manifest["plan"], boundary_layer_rows)
    case_evidence_hash = canonical_sha256(
        [
            {
                "case_id": case["case_id"],
                "sha256": canonicalized_sha256_file(
                    e6.case_artifact_path(
                        raw_root,
                        manifest["plan"][int(case["global_index"])],
                        shard_index=int(case["global_index"]) % e6.NUM_SHARDS,
                    )
                ),
            }
            for case in cases
        ]
    )
    analysis = {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "protocol_version": e6.PROTOCOL_VERSION,
        "protocol_sha256": e6.PROTOCOL_SHA256,
        "run_fingerprint": manifest["run_fingerprint"],
        "input_evidence": {
            "manifest_sha256": canonicalized_sha256_file(raw_root / "manifest.json"),
            "completion_sha256": canonicalized_sha256_file(raw_root / "completion.json"),
            "ordered_case_evidence_canonical_sha256": case_evidence_hash,
            "cases": len(cases),
            "paths_per_case": len(PATH_IDS),
            "all_e5_anchors_reproduced": completion["all_e5_anchors_reproduced"],
        },
        "statistics_contract": {
            "independent_unit": "complete case",
            "paired_seed_stratified_cluster_bootstrap": True,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "confidence": CONFIDENCE,
            "max_t_oracle_family_size": len(ORACLE_PATHS),
            "holm_contrast_family_size": len(_contrast_functions()),
            "axes_selected_post_e5_on_same_90_cases": True,
            "conditional_exploratory_descriptive_inference": True,
            "selection_adjusted_confirmatory_inference": False,
            "holm_covers_prior_e5_axis_selection": False,
        },
        "results": statistics,
        "scope": {
            "causal_oracle_interaction": True,
            "deployable_repair": False,
            "latency_or_flops_measured": False,
            "quality_speed_pareto_claim": False,
            "inference_scope": (
                "conditional exploratory/descriptive follow-up on E5-selected axes; "
                "not selection-adjusted confirmatory inference"
            ),
        },
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
    }
    e6.assert_public_payload(analysis)
    output_root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output_root / "analysis.json", analysis)
    atomic_write_csv(output_root / "case_rows.csv", rows)
    path_rows = []
    for summary in statistics["path_statistics"]:
        path_rows.append(
            {
                "path_id": summary["path_id"],
                "token_scope": summary["token_scope"],
                "layer_scope": summary["layer_scope"],
                "components": summary["components"],
                "oracle_state_fraction": summary["oracle_state_fraction"],
                "accuracy": summary["accuracy"]["point"],
                "accuracy_ci95_low": summary["accuracy"]["ci95_low"],
                "accuracy_ci95_high": summary["accuracy"]["ci95_high"],
                "delta_vs_raw": summary["delta_vs_raw"]["point"],
                "recovery": summary["normalized_recovery"]["point"],
                "recovery_ci95_low": summary["normalized_recovery"]["ci95_low"],
                "recovery_ci95_high": summary["normalized_recovery"]["ci95_high"],
                "max_t_recovery_ci95_low": summary.get("max_t_simultaneous", {}).get(
                    "recovery_ci95_low"
                ),
                "max_t_recovery_ci95_high": summary.get("max_t_simultaneous", {}).get(
                    "recovery_ci95_high"
                ),
                "b0_accuracy": summary["b0"]["accuracy"]["point"],
                "b0_nll_nats": summary["b0"]["candidate_mean_nll_nats"]["point"],
                "b0_kl_nats": summary["b0"]["mean_kl_gold_to_candidate_nats"][
                    "point"
                ],
                "b1_to_b63_accuracy": summary["b1_to_b63"]["accuracy"]["point"],
                "b1_to_b63_nll_nats": summary["b1_to_b63"][
                    "candidate_mean_nll_nats"
                ]["point"],
                "b1_to_b63_kl_nats": summary["b1_to_b63"][
                    "mean_kl_gold_to_candidate_nats"
                ]["point"],
                "boundary_logits_kl_nats": summary["boundary_logits_vs_pf_split"][
                    "kl_nats"
                ]["point"],
                "boundary_logits_relative_l2": summary[
                    "boundary_logits_vs_pf_split"
                ]["relative_l2"]["point"],
                "greedy_vs_pf_split_gold_em_numerator": statistics["greedy_64"][
                    summary["path_id"]
                ]["candidate_vs_pf_split_gold"]["exact_match_numerator"],
                "greedy_vs_corpus_em_numerator": statistics["greedy_64"][
                    summary["path_id"]
                ]["candidate_vs_corpus"]["exact_match_numerator"],
                "greedy_em_denominator": 30,
            }
        )
    atomic_write_csv(output_root / "path_rows.csv", path_rows)
    atomic_write_csv(
        output_root / "contrast_rows.csv", statistics["preregistered_contrasts"]
    )
    atomic_write_csv(output_root / "boundary_layer_rows.csv", boundary_layer_rows)
    atomic_write_csv(
        output_root / "boundary_layer_summary.csv",
        [
            {
                "path_id": row["path_id"],
                "layer": row["layer"],
                **{
                    f"{metric}_{field}": values[field]
                    for metric, values in row.items()
                    if metric not in {"path_id", "layer"}
                    for field in ("point", "ci95_low", "ci95_high")
                },
            }
            for row in statistics["boundary_cache_per_layer"]
        ],
    )
    return analysis


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path("results/raw/remote/e6/factorial_anatomy_v1"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("results/e6/factorial_anatomy_v1"),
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
        setattr(args, field, _resolve_project_path(getattr(args, field)))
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
                "tiny_recovery": result["results"]["frozen_interpretation"][
                    "tiny_recovery"
                ],
            }
        )
    )


if __name__ == "__main__":
    main()
