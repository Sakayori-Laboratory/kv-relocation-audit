#!/usr/bin/env python3
"""Analyze the jointly frozen E10 Qwen normalized-depth sweep."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

import e10_qwen_layer_sweep as e10  # noqa: E402
import e5b_qwen_analyze as parent_analysis  # noqa: E402


ANALYSIS_SCHEMA_VERSION = "e10-qwen-layer-sweep-analysis-v1.1"
CROSS_MODEL_SCHEMA_VERSION = "e10-qwen-layer-sweep-cross-model-v1.1"
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20_260_730
NORMALIZED_FLOOR = 1e-12
SUFFICIENT_POINT = 0.50
SUFFICIENT_SIMULTANEOUS_LOW = 0.25

RAW_ROOTS = {
    "qwen2p5_1p5b_base": Path(e10.OUTPUT_RELATIVE["qwen2p5_1p5b_base"]),
    "qwen2p5_7b_instruct": Path(e10.OUTPUT_RELATIVE["qwen2p5_7b_instruct"]),
}
DERIVED_ROOTS = {
    "qwen2p5_1p5b_base": Path("results/e10/qwen1p5b_layer_sweep_v1_1"),
    "qwen2p5_7b_instruct": Path("results/e10/qwen7b_layer_sweep_v1_1"),
}
COMBINED_ROOT = Path("results/e10/qwen_layer_sweep_v1_1")


def _resolve(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _finite_float(value: Any, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise RuntimeError(f"{name} must be finite")
    return result


def _mean(values: Sequence[Any], *, name: str) -> float:
    if not values:
        raise RuntimeError(f"{name} cannot be empty")
    return float(np.asarray([_finite_float(value, name=name) for value in values]).mean())


def _case_metrics(case: Mapping[str, Any], path_id: str) -> dict[str, Any]:
    value = case["paths"][path_id]
    continuation = value["continuation"]
    candidate = continuation["candidate"]
    comparison = continuation["gold_vs_candidate"]
    boundary = value["boundary_logits_vs_pf_split"]
    cache = value["boundary_cache_vs_pf_split"]["layers"]
    correct = candidate["corpus_top1_correct"]
    if len(correct) != 64 or not all(isinstance(item, bool) for item in correct):
        raise RuntimeError(f"{case['case_id']} {path_id} has malformed correctness")
    for field in ("corpus_nll_nats",):
        if len(candidate[field]) != 64:
            raise RuntimeError(f"{case['case_id']} {path_id} has malformed {field}")
    for field in ("kl_pf_to_tx_nats", "js_nats", "total_variation", "top1_agreement"):
        if len(comparison[field]) != 64:
            raise RuntimeError(f"{case['case_id']} {path_id} has malformed {field}")
    if len(cache) != 28:
        raise RuntimeError(f"{case['case_id']} {path_id} cache layer count changed")
    return {
        "case_id": str(case["case_id"]),
        "sample_id": str(case["sample_id"]),
        "global_index": int(case["global_index"]),
        "content_seed": int(case["content_seed"]),
        "variant": str(case["variant"]),
        "path_id": path_id,
        "corpus_top1_accuracy": float(sum(correct) / 64),
        "corpus_nll_nats": _mean(candidate["corpus_nll_nats"], name="nll"),
        "gold_to_candidate_kl_nats": _mean(
            comparison["kl_pf_to_tx_nats"], name="kl"
        ),
        "gold_candidate_js_nats": _mean(comparison["js_nats"], name="js"),
        "gold_candidate_total_variation": _mean(
            comparison["total_variation"], name="tv"
        ),
        "gold_candidate_top1_agreement": _mean(
            comparison["top1_agreement"], name="agreement"
        ),
        "b0_corpus_top1_accuracy": _finite_float(
            continuation["b0"]["candidate_accuracy"], name="b0_accuracy"
        ),
        "b1_to_b63_corpus_top1_accuracy": _finite_float(
            continuation["b1_to_b63"]["candidate_accuracy"], name="b1_accuracy"
        ),
        "boundary_kl_nats": _finite_float(boundary["kl_nats"], name="boundary_kl"),
        "boundary_js_nats": _finite_float(boundary["js_nats"], name="boundary_js"),
        "boundary_total_variation": _finite_float(
            boundary["total_variation"], name="boundary_tv"
        ),
        "boundary_top1_agreement": _finite_float(
            boundary["top1_agreement"], name="boundary_agreement"
        ),
        "boundary_logits_relative_l2": _finite_float(
            boundary["candidate_vs_gold_tensor"]["relative_l2"],
            name="boundary_relative_l2",
        ),
        "boundary_key_relative_l2_by_layer": [
            _finite_float(layer["key"]["relative_l2"], name="key_relative_l2")
            for layer in cache
        ],
        "boundary_value_relative_l2_by_layer": [
            _finite_float(layer["value"]["relative_l2"], name="value_relative_l2")
            for layer in cache
        ],
        "oracle_budget": dict(value["oracle_state_budget"]),
    }


def _validate_block_budget(path_id: str, budget: Mapping[str, Any]) -> None:
    spec = next(value for value in e10.BLOCK_SPECS if value["path"] == path_id)
    layers = list(spec["layer_indices"])
    if budget.get("selected_layer_indices") != layers:
        raise RuntimeError(f"{path_id} selected layers changed")
    if budget.get("selected_layers") != len(layers):
        raise RuntimeError(f"{path_id} selected-layer count changed")
    if budget.get("selected_tokens") != 511 or budget.get("components") != "both":
        raise RuntimeError(f"{path_id} token/component budget changed")
    if budget.get("selected_layer_indices_sha256") != e10.qwen.canonical_sha256(layers):
        raise RuntimeError(f"{path_id} layer hash changed")
    expected_elements = 2 * len(layers) * 511 * 128
    # KV-head multiplicity is checked after the row's model is known.
    base = budget.get("logical_restored_elements")
    if not isinstance(base, int) or base <= expected_elements:
        raise RuntimeError(f"{path_id} restored-element budget is malformed")


def load_run(raw_root: Path, variant: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw_root = _resolve(raw_root)
    manifest_path = raw_root / "manifest.json"
    completion_path = raw_root / "completion.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    contract_args = e10.parse_args(["--variant", variant, "--prepare-only"])
    spec = e10.qwen.MODEL_SPECS[variant]
    e10.resolve_args(contract_args, spec)
    _sample_manifest, reconstructed_plan, expected_payload = e10.execution_contract(
        contract_args, spec
    )
    e10.validate_manifest(manifest, expected_payload)
    if manifest.get("plan") != reconstructed_plan:
        raise RuntimeError(f"{variant} E10 manifest plan changed")
    if (
        completion.get("schema_version") != e10.COMPLETION_SCHEMA_VERSION
        or completion.get("status") != "complete"
        or completion.get("variant") != variant
        or completion.get("run_fingerprint") != manifest.get("run_fingerprint")
        or completion.get("complete_cases") != 90
        or completion.get("paths") != list(e10.PATH_IDS)
        or completion.get("correctness_gates")
        != {
            "all_case_gates_passed": True,
            "all_layers_covered_once": True,
            "parent_rerun_gates_passed": True,
            "memory_ceiling_all_passed": True,
        }
    ):
        raise RuntimeError(f"{variant} E10 completion contract changed")
    plan = manifest.get("plan")
    if not isinstance(plan, list) or len(plan) != 90:
        raise RuntimeError(f"{variant} E10 plan must contain 90 cases")
    if Counter(int(value["content_seed"]) for value in plan) != Counter(
        {11: 30, 23: 30, 47: 30}
    ):
        raise RuntimeError(f"{variant} E10 strata changed")
    evidence_rows = completion.get("case_evidence")
    if not isinstance(evidence_rows, list) or len(evidence_rows) != 90:
        raise RuntimeError(f"{variant} E10 completion evidence is incomplete")
    evidence = {value["case_id"]: value for value in evidence_rows}
    if len(evidence) != 90:
        raise RuntimeError(f"{variant} E10 completion evidence contains duplicates")
    rows: list[dict[str, Any]] = []
    for expected_index, entry in enumerate(plan):
        if int(entry["global_index"]) != expected_index:
            raise RuntimeError(f"{variant} E10 plan order changed")
        item = evidence.get(entry["case_id"])
        if item is None:
            raise RuntimeError(f"{variant} lacks evidence for {entry['case_id']}")
        case_path = _resolve(Path(item["path"]))
        if parent_analysis.sha256_file(case_path) != item["sha256"]:
            raise RuntimeError(f"{variant} E10 case hash changed")
        case = json.loads(case_path.read_text(encoding="utf-8"))
        e10.validate_case(case, entry, manifest)
        if tuple(case["paths"]) != e10.PATH_IDS:
            raise RuntimeError(f"{variant} E10 path order changed")
        for path_id in e10.PATH_IDS:
            row = _case_metrics(case, path_id)
            if path_id in e10.BLOCK_PATHS:
                _validate_block_budget(path_id, row["oracle_budget"])
                kv_heads = e10.qwen.MODEL_SPECS[variant].kv_heads
                layers = len(row["oracle_budget"]["selected_layer_indices"])
                expected_elements = 2 * layers * kv_heads * 128 * 511
                if row["oracle_budget"]["logical_restored_elements"] != expected_elements:
                    raise RuntimeError(f"{variant} {path_id} cell count changed")
                if row["oracle_budget"]["logical_restored_bytes"] != 2 * expected_elements:
                    raise RuntimeError(f"{variant} {path_id} BF16 bytes changed")
            rows.append(row)
    if len(rows) != 90 * len(e10.PATH_IDS):
        raise RuntimeError(f"{variant} E10 row count changed")
    return rows, manifest


def _matrix(
    rows: Sequence[Mapping[str, Any]], field: str, ordered_cases: Sequence[str]
) -> np.ndarray:
    by_key = {(row["case_id"], row["path_id"]): row for row in rows}
    result = np.asarray(
        [
            [float(by_key[(case_id, path_id)][field]) for path_id in e10.PATH_IDS]
            for case_id in ordered_cases
        ],
        dtype=np.float64,
    )
    if result.shape != (90, len(e10.PATH_IDS)) or not np.isfinite(result).all():
        raise RuntimeError(f"E10 {field} matrix is incomplete")
    return result


def _percentile(point: float, draws: np.ndarray) -> dict[str, float]:
    low, high = np.quantile(draws, (0.025, 0.975), method="linear")
    return {
        "point_estimate": float(point),
        "percentile_ci95_low": float(low),
        "percentile_ci95_high": float(high),
    }


def build_model_statistics(
    rows: Sequence[Mapping[str, Any]], manifest: Mapping[str, Any], indices: np.ndarray
) -> tuple[dict[str, Any], dict[str, Any]]:
    plan = sorted(manifest["plan"], key=lambda value: int(value["global_index"]))
    case_ids = [str(value["case_id"]) for value in plan]
    strata = np.asarray([int(value["content_seed"]) for value in plan])
    accuracy = _matrix(rows, "corpus_top1_accuracy", case_ids)
    boot_accuracy = accuracy[indices].mean(axis=1)
    points = accuracy.mean(axis=0)
    gold_idx = e10.PATH_IDS.index(e10.GOLD_PATH)
    raw_idx = e10.PATH_IDS.index(e10.RAW_PATH)
    gap = float(points[gold_idx] - points[raw_idx])
    boot_gap = boot_accuracy[:, gold_idx] - boot_accuracy[:, raw_idx]
    normalized = bool(gap > NORMALIZED_FLOOR and np.all(boot_gap > NORMALIZED_FLOOR))
    improvement = points - points[raw_idx]
    boot_improvement = boot_accuracy - boot_accuracy[:, raw_idx, None]
    recovery = improvement / gap if normalized else None
    boot_recovery = boot_improvement / boot_gap[:, None] if normalized else None

    path_statistics: list[dict[str, Any]] = []
    secondary_fields = (
        "corpus_nll_nats",
        "gold_to_candidate_kl_nats",
        "gold_candidate_js_nats",
        "gold_candidate_total_variation",
        "gold_candidate_top1_agreement",
        "b0_corpus_top1_accuracy",
        "b1_to_b63_corpus_top1_accuracy",
        "boundary_kl_nats",
        "boundary_js_nats",
        "boundary_total_variation",
        "boundary_top1_agreement",
        "boundary_logits_relative_l2",
    )
    for path_index, path_id in enumerate(e10.PATH_IDS):
        seed_results: dict[str, Any] = {}
        for seed in (11, 23, 47):
            selected = strata == seed
            seed_value = float(accuracy[selected, path_index].mean())
            seed_raw = float(accuracy[selected, raw_idx].mean())
            seed_gold = float(accuracy[selected, gold_idx].mean())
            seed_gap = seed_gold - seed_raw
            seed_results[str(seed)] = {
                "A_j": seed_value,
                "A_raw": seed_raw,
                "A_gold": seed_gold,
                "A_j_minus_A_raw": seed_value - seed_raw,
                "normalized_recovery_R": (
                    (seed_value - seed_raw) / seed_gap
                    if normalized and seed_gap > NORMALIZED_FLOOR
                    else None
                ),
            }
        path_result: dict[str, Any] = {
            "path_id": path_id,
            "A_j": float(points[path_index]),
            "A_raw": float(points[raw_idx]),
            "A_gold": float(points[gold_idx]),
            "raw_to_gold_gap": gap,
            "A_j_minus_A_raw": _percentile(
                float(improvement[path_index]), boot_improvement[:, path_index]
            ),
            "normalized_recovery_R": (
                _percentile(
                    float(recovery[path_index]), boot_recovery[:, path_index]
                )
                if normalized and recovery is not None and boot_recovery is not None
                else None
            ),
            "seed_stratum_point_estimates": seed_results,
            "oracle_state_budget": next(
                row["oracle_budget"]
                for row in rows
                if row["path_id"] == path_id
            ),
            "secondary_quality_summaries": {},
        }
        for field in secondary_fields:
            values = _matrix(rows, field, case_ids)
            boot_values = values[indices].mean(axis=1)
            path_result["secondary_quality_summaries"][field] = _percentile(
                float(values[:, path_index].mean()), boot_values[:, path_index]
            )
        path_statistics.append(path_result)
    intermediate = {
        "accuracy": accuracy,
        "boot_accuracy": boot_accuracy,
        "improvement": improvement,
        "boot_improvement": boot_improvement,
        "recovery": recovery,
        "boot_recovery": boot_recovery,
        "normalized": normalized,
        "strata": strata,
    }
    return {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "status": "complete_pending_joint_simultaneous_inference",
        "protocol_version": e10.PROTOCOL_VERSION,
        "protocol_sha256": e10.PROTOCOL_SHA256,
        "variant": manifest["variant"],
        "model_id": manifest["model"]["model_id"],
        "model_revision": manifest["model"]["revision"],
        "counts": {"cases": 90, "paths": len(e10.PATH_IDS), "tokens_per_path": 64},
        "normalized_recovery_defined": normalized,
        "path_statistics": path_statistics,
    }, intermediate


def add_joint_inference(
    analyses: Mapping[str, dict[str, Any]],
    intermediate: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    variants = tuple(sorted(analyses))
    block_indices = [e10.PATH_IDS.index(path) for path in e10.BLOCK_PATHS]
    point_improvement = np.concatenate(
        [intermediate[variant]["improvement"][block_indices] for variant in variants]
    )
    boot_improvement = np.concatenate(
        [intermediate[variant]["boot_improvement"][:, block_indices] for variant in variants],
        axis=1,
    )
    improvement_family = parent_analysis.max_t_simultaneous_intervals(
        point_improvement, boot_improvement
    )
    normalized = all(bool(intermediate[variant]["normalized"]) for variant in variants)
    recovery_family = None
    if normalized:
        point_recovery = np.concatenate(
            [intermediate[variant]["recovery"][block_indices] for variant in variants]
        )
        boot_recovery = np.concatenate(
            [intermediate[variant]["boot_recovery"][:, block_indices] for variant in variants],
            axis=1,
        )
        recovery_family = parent_analysis.max_t_simultaneous_intervals(
            point_recovery, boot_recovery
        )

    contrast_records: list[dict[str, Any]] = []
    raw_p_values: list[float] = []
    for variant in variants:
        middle_index = e10.PATH_IDS.index(e10.MIDDLE_PATH)
        for path in e10.BLOCK_PATHS:
            if path == e10.MIDDLE_PATH:
                continue
            index = e10.PATH_IDS.index(path)
            point = float(
                intermediate[variant]["improvement"][index]
                - intermediate[variant]["improvement"][middle_index]
            )
            draws = (
                intermediate[variant]["boot_improvement"][:, index]
                - intermediate[variant]["boot_improvement"][:, middle_index]
            )
            p_value = parent_analysis.centered_bootstrap_p_value(point, draws)
            raw_p_values.append(p_value)
            contrast_records.append(
                {
                    "variant": variant,
                    "path": path,
                    "reference": e10.MIDDLE_PATH,
                    "estimate_accuracy": point,
                    "raw_p_value": p_value,
                    "percentile_ci95": _percentile(point, draws),
                }
            )
    adjusted = parent_analysis.holm_adjust(raw_p_values)
    for record, value in zip(contrast_records, adjusted, strict=True):
        record["holm_adjusted_p_value"] = value
        record["holm_reject_alpha_0_05"] = bool(value < 0.05)

    condition_cursor = 0
    labels: dict[str, Any] = {}
    for variant in variants:
        by_path = {row["path_id"]: row for row in analyses[variant]["path_statistics"]}
        sufficient: list[str] = []
        for path in e10.BLOCK_PATHS:
            row = by_path[path]
            recovery_point = (
                row["normalized_recovery_R"]["point_estimate"]
                if row["normalized_recovery_R"] is not None
                else None
            )
            sim_low = (
                recovery_family["ci95_low"][condition_cursor]
                if recovery_family is not None
                else None
            )
            improvement_low = improvement_family["ci95_low"][condition_cursor]
            row["simultaneous_accuracy_improvement_ci95"] = {
                "low": improvement_low,
                "high": improvement_family["ci95_high"][condition_cursor],
            }
            row["simultaneous_normalized_recovery_ci95"] = (
                {
                    "low": sim_low,
                    "high": recovery_family["ci95_high"][condition_cursor],
                }
                if recovery_family is not None
                else None
            )
            positive_all_strata = all(
                values["A_j_minus_A_raw"] > 0.0
                for values in row["seed_stratum_point_estimates"].values()
            )
            qualifies = bool(
                recovery_point is not None
                and recovery_point >= SUFFICIENT_POINT
                and sim_low is not None
                and sim_low >= SUFFICIENT_SIMULTANEOUS_LOW
                and positive_all_strata
            )
            row["meets_frozen_recovery_rule"] = qualifies
            if qualifies:
                sufficient.append(path)
            condition_cursor += 1
        middle_sufficient = e10.MIDDLE_PATH in sufficient
        nonmiddle = [path for path in sufficient if path != e10.MIDDLE_PATH]
        significant_shifted = [
            record["path"]
            for record in contrast_records
            if record["variant"] == variant
            and record["path"] in nonmiddle
            and record["estimate_accuracy"] > 0.0
            and record["holm_reject_alpha_0_05"]
        ]
        inference_defined = bool(intermediate[variant]["normalized"] and recovery_family is not None)
        if not inference_defined:
            label = "indeterminate_recovery_inference"
        elif middle_sufficient and nonmiddle:
            label = "multiple_blocks_meet_frozen_recovery_rule"
        elif middle_sufficient:
            label = "predefined_middle_meets_frozen_recovery_rule"
        elif significant_shifted:
            label = "confirmed_shifted_block_meets_frozen_recovery_rule"
        elif nonmiddle:
            label = "nonmiddle_meets_rule_without_confirmed_shift"
        else:
            label = "no_single_block_meets_frozen_recovery_rule"
        labels[variant] = {
            "label": label,
            "blocks_meeting_frozen_recovery_rule": sufficient,
            "holm_confirmed_shifted_blocks": significant_shifted,
            "inference_defined": inference_defined,
            "scope": (
                "six exhaustive normalized-depth blocks; the rule is an oracle "
                "recovery criterion, not quality equivalence or deployable sufficiency"
            ),
        }
        analyses[variant]["status"] = "complete"
        analyses[variant]["frozen_interpretation"] = labels[variant]

    return {
        "schema_version": CROSS_MODEL_SCHEMA_VERSION,
        "status": "complete",
        "protocol_version": e10.PROTOCOL_VERSION,
        "protocol_sha256": e10.PROTOCOL_SHA256,
        "variants": list(variants),
        "bootstrap": {
            "resamples": BOOTSTRAP_RESAMPLES,
            "seed": BOOTSTRAP_SEED,
            "paired_models_and_paths_within_case": True,
        },
        "simultaneous_accuracy_improvement": {
            **improvement_family,
            "conditions": [
                {"variant": variant, "path": path}
                for variant in variants
                for path in e10.BLOCK_PATHS
            ],
        },
        "simultaneous_normalized_recovery": (
            {
                **recovery_family,
                "conditions": [
                    {"variant": variant, "path": path}
                    for variant in variants
                    for path in e10.BLOCK_PATHS
                ],
            }
            if recovery_family is not None
            else None
        ),
        "planned_nonmiddle_minus_middle_contrasts": contrast_records,
        "interpretation_labels": labels,
        "claim_boundary": (
            "E10 identifies sufficiency only for its frozen partition; it does not "
            "identify a deployable repair or exclude other depth masks."
        ),
    }


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError("cannot write empty E10 CSV")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def analyze_pair(
    raw_roots: Mapping[str, Path],
    derived_roots: Mapping[str, Path],
    combined_root: Path,
) -> dict[str, Any]:
    loaded: dict[str, tuple[list[dict[str, Any]], dict[str, Any]]] = {
        variant: load_run(raw_roots[variant], variant) for variant in sorted(raw_roots)
    }
    sample_orders = [
        [entry["sample_id"] for entry in loaded[variant][1]["plan"]]
        for variant in sorted(loaded)
    ]
    if sample_orders[0] != sample_orders[1]:
        raise RuntimeError("E10 models do not share identical ordered Qwen cases")
    strata = [entry["content_seed"] for entry in loaded[sorted(loaded)[0]][1]["plan"]]
    indices = parent_analysis.stratified_bootstrap_indices(
        strata,
        resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
        cases_per_seed=30,
    )
    analyses: dict[str, dict[str, Any]] = {}
    intermediate: dict[str, dict[str, Any]] = {}
    for variant, (rows, manifest) in loaded.items():
        analyses[variant], intermediate[variant] = build_model_statistics(
            rows, manifest, indices
        )
    combined = add_joint_inference(analyses, intermediate)

    for variant, (rows, _manifest) in loaded.items():
        root = _resolve(derived_roots[variant])
        parent_analysis.atomic_write_json(root / "analysis.json", analyses[variant])
        compact_case_rows = [
            {
                key: value
                for key, value in row.items()
                if key
                not in {
                    "boundary_key_relative_l2_by_layer",
                    "boundary_value_relative_l2_by_layer",
                    "oracle_budget",
                }
            }
            for row in rows
        ]
        _write_csv(root / "case_rows.csv", compact_case_rows)
        _write_csv(
            root / "group_rows.csv",
            [
                {
                    "variant": variant,
                    "path_id": row["path_id"],
                    "A_j": row["A_j"],
                    "A_raw": row["A_raw"],
                    "A_gold": row["A_gold"],
                    "recovery": (
                        row["normalized_recovery_R"]["point_estimate"]
                        if row["normalized_recovery_R"] is not None
                        else ""
                    ),
                    "simultaneous_recovery_low": (
                        row.get("simultaneous_normalized_recovery_ci95", {}).get("low", "")
                        if row.get("simultaneous_normalized_recovery_ci95") is not None
                        else ""
                    ),
                "meets_frozen_recovery_rule": row.get(
                    "meets_frozen_recovery_rule", False
                ),
                }
                for row in analyses[variant]["path_statistics"]
            ],
        )
    combined_root = _resolve(combined_root)
    parent_analysis.atomic_write_json(
        combined_root / "cross_model_analysis.json", combined
    )
    _write_csv(
        combined_root / "layer_block_rows.csv",
        [
            {
                "variant": variant,
                "path_id": row["path_id"],
                "layers": json.dumps(
                    next(
                        spec["layer_indices"]
                        for spec in e10.BLOCK_SPECS
                        if spec["path"] == row["path_id"]
                    )
                ),
                "recovery": row["normalized_recovery_R"]["point_estimate"],
                "simultaneous_low": row["simultaneous_normalized_recovery_ci95"]["low"],
                "simultaneous_high": row["simultaneous_normalized_recovery_ci95"]["high"],
                "meets_frozen_recovery_rule": row[
                    "meets_frozen_recovery_rule"
                ],
            }
            for variant, analysis in analyses.items()
            for row in analysis["path_statistics"]
            if row["path_id"] in e10.BLOCK_PATHS
        ],
    )
    parent_analysis.atomic_write_json(
        combined_root / "manifest.json",
        {
            "schema_version": "e10-qwen-layer-sweep-derived-manifest-v1",
            "protocol_sha256": e10.PROTOCOL_SHA256,
            "inputs": {
                variant: {
                    "raw_root": str(_resolve(raw_roots[variant]).relative_to(PROJECT_ROOT)),
                    "completion_sha256": parent_analysis.sha256_file(
                        _resolve(raw_roots[variant]) / "completion.json"
                    ),
                }
                for variant in sorted(raw_roots)
            },
            "outputs": [
                "cross_model_analysis.json",
                "layer_block_rows.csv",
            ],
        },
    )
    return combined


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen1p5b-raw-root", type=Path, default=RAW_ROOTS["qwen2p5_1p5b_base"])
    parser.add_argument("--qwen7b-raw-root", type=Path, default=RAW_ROOTS["qwen2p5_7b_instruct"])
    parser.add_argument("--qwen1p5b-output", type=Path, default=DERIVED_ROOTS["qwen2p5_1p5b_base"])
    parser.add_argument("--qwen7b-output", type=Path, default=DERIVED_ROOTS["qwen2p5_7b_instruct"])
    parser.add_argument("--combined-output", type=Path, default=COMBINED_ROOT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    combined = analyze_pair(
        {
            "qwen2p5_1p5b_base": args.qwen1p5b_raw_root,
            "qwen2p5_7b_instruct": args.qwen7b_raw_root,
        },
        {
            "qwen2p5_1p5b_base": args.qwen1p5b_output,
            "qwen2p5_7b_instruct": args.qwen7b_output,
        },
        args.combined_output,
    )
    print(json.dumps(combined["interpretation_labels"], sort_keys=True))


if __name__ == "__main__":
    main()
