#!/usr/bin/env python3
"""Analyze frozen E7 fixed-query attention evidence."""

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
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

import e7_fixed_query_attention as e7  # noqa: E402


ANALYSIS_SCHEMA_VERSION = "e7-fixed-query-attention-analysis-v1"


def sha256_file(path: Path) -> str:
    return e7.sha256_file(path)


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
        raise RuntimeError(f"cannot write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    fieldnames = list(rows[0])
    if any(list(row) != fieldnames for row in rows):
        raise RuntimeError("CSV row schemas differ")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def stratified_bootstrap_indices(
    seeds: Sequence[int], *, resamples: int, seed: int
) -> np.ndarray:
    values = np.asarray(seeds, dtype=np.int64)
    groups = [
        np.flatnonzero(values == content_seed) for content_seed in e7.CONTENT_SEEDS
    ]
    if any(group.size != e7.CASES_PER_SEED for group in groups):
        raise RuntimeError("E7 bootstrap strata differ from the frozen 30/30/30 plan")
    rng = np.random.default_rng(seed)
    result = np.empty((resamples, values.size), dtype=np.int64)
    for replicate in range(resamples):
        offset = 0
        for group in groups:
            sample = rng.choice(group, size=group.size, replace=True)
            result[replicate, offset : offset + group.size] = sample
            offset += group.size
    return result


def percentile_interval(values: np.ndarray) -> tuple[float, float]:
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


def scalar_summary(values: np.ndarray, indices: np.ndarray) -> dict[str, float]:
    if values.ndim != 1 or indices.shape[1] != values.shape[0]:
        raise ValueError("E7 scalar bootstrap dimensions differ")
    bootstrap = values[indices].mean(axis=1)
    low, high = percentile_interval(bootstrap)
    return {
        "mean": float(values.mean()),
        "ci95_low": low,
        "ci95_high": high,
        "bootstrap_standard_error": float(bootstrap.std(ddof=1)),
    }


def max_t_simultaneous_intervals(
    matrix: np.ndarray, indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if matrix.ndim != 2 or indices.shape[1] != matrix.shape[0]:
        raise ValueError("E7 max-T dimensions differ")
    point = matrix.mean(axis=0)
    bootstrap = matrix[indices].mean(axis=1)
    standard_error = bootstrap.std(axis=0, ddof=1)
    safe = np.where(standard_error > 0, standard_error, 1.0)
    max_t = np.max(np.abs((bootstrap - point[None, :]) / safe[None, :]), axis=1)
    critical = float(np.quantile(max_t, 0.95))
    low = point - critical * standard_error
    high = point + critical * standard_error
    degenerate = standard_error == 0
    low[degenerate] = point[degenerate]
    high[degenerate] = point[degenerate]
    return point, low, high


def _validate_manifest(manifest: Mapping[str, Any]) -> None:
    if (
        manifest.get("schema_version") != e7.RUN_SCHEMA_VERSION
        or manifest.get("protocol_version") != e7.PROTOCOL_VERSION
        or manifest.get("protocol_sha256") != e7.PROTOCOL_SHA256
        or manifest.get("status") != "prepared_before_e7_model_execution"
        or manifest.get("designed_after_e6_outcomes_known") is not True
        or manifest.get("axes_selected_after_e5_component_outcome") is not True
        or manifest.get("conditional_same_case_mechanistic_followup") is not True
        or manifest.get("selection_adjusted_confirmatory_inference") is not False
        or manifest.get("e6_outcomes_used_to_select_layers_heads_cases_or_metrics")
        is not False
        or manifest.get("query_anchors") != list(e7.QUERY_ANCHORS)
        or manifest.get("layer_indices") != list(range(e7.EXPECTED_LAYERS))
        or manifest.get("heads_per_layer") != e7.EXPECTED_QUERY_HEADS
    ):
        raise RuntimeError("E7 manifest identity differs")
    sample_manifest = e7.load_verified_sample_manifest(
        PROJECT_ROOT / "results/e4/wikitext2_replay_sample_manifest.json"
    )
    plan = e7.primary_case_plan(sample_manifest)
    provenance = e7.provenance_hashes(
        PROJECT_ROOT / "configs/models/smollm2-1.7b-base.yaml",
        PROJECT_ROOT / "results/environment/remote/e4_wikitext_dataset_manifest.json",
    )
    e7.validate_prepared_manifest(
        manifest, e7.build_fingerprint_payload(plan, provenance)
    )


def _validate_completion_and_load_cases(
    raw_root: Path, manifest: Mapping[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    completion_path = raw_root / "completion.json"
    completion = _load_json(completion_path)
    expected_identity = {
        "schema_version": e7.COMPLETION_SCHEMA_VERSION,
        "status": "complete",
        "run_fingerprint": manifest["run_fingerprint"],
        "complete_cases": e7.EXPECTED_CASES,
        "query_anchors_per_case": len(e7.QUERY_ANCHORS),
        "layers_per_anchor": e7.EXPECTED_LAYERS,
        "heads_per_layer": e7.EXPECTED_QUERY_HEADS,
        "all_correctness_gates_passed": True,
        "designed_after_e6_outcomes_known": True,
        "axes_selected_after_e5_component_outcome": True,
        "conditional_same_case_mechanistic_followup": True,
        "selection_adjusted_confirmatory_inference": False,
        "e6_outcomes_used_to_select_layers_heads_cases_or_metrics": False,
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
    }
    for key, expected in expected_identity.items():
        if completion.get(key) != expected:
            raise RuntimeError(f"E7 completion identity differs: {key}")
    if set(completion) != set(expected_identity) | {
        "manifest_evidence",
        "shard_evidence",
        "case_evidence",
        "completed_at",
    }:
        raise RuntimeError("E7 completion schema differs")
    completion_at = e7.parse_utc_timestamp(
        completion.get("completed_at"), name="completion.completed_at"
    )
    manifest_record = completion.get("manifest_evidence")
    manifest_path = raw_root / "manifest.json"
    if manifest_record != {
        "path": e7.public_evidence_path(raw_root, manifest_path),
        "sha256": canonicalized_sha256_file(manifest_path),
    }:
        raise RuntimeError("E7 completion manifest evidence differs")
    shard_records = completion.get("shard_evidence")
    if not isinstance(shard_records, list) or len(shard_records) != e7.NUM_SHARDS:
        raise RuntimeError("E7 completion shard evidence differs")
    evidence = completion.get("case_evidence")
    if not isinstance(evidence, list) or len(evidence) != e7.EXPECTED_CASES:
        raise RuntimeError("E7 completion case evidence differs")
    evidence_by_id: dict[str, Mapping[str, Any]] = {}
    for record in evidence:
        if not isinstance(record, Mapping) or set(record) != {
            "case_id",
            "path",
            "sha256",
        }:
            raise RuntimeError("E7 completion case-evidence schema differs")
        case_id = str(record["case_id"])
        if case_id in evidence_by_id:
            raise RuntimeError("E7 completion duplicates a case")
        e7._validate_sha256(record["sha256"], name=f"completion.{case_id}.sha256")  # pylint: disable=protected-access
        evidence_by_id[case_id] = record
    shard_times = []
    for shard_index in range(e7.NUM_SHARDS):
        shard_path = raw_root / "shards" / f"shard-{shard_index:03d}-of-002.json"
        if not shard_path.is_file():
            raise RuntimeError(f"E7 analysis lacks completed shard {shard_index}")
        expected_shard_record = {
            "shard_index": shard_index,
            "path": e7.public_evidence_path(raw_root, shard_path),
            "sha256": canonicalized_sha256_file(shard_path),
        }
        if shard_records[shard_index] != expected_shard_record:
            raise RuntimeError("E7 completion shard path/hash differs")
        shard_payload = _load_json(shard_path)
        ready = e7._validate_shard_manifest(  # pylint: disable=protected-access
            shard_payload,
            manifest,
            raw_root,
            shard_index=shard_index,
            allow_running=False,
        )
        if ready is None:
            raise RuntimeError(f"E7 analysis shard {shard_index} is not complete")
        shard_times.append(
            e7.parse_utc_timestamp(
                shard_payload.get("completed_at"),
                name=f"shard.{shard_index}.completed_at",
            )
        )
    if completion_at < max(shard_times):
        raise RuntimeError("E7 completion predates a completed shard")
    cases: list[dict[str, Any]] = []
    for entry in manifest["plan"]:
        case_id = str(entry["case_id"])
        record = evidence_by_id.get(case_id)
        if record is None:
            raise RuntimeError("E7 completion omits a planned case")
        path = e7._resolve_public_path(raw_root, str(record["path"]))  # pylint: disable=protected-access
        shard_index = int(entry["global_index"]) % e7.NUM_SHARDS
        expected_path = e7.case_artifact_path(
            raw_root, entry, shard_index=shard_index
        ).resolve()
        if (
            path != expected_path
            or not path.is_file()
            or canonicalized_sha256_file(path) != record["sha256"]
        ):
            raise RuntimeError("E7 completion case path/hash differs physically")
        case = _load_json(path)
        e7.validate_existing_case(
            case,
            entry,
            run_fingerprint=str(manifest["run_fingerprint"]),
            shard_index=shard_index,
        )
        cases.append(case)
    if set(evidence_by_id) != {str(item["case_id"]) for item in manifest["plan"]}:
        raise RuntimeError("E7 completion contains out-of-plan evidence")
    return completion, cases


def case_anchor_metrics(case: Mapping[str, Any], anchor: str) -> dict[str, float]:
    layers = case["anchors"][anchor]["layers"]
    normalized_js = [
        float(value)
        for layer in layers
        for value in layer["attention"]["full_js_over_ln2_by_head"]
    ]
    js_nats = [
        float(value)
        for layer in layers
        for value in layer["attention"]["full_js_nats_by_head"]
    ]
    tv = [
        float(value)
        for layer in layers
        for value in layer["attention"]["full_tv_by_head"]
    ]
    mass_delta = [
        float(value)
        for layer in layers
        for value in layer["attention"]["mapped_abs_mass_delta_by_head"]
    ]
    gold_mass = [
        float(value)
        for layer in layers
        for value in layer["attention"]["mapped_gold_mass_by_head"]
    ]
    raw_mass = [
        float(value)
        for layer in layers
        for value in layer["attention"]["mapped_raw_mass_by_head"]
    ]
    conditional_js = [
        float(value)
        for layer in layers
        for value in layer["attention"]["mapped_conditional_js_nats_by_head"]
    ]
    denominator = sum(
        float(layer["effects"]["gold_output_l2"]) ** 2 for layer in layers
    )
    if denominator <= e7.ENERGY_DENOMINATOR_MIN:
        raise RuntimeError("E7 aggregate gold-output energy is too small")

    def aggregate(effect: str) -> float:
        numerator = sum(float(layer["effects"][effect]) ** 2 for layer in layers)
        return math.sqrt(numerator / denominator)

    d_k = aggregate("delta_k_l2")
    d_v = aggregate("delta_v_l2")
    return {
        "mean_full_js_nats": float(np.mean(js_nats)),
        "mean_full_js_over_ln2": float(np.mean(normalized_js)),
        "mean_full_tv": float(np.mean(tv)),
        "mean_mapped_abs_mass_delta": float(np.mean(mass_delta)),
        "mean_mapped_gold_mass": float(np.mean(gold_mass)),
        "mean_mapped_raw_mass": float(np.mean(raw_mass)),
        "mean_mapped_conditional_js_nats": float(np.mean(conditional_js)),
        "D_K": d_k,
        "D_V": d_v,
        "D_interaction": aggregate("delta_interaction_l2"),
        "D_joint": aggregate("delta_joint_l2"),
        "log_DV_over_DK": math.log((d_v + e7.EPSILON) / (d_k + e7.EPSILON)),
    }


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


def build_statistics(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if len(cases) != e7.EXPECTED_CASES:
        raise RuntimeError("E7 analysis requires all 90 cases")
    seeds = [int(case["content_seed"]) for case in cases]
    indices = stratified_bootstrap_indices(
        seeds, resamples=e7.BOOTSTRAP_RESAMPLES, seed=e7.BOOTSTRAP_SEED
    )
    anchor_case_metrics = {
        anchor: [case_anchor_metrics(case, anchor) for case in cases]
        for anchor in e7.QUERY_ANCHORS
    }
    summaries: dict[str, Any] = {}
    layer_profiles: dict[str, Any] = {}
    for anchor in e7.QUERY_ANCHORS:
        rows = anchor_case_metrics[anchor]
        summaries[anchor] = {
            metric: scalar_summary(
                np.asarray([row[metric] for row in rows], dtype=np.float64), indices
            )
            for metric in CASE_METRICS
        }
        per_metric_profiles: dict[str, Any] = {}
        for metric_name, extractor in (
            (
                "mean_full_js_over_ln2",
                lambda layer: float(
                    np.mean(layer["attention"]["full_js_over_ln2_by_head"])
                ),
            ),
            (
                "delta_k_relative_to_gold_output",
                lambda layer: float(
                    layer["effects"]["delta_k_relative_to_gold_output"]
                ),
            ),
            (
                "delta_v_relative_to_gold_output",
                lambda layer: float(
                    layer["effects"]["delta_v_relative_to_gold_output"]
                ),
            ),
        ):
            matrix = np.asarray(
                [
                    [extractor(layer) for layer in case["anchors"][anchor]["layers"]]
                    for case in cases
                ],
                dtype=np.float64,
            )
            point, low, high = max_t_simultaneous_intervals(matrix, indices)
            per_metric_profiles[metric_name] = [
                {
                    "layer": layer,
                    "mean": float(point[layer]),
                    "simultaneous_ci95_low": float(low[layer]),
                    "simultaneous_ci95_high": float(high[layer]),
                }
                for layer in range(e7.EXPECTED_LAYERS)
            ]
        layer_profiles[anchor] = per_metric_profiles

    state_case_metrics = [
        {
            "mean_key_relative_l2": float(
                np.mean(
                    [row["key"]["relative_l2"] for row in case["mapped_state_errors"]]
                )
            ),
            "mean_value_relative_l2": float(
                np.mean(
                    [row["value"]["relative_l2"] for row in case["mapped_state_errors"]]
                )
            ),
        }
        for case in cases
    ]
    state_error_summaries = {
        metric: scalar_summary(
            np.asarray([row[metric] for row in state_case_metrics], dtype=np.float64),
            indices,
        )
        for metric in ("mean_key_relative_l2", "mean_value_relative_l2")
    }
    state_error_layer_profiles = {}
    for component in ("key", "value"):
        matrix = np.asarray(
            [
                [
                    float(row[component]["relative_l2"])
                    for row in case["mapped_state_errors"]
                ]
                for case in cases
            ],
            dtype=np.float64,
        )
        point, low, high = max_t_simultaneous_intervals(matrix, indices)
        state_error_layer_profiles[f"{component}_relative_l2"] = [
            {
                "layer": layer,
                "mean": float(point[layer]),
                "simultaneous_ci95_low": float(low[layer]),
                "simultaneous_ci95_high": float(high[layer]),
            }
            for layer in range(e7.EXPECTED_LAYERS)
        ]

    gold = summaries["gold"]
    return {
        "anchor_summaries": summaries,
        "layer_profiles": layer_profiles,
        "state_error_summaries": state_error_summaries,
        "state_error_layer_profiles": state_error_layer_profiles,
        "frozen_decisions": {
            "conditional_v_larger_than_k_ci_excludes_zero": (
                gold["log_DV_over_DK"]["ci95_low"] > 0.0
            ),
            "near_gold_attention_operational_descriptor_allowed": (
                gold["mean_full_js_over_ln2"]["ci95_high"]
                < e7.NEAR_GOLD_NORMALIZED_JS_MARGIN
            ),
            "primary_anchor": "gold",
            "raw_anchor_is_secondary_sensitivity": True,
            "neither_gate_is_task_quality_or_distribution_equivalence": True,
        },
        "bootstrap": {
            "resamples": e7.BOOTSTRAP_RESAMPLES,
            "seed": e7.BOOTSTRAP_SEED,
            "strata": list(e7.CONTENT_SEEDS),
            "indices_sha256": hashlib.sha256(indices.tobytes()).hexdigest(),
        },
        "case_metrics": anchor_case_metrics,
    }


def analyze(raw_root: Path, output_root: Path) -> dict[str, Any]:
    raw_resolved = raw_root.resolve()
    output_resolved = output_root.resolve()
    if output_resolved == raw_resolved or raw_resolved in output_resolved.parents:
        raise RuntimeError("E7 analysis output must not overlap immutable raw evidence")
    if np.__version__ != e7.EXPECTED_NUMPY_VERSION:
        raise RuntimeError("E7 analyzer NumPy version differs")
    active_environment_freeze_sha256 = e7.verify_running_environment_freeze()
    manifest_path = raw_root / "manifest.json"
    completion_path = raw_root / "completion.json"
    manifest = _load_json(manifest_path)
    _validate_manifest(manifest)
    completion, cases = _validate_completion_and_load_cases(raw_root, manifest)
    statistics = build_statistics(cases)

    case_rows = []
    for case_index, case in enumerate(cases):
        for anchor in e7.QUERY_ANCHORS:
            row = statistics["case_metrics"][anchor][case_index]
            case_rows.append(
                {
                    "case_id": case["case_id"],
                    "sample_id": case["sample_id"],
                    "content_seed": case["content_seed"],
                    "anchor": anchor,
                    **row,
                }
            )
    layer_rows = []
    for anchor, metrics in statistics["layer_profiles"].items():
        for metric, rows in metrics.items():
            for row in rows:
                layer_rows.append({"anchor": anchor, "metric": metric, **row})
    for metric, rows in statistics["state_error_layer_profiles"].items():
        for row in rows:
            layer_rows.append(
                {"anchor": "shared_mapped_state", "metric": metric, **row}
            )
    analysis = {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "status": "complete",
        "protocol_sha256": e7.PROTOCOL_SHA256,
        "run_fingerprint": manifest["run_fingerprint"],
        "counts": {
            "cases": len(cases),
            "content_seed_counts": {
                str(seed): sum(int(case["content_seed"]) == seed for case in cases)
                for seed in e7.CONTENT_SEEDS
            },
            "query_anchors": len(e7.QUERY_ANCHORS),
            "layers_per_anchor": e7.EXPECTED_LAYERS,
            "heads_per_layer": e7.EXPECTED_QUERY_HEADS,
        },
        "chronology": {
            "designed_after_e6_outcomes_known": True,
            "axes_selected_after_e5_component_outcome": True,
            "conditional_same_case_mechanistic_followup": True,
            "selection_adjusted_confirmatory_inference": False,
            "e6_outcomes_used_to_select_layers_heads_cases_or_metrics": False,
            "all_90_e5_cases_all_24_layers_all_32_heads": True,
        },
        "statistics": {
            key: value for key, value in statistics.items() if key != "case_metrics"
        },
        "source_evidence": {
            "complete_environment_freeze_sha256": active_environment_freeze_sha256,
            "manifest": {
                "path": e7.public_evidence_path(raw_root, manifest_path),
                "sha256": canonicalized_sha256_file(manifest_path),
            },
            "completion": {
                "path": e7.public_evidence_path(raw_root, completion_path),
                "sha256": canonicalized_sha256_file(completion_path),
            },
            "case_evidence_canonical_sha256": e7.canonical_sha256(
                completion["case_evidence"]
            ),
        },
        "interpretation_limits": [
            "D_V/D_K is a realized operator-effect ratio for the observed relocation errors, not input-error-normalized intrinsic V sensitivity",
            "the directional C diagnostic is conditional and operational, not an independent selection-adjusted confirmation",
            "fixed-query counterfactuals are local operator diagnostics, not reachable model paths",
            "the same 90 E5 cases are reused, so E7 is not an independent sample replication",
            "boundary-only evidence does not establish the 64-token propagation mechanism",
            "SmolLM2 MHA evidence does not establish architecture-independent V dominance",
            "no repair, latency, memory, or quality-speed claim is supported",
        ],
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
    }
    e7.assert_public_payload(analysis)
    atomic_write_json(output_root / "analysis.json", analysis)
    atomic_write_csv(output_root / "case_rows.csv", case_rows)
    atomic_write_csv(output_root / "layer_rows.csv", layer_rows)
    return analysis


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path("results/raw/remote/e7/fixed_query_attention_v1"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("results/e7/fixed_query_attention_v1"),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    raw_root = e7.resolve_project_path(args.raw_root)
    output_root = e7.resolve_project_path(args.output_root)
    analysis = analyze(raw_root, output_root)
    print(
        json.dumps(
            {
                "action": "analyzed",
                "cases": analysis["counts"]["cases"],
                "output": str(output_root / "analysis.json"),
            }
        )
    )


if __name__ == "__main__":
    main()
