#!/usr/bin/env python3
"""Analyze the frozen A11 PIE dual-contract stages."""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


PROTOCOL_ID = "a11-pie-dual-contract-v1.1"
MANIFEST_SCHEMA = "a11-pie-dual-contract-manifest-v2"
CASE_SCHEMA = "a11-pie-dual-contract-case-v2"
STAGE2_GATE_SCHEMA = "a11-pie-stage2-gate-v2"
ANALYSIS_SCHEMA = "a11-pie-dual-contract-analysis-v2"
CONTROL_SCHEMA = "a11-pie-dual-contract-controls-v2"
INVOCATION_SCHEMA = "a11-pie-invocation-v2"
HORIZONS = (1, 4, 16, 64)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = PROJECT_ROOT / "experiments/pie_dual_contract/PROTOCOL.md"
SOURCE_DIR = PROJECT_ROOT / "experiments/pie_dual_contract"
COMPLETION_SCHEMA = "a11-pie-dual-contract-completion-v2"
V1_MANIFEST_SHA256 = "f65e9fe2f4b6a31288782b9e2c43a70ad99071462253791e3fbca151ce9400d7"
V1_CONTROLS_SHA256 = "e3a8a521e0286d03d47d691d76e7e92871b1454c8f5f8826ae49d72beff34fd9"
EXPECTED_EXCLUDED_RECEIPTS = [
    {
        "bytes": 165176,
        "content_loaded": False,
        "opaque_id": "released_kernel_reference_current_ids_v1.json",
        "sha256": "0a125c8e193dd525ec52a073c0f12cdb7c313450d63ca7ade6acded469bac59e",
    }
]
V11_MANIFEST_RELATIVE = Path("results/a11/pie_dual_contract_v1_1/manifest.json")
V11_RAW_RELATIVE = Path("results/a11/pie_dual_contract_v1_1/raw")
V11_ANALYSIS_RELATIVE = Path("results/a11/pie_dual_contract_v1_1/analysis")


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return payload


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as handle:
            temporary = handle.name
            handle.write(canonical_bytes(payload))
            handle.write(b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def valid_distribution_payload(payload: Any) -> bool:
    return bool(
        isinstance(payload, Mapping)
        and isinstance(payload.get("top1_agreement"), bool)
        and all(
            np.isfinite(float(payload.get(name, float("nan"))))
            for name in ("kl_reference_to_candidate", "js", "total_variation")
        )
    )


def valid_control_row(row: Mapping[str, Any], target_length: int) -> bool:
    repeatability = row.get("same_schedule_repeatability")
    endpoint_lengths = row.get("endpoint_cache_lengths")
    layers = row.get("layers")
    diagnostics = (
        "pf_schedule",
        "recipient_gold_author_boundary_schedule",
        "pie_released_vs_standard_boundary",
        "recipient_gold_author_vs_pie_released",
        "recipient_gold_standard_vs_pie_b1",
    )
    return bool(
        row.get("passed") is True
        and row.get("input_cache_unmodified") is True
        and row.get("finite_endpoint_logits") is True
        and isinstance(repeatability, Mapping)
        and set(repeatability)
        == {
            "pf_one_chunk_exact",
            "pf_split_exact",
            "pf_author_boundary_exact",
            "pf_suffix30_schedule_exact",
        }
        and all(value is True for value in repeatability.values())
        and isinstance(endpoint_lengths, Mapping)
        and endpoint_lengths
        and set(int(value) for value in endpoint_lengths.values()) == {target_length}
        and isinstance(layers, list)
        and layers
        and all(
            layer.get("prefix_k_exact") is True
            and layer.get("prefix_v_exact") is True
            and layer.get("suffix_k_exact") is True
            and layer.get("suffix_v_exact") is True
            and float(layer.get("suffix_k_max_abs", float("nan"))) == 0.0
            for layer in layers
        )
        and all(valid_distribution_payload(row.get(name)) for name in diagnostics)
    )


def validate_manifest(path: Path) -> dict[str, Any]:
    manifest = load_json(path)
    without = dict(manifest)
    fingerprint = without.pop("run_fingerprint", None)
    if (
        manifest.get("schema_version") != MANIFEST_SCHEMA
        or manifest.get("protocol_id") != PROTOCOL_ID
        or fingerprint != canonical_sha256(without)
    ):
        raise RuntimeError("invalid A11 manifest")
    protocol = manifest.get("protocol")
    if not isinstance(protocol, Mapping) or protocol.get("sha256") != canonicalized_sha256_file(
        PROTOCOL_PATH
    ):
        raise RuntimeError("A11 protocol changed after manifest preparation")
    source_hashes = manifest.get("source_hashes")
    if not isinstance(source_hashes, Mapping):
        raise RuntimeError("A11 source hashes are missing")
    for name, expected in source_hashes.items():
        source = SOURCE_DIR / str(name)
        if not source.is_file() or canonicalized_sha256_file(source) != expected:
            raise RuntimeError(f"A11 source changed after freeze: {name}")
    firewall = manifest.get("outcome_firewall")
    old_stop = (
        firewall.get("v1_0_control_stop") if isinstance(firewall, Mapping) else None
    )
    if (
        not isinstance(firewall, Mapping)
        or firewall.get("formal_model_forward_before_manifest") is not False
        or firewall.get("v1_1_model_forward_before_manifest") is not False
        or firewall.get("v1_0_control_forward_before_manifest") is not True
        or firewall.get("preexisting_e9_payload_loaded") is not False
        or firewall.get("excluded_result_receipts") != EXPECTED_EXCLUDED_RECEIPTS
        or not isinstance(old_stop, Mapping)
        or old_stop.get("manifest_sha256") != V1_MANIFEST_SHA256
        or old_stop.get("controls_sha256") != V1_CONTROLS_SHA256
    ):
        raise RuntimeError("A11 outcome firewall is not intact")
    execution = manifest.get("execution")
    if (
        not isinstance(execution, Mapping)
        or execution.get("timing_horizons") != list(HORIZONS)
        or execution.get("stage2_paths") != ["pf", "pie_released", "pie_b1"]
        or execution.get("stage3_paths") != ["pf", "suffix30"]
        or execution.get("timing_reference") != "one_chunk_target_prefix_pf"
        or execution.get("quality_anchors")
        != {
            "pie_released": "recipient_gold_author_boundary",
            "pie_b1": "recipient_gold_standard_boundary",
            "suffix30": "recipient_gold_suffix30_schedule",
        }
        or execution.get("manifest_relative_path") != str(V11_MANIFEST_RELATIVE)
        or execution.get("raw_output_relative_path") != str(V11_RAW_RELATIVE)
        or execution.get("analysis_output_relative_path") != str(V11_ANALYSIS_RELATIVE)
    ):
        raise RuntimeError("A11 frozen path or timing grid mismatch")
    return manifest


def validate_invocation_reference(
    root: Path,
    reference: Mapping[str, Any],
    expected_stage: str,
    manifest: Mapping[str, Any],
    manifest_sha256: str,
    formal_ordinal: int | None = None,
) -> dict[str, Any]:
    relative = Path(str(reference.get("relative_path", "")))
    if relative.is_absolute() or ".." in relative.parts:
        raise RuntimeError("invalid A11 invocation receipt path")
    path = (root / relative).resolve()
    if root.resolve() not in path.parents or not path.is_file():
        raise RuntimeError("missing A11 invocation receipt")
    if canonicalized_sha256_file(path) != reference.get("sha256"):
        raise RuntimeError("A11 invocation receipt hash mismatch")
    receipt = load_json(path)
    expected_runtime = manifest.get("execution", {}).get("expected_runtime")
    observed_runtime = receipt.get("runtime")
    runtime_matches = isinstance(expected_runtime, Mapping) and isinstance(
        observed_runtime, Mapping
    )
    if runtime_matches:
        runtime_matches = all(
            observed_runtime.get(key) == value
            for key, value in expected_runtime.items()
        )
    if (
        receipt.get("schema_version") != INVOCATION_SCHEMA
        or receipt.get("protocol_id") != PROTOCOL_ID
        or receipt.get("stage") != expected_stage
        or receipt.get("manifest_sha256") != manifest_sha256
        or receipt.get("run_fingerprint") != manifest["run_fingerprint"]
        or receipt.get("gpu_preflight", {}).get("external_target_compute_processes")
        != []
        or not runtime_matches
    ):
        raise RuntimeError("invalid A11 invocation receipt")
    ordinal_range = receipt.get("ordinal_range")
    if not isinstance(ordinal_range, list) or len(ordinal_range) != 2:
        raise RuntimeError("invalid A11 invocation ordinal range")
    if formal_ordinal is not None:
        start = int(ordinal_range[0])
        stop = (
            len(manifest["selection"]["formal_cases"])
            if ordinal_range[1] is None
            else int(ordinal_range[1])
        )
        if not start <= formal_ordinal < stop:
            raise RuntimeError("A11 case lies outside its invocation range")
    return receipt


def expected_timing_orders(
    descriptor: Mapping[str, Any], stage: str
) -> Sequence[Sequence[str]]:
    key = "timing_orders_stage2" if stage == "stage2" else "timing_orders_suffix30"
    orders = descriptor.get(key)
    if not isinstance(orders, list):
        raise RuntimeError(f"missing frozen A11 timing order: {key}")
    return orders


def valid_closed_loop_payload(
    payload: Any, reference_hash: str, candidate_hash: str
) -> bool:
    if not isinstance(payload, Mapping):
        return False
    equal = payload.get("equal_by_step")
    em = payload.get("em")
    if (
        not isinstance(equal, list)
        or len(equal) != 64
        or not all(isinstance(value, bool) for value in equal)
        or not isinstance(em, Mapping)
        or set(em) != {str(h) for h in HORIZONS}
        or payload.get("reference_tokens_sha256") != reference_hash
        or payload.get("candidate_tokens_sha256") != candidate_hash
    ):
        return False
    expected_first = next(
        (index + 1 for index, same in enumerate(equal) if not same), None
    )
    return bool(
        all(bool(em[str(h)]) == all(equal[:h]) for h in HORIZONS)
        and payload.get("first_mismatch") == expected_first
        and float(payload.get("token_agreement", float("nan")))
        == sum(equal) / len(equal)
    )


def validate_case_payload(
    root: Path,
    row: Mapping[str, Any],
    descriptor: Mapping[str, Any],
    stage: str,
    manifest: Mapping[str, Any],
    manifest_sha256: str,
) -> None:
    expected_paths = (
        list(manifest["execution"]["stage2_paths"])
        if stage == "stage2"
        else list(manifest["execution"]["stage3_paths"])
    )
    if (
        row.get("schema_version") != CASE_SCHEMA
        or row.get("protocol_id") != PROTOCOL_ID
        or row.get("stage") != stage
        or row.get("manifest_sha256") != manifest_sha256
        or row.get("run_fingerprint") != manifest["run_fingerprint"]
        or row.get("case_fingerprint") != canonical_sha256(descriptor)
        or int(row.get("formal_ordinal", -1)) != int(descriptor["formal_ordinal"])
        or int(row.get("dataset_index", -1)) != int(descriptor["dataset_index"])
        or row.get("gpu_post_case", {}).get("external_target_compute_processes") != []
    ):
        raise RuntimeError("invalid A11 case identity or GPU receipt")
    validate_invocation_reference(
        root,
        row.get("invocation_receipt", {}),
        expected_stage=stage,
        manifest=manifest,
        manifest_sha256=manifest_sha256,
        formal_ordinal=int(descriptor["formal_ordinal"]),
    )

    quality_paths = row.get("quality", {}).get("paths", {})
    if set(quality_paths) != set(expected_paths):
        raise RuntimeError("A11 quality path set does not match the manifest")
    orders = expected_timing_orders(descriptor, stage)
    expected_rows = [
        (repeat, path, list(order))
        for repeat, order in enumerate(orders)
        for path in order
    ]
    timing = row.get("timing")
    if not isinstance(timing, list) or len(timing) != len(expected_rows):
        raise RuntimeError("A11 timing repeat count mismatch")
    for observed, (repeat, path, order) in zip(timing, expected_rows, strict=True):
        if (
            observed.get("repeat") != repeat
            or observed.get("path") != path
            or observed.get("order") != order
        ):
            raise RuntimeError("A11 timing order mismatch")
        if path == "suffix30":
            expected_k = max(
                1, math.ceil(0.30 * int(descriptor["unchanged_suffix_length"]))
            )
            if int(observed.get("forwarded_suffix_tokens", -1)) != expected_k:
                raise RuntimeError("A11 suffix30 timing budget mismatch")
        numeric_fields = ["update_cuda_ms", "endpoint_cuda_ms"] + [
            f"task_h{h}_cuda_ms" for h in HORIZONS
        ]
        if any(
            not np.isfinite(float(observed.get(field, float("nan"))))
            or float(observed[field]) <= 0
            for field in numeric_fields
        ):
            raise RuntimeError("A11 timing contains a non-positive value")
        cumulative = [
            float(observed["update_cuda_ms"]),
            float(observed["endpoint_cuda_ms"]),
            *[float(observed[f"task_h{h}_cuda_ms"]) for h in HORIZONS],
        ]
        if any(right < left for left, right in zip(cumulative, cumulative[1:])):
            raise RuntimeError("A11 cumulative timing fields are not monotone")
        quality_row = quality_paths[path]
        if observed.get("generated_sha256") != quality_row.get(
            "generated_tokens_sha256"
        ):
            raise RuntimeError("A11 timing/quality H64 hash mismatch")
        for horizon in HORIZONS:
            if observed.get(f"generated_h{horizon}_sha256") != quality_row.get(
                "generated_prefix_sha256", {}
            ).get(str(horizon)):
                raise RuntimeError("A11 timing/quality prefix hash mismatch")

    for path in expected_paths:
        quality_row = quality_paths[path]
        original = quality_row.get("original_line", {})
        if (
            not isinstance(original.get("em"), bool)
            or not np.isfinite(float(original.get("edit_similarity", float("nan"))))
            or not 0.0 <= float(original["edit_similarity"]) <= 100.0
        ):
            raise RuntimeError("invalid A11 released-contract metric payload")
        if path == "pf":
            continue
        candidate = quality_row
        if path == "suffix30":
            expected_k = max(
                1, math.ceil(0.30 * int(descriptor["unchanged_suffix_length"]))
            )
            if int(candidate.get("forwarded_suffix_tokens", -1)) != expected_k:
                raise RuntimeError("A11 suffix30 quality budget mismatch")
        expected_anchor = {
            "pie_released": "recipient_gold_author_boundary",
            "pie_b1": "recipient_gold_standard_boundary",
            "suffix30": "recipient_gold_suffix30_schedule",
        }[path]
        anchor = candidate.get("quality_anchor", {})
        aligned_payload = candidate.get("aligned", {})
        if (
            anchor.get("name") != expected_anchor
            or not isinstance(anchor.get("generated_tokens_sha256"), str)
            or aligned_payload.get("reference_trajectory_sha256")
            != anchor.get("generated_tokens_sha256")
        ):
            raise RuntimeError("invalid A11 schedule-matched quality anchor")
        steps = aligned_payload.get("steps", [])
        closed = candidate.get("closed_loop", {})
        if len(steps) != 64:
            raise RuntimeError("A11 aligned trajectory length mismatch")
        for expected_step, step in enumerate(steps, start=1):
            if (
                step.get("step") != expected_step
                or not isinstance(step.get("top1_agreement"), bool)
                or any(
                    not np.isfinite(float(step.get(metric, float("nan"))))
                    for metric in (
                        "kl_reference_to_candidate",
                        "js",
                        "total_variation",
                    )
                )
            ):
                raise RuntimeError("invalid A11 aligned metric payload")
        if not valid_closed_loop_payload(
            closed,
            str(anchor["generated_tokens_sha256"]),
            str(candidate.get("generated_tokens_sha256")),
        ):
            raise RuntimeError("invalid A11 closed-loop payload")
        sensitivity = candidate.get("anchor_vs_one_chunk_pf", {})
        immediate = sensitivity.get("immediate", {})
        sensitivity_closed = sensitivity.get("closed_loop", {})
        if not valid_distribution_payload(immediate) or not valid_closed_loop_payload(
            sensitivity_closed,
            str(quality_paths["pf"].get("generated_tokens_sha256")),
            str(anchor["generated_tokens_sha256"]),
        ):
            raise RuntimeError("invalid A11 PF schedule-sensitivity payload")


def load_cases(
    root: Path,
    stage: str,
    manifest: Mapping[str, Any],
    manifest_sha256: str,
) -> list[dict[str, Any]]:
    rows = []
    for descriptor in manifest["selection"]["formal_cases"]:
        path = (
            root / stage / "cases" / f"case-{int(descriptor['dataset_index']):05d}.json"
        )
        if not path.is_file():
            raise RuntimeError(f"missing A11 {stage} case: {path}")
        row = load_json(path)
        validate_case_payload(root, row, descriptor, stage, manifest, manifest_sha256)
        rows.append(row)
    rows.sort(key=lambda row: int(row["formal_ordinal"]))
    return rows


def stage_evidence(
    root: Path,
    stage: str,
    manifest: Mapping[str, Any],
    manifest_sha256: str,
) -> dict[str, Any]:
    formal = manifest["selection"]["formal_cases"]
    case_receipts = []
    for descriptor in formal:
        path = (
            root / stage / "cases" / f"case-{int(descriptor['dataset_index']):05d}.json"
        )
        if not path.is_file():
            raise RuntimeError(f"missing A11 {stage} case evidence")
        case_receipts.append(
            {
                "formal_ordinal": int(descriptor["formal_ordinal"]),
                "dataset_index": int(descriptor["dataset_index"]),
                "sha256": canonicalized_sha256_file(path),
            }
        )
    completion_path = root / stage / f"completion-000-{len(formal):03d}.json"
    completion = load_json(completion_path)
    digest = canonical_sha256(case_receipts)
    controls_sha = canonicalized_sha256_file(root / "controls.json")
    if (
        completion.get("schema_version") != COMPLETION_SCHEMA
        or completion.get("protocol_id") != PROTOCOL_ID
        or completion.get("stage") != stage
        or completion.get("manifest_sha256") != manifest_sha256
        or completion.get("run_fingerprint") != manifest["run_fingerprint"]
        or completion.get("range") != [0, len(formal)]
        or completion.get("expected_cases") != len(formal)
        or completion.get("complete") is not True
        or completion.get("completed_cases") != len(formal)
        or completion.get("ordered_case_files_sha256") != digest
        or completion.get("case_receipts") != case_receipts
        or completion.get("control_receipt_sha256") != controls_sha
        or completion.get("gpu_postflight", {}).get("external_target_compute_processes")
        != []
    ):
        raise RuntimeError(f"invalid A11 {stage} completion receipt")
    invocation = validate_invocation_reference(
        root,
        completion.get("invocation_receipt", {}),
        expected_stage=stage,
        manifest=manifest,
        manifest_sha256=manifest_sha256,
    )
    invocation_range = invocation.get("ordinal_range")
    normalized_invocation_range = [
        int(invocation_range[0]),
        len(formal) if invocation_range[1] is None else int(invocation_range[1]),
    ]
    if normalized_invocation_range != completion["range"]:
        raise RuntimeError("A11 completion/invocation range mismatch")
    return {
        "control_receipt_sha256": controls_sha,
        "completion_receipt_sha256": canonicalized_sha256_file(completion_path),
        "ordered_case_files_sha256": digest,
        "case_count": len(formal),
    }


def validate_controls(
    root: Path, manifest: Mapping[str, Any], manifest_sha256: str
) -> None:
    controls = load_json(root / "controls.json")
    expected_cases = [
        {
            "dataset_index": int(descriptor["dataset_index"]),
            "case_fingerprint": canonical_sha256(descriptor),
        }
        for descriptor in manifest["selection"]["control_cases"]
    ]
    observed_cases = [
        {
            "dataset_index": int(row.get("dataset_index", -1)),
            "case_fingerprint": row.get("case_fingerprint"),
        }
        for row in controls.get("cases", [])
    ]
    if (
        controls.get("schema_version") != CONTROL_SCHEMA
        or controls.get("protocol_id") != PROTOCOL_ID
        or controls.get("manifest_sha256") != manifest_sha256
        or controls.get("run_fingerprint") != manifest["run_fingerprint"]
        or controls.get("passed") is not True
        or len(controls.get("cases", [])) != len(manifest["selection"]["control_cases"])
        or observed_cases != expected_cases
        or not all(
            valid_control_row(row, int(descriptor["prompt_length"]))
            for row, descriptor in zip(
                controls.get("cases", []),
                manifest["selection"]["control_cases"],
                strict=True,
            )
        )
        or controls.get("gpu_postflight", {}).get("external_target_compute_processes")
        != []
    ):
        raise RuntimeError("invalid A11 controls receipt")
    validate_invocation_reference(
        root,
        controls.get("invocation_receipt", {}),
        expected_stage="controls",
        manifest=manifest,
        manifest_sha256=manifest_sha256,
    )


def bootstrap_indices(n: int, resamples: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(resamples, n), endpoint=False)


def percentile_interval(samples: np.ndarray, level: float = 0.95) -> list[float]:
    alpha = (1.0 - level) / 2.0
    return [float(np.quantile(samples, alpha)), float(np.quantile(samples, 1 - alpha))]


def mean_summary(values: Sequence[float], indices: np.ndarray) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    boots = array[indices].mean(axis=1)
    return {
        "mean": float(array.mean()),
        "ci95": percentile_interval(boots),
        "bootstrap_means": boots,
    }


def log_ratio_summary(
    numerator: Sequence[float], denominator: Sequence[float], indices: np.ndarray
) -> dict[str, Any]:
    left = np.asarray(numerator, dtype=np.float64)
    right = np.asarray(denominator, dtype=np.float64)
    if np.any(left <= 0) or np.any(right <= 0):
        raise RuntimeError("latency ratios require positive observations")
    logs = np.log(left / right)
    boots = np.exp(logs[indices].mean(axis=1))
    point = float(np.exp(logs.mean()))
    return {
        "geometric_mean_ratio": point,
        "ci95": percentile_interval(boots),
        "bootstrap_ratios": boots,
    }


def median_timing(case: Mapping[str, Any], path: str, field: str) -> float:
    values = [float(row[field]) for row in case["timing"] if row.get("path") == path]
    if not values:
        raise RuntimeError(f"missing timing {path}/{field}")
    return float(statistics.median(values))


def aligned_case_loss(case: Mapping[str, Any], path: str, horizon: int) -> float:
    steps = case["quality"]["paths"][path]["aligned"]["steps"]
    if len(steps) != 64:
        raise RuntimeError("aligned trajectory length mismatch")
    return 1.0 - float(
        np.mean([bool(row["top1_agreement"]) for row in steps[:horizon]])
    )


def aligned_metric_mean(
    case: Mapping[str, Any], path: str, metric: str, horizon: int
) -> float:
    steps = case["quality"]["paths"][path]["aligned"]["steps"]
    return float(np.mean([float(row[metric]) for row in steps[:horizon]]))


def simultaneous_bounds(
    arrays: Mapping[str, np.ndarray],
    indices: np.ndarray,
    *,
    side: str,
    level: float = 0.95,
) -> dict[str, float]:
    """Studentized one-sided bootstrap max-T bounds for paired case means."""

    if side not in {"upper", "lower"}:
        raise ValueError("side must be upper or lower")
    points: dict[str, float] = {}
    ses: dict[str, float] = {}
    boot_means: dict[str, np.ndarray] = {}
    for name, raw in arrays.items():
        values = np.asarray(raw, dtype=np.float64)
        point = float(values.mean())
        boots = values[indices].mean(axis=1)
        se = float(np.std(boots, ddof=1))
        points[name] = point
        ses[name] = se
        boot_means[name] = boots
    standardized = []
    for name in arrays:
        se = ses[name]
        if se == 0:
            standardized.append(np.zeros(indices.shape[0], dtype=np.float64))
        elif side == "upper":
            standardized.append((boot_means[name] - points[name]) / se)
        else:
            standardized.append((points[name] - boot_means[name]) / se)
    maxima = np.max(np.stack(standardized, axis=1), axis=1)
    critical = float(np.quantile(maxima, level))
    if side == "upper":
        return {name: points[name] + critical * ses[name] for name in arrays}
    return {name: points[name] - critical * ses[name] for name in arrays}


def compact_mean_summary(
    values: Sequence[float], indices: np.ndarray, *, scale: float = 1.0
) -> dict[str, Any]:
    result = mean_summary(values, indices)
    return {
        "mean": scale * float(result["mean"]),
        "ci95": [scale * float(value) for value in result["ci95"]],
    }


def compact_ratio_summary(
    numerator: Sequence[float], denominator: Sequence[float], indices: np.ndarray
) -> dict[str, Any]:
    result = log_ratio_summary(numerator, denominator, indices)
    return {
        "geometric_mean_ratio": float(result["geometric_mean_ratio"]),
        "ci95": [float(value) for value in result["ci95"]],
    }


def savings_consumed_summary(
    pf_update: Sequence[float],
    candidate_update: Sequence[float],
    pf_task: Sequence[float],
    candidate_task: Sequence[float],
    indices: np.ndarray,
) -> dict[str, Any]:
    update_savings = np.asarray(pf_update) - np.asarray(candidate_update)
    task_savings = np.asarray(pf_task) - np.asarray(candidate_task)
    point_denominator = float(update_savings.mean())
    if point_denominator <= 0:
        return {"defined": False, "reason": "mean update-only saving is non-positive"}
    boot_denominator = update_savings[indices].mean(axis=1)
    boot_numerator = task_savings[indices].mean(axis=1)
    valid = boot_denominator > 0
    if not np.any(valid):
        return {
            "defined": True,
            "fraction": 1.0 - float(task_savings.mean()) / point_denominator,
            "ci95": None,
            "valid_bootstrap_fraction": 0.0,
        }
    fractions = 1.0 - boot_numerator[valid] / boot_denominator[valid]
    return {
        "defined": True,
        "fraction": 1.0 - float(task_savings.mean()) / point_denominator,
        "ci95": percentile_interval(fractions),
        "valid_bootstrap_fraction": float(valid.mean()),
    }


def build_candidate_families(
    candidates: Mapping[str, Sequence[Mapping[str, Any]]],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    loss_arrays: dict[str, np.ndarray] = {}
    latency_arrays: dict[str, np.ndarray] = {}
    for path, cases in candidates.items():
        for horizon in HORIZONS:
            key = f"{path}_h{horizon}"
            loss_arrays[key] = np.asarray(
                [aligned_case_loss(case, path, horizon) for case in cases],
                dtype=np.float64,
            )
            pf_task = np.asarray(
                [
                    median_timing(case, "pf", f"task_h{horizon}_cuda_ms")
                    for case in cases
                ],
                dtype=np.float64,
            )
            candidate_task = np.asarray(
                [
                    median_timing(case, path, f"task_h{horizon}_cuda_ms")
                    for case in cases
                ],
                dtype=np.float64,
            )
            latency_arrays[key] = pf_task - candidate_task
    return loss_arrays, latency_arrays


def candidate_contract_summary(
    *,
    path: str,
    cases: Sequence[Mapping[str, Any]],
    indices: np.ndarray,
    losses: Mapping[str, np.ndarray],
    loss_upper: Mapping[str, float],
    latency: Mapping[str, np.ndarray],
    latency_lower: Mapping[str, float],
) -> dict[str, Any]:
    pf_update = [median_timing(case, "pf", "update_cuda_ms") for case in cases]
    candidate_update = [median_timing(case, path, "update_cuda_ms") for case in cases]
    pf_endpoint = [median_timing(case, "pf", "endpoint_cuda_ms") for case in cases]
    candidate_endpoint = [
        median_timing(case, path, "endpoint_cuda_ms") for case in cases
    ]

    immediate: dict[str, Any] = {}
    first_steps = [
        case["quality"]["paths"][path]["aligned"]["steps"][0] for case in cases
    ]
    for metric in ("kl_reference_to_candidate", "js", "total_variation"):
        immediate[metric] = compact_mean_summary(
            [float(step[metric]) for step in first_steps], indices
        )
    immediate["top1_agreement"] = compact_mean_summary(
        [float(step["top1_agreement"]) for step in first_steps], indices
    )

    by_horizon: dict[str, Any] = {}
    for horizon in HORIZONS:
        key = f"{path}_h{horizon}"
        pf_task = [
            median_timing(case, "pf", f"task_h{horizon}_cuda_ms") for case in cases
        ]
        candidate_task = [
            median_timing(case, path, f"task_h{horizon}_cuda_ms") for case in cases
        ]
        em = [
            float(case["quality"]["paths"][path]["closed_loop"]["em"][str(horizon)])
            for case in cases
        ]
        token_agreement = [
            float(
                np.mean(
                    case["quality"]["paths"][path]["closed_loop"]["equal_by_step"][
                        :horizon
                    ]
                )
            )
            for case in cases
        ]
        open_loop = {
            "top1_loss_pp": {
                **compact_mean_summary(losses[key], indices, scale=100.0),
                "simultaneous_upper95": 100.0 * float(loss_upper[key]),
            }
        }
        for metric in ("kl_reference_to_candidate", "js", "total_variation"):
            open_loop[metric] = compact_mean_summary(
                [aligned_metric_mean(case, path, metric, horizon) for case in cases],
                indices,
            )
        by_horizon[str(horizon)] = {
            "open_loop": open_loop,
            "greedy_em": compact_mean_summary(em, indices),
            "greedy_token_agreement": compact_mean_summary(token_agreement, indices),
            "timing": {
                "pf_cuda_ms": compact_mean_summary(pf_task, indices),
                "candidate_cuda_ms": compact_mean_summary(candidate_task, indices),
                "pf_minus_candidate_cuda_ms": {
                    **compact_mean_summary(latency[key], indices),
                    "simultaneous_lower95": float(latency_lower[key]),
                },
                "pf_over_candidate": compact_ratio_summary(
                    pf_task, candidate_task, indices
                ),
                "update_saving_consumed": savings_consumed_summary(
                    pf_update,
                    candidate_update,
                    pf_task,
                    candidate_task,
                    indices,
                ),
            },
        }

    h64_key = f"{path}_h64"
    h64_em = by_horizon["64"]["greedy_em"]["mean"]
    h64_ratio = by_horizon["64"]["timing"]["pf_over_candidate"]
    quality_checks = {
        "h64_loss_point_le_1pp": 100.0 * float(losses[h64_key].mean()) <= 1.0,
        "h64_simultaneous_upper_le_1pp": 100.0 * float(loss_upper[h64_key]) <= 1.0,
        "em64_ge_95pct": float(h64_em) >= 0.95,
    }
    speed_checks = {
        "task_difference_point_positive": float(latency[h64_key].mean()) > 0,
        "task_difference_simultaneous_lower_positive": float(latency_lower[h64_key])
        > 0,
        "task_ratio_lower_gt_1": float(h64_ratio["ci95"][0]) > 1.0,
    }
    first_mismatch = [
        case["quality"]["paths"][path]["closed_loop"]["first_mismatch"]
        for case in cases
    ]
    mismatch_histogram = {
        str(step): sum(value == step for value in first_mismatch)
        for step in range(1, 65)
        if any(value == step for value in first_mismatch)
    }
    anchor_names = {
        str(case["quality"]["paths"][path]["quality_anchor"]["name"]) for case in cases
    }
    if len(anchor_names) != 1:
        raise RuntimeError("A11 candidate has inconsistent quality anchors")
    sensitivity_first = [
        case["quality"]["paths"][path]["anchor_vs_one_chunk_pf"]["immediate"]
        for case in cases
    ]
    schedule_sensitivity = {
        "immediate_top1_agreement": compact_mean_summary(
            [float(row["top1_agreement"]) for row in sensitivity_first], indices
        ),
        "immediate_total_variation": compact_mean_summary(
            [float(row["total_variation"]) for row in sensitivity_first], indices
        ),
        "greedy_em": {
            str(horizon): compact_mean_summary(
                [
                    float(
                        case["quality"]["paths"][path]["anchor_vs_one_chunk_pf"][
                            "closed_loop"
                        ]["em"][str(horizon)]
                    )
                    for case in cases
                ],
                indices,
            )
            for horizon in HORIZONS
        },
    }
    return {
        "quality_reference": anchor_names.pop(),
        "timing_reference": "one_chunk_target_prefix_pf",
        "anchor_vs_one_chunk_pf": schedule_sensitivity,
        "immediate": immediate,
        "original_line": {
            "em": compact_mean_summary(
                [
                    float(case["quality"]["paths"][path]["original_line"]["em"])
                    for case in cases
                ],
                indices,
            ),
            "edit_similarity": compact_mean_summary(
                [
                    float(
                        case["quality"]["paths"][path]["original_line"][
                            "edit_similarity"
                        ]
                    )
                    for case in cases
                ],
                indices,
            ),
        },
        "update_timing": {
            "pf_cuda_ms": compact_mean_summary(pf_update, indices),
            "candidate_cuda_ms": compact_mean_summary(candidate_update, indices),
            "pf_over_candidate": compact_ratio_summary(
                pf_update, candidate_update, indices
            ),
        },
        "endpoint_timing": {
            "pf_cuda_ms": compact_mean_summary(pf_endpoint, indices),
            "candidate_cuda_ms": compact_mean_summary(candidate_endpoint, indices),
            "pf_minus_candidate_cuda_ms": compact_mean_summary(
                np.asarray(pf_endpoint) - np.asarray(candidate_endpoint), indices
            ),
            "pf_over_candidate": compact_ratio_summary(
                pf_endpoint, candidate_endpoint, indices
            ),
        },
        "by_horizon": by_horizon,
        "first_mismatch": {
            "none": sum(value is None for value in first_mismatch),
            "histogram": mismatch_histogram,
        },
        "quality_gate_checks": quality_checks,
        "speed_gate_checks": speed_checks,
        "quality_pass": all(quality_checks.values()),
        "speed_pass": all(speed_checks.values()),
        "joint_pass": all(quality_checks.values()) and all(speed_checks.values()),
    }


def stage2_analysis(
    cases: Sequence[Mapping[str, Any]], manifest: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    n = len(cases)
    resamples = int(manifest["execution"]["bootstrap_resamples"])
    seed = int(manifest["execution"]["analysis_seed"])
    indices = bootstrap_indices(n, resamples, seed)

    pf_em = np.asarray(
        [float(case["quality"]["paths"]["pf"]["original_line"]["em"]) for case in cases]
    )
    released_em = np.asarray(
        [
            float(case["quality"]["paths"]["pie_released"]["original_line"]["em"])
            for case in cases
        ]
    )
    pf_es = np.asarray(
        [
            float(case["quality"]["paths"]["pf"]["original_line"]["edit_similarity"])
            for case in cases
        ]
    )
    released_es = np.asarray(
        [
            float(
                case["quality"]["paths"]["pie_released"]["original_line"][
                    "edit_similarity"
                ]
            )
            for case in cases
        ]
    )
    em_diff = 100.0 * (pf_em - released_em)
    es_diff = pf_es - released_es
    em_boot = em_diff[indices].mean(axis=1)
    es_boot = es_diff[indices].mean(axis=1)
    em_upper = float(np.quantile(em_boot, 0.975))
    es_upper = float(np.quantile(es_boot, 0.975))

    pf_update = [median_timing(case, "pf", "update_cuda_ms") for case in cases]
    released_update = [
        median_timing(case, "pie_released", "update_cuda_ms") for case in cases
    ]
    update_ratio = compact_ratio_summary(pf_update, released_update, indices)
    update_reduction = 1.0 - 1.0 / update_ratio["geometric_mean_ratio"]
    original_gate = {
        "em_point_le_1pp": float(em_diff.mean()) <= 1.0,
        "em_adjusted_upper_le_2pp": em_upper <= 2.0,
        "es_point_le_1": float(es_diff.mean()) <= 1.0,
        "es_adjusted_upper_le_2": es_upper <= 2.0,
        "update_ratio_lower_gt_1": float(update_ratio["ci95"][0]) > 1.0,
        "update_reduction_ge_50pct": update_reduction >= 0.50,
    }
    original_pass = all(original_gate.values())

    candidates = {path: cases for path in ("pie_released", "pie_b1")}
    losses, latency = build_candidate_families(candidates)
    loss_upper = simultaneous_bounds(losses, indices, side="upper")
    latency_lower = simultaneous_bounds(latency, indices, side="lower")
    matched_paths = {
        path: candidate_contract_summary(
            path=path,
            cases=cases,
            indices=indices,
            losses=losses,
            loss_upper=loss_upper,
            latency=latency,
            latency_lower=latency_lower,
        )
        for path in candidates
    }
    analysis = {
        "released_contract": {
            "path": "pie_released",
            "pf_em_percent": 100.0 * float(pf_em.mean()),
            "pie_em_percent": 100.0 * float(released_em.mean()),
            "pf_minus_pie_em_pp": compact_mean_summary(em_diff, indices),
            "pf_minus_pie_em_adjusted_upper95_pp": em_upper,
            "pf_es": float(pf_es.mean()),
            "pie_es": float(released_es.mean()),
            "pf_minus_pie_es": compact_mean_summary(es_diff, indices),
            "pf_minus_pie_es_adjusted_upper95": es_upper,
            "pf_over_pie_update": update_ratio,
            "pie_update_cost_reduction": update_reduction,
            "gate_checks": original_gate,
            "pass": original_pass,
        },
        "matched_contract": {
            "primary_path": "pie_b1",
            "released_boundary_path_is_diagnostic": True,
            "paths": matched_paths,
            "positive_operating_point_present": matched_paths["pie_b1"]["joint_pass"],
        },
    }
    gate = {
        "schema_version": STAGE2_GATE_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "manifest_sha256": None,
        "run_fingerprint": manifest["run_fingerprint"],
        "released_contract_pass": original_pass,
        "checks": original_gate,
    }
    case_rows = []
    for case in cases:
        case_rows.append(
            {
                "formal_ordinal": int(case["formal_ordinal"]),
                "dataset_index": int(case["dataset_index"]),
                "prompt_length": int(case["prompt_length"]),
                "inserted_length": int(case["inserted_length"]),
                "unchanged_suffix_length": int(case["unchanged_suffix_length"]),
                "pf_em": int(case["quality"]["paths"]["pf"]["original_line"]["em"]),
                "released_em": int(
                    case["quality"]["paths"]["pie_released"]["original_line"]["em"]
                ),
                "b1_em": int(case["quality"]["paths"]["pie_b1"]["original_line"]["em"]),
                "released_h64_top1_loss": aligned_case_loss(case, "pie_released", 64),
                "b1_h64_top1_loss": aligned_case_loss(case, "pie_b1", 64),
                "released_em64": int(
                    case["quality"]["paths"]["pie_released"]["closed_loop"]["em"]["64"]
                ),
                "b1_em64": int(
                    case["quality"]["paths"]["pie_b1"]["closed_loop"]["em"]["64"]
                ),
                "pf_update_ms": median_timing(case, "pf", "update_cuda_ms"),
                "released_update_ms": median_timing(
                    case, "pie_released", "update_cuda_ms"
                ),
                "b1_task_h64_ms": median_timing(case, "pie_b1", "task_h64_cuda_ms"),
                "pf_task_h64_ms": median_timing(case, "pf", "task_h64_cuda_ms"),
            }
        )
    return analysis, gate, case_rows


def final_analysis(
    stage2_cases: Sequence[Mapping[str, Any]],
    suffix_cases: Sequence[Mapping[str, Any]],
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    n = len(stage2_cases)
    if len(suffix_cases) != n:
        raise RuntimeError("A11 stage case-count mismatch")
    for left, right in zip(stage2_cases, suffix_cases, strict=True):
        if (
            left["formal_ordinal"] != right["formal_ordinal"]
            or left["dataset_index"] != right["dataset_index"]
            or left["case_fingerprint"] != right["case_fingerprint"]
        ):
            raise RuntimeError("A11 Stage 2/3 case identity mismatch")
        if (
            left["quality"].get("label_sha256") != right["quality"].get("label_sha256")
            or left["quality"]["paths"]["pf"] != right["quality"]["paths"]["pf"]
        ):
            raise RuntimeError("A11 Stage 2/3 PF control mismatch")
    resamples = int(manifest["execution"]["bootstrap_resamples"])
    seed = int(manifest["execution"]["analysis_seed"])
    indices = bootstrap_indices(n, resamples, seed)
    candidates: dict[str, Sequence[Mapping[str, Any]]] = {
        "pie_released": stage2_cases,
        "pie_b1": stage2_cases,
        "suffix30": suffix_cases,
    }
    losses, latency = build_candidate_families(candidates)
    upper = simultaneous_bounds(losses, indices, side="upper")
    lower = simultaneous_bounds(latency, indices, side="lower")
    path_results = {
        path: candidate_contract_summary(
            path=path,
            cases=cases,
            indices=indices,
            losses=losses,
            loss_upper=upper,
            latency=latency,
            latency_lower=lower,
        )
        for path, cases in candidates.items()
    }
    return {
        "paths": path_results,
        "positive_operating_point_present": any(
            path_results[path]["joint_pass"] for path in ("pie_b1", "suffix30")
        ),
    }


def write_case_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise RuntimeError("no A11 case rows")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--stage", choices=("stage2", "final"), required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest_path = args.manifest.resolve()
    raw_root = args.raw_root.resolve()
    output = args.output_dir.resolve()
    if manifest_path != (PROJECT_ROOT / V11_MANIFEST_RELATIVE).resolve():
        raise RuntimeError("A11 v1.1 manifest path is not the frozen isolated path")
    if raw_root != (PROJECT_ROOT / V11_RAW_RELATIVE).resolve():
        raise RuntimeError("A11 v1.1 raw root is not the frozen isolated path")
    if output != (PROJECT_ROOT / V11_ANALYSIS_RELATIVE).resolve():
        raise RuntimeError("A11 v1.1 analysis path is not the frozen isolated path")
    manifest = validate_manifest(manifest_path)
    manifest_sha256 = canonicalized_sha256_file(manifest_path)
    output.mkdir(parents=True, exist_ok=True)
    validate_controls(raw_root, manifest, manifest_sha256)
    stage2_cases = load_cases(raw_root, "stage2", manifest, manifest_sha256)
    stage2_evidence = stage_evidence(raw_root, "stage2", manifest, manifest_sha256)
    stage2, gate, case_rows = stage2_analysis(stage2_cases, manifest)
    gate["manifest_sha256"] = manifest_sha256
    gate["analyzer_sha256"] = canonicalized_sha256_file(Path(__file__).resolve())
    gate["stage2_evidence"] = stage2_evidence
    analysis: dict[str, Any] = {
        "schema_version": ANALYSIS_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "manifest_sha256": manifest_sha256,
        "run_fingerprint": manifest["run_fingerprint"],
        "formal_cases": len(stage2_cases),
        "stage2_evidence": stage2_evidence,
        "stage2": stage2,
    }
    if args.stage == "stage2":
        analysis_path = output / "analysis-stage2.json"
        atomic_json(analysis_path, analysis)
        gate["stage2_analysis_sha256"] = canonicalized_sha256_file(analysis_path)
        atomic_json(output / "stage2-gate.json", gate)
    else:
        if gate["released_contract_pass"] is not True:
            raise RuntimeError(
                "final A11 analysis is forbidden after a failed Stage 2 gate"
            )
        stage2_analysis_path = output / "analysis-stage2.json"
        existing_stage2_analysis = load_json(stage2_analysis_path)
        if (
            existing_stage2_analysis.get("schema_version") != ANALYSIS_SCHEMA
            or existing_stage2_analysis.get("manifest_sha256") != manifest_sha256
            or existing_stage2_analysis.get("run_fingerprint")
            != manifest["run_fingerprint"]
            or existing_stage2_analysis.get("stage2_evidence") != stage2_evidence
            or existing_stage2_analysis.get("stage2") != stage2
        ):
            raise RuntimeError("existing A11 Stage 2 analysis is not current")
        gate["stage2_analysis_sha256"] = canonicalized_sha256_file(stage2_analysis_path)
        existing_gate_path = output / "stage2-gate.json"
        existing_gate = load_json(existing_gate_path)
        if existing_gate != gate:
            raise RuntimeError("existing A11 Stage 2 gate is not current")
        expected_gate_sha = canonicalized_sha256_file(existing_gate_path)
        suffix_cases = load_cases(raw_root, "suffix30", manifest, manifest_sha256)
        suffix_evidence = stage_evidence(
            raw_root, "suffix30", manifest, manifest_sha256
        )
        if any(
            case.get("gate_receipt_sha256") != expected_gate_sha
            for case in suffix_cases
        ):
            raise RuntimeError("A11 suffix cases are not bound to the Stage 2 gate")
        suffix_completion = load_json(
            raw_root / "suffix30" / f"completion-000-{len(suffix_cases):03d}.json"
        )
        if suffix_completion.get("gate_receipt_sha256") != expected_gate_sha:
            raise RuntimeError("A11 suffix completion is not bound to the gate")
        analysis["suffix30_evidence"] = suffix_evidence
        analysis["final"] = final_analysis(stage2_cases, suffix_cases, manifest)
        atomic_json(output / "analysis-final.json", analysis)
    write_case_rows(output / "stage2-case-rows.csv", case_rows)
    print(json.dumps(analysis, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
