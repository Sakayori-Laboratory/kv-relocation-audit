#!/usr/bin/env python3
"""Rebuild and verify the paper's kernel-shape timing tables on CPU.

The measured CUDA samples are immutable inputs; this script performs no GPU
work.  It extracts every submitted timing and phase summary from the retained
E1 JSON files, checks the derived CSV rows, and recomputes the headline
break-even ratios and the 319/320/321-token shape discontinuity.
"""

from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from direct_kv.compact_reanalysis import (
    CompactReanalysisError,
    assert_close,
    assert_equal,
    finite_float,
    load_csv_rows,
    load_json_object,
    write_json_or_stdout,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_SPECS = {
    "oracle_decisive_seed20260720.json": "primary_grid",
    "oracle_ar_representative_seed20260720.json": "ar_representative",
    "oracle_boundary_seed20260720.json": "boundary_process_replication",
    "oracle_boundary_seed20260721.json": "boundary_process_replication",
    "oracle_boundary_seed20260722.json": "boundary_process_replication",
    "oracle_parity_seed20260720.json": "parity_process_replication",
    "oracle_parity_seed20260721.json": "parity_process_replication",
    "oracle_parity_seed20260722.json": "parity_process_replication",
    "oracle_break_even_n8192_seed20260720_with_peak.json": "coarse_break_even",
    "smollm2_matched_seed11.json": "smollm2_matched_process",
    "smollm2_matched_seed23.json": "smollm2_matched_process",
    "smollm2_matched_seed47.json": "smollm2_matched_process",
}
METRICS = (
    "execution_only_cuda_ms",
    "cuda_end_to_end_ms",
    "host_wall_ms",
    "cache_materialization_cuda_ms",
    "peak_incremental_allocated_bytes",
    "useful_payload_bandwidth_gbps_lower_bound",
)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _optional_float(value: Any, *, name: str) -> float | None:
    if value in (None, ""):
        return None
    return finite_float(value, name=name)


def _seed(payload: Mapping[str, Any]) -> int:
    value = payload.get("case_seed")
    if value is None:
        value = payload.get("run_config", {}).get("seed")
    return int(value)


def _index(rows: list[dict[str, str]], fields: Sequence[str]) -> dict[tuple[str, ...], dict[str, str]]:
    output: dict[tuple[str, ...], dict[str, str]] = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        if key in output:
            raise CompactReanalysisError(f"duplicate submitted timing row: {key}")
        output[key] = row
    return output


def _check_optional(
    actual: Any, expected: Any, *, name: str, tolerance: float = 5e-8
) -> None:
    actual_value = _optional_float(actual, name=f"{name}.raw")
    expected_value = _optional_float(expected, name=f"{name}.csv")
    if actual_value is None or expected_value is None:
        assert_equal(actual_value, expected_value, name=name)
    else:
        assert_close(actual_value, expected_value, name=name, tolerance=tolerance)


def analyze(
    *,
    raw_root: Path,
    latency_path: Path,
    phase_path: Path,
    prefill_path: Path,
    process_path: Path,
) -> dict[str, Any]:
    latency_rows = load_csv_rows(
        latency_path,
        [
            "model_id",
            "run_role",
            "process_seed",
            "target_prefix_length_N",
            "span_length",
            "method",
            "source_artifact",
            "source_sha256",
            "execution_only_cuda_ms_median",
            "cuda_end_to_end_ms_median",
        ],
    )
    phase_rows = load_csv_rows(
        phase_path,
        [
            "source_artifact",
            "target_prefix_length_N",
            "span_length",
            "method",
            "phase",
            "median_cuda_ms",
        ],
    )
    prefill_rows = load_csv_rows(
        prefill_path,
        ["source_artifact", "target_prefix_length_N", "cuda_end_to_end_ms_median"],
    )
    process_rows = load_csv_rows(
        process_path,
        [
            "model_id",
            "run_role",
            "target_prefix_length_N",
            "span_length",
            "method",
            "n_independent_processes",
            "execution_only_cuda_ms_median_across_process_median",
            "cuda_end_to_end_ms_median_across_process_median",
        ],
    )
    latency_index = _index(
        latency_rows,
        ("source_artifact", "target_prefix_length_N", "span_length", "method"),
    )
    phase_index = _index(
        phase_rows,
        ("source_artifact", "target_prefix_length_N", "span_length", "method", "phase"),
    )
    prefill_index = _index(prefill_rows, ("source_artifact", "target_prefix_length_N"))

    observed_latency: set[tuple[str, ...]] = set()
    observed_phases: set[tuple[str, ...]] = set()
    observed_prefills: set[tuple[str, ...]] = set()
    source_count = 0
    for filename, role in RUN_SPECS.items():
        path = raw_root / filename
        payload = load_json_object(path)
        if payload.get("status") != "complete":
            raise CompactReanalysisError(f"E1 source is incomplete: {path}")
        source_count += 1
        relative = path.relative_to(PROJECT_ROOT).as_posix()
        source_sha = _sha256(path)
        model = payload["model"]
        model_id = str(model.get("model_id") or model.get("id"))
        if model_id == "None":
            raise CompactReanalysisError(f"E1 model identity is missing: {path}")
        process_seed = _seed(payload)
        run_config = payload["run_config"]
        for case in payload.get("cases", []):
            if case.get("status") not in (None, "complete"):
                continue
            n_value = str(int(case["n"]))
            length = str(int(case["span_length"]))
            for method, summary in case.get("summary", {}).items():
                if not isinstance(summary, dict) or "metrics" not in summary:
                    continue
                key = (relative, n_value, length, method)
                row = latency_index.get(key)
                if row is None:
                    raise CompactReanalysisError(f"submitted latency row is missing: {key}")
                observed_latency.add(key)
                assert_equal(row["model_id"], model_id, name=f"{key}.model")
                assert_equal(row["run_role"], role, name=f"{key}.role")
                assert_equal(int(row["process_seed"]), process_seed, name=f"{key}.seed")
                assert_equal(row["source_sha256"], source_sha, name=f"{key}.sha256")
                assert_equal(int(row["warmups"]), int(run_config["warmups"]), name=f"{key}.warmups")
                assert_equal(int(row["repetitions"]), int(run_config["repetitions"]), name=f"{key}.repetitions")
                for metric in METRICS:
                    metric_summary = summary["metrics"].get(metric, {})
                    for raw_name, csv_name in (
                        ("median", "median"),
                        ("p95", "p95"),
                        ("bootstrap_median_ci95_low", "ci95_low"),
                        ("bootstrap_median_ci95_high", "ci95_high"),
                        ("count", "repetitions"),
                        ("bootstrap_resamples", "bootstrap_resamples"),
                    ):
                        _check_optional(
                            metric_summary.get(raw_name),
                            row.get(f"{metric}_{csv_name}"),
                            name=f"{key}.{metric}.{raw_name}",
                        )
                accounting = case.get("workload_accounting", {}).get(method, {})
                for field in (
                    "estimated_dense_model_flops",
                    "estimated_rope_transform_flops",
                    "minimum_useful_kv_bytes_end_to_end",
                    "model_forward_calls",
                ):
                    _check_optional(
                        accounting.get(field), row.get(field), name=f"{key}.{field}"
                    )
                for phase, phase_summary in summary.get("phase_cuda_ms", {}).items():
                    phase_key = (*key, phase)
                    phase_row = phase_index.get(phase_key)
                    if phase_row is None:
                        raise CompactReanalysisError(f"submitted phase row is missing: {phase_key}")
                    observed_phases.add(phase_key)
                    for raw_name, csv_name in (
                        ("median", "median_cuda_ms"),
                        ("p95", "p95_cuda_ms"),
                        ("bootstrap_median_ci95_low", "ci95_low_cuda_ms"),
                        ("bootstrap_median_ci95_high", "ci95_high_cuda_ms"),
                        ("count", "repetitions"),
                    ):
                        _check_optional(
                            phase_summary.get(raw_name),
                            phase_row.get(csv_name),
                            name=f"{phase_key}.{raw_name}",
                        )
        for prefill in payload.get("prefix_prefills", []):
            key = (relative, str(int(prefill["n"])))
            row = prefill_index.get(key)
            if row is None:
                raise CompactReanalysisError(f"submitted prefix-prefill row is missing: {key}")
            observed_prefills.add(key)
            for metric in ("cuda_end_to_end_ms", "peak_incremental_allocated_bytes"):
                metric_summary = prefill["summary"]["metrics"][metric]
                for raw_name, csv_name in (
                    ("median", "median"),
                    ("p95", "p95"),
                    ("bootstrap_median_ci95_low", "ci95_low"),
                    ("bootstrap_median_ci95_high", "ci95_high"),
                    ("count", "repetitions"),
                    ("bootstrap_resamples", "bootstrap_resamples"),
                ):
                    _check_optional(
                        metric_summary.get(raw_name),
                        row.get(f"{metric}_{csv_name}"),
                        name=f"{key}.{metric}.{raw_name}",
                    )

    assert_equal(len(observed_latency), len(latency_rows), name="A2.latency_row_count")
    assert_equal(len(observed_phases), len(phase_rows), name="A2.phase_row_count")
    assert_equal(len(observed_prefills), len(prefill_rows), name="A2.prefill_row_count")

    # Recompute cross-process point summaries from the independently checked rows.
    grouped: dict[tuple[str, str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in latency_rows:
        if row["run_role"] in {
            "boundary_process_replication",
            "parity_process_replication",
            "smollm2_matched_process",
        }:
            grouped[
                (
                    row["model_id"],
                    row["run_role"],
                    row["target_prefix_length_N"],
                    row["span_length"],
                    row["method"],
                )
            ].append(row)
    process_index = _index(
        process_rows,
        ("model_id", "run_role", "target_prefix_length_N", "span_length", "method"),
    )
    for key, source_rows in grouped.items():
        row = process_index.get(key)
        if row is None:
            raise CompactReanalysisError(f"submitted process summary is missing: {key}")
        assert_equal(
            int(row["n_independent_processes"]),
            len({item["process_seed"] for item in source_rows}),
            name=f"{key}.processes",
        )
        for metric in ("execution_only_cuda_ms_median", "cuda_end_to_end_ms_median"):
            point = float(np.median([float(item[metric]) for item in source_rows]))
            assert_close(
                point,
                row[f"{metric}_across_process_median"],
                name=f"{key}.{metric}.median",
                tolerance=5e-8,
            )
    assert_equal(len(grouped), len(process_rows), name="A2.process_summary_count")

    def latency_row(model: str, role: str, n_value: int, length: int, method: str) -> dict[str, str]:
        selected = [
            row
            for row in latency_rows
            if row["model_id"] == model
            and row["run_role"] == role
            and int(row["target_prefix_length_N"]) == n_value
            and int(row["span_length"]) == length
            and row["method"] == method
        ]
        if len(selected) != 1:
            raise CompactReanalysisError(
                f"expected one A2 row for {(model, role, n_value, length, method)}"
            )
        return selected[0]

    qwen_pf = latency_row("Qwen/Qwen2.5-1.5B", "primary_grid", 8192, 512, "pf")
    qwen_tx = latency_row("Qwen/Qwen2.5-1.5B", "primary_grid", 8192, 512, "tx_b1")
    qwen_ratio = float(qwen_pf["execution_only_cuda_ms_median"]) / float(
        qwen_tx["execution_only_cuda_ms_median"]
    )

    smol_rows = {
        row["method"]: row
        for row in process_rows
        if row["model_id"] == "HuggingFaceTB/SmolLM2-1.7B"
        and row["run_role"] == "smollm2_matched_process"
        and row["target_prefix_length_N"] == "2048"
        and row["span_length"] == "512"
    }
    if set(smol_rows) != {"pf", "tx_b1"}:
        raise CompactReanalysisError("SmolLM2 A2 process rows are incomplete")
    smol_ratio = float(
        smol_rows["pf"]["cuda_end_to_end_ms_median_across_process_median"]
    ) / float(
        smol_rows["tx_b1"]["cuda_end_to_end_ms_median_across_process_median"]
    )

    shape_pf: dict[str, float] = {}
    for length in (319, 320, 321):
        values = [
            float(row["execution_only_cuda_ms_median"])
            for row in latency_rows
            if row["model_id"] == "Qwen/Qwen2.5-1.5B"
            and row["run_role"] == "boundary_process_replication"
            and row["target_prefix_length_N"] == "8192"
            and int(row["span_length"]) == length
            and row["method"] == "pf"
        ]
        if len(values) != 3:
            raise CompactReanalysisError(f"A2 shape control L={length} is incomplete")
        shape_pf[str(length)] = float(np.median(values))

    return {
        "schema_version": "a2-compact-reanalysis-v1",
        "status": "pass",
        "counts": {
            "raw_sources": source_count,
            "latency_rows_verified": len(latency_rows),
            "phase_rows_verified": len(phase_rows),
            "prefix_prefill_rows_verified": len(prefill_rows),
            "process_summary_rows_verified": len(process_rows),
        },
        "headline": {
            "qwen_n8192_l512_execution_pf_over_tx_b1": qwen_ratio,
            "smollm2_n2048_l512_cache_inclusive_pf_over_tx_b1": smol_ratio,
            "qwen_n8192_pf_execution_median_across_process_ms": shape_pf,
        },
        "verified_against_raw_measurement_summaries": True,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("results/raw/remote/e1"))
    parser.add_argument("--latency", type=Path, default=Path("results/derived/e1_latency_rows.csv"))
    parser.add_argument("--phases", type=Path, default=Path("results/derived/e1_phase_rows.csv"))
    parser.add_argument("--prefills", type=Path, default=Path("results/derived/e1_prefix_prefill_rows.csv"))
    parser.add_argument("--process-summary", type=Path, default=Path("results/derived/e1_process_summary.csv"))
    parser.add_argument("--output", type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    payload = analyze(
        raw_root=_resolve(args.raw_root),
        latency_path=_resolve(args.latency),
        phase_path=_resolve(args.phases),
        prefill_path=_resolve(args.prefills),
        process_path=_resolve(args.process_summary),
    )
    write_json_or_stdout(payload, args.output)


if __name__ == "__main__":
    main()
