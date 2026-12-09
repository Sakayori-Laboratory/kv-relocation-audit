#!/usr/bin/env python3
"""CPU-only reanalysis of the submitted correctness and divergence evidence.

This public entry point deliberately ignores machine provenance and
historical protocol digests.  It recomputes the paper's layer-error curves
from the retained per-case numerical evidence, checks the same-prefix controls,
and validates the explicit small-Transformer counterexample.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any, Sequence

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


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _require_complete_checks(path: Path) -> dict[str, Any]:
    payload = load_json_object(path)
    checks = payload.get("checks")
    if payload.get("status") not in {"pass", "complete"} or not isinstance(checks, list) or not checks:
        raise CompactReanalysisError(f"correctness evidence is incomplete: {path}")
    failed = [str(row.get("name")) for row in checks if row.get("passed") is not True]
    if failed:
        raise CompactReanalysisError(f"correctness checks failed in {path}: {failed}")
    return {
        "path": path.relative_to(PROJECT_ROOT).as_posix(),
        "sha256": _sha256(path),
        "checks": len(checks),
        "all_passed": True,
    }


def _layer_error_from_cases(
    *,
    case_root: Path,
    model_id: str,
    expected_layers: int,
    submitted_rows: list[dict[str, str]],
) -> dict[str, Any]:
    case_paths = sorted(case_root.glob("*N2048-L512.json"))
    if len(case_paths) != 3:
        raise CompactReanalysisError(
            f"expected three N=2048,L=512 cases for {model_id}, found {len(case_paths)}"
        )
    values: dict[tuple[int, str], list[float]] = {}
    for path in case_paths:
        payload = load_json_object(path)
        if payload.get("status") != "complete":
            raise CompactReanalysisError(f"case is incomplete: {path}")
        layers = (
            payload.get("cache_quality_vs_pf", {})
            .get("mapped_L_minus_1", {})
            .get("layers")
        )
        if not isinstance(layers, list) or len(layers) != expected_layers:
            raise CompactReanalysisError(f"layer evidence differs in {path}")
        for row in layers:
            layer = int(row["layer"])
            values.setdefault((layer, "K"), []).append(
                finite_float(row["key"]["relative_l2"], name=f"{path}.K{layer}")
            )
            values.setdefault((layer, "V"), []).append(
                finite_float(row["value"]["relative_l2"], name=f"{path}.V{layer}")
            )

    selected = [
        row
        for row in submitted_rows
        if row["model_id"] == model_id
        and row["target_prefix_length_N"] == "2048"
        and row["span_length"] == "512"
    ]
    if len(selected) != 2 * expected_layers:
        raise CompactReanalysisError(f"submitted layer rows are incomplete for {model_id}")
    by_key = {(int(row["layer"]), row["state"]): row for row in selected}
    for key, observations in values.items():
        row = by_key.get(key)
        if row is None:
            raise CompactReanalysisError(f"submitted layer row is missing: {model_id}/{key}")
        assert_equal(int(row["n_seeds"]), 3, name=f"{model_id}/{key}.n_seeds")
        assert_close(
            float(np.mean(observations)),
            row["relative_l2_mean"],
            name=f"{model_id}/{key}.mean",
            tolerance=5e-12,
        )
        assert_close(
            min(observations),
            row["relative_l2_min"],
            name=f"{model_id}/{key}.min",
            tolerance=5e-12,
        )
        assert_close(
            max(observations),
            row["relative_l2_max"],
            name=f"{model_id}/{key}.max",
            tolerance=5e-12,
        )

    last = expected_layers - 1
    return {
        "model_id": model_id,
        "cases": len(case_paths),
        "layers": expected_layers,
        "submitted_rows_verified": len(selected),
        "layer_0": {
            state: float(np.mean(values[(0, state)])) for state in ("K", "V")
        },
        "last_layer": {
            "layer": last,
            **{
                state: float(np.mean(values[(last, state)]))
                for state in ("K", "V")
            },
        },
    }


def analyze(
    *,
    qwen_control: Path,
    smol_control: Path,
    long_control: Path,
    verified_replay: Path,
    counterexample: Path,
    qwen_case_root: Path,
    smol_case_root: Path,
    layer_rows: Path,
    analysis_v2: Path,
) -> dict[str, Any]:
    controls = [
        _require_complete_checks(qwen_control),
        _require_complete_checks(smol_control),
    ]
    long_payload = load_json_object(long_control)
    if long_payload.get("status") not in {"pass", "complete"} or not long_payload.get("cases"):
        raise CompactReanalysisError("long-coordinate control is incomplete")
    replay = load_json_object(verified_replay)
    equivalence = replay.get("equivalence")
    if replay.get("status") not in {"pass", "complete"} or not isinstance(equivalence, dict):
        raise CompactReanalysisError("verified-replay evidence is incomplete")
    if not all(value is True for value in equivalence.values()):
        raise CompactReanalysisError("verified replay does not satisfy every equivalence check")

    counter = load_json_object(counterexample)
    per_layer = counter.get("per_layer_errors")
    if not isinstance(per_layer, list) or len(per_layer) < 2:
        raise CompactReanalysisError("counterexample lacks per-layer evidence")
    if finite_float(
        per_layer[-1]["mapped_key_relative_l2"], name="counterexample.last_layer.K"
    ) <= 0.0 or finite_float(
        per_layer[-1]["unmodified_value_relative_l2"], name="counterexample.last_layer.V"
    ) <= 0.0:
        raise CompactReanalysisError("counterexample does not exhibit changed-prefix error")
    if finite_float(
        counter["teacher_forced_continuation_after_transplant"]["logits_relative_l2"],
        name="counterexample.continuation",
    ) <= 0.0:
        raise CompactReanalysisError("counterexample continuation does not diverge")

    submitted = load_csv_rows(
        layer_rows,
        [
            "model_id",
            "target_prefix_length_N",
            "span_length",
            "layer",
            "state",
            "n_seeds",
            "relative_l2_mean",
            "relative_l2_min",
            "relative_l2_max",
        ],
    )
    models = [
        _layer_error_from_cases(
            case_root=qwen_case_root,
            model_id="Qwen/Qwen2.5-1.5B",
            expected_layers=28,
            submitted_rows=submitted,
        ),
        _layer_error_from_cases(
            case_root=smol_case_root,
            model_id="HuggingFaceTB/SmolLM2-1.7B",
            expected_layers=24,
            submitted_rows=submitted,
        ),
    ]

    summary = load_json_object(analysis_v2)
    counts = summary.get("counts")
    if summary.get("status") != "complete" or not isinstance(counts, dict):
        raise CompactReanalysisError("A1 submitted aggregate is incomplete")
    assert_equal(counts["total_quality_cases"], 171, name="A1.total_quality_cases")
    assert_equal(
        summary["falsifier_assessment"]["no_stable_matched_pareto_region"],
        True,
        name="A1.no_stable_matched_pareto_region",
    )

    return {
        "schema_version": "a1-compact-reanalysis-v1",
        "status": "pass",
        "controls": controls,
        "long_coordinate_cases": len(long_payload["cases"]),
        "verified_replay_equivalence_checks": len(equivalence),
        "counterexample": {
            "last_layer_mapped_key_relative_l2": per_layer[-1][
                "mapped_key_relative_l2"
            ],
            "last_layer_unmodified_value_relative_l2": per_layer[-1][
                "unmodified_value_relative_l2"
            ],
            "continuation_logits_relative_l2": counter[
                "teacher_forced_continuation_after_transplant"
            ]["logits_relative_l2"],
        },
        "paper_layer_curves": models,
        "submitted_quality_cases": counts["total_quality_cases"],
        "verified_against_submitted_evidence": True,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-control", type=Path, default=Path("results/raw/remote/e0/e0_correctness.json"))
    parser.add_argument("--smol-control", type=Path, default=Path("results/raw/remote/e0/smollm2_e0_correctness_v2.json"))
    parser.add_argument("--long-control", type=Path, default=Path("results/raw/remote/e0/smollm2_long_coordinate_control.json"))
    parser.add_argument("--verified-replay", type=Path, default=Path("results/raw/remote/e0/verified_replay_correctness.json"))
    parser.add_argument("--counterexample", type=Path, default=Path("results/raw/stage1/rope_prefix_counterexample.json"))
    parser.add_argument("--qwen-case-root", type=Path, default=Path("results/raw/remote/e2/matched_context_stress_v1/shard_000_of_001/cases"))
    parser.add_argument("--smol-case-root", type=Path, default=Path("results/raw/remote/e2/second_model_smollm2_v1/cases"))
    parser.add_argument("--layer-rows", type=Path, default=Path("results/derived/layer_error_group_rows.csv"))
    parser.add_argument("--analysis-v2", type=Path, default=Path("results/raw/remote/e2/analysis_v2/analysis.json"))
    parser.add_argument("--output", type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    payload = analyze(
        **{
            field: _resolve(getattr(args, field))
            for field in (
                "qwen_control",
                "smol_control",
                "long_control",
                "verified_replay",
                "counterexample",
                "qwen_case_root",
                "smol_case_root",
                "layer_rows",
                "analysis_v2",
            )
        }
    )
    write_json_or_stdout(payload, args.output)


if __name__ == "__main__":
    main()
