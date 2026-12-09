#!/usr/bin/env python3
"""CPU-only E11 v1.4.1 finalization and analysis amendment.

The reportable v1.4 runner and its fingerprint-bound analyzer stay byte-for-byte
unchanged.  This wrapper relaxes only the independently rounded CUDA-event
partition identity, delegates every other invariant to the frozen code, and
writes derived analysis to a fresh namespace.
"""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import contextlib
import copy
import json
import math
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import e11_analyze as frozen_analyzer
import e11_continuation_horizon as frozen_runner


AMENDMENT_SCHEMA_VERSION = "e11-finalization-analysis-amendment-v1.4.1"
FROZEN_RUNNER_SHA256 = (
    "775ca4456dd6790307c6db692f34a5f1decd88f3c9ac1b517d58919aec9f2f8e"
)
FROZEN_ANALYZER_SHA256 = (
    "a21b820364d90903a9343194380cfcd9cd10ce6862114fa2efc2765d8a1c38c8"
)
FROZEN_AMENDMENT_SHA256 = (
    "756e6b5d9da266fd8a21506eb3d737297a24e582c3929e97408f9303763fb219"
)
AMENDMENT_PATH = Path(__file__).with_name(
    "E11_FINALIZATION_ANALYSIS_AMENDMENT_V1_4_1.md"
)
DEFAULT_ANALYSIS_OUTPUT_ROOT = Path("results/e11/continuation_horizon_v1_4_1")
RECEIPT_NAME = "finalization_analysis_amendment_receipt.json"

# NVIDIA documents cudaEventElapsedTime as returning a float in milliseconds
# with resolution of approximately 0.5 microseconds.  The partition comparison
# has one independently rounded query per phase plus one independently rounded
# start-to-end query.
CUDA_EVENT_ELAPSED_RESOLUTION_MS = 0.0005
STRICT_CUDA_TOTAL_ERROR = "E11 CUDA total differs from H=256 task timing"
ORIGINAL_VALIDATE_TIMING_RECORD = frozen_runner.validate_timing_record


def cuda_event_partition_abs_tolerance_ms(phase_count: int) -> float:
    """Return the predeclared CUDA-event partition rounding envelope."""

    if isinstance(phase_count, bool) or not isinstance(phase_count, int):
        raise TypeError("CUDA-event phase count must be an integer")
    if phase_count <= 0:
        raise ValueError("CUDA-event phase count must be positive")
    return (phase_count + 1) * CUDA_EVENT_ELAPSED_RESOLUTION_MS


def validate_timing_record_with_cuda_rounding(
    record: Mapping[str, Any], *, path_id: str
) -> None:
    """Run frozen validation, amending only its independent-event identity."""

    try:
        ORIGINAL_VALIDATE_TIMING_RECORD(record, path_id=path_id)
        return
    except RuntimeError as error:
        if str(error) != STRICT_CUDA_TOTAL_ERROR:
            raise
        strict_error = error

    # Reaching here proves that every frozen check preceding the total identity
    # passed.  Use only the declared phase count to choose the tolerance.
    phases = record["phase_cuda_ms"]
    task = record["task_completion_cuda_ms_by_horizon"]
    cuda_total = float(record["cuda_end_to_end_ms_h256"])
    task_h256 = float(task[str(frozen_runner.MAX_HORIZON)])
    tolerance = cuda_event_partition_abs_tolerance_ms(len(phases))
    if not math.isclose(
        cuda_total,
        task_h256,
        rel_tol=0.0,
        abs_tol=tolerance,
    ):
        raise strict_error

    # Preserve the frozen host-minus-CUDA invariant against the actual,
    # unmodified independently queried total.
    host_total = float(record["task_completion_host_wall_ms_h256"])
    host_minus = float(record["host_minus_cuda_ms_h256"])
    if not math.isclose(
        host_minus,
        max(0.0, host_total - cuda_total),
        rel_tol=0.0,
        abs_tol=1e-6,
    ):
        raise RuntimeError("E11 host-minus-CUDA timing differs")

    # Let the frozen validator execute its remaining checks too.  This copy is
    # validation-only; neither the persisted record nor any metric is changed.
    validation_view = copy.deepcopy(record)
    validation_view["cuda_end_to_end_ms_h256"] = task_h256
    validation_view["host_minus_cuda_ms_h256"] = max(0.0, host_total - task_h256)
    ORIGINAL_VALIDATE_TIMING_RECORD(validation_view, path_id=path_id)


@contextlib.contextmanager
def amended_timing_validation_scope() -> Iterator[None]:
    """Temporarily route frozen case validation through the amendment."""

    if frozen_runner.validate_timing_record is not ORIGINAL_VALIDATE_TIMING_RECORD:
        raise RuntimeError("E11 frozen timing validator was already replaced")
    if frozen_analyzer.e11 is not frozen_runner:
        raise RuntimeError("E11 analyzer is not using the frozen runner module")
    frozen_runner.validate_timing_record = validate_timing_record_with_cuda_rounding
    try:
        yield
    finally:
        frozen_runner.validate_timing_record = ORIGINAL_VALIDATE_TIMING_RECORD


def validate_frozen_sources() -> dict[str, str]:
    """Fail closed before opening any raw E11 artifact."""

    observed = {
        "frozen_runner_sha256": canonicalized_sha256_file(Path(frozen_runner.__file__)),
        "frozen_analyzer_sha256": canonicalized_sha256_file(
            Path(frozen_analyzer.__file__)
        ),
        "amendment_sha256": canonicalized_sha256_file(AMENDMENT_PATH),
    }
    expected = {
        "frozen_runner_sha256": FROZEN_RUNNER_SHA256,
        "frozen_analyzer_sha256": FROZEN_ANALYZER_SHA256,
        "amendment_sha256": FROZEN_AMENDMENT_SHA256,
    }
    if observed != expected:
        raise RuntimeError("frozen E11 v1.4 source or amendment hash changed")
    return observed


def _resolve(path: Path) -> Path:
    return (
        path.resolve()
        if path.is_absolute()
        else (frozen_runner.PROJECT_ROOT / path).resolve()
    )


def _verify_case_evidence_unchanged(completion: Mapping[str, Any]) -> None:
    evidence = completion.get("case_evidence")
    if not isinstance(evidence, list) or len(evidence) != 90:
        raise RuntimeError("E11 completion case evidence differs")
    for item in evidence:
        path = _resolve(Path(str(item["path"])))
        if canonicalized_sha256_file(path) != item.get("sha256"):
            raise RuntimeError(f"E11 raw case changed during analysis: {path}")


def _receipt(
    *,
    source_hashes: Mapping[str, str],
    raw_root: Path,
    completion: Mapping[str, Any],
    analysis_invoked: bool,
) -> dict[str, Any]:
    _verify_case_evidence_unchanged(completion)
    return {
        "schema_version": AMENDMENT_SCHEMA_VERSION,
        **dict(source_hashes),
        "wrapper_sha256": canonicalized_sha256_file(Path(__file__)),
        "protocol_sha256": frozen_runner.PROTOCOL_SHA256,
        "raw_manifest_sha256": canonicalized_sha256_file(raw_root / "manifest.json"),
        "raw_completion_sha256": canonicalized_sha256_file(
            raw_root / "completion.json"
        ),
        "run_fingerprint": completion["run_fingerprint"],
        "outcome_values_inspected_before_amendment": False,
        "trigger_observation": "validator_identity_only",
        "model_execution_changed": False,
        "reportable_runner_changed": False,
        "raw_cases_modified": False,
        "metric_values_modified": False,
        "frozen_statistics_reused": True,
        "all_other_frozen_invariants_validated": True,
        "cuda_event_elapsed_resolution_ms": CUDA_EVENT_ELAPSED_RESOLUTION_MS,
        "cuda_partition_tolerance_rule": (
            "(declared_phase_count + 1) * cuda_event_elapsed_resolution_ms"
        ),
        "frozen_analysis_invoked": analysis_invoked,
    }


def finalize_and_analyze(
    *,
    raw_root: Path,
    output_root: Path,
    config: Path,
    dataset_log: Path,
    finalize_only: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any]]:
    """Finalize all cases and optionally invoke the byte-frozen analyzer."""

    source_hashes = validate_frozen_sources()
    raw_root = _resolve(raw_root)
    output_root = _resolve(output_root)
    config = _resolve(config)
    dataset_log = _resolve(dataset_log)
    if output_root == raw_root or output_root.is_relative_to(raw_root):
        raise ValueError("amended E11 analysis output must be outside the raw tree")

    # Manifest/provenance validation occurs before the amended scope and still
    # uses the exact fingerprint-bound v1.4 sources.
    manifest = frozen_analyzer._validated_manifest(  # pylint: disable=protected-access
        raw_root, config, dataset_log
    )
    analysis = None
    with amended_timing_validation_scope():
        completion = frozen_runner.finalize_if_complete(
            raw_root, manifest, require_complete=True
        )
        if completion is None:  # pragma: no cover - require_complete is fail closed
            raise AssertionError("E11 finalization unexpectedly returned no completion")
        if not finalize_only:
            analysis = frozen_analyzer.analyze(
                raw_root=raw_root,
                output_root=output_root,
                config=config,
                dataset_log=dataset_log,
            )

    receipt = _receipt(
        source_hashes=source_hashes,
        raw_root=raw_root,
        completion=completion,
        analysis_invoked=analysis is not None,
    )
    frozen_analyzer.atomic_write_json(output_root / RECEIPT_NAME, receipt)
    return completion, analysis, receipt


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--finalize-only", action="store_true")
    parser.add_argument(
        "--raw-root", type=Path, default=frozen_runner.DEFAULT_OUTPUT_ROOT
    )
    parser.add_argument(
        "--output-root", type=Path, default=DEFAULT_ANALYSIS_OUTPUT_ROOT
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/models/smollm2-1.7b-base.yaml"),
    )
    parser.add_argument(
        "--dataset-log",
        type=Path,
        default=Path("results/environment/remote/e4_wikitext_dataset_manifest.json"),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    completion, analysis, receipt = finalize_and_analyze(
        raw_root=args.raw_root,
        output_root=args.output_root,
        config=args.config,
        dataset_log=args.dataset_log,
        finalize_only=args.finalize_only,
    )
    print(
        json.dumps(
            {
                "action": "finalized" if analysis is None else "finalized_and_analyzed",
                "complete_cases": completion["complete_cases"],
                "analysis_output": str(_resolve(args.output_root)),
                "receipt_schema": receipt["schema_version"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
