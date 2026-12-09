from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import copy
import struct
import sys
from pathlib import Path

import pytest


transformers = pytest.importorskip("transformers")
if transformers.__version__ != "5.14.1":
    pytest.skip(
        "E11 helpers are pinned to transformers==5.14.1", allow_module_level=True
    )


PROJECT_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

import e11_finalize_analyze_v1_4_1 as amendment  # noqa: E402
import e11_continuation_horizon as e11  # noqa: E402


REPLAY_NAMES = {
    "pf": ("prefix_cache_clone", "parallel_model_forward"),
    "tx_b1": (
        "rope_coefficients",
        "position_map_and_value_copy",
        "prefix_cache_clone",
        "cache_concat",
        "boundary_model_forward",
    ),
    "ideal_b1": ("oracle_boundary_model_forward",),
}


def timing_record(
    path_id: str = "pf", *, independently_rounded_float32: bool = False
) -> dict:
    continuation_names = tuple(
        e11.continuation_phase_name(previous, horizon)
        for previous, horizon in zip((0, *e11.HORIZONS[:-1]), e11.HORIZONS, strict=True)
    )
    names = (*REPLAY_NAMES[path_id], *continuation_names)
    if independently_rounded_float32:
        rounded_phase = struct.unpack("f", struct.pack("f", 0.1))[0]
        phases = {name: rounded_phase for name in names}
        cuda_total = struct.unpack("f", struct.pack("f", 0.1 * len(names)))[0]
    else:
        values = [float(index + 1) for index in range(len(names))]
        phases = dict(zip(names, values, strict=True))
        cuda_total = sum(values)
    elapsed = 0.0
    task = {}
    continuation = {}
    replay = sum(phases[name] for name in REPLAY_NAMES[path_id])
    elapsed = replay
    for horizon, phase in zip(e11.HORIZONS, continuation_names, strict=True):
        elapsed += phases[phase]
        task[str(horizon)] = elapsed
        continuation[str(horizon)] = elapsed - replay
    host_total = max(elapsed, cuda_total) + 1.0
    return {
        "path_id": path_id,
        "phase_cuda_ms": phases,
        "replay_completion_cuda_ms": replay,
        "task_completion_cuda_ms_by_horizon": task,
        "continuation_cuda_ms_by_horizon": continuation,
        "task_completion_host_wall_ms_h256": host_total,
        "cuda_end_to_end_ms_h256": cuda_total,
        "host_minus_cuda_ms_h256": host_total - cuda_total,
        "ideal_state_preparation_excluded": path_id == "ideal_b1",
    }


def test_frozen_reportable_sources_are_unchanged_and_hash_pinned() -> None:
    assert amendment.validate_frozen_sources() == {
        "frozen_runner_sha256": amendment.FROZEN_RUNNER_SHA256,
        "frozen_analyzer_sha256": amendment.FROZEN_ANALYZER_SHA256,
        "amendment_sha256": amendment.FROZEN_AMENDMENT_SHA256,
    }
    assert amendment.FROZEN_RUNNER_SHA256 == canonicalized_sha256_file(Path(e11.__file__))


def test_tolerance_is_fixed_only_by_declared_cuda_query_count() -> None:
    assert amendment.cuda_event_partition_abs_tolerance_ms(7) == pytest.approx(0.004)
    assert amendment.cuda_event_partition_abs_tolerance_ms(10) == pytest.approx(0.0055)
    assert amendment.cuda_event_partition_abs_tolerance_ms(6) == pytest.approx(0.0035)
    with pytest.raises(ValueError):
        amendment.cuda_event_partition_abs_tolerance_ms(0)
    with pytest.raises(TypeError):
        amendment.cuda_event_partition_abs_tolerance_ms(True)


def test_only_in_tolerance_independent_cuda_total_rounding_is_accepted() -> None:
    record = timing_record()
    tolerance = amendment.cuda_event_partition_abs_tolerance_ms(
        len(record["phase_cuda_ms"])
    )
    record["cuda_end_to_end_ms_h256"] += 0.75 * tolerance
    record["host_minus_cuda_ms_h256"] = (
        record["task_completion_host_wall_ms_h256"] - record["cuda_end_to_end_ms_h256"]
    )
    persisted = copy.deepcopy(record)
    with pytest.raises(RuntimeError, match="CUDA total"):
        e11.validate_timing_record(record, path_id="pf")
    amendment.validate_timing_record_with_cuda_rounding(record, path_id="pf")
    assert record == persisted

    outside = copy.deepcopy(record)
    outside["cuda_end_to_end_ms_h256"] = (
        outside["task_completion_cuda_ms_by_horizon"]["256"] + 1.01 * tolerance
    )
    outside["host_minus_cuda_ms_h256"] = (
        outside["task_completion_host_wall_ms_h256"]
        - outside["cuda_end_to_end_ms_h256"]
    )
    with pytest.raises(RuntimeError, match="CUDA total"):
        amendment.validate_timing_record_with_cuda_rounding(outside, path_id="pf")


@pytest.mark.parametrize("path_id", e11.PATH_IDS)
def test_actual_binary32_partition_rounding_is_accepted_for_every_path(
    path_id: str,
) -> None:
    record = timing_record(path_id, independently_rounded_float32=True)
    assert (
        record["cuda_end_to_end_ms_h256"]
        != record["task_completion_cuda_ms_by_horizon"]["256"]
    )
    with pytest.raises(RuntimeError, match="CUDA total"):
        e11.validate_timing_record(record, path_id=path_id)
    amendment.validate_timing_record_with_cuda_rounding(record, path_id=path_id)


def test_every_other_frozen_timing_invariant_remains_strict() -> None:
    record = timing_record()
    tolerance = amendment.cuda_event_partition_abs_tolerance_ms(
        len(record["phase_cuda_ms"])
    )
    record["cuda_end_to_end_ms_h256"] += 0.5 * tolerance
    record["host_minus_cuda_ms_h256"] = (
        record["task_completion_host_wall_ms_h256"] - record["cuda_end_to_end_ms_h256"]
    )

    bad_cumulative = copy.deepcopy(record)
    bad_cumulative["task_completion_cuda_ms_by_horizon"]["16"] += 0.5 * tolerance
    with pytest.raises(RuntimeError, match="cumulative phases"):
        amendment.validate_timing_record_with_cuda_rounding(
            bad_cumulative, path_id="pf"
        )

    bad_host_minus = copy.deepcopy(record)
    bad_host_minus["host_minus_cuda_ms_h256"] += 0.01
    with pytest.raises(RuntimeError, match="host-minus-CUDA"):
        amendment.validate_timing_record_with_cuda_rounding(
            bad_host_minus, path_id="pf"
        )

    bad_scope = copy.deepcopy(record)
    bad_scope["ideal_state_preparation_excluded"] = True
    with pytest.raises(RuntimeError, match="ideal timing scope"):
        amendment.validate_timing_record_with_cuda_rounding(bad_scope, path_id="pf")


def test_validator_patch_is_scoped_and_restored_after_failure() -> None:
    assert e11.validate_timing_record is amendment.ORIGINAL_VALIDATE_TIMING_RECORD
    with pytest.raises(RuntimeError, match="sentinel"):
        with amendment.amended_timing_validation_scope():
            assert (
                e11.validate_timing_record
                is amendment.validate_timing_record_with_cuda_rounding
            )
            raise RuntimeError("sentinel")
    assert e11.validate_timing_record is amendment.ORIGINAL_VALIDATE_TIMING_RECORD


def test_receipt_records_no_outcome_inspection_or_raw_metric_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    (raw_root / "manifest.json").write_text("{}\n", encoding="utf-8")
    (raw_root / "completion.json").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(
        amendment, "_verify_case_evidence_unchanged", lambda _completion: None
    )
    receipt = amendment._receipt(  # pylint: disable=protected-access
        source_hashes={
            "frozen_runner_sha256": amendment.FROZEN_RUNNER_SHA256,
            "frozen_analyzer_sha256": amendment.FROZEN_ANALYZER_SHA256,
            "amendment_sha256": amendment.FROZEN_AMENDMENT_SHA256,
        },
        raw_root=raw_root,
        completion={"run_fingerprint": "frozen-test-fingerprint"},
        analysis_invoked=True,
    )
    assert receipt["outcome_values_inspected_before_amendment"] is False
    assert receipt["trigger_observation"] == "validator_identity_only"
    assert receipt["reportable_runner_changed"] is False
    assert receipt["raw_cases_modified"] is False
    assert receipt["metric_values_modified"] is False
    assert receipt["frozen_statistics_reused"] is True
    assert receipt["all_other_frozen_invariants_validated"] is True
