from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest


transformers = pytest.importorskip("transformers")
if transformers.__version__ != "5.14.1":
    pytest.skip(
        "E11 analyzer imports helpers pinned to transformers==5.14.1",
        allow_module_level=True,
    )


PROJECT_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

import e11_analyze as analyze  # noqa: E402
import e11_continuation_horizon as e11  # noqa: E402


def synthetic_cases() -> list[dict]:
    manifest = e11.e4.load_verified_sample_manifest(
        PROJECT_ROOT / e11.E4_SAMPLE_MANIFEST
    )
    plan = e11.primary_case_plan(manifest, bind_e4_cases=True)
    base = {
        "pf": [10.0, 40.0, 160.0, 640.0, 2560.0],
        "tx_b1": [8.0, 38.0, 158.0, 638.0, 2558.0],
        "ideal_b1": [4.0, 34.0, 154.0, 630.0, 2550.0],
    }
    cases = []
    for entry in plan:
        jitter = 0.001 * int(entry["global_index"])
        timing = {}
        paths = {}
        for path_id in e11.PATH_IDS:
            task = [value + jitter for value in base[path_id]]
            replay = task[0] - 0.1
            phases = {"boundary_model_forward": 2.0} if path_id == "tx_b1" else {}
            timing[path_id] = {
                "replay_completion_cuda_ms": replay,
                "task_completion_cuda_ms_by_horizon": {
                    str(h): value for h, value in zip(e11.HORIZONS, task, strict=True)
                },
                "continuation_cuda_ms_by_horizon": {
                    str(h): value - replay
                    for h, value in zip(e11.HORIZONS, task, strict=True)
                },
                "phase_cuda_ms": phases,
            }
            agreement = (
                [True] * e11.MAX_HORIZON
                if path_id != "tx_b1"
                else [False] + [True] * (e11.MAX_HORIZON - 1)
            )
            zeros = [0.0] * e11.MAX_HORIZON
            paths[path_id] = {
                "pf_trajectory_alignment": {
                    "kl_pf_to_candidate_nats": zeros,
                    "js_nats": zeros,
                    "total_variation": zeros,
                    "top1_agreement": agreement,
                },
                "greedy_256": {
                    "candidate_vs_pf": {"token_agreement": agreement}
                },
            }
        cases.append(
            {
                "global_index": entry["global_index"],
                "content_seed": entry["content_seed"],
                "e4_case": entry["e4_case"],
                "timing": timing,
                "paths": paths,
            }
        )
    return cases


def test_bootstrap_and_max_t_are_deterministic() -> None:
    labels = [11] * 3 + [23] * 3 + [47] * 3
    first = analyze.stratified_bootstrap_indices(labels, resamples=100, seed=9)
    second = analyze.stratified_bootstrap_indices(labels, resamples=100, seed=9)
    np.testing.assert_array_equal(first, second)
    assert first.shape == (100, 9)

    point = np.array([0.0, 1.0])
    boot = np.stack([point + value for value in np.linspace(-0.2, 0.2, 101)])
    low, high, critical = analyze.max_t_simultaneous_intervals(point, boot)
    assert critical > 0
    assert np.all(low <= point) and np.all(high >= point)


def test_analysis_keeps_oracle_out_of_decision_and_reports_all_horizons() -> None:
    result = analyze.analyze_cases(synthetic_cases(), resamples=300, seed=17)
    rows = result["horizon_rows"]
    assert len(rows) == len(e11.PATH_IDS) * len(e11.HORIZONS)
    tx = {row["horizon"]: row for row in rows if row["path_id"] == "tx_b1"}
    assert set(tx) == set(e11.HORIZONS)
    assert all(tx[h]["speed_gate_pass"] is True for h in e11.HORIZONS)
    assert all(tx[h]["quality_gate_pass"] is False for h in e11.HORIZONS[:-1])
    assert tx[256]["quality_gate_pass"] is None
    assert tx[256]["joint_gate_pass"] is None
    assert result["decision"]["raw_tx_joint_pass_horizons_le_64"] == []
    assert result["decision"]["ideal_b1_is_candidate"] is False

    ideal = [row for row in rows if row["path_id"] == "ideal_b1"]
    assert all(row["oracle_ceiling"] is True for row in ideal)
    assert all("paired_pf_minus_path_task_ms" in row for row in ideal)
    assert all("first_mismatch_by_h_rate" in row for row in rows)
    assert all("task_case_p95_cuda_ms" in row for row in rows)
    assert all("aligned_mean_kl_ci95_low" in row for row in rows)
    assert len(result["ceiling_rows"]) == 2 * len(e11.HORIZONS)
    assert len(result["fallback_rows"]) == len(e11.PATH_IDS) * len(e11.HORIZONS)


def test_analyzer_rejects_missing_cases_and_bad_strata() -> None:
    cases = synthetic_cases()
    with pytest.raises(RuntimeError, match="90 cases"):
        analyze.analyze_cases(cases[:-1], resamples=20)
    cases[0]["content_seed"] = 23
    with pytest.raises(RuntimeError, match="strata"):
        analyze.analyze_cases(cases, resamples=20)
