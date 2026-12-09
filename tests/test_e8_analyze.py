from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest


transformers = pytest.importorskip("transformers")
if transformers.__version__ != "5.14.1":
    pytest.skip(
        "E8 analyzer imports the runner pinned to transformers==5.14.1",
        allow_module_level=True,
    )


PROJECT_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

import e8_analyze as analyze  # noqa: E402
import e8_reachable_tail_replay as e8  # noqa: E402


def synthetic_cases(*, viable: bool = True) -> list[dict]:
    cases = []
    correct_counts = [32, 63, 64, 64, 64]
    task_times = [8.0, 8.5, 11.0, 9.0 if viable else 11.5, 10.0]
    replay_times = [1.0, 2.0, 5.0, 7.0, 9.0]
    for global_index in range(90):
        content_seed = e8.CONTENT_SEEDS[global_index // 30]
        run_greedy = global_index % 30 < 10
        paths = {}
        timing = {"input_prefill": {"cuda_end_to_end_ms": 2.0}}
        for path_id, count, task_ms, replay_ms in zip(
            e8.PATH_IDS,
            correct_counts,
            task_times,
            replay_times,
            strict=True,
        ):
            exact = path_id in {e8.PATH_IDS[2], e8.PATH_IDS[3], e8.PATH_IDS[4]}
            paths[path_id] = {
                "continuation": {
                    "candidate": {
                        "corpus_top1_correct": [True] * count
                        + [False] * (e8.B_TOKENS - count)
                    }
                },
                "greedy_64": (
                    {
                        "candidate_vs_gold": {
                            "exact_match": exact,
                            "token_agreement_rate": 1.0 if exact else 0.5,
                        }
                    }
                    if run_greedy
                    else None
                ),
            }
            timing[path_id] = {
                "task_completion_cuda_ms": task_ms + 0.001 * global_index,
                "replay_completion_cuda_ms": replay_ms + 0.001 * global_index,
                "peak_incremental_allocated_bytes": 1000
                + 10 * e8.PATH_IDS.index(path_id),
            }
        cases.append(
            {
                "global_index": global_index,
                "content_seed": content_seed,
                "run_greedy_64": run_greedy,
                "paths": paths,
                "timing": timing,
            }
        )
    return cases


def test_stratified_bootstrap_and_simultaneous_intervals_are_deterministic() -> None:
    labels = [11] * 3 + [23] * 3 + [47] * 3
    first = analyze.stratified_bootstrap_indices(labels, resamples=100, seed=9)
    second = analyze.stratified_bootstrap_indices(labels, resamples=100, seed=9)
    np.testing.assert_array_equal(first, second)
    assert first.shape == (100, 9)
    assert all(
        sum(np.asarray(labels)[row] == seed) == 3
        for row in first
        for seed in e8.CONTENT_SEEDS
    )

    point = np.array([0.0, 1.0])
    boot = np.stack([point + value for value in np.linspace(-0.2, 0.2, 101)])
    low, high, critical = analyze.max_t_simultaneous_intervals(point, boot)
    assert critical > 0
    assert np.all(low <= point) and np.all(high >= point)


def test_pareto_flags_detect_dominance() -> None:
    flags = analyze.pareto_flags(
        np.array([4.0, 2.0, 1.0, 0.0]),
        np.array([5.0, 6.0, 7.0, 10.0]),
    )
    assert flags == [True, True, True, True]
    flags = analyze.pareto_flags(
        np.array([4.0, 4.0, 1.0]),
        np.array([5.0, 6.0, 7.0]),
    )
    assert flags == [True, False, True]


def test_frozen_decision_requires_joint_quality_and_speed_gate() -> None:
    result = analyze.analyze_cases(synthetic_cases(viable=True), resamples=500, seed=17)
    rows = {row["path_id"]: row for row in result["path_statistics"]}
    assert rows[e8.PATH_IDS[0]]["quality_gate_pass"] is False
    assert rows[e8.PATH_IDS[1]]["quality_gate_pass"] is False
    assert rows[e8.PATH_IDS[2]]["quality_gate_pass"] is True
    assert rows[e8.PATH_IDS[2]]["speed_gate_pass"] is False
    assert rows[e8.PATH_IDS[3]]["joint_gate_pass"] is True
    assert rows[e8.PATH_IDS[4]]["joint_gate_pass"] is False
    assert result["decision"] == {
        "reachable_quality_speed_interval_present": True,
        "surviving_non_pf_paths": [e8.PATH_IDS[3]],
        "verdict": "GO",
        "scope": "frozen SmolLM2 E8 primary cell only",
    }

    no_go = analyze.analyze_cases(synthetic_cases(viable=False), resamples=300, seed=17)
    assert no_go["decision"]["verdict"] == "NO-GO"
    assert no_go["decision"]["surviving_non_pf_paths"] == []


def test_analyzer_rejects_missing_cases_or_seed_strata() -> None:
    with pytest.raises(RuntimeError, match="90 cases"):
        analyze.analyze_cases(synthetic_cases()[:-1], resamples=20)
    cases = synthetic_cases()
    cases[0]["content_seed"] = 23
    with pytest.raises(RuntimeError, match="strata"):
        analyze.analyze_cases(cases, resamples=20)
