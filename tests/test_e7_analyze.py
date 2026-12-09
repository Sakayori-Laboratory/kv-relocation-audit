from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

import e7_analyze as analyze  # noqa: E402
import e7_fixed_query_attention as e7  # noqa: E402


def _layer(layer: int, *, k: float, v: float, js: float) -> dict[str, object]:
    heads = [js] * e7.EXPECTED_QUERY_HEADS
    return {
        "layer": layer,
        "attention": {
            "full_js_nats_by_head": [value * math.log(2.0) for value in heads],
            "full_js_over_ln2_by_head": heads,
            "full_tv_by_head": [0.01] * e7.EXPECTED_QUERY_HEADS,
            "mapped_gold_mass_by_head": [0.2] * e7.EXPECTED_QUERY_HEADS,
            "mapped_raw_mass_by_head": [0.19] * e7.EXPECTED_QUERY_HEADS,
            "mapped_abs_mass_delta_by_head": [0.01] * e7.EXPECTED_QUERY_HEADS,
            "mapped_conditional_js_nats_by_head": [0.002] * e7.EXPECTED_QUERY_HEADS,
        },
        "effects": {
            "gold_output_l2": 1.0,
            "delta_k_l2": k,
            "delta_v_l2": v,
            "delta_interaction_l2": 0.01,
            "delta_joint_l2": math.sqrt(k * k + v * v),
            "delta_k_relative_to_gold_output": k,
            "delta_v_relative_to_gold_output": v,
            "delta_interaction_relative_to_gold_output": 0.01,
            "delta_joint_relative_to_gold_output": math.sqrt(k * k + v * v),
            "log_v_to_k_l2_ratio": math.log((v + e7.EPSILON) / (k + e7.EPSILON)),
            "decomposition_residual_l2": 0.0,
            "decomposition_residual_relative_to_joint": 0.0,
        },
        "correctness": {},
    }


def _case(index: int) -> dict[str, object]:
    content_seed = e7.CONTENT_SEEDS[index // e7.CASES_PER_SEED]
    gold_layers = [
        _layer(layer, k=0.05 + index * 1e-5, v=0.2 + index * 2e-5, js=0.002)
        for layer in range(e7.EXPECTED_LAYERS)
    ]
    raw_layers = [
        _layer(layer, k=0.08 + index * 1e-5, v=0.18 + index * 2e-5, js=0.004)
        for layer in range(e7.EXPECTED_LAYERS)
    ]
    return {
        "case_id": f"e7--{index:03d}",
        "sample_id": f"sample-{index:03d}",
        "content_seed": content_seed,
        "mapped_state_errors": [
            {
                "layer": layer,
                "key": {"relative_l2": 0.1 + layer * 1e-4},
                "value": {"relative_l2": 0.2 + layer * 1e-4},
            }
            for layer in range(e7.EXPECTED_LAYERS)
        ],
        "anchors": {
            "gold": {"layers": gold_layers},
            "raw": {"layers": raw_layers},
        },
    }


def test_case_energy_aggregation_uses_all_layers() -> None:
    case = _case(0)
    metrics = analyze.case_anchor_metrics(case, "gold")
    assert math.isclose(metrics["D_K"], 0.05, rel_tol=1e-12)
    assert math.isclose(metrics["D_V"], 0.2, rel_tol=1e-12)
    assert math.isclose(metrics["mean_full_js_over_ln2"], 0.002, rel_tol=1e-12)
    assert metrics["log_DV_over_DK"] > 0


def test_stratified_bootstrap_is_reproducible_and_balanced() -> None:
    seeds = [seed for seed in e7.CONTENT_SEEDS for _ in range(e7.CASES_PER_SEED)]
    left = analyze.stratified_bootstrap_indices(seeds, resamples=100, seed=7)
    right = analyze.stratified_bootstrap_indices(seeds, resamples=100, seed=7)
    assert np.array_equal(left, right)
    for replicate in left:
        sampled = np.asarray(seeds)[replicate]
        assert [int(np.sum(sampled == seed)) for seed in e7.CONTENT_SEEDS] == [
            30,
            30,
            30,
        ]


def test_max_t_intervals_cover_points_and_are_simultaneous() -> None:
    rng = np.random.default_rng(9)
    matrix = rng.normal(size=(90, e7.EXPECTED_LAYERS))
    seeds = [seed for seed in e7.CONTENT_SEEDS for _ in range(e7.CASES_PER_SEED)]
    indices = analyze.stratified_bootstrap_indices(seeds, resamples=500, seed=11)
    point, low, high = analyze.max_t_simultaneous_intervals(matrix, indices)
    assert point.shape == low.shape == high.shape == (e7.EXPECTED_LAYERS,)
    assert np.all(low <= point)
    assert np.all(point <= high)


def test_frozen_statistics_support_direction_and_near_gold_on_synthetic_data() -> None:
    cases = [_case(index) for index in range(e7.EXPECTED_CASES)]
    statistics = analyze.build_statistics(cases)
    decisions = statistics["frozen_decisions"]
    assert decisions["conditional_v_larger_than_k_ci_excludes_zero"] is True
    assert decisions["near_gold_attention_operational_descriptor_allowed"] is True
    assert statistics["anchor_summaries"]["gold"]["log_DV_over_DK"]["ci95_low"] > 0
    assert (
        len(statistics["layer_profiles"]["gold"]["mean_full_js_over_ln2"])
        == e7.EXPECTED_LAYERS
    )
