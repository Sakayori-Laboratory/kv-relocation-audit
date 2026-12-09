from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

import e6_analyze as analysis  # noqa: E402
import e6_factorial_anatomy as e6  # noqa: E402


RECOVERY = {
    e6.RAW_PATH: 0.0,
    e6.GOLD_PATH: 1.0,
    "tokens_all__layers_all__component_value": 0.90,
    "tokens_all__layers_mid08_11__component_both": 0.70,
    "tokens_all__layers_mid08_11__component_value": 0.65,
    "tokens_tail05__layers_all__component_both": 0.80,
    "tokens_tail05__layers_all__component_value": 0.75,
    "tokens_tail05__layers_mid08_11__component_both": 0.28,
    e6.TINY_PATH: 0.20,
    "tokens_tail15__layers_all__component_both": 0.92,
    "tokens_tail15__layers_all__component_value": 0.87,
    "tokens_tail15__layers_mid08_11__component_both": 0.48,
    "tokens_tail15__layers_mid08_11__component_value": 0.40,
}


def synthetic_plan_and_rows() -> tuple[list[dict], list[dict]]:
    plan = []
    rows = []
    for global_index in range(90):
        content_seed = (11, 23, 47)[global_index // 30]
        case_id = f"e6--synthetic-{global_index:03d}"
        run_greedy = global_index % 3 == 0
        plan.append(
            {
                "case_id": case_id,
                "sample_id": f"synthetic-{global_index:03d}",
                "global_index": global_index,
                "content_seed": content_seed,
                "run_greedy_64": run_greedy,
            }
        )
        raw = 0.50 + ((global_index % 7) - 3) * 0.002
        gap = 0.30 + ((global_index % 5) - 2) * 0.002
        for path_index, spec in enumerate(e6.PATH_SPECS):
            path = spec["path"]
            accuracy = raw + RECOVERY[path] * gap + ((global_index + path_index) % 3 - 1) * 0.0002
            if path == e6.RAW_PATH:
                accuracy = raw
            if path == e6.GOLD_PATH:
                accuracy = raw + gap
            fraction = float(spec["oracle_fraction"])
            total = 2 * 24 * 32 * 64 * 511
            rows.append(
                {
                    "case_id": case_id,
                    "sample_id": f"synthetic-{global_index:03d}",
                    "global_index": global_index,
                    "content_seed": content_seed,
                    "run_greedy_64": run_greedy,
                    "path_id": path,
                    "corpus_top1_accuracy": accuracy,
                    "gold_corpus_top1_accuracy": raw + gap,
                    "mean_corpus_nll_nats": 1.0 + (1.0 - RECOVERY[path]),
                    "mean_kl_gold_to_candidate_nats": 1.0 - RECOVERY[path],
                    "mean_js_nats": 0.2 * (1.0 - RECOVERY[path]),
                    "mean_total_variation": 0.3 * (1.0 - RECOVERY[path]),
                    "top1_agreement_rate": 0.5 + 0.5 * RECOVERY[path],
                    "b0_accuracy": accuracy,
                    "b1_to_b63_accuracy": accuracy,
                    "b0_candidate_mean_nll_nats": 1.0 + (1.0 - RECOVERY[path]),
                    "b1_to_b63_candidate_mean_nll_nats": 1.0
                    + (1.0 - RECOVERY[path]),
                    "b0_mean_kl_gold_to_candidate_nats": 1.0 - RECOVERY[path],
                    "b1_to_b63_mean_kl_gold_to_candidate_nats": 1.0
                    - RECOVERY[path],
                    "boundary_logits_kl_nats": 1.0 - RECOVERY[path],
                    "boundary_logits_js_nats": 0.2 * (1.0 - RECOVERY[path]),
                    "boundary_logits_total_variation": 0.3
                    * (1.0 - RECOVERY[path]),
                    "boundary_logits_top1_agreement": float(RECOVERY[path] >= 0.5),
                    "boundary_logits_top5_set_agreement": RECOVERY[path],
                    "boundary_logits_relative_l2": 1.0 - RECOVERY[path],
                    "boundary_logits_max_abs": 2.0 * (1.0 - RECOVERY[path]),
                    "boundary_logits_mean_abs": 0.5 * (1.0 - RECOVERY[path]),
                    "boundary_logits_cosine_error": 0.4 * (1.0 - RECOVERY[path]),
                    "oracle_state_fraction": fraction,
                    "oracle_state_elements": round(fraction * total),
                    "oracle_state_bytes": round(fraction * total) * 2,
                    "greedy_vs_gold_exact_match": (
                        bool(RECOVERY[path] >= 0.8) if run_greedy else None
                    ),
                    "greedy_vs_corpus_exact_match": (
                        bool(RECOVERY[path] >= 0.9) if run_greedy else None
                    ),
                }
            )
    return plan, rows


def test_bootstrap_is_stratified_reproducible_and_max_t_covers_point() -> None:
    labels = [11] * 30 + [23] * 30 + [47] * 30
    first = analysis.stratified_bootstrap_indices(labels, resamples=100, seed=7)
    second = analysis.stratified_bootstrap_indices(labels, resamples=100, seed=7)
    assert np.array_equal(first, second)
    assert first.shape == (100, 90)
    assert np.all(first[:, :30] < 30)
    assert np.all((first[:, 30:60] >= 30) & (first[:, 30:60] < 60))
    assert np.all(first[:, 60:] >= 60)
    point = np.asarray([1.0, 2.0])
    boot = np.stack((np.linspace(0.8, 1.2, 100), np.linspace(1.7, 2.3, 100)), axis=1)
    low, high, critical = analysis.max_t_simultaneous_intervals(point, boot)
    assert critical > 0
    assert np.all(low <= point) and np.all(point <= high)


def test_holm_is_monotone_in_sorted_p_order() -> None:
    raw = [0.01, 0.04, 0.02, 0.5]
    adjusted = analysis.holm_adjust(raw)
    ordered = sorted(zip(raw, adjusted))
    assert all(left[1] <= right[1] for left, right in zip(ordered, ordered[1:]))
    assert all(raw_value <= adjusted_value <= 1 for raw_value, adjusted_value in zip(raw, adjusted))


def test_frozen_statistics_report_tiny_intersection_and_product_contrast() -> None:
    plan, rows = synthetic_plan_and_rows()
    result = analysis.build_statistics(rows, plan)
    interpretation = result["frozen_interpretation"]
    assert math.isclose(interpretation["tiny_logical_state_fraction"], 26 / 511 * 4 / 24 * 0.5)
    assert 0.19 < interpretation["tiny_recovery"] < 0.21
    assert interpretation["causally_concentrated"] is False
    assert interpretation["marginal_localization_not_composable_into_tiny_intersection"] is True
    contrasts = {row["contrast_id"]: row for row in result["preregistered_contrasts"]}
    assert len(contrasts) == 7
    composition = contrasts["tiny_recovery_minus_product_of_marginal_recoveries"]
    assert composition["scale"] == "normalized_recovery_composition_residual"
    assert composition["point"] < -0.25
    tiny = next(row for row in result["path_statistics"] if row["path_id"] == e6.TINY_PATH)
    assert "max_t_simultaneous" in tiny
    assert (
        result["greedy_64"][e6.GOLD_PATH]["candidate_vs_pf_split_gold"][
            "exact_match_denominator"
        ]
        == 30
    )
    assert result["greedy_64"][e6.GOLD_PATH]["candidate_vs_corpus"][
        "exact_match_denominator"
    ] == 30
    assert "boundary_logits_vs_pf_split" in tiny
    assert tiny["b0"]["accuracy"]["point"] > 0
