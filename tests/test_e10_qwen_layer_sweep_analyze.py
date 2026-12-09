from __future__ import annotations

import numpy as np

from experiments import e10_qwen_layer_sweep as e10
from experiments import e10_qwen_layer_sweep_analyze as analyze


def _analysis_and_intermediate(
    variant: str, recoveries: list[float], *, draws: int = 200
) -> tuple[dict, dict]:
    assert len(recoveries) == 6
    raw = 0.60
    gold = 1.00
    path_recoveries = [1.0, 0.0, *recoveries]
    improvement = np.asarray([value * (gold - raw) for value in path_recoveries])
    boot_improvement = np.repeat(improvement[None, :], draws, axis=0)
    recovery = np.asarray(path_recoveries)
    boot_recovery = np.repeat(recovery[None, :], draws, axis=0)
    path_statistics = []
    for path_id, value in zip(e10.PATH_IDS, path_recoveries, strict=True):
        path_statistics.append(
            {
                "path_id": path_id,
                "A_j": raw + value * (gold - raw),
                "A_raw": raw,
                "A_gold": gold,
                "normalized_recovery_R": {
                    "point_estimate": value,
                    "percentile_ci95_low": value,
                    "percentile_ci95_high": value,
                },
                "seed_stratum_point_estimates": {
                    str(seed): {
                        "A_j_minus_A_raw": value * (gold - raw),
                    }
                    for seed in (11, 23, 47)
                },
            }
        )
    return (
        {
            "status": "complete_pending_joint_simultaneous_inference",
            "path_statistics": path_statistics,
        },
        {
            "improvement": improvement,
            "boot_improvement": boot_improvement,
            "recovery": recovery,
            "boot_recovery": boot_recovery,
            "normalized": True,
        },
    )


def test_joint_inference_distinguishes_shifted_from_no_single_block() -> None:
    first_analysis, first_data = _analysis_and_intermediate(
        "qwen2p5_1p5b_base", [0.20, 0.75, 0.30, 0.20, 0.10, 0.05]
    )
    second_analysis, second_data = _analysis_and_intermediate(
        "qwen2p5_7b_instruct", [0.20, 0.20, 0.30, 0.20, 0.10, 0.05]
    )
    analyses = {
        "qwen2p5_1p5b_base": first_analysis,
        "qwen2p5_7b_instruct": second_analysis,
    }
    combined = analyze.add_joint_inference(
        analyses,
        {
            "qwen2p5_1p5b_base": first_data,
            "qwen2p5_7b_instruct": second_data,
        },
    )
    assert combined["interpretation_labels"]["qwen2p5_1p5b_base"]["label"] == (
        "confirmed_shifted_block_meets_frozen_recovery_rule"
    )
    assert combined["interpretation_labels"]["qwen2p5_7b_instruct"]["label"] == (
        "no_single_block_meets_frozen_recovery_rule"
    )
    assert len(combined["planned_nonmiddle_minus_middle_contrasts"]) == 10
    assert len(combined["simultaneous_accuracy_improvement"]["conditions"]) == 12


def test_middle_and_nonmiddle_sufficiency_gets_multiple_label() -> None:
    first_analysis, first_data = _analysis_and_intermediate(
        "qwen2p5_1p5b_base", [0.10, 0.60, 0.70, 0.10, 0.10, 0.10]
    )
    second_analysis, second_data = _analysis_and_intermediate(
        "qwen2p5_7b_instruct", [0.10, 0.10, 0.60, 0.10, 0.10, 0.10]
    )
    analyses = {
        "qwen2p5_1p5b_base": first_analysis,
        "qwen2p5_7b_instruct": second_analysis,
    }
    combined = analyze.add_joint_inference(
        analyses,
        {
            "qwen2p5_1p5b_base": first_data,
            "qwen2p5_7b_instruct": second_data,
        },
    )
    assert combined["interpretation_labels"]["qwen2p5_1p5b_base"]["label"] == (
        "multiple_blocks_meet_frozen_recovery_rule"
    )
    assert combined["interpretation_labels"]["qwen2p5_7b_instruct"]["label"] == (
        "predefined_middle_meets_frozen_recovery_rule"
    )


def test_max_t_family_is_joint_across_models_and_blocks() -> None:
    analysis_a, data_a = _analysis_and_intermediate(
        "qwen2p5_1p5b_base", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    )
    analysis_b, data_b = _analysis_and_intermediate(
        "qwen2p5_7b_instruct", [0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
    )
    combined = analyze.add_joint_inference(
        {
            "qwen2p5_1p5b_base": analysis_a,
            "qwen2p5_7b_instruct": analysis_b,
        },
        {
            "qwen2p5_1p5b_base": data_a,
            "qwen2p5_7b_instruct": data_b,
        },
    )
    accuracy_family = combined["simultaneous_accuracy_improvement"]
    recovery_family = combined["simultaneous_normalized_recovery"]
    assert len(accuracy_family["ci95_low"]) == 12
    assert len(recovery_family["ci95_low"]) == 12
    assert np.isfinite(accuracy_family["critical_value"])
    assert np.isfinite(recovery_family["critical_value"])


def test_undefined_denominator_is_indeterminate_not_a_negative_label() -> None:
    analysis_a, data_a = _analysis_and_intermediate(
        "qwen2p5_1p5b_base", [0.1] * 6
    )
    analysis_b, data_b = _analysis_and_intermediate(
        "qwen2p5_7b_instruct", [0.1] * 6
    )
    data_b["normalized"] = False
    data_b["recovery"] = None
    data_b["boot_recovery"] = None
    analysis_b["path_statistics"] = [
        {**row, "normalized_recovery_R": None}
        for row in analysis_b["path_statistics"]
    ]
    combined = analyze.add_joint_inference(
        {
            "qwen2p5_1p5b_base": analysis_a,
            "qwen2p5_7b_instruct": analysis_b,
        },
        {
            "qwen2p5_1p5b_base": data_a,
            "qwen2p5_7b_instruct": data_b,
        },
    )
    assert all(
        value["label"] == "indeterminate_recovery_inference"
        for value in combined["interpretation_labels"].values()
    )
