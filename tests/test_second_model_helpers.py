from __future__ import annotations

import sys
from pathlib import Path

import pytest
import transformers

if transformers.__version__ != "5.14.1":
    pytest.skip(
        "second-model helper tests are pinned to transformers==5.14.1",
        allow_module_level=True,
    )


PROJECT_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from e2_second_model_replication import (  # noqa: E402
    closed_loop_metrics,
    context_requirement,
    parse_positive_int_csv,
)
from e0_correctness import numeric_argmax_flip_is_explained  # noqa: E402


def test_context_requirement_uses_last_consumed_position() -> None:
    requirement = context_requirement(
        target_prefix_length=7616,
        span_length=512,
        continuation_tokens=64,
    )
    assert requirement["required_total_positions_N_plus_L_plus_H"] == 8192
    assert requirement["maximum_position_id_N_plus_L_plus_H_minus_1"] == 8191


def test_closed_loop_metrics_report_each_frozen_horizon() -> None:
    metrics = closed_loop_metrics(
        [1, 2, 9, 4], [1, 2, 3, 4], horizons=(1, 2, 4)
    )
    assert metrics["exact_match"] == {"1": 1.0, "2": 1.0, "4": 0.0}
    assert metrics["first_mismatch_zero_based"] == 2
    assert metrics["token_agreement_rate"] == pytest.approx(0.75)


def test_positive_int_csv_rejects_duplicates_and_nonpositive_values() -> None:
    assert parse_positive_int_csv("11,23,47", name="seeds") == (11, 23, 47)
    with pytest.raises(Exception, match="positive"):
        parse_positive_int_csv("0,2", name="n-values")
    with pytest.raises(Exception, match="unique"):
        parse_positive_int_csv("2,2", name="n-values")


def test_numeric_near_tie_gate_requires_observed_bound_and_full_vector_tolerance() -> None:
    diagnostic = {
        "expected_gap_to_actual_winner": 0.0,
        "actual_gap_to_expected_winner": 0.0625,
        "pairwise_absolute_perturbation": 0.0625,
        "position_max_abs": 0.25,
        "position_relative_l2": 0.0202,
    }
    assert numeric_argmax_flip_is_explained(
        diagnostic, relative_l2_tolerance=0.042
    )

    large_unexplained_margin = dict(
        diagnostic,
        expected_gap_to_actual_winner=0.5,
        pairwise_absolute_perturbation=0.0625,
    )
    assert not numeric_argmax_flip_is_explained(
        large_unexplained_margin, relative_l2_tolerance=0.042
    )

    globally_large_error = dict(diagnostic, position_relative_l2=0.043)
    assert not numeric_argmax_flip_is_explained(
        globally_large_error, relative_l2_tolerance=0.042
    )
