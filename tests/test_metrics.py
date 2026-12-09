from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest


MODULE_PATH = Path(__file__).parents[1] / "src" / "direct_kv" / "metrics.py"


def load_module():
    spec = importlib.util.spec_from_file_location("direct_kv_metrics", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


metrics = load_module()


def test_distribution_identities_and_json_scalars() -> None:
    logits = np.array([-1000.0, 0.0, 1000.0])
    result = metrics.distribution_metrics_from_logits(logits, logits.copy())

    assert result == {"kl_nats": 0.0, "js_nats": 0.0, "total_variation": 0.0}
    assert all(type(value) is float for value in result.values())
    json.dumps(result, allow_nan=False)


def test_distribution_metrics_match_known_binary_distributions() -> None:
    p = np.array([0.75, 0.25])
    q = np.array([0.50, 0.50])
    p_logits = np.log(p)
    q_logits = np.log(q)

    expected_kl = float(np.sum(p * np.log(p / q)))
    mixture = 0.5 * (p + q)
    expected_js = 0.5 * float(np.sum(p * np.log(p / mixture))) + 0.5 * float(
        np.sum(q * np.log(q / mixture))
    )

    assert metrics.kl_divergence_from_logits(p_logits, q_logits) == pytest.approx(
        expected_kl
    )
    assert metrics.js_divergence_from_logits(p_logits, q_logits) == pytest.approx(
        expected_js
    )
    assert metrics.total_variation_from_logits(p_logits, q_logits) == pytest.approx(
        0.25
    )


def test_infinite_logits_use_limiting_softmax_and_nan_is_rejected() -> None:
    probabilities = metrics.probabilities_from_logits([math.inf, 0.0, math.inf])
    assert probabilities.tolist() == [0.5, 0.0, 0.5]

    opposite_a = [math.inf, -math.inf]
    opposite_b = [-math.inf, math.inf]
    assert math.isinf(metrics.kl_divergence_from_logits(opposite_a, opposite_b))
    assert metrics.js_divergence_from_logits(opposite_a, opposite_b) == pytest.approx(
        math.log(2.0)
    )
    assert metrics.total_variation_from_logits(opposite_a, opposite_b) == 1.0

    with pytest.raises(ValueError, match="NaN"):
        metrics.probabilities_from_logits([0.0, math.nan])
    with pytest.raises(ValueError, match="all -inf"):
        metrics.probabilities_from_logits([-math.inf, -math.inf])


def test_top_k_agreement_and_deterministic_ties() -> None:
    reference = [5.0, 4.0, 3.0, 2.0]
    candidate = [5.0, 1.0, 4.0, 3.0]
    assert metrics.top_k_agreement(reference, candidate, k=1) == 1.0
    assert metrics.top_k_agreement(reference, candidate, k=2) == 0.5

    # A tie selects lower vocabulary indices in both inputs.
    assert metrics.top_k_agreement([1.0, 1.0, 0.0], [2.0, 2.0, 0.0], k=1) == 1.0
    with pytest.raises(ValueError, match="k must be"):
        metrics.top_k_agreement(reference, candidate, k=0)


def test_vector_errors_include_explicit_zero_semantics() -> None:
    assert metrics.relative_l2_error([1.0, 2.0], [1.0, 2.0]) == 0.0
    assert metrics.relative_l2_error([0.0, 0.0], [0.0, 0.0]) == 0.0
    assert math.isinf(metrics.relative_l2_error([0.0, 0.0], [1.0, 0.0]))
    assert metrics.cosine_error([0.0, 0.0], [0.0, 0.0]) == 0.0
    assert metrics.cosine_error([0.0, 0.0], [1.0, 0.0]) == 1.0
    assert metrics.cosine_error([1.0, 0.0], [-1.0, 0.0]) == 2.0

    with pytest.raises(ValueError, match="finite"):
        metrics.relative_l2_error([1.0, math.inf], [1.0, 2.0])
    with pytest.raises(ValueError, match="NaN"):
        metrics.cosine_error([1.0, math.nan], [1.0, 2.0])


def test_continuation_exact_match_at_required_horizons() -> None:
    reference = list(range(64))
    candidate = reference.copy()
    candidate[4] = -1

    result = metrics.continuation_exact_match(reference, candidate)
    assert result == {
        "exact_match_1": 1.0,
        "exact_match_4": 1.0,
        "exact_match_16": 0.0,
        "exact_match_64": 0.0,
    }
    json.dumps(result, allow_nan=False)

    with pytest.raises(ValueError, match="needs at least 64"):
        metrics.continuation_exact_match(reference[:16], candidate[:16])


def test_median_p95_is_finite_and_interpolated() -> None:
    result = metrics.median_p95([1.0, 2.0, 3.0, 4.0])
    assert result == {"n": 4, "median": 2.5, "p95": pytest.approx(3.85)}
    json.dumps(result, allow_nan=False)

    with pytest.raises(ValueError, match="finite"):
        metrics.median_p95([1.0, math.inf])


def test_bootstrap_confidence_interval_is_seeded_and_json_serializable() -> None:
    first = metrics.bootstrap_confidence_interval(
        [1.0, 2.0, 3.0, 8.0], seed=17, n_resamples=500
    )
    second = metrics.bootstrap_confidence_interval(
        [1.0, 2.0, 3.0, 8.0], seed=17, n_resamples=500
    )
    assert first == second
    assert first["estimate"] == 3.5
    assert first["lower"] <= first["estimate"] <= first["upper"]
    assert first["seed"] == 17
    json.dumps(first, allow_nan=False)

    constant = metrics.bootstrap_confidence_interval(
        [3.0, 3.0, 3.0], seed=9, n_resamples=100
    )
    assert constant["estimate"] == constant["lower"] == constant["upper"] == 3.0


def test_spearman_fallback_handles_order_ties_constants_and_bad_values() -> None:
    assert metrics.spearman_correlation([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert metrics.spearman_correlation([1, 2, 3, 4], [40, 30, 20, 10]) == -1.0
    tied = metrics.spearman_correlation([1, 1, 2, 3], [4, 4, 8, 10])
    assert tied == pytest.approx(1.0)
    assert metrics.spearman_correlation([1, 1, 1], [1, 2, 3]) is None

    with pytest.raises(ValueError, match="finite"):
        metrics.spearman_correlation([1.0, math.inf], [1.0, 2.0])
    with pytest.raises(ValueError, match="NaN"):
        metrics.spearman_correlation([1.0, math.nan], [1.0, 2.0])
