"""Dependency-light metrics for direct-KV-transplant experiments.

All public functions return Python scalars or dictionaries containing Python
scalars, so finite results can be serialized with ``json.dumps(...,
allow_nan=False)``.  NumPy is the only required dependency.

Conventions
-----------
* Distribution divergences use natural logarithms (nats).
* ``top_k_agreement`` is set overlap divided by ``k``.  Ties are resolved by
  smaller vocabulary index, making the result deterministic.
* Relative L2 uses the reference norm.  Two zero vectors have error 0; a
  non-zero candidate against a zero reference has infinite relative error.
* Cosine error is ``1 - cosine_similarity``.  Two zero vectors are treated as
  identical (error 0), while exactly one zero vector is maximally
  non-directional (error 1).
* Spearman correlation is undefined for a constant input and returns ``None``
  in that case rather than emitting a non-JSON NaN.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np


DEFAULT_CONTINUATION_HORIZONS: tuple[int, ...] = (1, 4, 16, 64)


def _to_numpy(values: Any, *, name: str, dtype: Any = np.float64) -> np.ndarray:
    """Convert arrays (including detached CPU-capable tensors) to NumPy."""

    candidate = values
    if hasattr(candidate, "detach"):
        candidate = candidate.detach()
    if hasattr(candidate, "cpu"):
        candidate = candidate.cpu()
    if hasattr(candidate, "numpy") and not isinstance(candidate, np.ndarray):
        candidate = candidate.numpy()
    try:
        return np.asarray(candidate, dtype=dtype)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric array-like") from exc


def _as_vector(
    values: Any,
    *,
    name: str,
    allow_infinite: bool = False,
) -> np.ndarray:
    array = _to_numpy(values, name=name)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array")
    if np.isnan(array).any():
        raise ValueError(f"{name} must not contain NaN")
    if not allow_infinite and not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def probabilities_from_logits(logits: Any) -> np.ndarray:
    """Return a stable categorical distribution from one-dimensional logits.

    Positive infinity is interpreted as the limiting softmax distribution:
    probability is shared uniformly by all ``+inf`` entries.  ``-inf`` is a
    valid zero-probability logit, but an all-``-inf`` vector is undefined.
    NaNs raise ``ValueError``.
    """

    values = _as_vector(logits, name="logits", allow_infinite=True)
    positive_infinity = np.isposinf(values)
    if positive_infinity.any():
        probabilities = np.zeros_like(values, dtype=np.float64)
        probabilities[positive_infinity] = 1.0 / int(positive_infinity.sum())
        return probabilities

    finite = np.isfinite(values)
    if not finite.any():
        raise ValueError("logits cannot be all -inf")

    maximum = float(np.max(values[finite]))
    shifted = values - maximum
    weights = np.exp(shifted)
    normalizer = float(np.sum(weights))
    if not np.isfinite(normalizer) or normalizer <= 0.0:
        raise ValueError("logits do not define a valid probability distribution")
    return weights / normalizer


def _validate_pair(
    reference: Any,
    candidate: Any,
    *,
    allow_infinite: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    first = _as_vector(
        reference, name="reference", allow_infinite=allow_infinite
    )
    second = _as_vector(candidate, name="candidate", allow_infinite=allow_infinite)
    if first.shape != second.shape:
        raise ValueError(
            "reference and candidate must have the same one-dimensional shape"
        )
    return first, second


def _kl_from_probabilities(p: np.ndarray, q: np.ndarray) -> float:
    support = p > 0.0
    if np.any(q[support] == 0.0):
        return float("inf")
    value = np.sum(p[support] * (np.log(p[support]) - np.log(q[support])))
    # Roundoff can produce tiny negative values even though KL is non-negative.
    return float(max(0.0, float(value)))


def kl_divergence_from_logits(reference_logits: Any, candidate_logits: Any) -> float:
    """Compute ``KL(reference || candidate)`` in nats from stable softmaxes."""

    reference, candidate = _validate_pair(
        reference_logits, candidate_logits, allow_infinite=True
    )
    p = probabilities_from_logits(reference)
    q = probabilities_from_logits(candidate)
    return _kl_from_probabilities(p, q)


def js_divergence_from_logits(reference_logits: Any, candidate_logits: Any) -> float:
    """Compute symmetric Jensen-Shannon divergence in nats."""

    reference, candidate = _validate_pair(
        reference_logits, candidate_logits, allow_infinite=True
    )
    p = probabilities_from_logits(reference)
    q = probabilities_from_logits(candidate)
    mixture = 0.5 * (p + q)
    return float(
        0.5 * _kl_from_probabilities(p, mixture)
        + 0.5 * _kl_from_probabilities(q, mixture)
    )


def total_variation_from_logits(reference_logits: Any, candidate_logits: Any) -> float:
    """Compute total-variation distance between two softmax distributions."""

    reference, candidate = _validate_pair(
        reference_logits, candidate_logits, allow_infinite=True
    )
    p = probabilities_from_logits(reference)
    q = probabilities_from_logits(candidate)
    return float(0.5 * np.sum(np.abs(p - q)))


def distribution_metrics_from_logits(
    reference_logits: Any, candidate_logits: Any
) -> dict[str, float]:
    """Return KL, JS, and TV together with JSON-friendly scalar values."""

    return {
        "kl_nats": kl_divergence_from_logits(reference_logits, candidate_logits),
        "js_nats": js_divergence_from_logits(reference_logits, candidate_logits),
        "total_variation": total_variation_from_logits(
            reference_logits, candidate_logits
        ),
    }


def _top_k_indices(logits: np.ndarray, k: int) -> np.ndarray:
    # lexsort uses the final key as primary: descending logit, then lower index.
    indices = np.arange(logits.size, dtype=np.int64)
    ordering = np.lexsort((indices, -logits))
    return ordering[:k]


def top_k_agreement(reference_logits: Any, candidate_logits: Any, *, k: int) -> float:
    """Return top-k set overlap divided by k.

    The score is 1 when the two top-k sets are identical and 0 when disjoint.
    It does not require the ranks *within* the selected sets to agree.
    """

    reference, candidate = _validate_pair(
        reference_logits, candidate_logits, allow_infinite=True
    )
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError("k must be an integer")
    if k < 1 or k > reference.size:
        raise ValueError(f"k must be in [1, {reference.size}]")
    reference_set = set(_top_k_indices(reference, int(k)).tolist())
    candidate_set = set(_top_k_indices(candidate, int(k)).tolist())
    return float(len(reference_set & candidate_set) / int(k))


def relative_l2_error(reference: Any, candidate: Any) -> float:
    """Return ``||candidate-reference||_2 / ||reference||_2``.

    The zero-reference cases are handled explicitly: 0 for two zero vectors
    and positive infinity when only the candidate is non-zero.
    """

    reference_array, candidate_array = _validate_pair(reference, candidate)
    denominator = float(np.linalg.norm(reference_array))
    numerator = float(np.linalg.norm(candidate_array - reference_array))
    if denominator == 0.0:
        return 0.0 if numerator == 0.0 else float("inf")
    return float(numerator / denominator)


def cosine_similarity(reference: Any, candidate: Any) -> float:
    """Return cosine similarity with explicit semantics for zero vectors."""

    reference_array, candidate_array = _validate_pair(reference, candidate)
    reference_norm = float(np.linalg.norm(reference_array))
    candidate_norm = float(np.linalg.norm(candidate_array))
    if reference_norm == 0.0 and candidate_norm == 0.0:
        return 1.0
    if reference_norm == 0.0 or candidate_norm == 0.0:
        return 0.0
    similarity = float(
        np.dot(reference_array, candidate_array) / (reference_norm * candidate_norm)
    )
    return float(np.clip(similarity, -1.0, 1.0))


def cosine_error(reference: Any, candidate: Any) -> float:
    """Return ``1 - cosine_similarity`` (range 0 to 2)."""

    return float(1.0 - cosine_similarity(reference, candidate))


def continuation_exact_match(
    reference_tokens: Sequence[Any],
    candidate_tokens: Sequence[Any],
    *,
    horizons: Iterable[int] = DEFAULT_CONTINUATION_HORIZONS,
) -> dict[str, float]:
    """Score exact prefix continuation at each requested horizon.

    Both token sequences must contain the largest requested horizon.  Requiring
    full observation prevents a truncated continuation from being silently
    counted as either a mismatch or a successful shorter comparison.
    """

    horizon_values = tuple(horizons)
    if not horizon_values:
        raise ValueError("horizons must not be empty")
    if any(
        isinstance(horizon, bool)
        or not isinstance(horizon, (int, np.integer))
        or horizon <= 0
        for horizon in horizon_values
    ):
        raise ValueError("each horizon must be a positive integer")
    if len(set(int(horizon) for horizon in horizon_values)) != len(horizon_values):
        raise ValueError("horizons must be unique")

    maximum_horizon = max(int(horizon) for horizon in horizon_values)
    if len(reference_tokens) < maximum_horizon:
        raise ValueError(
            f"reference_tokens has length {len(reference_tokens)} but needs "
            f"at least {maximum_horizon}"
        )
    if len(candidate_tokens) < maximum_horizon:
        raise ValueError(
            f"candidate_tokens has length {len(candidate_tokens)} but needs "
            f"at least {maximum_horizon}"
        )

    return {
        f"exact_match_{int(horizon)}": float(
            list(reference_tokens[: int(horizon)])
            == list(candidate_tokens[: int(horizon)])
        )
        for horizon in horizon_values
    }


def median_p95(values: Any) -> dict[str, float | int]:
    """Return sample count, median, and linearly interpolated 95th percentile."""

    array = _as_vector(values, name="values")
    return {
        "n": int(array.size),
        "median": float(np.median(array)),
        "p95": float(np.quantile(array, 0.95, method="linear")),
    }


def bootstrap_confidence_interval(
    values: Any,
    *,
    seed: int,
    statistic: Callable[[np.ndarray], float] = np.mean,
    confidence_level: float = 0.95,
    n_resamples: int = 10_000,
) -> dict[str, float | int]:
    """Return a deterministic percentile-bootstrap confidence interval.

    ``seed`` is intentionally mandatory.  This is an ordinary i.i.d. bootstrap;
    callers with paired, clustered, or repeated-measures data should bootstrap
    the appropriate independent unit before calling or implement a design-aware
    resampler.
    """

    array = _as_vector(values, name="values")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")
    if not (0.0 < confidence_level < 1.0) or not np.isfinite(confidence_level):
        raise ValueError("confidence_level must be finite and strictly between 0 and 1")
    if (
        isinstance(n_resamples, bool)
        or not isinstance(n_resamples, (int, np.integer))
        or n_resamples < 1
    ):
        raise ValueError("n_resamples must be a positive integer")
    if not callable(statistic):
        raise ValueError("statistic must be callable")

    estimate = _scalar_statistic(statistic, array)
    generator = np.random.default_rng(int(seed))
    bootstrap_estimates = np.empty(int(n_resamples), dtype=np.float64)
    for index in range(int(n_resamples)):
        sample_indices = generator.integers(0, array.size, size=array.size)
        bootstrap_estimates[index] = _scalar_statistic(
            statistic, array[sample_indices]
        )

    alpha = 1.0 - float(confidence_level)
    lower, upper = np.quantile(
        bootstrap_estimates,
        [alpha / 2.0, 1.0 - alpha / 2.0],
        method="linear",
    )
    return {
        "n": int(array.size),
        "estimate": float(estimate),
        "lower": float(lower),
        "upper": float(upper),
        "confidence_level": float(confidence_level),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
    }


def _scalar_statistic(
    statistic: Callable[[np.ndarray], float], values: np.ndarray
) -> float:
    result = np.asarray(statistic(values))
    if result.ndim != 0:
        raise ValueError("statistic must return a scalar")
    value = float(result)
    if not np.isfinite(value):
        raise ValueError("statistic must return a finite scalar")
    return value


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Return one-based average ranks, matching scipy.stats.rankdata."""

    ordering = np.argsort(values, kind="mergesort")
    sorted_values = values[ordering]
    ranks = np.empty(values.size, dtype=np.float64)
    start = 0
    while start < values.size:
        stop = start + 1
        while stop < values.size and sorted_values[stop] == sorted_values[start]:
            stop += 1
        average_rank = 0.5 * ((start + 1) + stop)
        ranks[ordering[start:stop]] = average_rank
        start = stop
    return ranks


def spearman_correlation(x: Any, y: Any) -> float | None:
    """Return tie-aware Spearman's rho without requiring SciPy.

    Inputs must be finite one-dimensional arrays of equal length and contain at
    least two observations.  If either input is constant, rho is statistically
    undefined and ``None`` is returned.
    """

    first, second = _validate_pair(x, y)
    if first.size < 2:
        raise ValueError("Spearman correlation requires at least two observations")
    first_ranks = _average_ranks(first)
    second_ranks = _average_ranks(second)
    first_centered = first_ranks - np.mean(first_ranks)
    second_centered = second_ranks - np.mean(second_ranks)
    denominator = float(
        np.linalg.norm(first_centered) * np.linalg.norm(second_centered)
    )
    if denominator == 0.0:
        return None
    correlation = float(np.dot(first_centered, second_centered) / denominator)
    correlation = float(np.clip(correlation, -1.0, 1.0))
    if np.isclose(correlation, 1.0, rtol=0.0, atol=1e-15):
        return 1.0
    if np.isclose(correlation, -1.0, rtol=0.0, atol=1e-15):
        return -1.0
    return correlation
