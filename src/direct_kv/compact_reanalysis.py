"""Dependency-light helpers for public compact reanalysis.

The compact reanalysis entry points operate only on derived CSV tables and
submitted aggregate JSON files.  They deliberately do not import historical
experiment runners, private protocol records, or raw per-case tensor payloads.
"""

from __future__ import annotations

import csv
import json
import math
import os
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


class CompactReanalysisError(RuntimeError):
    """Raised when compact evidence is incomplete or disagrees with results."""


def load_json_object(path: Path) -> dict[str, Any]:
    """Load a JSON object from *path* with a clear error message."""

    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CompactReanalysisError(f"cannot read JSON object {path}: {error}") from error
    if not isinstance(value, dict):
        raise CompactReanalysisError(f"expected a JSON object: {path}")
    return value


def load_csv_rows(path: Path, required_fields: Sequence[str]) -> list[dict[str, str]]:
    """Load a derived CSV and require the columns used by an audit."""

    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames
            if fields is None:
                raise CompactReanalysisError(f"CSV has no header: {path}")
            missing = sorted(set(required_fields) - set(fields))
            if missing:
                raise CompactReanalysisError(
                    f"CSV {path} is missing required columns: {', '.join(missing)}"
                )
            rows = list(reader)
    except OSError as error:
        raise CompactReanalysisError(f"cannot read CSV {path}: {error}") from error
    if not rows:
        raise CompactReanalysisError(f"CSV contains no rows: {path}")
    return rows


def finite_float(value: Any, *, name: str) -> float:
    """Parse a finite floating-point field."""

    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise CompactReanalysisError(f"{name} is not numeric: {value!r}") from error
    if not math.isfinite(result):
        raise CompactReanalysisError(f"{name} is not finite")
    return result


def exact_int(value: Any, *, name: str) -> int:
    """Parse an integer without accepting a fractional numeric string."""

    try:
        result = int(value)
    except (TypeError, ValueError) as error:
        raise CompactReanalysisError(f"{name} is not an integer: {value!r}") from error
    if str(result) != str(value).strip():
        raise CompactReanalysisError(f"{name} is not a canonical integer: {value!r}")
    return result


def assert_close(
    actual: Any,
    expected: Any,
    *,
    name: str,
    tolerance: float = 1e-12,
) -> None:
    """Require exact-enough agreement with a submitted aggregate."""

    actual_value = finite_float(actual, name=f"{name}.actual")
    expected_value = finite_float(expected, name=f"{name}.expected")
    if not math.isclose(actual_value, expected_value, rel_tol=0.0, abs_tol=tolerance):
        raise CompactReanalysisError(
            f"{name} differs: recomputed={actual_value:.17g}, "
            f"submitted={expected_value:.17g}"
        )


def assert_equal(actual: Any, expected: Any, *, name: str) -> None:
    """Require structural agreement with a submitted decision."""

    if actual != expected:
        raise CompactReanalysisError(
            f"{name} differs: recomputed={actual!r}, submitted={expected!r}"
        )


def validate_equal_strata(
    labels: Sequence[int],
    *,
    expected_labels: Sequence[int] = (11, 23, 47),
    cases_per_label: int = 30,
) -> np.ndarray:
    """Validate the paper's 30/30/30 case-level bootstrap population."""

    result = np.asarray(labels, dtype=np.int64)
    if result.ndim != 1:
        raise CompactReanalysisError("bootstrap labels must be one-dimensional")
    wanted = Counter({int(label): cases_per_label for label in expected_labels})
    if Counter(result.tolist()) != wanted:
        raise CompactReanalysisError(
            f"bootstrap strata differ: observed={dict(Counter(result.tolist()))}, "
            f"expected={dict(wanted)}"
        )
    return result


def stratified_bootstrap_group_major(
    labels: Sequence[int],
    *,
    resamples: int,
    seed: int,
    expected_labels: Sequence[int] = (11, 23, 47),
    cases_per_label: int = 30,
) -> np.ndarray:
    """Reproduce the group-major paired bootstrap used by A4 and A8."""

    values = validate_equal_strata(
        labels,
        expected_labels=expected_labels,
        cases_per_label=cases_per_label,
    )
    if resamples <= 0:
        raise CompactReanalysisError("bootstrap resamples must be positive")
    generator = np.random.default_rng(seed)
    output = np.empty((resamples, values.size), dtype=np.int64)
    cursor = 0
    for label in expected_labels:
        positions = np.flatnonzero(values == int(label))
        draws = generator.integers(
            0, positions.size, size=(resamples, positions.size)
        )
        output[:, cursor : cursor + positions.size] = positions[draws]
        cursor += positions.size
    return output


def stratified_bootstrap_replicate_major(
    labels: Sequence[int],
    *,
    resamples: int,
    seed: int,
    expected_labels: Sequence[int] = (11, 23, 47),
    cases_per_label: int = 30,
) -> np.ndarray:
    """Reproduce the replicate-major paired bootstrap used by A6."""

    values = validate_equal_strata(
        labels,
        expected_labels=expected_labels,
        cases_per_label=cases_per_label,
    )
    if resamples <= 0:
        raise CompactReanalysisError("bootstrap resamples must be positive")
    groups = [np.flatnonzero(values == int(label)) for label in expected_labels]
    generator = np.random.default_rng(seed)
    output = np.empty((resamples, values.size), dtype=np.int64)
    for replicate in range(resamples):
        cursor = 0
        for group in groups:
            sample = generator.choice(group, size=group.size, replace=True)
            output[replicate, cursor : cursor + group.size] = sample
            cursor += group.size
    return output


def percentile_summary(point: float, bootstrap: np.ndarray) -> dict[str, float]:
    """Return the paper's linear 95% percentile interval."""

    draws = np.asarray(bootstrap, dtype=np.float64)
    if draws.ndim != 1 or draws.size == 0 or not np.isfinite(draws).all():
        raise CompactReanalysisError("percentile bootstrap must be a finite vector")
    low, high = np.quantile(draws, (0.025, 0.975), method="linear")
    return {
        "point_estimate": float(point),
        "percentile_ci95_low": float(low),
        "percentile_ci95_high": float(high),
        "bootstrap_standard_error": float(draws.std(ddof=1)),
    }


def max_t_simultaneous_intervals(
    point_estimates: Sequence[float], bootstrap_estimates: np.ndarray
) -> dict[str, Any]:
    """Recompute the paper's two-sided 95% max-T interval family."""

    points = np.asarray(point_estimates, dtype=np.float64)
    estimates = np.asarray(bootstrap_estimates, dtype=np.float64)
    if (
        points.ndim != 1
        or estimates.ndim != 2
        or estimates.shape[1] != points.size
        or estimates.shape[0] == 0
        or not np.isfinite(points).all()
        or not np.isfinite(estimates).all()
    ):
        raise CompactReanalysisError("max-T inputs are incomplete or non-finite")
    standard_errors = estimates.std(axis=0, ddof=1)
    active = standard_errors > 0.0
    if np.any(active):
        standardized = np.abs(
            (estimates[:, active] - points[active]) / standard_errors[active]
        )
        critical = float(
            np.quantile(standardized.max(axis=1), 0.95, method="linear")
        )
    else:
        critical = 0.0
    low = points - critical * standard_errors
    high = points + critical * standard_errors
    low[~active] = points[~active]
    high[~active] = points[~active]
    return {
        "critical_value": critical,
        "bootstrap_standard_error": [float(value) for value in standard_errors],
        "ci95_low": [float(value) for value in low],
        "ci95_high": [float(value) for value in high],
        "degenerate": [bool(value) for value in ~active],
        "active_conditions": int(active.sum()),
        "bootstrap_resamples": int(estimates.shape[0]),
    }


def centered_bootstrap_p_value(point: float, draws: np.ndarray) -> float:
    """Return the frozen two-sided centered-bootstrap p-value."""

    values = np.asarray(draws, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise CompactReanalysisError("contrast bootstrap must be a finite vector")
    extreme = np.count_nonzero(np.abs(values - point) >= abs(point))
    return float((1 + extreme) / (values.size + 1))


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Apply the paper's stable-order Holm step-down adjustment."""

    values = np.asarray(p_values, dtype=np.float64)
    if (
        values.ndim != 1
        or values.size == 0
        or not np.isfinite(values).all()
        or np.any(values < 0.0)
        or np.any(values > 1.0)
    ):
        raise CompactReanalysisError("Holm inputs must be p-values in [0, 1]")
    order = np.argsort(values, kind="stable")
    adjusted_sorted = np.empty(values.size, dtype=np.float64)
    running = 0.0
    for rank, original_index in enumerate(order):
        candidate = min(1.0, float((values.size - rank) * values[original_index]))
        running = max(running, candidate)
        adjusted_sorted[rank] = running
    adjusted = np.empty(values.size, dtype=np.float64)
    adjusted[order] = adjusted_sorted
    return [float(value) for value in adjusted]


def write_json_or_stdout(payload: Mapping[str, Any], output: Path | None) -> None:
    """Write deterministic JSON atomically, or print it when output is absent."""

    encoded = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if output is None:
        print(encoded, end="")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(encoded, encoding="utf-8")
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
