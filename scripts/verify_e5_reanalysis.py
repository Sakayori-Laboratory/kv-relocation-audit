#!/usr/bin/env python3
"""Compare a cross-platform E5 reanalysis with the canonical derived artifacts.

The canonical analysis is byte-addressed for paper provenance.  NumPy reduction
order and JSON float serialization can nevertheless differ at machine epsilon
across platforms.  This verifier therefore requires exact discrete structure,
an exact per-case table, and 1e-12 agreement for continuous aggregate values.
"""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any


DEFAULT_CANONICAL = Path("results/e5/causal_patching_v1")
ATOL = 1e-12
RTOL = 1e-12


class ComparisonError(RuntimeError):
    """Raised when a candidate reanalysis is not semantically equivalent."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compare_json(
    canonical: Any,
    candidate: Any,
    *,
    path: str = "$",
    differences: list[dict[str, Any]],
) -> None:
    if isinstance(canonical, bool) or canonical is None:
        if candidate != canonical or type(candidate) is not type(canonical):
            raise ComparisonError(f"discrete mismatch at {path}")
        return
    if isinstance(canonical, int):
        if type(candidate) is not int or candidate != canonical:
            raise ComparisonError(f"integer mismatch at {path}")
        return
    if isinstance(canonical, float):
        if not isinstance(candidate, (int, float)) or isinstance(candidate, bool):
            raise ComparisonError(f"numeric type mismatch at {path}")
        candidate_float = float(candidate)
        if not math.isclose(canonical, candidate_float, rel_tol=RTOL, abs_tol=ATOL):
            raise ComparisonError(
                f"numeric mismatch at {path}: {canonical!r} != {candidate!r}"
            )
        if canonical != candidate_float:
            absolute = abs(canonical - candidate_float)
            relative = absolute / max(abs(canonical), abs(candidate_float), ATOL)
            differences.append(
                {
                    "path": path,
                    "absolute_difference": absolute,
                    "relative_difference": relative,
                }
            )
        return
    if isinstance(canonical, str):
        if type(candidate) is not str or candidate != canonical:
            raise ComparisonError(f"string mismatch at {path}")
        return
    if isinstance(canonical, list):
        if not isinstance(candidate, list) or len(candidate) != len(canonical):
            raise ComparisonError(f"list mismatch at {path}")
        for index, (left, right) in enumerate(zip(canonical, candidate, strict=True)):
            compare_json(
                left,
                right,
                path=f"{path}[{index}]",
                differences=differences,
            )
        return
    if isinstance(canonical, dict):
        if not isinstance(candidate, dict) or set(candidate) != set(canonical):
            raise ComparisonError(f"object-key mismatch at {path}")
        for key in canonical:
            compare_json(
                canonical[key],
                candidate[key],
                path=f"{path}.{key}",
                differences=differences,
            )
        return
    raise ComparisonError(f"unsupported canonical type at {path}: {type(canonical)}")


def continuous_cell(value: str) -> float | None:
    lowered = value.lower()
    if "." not in lowered and "e" not in lowered:
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def compare_csv(
    canonical_path: Path,
    candidate_path: Path,
    *,
    differences: list[dict[str, Any]],
) -> None:
    with canonical_path.open(newline="", encoding="utf-8") as left_handle:
        left_rows = list(csv.reader(left_handle))
    with candidate_path.open(newline="", encoding="utf-8") as right_handle:
        right_rows = list(csv.reader(right_handle))
    if not left_rows or not right_rows or left_rows[0] != right_rows[0]:
        raise ComparisonError(f"CSV header mismatch for {canonical_path.name}")
    if len(left_rows) != len(right_rows):
        raise ComparisonError(f"CSV row-count mismatch for {canonical_path.name}")
    for row_index, (left_row, right_row) in enumerate(
        zip(left_rows, right_rows, strict=True)
    ):
        if len(left_row) != len(right_row):
            raise ComparisonError(
                f"CSV column-count mismatch for {canonical_path.name} row {row_index}"
            )
        for column_index, (left, right) in enumerate(
            zip(left_row, right_row, strict=True)
        ):
            if left == right:
                continue
            left_number = continuous_cell(left)
            right_number = continuous_cell(right)
            if (
                left_number is None
                or right_number is None
                or not math.isclose(
                    left_number, right_number, rel_tol=RTOL, abs_tol=ATOL
                )
            ):
                raise ComparisonError(
                    f"CSV mismatch for {canonical_path.name} at "
                    f"row {row_index}, column {column_index}"
                )
            absolute = abs(left_number - right_number)
            relative = absolute / max(abs(left_number), abs(right_number), ATOL)
            differences.append(
                {
                    "path": f"{canonical_path.name}[{row_index},{column_index}]",
                    "absolute_difference": absolute,
                    "relative_difference": relative,
                }
            )


def verify(canonical_root: Path, candidate_root: Path) -> dict[str, Any]:
    required = ("analysis.json", "case_rows.csv", "group_rows.csv")
    for root in (canonical_root, candidate_root):
        missing = [name for name in required if not (root / name).is_file()]
        if missing:
            raise ComparisonError(f"missing from {root}: {', '.join(missing)}")

    canonical_analysis = json.loads(
        (canonical_root / "analysis.json").read_text(encoding="utf-8")
    )
    candidate_analysis = json.loads(
        (candidate_root / "analysis.json").read_text(encoding="utf-8")
    )
    if not candidate_analysis.get("correctness_gates", {}).get("all_gates_passed"):
        raise ComparisonError("candidate analysis does not pass all frozen gates")

    differences: list[dict[str, Any]] = []
    compare_json(
        canonical_analysis,
        candidate_analysis,
        differences=differences,
    )
    compare_csv(
        canonical_root / "group_rows.csv",
        candidate_root / "group_rows.csv",
        differences=differences,
    )
    canonical_cases = canonicalized_sha256_file(canonical_root / "case_rows.csv")
    candidate_cases = canonicalized_sha256_file(candidate_root / "case_rows.csv")
    if canonical_cases != candidate_cases:
        raise ComparisonError("case_rows.csv is not byte-identical")

    return {
        "status": "PASS",
        "contract": {
            "discrete_json_and_csv_fields": "exact",
            "case_rows_csv": "byte-identical",
            "continuous_aggregate_atol": ATOL,
            "continuous_aggregate_rtol": RTOL,
        },
        "canonical_analysis_sha256": canonicalized_sha256_file(canonical_root / "analysis.json"),
        "candidate_analysis_sha256": canonicalized_sha256_file(candidate_root / "analysis.json"),
        "case_rows_sha256": canonical_cases,
        "within_tolerance_numeric_differences": len(differences),
        "max_absolute_difference": max(
            (item["absolute_difference"] for item in differences), default=0.0
        ),
        "max_relative_difference": max(
            (item["relative_difference"] for item in differences), default=0.0
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--canonical", type=Path, default=DEFAULT_CANONICAL)
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.canonical, args.candidate)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
