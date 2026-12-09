from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from verify_e5_reanalysis import ComparisonError, compare_json  # noqa: E402


def test_compare_json_accepts_machine_epsilon_float_difference() -> None:
    differences: list[dict[str, object]] = []
    compare_json(
        {"gate": True, "value": 0.1234567890123456},
        {"gate": True, "value": 0.12345678901234562},
        differences=differences,
    )
    assert len(differences) == 1


def test_compare_json_rejects_scientifically_material_difference() -> None:
    with pytest.raises(ComparisonError, match="numeric mismatch"):
        compare_json(
            {"value": 0.1},
            {"value": 0.10000001},
            differences=[],
        )


def test_compare_json_requires_exact_discrete_fields() -> None:
    with pytest.raises(ComparisonError, match="string mismatch"):
        compare_json(
            {"decision": "localized"},
            {"decision": "distributed"},
            differences=[],
        )
