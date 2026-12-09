"""Pytest policy for the public release.

The release does not ship the 90 large per-case records of the marginal
anatomy audit (A4, ``results/raw/remote/e5``) or the machine-bound GPU
preflight receipts.  Tests that reopen those files are skipped when the
records are absent and run unchanged once the audit has been regenerated
locally.
"""

from __future__ import annotations

from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
E5_CASES = (
    PROJECT_ROOT
    / "results"
    / "raw"
    / "remote"
    / "e5"
    / "causal_patching_v1"
    / "shard_000_of_002"
    / "cases"
)
FULL_ONLY_MODULES = {
    "test_e6_factorial_anatomy.py",
    "test_e7_fixed_query_attention.py",
    "test_e5_horizon_secondary.py",
    "test_e6_factorial_secondary.py",
}
FULL_ONLY_NODE_IDS = {
    "test_results_pipeline.py::test_e4e_append_only_chain_is_exact_and_rejects_an_extra_artifact",
}


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    if E5_CASES.is_dir():
        return
    reason = (
        "needs the A4 per-case records and GPU preflight receipts, "
        "which are not part of the public release"
    )
    marker = pytest.mark.skip(reason=reason)
    for item in items:
        short_id = f"{item.path.name}::{item.name}"
        if item.path.name in FULL_ONLY_MODULES or short_id in FULL_ONLY_NODE_IDS:
            item.add_marker(marker)
