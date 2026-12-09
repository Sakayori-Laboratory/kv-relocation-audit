from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))


def compact_artifact_omits_e5_cases() -> bool:
    return (PROJECT_ROOT / "PUBLIC_ARTIFACT_MANIFEST.csv").is_file() and not any(
        (
            PROJECT_ROOT
            / "results/raw/remote/e5/causal_patching_v1"
        ).glob("shard_*_of_*/cases/*.json")
    )

from analyze_e5_horizon_secondary import (  # noqa: E402
    BOOTSTRAP_SEED,
    DEFAULT_E4E_ROOT,
    DEFAULT_E5_ROOT,
    E4E_CASE_SET_SHA256,
    E4E_EXPECTED_CASES,
    E5_CASE_SET_SHA256,
    E5_EXPECTED_CASES,
    E5_PATHS,
    GOLD_PATH,
    HORIZON,
    MANIFEST_SCHEMA_VERSION,
    RAW_PATH,
    SCHEMA_VERSION,
    load_e4e_cases,
    load_e5_cases,
    run,
    stratified_bootstrap_indices,
    summarize_e5_window,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_stratified_bootstrap_is_deterministic_and_preserves_strata() -> None:
    strata = [11, 11, 11, 23, 23, 47, 47]
    first = stratified_bootstrap_indices(strata, resamples=50, seed=BOOTSTRAP_SEED)
    second = stratified_bootstrap_indices(strata, resamples=50, seed=BOOTSTRAP_SEED)
    assert np.array_equal(first, second)
    assert first.shape == (50, len(strata))
    for replicate in first:
        counts = Counter(strata[index] for index in replicate)
        assert counts == Counter({11: 3, 23: 2, 47: 2})


def test_window_summary_uses_paired_case_accuracy_gap_and_recovery() -> None:
    # Six complete four-step cases are embedded in the 64-step contract. Gold
    # is perfect, raw is wrong on the first half of cases, and every tail patch
    # restores two of those three failing cases.
    gold = np.ones((6, HORIZON), dtype=np.float64)
    raw = np.ones((6, HORIZON), dtype=np.float64)
    raw[:3, :4] = 0.0
    patch = raw.copy()
    patch[:2, :4] = 1.0
    arrays = {
        GOLD_PATH: gold,
        RAW_PATH: raw,
        "token_tail_q05": patch,
        "token_tail_q15": patch,
        "token_tail_q30": patch,
    }
    indices = stratified_bootstrap_indices(
        [11, 11, 23, 23, 47, 47], resamples=200, seed=19
    )
    summary = summarize_e5_window(
        arrays, start=0, stop=4, bootstrap_indices=indices
    )
    assert summary["paths"][GOLD_PATH]["accuracy"] == 1.0
    assert summary["paths"][RAW_PATH]["accuracy"] == 0.5
    assert summary["paths"]["token_tail_q05"]["accuracy"] == pytest.approx(5 / 6)
    assert summary["gold_minus_raw_gap_pp"] == 50.0
    assert summary["paths"]["token_tail_q05"]["path_minus_raw_gain_pp"] == pytest.approx(
        100 / 3
    )
    assert summary["paths"]["token_tail_q05"]["normalized_recovery"] == pytest.approx(
        2 / 3
    )


def test_real_loaders_bind_exact_frozen_case_sets_and_pairing() -> None:
    if compact_artifact_omits_e5_cases():
        pytest.skip("compact artifact omits E5 case payloads by size contract")
    e5_cases, e5_arrays = load_e5_cases(PROJECT_ROOT / DEFAULT_E5_ROOT)
    e4e_cases, e4e_arrays = load_e4e_cases(PROJECT_ROOT / DEFAULT_E4E_ROOT)
    assert len(e5_cases) == E5_EXPECTED_CASES
    assert len(e4e_cases) == E4E_EXPECTED_CASES
    assert E5_CASE_SET_SHA256 == (
        "5b2f2335f653e34795988d3adde8265e30450f3832b5e5b092396fcfa62b4fd0"
    )
    assert E4E_CASE_SET_SHA256 == (
        "c19a39d179e24e720cef7f2526078aa245c370a419a1efaa3109e89854c84404"
    )
    assert [row["global_index"] for row in e5_cases] == list(range(E5_EXPECTED_CASES))
    assert [row["global_index"] for row in e4e_cases] == list(range(E4E_EXPECTED_CASES))
    assert set(e5_arrays) == set(E5_PATHS)
    assert all(matrix.shape == (E5_EXPECTED_CASES, HORIZON) for matrix in e5_arrays.values())
    assert all(
        matrix.shape == (E4E_EXPECTED_CASES, HORIZON)
        for matrix in e4e_arrays.values()
    )


def test_end_to_end_outputs_are_byte_deterministic_and_explicitly_secondary(
    tmp_path: Path,
) -> None:
    if compact_artifact_omits_e5_cases():
        pytest.skip("compact artifact omits E5 case payloads by size contract")
    first = tmp_path / "first"
    second = tmp_path / "second"
    # A smaller bootstrap count keeps the end-to-end test cheap; the committed
    # artifact test below enforces the formal 10,000-replicate result.
    run(output=first, bootstrap_resamples=200)
    run(output=second, bootstrap_resamples=200)
    expected_files = {
        "analysis.json",
        "per_step.csv",
        "figure.png",
        "figure.pdf",
        "README.md",
        "manifest.json",
    }
    assert {path.name for path in first.iterdir()} == expected_files
    assert {path.name for path in second.iterdir()} == expected_files
    for name in expected_files:
        assert _sha256(first / name) == _sha256(second / name)

    analysis = json.loads((first / "analysis.json").read_text(encoding="utf-8"))
    assert analysis["schema_version"] == SCHEMA_VERSION
    assert analysis["scope"]["new_model_forwards"] == 0
    assert analysis["scope"]["causal_interaction_test"] is False
    assert analysis["scope"]["deployable_repair_evaluation"] is False
    assert "no tail intervention" in analysis["scope"]["e4e_context"]
    assert analysis["statistics_contract"]["multiple_testing"].startswith("none performed")
    manifest = json.loads((first / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == MANIFEST_SCHEMA_VERSION
    for name in expected_files - {"manifest.json"}:
        assert manifest["artifacts"][name]["sha256"] == _sha256(first / name)


def test_committed_formal_output_has_expected_horizon_readout() -> None:
    output = PROJECT_ROOT / "results/secondary/e5_horizon_v1"
    analysis = json.loads((output / "analysis.json").read_text(encoding="utf-8"))
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert analysis["statistics_contract"]["bootstrap_resamples"] == 10_000
    assert analysis["sources"]["e5"]["case_set_sha256"] == E5_CASE_SET_SHA256
    assert analysis["sources"]["e4e_context_only"]["case_set_sha256"] == (
        E4E_CASE_SET_SHA256
    )
    q05 = analysis["horizon_change_summaries"]["token_tail_q05"]
    assert 0.94 < q05["early_steps_1_4_recovery"] < 0.97
    assert 0.59 < q05["late_steps_17_64_recovery"] < 0.62
    assert q05["late_minus_early_1_4_recovery_pp_ci95"][1] < 0.0
    assert manifest["generator"]["sha256"] == _sha256(
        PROJECT_ROOT / "scripts/analyze_e5_horizon_secondary.py"
    )
    for name, record in manifest["artifacts"].items():
        assert record["sha256"] == _sha256(output / name)

    with (output / "per_step.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == HORIZON * (len(E5_PATHS) + 3)
    assert all("significance" not in row for row in rows)
