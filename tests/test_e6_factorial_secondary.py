from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib.image as mpimg
import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))


def compact_artifact_omits_e6_cases() -> bool:
    return (PROJECT_ROOT / "PUBLIC_ARTIFACT_MANIFEST.csv").is_file() and not any(
        (PROJECT_ROOT / "results/raw/remote/e6/factorial_anatomy_v1").glob(
            "shard_*_of_*/cases/*.json"
        )
    )


from analyze_e6_factorial_secondary import (  # noqa: E402
    BOOTSTRAP_SEED,
    DEFAULT_AGGREGATE_ROOT,
    DEFAULT_RAW_ROOT,
    E6_CASE_SET_SHA256,
    EXPECTED_CASES,
    FACTORIAL_PATHS,
    GOLD_PATH,
    GREEDY_CASES,
    MANIFEST_SCHEMA_VERSION,
    PATH_IDS,
    RAW_PATH,
    SCHEMA_VERSION,
    TINY_PATH,
    build_analysis,
    build_interaction_rows,
    load_frozen_e6,
    max_t_simultaneous_intervals,
    run,
    stratified_bootstrap_indices,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_stratified_bootstrap_is_deterministic_and_preserves_seed_sizes() -> None:
    strata = [11, 11, 11, 23, 23, 47, 47]
    first = stratified_bootstrap_indices(strata, resamples=50, seed=BOOTSTRAP_SEED)
    second = stratified_bootstrap_indices(strata, resamples=50, seed=BOOTSTRAP_SEED)
    assert np.array_equal(first, second)
    assert first.shape == (50, len(strata))
    for replicate in first:
        assert Counter(strata[index] for index in replicate) == Counter(
            {11: 3, 23: 2, 47: 2}
        )


def test_accuracy_scale_interactions_are_zero_for_an_additive_cube() -> None:
    path_index = {path: index for index, path in enumerate(PATH_IDS)}
    points = np.zeros(len(PATH_IDS), dtype=np.float64)
    points[path_index[RAW_PATH]] = 0.1
    token_effect = {"tail05": 0.0, "tail15": 0.1, "all": 0.2}
    layer_effect = {"mid08_11": 0.0, "all": 0.3}
    component_effect = {"value": 0.0, "both": 0.4}
    for path in FACTORIAL_PATHS:
        token_field, layer_field, component_field = path.split("__")
        token = token_field.removeprefix("tokens_")
        layer = layer_field.removeprefix("layers_")
        component = component_field.removeprefix("component_")
        points[path_index[path]] = (
            token_effect[token] + layer_effect[layer] + component_effect[component]
        )
    boot = np.tile(points, (40, 1))
    rows = build_interaction_rows(points, boot, bootstrap_seed=17)
    assert len(rows) == 18
    assert {row["order"] for row in rows} == {2, 3}
    assert all(row["estimate_accuracy_pp"] == pytest.approx(0.0) for row in rows)
    assert all(row["ci95_low_pp"] == pytest.approx(0.0) for row in rows)
    assert all(row["ci95_high_pp"] == pytest.approx(0.0) for row in rows)
    assert all(row["bootstrap_seed"] == 17 for row in rows)
    assert all(row["multiplicity_adjusted"] is False for row in rows)


def test_max_t_keeps_zero_variance_cells_exact_and_covers_one_family() -> None:
    point = np.asarray([0.5, 1.0])
    bootstrap = np.asarray(
        [
            [0.4, 1.0],
            [0.5, 1.0],
            [0.6, 1.0],
            [0.55, 1.0],
        ]
    )
    low, high, critical = max_t_simultaneous_intervals(point, bootstrap)
    assert critical > 0.0
    assert low[0] < point[0] < high[0]
    assert low[1] == point[1]
    assert high[1] == point[1]


def test_real_loader_binds_frozen_case_set_budgets_and_em_references() -> None:
    if compact_artifact_omits_e6_cases():
        pytest.skip("compact artifact omits E6 case payloads by size contract")
    data = load_frozen_e6(
        PROJECT_ROOT / DEFAULT_RAW_ROOT,
        PROJECT_ROOT / DEFAULT_AGGREGATE_ROOT,
    )
    assert len(data.cases) == EXPECTED_CASES
    assert data.case_accuracy.shape == (EXPECTED_CASES, len(PATH_IDS))
    assert E6_CASE_SET_SHA256 == (
        "e4b88513bb76910e453430afa8199dab4ec7168868a0632450689e8e976a6465"
    )
    assert [row["global_index"] for row in data.cases] == list(range(EXPECTED_CASES))
    assert Counter(row["content_seed"] for row in data.cases) == Counter(
        {11: 30, 23: 30, 47: 30}
    )
    tiny_index = PATH_IDS.index(TINY_PATH)
    gold_index = PATH_IDS.index(GOLD_PATH)
    assert data.state_fraction[tiny_index] == pytest.approx(0.0042400521852576645)
    assert data.state_elements[tiny_index] == 212_992
    assert data.state_bytes[tiny_index] == 425_984
    assert data.greedy_pf_split_em[gold_index] == 30
    assert data.greedy_corpus_em[gold_index] == 29
    assert np.all(data.greedy_denominator == GREEDY_CASES)


def test_formal_analysis_reconciles_frozen_aggregates_and_all_dids() -> None:
    if compact_artifact_omits_e6_cases():
        pytest.skip("compact artifact omits E6 case payloads by size contract")
    analysis, cells, interactions = build_analysis()
    assert analysis["schema_version"] == SCHEMA_VERSION
    assert analysis["scope"]["new_model_forwards"] == 0
    assert analysis["scope"]["new_gpu_work"] is False
    assert analysis["data_validation"]["maximum_absolute_difference"] <= 2e-16
    assert analysis["data_validation"]["frozen_bootstrap_intervals_reconciled"] is True
    assert analysis["data_validation"]["max_t_recovery_intervals_reconciled"] is True
    assert analysis["data_validation"]["numeric_comparisons"] == 157
    assert len(cells) == 13
    assert len([row for row in cells if not row["is_raw_control"]]) == 12
    assert len(interactions) == 18

    by_path = {row["path_id"]: row for row in cells}
    assert by_path[RAW_PATH]["accuracy"] == pytest.approx(0.7112847222222223)
    assert by_path[GOLD_PATH]["accuracy"] == pytest.approx(0.9991319444444445)
    assert by_path[TINY_PATH]["accuracy"] == pytest.approx(0.8206597222222222)
    assert by_path[TINY_PATH]["normalized_recovery"] == pytest.approx(
        0.37997587454764786
    )
    assert by_path[RAW_PATH]["max_t_recovery_ci95_low"] is None
    assert by_path[RAW_PATH]["max_t_recovery_ci95_high"] is None
    assert by_path[GOLD_PATH]["max_t_recovery_ci95_low"] == 1.0
    assert by_path[GOLD_PATH]["max_t_recovery_ci95_high"] == 1.0
    assert by_path[TINY_PATH]["max_t_recovery_ci95_low"] == pytest.approx(
        0.3114939441791548
    )
    assert by_path[TINY_PATH]["max_t_recovery_ci95_high"] == pytest.approx(
        0.4484578049161409
    )
    assert analysis["statistics_contract"]["max_t_recovery_critical"] == pytest.approx(
        2.658435029324179
    )
    assert by_path[TINY_PATH]["greedy_pf_split_em_numerator"] == 0
    assert by_path[TINY_PATH]["greedy_corpus_em_numerator"] == 0

    composition = analysis["composition_diagnostic"]
    assert composition["product_of_marginal_recoveries"] == pytest.approx(
        0.5515627355394415
    )
    assert composition["residual_recovery"] == pytest.approx(-0.1715868609917936)
    assert composition["residual_ci95_low"] == pytest.approx(-0.19747044664882896)
    assert composition["residual_ci95_high"] == pytest.approx(-0.14461839946213909)

    by_id = {row["interaction_id"]: row for row in interactions}
    two_way = by_id["token_tail15_to_all_x_layer_mid_to_all_at_component_both"]
    assert two_way["estimate_accuracy_pp"] == pytest.approx(-3.28125)
    assert two_way["ci95_high_pp"] < 0.0
    three_way = by_id["token_tail15_to_all_x_layer_mid_to_all_x_add_k"]
    assert three_way["estimate_accuracy_pp"] == pytest.approx(-0.8333333333333304)
    assert three_way["ci95_high_pp"] < 0.0
    assert all(row["multiplicity_adjusted"] is False for row in interactions)


def test_end_to_end_outputs_are_byte_deterministic_and_explicitly_secondary(
    tmp_path: Path,
) -> None:
    if compact_artifact_omits_e6_cases():
        pytest.skip("compact artifact omits E6 case payloads by size contract")
    first = tmp_path / "first"
    second = tmp_path / "second"
    run(output=first, bootstrap_resamples=250, bootstrap_seed=101)
    run(output=second, bootstrap_resamples=250, bootstrap_seed=101)
    expected_files = {
        "analysis.json",
        "factorial_cells.csv",
        "factorial_interactions.csv",
        "factorial_heatmap.png",
        "factorial_heatmap.pdf",
        "factorial_heatmap_compact.png",
        "factorial_heatmap_compact.pdf",
        "figure_contract.md",
        "README.md",
        "manifest.json",
    }
    assert {path.name for path in first.iterdir()} == expected_files
    assert {path.name for path in second.iterdir()} == expected_files
    for name in expected_files:
        assert _sha256(first / name) == _sha256(second / name)

    analysis = json.loads((first / "analysis.json").read_text(encoding="utf-8"))
    assert analysis["scope"]["append_only"] is True
    assert analysis["scope"]["canonical_e6_files_modified"] is False
    assert analysis["data_validation"]["frozen_bootstrap_intervals_reconciled"] is False
    assert analysis["data_validation"]["max_t_recovery_intervals_reconciled"] is False
    assert analysis["statistics_contract"]["interaction_multiple_testing"].startswith(
        "none"
    )
    manifest = json.loads((first / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == MANIFEST_SCHEMA_VERSION
    for name in expected_files - {"manifest.json"}:
        assert manifest["artifacts"][name]["sha256"] == _sha256(first / name)


def test_committed_formal_output_is_complete_and_visually_inspectable() -> None:
    output = PROJECT_ROOT / "results/secondary/e6_factorial_v1"
    analysis = json.loads((output / "analysis.json").read_text(encoding="utf-8"))
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert analysis["statistics_contract"]["bootstrap_resamples"] == 10_000
    assert analysis["statistics_contract"]["bootstrap_seed"] == BOOTSTRAP_SEED
    assert analysis["data_validation"]["frozen_bootstrap_intervals_reconciled"] is True
    assert manifest["generator"]["sha256"] == _sha256(
        PROJECT_ROOT / "scripts/analyze_e6_factorial_secondary.py"
    )
    for name, record in manifest["artifacts"].items():
        assert record["sha256"] == _sha256(output / name)

    with (output / "factorial_cells.csv").open(encoding="utf-8", newline="") as handle:
        cells = list(csv.DictReader(handle))
    with (output / "factorial_interactions.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        interactions = list(csv.DictReader(handle))
    assert len(cells) == 13
    assert len(interactions) == 18
    assert Counter(row["order"] for row in interactions) == Counter({"2": 15, "3": 3})
    assert all(row["multiplicity_adjusted"] == "False" for row in interactions)
    frozen_path_rows = {
        row["path_id"]: row
        for row in csv.DictReader(
            (PROJECT_ROOT / "results/e6/factorial_anatomy_v1/path_rows.csv").open(
                encoding="utf-8", newline=""
            )
        )
    }
    for row in cells:
        frozen = frozen_path_rows[row["path_id"]]
        if row["path_id"] == RAW_PATH:
            assert row["max_t_recovery_ci95_low"] == ""
            assert row["max_t_recovery_ci95_high"] == ""
        else:
            assert float(row["max_t_recovery_ci95_low"]) == pytest.approx(
                float(frozen["max_t_recovery_ci95_low"]), abs=1e-15
            )
            assert float(row["max_t_recovery_ci95_high"]) == pytest.approx(
                float(frozen["max_t_recovery_ci95_high"]), abs=1e-15
            )

    image = mpimg.imread(output / "factorial_heatmap.png")
    assert image.ndim == 3
    assert image.shape[0] >= 900
    assert image.shape[1] >= 2000
    assert (output / "factorial_heatmap.pdf").read_bytes().startswith(b"%PDF-")
    compact = mpimg.imread(output / "factorial_heatmap_compact.png")
    assert compact.ndim == 3
    assert compact.shape[0] >= 300
    assert compact.shape[1] >= 900
    assert 2.8 <= compact.shape[1] / compact.shape[0] <= 3.2
    assert (output / "factorial_heatmap_compact.pdf").read_bytes().startswith(b"%PDF-")
    expected_figure_hashes = {
        "factorial_heatmap.pdf": "311204cdd0867ef958278bbb386d204b3eaa749f97c1f611f4bb3102a31f4f99",
        "factorial_heatmap.png": "d1df5123f6f711fc5076a373f696c093afdd384d5e44aad3cf2c0a534156740a",
        "factorial_heatmap_compact.pdf": "a7f5713d6414e4e56095c83015ac009d4204d94992c6d9d03a4b4e5a5fa85001",
        "factorial_heatmap_compact.png": "e4f019a8e7f7b46a5f11da7e448b3ec4cade0197ecdb9859023129e4303ff260",
    }
    for name, expected in expected_figure_hashes.items():
        assert _sha256(output / name) == expected
    contract = (output / "figure_contract.md").read_text(encoding="utf-8")
    assert "not recomputation" in contract
    assert "not an independence" in contract
    assert "0.43--0.46" in contract
