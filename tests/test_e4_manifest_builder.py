from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from prepare_e4_wikitext import (  # noqa: E402
    B_TOKENS,
    CONTENT_SEEDS,
    EXAMPLES_PER_SEED,
    PRIMARY_L,
    build_regime_record,
    candidate_grid,
    choose_bridge_indices,
    repository_relative,
    select_starts,
    write_json_atomic,
)


def test_frozen_grid_and_global_selection_are_deterministic_and_disjoint() -> None:
    token_stream_length = 120_000
    grid = candidate_grid(token_stream_length)
    assert grid[0] == 128
    assert grid[1] - grid[0] == 704
    first, warmup, grid_size = select_starts(token_stream_length)
    second, second_warmup, second_grid_size = select_starts(token_stream_length)
    assert first == second
    assert warmup == second_warmup
    assert grid_size == second_grid_size == len(grid)
    assert len(first) == len(CONTENT_SEEDS) * EXAMPLES_PER_SEED == 90
    assert len({sample["start"] for sample in first}) == 90
    assert [sample["content_seed"] for sample in first[:30]] == [11] * 30
    assert [sample["content_seed"] for sample in first[30:60]] == [23] * 30
    assert [sample["content_seed"] for sample in first[60:]] == [47] * 30
    intervals = sorted(
        (sample["start"] - 128, sample["start"] + PRIMARY_L + B_TOKENS)
        for sample in first
    )
    assert all(left[1] <= right[0] for left, right in zip(intervals, intervals[1:]))


def test_grid_includes_exactly_fitting_primary_window() -> None:
    assert candidate_grid(128 + PRIMARY_L + B_TOKENS) == [128]


def test_bridge_selection_wraps_without_touching_local_evaluation_interval() -> None:
    indices, metadata = choose_bridge_indices(
        token_stream_length=10_000,
        sample_start=1_000,
        global_index=7,
        n_value=2_048,
        span_length=512,
        regime_salt=15_401,
    )
    local = set(range(872, 1_576))
    assert len(indices) == 1_344
    assert local.isdisjoint(indices)
    assert metadata["source_indices_disjoint_from_local_C_A_B"] is True


def test_primary_and_low_copy_use_different_frozen_B_intervals() -> None:
    stream = list(range(20_000))
    primary = build_regime_record(
        stream,
        sample_start=2_000,
        global_index=0,
        n_value=2_048,
        span_length=512,
        regime_salt=0,
    )
    low = build_regime_record(
        stream,
        sample_start=2_000,
        global_index=0,
        n_value=2_048,
        span_length=32,
        regime_salt=7_919,
    )
    assert primary["stream_intervals"]["B"] == [2512, 2576]
    assert low["stream_intervals"]["B"] == [2032, 2096]
    assert primary["token_hashes"]["B"] != low["token_hashes"]["B"]
    assert primary["maximum_consumed_position_id_with_B"] == 2623
    assert low["maximum_consumed_position_id_with_B"] == 2143


def test_json_publication_is_atomic_and_paths_are_repository_relative(tmp_path) -> None:
    output = PROJECT_ROOT / "results" / "e4" / "unit-test-atomic.json"
    try:
        write_json_atomic(output, {"complete": True, "value": 7})
        expected = '{\n  "complete": true,\n  "value": 7\n}\n'
        assert output.read_text(encoding="utf-8") == expected
        assert repository_relative(output) == "results/e4/unit-test-atomic.json"
        outside = tmp_path / "outside.json"
        try:
            repository_relative(outside)
        except ValueError:
            pass
        else:
            raise AssertionError("outside-repository artifact path was accepted")
    finally:
        output.unlink(missing_ok=True)
