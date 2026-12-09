from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest
import torch


PROJECT_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from direct_kv.cache_interventions import (  # noqa: E402
    normalized_token_error_scores,
    protocol_hash_random_indices,
    restoration_budget,
    restore_segment_from_gold,
    select_indices,
    squared_error_scores,
)


def make_segment(
    *,
    layers: int = 3,
    batch: int = 2,
    heads: int = 2,
    tokens: int = 6,
    head_dim: int = 4,
    dtype: torch.dtype = torch.float64,
    offset: float = 0.0,
) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    elements = batch * heads * tokens * head_dim
    result = []
    for layer in range(layers):
        base = torch.arange(elements, dtype=dtype).reshape(
            batch, heads, tokens, head_dim
        )
        key = base + offset + 10_000 * layer
        value = base + offset + 10_000 * layer + 1_000
        result.append((key, value))
    return tuple(result)


def snapshot(
    segment: tuple[tuple[torch.Tensor, torch.Tensor], ...]
) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    return tuple((key.clone(), value.clone()) for key, value in segment)


def assert_segment_equal(
    actual: tuple[tuple[torch.Tensor, torch.Tensor], ...],
    expected: tuple[tuple[torch.Tensor, torch.Tensor], ...],
) -> None:
    assert len(actual) == len(expected)
    for actual_pair, expected_pair in zip(actual, expected, strict=True):
        for actual_tensor, expected_tensor in zip(
            actual_pair, expected_pair, strict=True
        ):
            torch.testing.assert_close(actual_tensor, expected_tensor, rtol=0, atol=0)


def test_front_center_tail_selection_has_frozen_exact_semantics() -> None:
    assert select_indices(10, 3, "front") == (0, 1, 2)
    assert select_indices(10, 3, "center") == (3, 4, 5)
    assert select_indices(10, 3, "tail") == (7, 8, 9)
    assert select_indices(9, 4, "center") == (2, 3, 4, 5)
    assert select_indices(7, 0, "front") == ()
    assert select_indices(7, 7, "center") == tuple(range(7))


def test_hash_random_is_domain_stable_sorted_and_keyed() -> None:
    first = select_indices(20, 6, "hash-random", hash_key="case-11")
    second = select_indices(20, 6, "hash-random", hash_key="case-11")
    other = select_indices(20, 6, "hash-random", hash_key="case-23")
    assert first == second == tuple(sorted(first))
    assert len(first) == len(set(first)) == 6
    assert first != other

    # Lock the algorithm, including its domain separator and integer encoding.
    assert first == (2, 6, 8, 11, 14, 17)
    assert hashlib.sha256(repr(first).encode()).hexdigest() == (
        "357bda5fb69754c460aff712c19460e1dde3a708a5d940e859a29e4b4346502b"
    )


def test_protocol_hash_random_matches_exact_frozen_utf8_formula() -> None:
    observed = protocol_hash_random_indices(20, 3, "sample-11", "0.15")
    manually_ranked = sorted(
        range(20),
        key=lambda token_index: (
            hashlib.sha256(
                f"e5-token-random-v1|sample-11|0.15|{token_index}".encode("utf-8")
            ).digest(),
            token_index,
        ),
    )
    assert observed == tuple(sorted(manually_ranked[:3]))
    assert observed == (0, 14, 15)

    with pytest.raises(ValueError, match="budget_label"):
        protocol_hash_random_indices(20, 3, "sample-11", "15%")
    with pytest.raises(ValueError, match="ceil"):
        protocol_hash_random_indices(20, 4, "sample-11", "0.15")
    with pytest.raises(ValueError, match="case_id"):
        protocol_hash_random_indices(20, 3, "", "0.15")


def test_top_error_is_descending_with_lower_index_tie_break() -> None:
    scores = [0.1, 4.0, 4.0, 2.0, 7.0, 0.0]
    assert select_indices(6, 3, "top-error", error_scores=scores) == (1, 2, 4)
    assert select_indices(
        6, 2, "top-error", error_scores=torch.tensor(scores)
    ) == (1, 4)


@pytest.mark.parametrize(
    ("args", "kwargs", "error"),
    [
        ((True, 1, "front"), {}, TypeError),
        ((4, True, "front"), {}, TypeError),
        ((0, 0, "front"), {}, ValueError),
        ((4, 5, "front"), {}, ValueError),
        ((4, 1, "unknown"), {}, ValueError),
        ((4, 1, "hash-random"), {}, ValueError),
        ((4, 1, "front"), {"hash_key": "unused"}, ValueError),
        ((4, 1, "top-error"), {}, ValueError),
        ((4, 1, "front"), {"error_scores": [0, 1, 2, 3]}, ValueError),
        ((4, 1, "top-error"), {"error_scores": [0, 1]}, ValueError),
        ((4, 1, "top-error"), {"error_scores": [0, -1, 2, 3]}, ValueError),
        ((4, 1, "top-error"), {"error_scores": [0, 1, float("nan"), 3]}, ValueError),
    ],
)
def test_selector_rejects_ambiguous_or_invalid_inputs(
    args: tuple[object, object, object], kwargs: dict[str, object], error: type[Exception]
) -> None:
    with pytest.raises(error):
        select_indices(*args, **kwargs)  # type: ignore[arg-type]


def test_squared_error_scores_are_exact_for_token_and_layer_axes() -> None:
    gold = make_segment(layers=2, batch=1, heads=1, tokens=3, head_dim=2)
    candidate = snapshot(gold)
    candidate[0][0][..., 1, :] += 2.0  # token 1 key: 2 values * 2^2 = 8
    candidate[1][1][..., 2, :] += 3.0  # token 2 value: 2 values * 3^2 = 18

    assert squared_error_scores(candidate, gold, axis="token") == pytest.approx(
        (0.0, 8.0, 18.0)
    )
    assert squared_error_scores(candidate, gold, axis="layer") == pytest.approx(
        (8.0, 18.0)
    )
    assert squared_error_scores(
        candidate, gold, axis="token", components="key"
    ) == pytest.approx((0.0, 8.0, 0.0))
    scores = squared_error_scores(candidate, gold, axis="token")
    assert select_indices(3, 1, "top-error", error_scores=scores) == (2,)


def test_normalized_token_error_scores_match_frozen_layer_component_formula() -> None:
    # Two layers and two components, with one scalar per token.  Gold energies
    # deliberately differ so the test fails if raw SSE is used for ranking.
    gold = (
        (
            torch.tensor([[[[2.0], [2.0], [2.0]]]]),
            torch.tensor([[[[4.0], [4.0], [4.0]]]]),
        ),
        (
            torch.tensor([[[[5.0], [5.0], [5.0]]]]),
            torch.tensor([[[[10.0], [10.0], [10.0]]]]),
        ),
    )
    candidate = snapshot(gold)
    # Contributions after per-(layer,component) normalization:
    # token 0: layer0 K => 4 / 4 = 1
    # token 1: layer0 V => 16 / 16 = 1
    # token 2: layer1 V => 100 / 100 = 1
    # Each is then divided by 2 layers * 2 components = 4.
    candidate[0][0][..., 0, :] += 2.0
    candidate[0][1][..., 1, :] += 4.0
    candidate[1][1][..., 2, :] += 10.0
    scores = normalized_token_error_scores(candidate, gold)
    assert scores == pytest.approx((0.25, 0.25, 0.25), abs=1e-7)

    # K-only averages over two layers; only layer0 K differs.
    assert normalized_token_error_scores(
        candidate, gold, components="key"
    ) == pytest.approx((0.5, 0.0, 0.0), abs=1e-7)
    assert select_indices(3, 2, "top-error", error_scores=scores) == (0, 1)


def test_restore_changes_only_requested_token_layer_and_component() -> None:
    candidate = make_segment(offset=0.0)
    gold = make_segment(offset=500.0)
    candidate_before = snapshot(candidate)
    gold_before = snapshot(gold)

    restored = restore_segment_from_gold(
        candidate,
        gold,
        token_indices=[4, 1],
        layer_indices=[2, 0],
        components="key",
    )
    selected_tokens = {1, 4}
    selected_layers = {0, 2}
    for layer_index, (restored_pair, candidate_pair, gold_pair) in enumerate(
        zip(restored, candidate, gold, strict=True)
    ):
        for token_index in range(candidate_pair[0].shape[-2]):
            expected_key = (
                gold_pair[0][..., token_index, :]
                if layer_index in selected_layers and token_index in selected_tokens
                else candidate_pair[0][..., token_index, :]
            )
            torch.testing.assert_close(
                restored_pair[0][..., token_index, :], expected_key, rtol=0, atol=0
            )
            torch.testing.assert_close(
                restored_pair[1][..., token_index, :],
                candidate_pair[1][..., token_index, :],
                rtol=0,
                atol=0,
            )

    assert_segment_equal(candidate, candidate_before)
    assert_segment_equal(gold, gold_before)
    for output_pair, input_pair in zip(restored, candidate, strict=True):
        assert output_pair[0].data_ptr() != input_pair[0].data_ptr()
        assert output_pair[1].data_ptr() != input_pair[1].data_ptr()


@pytest.mark.parametrize("components", ["key", "value", "both"])
def test_full_and_empty_restore_controls(components: str) -> None:
    candidate = make_segment(layers=2, tokens=4)
    gold = make_segment(layers=2, tokens=4, offset=100.0)
    empty = restore_segment_from_gold(
        candidate,
        gold,
        token_indices=[],
        layer_indices=[0, 1],
        components=components,  # type: ignore[arg-type]
    )
    assert_segment_equal(empty, candidate)

    full = restore_segment_from_gold(
        candidate,
        gold,
        token_indices=range(4),
        layer_indices=range(2),
        components=components,  # type: ignore[arg-type]
    )
    for full_pair, candidate_pair, gold_pair in zip(
        full, candidate, gold, strict=True
    ):
        torch.testing.assert_close(
            full_pair[0],
            gold_pair[0] if components in {"key", "both"} else candidate_pair[0],
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            full_pair[1],
            gold_pair[1] if components in {"value", "both"} else candidate_pair[1],
            rtol=0,
            atol=0,
        )


def test_budget_accounts_exact_elements_bytes_and_fractions() -> None:
    segment = make_segment(
        layers=3, batch=2, heads=2, tokens=5, head_dim=4, dtype=torch.float32
    )
    budget = restoration_budget(
        segment,
        token_indices=[1, 3],
        layer_indices=[0, 2],
        components="key",
    )
    # Each chosen layer/key/token has B*H*D = 2*2*4 = 16 elements.
    assert budget["logical_restored_elements"] == 2 * 2 * 16
    assert budget["logical_total_segment_elements"] == 3 * 2 * 2 * 2 * 5 * 4
    assert budget["logical_restored_bytes"] == 64 * 4
    assert budget["logical_total_segment_bytes"] == 480 * 4
    assert budget["restored_element_fraction"] == pytest.approx(64 / 480)
    assert budget["restored_byte_fraction"] == pytest.approx(64 / 480)
    assert budget["token_fraction"] == pytest.approx(2 / 5)
    assert budget["layer_fraction"] == pytest.approx(2 / 3)
    assert budget["selected_token_indices"] == [1, 3]
    assert budget["selected_layer_indices"] == [0, 2]
    assert "not recomputation cost" in budget["accounting_scope"]


def test_restore_and_budget_strictly_reject_bad_layouts_and_indices() -> None:
    candidate = make_segment(layers=2, tokens=4)
    gold = make_segment(layers=2, tokens=4, offset=1.0)

    with pytest.raises(ValueError, match="duplicate"):
        restore_segment_from_gold(
            candidate,
            gold,
            token_indices=[1, 1],
            layer_indices=[0],
            components="both",
        )
    with pytest.raises(IndexError, match="outside"):
        restoration_budget(
            candidate,
            token_indices=[4],
            layer_indices=[0],
            components="both",
        )
    with pytest.raises(ValueError, match="components"):
        restoration_budget(
            candidate,
            token_indices=[0],
            layer_indices=[0],
            components="kv",  # type: ignore[arg-type]
        )

    wrong_length = make_segment(layers=2, tokens=3, offset=1.0)
    with pytest.raises(ValueError, match="shape mismatch"):
        restore_segment_from_gold(
            candidate,
            wrong_length,
            token_indices=[0],
            layer_indices=[0],
            components="both",
        )

    bad_pair = list(gold)
    bad_pair[1] = (bad_pair[1][0], bad_pair[1][1].float())
    with pytest.raises(ValueError, match="dtype or device differs"):
        restore_segment_from_gold(
            candidate,
            bad_pair,
            token_indices=[0],
            layer_indices=[0],
            components="both",
        )
