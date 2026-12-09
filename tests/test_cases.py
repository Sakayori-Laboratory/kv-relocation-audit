from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from direct_kv.cases import (  # noqa: E402
    DEFAULT_SEEDS,
    DEFAULT_SPAN_LENGTHS,
    PrefixRelation,
    assemble_token_case,
    build_text_templates,
    build_token_cases,
    exact_span_ids,
)


class OfflineWordTokenizer:
    """Tiny reversible tokenizer used only to test assembly; no model download."""

    def __init__(self) -> None:
        self._piece_to_id: dict[str, int] = {}
        self._id_to_piece: dict[int, str] = {}
        self.special_token_flags: list[bool] = []

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        self.special_token_flags.append(add_special_tokens)
        pieces = re.findall(r"\s+|[\w]+|[^\w\s]", text, flags=re.UNICODE)
        ids: list[int] = []
        for piece in pieces:
            if piece not in self._piece_to_id:
                token_id = len(self._piece_to_id) + 1
                self._piece_to_id[piece] = token_id
                self._id_to_piece[token_id] = piece
            ids.append(self._piece_to_id[piece])
        return ids

    def decode(self, token_ids: list[int] | tuple[int, ...], **_: object) -> str:
        return "".join(self._id_to_piece[token_id] for token_id in token_ids)


def test_text_templates_are_deterministic_and_cover_three_seeds() -> None:
    first = build_text_templates()
    second = build_text_templates()

    assert first == second
    assert {template.seed for template in first} == set(DEFAULT_SEEDS)
    assert len(first) == len(DEFAULT_SEEDS) * len(PrefixRelation)
    for seed in DEFAULT_SEEDS:
        assert {template.relation for template in first if template.seed == seed} == set(
            PrefixRelation
        )


def test_full_grid_has_exact_token_spans_and_no_special_tokens() -> None:
    tokenizer = OfflineWordTokenizer()
    cases = build_token_cases(tokenizer)

    assert len(cases) == len(DEFAULT_SEEDS) * len(PrefixRelation) * len(
        DEFAULT_SPAN_LENGTHS
    )
    assert len({case.case_id for case in cases}) == len(cases)
    assert all(flag is False for flag in tokenizer.special_token_flags)
    for case in cases:
        case.validate()
        assert len(case.span_ids) == case.span_length
        assert (
            case.source_input_ids[
                case.source_span_start : case.source_span_start + case.span_length
            ]
            == case.span_ids
        )
        assert (
            case.target_input_ids[
                case.target_span_start : case.target_span_start + case.span_length
            ]
            == case.span_ids
        )
        assert case.span_display_text


def test_coordinate_shift_changes_only_logical_positions() -> None:
    tokenizer = OfflineWordTokenizer()
    template = next(
        template
        for template in build_text_templates((11,))
        if template.relation is PrefixRelation.COORDINATE_SHIFT
    )
    case = assemble_token_case(template, tokenizer, 32)

    assert case.source_input_ids == case.target_input_ids
    assert case.source_prefix_ids == case.target_prefix_ids
    deltas = {
        target - source
        for source, target in zip(
            case.source_span_positions, case.target_span_positions, strict=True
        )
    }
    assert deltas == {template.target_position_offset - template.source_position_offset}


@pytest.mark.parametrize(
    ("relation", "source_has_edit", "target_has_edit"),
    [
        (PrefixRelation.SMALL_INSERT, False, True),
        (PrefixRelation.SMALL_DELETE, True, False),
        (PrefixRelation.SMALL_REPLACE, True, True),
    ],
)
def test_small_prefix_edit_relations_are_exact_piecewise(
    relation: PrefixRelation,
    source_has_edit: bool,
    target_has_edit: bool,
) -> None:
    tokenizer = OfflineWordTokenizer()
    template = next(
        template
        for template in build_text_templates((23,))
        if template.relation is relation
    )
    case = assemble_token_case(template, tokenizer, 16)

    assert bool(case.source_edit_ids) is source_has_edit
    assert bool(case.target_edit_ids) is target_has_edit
    assert case.source_prefix_ids == (
        case.shared_before_ids + case.source_edit_ids + case.shared_after_ids
    )
    assert case.target_prefix_ids == (
        case.shared_before_ids + case.target_edit_ids + case.shared_after_ids
    )
    if relation is PrefixRelation.SMALL_REPLACE:
        assert case.source_edit_ids != case.target_edit_ids


def test_substantial_change_keeps_local_cue_but_changes_document() -> None:
    tokenizer = OfflineWordTokenizer()
    template = next(
        template
        for template in build_text_templates((47,))
        if template.relation is PrefixRelation.SUBSTANTIAL_CHANGE
    )
    case = assemble_token_case(template, tokenizer, 64)

    assert case.shared_before_ids == ()
    assert case.shared_after_ids
    assert case.source_edit_ids != case.target_edit_ids
    assert case.source_prefix_ids[-len(case.shared_after_ids) :] == case.shared_after_ids
    assert case.target_prefix_ids[-len(case.shared_after_ids) :] == case.shared_after_ids


def test_within_request_is_source_span_bridge_repeated_target() -> None:
    tokenizer = OfflineWordTokenizer()
    template = next(
        template
        for template in build_text_templates((11,))
        if template.relation is PrefixRelation.WITHIN_REQUEST
    )
    case = assemble_token_case(template, tokenizer, 128)

    expected = case.source_prefix_ids + case.span_ids + case.bridge_ids + case.span_ids
    assert case.is_single_request
    assert case.source_input_ids is case.target_input_ids
    assert case.source_input_ids == expected
    assert case.target_span_start == (
        case.source_span_start + case.span_length + len(case.bridge_ids)
    )
    assert case.target_span_positions[0] > case.source_span_positions[-1]


def test_exact_span_ids_are_deterministic_nested_and_exact_length() -> None:
    tokenizer = OfflineWordTokenizer()
    text = "A clear sentence describes a stable experimental record. " * 20
    span_512 = exact_span_ids(tokenizer, text, 512, seed=23)

    assert span_512 == exact_span_ids(tokenizer, text, 512, seed=23)
    for length in DEFAULT_SPAN_LENGTHS:
        assert exact_span_ids(tokenizer, text, length, seed=23) == span_512[:length]


@pytest.mark.parametrize("bad_length", [0, 3, 5, 1024])
def test_unsupported_lengths_fail_before_experiment(bad_length: int) -> None:
    tokenizer = OfflineWordTokenizer()
    template = build_text_templates((11,))[0]

    with pytest.raises(ValueError, match="span lengths"):
        assemble_token_case(template, tokenizer, bad_length)
