from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest


transformers = pytest.importorskip("transformers")
if transformers.__version__ != "5.14.1":
    pytest.skip("E2 helpers are pinned to transformers 5.14.1", allow_module_level=True)

PROJECT_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from direct_kv.cases import PrefixRelation, iter_token_cases  # noqa: E402
from e2_matched_context_stress import (  # noqa: E402
    build_stress_case,
    deterministic_natural_filler_ids,
)
from e2_frontier_refinement import build_frontier_case  # noqa: E402
from e2_transplant_quality_full import (  # noqa: E402
    atomic_write_json,
    continuation_metrics,
    levenshtein_distance,
    normalized_edit_distance,
    prefix_features,
)
from e2_teacher_forced_diagnostic import sequence_logits_metrics  # noqa: E402


class CharacterTokenizer:
    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        assert add_special_tokens is False
        return [ord(character) for character in text]

    def decode(self, token_ids: object, **_: object) -> str:
        return "".join(chr(int(value)) for value in token_ids)  # type: ignore[arg-type]


def test_edit_metrics_and_continuation_horizons() -> None:
    assert levenshtein_distance((1, 2, 3), (1, 4, 3, 5)) == 2
    assert normalized_edit_distance((1, 2), (1, 3)) == 0.5
    metrics = continuation_metrics(
        [1, 2, 9, 4], [1, 2, 3, 4], horizons=(1, 4)
    )
    assert metrics["exact_match"] == {"1": 1.0, "4": 0.0}
    assert metrics["first_mismatch_zero_based"] == 2


def test_atomic_json_replacement_leaves_no_partial_file(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "record.json"
    atomic_write_json(path, {"version": 1, "values": [1, 2]})
    assert json.loads(path.read_text()) == {"version": 1, "values": [1, 2]}
    atomic_write_json(path, {"version": 2})
    assert json.loads(path.read_text()) == {"version": 2}
    assert not list(path.parent.glob(".*.tmp"))


def test_stress_case_has_exact_n_and_identical_canonical_spans() -> None:
    tokenizer = CharacterTokenizer()
    base = next(
        case
        for case in iter_token_cases(tokenizer, seeds=(11,), span_lengths=(128,))
        if case.relation is PrefixRelation.WITHIN_REQUEST
    )
    case, protocol = build_stress_case(base, tokenizer, target_prefix_length=2048)
    assert len(case.target_prefix_ids) == 2048
    assert case.target_span_start == 2048
    assert case.source_input_ids[
        case.source_span_start : case.source_span_start + case.span_length
    ] == case.span_ids
    assert case.target_input_ids[2048 : 2048 + case.span_length] == case.span_ids
    assert protocol["filler_tokens"] > 0
    assert prefix_features(case)["physical_source_target_start_distance"] == (
        2048 - case.source_span_start
    )


def test_frontier_case_keeps_frozen_grid_unchanged_but_audits_exact_n() -> None:
    tokenizer = CharacterTokenizer()
    base = next(
        case
        for case in iter_token_cases(tokenizer, seeds=(11,), span_lengths=(512,))
        if case.relation is PrefixRelation.WITHIN_REQUEST
    )
    case, protocol = build_frontier_case(base, tokenizer, span_length=384)
    assert case.case_id == "s11-within-frontier-N8192-L384"
    assert len(case.target_prefix_ids) == 8192
    assert case.span_ids == base.span_ids[:384]
    assert case.source_input_ids[
        case.source_span_start : case.source_span_start + 384
    ] == case.span_ids
    assert case.target_input_ids[8192 : 8192 + 384] == case.span_ids
    assert protocol["span_is_exact_prefix_of_frozen_parent"] is True
    # The canonical case generator remains frozen to its original length grid;
    # only the append-only refinement driver accepts this registered frontier.
    with pytest.raises(ValueError, match="unsupported span length"):
        case.validate()


def test_filler_is_deterministic_and_exact_length() -> None:
    tokenizer = CharacterTokenizer()
    first = deterministic_natural_filler_ids(tokenizer, seed=23, token_count=1025)
    second = deterministic_natural_filler_ids(tokenizer, seed=23, token_count=1025)
    third = deterministic_natural_filler_ids(tokenizer, seed=47, token_count=1025)
    assert len(first) == 1025
    assert first == second
    assert first != third


def test_teacher_forced_sequence_metrics_are_step_aligned() -> None:
    import torch

    gold = torch.tensor([[[3.0, 1.0, 0.0, -1.0, -2.0], [0.0, 2.0, 1.0, -1.0, -2.0]]])
    identical = sequence_logits_metrics(gold.clone(), gold, horizons=(1, 2))
    assert identical["steps"] == 2
    assert all(step["kl_nats"] == 0.0 for step in identical["per_step"])
    assert all(step["top1_agreement"] == 1.0 for step in identical["per_step"])

    changed = gold.clone()
    changed[0, 1, 0] = 4.0
    metrics = sequence_logits_metrics(changed, gold, horizons=(1, 2))
    assert metrics["per_step"][0]["top1_agreement"] == 1.0
    assert metrics["per_step"][1]["top1_agreement"] == 0.0
