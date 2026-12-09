from __future__ import annotations

import sys
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from direct_kv.verified_replay import (
    DraftProposal,
    greedy_verified_decode,
    make_prompt_lookup_proposer,
    make_reference_proposer,
    propose_ngram_continuation,
    verify_greedy_draft,
)


def test_prompt_lookup_matches_longest_ngram_then_first_left_match() -> None:
    # Suffix [1,2] first appears at index 0 and has continuation [3,1,2].
    proposal = propose_ngram_continuation(
        [1, 2, 3, 1, 2],
        max_matching_ngram_size=3,
        max_candidate_tokens=3,
    )
    assert proposal == DraftProposal(
        token_ids=(3, 1, 2),
        source_kind="prompt_lookup",
        source_start=0,
        matched_ngram_size=2,
    )


def test_reference_proposer_is_a_proposal_not_an_acceptance_guarantee() -> None:
    proposer = make_reference_proposer(
        [8, 9, 10, 99, 12],
        max_matching_ngram_size=2,
        max_candidate_tokens=3,
    )
    proposal = proposer((1, 8, 9))
    assert proposal is not None
    assert proposal.source_kind == "reference"
    assert proposal.token_ids == (10, 99, 12)


def test_strict_verification_rejects_first_mismatch_and_commits_target() -> None:
    proposal = DraftProposal((10, 99, 12), "reference", 0, 2)
    round_ = verify_greedy_draft([1, 2, 3], proposal, [10, 11, 12, 13])
    assert round_.accepted_draft_count == 1
    assert round_.rejected_draft_token_id == 99
    assert round_.target_correction_token_id == 11
    assert round_.target_bonus_token_id is None
    assert round_.committed_token_ids == (10, 11)


def test_all_matching_draft_commits_target_bonus() -> None:
    proposal = DraftProposal((10, 11, 12), "prompt_lookup", 0, 2)
    round_ = verify_greedy_draft([1, 2], proposal, [10, 11, 12, 13])
    assert round_.accepted_draft_count == 3
    assert round_.rejected_draft_token_id is None
    assert round_.target_bonus_token_id == 13
    assert round_.committed_token_ids == (10, 11, 12, 13)


def test_verified_reference_decode_equals_greedy_despite_bad_draft() -> None:
    prompt = (1, 8, 9)
    gold = (10, 11, 12, 13, 14, 15)
    target_stream = gold + (16, 17, 18, 19)

    def target(prefix: tuple[int, ...], draft: tuple[int, ...]) -> tuple[int, ...]:
        generated = len(prefix) - len(prompt)
        return tuple(
            target_stream[generated + offset] for offset in range(len(draft) + 1)
        )

    proposer = make_reference_proposer(
        [8, 9, 10, 99, 12, 13, 14, 15],
        max_matching_ngram_size=2,
        max_candidate_tokens=4,
    )
    result = greedy_verified_decode(
        prompt,
        max_new_tokens=len(gold),
        proposer=proposer,
        target_predictor=target,
    )
    assert result.output_ids == prompt + gold
    assert result.rejected_draft_tokens >= 1
    assert result.accepted_draft_tokens >= 1


def test_verified_prompt_lookup_accepts_draft_and_bonus_exactly() -> None:
    prompt = (1, 2, 3, 1, 2)
    gold = (3, 1, 2, 4)

    def target(prefix: tuple[int, ...], draft: tuple[int, ...]) -> tuple[int, ...]:
        generated = len(prefix) - len(prompt)
        return tuple(gold[generated + offset] for offset in range(len(draft) + 1))

    result = greedy_verified_decode(
        prompt,
        max_new_tokens=len(gold),
        proposer=make_prompt_lookup_proposer(
            max_matching_ngram_size=3,
            max_candidate_tokens=3,
        ),
        target_predictor=target,
    )
    assert result.output_ids == prompt + gold
    assert result.rounds[0].accepted_draft_count == 3
    assert result.rounds[0].target_bonus_token_id == 4
    assert result.telemetry()["draft_acceptance_rate"] == 1.0


def test_invalid_predictor_length_fails_loudly() -> None:
    proposal = DraftProposal((4, 5), "prompt_lookup", 0, 1)
    with pytest.raises(ValueError, match=r"draft_length\+1"):
        verify_greedy_draft([1, 2], proposal, [4, 5])
