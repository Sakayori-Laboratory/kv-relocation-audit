"""Training-free n-gram drafting with strict greedy target verification.

This module isolates the semantics shared by Prompt Lookup Decoding and a
reference-based speculative baseline.  A proposer may be wrong.  Its tokens
are never committed merely because they came from the prompt/reference:

* the target returns greedy predictions for every draft position plus one
  bonus position in a single logical verification call;
* only the longest draft prefix equal to those target predictions is accepted;
* on the first mismatch, the target token at that position is committed;
* if the complete draft matches, one target-predicted bonus token is committed.

By induction, the committed sequence is identical to ordinary greedy decoding
from the same target callback.  This is a greedy-contract guarantee only; it is
not the rejection-sampling rule needed to preserve a stochastic distribution.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal


SourceKind = Literal["prompt_lookup", "reference"]


@dataclass(frozen=True)
class DraftProposal:
    """One auditable n-gram continuation proposed without target semantics."""

    token_ids: tuple[int, ...]
    source_kind: SourceKind
    source_start: int
    matched_ngram_size: int

    def __post_init__(self) -> None:
        if not self.token_ids:
            raise ValueError("a draft proposal must contain at least one token")
        if self.source_start < 0 or self.matched_ngram_size <= 0:
            raise ValueError("invalid proposal source coordinates")


@dataclass(frozen=True)
class VerificationRound:
    """Complete draft/accept/correction semantics for one target verification."""

    prefix_length_before: int
    proposal: DraftProposal | None
    target_prediction_ids: tuple[int, ...]
    accepted_draft_count: int
    rejected_draft_token_id: int | None
    target_correction_token_id: int | None
    target_bonus_token_id: int | None
    committed_token_ids: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VerifiedDecodeResult:
    """Generated tokens and the full per-round verification trace."""

    output_ids: tuple[int, ...]
    rounds: tuple[VerificationRound, ...]

    @property
    def drafted_tokens(self) -> int:
        return sum(
            len(round_.proposal.token_ids) if round_.proposal is not None else 0
            for round_ in self.rounds
        )

    @property
    def accepted_draft_tokens(self) -> int:
        return sum(round_.accepted_draft_count for round_ in self.rounds)

    @property
    def rejected_draft_tokens(self) -> int:
        return sum(round_.rejected_draft_token_id is not None for round_ in self.rounds)

    @property
    def target_bonus_tokens(self) -> int:
        return sum(round_.target_bonus_token_id is not None for round_ in self.rounds)

    @property
    def fallback_rounds(self) -> int:
        return sum(round_.proposal is None for round_ in self.rounds)

    def telemetry(self) -> dict[str, int | float]:
        acceptance_rate = (
            self.accepted_draft_tokens / self.drafted_tokens
            if self.drafted_tokens
            else 0.0
        )
        return {
            "rounds": len(self.rounds),
            "drafted_tokens": self.drafted_tokens,
            "accepted_draft_tokens": self.accepted_draft_tokens,
            "rejected_draft_tokens": self.rejected_draft_tokens,
            "target_bonus_tokens": self.target_bonus_tokens,
            "fallback_rounds": self.fallback_rounds,
            "draft_acceptance_rate": float(acceptance_rate),
        }


Proposer = Callable[[tuple[int, ...]], DraftProposal | None]
TargetPredictor = Callable[[tuple[int, ...], tuple[int, ...]], Sequence[int]]


def _token_tuple(tokens: Sequence[int], *, name: str, allow_empty: bool) -> tuple[int, ...]:
    result: list[int] = []
    for token in tokens:
        if isinstance(token, bool) or not isinstance(token, int):
            raise TypeError(f"{name} must contain integer token IDs")
        if token < 0:
            raise ValueError(f"{name} contains a negative token ID")
        result.append(token)
    if not allow_empty and not result:
        raise ValueError(f"{name} must not be empty")
    return tuple(result)


def propose_ngram_continuation(
    current_ids: Sequence[int],
    *,
    source_ids: Sequence[int] | None = None,
    max_matching_ngram_size: int = 2,
    max_candidate_tokens: int = 10,
    eos_token_ids: Collection[int] = (),
) -> DraftProposal | None:
    """Return the first valid longest-n-gram continuation, HF-PLD style.

    With ``source_ids=None``, the current sequence is searched left-to-right and
    the terminal self-match has no continuation.  This matches the essential
    no-logits-processor behavior of Hugging Face's
    ``PromptLookupCandidateGenerator``: n-gram sizes are tried longest first and
    the first left-to-right match with at least one following token is used.

    With an explicit ``source_ids``, the same algorithm becomes a deterministic
    reference-based proposer.  Selection correctness is not assumed; all draft
    tokens still require target verification.
    """

    current = _token_tuple(current_ids, name="current_ids", allow_empty=False)
    if max_matching_ngram_size <= 0 or max_candidate_tokens <= 0:
        raise ValueError("ngram size and candidate count must be positive")
    self_lookup = source_ids is None
    source = (
        current
        if self_lookup
        else _token_tuple(source_ids, name="source_ids", allow_empty=False)
    )
    eos = set(_token_tuple(tuple(eos_token_ids), name="eos_token_ids", allow_empty=True))

    largest_ngram = min(
        max_matching_ngram_size,
        len(current) - 1 if self_lookup else len(current),
        len(source),
    )
    for ngram_size in range(largest_ngram, 0, -1):
        suffix = current[-ngram_size:]
        for source_start in range(0, len(source) - ngram_size + 1):
            if source[source_start : source_start + ngram_size] != suffix:
                continue
            continuation_start = source_start + ngram_size
            continuation_end = min(
                continuation_start + max_candidate_tokens, len(source)
            )
            if continuation_start >= continuation_end:
                continue
            candidate = source[continuation_start:continuation_end]
            # HF's prompt lookup generator crops before the first EOS so that a
            # draft cannot accept EOS and then incorrectly retain later tokens.
            eos_positions = [index for index, token in enumerate(candidate) if token in eos]
            if eos_positions:
                candidate = candidate[: eos_positions[0]]
            if not candidate:
                continue
            return DraftProposal(
                token_ids=tuple(candidate),
                source_kind="prompt_lookup" if self_lookup else "reference",
                source_start=source_start,
                matched_ngram_size=ngram_size,
            )
    return None


def make_prompt_lookup_proposer(
    *,
    max_matching_ngram_size: int = 2,
    max_candidate_tokens: int = 10,
    eos_token_ids: Collection[int] = (),
) -> Proposer:
    """Build a training-free proposer that searches the generated history."""

    def proposer(current_ids: tuple[int, ...]) -> DraftProposal | None:
        return propose_ngram_continuation(
            current_ids,
            max_matching_ngram_size=max_matching_ngram_size,
            max_candidate_tokens=max_candidate_tokens,
            eos_token_ids=eos_token_ids,
        )

    return proposer


def make_reference_proposer(
    reference_ids: Sequence[int],
    *,
    max_matching_ngram_size: int = 2,
    max_candidate_tokens: int = 10,
    eos_token_ids: Collection[int] = (),
) -> Proposer:
    """Build a fixed-reference n-gram proposer with no target-model training."""

    reference = _token_tuple(reference_ids, name="reference_ids", allow_empty=False)

    def proposer(current_ids: tuple[int, ...]) -> DraftProposal | None:
        return propose_ngram_continuation(
            current_ids,
            source_ids=reference,
            max_matching_ngram_size=max_matching_ngram_size,
            max_candidate_tokens=max_candidate_tokens,
            eos_token_ids=eos_token_ids,
        )

    return proposer


def verify_greedy_draft(
    prefix_ids: Sequence[int],
    proposal: DraftProposal | None,
    target_prediction_ids: Sequence[int],
    *,
    commit_limit: int | None = None,
) -> VerificationRound:
    """Apply strict greedy verification to one draft and target prediction block."""

    prefix = _token_tuple(prefix_ids, name="prefix_ids", allow_empty=False)
    draft = proposal.token_ids if proposal is not None else ()
    predictions = _token_tuple(
        target_prediction_ids, name="target_prediction_ids", allow_empty=False
    )
    expected_predictions = len(draft) + 1
    if len(predictions) != expected_predictions:
        raise ValueError(
            f"target predictor returned {len(predictions)} tokens; expected "
            f"draft_length+1={expected_predictions}"
        )
    if commit_limit is not None and commit_limit <= 0:
        raise ValueError("commit_limit must be positive when provided")

    accepted = 0
    while accepted < len(draft) and draft[accepted] == predictions[accepted]:
        accepted += 1

    rejected: int | None = None
    correction: int | None = None
    bonus: int | None = None
    if accepted < len(draft):
        rejected = draft[accepted]
        correction = predictions[accepted]
        committed = draft[:accepted] + (correction,)
    else:
        bonus = predictions[len(draft)]
        committed = draft + (bonus,)
    if commit_limit is not None:
        committed = committed[:commit_limit]

    return VerificationRound(
        prefix_length_before=len(prefix),
        proposal=proposal,
        target_prediction_ids=predictions,
        accepted_draft_count=accepted,
        rejected_draft_token_id=rejected,
        target_correction_token_id=correction,
        target_bonus_token_id=bonus,
        committed_token_ids=committed,
    )


def greedy_verified_decode(
    prompt_ids: Sequence[int],
    *,
    max_new_tokens: int,
    proposer: Proposer,
    target_predictor: TargetPredictor,
    eos_token_ids: Collection[int] = (),
) -> VerifiedDecodeResult:
    """Decode under a proposer while preserving the target's greedy output."""

    prompt = _token_tuple(prompt_ids, name="prompt_ids", allow_empty=False)
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    eos = set(_token_tuple(tuple(eos_token_ids), name="eos_token_ids", allow_empty=True))
    sequence = prompt
    rounds: list[VerificationRound] = []

    while len(sequence) - len(prompt) < max_new_tokens:
        proposal = proposer(sequence)
        draft = proposal.token_ids if proposal is not None else ()
        predictions = target_predictor(sequence, draft)
        remaining = max_new_tokens - (len(sequence) - len(prompt))
        round_ = verify_greedy_draft(
            sequence,
            proposal,
            predictions,
            commit_limit=remaining,
        )

        committed = round_.committed_token_ids
        if eos:
            eos_positions = [index for index, token in enumerate(committed) if token in eos]
            if eos_positions:
                committed = committed[: eos_positions[0] + 1]
                round_ = VerificationRound(
                    prefix_length_before=round_.prefix_length_before,
                    proposal=round_.proposal,
                    target_prediction_ids=round_.target_prediction_ids,
                    accepted_draft_count=round_.accepted_draft_count,
                    rejected_draft_token_id=round_.rejected_draft_token_id,
                    target_correction_token_id=round_.target_correction_token_id,
                    target_bonus_token_id=round_.target_bonus_token_id,
                    committed_token_ids=committed,
                )
        if not committed:
            raise RuntimeError("verified decoding made no progress")
        sequence = sequence + committed
        rounds.append(round_)
        if eos and committed[-1] in eos:
            break

    return VerifiedDecodeResult(output_ids=sequence, rounds=tuple(rounds))


__all__ = [
    "DraftProposal",
    "Proposer",
    "SourceKind",
    "TargetPredictor",
    "VerificationRound",
    "VerifiedDecodeResult",
    "greedy_verified_decode",
    "make_prompt_lookup_proposer",
    "make_reference_proposer",
    "propose_ngram_continuation",
    "verify_greedy_draft",
]
