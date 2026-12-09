"""Deterministic controlled cases for copied-output KV experiments.

The text layer in this module is tokenizer-independent.  Token cases are built
later by an explicit adapter and use token IDs—not decoded strings—as their
canonical representation.  In particular, the copied span is tokenized once
and the same ID tuple is inserted at both source and target locations.  This
avoids silently changing a span at a BPE boundary.

The coordinate-shift control is a *paired-run* case: source and target expose
identical causal-prefix token IDs and the same span, but their logical position
IDs differ by a constant offset.  The within-request case instead contains the
source span, an intervening bridge, and the repeated target span in one request.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable, Iterator, Protocol, Sequence, runtime_checkable


DEFAULT_SEEDS: tuple[int, ...] = (11, 23, 47)
DEFAULT_SPAN_LENGTHS: tuple[int, ...] = (4, 8, 16, 32, 64, 128, 256, 512)


class PrefixRelation(str, Enum):
    """Controlled relation between the source and target causal prefixes."""

    COORDINATE_SHIFT = "coordinate_shift_identical_prefix"
    SMALL_INSERT = "small_prefix_insert"
    SMALL_DELETE = "small_prefix_delete"
    SMALL_REPLACE = "small_prefix_replace"
    SUBSTANTIAL_CHANGE = "substantial_prefix_change"
    WITHIN_REQUEST = "within_request_repeat"


@runtime_checkable
class TokenizerLike(Protocol):
    """Minimal tokenizer surface used by :func:`assemble_token_case`.

    Hugging Face tokenizers satisfy this protocol.  ``encode`` must accept
    ``add_special_tokens=False``.  ``decode`` is used only for an inspection
    view; model inputs always come from the stored integer tuples.
    """

    def encode(self, text: str, *, add_special_tokens: bool = False) -> Sequence[int]:
        ...

    def decode(self, token_ids: Sequence[int], **kwargs: Any) -> str:
        ...


@dataclass(frozen=True)
class TextCaseTemplate:
    """Tokenizer-free ingredients for one controlled prefix relation.

    Prefixes are represented as three separately tokenized pieces.  That makes
    insertion/deletion/replacement relations exact at the token-ID level even
    when a tokenizer would otherwise merge across a string boundary.
    """

    case_id: str
    seed: int
    relation: PrefixRelation
    shared_before: str
    source_edit: str
    target_edit: str
    shared_after: str
    span_material: str
    bridge: str = ""
    source_position_offset: int = 0
    target_position_offset: int = 0

    @property
    def source_prefix_text(self) -> str:
        return self.shared_before + self.source_edit + self.shared_after

    @property
    def target_prefix_text(self) -> str:
        return self.shared_before + self.target_edit + self.shared_after

    def validate(self) -> None:
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if not self.case_id:
            raise ValueError("case_id must be non-empty")
        if not self.shared_after:
            raise ValueError("every template needs an identical local cue")
        if not self.span_material.strip():
            raise ValueError("span_material must be non-empty natural text")
        if self.source_position_offset < 0 or self.target_position_offset < 0:
            raise ValueError("position offsets must be non-negative")

        relation = self.relation
        if relation is PrefixRelation.COORDINATE_SHIFT:
            if self.source_prefix_text != self.target_prefix_text:
                raise ValueError("coordinate control requires identical prefixes")
            if self.source_position_offset == self.target_position_offset:
                raise ValueError("coordinate control requires a non-zero position shift")
        elif relation is PrefixRelation.SMALL_INSERT:
            if self.source_edit or not self.target_edit:
                raise ValueError("insert requires empty source edit and non-empty target edit")
        elif relation is PrefixRelation.SMALL_DELETE:
            if not self.source_edit or self.target_edit:
                raise ValueError("delete requires non-empty source edit and empty target edit")
        elif relation is PrefixRelation.SMALL_REPLACE:
            if not self.source_edit or not self.target_edit:
                raise ValueError("replace requires two non-empty edit pieces")
            if self.source_edit == self.target_edit:
                raise ValueError("replacement pieces must differ")
        elif relation is PrefixRelation.SUBSTANTIAL_CHANGE:
            if not self.source_edit or not self.target_edit:
                raise ValueError("substantial change needs two document prefixes")
            if self.source_prefix_text == self.target_prefix_text:
                raise ValueError("substantial prefixes must differ")
        elif relation is PrefixRelation.WITHIN_REQUEST:
            if not self.bridge.strip():
                raise ValueError("within-request case requires a non-empty bridge")
            if self.source_prefix_text != self.target_prefix_text:
                raise ValueError("within-request template uses one initial prefix")
            if self.source_position_offset != self.target_position_offset:
                raise ValueError("one request uses one position coordinate system")


@dataclass(frozen=True)
class TokenCase:
    """Exact token-ID assembly consumed by E0/E2 model instrumentation."""

    case_id: str
    seed: int
    relation: PrefixRelation
    span_length: int
    span_ids: tuple[int, ...]
    source_input_ids: tuple[int, ...]
    target_input_ids: tuple[int, ...]
    source_span_start: int
    target_span_start: int
    source_position_offset: int
    target_position_offset: int
    shared_before_ids: tuple[int, ...]
    source_edit_ids: tuple[int, ...]
    target_edit_ids: tuple[int, ...]
    shared_after_ids: tuple[int, ...]
    bridge_ids: tuple[int, ...]
    source_display_text: str
    target_display_text: str
    span_display_text: str

    @property
    def source_prefix_ids(self) -> tuple[int, ...]:
        return self.source_input_ids[: self.source_span_start]

    @property
    def target_prefix_ids(self) -> tuple[int, ...]:
        return self.target_input_ids[: self.target_span_start]

    @property
    def source_span_positions(self) -> tuple[int, ...]:
        start = self.source_position_offset + self.source_span_start
        return tuple(range(start, start + self.span_length))

    @property
    def target_span_positions(self) -> tuple[int, ...]:
        start = self.target_position_offset + self.target_span_start
        return tuple(range(start, start + self.span_length))

    @property
    def is_single_request(self) -> bool:
        return self.relation is PrefixRelation.WITHIN_REQUEST

    def validate(self) -> None:
        """Raise on any experimental-invariant violation."""

        if self.span_length not in DEFAULT_SPAN_LENGTHS:
            raise ValueError(f"unsupported span length: {self.span_length}")
        if len(self.span_ids) != self.span_length:
            raise ValueError("span_ids length does not match span_length")
        if self.source_span_start < 0 or self.target_span_start < 0:
            raise ValueError("span starts must be non-negative")

        source_slice = self.source_input_ids[
            self.source_span_start : self.source_span_start + self.span_length
        ]
        target_slice = self.target_input_ids[
            self.target_span_start : self.target_span_start + self.span_length
        ]
        if source_slice != self.span_ids or target_slice != self.span_ids:
            raise ValueError("source and target must contain the exact canonical span IDs")

        source_prefix = self.shared_before_ids + self.source_edit_ids + self.shared_after_ids
        if self.source_prefix_ids != source_prefix:
            raise ValueError("source prefix does not match its tokenized pieces")

        relation = self.relation
        if relation is PrefixRelation.WITHIN_REQUEST:
            expected = source_prefix + self.span_ids + self.bridge_ids + self.span_ids
            if self.source_input_ids != expected or self.target_input_ids != expected:
                raise ValueError("within-request assembly must be prefix + span + bridge + span")
            expected_target_start = len(source_prefix) + self.span_length + len(self.bridge_ids)
            if self.target_span_start != expected_target_start:
                raise ValueError("within-request target start is inconsistent")
        else:
            target_prefix = self.shared_before_ids + self.target_edit_ids + self.shared_after_ids
            if self.target_prefix_ids != target_prefix:
                raise ValueError("target prefix does not match its tokenized pieces")
            if self.source_input_ids != source_prefix + self.span_ids:
                raise ValueError("paired source input has unexpected trailing tokens")
            if self.target_input_ids != target_prefix + self.span_ids:
                raise ValueError("paired target input has unexpected trailing tokens")

        if relation is PrefixRelation.COORDINATE_SHIFT:
            if self.source_prefix_ids != self.target_prefix_ids:
                raise ValueError("coordinate control changed accessible prefix tokens")
            if self.source_input_ids != self.target_input_ids:
                raise ValueError("coordinate control changed sequence content")
            deltas = {
                target - source
                for source, target in zip(
                    self.source_span_positions, self.target_span_positions, strict=True
                )
            }
            if len(deltas) != 1 or next(iter(deltas)) == 0:
                raise ValueError("coordinate control needs one constant non-zero shift")
        elif relation is PrefixRelation.SMALL_INSERT:
            if self.source_edit_ids or not self.target_edit_ids:
                raise ValueError("tokenized insert relation is invalid")
        elif relation is PrefixRelation.SMALL_DELETE:
            if not self.source_edit_ids or self.target_edit_ids:
                raise ValueError("tokenized delete relation is invalid")
        elif relation is PrefixRelation.SMALL_REPLACE:
            if not self.source_edit_ids or not self.target_edit_ids:
                raise ValueError("tokenized replacement cannot be empty")
            if self.source_edit_ids == self.target_edit_ids:
                raise ValueError("tokenizer collapsed the replacement distinction")
        elif relation is PrefixRelation.SUBSTANTIAL_CHANGE:
            distance = _levenshtein_distance(self.source_edit_ids, self.target_edit_ids)
            denominator = max(len(self.source_edit_ids), len(self.target_edit_ids), 1)
            if distance / denominator < 0.35:
                raise ValueError("tokenized document prefixes are not substantially different")


def build_text_templates(seeds: Iterable[int] = DEFAULT_SEEDS) -> tuple[TextCaseTemplate, ...]:
    """Create all tokenizer-free controls, deterministically, for each seed."""

    templates: list[TextCaseTemplate] = []
    for seed in tuple(seeds):
        if seed < 0:
            raise ValueError("seeds must be non-negative")
        common = _common_prefix(seed)
        cue = "\n\nThe exact archival passage begins after this marker:\n"
        span_material = _span_material(seed)
        small_note = (
            f" A short margin note says that checkpoint {seed % 7 + 1} was reviewed once."
        )

        templates.extend(
            (
                TextCaseTemplate(
                    case_id=f"s{seed}-coordinate-shift",
                    seed=seed,
                    relation=PrefixRelation.COORDINATE_SHIFT,
                    shared_before=common,
                    source_edit="",
                    target_edit="",
                    shared_after=cue,
                    span_material=span_material,
                    target_position_offset=64 + seed,
                ),
                TextCaseTemplate(
                    case_id=f"s{seed}-small-insert",
                    seed=seed,
                    relation=PrefixRelation.SMALL_INSERT,
                    shared_before=common,
                    source_edit="",
                    target_edit=small_note,
                    shared_after=cue,
                    span_material=span_material,
                ),
                TextCaseTemplate(
                    case_id=f"s{seed}-small-delete",
                    seed=seed,
                    relation=PrefixRelation.SMALL_DELETE,
                    shared_before=common,
                    source_edit=small_note,
                    target_edit="",
                    shared_after=cue,
                    span_material=span_material,
                ),
                TextCaseTemplate(
                    case_id=f"s{seed}-small-replace",
                    seed=seed,
                    relation=PrefixRelation.SMALL_REPLACE,
                    shared_before=common,
                    source_edit=" The courier logged the envelope before sunrise.",
                    target_edit=" The curator logged the folio after sunset.",
                    shared_after=cue,
                    span_material=span_material,
                ),
                TextCaseTemplate(
                    case_id=f"s{seed}-substantial-change",
                    seed=seed,
                    relation=PrefixRelation.SUBSTANTIAL_CHANGE,
                    shared_before="",
                    source_edit=_source_document(seed),
                    target_edit=_target_document(seed),
                    shared_after=cue,
                    span_material=span_material,
                ),
                TextCaseTemplate(
                    case_id=f"s{seed}-within-request",
                    seed=seed,
                    relation=PrefixRelation.WITHIN_REQUEST,
                    shared_before=common,
                    source_edit="",
                    target_edit="",
                    shared_after=cue,
                    span_material=span_material,
                    bridge=_bridge(seed),
                ),
            )
        )

    case_ids = [template.case_id for template in templates]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("case IDs are not unique")
    for template in templates:
        template.validate()
    return tuple(templates)


def build_token_cases(
    tokenizer: TokenizerLike,
    *,
    seeds: Iterable[int] = DEFAULT_SEEDS,
    span_lengths: Iterable[int] = DEFAULT_SPAN_LENGTHS,
) -> tuple[TokenCase, ...]:
    """Tokenize the complete controlled grid and validate every assembly."""

    lengths = tuple(span_lengths)
    _validate_span_lengths(lengths)
    return tuple(
        assemble_token_case(template, tokenizer, span_length)
        for template in build_text_templates(seeds)
        for span_length in lengths
    )


def iter_token_cases(
    tokenizer: TokenizerLike,
    *,
    seeds: Iterable[int] = DEFAULT_SEEDS,
    span_lengths: Iterable[int] = DEFAULT_SPAN_LENGTHS,
) -> Iterator[TokenCase]:
    """Yield the controlled grid without retaining every long case in memory."""

    lengths = tuple(span_lengths)
    _validate_span_lengths(lengths)
    for template in build_text_templates(seeds):
        for span_length in lengths:
            yield assemble_token_case(template, tokenizer, span_length)


def assemble_token_case(
    template: TextCaseTemplate,
    tokenizer: TokenizerLike,
    span_length: int,
) -> TokenCase:
    """Convert one text template into an exact, model-ready token case.

    Each text piece is deliberately encoded independently.  The returned token
    tuples are the experiment inputs; the decoded strings are inspection-only.
    No round-trip stability assumption is made about the tokenizer.
    """

    template.validate()
    _validate_span_lengths((span_length,))

    shared_before_ids = _encode(tokenizer, template.shared_before)
    source_edit_ids = _encode(tokenizer, template.source_edit)
    target_edit_ids = _encode(tokenizer, template.target_edit)
    shared_after_ids = _encode(tokenizer, template.shared_after)
    bridge_ids = _encode(tokenizer, template.bridge)
    span_ids = exact_span_ids(
        tokenizer,
        template.span_material,
        span_length,
        seed=template.seed,
    )

    source_prefix = shared_before_ids + source_edit_ids + shared_after_ids
    target_prefix = shared_before_ids + target_edit_ids + shared_after_ids
    source_span_start = len(source_prefix)

    if template.relation is PrefixRelation.WITHIN_REQUEST:
        request_ids = source_prefix + span_ids + bridge_ids + span_ids
        source_input_ids = request_ids
        target_input_ids = request_ids
        target_span_start = len(source_prefix) + span_length + len(bridge_ids)
    else:
        source_input_ids = source_prefix + span_ids
        target_input_ids = target_prefix + span_ids
        target_span_start = len(target_prefix)

    case = TokenCase(
        case_id=f"{template.case_id}-L{span_length}",
        seed=template.seed,
        relation=template.relation,
        span_length=span_length,
        span_ids=span_ids,
        source_input_ids=source_input_ids,
        target_input_ids=target_input_ids,
        source_span_start=source_span_start,
        target_span_start=target_span_start,
        source_position_offset=template.source_position_offset,
        target_position_offset=template.target_position_offset,
        shared_before_ids=shared_before_ids,
        source_edit_ids=source_edit_ids,
        target_edit_ids=target_edit_ids,
        shared_after_ids=shared_after_ids,
        bridge_ids=bridge_ids,
        source_display_text=_decode(tokenizer, source_input_ids),
        target_display_text=_decode(tokenizer, target_input_ids),
        span_display_text=_decode(tokenizer, span_ids),
    )
    case.validate()
    return case


def exact_span_ids(
    tokenizer: TokenizerLike,
    natural_text: str,
    length: int,
    *,
    seed: int = 0,
) -> tuple[int, ...]:
    """Return exactly ``length`` tokenizer IDs from deterministic natural text.

    The material is encoded in repeatable paragraph-sized chunks until enough
    IDs exist.  A seed-dependent offset avoids making all three replicates share
    an identical opening while keeping shorter lengths nested within each seed.
    """

    _validate_span_lengths((length,))
    if not natural_text.strip():
        raise ValueError("natural_text must be non-empty")

    first = _encode(tokenizer, natural_text)
    if not first:
        raise ValueError("tokenizer produced no IDs for span material")
    separator = _encode(tokenizer, "\n\n")
    stream = list(first)
    required = length + (seed % max(len(first), 1))
    while len(stream) < required:
        stream.extend(separator)
        stream.extend(first)
    max_offset = len(stream) - length
    offset = seed % (max_offset + 1) if max_offset else 0
    return tuple(stream[offset : offset + length])


def _encode(tokenizer: TokenizerLike, text: str) -> tuple[int, ...]:
    if text == "":
        return ()
    encode = getattr(tokenizer, "encode", None)
    if encode is None:
        raise TypeError("tokenizer must expose encode(text, add_special_tokens=False)")
    try:
        raw = encode(text, add_special_tokens=False)
    except TypeError as error:
        raise TypeError("tokenizer.encode must support add_special_tokens=False") from error
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    if raw and isinstance(raw[0], (list, tuple)):
        if len(raw) != 1:
            raise TypeError("tokenizer returned a batch where one sequence was expected")
        raw = raw[0]
    ids = tuple(raw)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in ids):
        raise TypeError("tokenizer IDs must be plain integers")
    return ids


def _decode(tokenizer: TokenizerLike, token_ids: Sequence[int]) -> str:
    decode = getattr(tokenizer, "decode", None)
    if decode is None:
        raise TypeError("tokenizer must expose decode for inspection text")
    try:
        return decode(
            token_ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
    except TypeError:
        return decode(token_ids)


def _validate_span_lengths(lengths: tuple[int, ...]) -> None:
    if not lengths:
        raise ValueError("at least one span length is required")
    unsupported = [length for length in lengths if length not in DEFAULT_SPAN_LENGTHS]
    if unsupported:
        raise ValueError(
            f"span lengths must be chosen from {DEFAULT_SPAN_LENGTHS}; got {unsupported}"
        )
    if len(lengths) != len(set(lengths)):
        raise ValueError("span lengths must not contain duplicates")


def _levenshtein_distance(left: Sequence[int], right: Sequence[int]) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for row, left_value in enumerate(left, start=1):
        current = [row]
        for column, right_value in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (left_value != right_value),
                )
            )
        previous = current
    return previous[-1]


def _common_prefix(seed: int) -> str:
    places = ("harbor archive", "mountain observatory", "river laboratory")
    roles = ("editor", "systems engineer", "field historian")
    place = places[seed % len(places)]
    role = roles[(seed // 2) % len(roles)]
    return (
        f"Case {seed} records a routine handoff at the {place}. "
        f"The {role} compared the signed inventory with the morning ledger, "
        "checked every numbered container, and wrote a concise status note. "
        "Two colleagues independently verified the ordering before the report "
        "was sealed. Nothing in the surrounding procedure changes the wording "
        "of the archival passage requested below."
    )


def _source_document(seed: int) -> str:
    return (
        f"Source memorandum {seed}: A coastal survey crew launched before dawn. "
        "They calibrated tide gauges, mapped a chain of granite markers, and "
        "returned samples to a chilled cabinet. The supervisor discussed wind, "
        "salinity, and boat maintenance before approving the navigation log."
    )


def _target_document(seed: int) -> str:
    return (
        f"Target memorandum {seed}: During an evening orchestra rehearsal, the "
        "conductor revised the tempo of three movements. Violinists exchanged "
        "marked scores while stage staff adjusted lamps and acoustic curtains. "
        "The final discussion concerned ticketing, costumes, and a weekend encore."
    )


def _bridge(seed: int) -> str:
    return (
        f"\n\nAfter storing that passage, operation {seed} continues with a changed "
        "causal prefix. The reviewer compares unrelated notes, resolves a small "
        "scheduling question, and then requests an exact repetition: \n"
    )


def _span_material(seed: int) -> str:
    objects = ("copper compass", "blue notebook", "cedar sample", "glass prism")
    object_name = objects[seed % len(objects)]
    return (
        f"Record {seed} begins with a precise observation. The {object_name} "
        "rested beside a folded map while quiet rain crossed the courtyard. "
        "An assistant read each measurement aloud, and a second observer copied "
        "the values into a bound ledger. They paused to resolve one ambiguous "
        "mark, compared it with the original label, and documented the decision. "
        "At noon the team repeated the calibration under steady light. The new "
        "readings matched the earlier sequence within the stated tolerance. "
        "Before closing the room, the lead researcher counted every page, signed "
        "the summary, and returned the instruments to their assigned cabinet. "
        "This passage is intentionally concrete, grammatical, and long enough to "
        "support exact tokenizer-defined excerpts without synthetic token IDs."
    )
