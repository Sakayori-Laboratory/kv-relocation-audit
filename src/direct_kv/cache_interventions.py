"""Pure cache-segment interventions for the E5 failure-anatomy audit.

The functions in this module operate only on already materialized per-layer
``(key, value)`` tensors.  They do not know about a model, RoPE, logical
positions, or a full Hugging Face cache.  In particular, callers must pass the
raw position-mapped ``L-1`` source segment and the aligned target-prefix PF
gold segment, both with sequence-local coordinates ``[0, L-1)``.

Restoring entries from PF gold is an oracle causal intervention.  The budget
reported here is the logical tensor payload overwritten; it is neither a
recomputation cost nor measured memory traffic.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from numbers import Integral, Real
from typing import Any, Literal, TypeAlias

import torch
from torch import Tensor


LayerTensors: TypeAlias = tuple[Tensor, Tensor]
CacheTensors: TypeAlias = tuple[LayerTensors, ...]
IndexStrategy: TypeAlias = Literal[
    "front", "center", "tail", "hash-random", "top-error"
]
ComponentSelection: TypeAlias = Literal["key", "value", "both"]
ErrorAxis: TypeAlias = Literal["token", "layer"]

INDEX_STRATEGIES = frozenset(
    {"front", "center", "tail", "hash-random", "top-error"}
)
COMPONENT_SELECTIONS = frozenset({"key", "value", "both"})
ERROR_AXES = frozenset({"token", "layer"})
PROTOCOL_RANDOM_BUDGET_LABELS = frozenset({"0.05", "0.15", "0.30"})
_HASH_DOMAIN = b"direct-kv-e5-index-v1\0"


def _require_plain_int(value: object, *, name: str) -> int:
    if not isinstance(value, Integral) or isinstance(value, (bool, torch.Tensor)):
        raise TypeError(f"{name} must be an integer (bool and tensors are not accepted)")
    return int(value)


def _normalize_component_selection(components: str) -> ComponentSelection:
    if not isinstance(components, str):
        raise TypeError("components must be one of 'key', 'value', or 'both'")
    if components not in COMPONENT_SELECTIONS:
        raise ValueError(
            "components must be one of 'key', 'value', or 'both'; "
            f"got {components!r}"
        )
    return components  # type: ignore[return-value]


def _component_offsets(components: ComponentSelection) -> tuple[int, ...]:
    if components == "key":
        return (0,)
    if components == "value":
        return (1,)
    return (0, 1)


def _normalize_indices(
    indices: Sequence[int] | Tensor,
    *,
    size: int,
    name: str,
) -> tuple[int, ...]:
    if isinstance(indices, Tensor):
        if indices.ndim != 1:
            raise ValueError(f"{name} tensor must be rank one")
        if indices.dtype == torch.bool or indices.dtype.is_floating_point:
            raise TypeError(f"{name} tensor must contain integers")
        values: Sequence[object] = indices.detach().cpu().tolist()
    elif isinstance(indices, Sequence) and not isinstance(
        indices, (str, bytes, bytearray)
    ):
        values = indices
    else:
        raise TypeError(f"{name} must be a one-dimensional sequence of integers")

    normalized: list[int] = []
    for offset, value in enumerate(values):
        if not isinstance(value, Integral) or isinstance(value, bool):
            raise TypeError(f"{name}[{offset}] must be an integer (bool is rejected)")
        integer = int(value)
        if not 0 <= integer < size:
            raise IndexError(f"{name}[{offset}]={integer} lies outside [0, {size})")
        normalized.append(integer)
    if len(normalized) != len(set(normalized)):
        raise ValueError(f"{name} must not contain duplicate indices")
    return tuple(sorted(normalized))


def _validate_layer_pair(
    pair: Sequence[Tensor],
    *,
    segment_name: str,
    layer_index: int,
    expected_batch: int | None,
    expected_sequence: int | None,
    expected_dtype: torch.dtype | None,
    expected_device: torch.device | None,
) -> LayerTensors:
    if not isinstance(pair, Sequence) or isinstance(pair, (str, bytes, bytearray)):
        raise TypeError(f"{segment_name} layer {layer_index} must be a (key, value) pair")
    if len(pair) != 2:
        raise ValueError(
            f"{segment_name} layer {layer_index} must contain exactly key and value"
        )
    key, value = pair
    if not isinstance(key, Tensor) or not isinstance(value, Tensor):
        raise TypeError(
            f"{segment_name} layer {layer_index} key and value must be tensors"
        )
    if key.ndim != 4 or value.ndim != 4:
        raise ValueError(
            f"{segment_name} layer {layer_index} must use "
            "[batch, kv_heads, sequence, head_dim] tensors"
        )
    if key.shape != value.shape:
        raise ValueError(
            f"{segment_name} layer {layer_index} key/value shapes differ: "
            f"{tuple(key.shape)} != {tuple(value.shape)}"
        )
    if not key.dtype.is_floating_point or not value.dtype.is_floating_point:
        raise TypeError(f"{segment_name} layer {layer_index} must be floating point")
    if key.dtype != value.dtype or key.device != value.device:
        raise ValueError(
            f"{segment_name} layer {layer_index} key/value dtype or device differs"
        )
    if any(dimension <= 0 for dimension in key.shape):
        raise ValueError(
            f"{segment_name} layer {layer_index} contains an empty dimension"
        )
    if expected_batch is not None and key.shape[0] != expected_batch:
        raise ValueError(
            f"{segment_name} layer {layer_index} batch {key.shape[0]} != "
            f"layer 0 batch {expected_batch}"
        )
    if expected_sequence is not None and key.shape[-2] != expected_sequence:
        raise ValueError(
            f"{segment_name} layer {layer_index} sequence {key.shape[-2]} != "
            f"layer 0 sequence {expected_sequence}"
        )
    if expected_dtype is not None and key.dtype != expected_dtype:
        raise ValueError(
            f"{segment_name} layer {layer_index} dtype {key.dtype} != "
            f"layer 0 dtype {expected_dtype}"
        )
    if expected_device is not None and key.device != expected_device:
        raise ValueError(
            f"{segment_name} layer {layer_index} device {key.device} != "
            f"layer 0 device {expected_device}"
        )
    return key, value


def _validate_segment(
    segment: Sequence[Sequence[Tensor]], *, name: str
) -> CacheTensors:
    if not isinstance(segment, Sequence) or isinstance(
        segment, (str, bytes, bytearray)
    ):
        raise TypeError(f"{name} must be a sequence of per-layer (key, value) pairs")
    if len(segment) == 0:
        raise ValueError(f"{name} must contain at least one initialized layer")

    result: list[LayerTensors] = []
    expected_batch: int | None = None
    expected_sequence: int | None = None
    expected_dtype: torch.dtype | None = None
    expected_device: torch.device | None = None
    for layer_index, pair in enumerate(segment):
        key, value = _validate_layer_pair(
            pair,
            segment_name=name,
            layer_index=layer_index,
            expected_batch=expected_batch,
            expected_sequence=expected_sequence,
            expected_dtype=expected_dtype,
            expected_device=expected_device,
        )
        if expected_batch is None:
            expected_batch = int(key.shape[0])
            expected_sequence = int(key.shape[-2])
            expected_dtype = key.dtype
            expected_device = key.device
        result.append((key, value))
    return tuple(result)


def _validate_aligned_segments(
    transplanted: Sequence[Sequence[Tensor]],
    gold_segment: Sequence[Sequence[Tensor]],
) -> tuple[CacheTensors, CacheTensors]:
    candidate = _validate_segment(transplanted, name="transplanted")
    gold = _validate_segment(gold_segment, name="gold_segment")
    if len(candidate) != len(gold):
        raise ValueError(
            f"segment layer counts differ: transplanted={len(candidate)}, gold={len(gold)}"
        )
    for layer_index, ((candidate_key, candidate_value), (gold_key, gold_value)) in enumerate(
        zip(candidate, gold, strict=True)
    ):
        for component_name, actual, expected in (
            ("key", candidate_key, gold_key),
            ("value", candidate_value, gold_value),
        ):
            if actual.shape != expected.shape:
                raise ValueError(
                    f"layer {layer_index} {component_name} shape mismatch: "
                    f"{tuple(actual.shape)} != {tuple(expected.shape)}"
                )
            if actual.dtype != expected.dtype or actual.device != expected.device:
                raise ValueError(
                    f"layer {layer_index} {component_name} dtype/device mismatch: "
                    f"{actual.dtype}@{actual.device} != "
                    f"{expected.dtype}@{expected.device}"
                )
    return candidate, gold


def _normalize_error_scores(
    error_scores: Sequence[float] | Tensor,
    *,
    size: int,
) -> tuple[float, ...]:
    if isinstance(error_scores, Tensor):
        if error_scores.ndim != 1:
            raise ValueError("error_scores tensor must be rank one")
        if error_scores.dtype == torch.bool or not (
            error_scores.dtype.is_floating_point
            or error_scores.dtype
            in {
                torch.uint8,
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
            }
        ):
            raise TypeError("error_scores tensor must be numeric and non-boolean")
        raw_values: Sequence[object] = error_scores.detach().cpu().tolist()
    elif isinstance(error_scores, Sequence) and not isinstance(
        error_scores, (str, bytes, bytearray)
    ):
        raw_values = error_scores
    else:
        raise TypeError("error_scores must be a one-dimensional numeric sequence")
    if len(raw_values) != size:
        raise ValueError(f"error_scores length {len(raw_values)} != selectable size {size}")

    values: list[float] = []
    for index, value in enumerate(raw_values):
        if not isinstance(value, Real) or isinstance(value, bool):
            raise TypeError(f"error_scores[{index}] must be a real non-boolean number")
        score = float(value)
        if not math.isfinite(score):
            raise ValueError(f"error_scores[{index}] is not finite")
        if score < 0:
            raise ValueError(f"error_scores[{index}] must be non-negative")
        values.append(score)
    return tuple(values)


def select_indices(
    size: int,
    count: int,
    strategy: IndexStrategy,
    *,
    hash_key: str | bytes | None = None,
    error_scores: Sequence[float] | Tensor | None = None,
) -> tuple[int, ...]:
    """Select exactly ``count`` sorted indices from ``range(size)``.

    ``front`` and ``tail`` select contiguous endpoint windows. ``center``
    selects a contiguous window with a left-biased start when the two unused
    margins cannot be equal. ``hash-random`` ranks indices by a domain-separated
    SHA-256 digest, avoiding Python/RNG-version dependence. ``top-error`` ranks
    descending finite non-negative scores and breaks ties by the lower index.
    """

    size_value = _require_plain_int(size, name="size")
    count_value = _require_plain_int(count, name="count")
    if size_value <= 0:
        raise ValueError("size must be positive")
    if not 0 <= count_value <= size_value:
        raise ValueError(f"count must lie in [0, {size_value}]")
    if not isinstance(strategy, str):
        raise TypeError("strategy must be a string")
    if strategy not in INDEX_STRATEGIES:
        raise ValueError(
            f"strategy must be one of {sorted(INDEX_STRATEGIES)}, got {strategy!r}"
        )

    if strategy == "hash-random":
        if not isinstance(hash_key, (str, bytes)) or len(hash_key) == 0:
            raise ValueError("hash-random requires a non-empty str or bytes hash_key")
        if error_scores is not None:
            raise ValueError("hash-random does not accept error_scores")
    elif hash_key is not None:
        raise ValueError(f"{strategy} does not accept hash_key")

    normalized_scores: tuple[float, ...] | None = None
    if strategy == "top-error":
        if error_scores is None:
            raise ValueError("top-error requires error_scores")
        normalized_scores = _normalize_error_scores(error_scores, size=size_value)
    elif error_scores is not None:
        raise ValueError(f"{strategy} does not accept error_scores")

    if count_value == 0:
        return ()
    if strategy == "front":
        return tuple(range(count_value))
    if strategy == "tail":
        return tuple(range(size_value - count_value, size_value))
    if strategy == "center":
        start = (size_value - count_value) // 2
        return tuple(range(start, start + count_value))
    if strategy == "hash-random":
        key_bytes = hash_key.encode("utf-8") if isinstance(hash_key, str) else hash_key
        assert isinstance(key_bytes, bytes)
        prefix = (
            _HASH_DOMAIN
            + len(key_bytes).to_bytes(8, byteorder="big", signed=False)
            + key_bytes
        )
        ranked = sorted(
            range(size_value),
            key=lambda index: (
                hashlib.sha256(
                    prefix + index.to_bytes(8, byteorder="big", signed=False)
                ).digest(),
                index,
            ),
        )
        return tuple(sorted(ranked[:count_value]))

    assert normalized_scores is not None
    ranked = sorted(
        range(size_value), key=lambda index: (-normalized_scores[index], index)
    )
    return tuple(sorted(ranked[:count_value]))


def protocol_hash_random_indices(
    size: int,
    count: int,
    case_id: str,
    budget_label: str,
) -> tuple[int, ...]:
    """Return the E5 protocol's outcome-independent random token mask.

    For every token ``t``, the rank is the raw SHA-256 digest of exactly
    ``e5-token-random-v1|<case_id>|<budget_label>|<t>`` encoded as UTF-8.
    There is no additional domain separator, length field, NUL, or newline.
    ``budget_label`` is one of the three ASCII labels frozen by the protocol,
    and ``count`` must equal ``ceil(float(budget_label) * size)``.
    """

    size_value = _require_plain_int(size, name="size")
    count_value = _require_plain_int(count, name="count")
    if size_value <= 0:
        raise ValueError("size must be positive")
    if not 0 <= count_value <= size_value:
        raise ValueError(f"count must lie in [0, {size_value}]")
    if not isinstance(case_id, str) or not case_id:
        raise ValueError("case_id must be a non-empty string")
    if not isinstance(budget_label, str) or budget_label not in PROTOCOL_RANDOM_BUDGET_LABELS:
        raise ValueError(
            "budget_label must be exactly '0.05', '0.15', or '0.30'"
        )
    expected_count = math.ceil(float(budget_label) * size_value)
    if count_value != expected_count:
        raise ValueError(
            f"count {count_value} does not equal ceil({budget_label} * "
            f"{size_value}) = {expected_count}"
        )

    ranked = sorted(
        range(size_value),
        key=lambda token_index: (
            hashlib.sha256(
                (
                    f"e5-token-random-v1|{case_id}|{budget_label}|{token_index}"
                ).encode("utf-8")
            ).digest(),
            token_index,
        ),
    )
    return tuple(sorted(ranked[:count_value]))


def squared_error_scores(
    transplanted: Sequence[Sequence[Tensor]],
    gold_segment: Sequence[Sequence[Tensor]],
    *,
    axis: ErrorAxis,
    components: ComponentSelection = "both",
) -> tuple[float, ...]:
    """Return raw squared residual energy per token or per layer.

    Scores are oracle diagnostics computed against PF gold.  They are absolute
    squared error—not normalized relative error—and are intended only as input
    to the deterministic ``top-error`` selector.
    """

    candidate, gold = _validate_aligned_segments(transplanted, gold_segment)
    selected_components = _component_offsets(
        _normalize_component_selection(components)
    )
    if not isinstance(axis, str):
        raise TypeError("axis must be 'token' or 'layer'")
    if axis not in ERROR_AXES:
        raise ValueError(f"axis must be 'token' or 'layer', got {axis!r}")

    token_count = int(candidate[0][0].shape[-2])
    if axis == "token":
        scores = torch.zeros(
            token_count,
            dtype=torch.float64,
            device=candidate[0][0].device,
        )
        for candidate_pair, gold_pair in zip(candidate, gold, strict=True):
            for component_index in selected_components:
                difference = (
                    candidate_pair[component_index].detach().to(torch.float32)
                    - gold_pair[component_index].detach().to(torch.float32)
                )
                scores += difference.square().sum(dim=(0, 1, 3), dtype=torch.float64)
        result = tuple(float(value) for value in scores.cpu().tolist())
    else:
        values: list[float] = []
        for candidate_pair, gold_pair in zip(candidate, gold, strict=True):
            score = torch.zeros(
                (), dtype=torch.float64, device=candidate_pair[0].device
            )
            for component_index in selected_components:
                difference = (
                    candidate_pair[component_index].detach().to(torch.float32)
                    - gold_pair[component_index].detach().to(torch.float32)
                )
                score += difference.square().sum(dtype=torch.float64)
            values.append(float(score.cpu().item()))
        result = tuple(values)
    if not all(math.isfinite(value) and value >= 0 for value in result):
        raise ValueError("cache residual scores must be finite and non-negative")
    return result


def normalized_token_error_scores(
    transplanted: Sequence[Sequence[Tensor]],
    gold_segment: Sequence[Sequence[Tensor]],
    *,
    components: ComponentSelection = "both",
) -> tuple[float, ...]:
    """Compute the frozen E5 oracle token-error ranking scores in FP32.

    For token ``t``, layer ``l``, and selected component ``c`` the contribution
    is::

        sum_{b,h,d} (raw[l,c,t] - gold[l,c,t])**2
        -------------------------------------------------
        mean_u sum_{b,h,d} gold[l,c,u]**2 + 1e-12

    Contributions are averaged uniformly over layers and selected components.
    This is deliberately gold-dependent and therefore non-deployable.
    """

    candidate, gold = _validate_aligned_segments(transplanted, gold_segment)
    selected_components = _component_offsets(
        _normalize_component_selection(components)
    )
    token_count = int(candidate[0][0].shape[-2])
    scores = torch.zeros(
        token_count,
        dtype=torch.float32,
        device=candidate[0][0].device,
    )
    for candidate_pair, gold_pair in zip(candidate, gold, strict=True):
        for component_index in selected_components:
            candidate_values = candidate_pair[component_index].detach().to(torch.float32)
            gold_values = gold_pair[component_index].detach().to(torch.float32)
            difference = candidate_values - gold_values
            numerator = difference.square().sum(dim=(0, 1, 3))
            denominator = gold_values.square().sum(dim=(0, 1, 3)).mean() + 1e-12
            scores += numerator / denominator
    scores /= float(len(candidate) * len(selected_components))
    result = tuple(float(value) for value in scores.cpu().tolist())
    if not all(math.isfinite(value) and value >= 0 for value in result):
        raise ValueError("normalized token error scores must be finite and non-negative")
    return result


def restore_segment_from_gold(
    transplanted: Sequence[Sequence[Tensor]],
    gold_segment: Sequence[Sequence[Tensor]],
    *,
    token_indices: Sequence[int] | Tensor,
    layer_indices: Sequence[int] | Tensor,
    components: ComponentSelection,
) -> CacheTensors:
    """Return an independent segment with selected entries restored from gold.

    Token indices are local to the transplanted ``L-1`` segment.  The caller is
    responsible for slicing the gold PF cache at the aligned target physical
    positions before calling this function.  Neither input is ever modified.
    """

    candidate, gold = _validate_aligned_segments(transplanted, gold_segment)
    component_selection = _normalize_component_selection(components)
    tokens = _normalize_indices(
        token_indices,
        size=int(candidate[0][0].shape[-2]),
        name="token_indices",
    )
    layers = _normalize_indices(
        layer_indices, size=len(candidate), name="layer_indices"
    )
    selected_layers = frozenset(layers)
    selected_components = frozenset(_component_offsets(component_selection))

    output: list[LayerTensors] = []
    for layer_index, (candidate_pair, gold_pair) in enumerate(
        zip(candidate, gold, strict=True)
    ):
        restored: list[Tensor] = []
        for component_index, (candidate_tensor, gold_tensor) in enumerate(
            zip(candidate_pair, gold_pair, strict=True)
        ):
            result = candidate_tensor.clone()
            if (
                tokens
                and layer_index in selected_layers
                and component_index in selected_components
            ):
                index = torch.tensor(
                    tokens, device=result.device, dtype=torch.long
                )
                result = torch.index_copy(
                    result,
                    -2,
                    index,
                    torch.index_select(gold_tensor, -2, index),
                )
            restored.append(result)
        output.append((restored[0], restored[1]))
    return tuple(output)


def restoration_budget(
    transplanted: Sequence[Sequence[Tensor]],
    *,
    token_indices: Sequence[int] | Tensor,
    layer_indices: Sequence[int] | Tensor,
    components: ComponentSelection,
) -> dict[str, Any]:
    """Account for the exact logical payload selected for oracle restoration."""

    candidate = _validate_segment(transplanted, name="transplanted")
    component_selection = _normalize_component_selection(components)
    token_count = int(candidate[0][0].shape[-2])
    tokens = _normalize_indices(
        token_indices, size=token_count, name="token_indices"
    )
    layers = _normalize_indices(
        layer_indices, size=len(candidate), name="layer_indices"
    )
    component_offsets = _component_offsets(component_selection)

    total_elements = sum(
        tensor.numel() for pair in candidate for tensor in pair
    )
    total_bytes = sum(
        tensor.numel() * tensor.element_size()
        for pair in candidate
        for tensor in pair
    )
    restored_elements = 0
    restored_bytes = 0
    for layer_index in layers:
        for component_index in component_offsets:
            tensor = candidate[layer_index][component_index]
            elements_per_token = tensor.numel() // token_count
            selected_elements = elements_per_token * len(tokens)
            restored_elements += selected_elements
            restored_bytes += selected_elements * tensor.element_size()

    return {
        "total_tokens": token_count,
        "selected_tokens": len(tokens),
        "selected_token_indices": list(tokens),
        "token_fraction": float(len(tokens) / token_count),
        "total_layers": len(candidate),
        "selected_layers": len(layers),
        "selected_layer_indices": list(layers),
        "layer_fraction": float(len(layers) / len(candidate)),
        "components": component_selection,
        "selected_component_count": len(component_offsets),
        "logical_restored_elements": int(restored_elements),
        "logical_total_segment_elements": int(total_elements),
        "restored_element_fraction": float(restored_elements / total_elements),
        "logical_restored_bytes": int(restored_bytes),
        "logical_total_segment_bytes": int(total_bytes),
        "restored_byte_fraction": float(restored_bytes / total_bytes),
        "accounting_scope": (
            "logical overwritten tensor payload; not recomputation cost or measured traffic"
        ),
    }


__all__ = [
    "COMPONENT_SELECTIONS",
    "ERROR_AXES",
    "INDEX_STRATEGIES",
    "PROTOCOL_RANDOM_BUDGET_LABELS",
    "CacheTensors",
    "ComponentSelection",
    "ErrorAxis",
    "IndexStrategy",
    "LayerTensors",
    "normalized_token_error_scores",
    "protocol_hash_random_indices",
    "restoration_budget",
    "restore_segment_from_gold",
    "select_indices",
    "squared_error_scores",
]
