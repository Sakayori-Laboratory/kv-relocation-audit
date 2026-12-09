"""Strict Hugging Face Qwen2 cache utilities for the TX-B1 experiments.

The experiment is pinned to ``transformers==5.14.1``.  This module deliberately
supports only ordinary, non-offloaded ``DynamicCache`` layers whose tensors use
the Qwen2 layout ``[batch, kv_heads, sequence, head_dim]``.  Failing loudly is
preferable to silently treating a sliding, static, quantized, or hybrid cache as
an ordinary dense cache.

Every public cache operation returns fresh tensors/cache objects.  None of the
functions crop, update, or otherwise mutate a cache supplied by the caller.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeAlias

import torch
from torch import Tensor
from transformers.cache_utils import DynamicCache, DynamicLayer
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2RotaryEmbedding,
    rotate_half,
)


SUPPORTED_TRANSFORMERS_VERSION = "5.14.1"

LayerTensors: TypeAlias = tuple[Tensor, Tensor]
CacheTensors: TypeAlias = tuple[LayerTensors, ...]


class UnsupportedCacheError(ValueError):
    """Raised when a cache layout cannot be handled without changing semantics."""


class UnsupportedRotaryError(ValueError):
    """Raised when model-native RoPE values cannot be reconstructed exactly."""


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_layer_pair(
    pair: Sequence[Tensor],
    *,
    layer_idx: int,
    expected_seq_length: int | None = None,
) -> LayerTensors:
    if len(pair) != 2:
        raise ValueError(
            f"layer {layer_idx} must contain exactly (key, value), got {len(pair)} items"
        )
    key, value = pair
    if not isinstance(key, Tensor) or not isinstance(value, Tensor):
        raise TypeError(f"layer {layer_idx} key and value must both be torch.Tensor")
    if key.ndim != 4 or value.ndim != 4:
        raise ValueError(
            f"layer {layer_idx} must use [batch, heads, sequence, head_dim]; "
            f"got key={tuple(key.shape)}, value={tuple(value.shape)}"
        )
    if key.shape != value.shape:
        raise ValueError(
            f"layer {layer_idx} Qwen2 key/value shapes differ: "
            f"{tuple(key.shape)} != {tuple(value.shape)}"
        )
    if key.dtype != value.dtype:
        raise ValueError(
            f"layer {layer_idx} key/value dtypes differ: {key.dtype} != {value.dtype}"
        )
    if key.device != value.device:
        raise ValueError(
            f"layer {layer_idx} key/value devices differ: {key.device} != {value.device}"
        )
    if expected_seq_length is not None and key.shape[-2] != expected_seq_length:
        raise ValueError(
            f"layer {layer_idx} sequence length {key.shape[-2]} differs from "
            f"layer 0 length {expected_seq_length}"
        )
    return key, value


def _validated_cache_layers(cache: DynamicCache) -> CacheTensors:
    if not isinstance(cache, DynamicCache):
        raise UnsupportedCacheError(
            "only transformers.cache_utils.DynamicCache is supported; "
            f"got {type(cache).__module__}.{type(cache).__qualname__}"
        )
    if getattr(cache, "offloading", False):
        raise UnsupportedCacheError(
            "offloaded DynamicCache is unsupported because reading its layer tensors "
            "outside the cache prefetch stream is not guaranteed to be safe"
        )

    if not cache.layers:
        return ()

    initialized = [bool(getattr(layer, "is_initialized", False)) for layer in cache.layers]
    if not any(initialized):
        raise UnsupportedCacheError(
            "a preallocated but wholly uninitialized DynamicCache has no per-layer "
            "tensors to convert; initialize it with a model forward first"
        )
    if not all(initialized):
        missing = [str(i) for i, ready in enumerate(initialized) if not ready]
        raise UnsupportedCacheError(
            "partially initialized DynamicCache is unsupported; uninitialized layers: "
            + ", ".join(missing)
        )

    pairs: list[LayerTensors] = []
    expected_seq_length: int | None = None
    expected_prefix_shape: tuple[int, int, int] | None = None
    for layer_idx, layer in enumerate(cache.layers):
        if not isinstance(layer, DynamicLayer) or bool(getattr(layer, "is_sliding", False)):
            raise UnsupportedCacheError(
                f"layer {layer_idx} is {type(layer).__qualname__}; only non-sliding "
                "DynamicLayer is supported"
            )
        key, value = _validate_layer_pair(
            (layer.keys, layer.values),
            layer_idx=layer_idx,
            expected_seq_length=expected_seq_length,
        )
        if expected_seq_length is None:
            expected_seq_length = key.shape[-2]
            expected_prefix_shape = (key.shape[0], key.shape[1], key.shape[-1])
        elif (key.shape[0], key.shape[1], key.shape[-1]) != expected_prefix_shape:
            raise ValueError(
                f"layer {layer_idx} batch/head/head_dim layout differs from layer 0: "
                f"{(key.shape[0], key.shape[1], key.shape[-1])} != {expected_prefix_shape}"
            )
        pairs.append((key, value))
    return tuple(pairs)


def cache_sequence_length(cache: DynamicCache) -> int:
    """Return a cross-layer validated sequence length without changing ``cache``.

    A truly empty lazy ``DynamicCache()`` has length zero.  A config-preallocated
    but uninitialized cache is also reported as zero, provided every layer is
    still uninitialized.  Mixed initialized/uninitialized states are rejected.
    """

    if not isinstance(cache, DynamicCache):
        raise UnsupportedCacheError(
            "only transformers.cache_utils.DynamicCache is supported; "
            f"got {type(cache).__module__}.{type(cache).__qualname__}"
        )
    if getattr(cache, "offloading", False):
        raise UnsupportedCacheError("offloaded DynamicCache is unsupported")
    if not cache.layers:
        return 0
    initialized = [bool(getattr(layer, "is_initialized", False)) for layer in cache.layers]
    if not any(initialized):
        return 0
    pairs = _validated_cache_layers(cache)
    return pairs[0][0].shape[-2]


def dynamic_cache_to_tensors(cache: DynamicCache) -> CacheTensors:
    """Copy a populated dense ``DynamicCache`` into independent layer tensors."""

    return tuple((key.clone(), value.clone()) for key, value in _validated_cache_layers(cache))


def dynamic_cache_from_tensors(layer_tensors: Sequence[Sequence[Tensor]]) -> DynamicCache:
    """Build an independent dense ``DynamicCache`` from per-layer Qwen2 tensors."""

    if not isinstance(layer_tensors, Sequence):
        raise TypeError("layer_tensors must be a sequence of (key, value) pairs")
    if len(layer_tensors) == 0:
        return DynamicCache()

    validated: list[LayerTensors] = []
    expected_seq_length: int | None = None
    expected_prefix_shape: tuple[int, int, int] | None = None
    for layer_idx, pair in enumerate(layer_tensors):
        key, value = _validate_layer_pair(
            pair,
            layer_idx=layer_idx,
            expected_seq_length=expected_seq_length,
        )
        if expected_seq_length is None:
            expected_seq_length = key.shape[-2]
            expected_prefix_shape = (key.shape[0], key.shape[1], key.shape[-1])
        elif (key.shape[0], key.shape[1], key.shape[-1]) != expected_prefix_shape:
            raise ValueError(
                f"layer {layer_idx} batch/head/head_dim layout differs from layer 0: "
                f"{(key.shape[0], key.shape[1], key.shape[-1])} != {expected_prefix_shape}"
            )
        validated.append((key, value))

    # DynamicCache's ddp-data constructor calls update and therefore allocates
    # independent tensors.  Explicit clones also make the ownership contract
    # robust to a future update implementation that adopts its input directly.
    copied = tuple((key.clone(), value.clone()) for key, value in validated)
    return DynamicCache(ddp_cache_data=copied)


def clone_dynamic_cache(cache: DynamicCache) -> DynamicCache:
    """Return a tensor-independent clone of a populated dense cache."""

    if cache_sequence_length(cache) == 0 and not cache.layers:
        return DynamicCache()
    return dynamic_cache_from_tensors(dynamic_cache_to_tensors(cache))


def slice_dynamic_cache(cache: DynamicCache, start: int, end: int) -> DynamicCache:
    """Copy the half-open token interval ``[start, end)`` into a new cache."""

    if not _is_int(start) or not _is_int(end):
        raise TypeError("start and end must be integers (bool is not accepted)")
    length = cache_sequence_length(cache)
    if not 0 <= start <= end <= length:
        raise IndexError(
            f"cache slice [{start}, {end}) is outside validated sequence length {length}"
        )
    if not cache.layers:
        return DynamicCache()
    layers = _validated_cache_layers(cache)
    return dynamic_cache_from_tensors(
        tuple(
            (key[..., start:end, :].clone(), value[..., start:end, :].clone())
            for key, value in layers
        )
    )


def crop_dynamic_cache(cache: DynamicCache, max_length: int) -> DynamicCache:
    """Copy the prefix ``[0, max_length)``; unlike HF ``crop``, never mutate."""

    if not _is_int(max_length):
        raise TypeError("max_length must be an integer (bool is not accepted)")
    return slice_dynamic_cache(cache, 0, max_length)


def append_dynamic_cache_tensors(
    prefix: DynamicCache,
    suffix_tensors: Sequence[Sequence[Tensor]],
) -> DynamicCache:
    """Append per-layer suffix tensors to ``prefix`` in a newly allocated cache."""

    if len(suffix_tensors) == 0:
        return clone_dynamic_cache(prefix)
    suffix_cache = dynamic_cache_from_tensors(suffix_tensors)
    return concat_dynamic_cache(prefix, suffix_cache)


def concat_dynamic_cache(prefix: DynamicCache, suffix: DynamicCache) -> DynamicCache:
    """Concatenate two dense caches along sequence, leaving both inputs untouched."""

    prefix_length = cache_sequence_length(prefix)
    suffix_length = cache_sequence_length(suffix)
    if not prefix.layers:
        return clone_dynamic_cache(suffix)
    if not suffix.layers:
        return clone_dynamic_cache(prefix)

    prefix_layers = _validated_cache_layers(prefix)
    suffix_layers = _validated_cache_layers(suffix)
    if len(prefix_layers) != len(suffix_layers):
        raise ValueError(
            f"cache layer counts differ: prefix={len(prefix_layers)}, "
            f"suffix={len(suffix_layers)}"
        )

    result: list[LayerTensors] = []
    for layer_idx, ((prefix_key, prefix_value), (suffix_key, suffix_value)) in enumerate(
        zip(prefix_layers, suffix_layers, strict=True)
    ):
        for name, left, right in (
            ("key", prefix_key, suffix_key),
            ("value", prefix_value, suffix_value),
        ):
            if left.shape[:2] + left.shape[-1:] != right.shape[:2] + right.shape[-1:]:
                raise ValueError(
                    f"layer {layer_idx} {name} non-sequence shapes differ: "
                    f"{tuple(left.shape)} vs {tuple(right.shape)}"
                )
            if left.dtype != right.dtype or left.device != right.device:
                raise ValueError(
                    f"layer {layer_idx} {name} dtype/device mismatch: "
                    f"{left.dtype}@{left.device} vs {right.dtype}@{right.device}"
                )
        result.append(
            (
                torch.cat((prefix_key, suffix_key), dim=-2),
                torch.cat((prefix_value, suffix_value), dim=-2),
            )
        )

    output = dynamic_cache_from_tensors(result)
    if cache_sequence_length(output) != prefix_length + suffix_length:
        raise RuntimeError("internal cache concatenation length check failed")
    return output


def append_dynamic_cache(prefix: DynamicCache, suffix: DynamicCache) -> DynamicCache:
    """Alias for :func:`concat_dynamic_cache`."""

    return concat_dynamic_cache(prefix, suffix)


def append_cache_segment(
    prefix: DynamicCache,
    source: DynamicCache,
    start: int,
    end: int,
) -> DynamicCache:
    """Copy ``source[start:end]`` after ``prefix`` in a new cache."""

    return concat_dynamic_cache(prefix, slice_dynamic_cache(source, start, end))


def _normalize_positions(
    positions: Tensor | Sequence[int],
    *,
    batch_size: int,
    sequence_length: int,
    device: torch.device,
    name: str,
) -> Tensor:
    if isinstance(positions, Tensor):
        if positions.dtype == torch.bool or positions.dtype.is_floating_point:
            raise TypeError(f"{name} must contain integer position ids")
        normalized = positions.to(device=device, dtype=torch.long)
    else:
        normalized = torch.as_tensor(positions, device=device)
        if normalized.dtype == torch.bool or normalized.dtype.is_floating_point:
            raise TypeError(f"{name} must contain integer position ids")
        normalized = normalized.to(dtype=torch.long)

    if normalized.ndim == 1:
        if normalized.shape[0] != sequence_length:
            raise ValueError(
                f"{name} length {normalized.shape[0]} != key sequence length {sequence_length}"
            )
        normalized = normalized.unsqueeze(0).expand(batch_size, -1)
    elif normalized.ndim == 2:
        if normalized.shape != (batch_size, sequence_length):
            raise ValueError(
                f"{name} must have shape [{batch_size}, {sequence_length}], "
                f"got {tuple(normalized.shape)}"
            )
    else:
        raise ValueError(f"{name} must be rank 1 or 2, got rank {normalized.ndim}")
    if torch.any(normalized < 0):
        raise ValueError(f"{name} contains a negative position id")
    return normalized


def _resolve_qwen2_rotary_embedding(model_or_rotary: object) -> Qwen2RotaryEmbedding:
    if isinstance(model_or_rotary, Qwen2RotaryEmbedding):
        return model_or_rotary
    candidates = [
        getattr(model_or_rotary, "rotary_emb", None),
        getattr(getattr(model_or_rotary, "model", None), "rotary_emb", None),
    ]
    for candidate in candidates:
        if isinstance(candidate, Qwen2RotaryEmbedding):
            return candidate
    raise UnsupportedRotaryError(
        "expected Qwen2RotaryEmbedding, Qwen2Model, or Qwen2ForCausalLM with "
        "a model-native Qwen2 rotary_emb module"
    )


def qwen2_rotary_cos_sin(
    model_or_rotary: object,
    reference_keys: Tensor,
    positions: Tensor | Sequence[int],
) -> tuple[Tensor, Tensor]:
    """Evaluate locked Qwen2's native default RoPE at explicit positions.

    Dynamic/length-dependent RoPE is intentionally rejected here: the current
    module buffers may not reproduce the frequencies originally used to create
    old cached keys.  Such a caller must retain and pass the actual source and
    target ``cos``/``sin`` tensors to :func:`remap_post_rope_keys`.
    """

    if not isinstance(reference_keys, Tensor) or reference_keys.ndim != 4:
        raise ValueError("reference_keys must have [batch, kv_heads, sequence, head_dim]")
    if not reference_keys.dtype.is_floating_point:
        raise TypeError("reference_keys must have a floating-point dtype")
    rotary = _resolve_qwen2_rotary_embedding(model_or_rotary)
    if getattr(rotary, "rope_type", None) != "default":
        raise UnsupportedRotaryError(
            f"model-native convenience path supports rope_type='default', got "
            f"{getattr(rotary, 'rope_type', None)!r}; pass the exact cos/sin values "
            "used at source and target instead"
        )
    position_ids = _normalize_positions(
        positions,
        batch_size=reference_keys.shape[0],
        sequence_length=reference_keys.shape[-2],
        device=reference_keys.device,
        name="positions",
    )
    cos, sin = rotary(reference_keys, position_ids)
    expected = (reference_keys.shape[0], reference_keys.shape[-2], reference_keys.shape[-1])
    if cos.shape != expected or sin.shape != expected:
        raise UnsupportedRotaryError(
            f"Qwen2 rotary output must have shape {expected}; got "
            f"cos={tuple(cos.shape)}, sin={tuple(sin.shape)}"
        )
    return cos, sin


def _normalize_rotary_values(values: Tensor, keys: Tensor, *, name: str) -> Tensor:
    if not isinstance(values, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if values.ndim == 4 and values.shape[1] == 1:
        values = values[:, 0]
    if values.ndim != 3:
        raise ValueError(f"{name} must have [batch, sequence, head_dim], got {tuple(values.shape)}")
    expected_tail = (keys.shape[-2], keys.shape[-1])
    if values.shape[-2:] != expected_tail or values.shape[0] not in (1, keys.shape[0]):
        raise ValueError(
            f"{name} is not broadcastable to keys: values={tuple(values.shape)}, "
            f"keys={tuple(keys.shape)}"
        )
    if not values.dtype.is_floating_point:
        raise TypeError(f"{name} must have a floating-point dtype")
    return values.to(device=keys.device).unsqueeze(1)


def _require_qwen2_paired_layout(cos: Tensor, sin: Tensor, *, name: str) -> None:
    head_dim = cos.shape[-1]
    if head_dim % 2:
        raise UnsupportedRotaryError(f"{name} head_dim must be even, got {head_dim}")
    half = head_dim // 2
    # Qwen2 concatenates (freqs, freqs), so the two components transformed by
    # rotate_half must have identical coefficients.  Without this property the
    # simple closed-form inverse below is not valid.
    dtype = torch.promote_types(cos.dtype, sin.dtype)
    tolerance = 32 * torch.finfo(dtype).eps
    if not torch.allclose(cos[..., :half], cos[..., half:], rtol=tolerance, atol=tolerance):
        raise UnsupportedRotaryError(f"{name} cos does not follow Qwen2's paired-half layout")
    if not torch.allclose(sin[..., :half], sin[..., half:], rtol=tolerance, atol=tolerance):
        raise UnsupportedRotaryError(f"{name} sin does not follow Qwen2's paired-half layout")


def remap_post_rope_keys(
    post_rope_keys: Tensor,
    *,
    source_cos: Tensor,
    source_sin: Tensor,
    target_cos: Tensor,
    target_sin: Tensor,
) -> Tensor:
    """Algebraically de-rotate source keys and re-rotate them at target positions.

    The formula divides by ``cos**2 + sin**2`` and therefore remains correct
    when a native RoPE implementation applies a non-unit attention scaling
    factor.  It changes only explicit RoPE phase; it cannot repair the cached
    key's causal-prefix-dependent content state.
    """

    if not isinstance(post_rope_keys, Tensor) or post_rope_keys.ndim != 4:
        raise ValueError("post_rope_keys must have [batch, kv_heads, sequence, head_dim]")
    if not post_rope_keys.dtype.is_floating_point:
        raise TypeError("post_rope_keys must have a floating-point dtype")
    if post_rope_keys.shape[-1] % 2:
        raise UnsupportedRotaryError(
            f"Qwen2 rotate_half requires an even head_dim, got {post_rope_keys.shape[-1]}"
        )

    source_cos_4d = _normalize_rotary_values(source_cos, post_rope_keys, name="source_cos")
    source_sin_4d = _normalize_rotary_values(source_sin, post_rope_keys, name="source_sin")
    target_cos_4d = _normalize_rotary_values(target_cos, post_rope_keys, name="target_cos")
    target_sin_4d = _normalize_rotary_values(target_sin, post_rope_keys, name="target_sin")
    _require_qwen2_paired_layout(source_cos_4d, source_sin_4d, name="source")
    _require_qwen2_paired_layout(target_cos_4d, target_sin_4d, name="target")

    work_dtype = (
        torch.float32
        if post_rope_keys.dtype in (torch.float16, torch.bfloat16)
        else post_rope_keys.dtype
    )
    keys = post_rope_keys.to(work_dtype)
    source_cos_work = source_cos_4d.to(work_dtype)
    source_sin_work = source_sin_4d.to(work_dtype)
    target_cos_work = target_cos_4d.to(work_dtype)
    target_sin_work = target_sin_4d.to(work_dtype)

    denominator = source_cos_work.square() + source_sin_work.square()
    minimum = torch.finfo(work_dtype).tiny
    if torch.any(denominator <= minimum):
        raise UnsupportedRotaryError("source RoPE cos/sin are singular and cannot be inverted")

    unrotated = (
        keys * source_cos_work - rotate_half(keys) * source_sin_work
    ) / denominator
    remapped = unrotated * target_cos_work + rotate_half(unrotated) * target_sin_work
    return remapped.to(dtype=post_rope_keys.dtype)


def remap_qwen2_post_rope_keys(
    model_or_rotary: object,
    post_rope_keys: Tensor,
    *,
    source_positions: Tensor | Sequence[int],
    target_positions: Tensor | Sequence[int],
) -> Tensor:
    """Map Qwen2 post-RoPE keys between explicit source and target positions."""

    if not isinstance(post_rope_keys, Tensor) or post_rope_keys.ndim != 4:
        raise ValueError("post_rope_keys must have [batch, kv_heads, sequence, head_dim]")
    batch_size, _, sequence_length, _ = post_rope_keys.shape
    source_ids = _normalize_positions(
        source_positions,
        batch_size=batch_size,
        sequence_length=sequence_length,
        device=post_rope_keys.device,
        name="source_positions",
    )
    target_ids = _normalize_positions(
        target_positions,
        batch_size=batch_size,
        sequence_length=sequence_length,
        device=post_rope_keys.device,
        name="target_positions",
    )
    rotary = _resolve_qwen2_rotary_embedding(model_or_rotary)
    if getattr(rotary, "rope_type", None) != "default":
        raise UnsupportedRotaryError(
            "position-only convenience mapping is exact only for the locked default "
            "Qwen2 RoPE; pass actual source/target cos/sin to remap_post_rope_keys"
        )

    # Evaluate both coordinates in one native call so they necessarily use one
    # set of model-native frequencies/scaling parameters.
    all_ids = torch.cat((source_ids, target_ids), dim=-1)
    cos, sin = rotary(post_rope_keys, all_ids)
    source_cos, target_cos = cos.split(sequence_length, dim=-2)
    source_sin, target_sin = sin.split(sequence_length, dim=-2)
    return remap_post_rope_keys(
        post_rope_keys,
        source_cos=source_cos,
        source_sin=source_sin,
        target_cos=target_cos,
        target_sin=target_sin,
    )


def remap_qwen2_cache_tensors(
    model_or_rotary: object,
    layer_tensors: Sequence[Sequence[Tensor]],
    *,
    source_positions: Tensor | Sequence[int],
    target_positions: Tensor | Sequence[int],
) -> CacheTensors:
    """Position-map every layer's key and independently clone every value."""

    if len(layer_tensors) == 0:
        return ()
    validated_cache = dynamic_cache_from_tensors(layer_tensors)
    validated = _validated_cache_layers(validated_cache)
    return tuple(
        (
            remap_qwen2_post_rope_keys(
                model_or_rotary,
                key,
                source_positions=source_positions,
                target_positions=target_positions,
            ),
            value.clone(),
        )
        for key, value in validated
    )


def transplant_qwen2_cache_segment(
    model_or_rotary: object,
    prefix: DynamicCache,
    source: DynamicCache,
    start: int,
    end: int,
    *,
    source_positions: Tensor | Sequence[int],
    target_positions: Tensor | Sequence[int],
) -> DynamicCache:
    """Copy, position-map, and append ``source[start:end]`` after ``prefix``.

    Values are copied unchanged, as specified by raw Direct KV Transplant.  This
    is an implementation of that approximation, not a claim that values are
    independent of their original causal prefix.
    """

    segment = dynamic_cache_to_tensors(slice_dynamic_cache(source, start, end))
    mapped = remap_qwen2_cache_tensors(
        model_or_rotary,
        segment,
        source_positions=source_positions,
        target_positions=target_positions,
    )
    return append_dynamic_cache_tensors(prefix, mapped)


__all__ = [
    "CacheTensors",
    "LayerTensors",
    "SUPPORTED_TRANSFORMERS_VERSION",
    "UnsupportedCacheError",
    "UnsupportedRotaryError",
    "append_cache_segment",
    "append_dynamic_cache",
    "append_dynamic_cache_tensors",
    "cache_sequence_length",
    "clone_dynamic_cache",
    "concat_dynamic_cache",
    "crop_dynamic_cache",
    "dynamic_cache_from_tensors",
    "dynamic_cache_to_tensors",
    "qwen2_rotary_cos_sin",
    "remap_post_rope_keys",
    "remap_qwen2_cache_tensors",
    "remap_qwen2_post_rope_keys",
    "slice_dynamic_cache",
    "transplant_qwen2_cache_segment",
]
