"""Model-native RoPE cache relocation for locked dense decoder experiments.

The cache tensor manipulation in :mod:`direct_kv.hf_qwen` is architecture
agnostic for ordinary ``DynamicCache`` layers, but its convenience RoPE entry
points deliberately accept Qwen2 only.  This module adds a narrow dispatcher
for the two frozen experiment families: Qwen2 and Llama (including SmolLM2).

Only default, sequence-length-independent RoPE is accepted.  Position mapping
changes the explicit rotary phase of cached keys and clones values unchanged;
it does not claim to repair causal-prefix-dependent content state.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeAlias

import torch
from torch import Tensor
from transformers.cache_utils import DynamicCache
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding

from .hf_qwen import (
    CacheTensors,
    UnsupportedRotaryError,
    append_dynamic_cache_tensors,
    dynamic_cache_from_tensors,
    dynamic_cache_to_tensors,
    remap_post_rope_keys,
    slice_dynamic_cache,
)


RotaryEmbedding: TypeAlias = Qwen2RotaryEmbedding | LlamaRotaryEmbedding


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
                f"{name} length {normalized.shape[0]} != key sequence length "
                f"{sequence_length}"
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


def resolve_rotary_embedding(model_or_rotary: object) -> RotaryEmbedding:
    """Resolve the model-native Qwen2/Llama rotary module without guessing."""

    if isinstance(model_or_rotary, (Qwen2RotaryEmbedding, LlamaRotaryEmbedding)):
        return model_or_rotary
    candidates = (
        getattr(model_or_rotary, "rotary_emb", None),
        getattr(getattr(model_or_rotary, "model", None), "rotary_emb", None),
    )
    for candidate in candidates:
        if isinstance(candidate, (Qwen2RotaryEmbedding, LlamaRotaryEmbedding)):
            return candidate
    raise UnsupportedRotaryError(
        "expected a Qwen2/Llama rotary embedding or a corresponding model with "
        "a model-native rotary_emb module"
    )


def rotary_family(model_or_rotary: object) -> str:
    rotary = resolve_rotary_embedding(model_or_rotary)
    if isinstance(rotary, Qwen2RotaryEmbedding):
        return "qwen2"
    if isinstance(rotary, LlamaRotaryEmbedding):
        return "llama"
    raise AssertionError("unreachable rotary family")


def _require_default_rope(rotary: RotaryEmbedding) -> None:
    rope_type = getattr(rotary, "rope_type", None)
    if rope_type != "default":
        raise UnsupportedRotaryError(
            "position-only convenience mapping supports only rope_type='default'; "
            f"got {rope_type!r}. Retain and pass the actual source/target cos/sin "
            "values for length-dependent or scaled variants."
        )


def native_rotary_cos_sin(
    model_or_rotary: object,
    reference_keys: Tensor,
    positions: Tensor | Sequence[int],
) -> tuple[Tensor, Tensor]:
    """Evaluate the resolved model-native default RoPE at explicit positions."""

    if not isinstance(reference_keys, Tensor) or reference_keys.ndim != 4:
        raise ValueError(
            "reference_keys must have [batch, kv_heads, sequence, head_dim]"
        )
    if not reference_keys.dtype.is_floating_point:
        raise TypeError("reference_keys must have a floating-point dtype")
    rotary = resolve_rotary_embedding(model_or_rotary)
    _require_default_rope(rotary)
    position_ids = _normalize_positions(
        positions,
        batch_size=reference_keys.shape[0],
        sequence_length=reference_keys.shape[-2],
        device=reference_keys.device,
        name="positions",
    )
    cos, sin = rotary(reference_keys, position_ids)
    expected = (
        reference_keys.shape[0],
        reference_keys.shape[-2],
        reference_keys.shape[-1],
    )
    if cos.shape != expected or sin.shape != expected:
        raise UnsupportedRotaryError(
            f"native rotary output must have shape {expected}; got "
            f"cos={tuple(cos.shape)}, sin={tuple(sin.shape)}"
        )
    return cos, sin


def remap_rope_post_rope_keys(
    model_or_rotary: object,
    post_rope_keys: Tensor,
    *,
    source_positions: Tensor | Sequence[int],
    target_positions: Tensor | Sequence[int],
) -> Tensor:
    """De-rotate and re-rotate cached Qwen2/Llama keys at target positions."""

    if not isinstance(post_rope_keys, Tensor) or post_rope_keys.ndim != 4:
        raise ValueError(
            "post_rope_keys must have [batch, kv_heads, sequence, head_dim]"
        )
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
    rotary = resolve_rotary_embedding(model_or_rotary)
    _require_default_rope(rotary)

    # One native call guarantees identical frequencies/scaling for both sets.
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


def remap_rope_cache_tensors(
    model_or_rotary: object,
    layer_tensors: Sequence[Sequence[Tensor]],
    *,
    source_positions: Tensor | Sequence[int],
    target_positions: Tensor | Sequence[int],
) -> CacheTensors:
    """Position-map every key tensor and independently clone every value."""

    if len(layer_tensors) == 0:
        return ()
    validated = dynamic_cache_to_tensors(dynamic_cache_from_tensors(layer_tensors))
    return tuple(
        (
            remap_rope_post_rope_keys(
                model_or_rotary,
                key,
                source_positions=source_positions,
                target_positions=target_positions,
            ),
            value.clone(),
        )
        for key, value in validated
    )


def transplant_rope_cache_segment(
    model_or_rotary: object,
    prefix: DynamicCache,
    source: DynamicCache,
    start: int,
    end: int,
    *,
    source_positions: Tensor | Sequence[int],
    target_positions: Tensor | Sequence[int],
) -> DynamicCache:
    """Copy, position-map, and append ``source[start:end]`` after ``prefix``."""

    segment = dynamic_cache_to_tensors(slice_dynamic_cache(source, start, end))
    mapped = remap_rope_cache_tensors(
        model_or_rotary,
        segment,
        source_positions=source_positions,
        target_positions=target_positions,
    )
    return append_dynamic_cache_tensors(prefix, mapped)


__all__ = [
    "native_rotary_cos_sin",
    "remap_rope_cache_tensors",
    "remap_rope_post_rope_keys",
    "resolve_rotary_embedding",
    "rotary_family",
    "transplant_rope_cache_segment",
]
