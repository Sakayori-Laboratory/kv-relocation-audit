from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import transformers

if transformers.__version__ != "5.14.1":
    pytest.skip(
        "HF cache tests are pinned to transformers==5.14.1; use the locked experiment environment",
        allow_module_level=True,
    )

from transformers import Qwen2Config, Qwen2ForCausalLM
from transformers.cache_utils import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2RotaryEmbedding,
    apply_rotary_pos_emb,
)


PROJECT_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from direct_kv.hf_qwen import (  # noqa: E402
    UnsupportedCacheError,
    UnsupportedRotaryError,
    append_cache_segment,
    append_dynamic_cache_tensors,
    cache_sequence_length,
    clone_dynamic_cache,
    concat_dynamic_cache,
    crop_dynamic_cache,
    dynamic_cache_from_tensors,
    dynamic_cache_to_tensors,
    qwen2_rotary_cos_sin,
    remap_post_rope_keys,
    remap_qwen2_cache_tensors,
    remap_qwen2_post_rope_keys,
    slice_dynamic_cache,
    transplant_qwen2_cache_segment,
)


def make_tensors(*, layers: int = 3, sequence: int = 6) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    generator = torch.Generator().manual_seed(1234)
    return tuple(
        (
            torch.randn(2, 2, sequence, 8, generator=generator, dtype=torch.float64),
            torch.randn(2, 2, sequence, 8, generator=generator, dtype=torch.float64),
        )
        for _ in range(layers)
    )


def make_cache(*, layers: int = 3, sequence: int = 6) -> DynamicCache:
    return dynamic_cache_from_tensors(make_tensors(layers=layers, sequence=sequence))


def make_rotary() -> Qwen2RotaryEmbedding:
    config = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
    )
    return Qwen2RotaryEmbedding(config)


def snapshot(cache: DynamicCache) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    return tuple((layer.keys.clone(), layer.values.clone()) for layer in cache.layers)


def assert_cache_unchanged(
    cache: DynamicCache,
    before: tuple[tuple[torch.Tensor, torch.Tensor], ...],
) -> None:
    assert len(cache.layers) == len(before)
    for layer, (key, value) in zip(cache.layers, before, strict=True):
        torch.testing.assert_close(layer.keys, key, rtol=0, atol=0)
        torch.testing.assert_close(layer.values, value, rtol=0, atol=0)


def test_cache_tensor_roundtrip_has_independent_ownership() -> None:
    original_tensors = make_tensors()
    cache = dynamic_cache_from_tensors(original_tensors)
    before = snapshot(cache)

    exported = dynamic_cache_to_tensors(cache)
    exported[0][0][0, 0, 0, 0] += 100
    assert_cache_unchanged(cache, before)

    reconstructed = dynamic_cache_from_tensors(exported)
    exported_before_mutation = exported[1][1].clone()
    reconstructed.layers[1].values.add_(7)
    torch.testing.assert_close(exported[1][1], exported_before_mutation, rtol=0, atol=0)

    # Building a cache must not grant it storage ownership of caller tensors.
    original_before = original_tensors[0][0].clone()
    cache.layers[0].keys.zero_()
    torch.testing.assert_close(original_tensors[0][0], original_before, rtol=0, atol=0)


def test_real_tiny_qwen2_cache_roundtrip_preserves_next_token_logits() -> None:
    config = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
    )
    torch.manual_seed(2026)
    model = Qwen2ForCausalLM(config).eval().double()
    with torch.no_grad():
        initial = model(input_ids=torch.tensor([[1, 2, 3, 4]]), use_cache=True)
    original = initial.past_key_values
    before = snapshot(original)
    roundtripped = dynamic_cache_from_tensors(dynamic_cache_to_tensors(original))
    assert_cache_unchanged(original, before)

    # Each model call mutates its own DynamicCache, so give the two gold paths
    # independent clones of the exact same prefix state.
    gold_cache = clone_dynamic_cache(original)
    test_cache = clone_dynamic_cache(roundtripped)
    with torch.no_grad():
        gold = model(
            input_ids=torch.tensor([[5]]),
            past_key_values=gold_cache,
            use_cache=True,
        )
        test = model(
            input_ids=torch.tensor([[5]]),
            past_key_values=test_cache,
            use_cache=True,
        )
    torch.testing.assert_close(test.logits, gold.logits, rtol=0, atol=0)
    for gold_layer, test_layer in zip(
        gold.past_key_values.layers, test.past_key_values.layers, strict=True
    ):
        torch.testing.assert_close(test_layer.keys, gold_layer.keys, rtol=0, atol=0)
        torch.testing.assert_close(test_layer.values, gold_layer.values, rtol=0, atol=0)


def test_clone_slice_crop_concat_and_append_do_not_mutate_inputs() -> None:
    cache = make_cache(sequence=6)
    before = snapshot(cache)

    cloned = clone_dynamic_cache(cache)
    sliced = slice_dynamic_cache(cache, 2, 5)
    cropped = crop_dynamic_cache(cache, 4)
    appended_segment = append_cache_segment(cropped, cache, 4, 6)
    concatenated = concat_dynamic_cache(sliced, cropped)
    tensor_appended = append_dynamic_cache_tensors(cropped, dynamic_cache_to_tensors(sliced))

    assert cache_sequence_length(cloned) == 6
    assert cache_sequence_length(sliced) == 3
    assert cache_sequence_length(cropped) == 4
    assert cache_sequence_length(appended_segment) == 6
    assert cache_sequence_length(concatenated) == 7
    assert cache_sequence_length(tensor_appended) == 7
    for layer_idx, layer in enumerate(cache.layers):
        torch.testing.assert_close(sliced.layers[layer_idx].keys, layer.keys[..., 2:5, :])
        torch.testing.assert_close(cropped.layers[layer_idx].values, layer.values[..., :4, :])
        torch.testing.assert_close(appended_segment.layers[layer_idx].keys, layer.keys)
    assert_cache_unchanged(cache, before)


def test_cache_bounds_and_unsupported_states_fail_loudly() -> None:
    cache = make_cache(sequence=4)
    with pytest.raises(IndexError, match="outside validated sequence length"):
        slice_dynamic_cache(cache, -1, 2)
    with pytest.raises(IndexError, match="outside validated sequence length"):
        crop_dynamic_cache(cache, 5)
    with pytest.raises(TypeError, match="bool"):
        slice_dynamic_cache(cache, True, 2)
    with pytest.raises(UnsupportedCacheError, match="only .*DynamicCache"):
        cache_sequence_length(object())  # type: ignore[arg-type]

    config_cache = DynamicCache(
        config=Qwen2Config(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
        )
    )
    assert cache_sequence_length(config_cache) == 0
    with pytest.raises(UnsupportedCacheError, match="wholly uninitialized"):
        dynamic_cache_to_tensors(config_cache)


def test_cache_layout_mismatches_are_rejected() -> None:
    tensors = list(make_tensors(layers=2, sequence=4))
    tensors[1] = (tensors[1][0][..., :3, :], tensors[1][1][..., :3, :])
    with pytest.raises(ValueError, match="differs from layer 0 length"):
        dynamic_cache_from_tensors(tensors)

    prefix = make_cache(layers=2, sequence=3)
    suffix = make_cache(layers=3, sequence=2)
    with pytest.raises(ValueError, match="layer counts differ"):
        concat_dynamic_cache(prefix, suffix)


def test_native_qwen2_position_remap_matches_fresh_target_rotation() -> None:
    rotary = make_rotary()
    generator = torch.Generator().manual_seed(9)
    raw_keys = torch.randn(2, 2, 5, 8, generator=generator, dtype=torch.float64)
    source_positions = torch.tensor([[1, 2, 3, 4, 5], [7, 8, 9, 10, 11]])
    target_positions = torch.tensor([[21, 22, 23, 24, 25], [40, 41, 42, 43, 44]])

    source_cos, source_sin = qwen2_rotary_cos_sin(rotary, raw_keys, source_positions)
    target_cos, target_sin = qwen2_rotary_cos_sin(rotary, raw_keys, target_positions)
    _, source_rotated = apply_rotary_pos_emb(
        raw_keys, raw_keys, source_cos, source_sin
    )
    _, target_gold = apply_rotary_pos_emb(
        raw_keys, raw_keys, target_cos, target_sin
    )
    source_before = source_rotated.clone()

    explicit = remap_post_rope_keys(
        source_rotated,
        source_cos=source_cos,
        source_sin=source_sin,
        target_cos=target_cos,
        target_sin=target_sin,
    )
    native = remap_qwen2_post_rope_keys(
        rotary,
        source_rotated,
        source_positions=source_positions,
        target_positions=target_positions,
    )

    torch.testing.assert_close(explicit, target_gold, rtol=2e-7, atol=2e-7)
    torch.testing.assert_close(native, target_gold, rtol=2e-7, atol=2e-7)
    torch.testing.assert_close(source_rotated, source_before, rtol=0, atol=0)


def test_explicit_remap_inverts_scaled_qwen2_rotation() -> None:
    rotary = make_rotary()
    raw = torch.randn(1, 2, 4, 8, dtype=torch.float64)
    source_cos, source_sin = qwen2_rotary_cos_sin(rotary, raw, [0, 1, 2, 3])
    target_cos, target_sin = qwen2_rotary_cos_sin(rotary, raw, [20, 21, 22, 23])
    source_cos = source_cos * 1.7
    source_sin = source_sin * 1.7
    target_cos = target_cos * 0.8
    target_sin = target_sin * 0.8
    _, source_rotated = apply_rotary_pos_emb(raw, raw, source_cos, source_sin)
    _, target_gold = apply_rotary_pos_emb(raw, raw, target_cos, target_sin)

    mapped = remap_post_rope_keys(
        source_rotated,
        source_cos=source_cos,
        source_sin=source_sin,
        target_cos=target_cos,
        target_sin=target_sin,
    )
    torch.testing.assert_close(mapped, target_gold, rtol=2e-7, atol=2e-7)


def test_remap_rejects_non_qwen2_layout_and_bad_positions() -> None:
    rotary = make_rotary()
    keys = torch.randn(1, 2, 3, 8)
    cos, sin = qwen2_rotary_cos_sin(rotary, keys, [0, 1, 2])
    bad_cos = cos.clone()
    bad_cos[..., 4:] += 0.25
    with pytest.raises(UnsupportedRotaryError, match="paired-half"):
        remap_post_rope_keys(
            keys,
            source_cos=bad_cos,
            source_sin=sin,
            target_cos=cos,
            target_sin=sin,
        )
    with pytest.raises(ValueError, match="negative"):
        remap_qwen2_post_rope_keys(
            rotary,
            keys,
            source_positions=[-1, 0, 1],
            target_positions=[3, 4, 5],
        )
    with pytest.raises(ValueError, match="length"):
        remap_qwen2_post_rope_keys(
            rotary,
            keys,
            source_positions=[0, 1],
            target_positions=[3, 4, 5],
        )


def test_layerwise_cache_mapping_clones_values() -> None:
    rotary = make_rotary()
    raw_layers = make_tensors(layers=3, sequence=4)
    source_positions = [2, 3, 4, 5]
    target_positions = [12, 13, 14, 15]
    source_cos, source_sin = qwen2_rotary_cos_sin(rotary, raw_layers[0][0], source_positions)
    rotated_layers = []
    for key, value in raw_layers:
        _, rotated = apply_rotary_pos_emb(key, key, source_cos, source_sin)
        rotated_layers.append((rotated, value))
    before_values = tuple(value.clone() for _, value in rotated_layers)

    mapped = remap_qwen2_cache_tensors(
        rotary,
        rotated_layers,
        source_positions=source_positions,
        target_positions=target_positions,
    )
    for layer_idx, (_, mapped_value) in enumerate(mapped):
        torch.testing.assert_close(mapped_value, before_values[layer_idx], rtol=0, atol=0)
        assert mapped_value.data_ptr() != rotated_layers[layer_idx][1].data_ptr()


def test_transplant_maps_keys_appends_values_and_preserves_inputs() -> None:
    rotary = make_rotary()
    raw_layers = make_tensors(layers=3, sequence=6)
    full_positions = torch.arange(6)
    full_cos, full_sin = qwen2_rotary_cos_sin(rotary, raw_layers[0][0], full_positions)
    source_layers = []
    for raw_key, value in raw_layers:
        _, rotated_key = apply_rotary_pos_emb(raw_key, raw_key, full_cos, full_sin)
        source_layers.append((rotated_key, value))
    source = dynamic_cache_from_tensors(source_layers)
    prefix = make_cache(layers=3, sequence=2)
    source_before = snapshot(source)
    prefix_before = snapshot(prefix)

    result = transplant_qwen2_cache_segment(
        rotary,
        prefix,
        source,
        1,
        4,
        source_positions=[1, 2, 3],
        target_positions=[2, 3, 4],
    )

    assert cache_sequence_length(result) == 5
    target_cos, target_sin = qwen2_rotary_cos_sin(
        rotary, raw_layers[0][0][..., 1:4, :], [2, 3, 4]
    )
    for layer_idx, (raw_key, value) in enumerate(raw_layers):
        _, gold_key = apply_rotary_pos_emb(
            raw_key[..., 1:4, :],
            raw_key[..., 1:4, :],
            target_cos,
            target_sin,
        )
        torch.testing.assert_close(
            result.layers[layer_idx].keys[..., 2:, :], gold_key, rtol=2e-7, atol=2e-7
        )
        torch.testing.assert_close(result.layers[layer_idx].values[..., 2:, :], value[..., 1:4, :])
    assert_cache_unchanged(source, source_before)
    assert_cache_unchanged(prefix, prefix_before)
