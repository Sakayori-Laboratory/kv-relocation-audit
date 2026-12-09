from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import transformers

if transformers.__version__ != "5.14.1":
    pytest.skip(
        "generic RoPE cache tests are pinned to transformers==5.14.1",
        allow_module_level=True,
    )

from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM
from transformers.models.llama.modeling_llama import (
    LlamaRotaryEmbedding,
    apply_rotary_pos_emb as apply_llama_rotary,
)
from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding


PROJECT_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from direct_kv.hf_qwen import (  # noqa: E402
    UnsupportedRotaryError,
    cache_sequence_length,
    clone_dynamic_cache,
)
from direct_kv.hf_rope import (  # noqa: E402
    native_rotary_cos_sin,
    remap_rope_post_rope_keys,
    resolve_rotary_embedding,
    rotary_family,
    transplant_rope_cache_segment,
)


def tiny_llama_config(**overrides: object) -> LlamaConfig:
    values: dict[str, object] = {
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": 8,
        "max_position_embeddings": 128,
    }
    values.update(overrides)
    return LlamaConfig(**values)


def test_llama_native_position_remap_matches_fresh_target_rotation() -> None:
    rotary = LlamaRotaryEmbedding(tiny_llama_config())
    generator = torch.Generator().manual_seed(20260720)
    raw = torch.randn(2, 4, 5, 8, generator=generator, dtype=torch.float64)
    source_positions = torch.tensor([[1, 2, 3, 4, 5], [7, 8, 9, 10, 11]])
    target_positions = torch.tensor([[21, 22, 23, 24, 25], [40, 41, 42, 43, 44]])
    source_cos, source_sin = native_rotary_cos_sin(
        rotary, raw, source_positions
    )
    target_cos, target_sin = native_rotary_cos_sin(
        rotary, raw, target_positions
    )
    _, source_rotated = apply_llama_rotary(
        raw, raw, source_cos, source_sin
    )
    _, target_gold = apply_llama_rotary(raw, raw, target_cos, target_sin)

    mapped = remap_rope_post_rope_keys(
        rotary,
        source_rotated,
        source_positions=source_positions,
        target_positions=target_positions,
    )
    torch.testing.assert_close(mapped, target_gold, rtol=2e-7, atol=2e-7)
    assert rotary_family(rotary) == "llama"


def test_tiny_llama_cache_segment_relocation_is_executable() -> None:
    torch.manual_seed(91)
    model = LlamaForCausalLM(tiny_llama_config()).eval().double()
    with torch.no_grad():
        source = model(
            input_ids=torch.tensor([[1, 2, 3, 4, 5, 6]]), use_cache=True
        )
        prefix = model(input_ids=torch.tensor([[7, 8]]), use_cache=True)
    mapped = transplant_rope_cache_segment(
        model,
        clone_dynamic_cache(prefix.past_key_values),
        source.past_key_values,
        2,
        5,
        source_positions=[2, 3, 4],
        target_positions=[2, 3, 4],
    )
    assert cache_sequence_length(mapped) == 5
    with torch.no_grad():
        resumed = model(
            input_ids=torch.tensor([[9]]),
            position_ids=torch.tensor([[5]]),
            cache_position=torch.tensor([5]),
            past_key_values=mapped,
            use_cache=True,
        )
    assert cache_sequence_length(resumed.past_key_values) == 6
    assert torch.isfinite(resumed.logits).all()


def test_dispatch_resolves_qwen_and_llama_but_not_arbitrary_objects() -> None:
    qwen = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
        )
    )
    llama = LlamaForCausalLM(tiny_llama_config())
    assert isinstance(resolve_rotary_embedding(qwen), Qwen2RotaryEmbedding)
    assert isinstance(resolve_rotary_embedding(llama), LlamaRotaryEmbedding)
    assert rotary_family(qwen) == "qwen2"
    assert rotary_family(llama) == "llama"
    with pytest.raises(UnsupportedRotaryError, match="Qwen2/Llama"):
        resolve_rotary_embedding(object())


def test_dynamic_llama_rope_is_rejected_by_position_only_convenience_path() -> None:
    config = tiny_llama_config(
        max_position_embeddings=64,
        rope_scaling={"rope_type": "dynamic", "factor": 2.0},
    )
    rotary = LlamaRotaryEmbedding(config)
    keys = torch.randn(1, 4, 3, 8)
    with pytest.raises(UnsupportedRotaryError, match="rope_type='default'"):
        native_rotary_cos_sin(rotary, keys, [0, 1, 2])
