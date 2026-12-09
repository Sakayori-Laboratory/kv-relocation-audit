#!/usr/bin/env python3
"""Numerically falsify position-only reuse of arbitrary non-prefix KV.

This is deliberately an attention-only, two-layer decoder with causal masking,
RMS normalization, residual connections, and RoPE.  A universal claim about
decoder-only Transformers is disproved by one member of that model class.

The token sequence is A X B X Y.  The X at source position 1 is transplanted
to target position 3.  Layer-1 KV is position-remappable because its input is
the same positionless token embedding.  Layer-2 KV is not: layer-1 attention
has already mixed different causal prefixes into the two X representations.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch


DTYPE = torch.float64
DIM = 4
SOURCE_POSITION = 1
TARGET_POSITION = 3
TOKEN_IDS = [0, 1, 2, 1, 3]
TOKEN_NAMES = ["A", "X", "B", "X", "Y"]


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    """Parameter-free RMS normalization."""

    return x / torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + 1e-12)


def rope(x: torch.Tensor, position: int | torch.Tensor) -> torch.Tensor:
    """Apply an invertible two-frequency RoPE rotation to the last axis."""

    positions = torch.as_tensor(position, dtype=x.dtype, device=x.device)
    frequencies = torch.tensor([1.0, 0.1], dtype=x.dtype, device=x.device)
    angles = positions[..., None] * frequencies
    pairs = x.reshape(*x.shape[:-1], 2, 2)
    even = pairs[..., 0]
    odd = pairs[..., 1]
    rotated = torch.stack(
        [
            even * torch.cos(angles) - odd * torch.sin(angles),
            even * torch.sin(angles) + odd * torch.cos(angles),
        ],
        dim=-1,
    )
    return rotated.reshape_as(x)


def relative_l2(actual: torch.Tensor, reference: torch.Tensor) -> float:
    denominator = torch.linalg.vector_norm(reference).clamp_min(1e-30)
    return float(torch.linalg.vector_norm(actual - reference) / denominator)


class TinyCausalTransformer:
    """A deterministic two-layer causal Transformer used only as a witness."""

    def __init__(self) -> None:
        self.embeddings = torch.tensor(
            [
                [1.0, 0.0, 0.5, -0.5],
                [0.25, 1.0, -0.25, 0.75],
                [-0.5, 0.5, 1.0, 0.25],
                [0.75, -0.25, 0.5, 1.0],
            ],
            dtype=DTYPE,
        )
        generator = torch.Generator().manual_seed(17)
        self.layers: list[tuple[torch.Tensor, ...]] = []
        for _ in range(2):
            weights = tuple(
                torch.randn((DIM, DIM), generator=generator, dtype=DTYPE)
                / math.sqrt(DIM)
                for _ in range(4)
            )
            self.layers.append(weights)
        self.unembedding = (
            torch.randn((len(self.embeddings), DIM), generator=generator, dtype=DTYPE)
            / math.sqrt(DIM)
        )

    def full_forward(
        self, token_ids: list[int]
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
        hidden = self.embeddings[torch.tensor(token_ids)]
        positions = torch.arange(len(token_ids), dtype=DTYPE)
        causal_mask = torch.triu(
            torch.ones(len(token_ids), len(token_ids), dtype=torch.bool), diagonal=1
        )
        cache: list[tuple[torch.Tensor, torch.Tensor]] = []

        for w_q, w_k, w_v, w_o in self.layers:
            normalized = rms_norm(hidden)
            queries = rope(normalized @ w_q.T, positions)
            keys = rope(normalized @ w_k.T, positions)
            values = normalized @ w_v.T
            scores = queries @ keys.T / math.sqrt(DIM)
            scores = scores.masked_fill(causal_mask, float("-inf"))
            attention = torch.softmax(scores, dim=-1)
            hidden = hidden + (attention @ values) @ w_o.T
            cache.append((keys.clone(), values.clone()))

        return hidden, cache, hidden @ self.unembedding.T

    def continuation_step(
        self,
        token_id: int,
        position: int,
        gold_cache: list[tuple[torch.Tensor, torch.Tensor]],
        replacement: list[tuple[torch.Tensor, torch.Tensor]] | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Teacher-force one continuation token using gold or transplanted past KV."""

        hidden = self.embeddings[token_id].clone()
        for layer_index, (w_q, w_k, w_v, w_o) in enumerate(self.layers):
            normalized = rms_norm(hidden)
            query = rope(normalized @ w_q.T, position)
            current_key = rope(normalized @ w_k.T, position)
            current_value = normalized @ w_v.T

            past_keys = gold_cache[layer_index][0][:position].clone()
            past_values = gold_cache[layer_index][1][:position].clone()
            if replacement is not None:
                past_keys[TARGET_POSITION] = replacement[layer_index][0]
                past_values[TARGET_POSITION] = replacement[layer_index][1]

            all_keys = torch.cat([past_keys, current_key[None]], dim=0)
            all_values = torch.cat([past_values, current_value[None]], dim=0)
            attention = torch.softmax(query @ all_keys.T / math.sqrt(DIM), dim=-1)
            hidden = hidden + (attention @ all_values) @ w_o.T

        return hidden, hidden @ self.unembedding.T


def run_counterexample() -> dict[str, Any]:
    torch.set_default_dtype(DTYPE)
    model = TinyCausalTransformer()
    hidden, cache, logits = model.full_forward(TOKEN_IDS)

    mapped_source_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
    layer_errors: list[dict[str, float | int]] = []
    for layer_index, (keys, values) in enumerate(cache, start=1):
        # R(p) R(a)^-1 K[a], implemented as inverse source rotation followed
        # by the target rotation.  Values receive no positional transform.
        mapped_key = rope(rope(keys[SOURCE_POSITION], -SOURCE_POSITION), TARGET_POSITION)
        mapped_value = values[SOURCE_POSITION].clone()
        mapped_source_cache.append((mapped_key, mapped_value))
        layer_errors.append(
            {
                "layer": layer_index,
                "mapped_key_relative_l2": relative_l2(
                    mapped_key, keys[TARGET_POSITION]
                ),
                "unmodified_value_relative_l2": relative_l2(
                    mapped_value, values[TARGET_POSITION]
                ),
            }
        )

    continuation_position = 4
    continuation_token_id = TOKEN_IDS[continuation_position]
    _, gold_incremental_logits = model.continuation_step(
        continuation_token_id, continuation_position, cache, replacement=None
    )
    _, transplant_incremental_logits = model.continuation_step(
        continuation_token_id,
        continuation_position,
        cache,
        replacement=mapped_source_cache,
    )

    gold_forward_check = float(
        torch.max(torch.abs(gold_incremental_logits - logits[continuation_position]))
    )
    immediate_source_reuse_delta = logits[SOURCE_POSITION] - logits[TARGET_POSITION]
    continuation_delta = transplant_incremental_logits - gold_incremental_logits

    result: dict[str, Any] = {
        "claim_tested": (
            "For an arbitrary repeated token under a different causal prefix, "
            "RoPE position correction alone makes source KV equal to target KV."
        ),
        "model": {
            "class": "two-layer attention-only causal Transformer",
            "dimension": DIM,
            "normalization": "RMSNorm",
            "position_encoding": "RoPE with frequencies [1.0, 0.1]",
            "weight_seed": 17,
            "dtype": "float64",
        },
        "sequence": TOKEN_NAMES,
        "source": {
            "position": SOURCE_POSITION,
            "token": TOKEN_NAMES[SOURCE_POSITION],
            "causal_prefix": TOKEN_NAMES[:SOURCE_POSITION],
        },
        "target": {
            "position": TARGET_POSITION,
            "token": TOKEN_NAMES[TARGET_POSITION],
            "causal_prefix": TOKEN_NAMES[:TARGET_POSITION],
        },
        "mapping": "K_mapped = R(target) R(source)^-1 K_source; V_mapped = V_source",
        "per_layer_errors": layer_errors,
        "immediate_next_logits_if_source_hidden_is_reused": {
            "relative_l2": relative_l2(logits[SOURCE_POSITION], logits[TARGET_POSITION]),
            "max_abs": float(torch.max(torch.abs(immediate_source_reuse_delta))),
        },
        "teacher_forced_continuation_after_transplant": {
            "token": TOKEN_NAMES[continuation_position],
            "position": continuation_position,
            "logits_relative_l2": relative_l2(
                transplant_incremental_logits, gold_incremental_logits
            ),
            "logits_max_abs": float(torch.max(torch.abs(continuation_delta))),
        },
        "gold_full_vs_incremental_max_abs": gold_forward_check,
        "verdict": "COUNTEREXAMPLE_FOUND",
    }

    # These checks make accidental changes fail loudly.
    assert gold_forward_check < 1e-12
    assert layer_errors[0]["mapped_key_relative_l2"] < 1e-12
    assert layer_errors[0]["unmodified_value_relative_l2"] < 1e-12
    assert layer_errors[1]["mapped_key_relative_l2"] > 1e-2
    assert layer_errors[1]["unmodified_value_relative_l2"] > 1e-2
    assert result["teacher_forced_continuation_after_transplant"]["logits_max_abs"] > 1e-4
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run_counterexample()
    rendered = json.dumps(result, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
