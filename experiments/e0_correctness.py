#!/usr/bin/env python3
"""E0 correctness checks on the pinned Qwen2.5-1.5B model.

This experiment establishes that the real-model harness preserves the ordinary
Hugging Face semantics before any approximate KV transplant is evaluated.  It
checks three independent invariants:

1. one chunked teacher-forced span and token-at-a-time teacher forcing produce
   the same newly appended cache and logits under an identical causal prefix;
2. a constant shift of every RoPE ``position_id`` changes cached keys only by
   the model-native position remapping (and leaves values/logits invariant up to
   BF16 numerical error); and
3. exporting and reconstructing a real ``DynamicCache`` preserves the next-token
   computation while retaining independent tensor ownership.

The script intentionally uses eager attention and explicit masks/positions.  It
does not benchmark performance and does not implement Direct KV Transplant.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import Tensor
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from direct_kv.hf_qwen import (  # noqa: E402
    cache_sequence_length,
    clone_dynamic_cache,
    dynamic_cache_from_tensors,
    dynamic_cache_to_tensors,
)
from direct_kv.hf_rope import remap_rope_post_rope_keys  # noqa: E402


PREFIX_TEXT = (
    "A careful engineer checks the locked language model before the controlled"
    " cache experiment."
)
SPAN_TEXT = (
    " The copied span is replayed under exactly the same causal prefix and mask."
)
POSITION_SHIFT = 37
GROSS_RELATIVE_ERROR_LIMIT = 0.05
BF16_RELATIVE_FLOOR = 2.0 * torch.finfo(torch.bfloat16).eps


def tensor_metrics(actual: Tensor, expected: Tensor) -> dict[str, Any]:
    """Return scale-aware error metrics without retaining GPU tensors."""

    if actual.shape != expected.shape:
        raise AssertionError(
            f"tensor shape mismatch: actual={tuple(actual.shape)}, "
            f"expected={tuple(expected.shape)}"
        )
    actual_float = actual.detach().float()
    expected_float = expected.detach().float()
    difference = actual_float - expected_float
    expected_norm = torch.linalg.vector_norm(expected_float)
    denominator = max(float(expected_norm.item()), torch.finfo(torch.float32).tiny)
    return {
        "shape": list(actual.shape),
        "dtype": str(actual.dtype),
        "max_abs": float(difference.abs().max().item()),
        "mean_abs": float(difference.abs().mean().item()),
        "relative_l2": float(torch.linalg.vector_norm(difference).item() / denominator),
        "actual_finite": bool(torch.isfinite(actual_float).all().item()),
        "expected_finite": bool(torch.isfinite(expected_float).all().item()),
    }


def top1_metrics(actual: Tensor, expected: Tensor) -> dict[str, Any]:
    """Compare argmax tokens at every aligned logit position."""

    actual_top1 = actual.detach().float().argmax(dim=-1)
    expected_top1 = expected.detach().float().argmax(dim=-1)
    agreement = actual_top1.eq(expected_top1)
    return {
        "positions": int(agreement.numel()),
        "agreements": int(agreement.sum().item()),
        "agreement_rate": float(agreement.float().mean().item()),
        "actual": actual_top1.cpu().reshape(-1).tolist(),
        "expected": expected_top1.cpu().reshape(-1).tolist(),
    }


def top1_mismatch_diagnostics(
    actual: Tensor,
    expected: Tensor,
    *,
    decode_token: Callable[[int], str] | None = None,
) -> list[dict[str, Any]]:
    """Explain argmax flips using the observed per-position logit perturbation.

    For an expected winner ``e`` and an actual winner ``a``, a flip is directly
    explained by the measured numerical perturbation only if the expected gap
    ``E[e]-E[a]`` is no larger than the sum of the absolute perturbations on
    those two coordinates.  We additionally report a conservative local
    ``2*max_abs`` bound and the full-vector relative error at that position.
    """

    if actual.shape != expected.shape or actual.ndim != 3:
        raise ValueError("top1 diagnostics require equal [batch, sequence, vocab] logits")
    actual_float = actual.detach().float()
    expected_float = expected.detach().float()
    actual_top1 = actual_float.argmax(dim=-1)
    expected_top1 = expected_float.argmax(dim=-1)
    mismatch_indices = torch.nonzero(actual_top1.ne(expected_top1), as_tuple=False)
    output = []
    for batch_index_tensor, sequence_index_tensor in mismatch_indices:
        batch_index = int(batch_index_tensor.item())
        sequence_index = int(sequence_index_tensor.item())
        actual_vector = actual_float[batch_index, sequence_index]
        expected_vector = expected_float[batch_index, sequence_index]
        actual_id = int(actual_top1[batch_index, sequence_index].item())
        expected_id = int(expected_top1[batch_index, sequence_index].item())
        difference = actual_vector - expected_vector
        local_max_abs = float(difference.abs().max().item())
        expected_gap = float(
            (expected_vector[expected_id] - expected_vector[actual_id]).item()
        )
        actual_gap = float(
            (actual_vector[actual_id] - actual_vector[expected_id]).item()
        )
        expected_winner_perturbation = float(difference[expected_id].item())
        actual_winner_perturbation = float(difference[actual_id].item())
        pairwise_absolute_perturbation = (
            abs(expected_winner_perturbation) + abs(actual_winner_perturbation)
        )
        denominator = max(
            float(torch.linalg.vector_norm(expected_vector).item()),
            torch.finfo(torch.float32).tiny,
        )
        diagnostic = {
            "batch_index": batch_index,
            "sequence_index": sequence_index,
            "actual_token_id": actual_id,
            "expected_token_id": expected_id,
            "actual_token": decode_token(actual_id) if decode_token else None,
            "expected_token": decode_token(expected_id) if decode_token else None,
            "expected_gap_to_actual_winner": expected_gap,
            "actual_gap_to_expected_winner": actual_gap,
            "expected_winner_logit_perturbation": expected_winner_perturbation,
            "actual_winner_logit_perturbation": actual_winner_perturbation,
            "pairwise_absolute_perturbation": pairwise_absolute_perturbation,
            "position_max_abs": local_max_abs,
            "position_relative_l2": float(
                torch.linalg.vector_norm(difference).item() / denominator
            ),
            "flip_explained_by_observed_pairwise_perturbation": bool(
                expected_gap
                <= pairwise_absolute_perturbation
                + 8.0 * torch.finfo(torch.float32).eps
            ),
            "expected_gap_within_two_max_abs_bound": bool(
                expected_gap
                <= 2.0 * local_max_abs + 8.0 * torch.finfo(torch.float32).eps
            ),
        }
        output.append(diagnostic)
    return output


def numeric_argmax_flip_is_explained(
    diagnostic: dict[str, Any], *, relative_l2_tolerance: float
) -> bool:
    """Accept only an observed, quantitatively bounded numerical near-tie.

    This is not a generic escape hatch for a top-1 mismatch.  The gold margin
    must be non-negative and no larger than both (a) the measured perturbation
    on the two competing logits and (b) a conservative two-max-absolute-error
    bound.  The complete logit vector must independently remain within the
    frozen E0 relative-L2 tolerance.
    """

    names = (
        "expected_gap_to_actual_winner",
        "actual_gap_to_expected_winner",
        "pairwise_absolute_perturbation",
        "position_max_abs",
        "position_relative_l2",
    )
    try:
        values = {name: float(diagnostic[name]) for name in names}
    except (KeyError, TypeError, ValueError):
        return False
    if not all(math.isfinite(value) for value in values.values()):
        return False
    if not math.isfinite(relative_l2_tolerance) or relative_l2_tolerance < 0:
        return False
    slack = 8.0 * torch.finfo(torch.float32).eps
    expected_gap = values["expected_gap_to_actual_winner"]
    actual_gap = values["actual_gap_to_expected_winner"]
    return bool(
        expected_gap >= -slack
        and actual_gap >= -slack
        and expected_gap
        <= values["pairwise_absolute_perturbation"] + slack
        and expected_gap <= 2.0 * values["position_max_abs"] + slack
        and values["position_relative_l2"] <= relative_l2_tolerance
    )


def layer_cache_metrics(
    actual: DynamicCache,
    expected: DynamicCache,
    *,
    start: int = 0,
) -> list[dict[str, Any]]:
    """Compare cache tensors at ``[start:]`` for every model layer."""

    actual_tensors = dynamic_cache_to_tensors(actual)
    expected_tensors = dynamic_cache_to_tensors(expected)
    if len(actual_tensors) != len(expected_tensors):
        raise AssertionError(
            f"cache layer mismatch: {len(actual_tensors)} != {len(expected_tensors)}"
        )
    output = []
    for layer_index, ((actual_key, actual_value), (expected_key, expected_value)) in enumerate(
        zip(actual_tensors, expected_tensors, strict=True)
    ):
        output.append(
            {
                "layer": layer_index,
                "key": tensor_metrics(
                    actual_key[..., start:, :], expected_key[..., start:, :]
                ),
                "value": tensor_metrics(
                    actual_value[..., start:, :], expected_value[..., start:, :]
                ),
            }
        )
    return output


def cache_metric_maxima(layer_metrics: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Summarize worst per-layer cache errors."""

    return {
        f"max_{kind}_{metric}": max(
            float(layer[kind][metric]) for layer in layer_metrics
        )
        for kind in ("key", "value")
        for metric in ("max_abs", "relative_l2")
    }


def cloned_cache_storage_is_independent(
    first: DynamicCache, second: DynamicCache
) -> bool:
    first_tensors = dynamic_cache_to_tensors(first)
    second_tensors = dynamic_cache_to_tensors(second)
    if len(first_tensors) != len(second_tensors):
        return False
    return all(
        left.data_ptr() != right.data_ptr()
        for left_pair, right_pair in zip(first_tensors, second_tensors, strict=True)
        for left, right in zip(left_pair, right_pair, strict=True)
    )


def run_prefill(
    model: Any,
    input_ids: Tensor,
    *,
    position_ids: Tensor,
    cache_position: Tensor,
) -> Any:
    attention_mask = torch.ones_like(input_ids, dtype=torch.long)
    return model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache_position=cache_position,
        use_cache=True,
    )


def run_chunk(
    model: Any,
    span_ids: Tensor,
    prefix_cache: DynamicCache,
    *,
    prefix_length: int,
) -> Any:
    span_length = span_ids.shape[1]
    device = span_ids.device
    positions = torch.arange(
        prefix_length, prefix_length + span_length, device=device, dtype=torch.long
    )
    attention_mask = torch.ones(
        (span_ids.shape[0], prefix_length + span_length),
        device=device,
        dtype=torch.long,
    )
    return model(
        input_ids=span_ids,
        attention_mask=attention_mask,
        position_ids=positions.unsqueeze(0),
        cache_position=positions,
        past_key_values=prefix_cache,
        use_cache=True,
    )


def run_serial(
    model: Any,
    span_ids: Tensor,
    prefix_cache: DynamicCache,
    *,
    prefix_length: int,
) -> tuple[Tensor, DynamicCache]:
    logits = []
    cache = prefix_cache
    for offset in range(span_ids.shape[1]):
        absolute_position = prefix_length + offset
        position = torch.tensor(
            [absolute_position], device=span_ids.device, dtype=torch.long
        )
        attention_mask = torch.ones(
            (span_ids.shape[0], absolute_position + 1),
            device=span_ids.device,
            dtype=torch.long,
        )
        output = model(
            input_ids=span_ids[:, offset : offset + 1],
            attention_mask=attention_mask,
            position_ids=position.unsqueeze(0),
            cache_position=position,
            past_key_values=cache,
            use_cache=True,
        )
        logits.append(output.logits)
        cache = output.past_key_values
    return torch.cat(logits, dim=1), cache


def make_cache_comparison(
    actual: DynamicCache,
    expected: DynamicCache,
    *,
    start: int,
) -> dict[str, Any]:
    layers = layer_cache_metrics(actual, expected, start=start)
    return {"layers": layers, "maxima": cache_metric_maxima(layers)}


def finite_metrics(metrics: dict[str, Any]) -> bool:
    return bool(metrics["actual_finite"] and metrics["expected_finite"]) and all(
        math.isfinite(float(metrics[name]))
        for name in ("max_abs", "mean_abs", "relative_l2")
    )


def assert_metric_is_finite(metrics: dict[str, Any], name: str) -> None:
    if not finite_metrics(metrics):
        raise AssertionError(f"non-finite values in {name}: {metrics}")


def all_cache_metrics(
    cache_comparison: dict[str, Any]
) -> list[tuple[str, dict[str, Any]]]:
    return [
        (f"layer_{layer['layer']}_{kind}", layer[kind])
        for layer in cache_comparison["layers"]
        for kind in ("key", "value")
    ]


def calibrated_relative_tolerance(gold_relative_error: float) -> float:
    """Calibrate from two valid BF16 execution schedules, with a hard gross cap."""

    return min(
        GROSS_RELATIVE_ERROR_LIMIT,
        max(BF16_RELATIVE_FLOOR, 4.0 * gold_relative_error),
    )


def record_check(
    checks: list[dict[str, Any]], name: str, passed: bool, evidence: Any
) -> None:
    checks.append({"name": name, "passed": bool(passed), "evidence": evidence})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/models/qwen2.5-1.5b-base.yaml"),
    )
    parser.add_argument(
        "--model-root",
        type=Path,
        default=Path("artifacts/models/qwen2.5-1.5b-base"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/raw/remote/e0/e0_correctness.json"),
    )
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_path = args.model_root / str(config["model_revision"])
    device = torch.device(str(config["runtime_device_with_cuda_visible_devices"]))
    if device.type != "cuda":
        raise RuntimeError("E0 must run on the guarded CUDA device")

    torch.manual_seed(20260720)
    torch.cuda.set_device(device)
    torch.cuda.manual_seed_all(20260720)
    torch.use_deterministic_algorithms(False)

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=bool(config["trust_remote_code"]),
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=bool(config["trust_remote_code"]),
        dtype=torch.bfloat16,
        attn_implementation=str(config["attention_implementation"]),
    ).to(device)
    model.eval()
    if model.config._attn_implementation != "eager":
        raise AssertionError(
            f"expected eager attention, got {model.config._attn_implementation!r}"
        )
    if next(model.parameters()).dtype != torch.bfloat16:
        raise AssertionError("the pinned E0 model was not loaded in BF16")

    prefix_ids = tokenizer(
        PREFIX_TEXT, return_tensors="pt", add_special_tokens=False
    ).input_ids.to(device)
    span_ids = tokenizer(
        SPAN_TEXT, return_tensors="pt", add_special_tokens=False
    ).input_ids.to(device)
    prefix_length = int(prefix_ids.shape[1])
    span_length = int(span_ids.shape[1])
    if prefix_length < 4 or span_length < 4:
        raise AssertionError("E0 texts unexpectedly tokenized into too few tokens")

    checks: list[dict[str, Any]] = []
    with torch.inference_mode():
        prefix_positions = torch.arange(prefix_length, device=device, dtype=torch.long)
        prefix_output = run_prefill(
            model,
            prefix_ids,
            position_ids=prefix_positions.unsqueeze(0),
            cache_position=prefix_positions,
        )
        prefix_cache = prefix_output.past_key_values
        if cache_sequence_length(prefix_cache) != prefix_length:
            raise AssertionError("prefix cache length mismatch")

        # Independent caches are essential because every model call mutates its
        # DynamicCache argument in place.
        chunk_output = run_chunk(
            model,
            span_ids,
            clone_dynamic_cache(prefix_cache),
            prefix_length=prefix_length,
        )
        serial_logits, serial_cache = run_serial(
            model,
            span_ids,
            clone_dynamic_cache(prefix_cache),
            prefix_length=prefix_length,
        )
        # Deterministic repeats quantify the scheduler's repeatability separately
        # from the valid chunk-vs-serial BF16 schedule difference.
        chunk_repeat = run_chunk(
            model,
            span_ids,
            clone_dynamic_cache(prefix_cache),
            prefix_length=prefix_length,
        )
        serial_repeat_logits, serial_repeat_cache = run_serial(
            model,
            span_ids,
            clone_dynamic_cache(prefix_cache),
            prefix_length=prefix_length,
        )

        chunk_vs_serial_logits = tensor_metrics(chunk_output.logits, serial_logits)
        chunk_vs_serial_cache = make_cache_comparison(
            chunk_output.past_key_values, serial_cache, start=prefix_length
        )
        repeat_chunk_logits = tensor_metrics(chunk_output.logits, chunk_repeat.logits)
        repeat_chunk_cache = make_cache_comparison(
            chunk_output.past_key_values,
            chunk_repeat.past_key_values,
            start=prefix_length,
        )
        repeat_serial_logits = tensor_metrics(serial_logits, serial_repeat_logits)
        repeat_serial_cache = make_cache_comparison(
            serial_cache, serial_repeat_cache, start=prefix_length
        )

        gold_key_relative = float(
            chunk_vs_serial_cache["maxima"]["max_key_relative_l2"]
        )
        gold_value_relative = float(
            chunk_vs_serial_cache["maxima"]["max_value_relative_l2"]
        )
        gold_logits_relative = float(chunk_vs_serial_logits["relative_l2"])
        tolerances = {
            "calibration": (
                "four times the observed chunk-vs-serial BF16 gold discrepancy, "
                "with a two-epsilon BF16 floor and a 0.05 gross-error cap"
            ),
            "bf16_relative_floor": BF16_RELATIVE_FLOOR,
            "gross_relative_error_limit": GROSS_RELATIVE_ERROR_LIMIT,
            "key_relative_l2": calibrated_relative_tolerance(gold_key_relative),
            "value_relative_l2": calibrated_relative_tolerance(gold_value_relative),
            "logits_relative_l2": calibrated_relative_tolerance(gold_logits_relative),
        }

        # Constant-coordinate-shift control.  ``cache_position`` remains the
        # physical slot 0..T-1; only every RoPE coordinate is shifted.
        full_ids = torch.cat((prefix_ids, span_ids), dim=1)
        full_length = int(full_ids.shape[1])
        base_positions = torch.arange(full_length, device=device, dtype=torch.long)
        shifted_positions = base_positions + POSITION_SHIFT
        base_output = run_prefill(
            model,
            full_ids,
            position_ids=base_positions.unsqueeze(0),
            cache_position=base_positions,
        )
        shifted_output = run_prefill(
            model,
            full_ids,
            position_ids=shifted_positions.unsqueeze(0),
            cache_position=base_positions,
        )
        mapped_layers = []
        for layer_index, (base_layer, shifted_layer) in enumerate(
            zip(
                base_output.past_key_values.layers,
                shifted_output.past_key_values.layers,
                strict=True,
            )
        ):
            mapped_key = remap_rope_post_rope_keys(
                model,
                base_layer.keys,
                source_positions=base_positions,
                target_positions=shifted_positions,
            )
            mapped_layers.append(
                {
                    "layer": layer_index,
                    "remapped_key": tensor_metrics(mapped_key, shifted_layer.keys),
                    "value": tensor_metrics(base_layer.values, shifted_layer.values),
                }
            )
        coordinate_shift = {
            "delta": POSITION_SHIFT,
            "tokens_identical": True,
            "attention_mask_identical": True,
            "cache_positions_identical": True,
            "layers": mapped_layers,
            "maxima": {
                "max_remapped_key_max_abs": max(
                    layer["remapped_key"]["max_abs"] for layer in mapped_layers
                ),
                "max_remapped_key_relative_l2": max(
                    layer["remapped_key"]["relative_l2"] for layer in mapped_layers
                ),
                "max_value_max_abs": max(
                    layer["value"]["max_abs"] for layer in mapped_layers
                ),
                "max_value_relative_l2": max(
                    layer["value"]["relative_l2"] for layer in mapped_layers
                ),
            },
            "all_logits": tensor_metrics(shifted_output.logits, base_output.logits),
            "all_logits_top1": top1_metrics(shifted_output.logits, base_output.logits),
            "top1_mismatch_diagnostics": top1_mismatch_diagnostics(
                shifted_output.logits,
                base_output.logits,
                decode_token=lambda token_id: tokenizer.decode([token_id]),
            ),
            "final_logits": tensor_metrics(
                shifted_output.logits[:, -1], base_output.logits[:, -1]
            ),
            "final_logits_top1": top1_metrics(
                shifted_output.logits[:, -1], base_output.logits[:, -1]
            ),
        }

        # Real-model DynamicCache tensor roundtrip and next-token continuation.
        exported_prefix = dynamic_cache_to_tensors(prefix_cache)
        roundtripped_prefix = dynamic_cache_from_tensors(exported_prefix)
        roundtrip_prefix_comparison = make_cache_comparison(
            roundtripped_prefix, prefix_cache, start=0
        )
        independent_storage = cloned_cache_storage_is_independent(
            roundtripped_prefix, prefix_cache
        )
        next_id = span_ids[:, :1]
        next_position = torch.tensor([prefix_length], device=device, dtype=torch.long)
        next_attention_mask = torch.ones(
            (1, prefix_length + 1), device=device, dtype=torch.long
        )
        original_next = model(
            input_ids=next_id,
            attention_mask=next_attention_mask,
            position_ids=next_position.unsqueeze(0),
            cache_position=next_position,
            past_key_values=clone_dynamic_cache(prefix_cache),
            use_cache=True,
        )
        roundtrip_next = model(
            input_ids=next_id,
            attention_mask=next_attention_mask,
            position_ids=next_position.unsqueeze(0),
            cache_position=next_position,
            past_key_values=clone_dynamic_cache(roundtripped_prefix),
            use_cache=True,
        )
        roundtrip_next_cache = make_cache_comparison(
            roundtrip_next.past_key_values,
            original_next.past_key_values,
            start=prefix_length,
        )
        roundtrip = {
            "independent_storage": independent_storage,
            "prefix_cache": roundtrip_prefix_comparison,
            "next_logits": tensor_metrics(roundtrip_next.logits, original_next.logits),
            "next_logits_top1": top1_metrics(
                roundtrip_next.logits, original_next.logits
            ),
            "new_cache": roundtrip_next_cache,
        }

    torch.cuda.synchronize(device)

    # Validation decisions are deliberately explicit in the raw artifact.
    for name, metrics in (
        ("chunk_vs_serial_logits_finite", chunk_vs_serial_logits),
        ("coordinate_shift_logits_finite", coordinate_shift["all_logits"]),
        ("roundtrip_logits_finite", roundtrip["next_logits"]),
    ):
        assert_metric_is_finite(metrics, name)
        record_check(checks, name, True, metrics)
    for comparison_name, comparison in (
        ("chunk_vs_serial_cache", chunk_vs_serial_cache),
        ("repeat_chunk_cache", repeat_chunk_cache),
        ("repeat_serial_cache", repeat_serial_cache),
        ("roundtrip_prefix_cache", roundtrip_prefix_comparison),
        ("roundtrip_new_cache", roundtrip_next_cache),
    ):
        for metric_name, metric in all_cache_metrics(comparison):
            assert_metric_is_finite(metric, f"{comparison_name}_{metric_name}")

    chunk_top1 = top1_metrics(chunk_output.logits, serial_logits)
    chunk_final_top1 = top1_metrics(
        chunk_output.logits[:, -1], serial_logits[:, -1]
    )
    record_check(
        checks,
        "chunk_vs_serial_all_span_top1",
        chunk_top1["agreement_rate"] == 1.0,
        chunk_top1,
    )
    record_check(
        checks,
        "chunk_vs_serial_final_top1",
        chunk_final_top1["agreement_rate"] == 1.0,
        chunk_final_top1,
    )
    record_check(
        checks,
        "chunk_vs_serial_cache_not_gross",
        gold_key_relative <= GROSS_RELATIVE_ERROR_LIMIT
        and gold_value_relative <= GROSS_RELATIVE_ERROR_LIMIT,
        chunk_vs_serial_cache["maxima"],
    )
    record_check(
        checks,
        "chunk_vs_serial_logits_not_gross",
        gold_logits_relative <= GROSS_RELATIVE_ERROR_LIMIT,
        chunk_vs_serial_logits,
    )
    record_check(
        checks,
        "coordinate_shift_remapped_keys_within_calibrated_tolerance",
        coordinate_shift["maxima"]["max_remapped_key_relative_l2"]
        <= tolerances["key_relative_l2"],
        {
            "observed": coordinate_shift["maxima"]["max_remapped_key_relative_l2"],
            "tolerance": tolerances["key_relative_l2"],
        },
    )
    record_check(
        checks,
        "coordinate_shift_values_within_calibrated_tolerance",
        coordinate_shift["maxima"]["max_value_relative_l2"]
        <= tolerances["value_relative_l2"],
        {
            "observed": coordinate_shift["maxima"]["max_value_relative_l2"],
            "tolerance": tolerances["value_relative_l2"],
        },
    )
    record_check(
        checks,
        "coordinate_shift_logits_within_calibrated_tolerance",
        coordinate_shift["all_logits"]["relative_l2"]
        <= tolerances["logits_relative_l2"],
        {
            "observed": coordinate_shift["all_logits"]["relative_l2"],
            "tolerance": tolerances["logits_relative_l2"],
        },
    )
    record_check(
        checks,
        "coordinate_shift_top1_agrees_or_numeric_near_ties_explained",
        all(
            numeric_argmax_flip_is_explained(
                diagnostic,
                relative_l2_tolerance=tolerances["logits_relative_l2"],
            )
            for diagnostic in coordinate_shift["top1_mismatch_diagnostics"]
        ),
        {
            "top1": coordinate_shift["all_logits_top1"],
            "mismatches": coordinate_shift["top1_mismatch_diagnostics"],
            "relative_l2_tolerance": tolerances["logits_relative_l2"],
        },
    )
    final_coordinate_diagnostics = [
        diagnostic
        for diagnostic in coordinate_shift["top1_mismatch_diagnostics"]
        if diagnostic["sequence_index"] == full_length - 1
    ]
    final_top1_exact = (
        coordinate_shift["final_logits_top1"]["agreement_rate"] == 1.0
    )
    final_top1_numeric_tie_explained = bool(final_coordinate_diagnostics) and all(
        numeric_argmax_flip_is_explained(
            diagnostic,
            relative_l2_tolerance=tolerances["logits_relative_l2"],
        )
        for diagnostic in final_coordinate_diagnostics
    )
    record_check(
        checks,
        "coordinate_shift_final_logits_top1_or_numeric_near_tie_explained",
        final_top1_exact or final_top1_numeric_tie_explained,
        {
            "top1": coordinate_shift["final_logits_top1"],
            "mismatches": final_coordinate_diagnostics,
            "explained_near_tie": final_top1_numeric_tie_explained,
            "relative_l2_tolerance": tolerances["logits_relative_l2"],
            "policy": (
                "exact argmax agreement, or an argmax flip whose gold gap is no "
                "larger than the observed pairwise BF16 perturbation and whose "
                "full-vector error remains inside the calibrated E0 tolerance"
            ),
            "decision_formula": (
                "gold_margin>=0 AND candidate_margin>=0 AND "
                "gold_margin<=abs(delta_gold)+abs(delta_candidate) AND "
                "gold_margin<=2*position_max_abs AND "
                "position_relative_l2<=frozen_tolerance"
            ),
        },
    )
    record_check(
        checks,
        "roundtrip_independent_storage",
        independent_storage,
        {"independent_storage": independent_storage},
    )
    roundtrip_prefix_exact = all(
        metric["max_abs"] == 0.0
        for _, metric in all_cache_metrics(roundtrip_prefix_comparison)
    )
    roundtrip_new_exact = all(
        metric["max_abs"] == 0.0
        for _, metric in all_cache_metrics(roundtrip_next_cache)
    )
    record_check(
        checks,
        "roundtrip_prefix_cache_exact",
        roundtrip_prefix_exact,
        roundtrip_prefix_comparison["maxima"],
    )
    record_check(
        checks,
        "roundtrip_next_computation_exact",
        roundtrip["next_logits"]["max_abs"] == 0.0
        and roundtrip_new_exact
        and roundtrip["next_logits_top1"]["agreement_rate"] == 1.0,
        {
            "logits": roundtrip["next_logits"],
            "cache": roundtrip_next_cache["maxima"],
            "top1": roundtrip["next_logits_top1"],
        },
    )
    repeat_exact = (
        repeat_chunk_logits["max_abs"] == 0.0
        and repeat_serial_logits["max_abs"] == 0.0
        and all(
            metric["max_abs"] == 0.0
            for comparison in (repeat_chunk_cache, repeat_serial_cache)
            for _, metric in all_cache_metrics(comparison)
        )
    )
    record_check(
        checks,
        "same_schedule_repeats_exact",
        repeat_exact,
        {
            "chunk_logits": repeat_chunk_logits,
            "serial_logits": repeat_serial_logits,
            "chunk_cache": repeat_chunk_cache["maxima"],
            "serial_cache": repeat_serial_cache["maxima"],
        },
    )

    status = "pass" if all(check["passed"] for check in checks) else "fail"
    payload = {
        "experiment": "E0_correctness",
        "status": status,
        "model": {
            "id": config["model_id"],
            "revision": config["model_revision"],
            "local_path": str(model_path.resolve()),
            "class": type(model).__name__,
            "dtype": str(next(model.parameters()).dtype),
            "attention_implementation": model.config._attn_implementation,
            "num_hidden_layers": int(model.config.num_hidden_layers),
            "num_key_value_heads": int(model.config.num_key_value_heads),
            "head_dim": int(
                getattr(
                    model.config,
                    "head_dim",
                    model.config.hidden_size // model.config.num_attention_heads,
                )
            ),
        },
        "runtime": {
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "device": str(device),
            "visible_gpu_name": torch.cuda.get_device_name(device),
            "seed": 20260720,
        },
        "inputs": {
            "prefix_text": PREFIX_TEXT,
            "span_text": SPAN_TEXT,
            "prefix_token_ids": prefix_ids.cpu().reshape(-1).tolist(),
            "span_token_ids": span_ids.cpu().reshape(-1).tolist(),
            "prefix_length": prefix_length,
            "span_length": span_length,
        },
        "tolerances": tolerances,
        "chunk_vs_serial": {
            "semantics": (
                "both paths teacher-force the same span under independently cloned "
                "copies of the exact same prefix cache"
            ),
            "all_span_logits": chunk_vs_serial_logits,
            "all_span_logits_top1": chunk_top1,
            "final_logits": tensor_metrics(
                chunk_output.logits[:, -1], serial_logits[:, -1]
            ),
            "final_logits_top1": chunk_final_top1,
            "new_cache": chunk_vs_serial_cache,
        },
        "same_schedule_repeatability": {
            "chunk_logits": repeat_chunk_logits,
            "chunk_new_cache": repeat_chunk_cache,
            "serial_logits": repeat_serial_logits,
            "serial_new_cache": repeat_serial_cache,
        },
        "constant_coordinate_shift": coordinate_shift,
        "dynamic_cache_roundtrip": roundtrip,
        "checks": checks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "status": status,
                "failed_checks": [
                    check["name"] for check in checks if not check["passed"]
                ],
                "chunk_vs_serial_logits_relative_l2": gold_logits_relative,
                "chunk_vs_serial_key_relative_l2": gold_key_relative,
                "chunk_vs_serial_value_relative_l2": gold_value_relative,
            },
            sort_keys=True,
        )
    )
    if status != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
