#!/usr/bin/env python3
"""Minimal E2 quality pilot for position-mapped Direct KV Transplant.

The pilot is intentionally frozen to four oracle-address cases: seed 11,
coordinate-shift and within-request controls, and span lengths 4 and 32.  The
primary gold path is one target-prefix parallel-forward (PF) over the copied
span.  TX-B1 maps the first L-1 cached source tokens and forwards the final
copied token once, which is the minimum ordinary-model call that supplies the
post-span logits needed to continue decoding.

This is quality instrumentation, not a latency benchmark.  It never interprets
the copied tokens as distribution-preserving speculative decoding.
"""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import transformers
import yaml
from torch import Tensor
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from direct_kv.cases import PrefixRelation, TokenCase, iter_token_cases  # noqa: E402
from direct_kv.hf_qwen import (  # noqa: E402
    cache_sequence_length,
    clone_dynamic_cache,
    dynamic_cache_to_tensors,
    transplant_qwen2_cache_segment,
)
from direct_kv.metrics import (  # noqa: E402
    distribution_metrics_from_logits,
    top_k_agreement,
)


PILOT_SEED = 11
PILOT_LENGTHS = (4, 32)
PILOT_RELATIONS = (
    PrefixRelation.COORDINATE_SHIFT,
    PrefixRelation.WITHIN_REQUEST,
)
GREEDY_HORIZON = 4
SCHEMA_VERSION = "e2-quality-pilot-v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_error(actual: Tensor, expected: Tensor) -> dict[str, Any]:
    """Scale-aware L2 and cosine error with expected as the denominator."""

    if actual.shape != expected.shape:
        raise AssertionError(
            f"shape mismatch: actual={tuple(actual.shape)}, expected={tuple(expected.shape)}"
        )
    actual_float = actual.detach().float()
    expected_float = expected.detach().float()
    difference = actual_float - expected_float
    actual_flat = actual_float.reshape(-1)
    expected_flat = expected_float.reshape(-1)
    difference_norm = torch.linalg.vector_norm(difference)
    expected_norm = torch.linalg.vector_norm(expected_flat)
    actual_norm = torch.linalg.vector_norm(actual_flat)
    tiny = torch.finfo(torch.float32).tiny
    expected_norm_value = float(expected_norm.item())
    actual_norm_value = float(actual_norm.item())
    if expected_norm_value == 0.0:
        relative_l2 = 0.0 if float(difference_norm.item()) == 0.0 else float("inf")
    else:
        relative_l2 = float(difference_norm.item() / expected_norm_value)
    if expected_norm_value == 0.0 and actual_norm_value == 0.0:
        cosine_error = 0.0
    elif expected_norm_value == 0.0 or actual_norm_value == 0.0:
        cosine_error = 1.0
    else:
        cosine = float(
            torch.dot(actual_flat, expected_flat).item()
            / max(actual_norm_value * expected_norm_value, tiny)
        )
        cosine_error = float(1.0 - max(-1.0, min(1.0, cosine)))
    metrics = {
        "shape": list(actual.shape),
        "dtype": str(actual.dtype),
        "max_abs": float(difference.abs().max().item()),
        "mean_abs": float(difference.abs().mean().item()),
        "relative_l2": relative_l2,
        "cosine_error": cosine_error,
        "actual_finite": bool(torch.isfinite(actual_float).all().item()),
        "expected_finite": bool(torch.isfinite(expected_float).all().item()),
    }
    if not all(
        np.isfinite(float(metrics[name]))
        for name in ("max_abs", "mean_abs", "relative_l2", "cosine_error")
    ):
        raise AssertionError(f"non-finite tensor comparison: {metrics}")
    return metrics


def cache_region_metrics(
    actual: DynamicCache,
    expected: DynamicCache,
    *,
    actual_start: int,
    expected_start: int,
    length: int,
) -> dict[str, Any]:
    """Compare aligned cache regions separately at every model layer."""

    if length <= 0:
        raise ValueError("cache comparison length must be positive")
    actual_layers = dynamic_cache_to_tensors(actual)
    expected_layers = dynamic_cache_to_tensors(expected)
    if len(actual_layers) != len(expected_layers):
        raise AssertionError("cache layer-count mismatch")
    layers = []
    for layer_index, ((actual_key, actual_value), (gold_key, gold_value)) in enumerate(
        zip(actual_layers, expected_layers, strict=True)
    ):
        actual_slice = slice(actual_start, actual_start + length)
        gold_slice = slice(expected_start, expected_start + length)
        layers.append(
            {
                "layer": layer_index,
                "key": tensor_error(
                    actual_key[..., actual_slice, :], gold_key[..., gold_slice, :]
                ),
                "value": tensor_error(
                    actual_value[..., actual_slice, :], gold_value[..., gold_slice, :]
                ),
            }
        )
    maxima = {
        f"max_{kind}_{metric}": max(float(layer[kind][metric]) for layer in layers)
        for kind in ("key", "value")
        for metric in ("max_abs", "relative_l2", "cosine_error")
    }
    return {"layers": layers, "maxima": maxima}


def _as_numpy_logits(logits: Tensor) -> np.ndarray:
    values = logits.detach().float().cpu().reshape(-1).numpy().astype(np.float64)
    if values.size == 0 or not np.isfinite(values).all():
        raise AssertionError("logits must be a non-empty finite vector")
    return values


def logits_metrics(candidate: Tensor, gold: Tensor) -> dict[str, Any]:
    """Compare one next-token distribution, with PF logits as gold."""

    candidate_array = _as_numpy_logits(candidate)
    gold_array = _as_numpy_logits(gold)
    if candidate_array.shape != gold_array.shape:
        raise AssertionError("logit vocabulary mismatch")
    candidate_top1 = int(np.argmax(candidate_array))
    gold_top1 = int(np.argmax(gold_array))
    top5_k = min(5, int(gold_array.size))
    return {
        **distribution_metrics_from_logits(gold_array, candidate_array),
        "top1_agreement": float(candidate_top1 == gold_top1),
        "top5_set_agreement": top_k_agreement(
            gold_array, candidate_array, k=top5_k
        ),
        "candidate_top1_token_id": candidate_top1,
        "gold_top1_token_id": gold_top1,
        "candidate_vs_gold_tensor": tensor_error(candidate, gold),
    }


def run_forward(
    model: Any,
    input_ids: Tensor,
    *,
    logical_positions: Tensor,
    cache: DynamicCache | None = None,
) -> Any:
    """Run one eager causal forward with logical and physical positions separated."""

    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("pilot supports one sequence per forward")
    if logical_positions.ndim != 1 or logical_positions.numel() != input_ids.shape[1]:
        raise ValueError("logical_positions must align with input_ids")
    past_length = 0 if cache is None else cache_sequence_length(cache)
    new_length = int(input_ids.shape[1])
    cache_position = torch.arange(
        past_length,
        past_length + new_length,
        device=input_ids.device,
        dtype=torch.long,
    )
    attention_mask = torch.ones(
        (1, past_length + new_length), device=input_ids.device, dtype=torch.long
    )
    output = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=logical_positions.unsqueeze(0),
        cache_position=cache_position,
        past_key_values=cache,
        use_cache=True,
    )
    if cache_sequence_length(output.past_key_values) != past_length + new_length:
        raise AssertionError("model returned a cache with the wrong sequence length")
    if not torch.isfinite(output.logits).all():
        raise AssertionError("model returned non-finite logits")
    return output


def execute_tx_b1(
    model: Any,
    case: TokenCase,
    *,
    device: torch.device,
    target_prefix_cache: DynamicCache,
    source_cache: DynamicCache,
) -> Any:
    """Map L-1 source tokens, then forward the copied boundary token once."""

    mapped_prefix_cache = transplant_qwen2_cache_segment(
        model,
        target_prefix_cache,
        source_cache,
        case.source_span_start,
        case.source_span_start + case.span_length - 1,
        source_positions=case.source_span_positions[:-1],
        target_positions=case.target_span_positions[:-1],
    )
    final_token = torch.tensor([[case.span_ids[-1]]], device=device, dtype=torch.long)
    final_position = torch.tensor(
        [case.target_span_positions[-1]], device=device, dtype=torch.long
    )
    return run_forward(
        model,
        final_token,
        logical_positions=final_position,
        cache=mapped_prefix_cache,
    )


def greedy_continuation(
    model: Any,
    initial_logits: Tensor,
    initial_cache: DynamicCache,
    *,
    target_position_offset: int,
    device: torch.device,
    horizon: int = GREEDY_HORIZON,
) -> list[int]:
    """Generate a fixed-horizon greedy continuation without EOS early stopping."""

    cache = clone_dynamic_cache(initial_cache)
    logits = initial_logits
    tokens: list[int] = []
    for step in range(horizon):
        token_id = int(logits.detach().float().argmax(dim=-1).item())
        tokens.append(token_id)
        if step + 1 == horizon:
            break
        physical_position = cache_sequence_length(cache)
        output = run_forward(
            model,
            torch.tensor([[token_id]], device=device, dtype=torch.long),
            logical_positions=torch.tensor(
                [target_position_offset + physical_position],
                device=device,
                dtype=torch.long,
            ),
            cache=cache,
        )
        cache = output.past_key_values
        logits = output.logits[:, -1, :]
    return tokens


def continuation_metrics(candidate: Sequence[int], gold: Sequence[int]) -> dict[str, Any]:
    if len(candidate) != GREEDY_HORIZON or len(gold) != GREEDY_HORIZON:
        raise AssertionError("greedy continuations must have the frozen horizon")
    agreements = [left == right for left, right in zip(candidate, gold, strict=True)]
    first_mismatch = next((index for index, match in enumerate(agreements) if not match), None)
    return {
        "horizon": GREEDY_HORIZON,
        "fixed_horizon_ignores_eos_stop": True,
        "candidate_token_ids": list(candidate),
        "gold_token_ids": list(gold),
        "exact_match_1": float(agreements[0]),
        "exact_match_4": float(all(agreements)),
        "token_agreement_rate": float(sum(agreements) / len(agreements)),
        "first_mismatch_zero_based": first_mismatch,
    }


def source_cache_for_case(
    model: Any,
    case: TokenCase,
    *,
    device: torch.device,
    target_prefix_cache: DynamicCache,
) -> tuple[DynamicCache, str]:
    """Use the correct source causal run for paired versus within-request cases."""

    if case.relation is PrefixRelation.WITHIN_REQUEST:
        source_end = case.source_span_start + case.span_length
        if source_end > cache_sequence_length(target_prefix_cache):
            raise AssertionError("within-request source is absent from target-prefix cache")
        return target_prefix_cache, "slice_of_same_request_target_prefix_cache"

    # Paired controls use the same two-call schedule as the target gold:
    # prefix prefill, followed by one parallel span forward.  A one-call
    # source-prefix-plus-span prefill would confound causal-prefix differences
    # with BF16 kernel-shape/schedule differences (especially at L=32).
    source_prefix_ids = torch.tensor(
        [case.source_prefix_ids], device=device, dtype=torch.long
    )
    source_prefix_positions = torch.arange(
        case.source_position_offset,
        case.source_position_offset + len(case.source_prefix_ids),
        device=device,
        dtype=torch.long,
    )
    source_prefix_output = run_forward(
        model,
        source_prefix_ids,
        logical_positions=source_prefix_positions,
        cache=None,
    )
    source_span_output = run_forward(
        model,
        torch.tensor([case.span_ids], device=device, dtype=torch.long),
        logical_positions=torch.tensor(
            case.source_span_positions, device=device, dtype=torch.long
        ),
        cache=clone_dynamic_cache(source_prefix_output.past_key_values),
    )
    return (
        source_span_output.past_key_values,
        "independent_source_prefix_plus_parallel_span_run_cache",
    )


def add_e0_context(metrics: dict[str, Any], e0: dict[str, Any]) -> dict[str, Any]:
    """Attach the preregistered E0 BF16 bounds without treating them as zero."""

    tolerances = e0["tolerances"]
    output = dict(metrics)
    output["e0_bf16_tolerance"] = {
        "key_relative_l2": float(tolerances["key_relative_l2"]),
        "value_relative_l2": float(tolerances["value_relative_l2"]),
        "logits_relative_l2": float(tolerances["logits_relative_l2"]),
    }
    maxima = metrics["maxima"]
    output["exceeds_e0_relative_tolerance"] = {
        "key": bool(
            maxima["max_key_relative_l2"] > float(tolerances["key_relative_l2"])
        ),
        "value": bool(
            maxima["max_value_relative_l2"] > float(tolerances["value_relative_l2"])
        ),
    }
    return output


def run_case(
    model: Any,
    case: TokenCase,
    *,
    device: torch.device,
    e0: dict[str, Any],
) -> dict[str, Any]:
    """Run PF gold, TX-B1, an exact-method repeat, and four greedy tokens."""

    target_prefix_ids = case.target_prefix_ids
    target_prefix = torch.tensor([target_prefix_ids], device=device, dtype=torch.long)
    target_prefix_positions = torch.arange(
        case.target_position_offset,
        case.target_position_offset + len(target_prefix_ids),
        device=device,
        dtype=torch.long,
    )
    target_prefix_output = run_forward(
        model,
        target_prefix,
        logical_positions=target_prefix_positions,
        cache=None,
    )
    target_prefix_cache = target_prefix_output.past_key_values
    source_cache, source_cache_origin = source_cache_for_case(
        model,
        case,
        device=device,
        target_prefix_cache=target_prefix_cache,
    )

    span_ids = torch.tensor([case.span_ids], device=device, dtype=torch.long)
    span_positions = torch.tensor(
        case.target_span_positions, device=device, dtype=torch.long
    )
    gold_pf = run_forward(
        model,
        span_ids,
        logical_positions=span_positions,
        cache=clone_dynamic_cache(target_prefix_cache),
    )
    gold_cache = gold_pf.past_key_values
    gold_logits = gold_pf.logits[:, -1, :]

    tx = execute_tx_b1(
        model,
        case,
        device=device,
        target_prefix_cache=target_prefix_cache,
        source_cache=source_cache,
    )
    tx_repeat = execute_tx_b1(
        model,
        case,
        device=device,
        target_prefix_cache=target_prefix_cache,
        source_cache=source_cache,
    )
    target_start = case.target_span_start
    mapped_length = case.span_length - 1
    tx_cache = tx.past_key_values
    tx_repeat_cache = tx_repeat.past_key_values

    mapped_metrics = cache_region_metrics(
        tx_cache,
        gold_cache,
        actual_start=target_start,
        expected_start=target_start,
        length=mapped_length,
    )
    boundary_metrics = cache_region_metrics(
        tx_cache,
        gold_cache,
        actual_start=target_start + mapped_length,
        expected_start=target_start + mapped_length,
        length=1,
    )
    all_metrics = cache_region_metrics(
        tx_cache,
        gold_cache,
        actual_start=target_start,
        expected_start=target_start,
        length=case.span_length,
    )
    repeat_cache_metrics = cache_region_metrics(
        tx_repeat_cache,
        tx_cache,
        actual_start=target_start,
        expected_start=target_start,
        length=case.span_length,
    )
    immediate = logits_metrics(tx.logits[:, -1, :], gold_logits)
    repeat_immediate = logits_metrics(tx_repeat.logits[:, -1, :], tx.logits[:, -1, :])

    gold_tokens = greedy_continuation(
        model,
        gold_logits,
        gold_cache,
        target_position_offset=case.target_position_offset,
        device=device,
    )
    tx_tokens = greedy_continuation(
        model,
        tx.logits[:, -1, :],
        tx_cache,
        target_position_offset=case.target_position_offset,
        device=device,
    )
    e0_coordinate = e0["constant_coordinate_shift"]
    e0_repeat = e0["same_schedule_repeatability"]
    return {
        "case_id": case.case_id,
        "seed": case.seed,
        "relation": case.relation.value,
        "span_length": case.span_length,
        "source_span_start": case.source_span_start,
        "target_span_start": case.target_span_start,
        "source_target_distance": case.target_span_start - case.source_span_start,
        "source_position_offset": case.source_position_offset,
        "target_position_offset": case.target_position_offset,
        "source_cache_origin": source_cache_origin,
        "oracle_address": True,
        "primary_gold": "one_target_prefix_parallel_forward",
        "tx_semantics": "map_L_minus_1_then_forward_boundary_once",
        "cache_quality_vs_pf": {
            "mapped_L_minus_1": add_e0_context(mapped_metrics, e0),
            "recomputed_boundary_token": add_e0_context(boundary_metrics, e0),
            "entire_span": add_e0_context(all_metrics, e0),
        },
        "immediate_logits_vs_pf": {
            **immediate,
            "e0_logits_relative_l2_tolerance": float(
                e0["tolerances"]["logits_relative_l2"]
            ),
            "exceeds_e0_logits_relative_tolerance": bool(
                immediate["candidate_vs_gold_tensor"]["relative_l2"]
                > float(e0["tolerances"]["logits_relative_l2"])
            ),
        },
        "greedy_continuation_vs_pf": continuation_metrics(tx_tokens, gold_tokens),
        "same_method_repeatability": {
            "purpose": "separate TX-B1 schedule noise from causal-prefix error",
            "cache": repeat_cache_metrics,
            "immediate_logits": repeat_immediate,
            "e0_same_schedule_repeatability": e0_repeat,
        },
        "e0_coordinate_control_reference": {
            "maxima": e0_coordinate["maxima"],
            "final_logits": e0_coordinate["final_logits"],
            "final_logits_top1": e0_coordinate["final_logits_top1"],
        },
    }


def load_and_validate_e0(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("experiment") != "E0_correctness" or payload.get("status") != "pass":
        raise RuntimeError(f"E2 requires a passing E0 artifact, got {path}")
    required = (
        "key_relative_l2",
        "value_relative_l2",
        "logits_relative_l2",
    )
    if any(name not in payload.get("tolerances", {}) for name in required):
        raise RuntimeError("E0 artifact lacks calibrated BF16 tolerances")
    return payload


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
        "--e0-result",
        type=Path,
        default=Path("results/raw/remote/e0/e0_correctness.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/raw/remote/e2/pilot.json"),
    )
    args = parser.parse_args()

    e0 = load_and_validate_e0(args.e0_result)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if transformers.__version__ != "5.14.1":
        raise RuntimeError(
            f"the frozen experiment requires transformers 5.14.1, got {transformers.__version__}"
        )
    if str(config["torch_dtype"]) != "bfloat16":
        raise RuntimeError("the E2 pilot is pinned to BF16")
    if str(config["attention_implementation"]) != "eager":
        raise RuntimeError("the E2 pilot is pinned to eager attention")
    device = torch.device(str(config["runtime_device_with_cuda_visible_devices"]))
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("E2 must run on the guarded CUDA device")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("GPU guard must expose exactly one physical GPU as cuda:0")

    torch.manual_seed(20260720)
    torch.cuda.set_device(device)
    torch.cuda.manual_seed_all(20260720)
    torch.use_deterministic_algorithms(False)
    torch.backends.cuda.matmul.allow_tf32 = False

    model_path = args.model_root / str(config["model_revision"])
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
        attn_implementation="eager",
    ).to(device)
    model.eval()
    if model.config._attn_implementation != "eager":
        raise AssertionError("loaded model did not retain eager attention")
    if next(model.parameters()).dtype != torch.bfloat16:
        raise AssertionError("loaded model is not BF16")

    cases = [
        case
        for case in iter_token_cases(
            tokenizer, seeds=(PILOT_SEED,), span_lengths=PILOT_LENGTHS
        )
        if case.relation in PILOT_RELATIONS
    ]
    expected_grid = {
        (relation.value, length)
        for relation in PILOT_RELATIONS
        for length in PILOT_LENGTHS
    }
    observed_grid = {(case.relation.value, case.span_length) for case in cases}
    if observed_grid != expected_grid or len(cases) != 4:
        raise AssertionError(f"pilot grid mismatch: {observed_grid}")

    with torch.inference_mode():
        results = [run_case(model, case, device=device, e0=e0) for case in cases]
    torch.cuda.synchronize(device)

    payload = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "E2_direct_kv_transplant_quality_pilot",
        "status": "pass",
        "scope": {
            "seed": PILOT_SEED,
            "relations": [relation.value for relation in PILOT_RELATIONS],
            "span_lengths": list(PILOT_LENGTHS),
            "greedy_horizon": GREEDY_HORIZON,
            "full_sweep_features_deferred": [
                "sharding_and_resume",
                "small_insert_delete_replace_and_substantial_change",
                "L_8_16_64_128_256_512",
                "teacher_forced_horizons_16_64",
                "repeated_graft_scan",
            ],
        },
        "method_contract": {
            "primary_gold": "target-prefix PF over all L copied tokens",
            "tx_b1": "position-map/copy source KV for L-1; forward final copied token once",
            "within_request_source": "slice from exact target-prefix cache",
            "paired_source": "separate source-run cache",
            "distribution_preserving_claim": False,
            "performance_measurement": False,
        },
        "model": {
            "model_id": config["model_id"],
            "model_revision": config["model_revision"],
            "tokenizer_revision": config["tokenizer_revision"],
            "dtype": str(next(model.parameters()).dtype),
            "attention_implementation": model.config._attn_implementation,
            "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
        },
        "runtime": {
            "python": sys.version.replace("\n", " "),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda_build": torch.version.cuda,
            "visible_gpu_name": torch.cuda.get_device_name(device),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "script_sha256": canonicalized_sha256_file(Path(__file__)),
            "config_sha256": canonicalized_sha256_file(args.config),
            "e0_result_sha256": canonicalized_sha256_file(args.e0_result),
        },
        "e0_calibration": {
            "status": e0["status"],
            "tolerances": e0["tolerances"],
            "coordinate_shift_maxima": e0["constant_coordinate_shift"]["maxima"],
            "coordinate_shift_final_logits": e0["constant_coordinate_shift"]["final_logits"],
        },
        "cases": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "output": str(args.output),
                "cases": len(results),
            }
        )
    )


if __name__ == "__main__":
    main()
