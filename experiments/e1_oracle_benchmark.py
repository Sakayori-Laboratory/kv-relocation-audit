#!/usr/bin/env python3
"""E1 oracle-span timing harness for Qwen2.5-1.5B.

This benchmark deliberately removes address selection from the experiment.  A
known span already present in the prefix is teacher-forced at the target using
five execution paths:

``ar``
    ``L`` serial one-token forwards from a cached prefix.
``pf``
    One ``L``-token forward from the same cached prefix.
``tx_map``
    Physical key de-rotation/re-rotation plus value copying only.  This is an
    unfused eager-PyTorch implementation measurement and does *not* produce the
    hidden state/logits needed to continue generation.
``tx_b1``
    Map the first ``L-1`` cached tokens, physically append them to a cloned
    prefix cache, then run the final span token through the model.  This is the
    cheapest complete boundary construction tested here, not an exactness
    claim.
``ideal_b1``
    Prepare a gold target-prefix cache through copied token ``L-1`` completely
    outside the timed region, then time only the final copied-token forward.
    This is a non-deployable, zero-preparation-cost oracle lower bound.
``full``
    Recompute the complete ``N+L`` target sequence in one forward.

CUDA events measure device time.  Synchronized wall-clock measurements expose
Python/dispatch/synchronization overhead.  Every warm-up and measured block
uses a seeded random method order.  Cache cloning and cache concatenation are
separate phases, because Hugging Face ``DynamicCache`` ownership requirements
must not be hidden inside the purported execution primitive.

The reported byte counts are explicit *theoretical minimum useful KV payload*
traffic, not profiler-measured HBM traffic.  Their derived bandwidth is
therefore a lower bound on useful payload bandwidth and must not be presented
as hardware bandwidth utilization.  If a verified peak HBM bandwidth is passed
on the command line, the script additionally reports the same lower bound as a
fraction of that declared peak.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import random
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import transformers
import yaml
from torch import Tensor
from transformers import AutoModelForCausalLM


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

SCHEMA_VERSION = 2
PINNED_TRANSFORMERS_VERSION = "5.14.1"
DEFAULT_N_VALUES = (128, 512, 2048, 8192)
DEFAULT_L_VALUES = (4, 8, 16, 32, 64, 128, 256, 512)
METHODS = ("ar", "pf", "tx_map", "tx_b1", "ideal_b1", "full")
DEFAULT_WARMUPS = 10
DEFAULT_REPETITIONS = 30
DEFAULT_BOOTSTRAP_RESAMPLES = 5_000


@dataclass(frozen=True)
class ModelDimensions:
    """Dimensions needed for transparent KV-byte/FLOP accounting."""

    layers: int
    hidden_size: int
    intermediate_size: int
    attention_heads: int
    kv_heads: int
    head_dim: int
    vocab_size: int
    dtype_bytes: int
    parameter_bytes: int

    @property
    def kv_bytes_per_token(self) -> int:
        # One key and one value at every layer.
        return (
            self.layers
            * 2
            * self.kv_heads
            * self.head_dim
            * self.dtype_bytes
        )


@dataclass
class TimedResult:
    """One synchronized invocation, optionally retaining its result."""

    sample: dict[str, Any]
    result: Any | None = None


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def balanced_random_orders(
    methods: Sequence[str], blocks: int, *, seed: int
) -> list[list[str]]:
    """Return one independently shuffled complete method set per block."""

    if blocks < 0:
        raise ValueError("blocks must be non-negative")
    if len(set(methods)) != len(methods):
        raise ValueError("methods must not contain duplicates")
    rng = random.Random(seed)
    result: list[list[str]] = []
    for _ in range(blocks):
        order = list(methods)
        rng.shuffle(order)
        result.append(order)
    return result


def bootstrap_timing_summary(
    values: Sequence[float],
    *,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = 0,
) -> dict[str, float | int]:
    """Summarize samples with median, p95, and percentile-bootstrap median CI."""

    samples = np.asarray(values, dtype=np.float64)
    if samples.ndim != 1 or samples.size == 0:
        raise ValueError("values must be a non-empty one-dimensional sequence")
    if not np.isfinite(samples).all() or np.any(samples < 0):
        raise ValueError("timings must be finite and non-negative")
    if resamples <= 0:
        raise ValueError("resamples must be positive")

    rng = np.random.default_rng(seed)
    draw_indices = rng.integers(
        0, samples.size, size=(resamples, samples.size), endpoint=False
    )
    bootstrap_medians = np.median(samples[draw_indices], axis=1)
    lower, upper = np.quantile(bootstrap_medians, (0.025, 0.975))
    return {
        "count": int(samples.size),
        "median": float(np.median(samples)),
        "p95": float(np.quantile(samples, 0.95)),
        "bootstrap_median_ci95_low": float(lower),
        "bootstrap_median_ci95_high": float(upper),
        "bootstrap_resamples": int(resamples),
    }


def _stable_summary_seed(base_seed: int, *labels: str) -> int:
    payload = "\0".join((str(base_seed), *labels)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def estimate_dense_forward_flops(
    dimensions: ModelDimensions,
    *,
    query_tokens: int,
    attended_tokens: int,
    logits_tokens: int = 1,
) -> int:
    """Return a documented dense-matmul FLOP estimate.

    The estimate counts multiply-add as two FLOPs for Q/K/V/O projections,
    Qwen's gate/up/down MLP projections, QK/PV attention matmuls, and the LM
    head.  It excludes normalization, activations, RoPE, masking, and softmax,
    so it is an accounting estimate rather than a hardware FLOP counter.
    """

    if min(query_tokens, attended_tokens, logits_tokens) < 0:
        raise ValueError("token counts must be non-negative")
    if query_tokens > attended_tokens:
        raise ValueError("query_tokens cannot exceed attended_tokens")

    hidden = dimensions.hidden_size
    q_width = dimensions.attention_heads * dimensions.head_dim
    kv_width = dimensions.kv_heads * dimensions.head_dim
    intermediate = dimensions.intermediate_size

    projection_per_layer = 2 * query_tokens * (
        hidden * q_width
        + 2 * hidden * kv_width
        + q_width * hidden
        + 3 * hidden * intermediate
    )
    attention_per_layer = (
        4
        * dimensions.attention_heads
        * dimensions.head_dim
        * query_tokens
        * attended_tokens
    )
    lm_head = 2 * logits_tokens * hidden * dimensions.vocab_size
    return int(
        dimensions.layers * (projection_per_layer + attention_per_layer)
        + lm_head
    )


def workload_accounting(
    method: str,
    *,
    n: int,
    span_length: int,
    dimensions: ModelDimensions,
) -> dict[str, Any]:
    """Return method-specific lower-bound KV bytes and dense FLOP estimates."""

    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}")
    if n <= 0 or span_length <= 0:
        raise ValueError("n and span_length must be positive")

    length = span_length
    kv_token = dimensions.kv_bytes_per_token
    phase_bytes: dict[str, int]
    model_flops = 0
    transform_flops = 0
    model_forward_calls = 0

    if method == "ar":
        phase_bytes = {
            "prefix_cache_clone": 2 * n * kv_token,
            "serial_model_forwards": kv_token
            * sum(n + step + 1 for step in range(length)),
        }
        model_flops = sum(
            estimate_dense_forward_flops(
                dimensions,
                query_tokens=1,
                attended_tokens=n + step + 1,
            )
            for step in range(length)
        )
        model_forward_calls = length
    elif method == "pf":
        phase_bytes = {
            "prefix_cache_clone": 2 * n * kv_token,
            # Read the cached prefix at least once and materialize L output KV.
            "parallel_model_forward": (n + length) * kv_token,
        }
        model_flops = estimate_dense_forward_flops(
            dimensions,
            query_tokens=length,
            attended_tokens=n + length,
        )
        model_forward_calls = 1
    elif method == "tx_map":
        phase_bytes = {
            "rope_coefficients": 0,
            # Read source K,V and write destination K,V once.
            "position_map_and_value_copy": 2 * length * kv_token,
        }
        # Conservative elementwise accounting for inverse+forward rotation.
        transform_flops = (
            12
            * dimensions.layers
            * dimensions.kv_heads
            * dimensions.head_dim
            * length
        )
    elif method == "tx_b1":
        mapped = length - 1
        phase_bytes = {
            "rope_coefficients": 0,
            "position_map_and_value_copy": 2 * mapped * kv_token,
            "prefix_cache_clone": 2 * n * kv_token,
            # DynamicCache append must at least read old+new and write combined KV.
            "cache_concat": 2 * (n + mapped) * kv_token,
            "boundary_model_forward": (n + length) * kv_token,
        }
        transform_flops = (
            12
            * dimensions.layers
            * dimensions.kv_heads
            * dimensions.head_dim
            * mapped
        )
        model_flops = estimate_dense_forward_flops(
            dimensions,
            query_tokens=1,
            attended_tokens=n + length,
        )
        model_forward_calls = 1
    elif method == "ideal_b1":
        phase_bytes = {
            # Gold state construction is intentionally outside the oracle timer.
            "oracle_boundary_model_forward": (n + length) * kv_token,
        }
        model_flops = estimate_dense_forward_flops(
            dimensions,
            query_tokens=1,
            attended_tokens=n + length,
        )
        model_forward_calls = 1
    else:  # full
        phase_bytes = {
            # At minimum, the complete output KV must be materialized.
            "full_model_forward": (n + length) * kv_token,
        }
        model_flops = estimate_dense_forward_flops(
            dimensions,
            query_tokens=n + length,
            attended_tokens=n + length,
        )
        model_forward_calls = 1

    return {
        "kv_bytes_per_token": int(kv_token),
        "minimum_useful_kv_bytes_by_phase": phase_bytes,
        "minimum_useful_kv_bytes_end_to_end": int(sum(phase_bytes.values())),
        "estimated_dense_model_flops": int(model_flops),
        "estimated_rope_transform_flops": int(transform_flops),
        "model_forward_calls": int(model_forward_calls),
        "model_parameter_bytes": int(dimensions.parameter_bytes),
        "flop_estimate_excludes": [
            "normalization",
            "activation",
            "RoPE coefficient generation",
            "masking",
            "softmax",
            "framework overhead",
        ],
    }


def _model_dimensions(model: torch.nn.Module) -> ModelDimensions:
    config = model.config
    head_dim = int(
        getattr(
            config,
            "head_dim",
            int(config.hidden_size) // int(config.num_attention_heads),
        )
    )
    parameters = list(model.parameters())
    parameter_bytes = sum(parameter.numel() * parameter.element_size() for parameter in parameters)
    dtype_sizes = {parameter.element_size() for parameter in parameters if parameter.numel()}
    if len(dtype_sizes) != 1:
        raise RuntimeError(f"model parameters use mixed element sizes: {dtype_sizes}")
    return ModelDimensions(
        layers=int(config.num_hidden_layers),
        hidden_size=int(config.hidden_size),
        intermediate_size=int(config.intermediate_size),
        attention_heads=int(config.num_attention_heads),
        kv_heads=int(config.num_key_value_heads),
        head_dim=head_dim,
        vocab_size=int(config.vocab_size),
        dtype_bytes=next(iter(dtype_sizes)),
        parameter_bytes=int(parameter_bytes),
    )


def _last_logit_kwarg(model: torch.nn.Module) -> tuple[str | None, dict[str, int]]:
    parameters = inspect.signature(type(model).forward).parameters
    if "logits_to_keep" in parameters:
        return "logits_to_keep", {"logits_to_keep": 1}
    if "num_logits_to_keep" in parameters:
        return "num_logits_to_keep", {"num_logits_to_keep": 1}
    return None, {}


def _timed_cuda_run(
    operation: Callable[[Callable[[str], None]], Any],
    *,
    device: torch.device,
    validator: Callable[[Any], None] | None = None,
    retain_result: bool = False,
) -> TimedResult:
    """Run an operation with named CUDA-event phase boundaries."""

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    baseline_allocated = int(torch.cuda.memory_allocated(device))
    baseline_reserved = int(torch.cuda.memory_reserved(device))

    start_event = torch.cuda.Event(enable_timing=True)
    phase_events: list[tuple[str, torch.cuda.Event]] = []

    def finish_phase(name: str) -> None:
        if not name or any(existing == name for existing, _ in phase_events):
            raise ValueError(f"phase names must be non-empty and unique, got {name!r}")
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        phase_events.append((name, event))

    wall_start_ns = time.perf_counter_ns()
    start_event.record()
    result = operation(finish_phase)
    if not phase_events:
        finish_phase("operation")
    final_event = phase_events[-1][1]
    final_event.synchronize()
    wall_end_ns = time.perf_counter_ns()

    if validator is not None:
        validator(result)

    phases: dict[str, float] = {}
    previous = start_event
    for name, event in phase_events:
        phases[name] = float(previous.elapsed_time(event))
        previous = event
    cuda_end_to_end_ms = float(start_event.elapsed_time(final_event))
    host_wall_ms = (wall_end_ns - wall_start_ns) / 1_000_000.0
    peak_allocated = int(torch.cuda.max_memory_allocated(device))
    peak_reserved = int(torch.cuda.max_memory_reserved(device))

    sample = {
        "phase_cuda_ms": phases,
        "cuda_end_to_end_ms": cuda_end_to_end_ms,
        "host_wall_ms": float(host_wall_ms),
        "host_minus_cuda_ms": float(max(0.0, host_wall_ms - cuda_end_to_end_ms)),
        "baseline_allocated_bytes": baseline_allocated,
        "baseline_reserved_bytes": baseline_reserved,
        "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved,
        "peak_incremental_allocated_bytes": max(0, peak_allocated - baseline_allocated),
        "peak_incremental_reserved_bytes": max(0, peak_reserved - baseline_reserved),
    }
    if retain_result:
        return TimedResult(sample=sample, result=result)
    del result
    return TimedResult(sample=sample)


def _record_bandwidth_fields(
    sample: dict[str, Any],
    accounting: dict[str, Any],
    *,
    peak_hbm_bandwidth_gbps: float | None,
) -> None:
    elapsed_ms = float(sample["cuda_end_to_end_ms"])
    minimum_bytes = int(accounting["minimum_useful_kv_bytes_end_to_end"])
    useful_gbps = 0.0 if elapsed_ms == 0.0 else minimum_bytes / elapsed_ms / 1_000_000.0
    sample["minimum_useful_kv_bytes_end_to_end"] = minimum_bytes
    sample["useful_payload_bandwidth_gbps_lower_bound"] = float(useful_gbps)
    if peak_hbm_bandwidth_gbps is not None:
        sample["useful_payload_fraction_of_declared_peak_lower_bound"] = float(
            useful_gbps / peak_hbm_bandwidth_gbps
        )


def _record_phase_aggregate_fields(sample: dict[str, Any], *, method: str) -> None:
    """Expose execution-only and compatibility-state construction explicitly.

    ``execution_only_cuda_ms`` excludes only the defensive prefix-cache clone
    needed to give AR/PF/TX-B1 independent mutable HF cache ownership.  TX-B1
    still charges RoPE mapping, physical cache concatenation, and its boundary
    forward: none of those are optional parts of the tested complete path.
    """

    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}")
    phases = sample["phase_cuda_ms"]
    prefix_clone_ms = float(phases.get("prefix_cache_clone", 0.0))
    cache_concat_ms = float(phases.get("cache_concat", 0.0))
    map_copy_ms = float(phases.get("position_map_and_value_copy", 0.0))
    rope_coefficients_ms = float(phases.get("rope_coefficients", 0.0))
    end_to_end_ms = float(sample["cuda_end_to_end_ms"])
    sample["cache_clone_cuda_ms"] = prefix_clone_ms
    sample["cache_concat_cuda_ms"] = cache_concat_ms
    sample["cache_materialization_cuda_ms"] = float(
        prefix_clone_ms + cache_concat_ms + map_copy_ms
    )
    sample["rope_coefficient_cuda_ms"] = rope_coefficients_ms
    sample["execution_only_cuda_ms"] = float(
        max(0.0, end_to_end_ms - prefix_clone_ms)
    )


def _summarize_method_samples(
    samples: Sequence[dict[str, Any]],
    *,
    resamples: int,
    seed: int,
    method: str,
) -> dict[str, Any]:
    if not samples:
        return {"count": 0}

    direct_fields = (
        "cuda_end_to_end_ms",
        "execution_only_cuda_ms",
        "cache_clone_cuda_ms",
        "cache_concat_cuda_ms",
        "cache_materialization_cuda_ms",
        "rope_coefficient_cuda_ms",
        "host_wall_ms",
        "host_minus_cuda_ms",
        "peak_incremental_allocated_bytes",
        "peak_incremental_reserved_bytes",
        "useful_payload_bandwidth_gbps_lower_bound",
    )
    if "useful_payload_fraction_of_declared_peak_lower_bound" in samples[0]:
        direct_fields += ("useful_payload_fraction_of_declared_peak_lower_bound",)

    summary: dict[str, Any] = {"count": len(samples), "metrics": {}}
    for field in direct_fields:
        summary["metrics"][field] = bootstrap_timing_summary(
            [float(sample[field]) for sample in samples],
            resamples=resamples,
            seed=_stable_summary_seed(seed, method, field),
        )

    phase_names = sorted(
        {name for sample in samples for name in sample["phase_cuda_ms"]}
    )
    summary["phase_cuda_ms"] = {}
    for phase_name in phase_names:
        phase_values = [
            float(sample["phase_cuda_ms"][phase_name])
            for sample in samples
            if phase_name in sample["phase_cuda_ms"]
        ]
        summary["phase_cuda_ms"][phase_name] = bootstrap_timing_summary(
            phase_values,
            resamples=resamples,
            seed=_stable_summary_seed(seed, method, "phase", phase_name),
        )
    return summary


def _summarize_prefix_samples(
    samples: Sequence[dict[str, Any]],
    *,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Summarize warmed input-prefill measurements separately from E1 spans."""

    metrics: dict[str, Any] = {}
    for field in (
        "cuda_end_to_end_ms",
        "host_wall_ms",
        "host_minus_cuda_ms",
        "peak_incremental_allocated_bytes",
        "peak_incremental_reserved_bytes",
    ):
        metrics[field] = bootstrap_timing_summary(
            [float(sample[field]) for sample in samples],
            resamples=resamples,
            seed=_stable_summary_seed(seed, "prefix_prefill", field),
        )
    return {
        "count": len(samples),
        "metrics": metrics,
        "phase_cuda_ms": {
            "model_prefix_prefill": bootstrap_timing_summary(
                [float(sample["phase_cuda_ms"]["model_prefix_prefill"]) for sample in samples],
                resamples=resamples,
                seed=_stable_summary_seed(seed, "prefix_prefill", "phase"),
            )
        },
    }


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _load_cache_operations() -> dict[str, Any]:
    # Delayed so dependency-light helper tests do not require the locked HF cache
    # surface available only in transformers 5.14.1.
    from direct_kv.hf_qwen import (  # pylint: disable=import-outside-toplevel
        cache_sequence_length,
        clone_dynamic_cache,
        qwen2_rotary_cos_sin,
        remap_post_rope_keys,
    )

    return {
        "cache_sequence_length": cache_sequence_length,
        "clone_dynamic_cache": clone_dynamic_cache,
        "qwen2_rotary_cos_sin": qwen2_rotary_cos_sin,
        "remap_post_rope_keys": remap_post_rope_keys,
    }


def _validate_cache_length(
    cache_length: Callable[[Any], int], expected: int
) -> Callable[[Any], None]:
    def validate(cache: Any) -> None:
        actual = int(cache_length(cache))
        if actual != expected:
            raise AssertionError(f"cache length {actual} != expected {expected}")

    return validate


def _extract_prefix_layers(prefix_cache: Any) -> tuple[tuple[Tensor, Tensor], ...]:
    result = tuple((layer.keys, layer.values) for layer in prefix_cache.layers)
    if not result:
        raise RuntimeError("model returned an empty prefix cache")
    first_length = result[0][0].shape[-2]
    for index, (keys, values) in enumerate(result):
        if keys.ndim != 4 or values.shape != keys.shape:
            raise RuntimeError(f"unsupported cache shape at layer {index}")
        if keys.shape[-2] != first_length:
            raise RuntimeError("cache layers disagree on sequence length")
    return result


def _map_source_segment(
    *,
    model: torch.nn.Module,
    source_layers: Sequence[tuple[Tensor, Tensor]],
    source_start: int,
    target_start: int,
    length: int,
    qwen2_rotary_cos_sin: Callable[..., tuple[Tensor, Tensor]],
    remap_post_rope_keys: Callable[..., Tensor],
    finish_phase: Callable[[str], None],
) -> tuple[tuple[Tensor, Tensor], ...]:
    if length < 0:
        raise ValueError("mapping length cannot be negative")
    if length == 0:
        finish_phase("rope_coefficients")
        finish_phase("position_map_and_value_copy")
        return ()

    source_positions = torch.arange(
        source_start,
        source_start + length,
        device=source_layers[0][0].device,
        dtype=torch.long,
    )
    target_positions = torch.arange(
        target_start,
        target_start + length,
        device=source_layers[0][0].device,
        dtype=torch.long,
    )
    reference_keys = source_layers[0][0][..., source_start : source_start + length, :]
    source_cos, source_sin = qwen2_rotary_cos_sin(
        model, reference_keys, source_positions
    )
    target_cos, target_sin = qwen2_rotary_cos_sin(
        model, reference_keys, target_positions
    )
    finish_phase("rope_coefficients")

    mapped = tuple(
        (
            remap_post_rope_keys(
                keys[..., source_start : source_start + length, :],
                source_cos=source_cos,
                source_sin=source_sin,
                target_cos=target_cos,
                target_sin=target_sin,
            ),
            values[..., source_start : source_start + length, :].clone(),
        )
        for keys, values in source_layers
    )
    finish_phase("position_map_and_value_copy")
    return mapped


def _append_cache_in_place(cache: Any, suffix: Sequence[tuple[Tensor, Tensor]]) -> Any:
    """Append one initialized suffix to every DynamicCache layer."""

    for layer_index, (keys, values) in enumerate(suffix):
        cache.update(keys, values, layer_index)
    return cache


def _make_method_operation(
    method: str,
    *,
    model: torch.nn.Module,
    prefix_ids: Tensor,
    span_ids: Tensor,
    prefix_cache: Any,
    source_layers: Sequence[tuple[Tensor, Tensor]],
    source_start: int,
    cache_ops: dict[str, Any],
    logit_kwargs: dict[str, int],
    ideal_working_cache: Any | None = None,
) -> tuple[Callable[[Callable[[str], None]], Any], Callable[[Any], None] | None]:
    n = int(prefix_ids.shape[1])
    length = int(span_ids.shape[1])
    cache_length = cache_ops["cache_sequence_length"]
    clone_cache = cache_ops["clone_dynamic_cache"]

    if method == "ar":

        def operation(finish_phase: Callable[[str], None]) -> Any:
            cache = clone_cache(prefix_cache)
            finish_phase("prefix_cache_clone")
            for index in range(length):
                output = model(
                    input_ids=span_ids[:, index : index + 1],
                    past_key_values=cache,
                    use_cache=True,
                    **logit_kwargs,
                )
                cache = output.past_key_values
                del output
            finish_phase("serial_model_forwards")
            return cache

        return operation, _validate_cache_length(cache_length, n + length)

    if method == "pf":

        def operation(finish_phase: Callable[[str], None]) -> Any:
            cache = clone_cache(prefix_cache)
            finish_phase("prefix_cache_clone")
            output = model(
                input_ids=span_ids,
                past_key_values=cache,
                use_cache=True,
                **logit_kwargs,
            )
            result = output.past_key_values
            del output
            finish_phase("parallel_model_forward")
            return result

        return operation, _validate_cache_length(cache_length, n + length)

    if method == "tx_map":

        def operation(finish_phase: Callable[[str], None]) -> Any:
            return _map_source_segment(
                model=model,
                source_layers=source_layers,
                source_start=source_start,
                target_start=n,
                length=length,
                qwen2_rotary_cos_sin=cache_ops["qwen2_rotary_cos_sin"],
                remap_post_rope_keys=cache_ops["remap_post_rope_keys"],
                finish_phase=finish_phase,
            )

        return operation, None

    if method == "tx_b1":

        def operation(finish_phase: Callable[[str], None]) -> Any:
            mapped = _map_source_segment(
                model=model,
                source_layers=source_layers,
                source_start=source_start,
                target_start=n,
                length=length - 1,
                qwen2_rotary_cos_sin=cache_ops["qwen2_rotary_cos_sin"],
                remap_post_rope_keys=cache_ops["remap_post_rope_keys"],
                finish_phase=finish_phase,
            )
            cache = clone_cache(prefix_cache)
            finish_phase("prefix_cache_clone")
            cache = _append_cache_in_place(cache, mapped)
            finish_phase("cache_concat")
            output = model(
                input_ids=span_ids[:, -1:],
                past_key_values=cache,
                use_cache=True,
                **logit_kwargs,
            )
            result = output.past_key_values
            del output
            finish_phase("boundary_model_forward")
            return result

        return operation, _validate_cache_length(cache_length, n + length)

    if method == "ideal_b1":
        if ideal_working_cache is None:
            raise ValueError("ideal_b1 requires a gold working cache prepared outside timing")

        def operation(finish_phase: Callable[[str], None]) -> Any:
            output = model(
                input_ids=span_ids[:, -1:],
                past_key_values=ideal_working_cache,
                use_cache=True,
                **logit_kwargs,
            )
            result = output.past_key_values
            del output
            finish_phase("oracle_boundary_model_forward")
            return result

        return operation, _validate_cache_length(cache_length, n + length)

    if method == "full":
        target_ids = torch.cat((prefix_ids, span_ids), dim=-1)

        def operation(finish_phase: Callable[[str], None]) -> Any:
            output = model(input_ids=target_ids, use_cache=True, **logit_kwargs)
            result = output.past_key_values
            del output
            finish_phase("full_model_forward")
            return result

        return operation, _validate_cache_length(cache_length, n + length)

    raise ValueError(f"unknown method {method!r}")


def _measure_prefix_prefill(
    *,
    model: torch.nn.Module,
    prefix_ids: Tensor,
    device: torch.device,
    cache_length: Callable[[Any], int],
    logit_kwargs: dict[str, int],
) -> TimedResult:
    n = int(prefix_ids.shape[1])

    def operation(finish_phase: Callable[[str], None]) -> Any:
        output = model(input_ids=prefix_ids, use_cache=True, **logit_kwargs)
        cache = output.past_key_values
        del output
        finish_phase("model_prefix_prefill")
        return cache

    return _timed_cuda_run(
        operation,
        device=device,
        validator=_validate_cache_length(cache_length, n),
        retain_result=True,
    )


def _prepare_ideal_b1_cache(
    *,
    model: torch.nn.Module,
    prefix_cache: Any,
    span_ids: Tensor,
    cache_ops: dict[str, Any],
    logit_kwargs: dict[str, int],
) -> Any:
    """Construct the perfect target cache through L-1 outside any timed region."""

    n = int(cache_ops["cache_sequence_length"](prefix_cache))
    length = int(span_ids.shape[1])
    cache = cache_ops["clone_dynamic_cache"](prefix_cache)
    if length > 1:
        output = model(
            input_ids=span_ids[:, :-1],
            past_key_values=cache,
            use_cache=True,
            **logit_kwargs,
        )
        cache = output.past_key_values
        del output
    expected = n + length - 1
    actual = int(cache_ops["cache_sequence_length"](cache))
    if actual != expected:
        raise AssertionError(
            f"ideal_b1 preparation produced cache length {actual}, expected {expected}"
        )
    return cache


def _operation_for_invocation(
    method: str,
    *,
    static_operations: dict[
        str,
        tuple[
            Callable[[Callable[[str], None]], Any],
            Callable[[Any], None] | None,
        ],
    ],
    model: torch.nn.Module,
    prefix_ids: Tensor,
    span_ids: Tensor,
    prefix_cache: Any,
    source_layers: Sequence[tuple[Tensor, Tensor]],
    source_start: int,
    cache_ops: dict[str, Any],
    logit_kwargs: dict[str, int],
) -> tuple[
    Callable[[Callable[[str], None]], Any],
    Callable[[Any], None] | None,
    Any | None,
]:
    """Resolve a method, preparing ideal oracle state before the CUDA timer."""

    if method != "ideal_b1":
        operation, validator = static_operations[method]
        return operation, validator, None

    ideal_state = _prepare_ideal_b1_cache(
        model=model,
        prefix_cache=prefix_cache,
        span_ids=span_ids,
        cache_ops=cache_ops,
        logit_kwargs=logit_kwargs,
    )
    operation, validator = _make_method_operation(
        method,
        model=model,
        prefix_ids=prefix_ids,
        span_ids=span_ids,
        prefix_cache=prefix_cache,
        source_layers=source_layers,
        source_start=source_start,
        cache_ops=cache_ops,
        logit_kwargs=logit_kwargs,
        ideal_working_cache=ideal_state,
    )
    return operation, validator, ideal_state


def _make_prefix_ids(
    *, n: int, vocab_size: int, seed: int, device: torch.device
) -> Tensor:
    # Avoid the lowest special-token-heavy IDs without relying on tokenizer
    # behavior.  All selected IDs remain valid model vocabulary indices.
    lower = 256 if vocab_size > 512 else 0
    generator = torch.Generator(device="cpu").manual_seed(seed)
    ids = torch.randint(
        lower,
        vocab_size,
        (1, n),
        generator=generator,
        dtype=torch.long,
    )
    return ids.to(device=device)


def _case_key(n: int, length: int) -> str:
    return f"N={n},L={length}"


def _validate_run_arguments(args: argparse.Namespace) -> None:
    if not args.allow_short_run:
        if args.warmups < DEFAULT_WARMUPS:
            raise ValueError(
                f"at least {DEFAULT_WARMUPS} warmups are required; use "
                "--allow-short-run only for non-reportable smoke tests"
            )
        if args.repetitions < DEFAULT_REPETITIONS:
            raise ValueError(
                f"at least {DEFAULT_REPETITIONS} repetitions are required; use "
                "--allow-short-run only for non-reportable smoke tests"
            )
    if args.peak_hbm_bandwidth_gbps is not None and args.peak_hbm_bandwidth_gbps <= 0:
        raise ValueError("--peak-hbm-bandwidth-gbps must be positive")
    if args.resume and args.overwrite:
        raise ValueError("--resume and --overwrite are mutually exclusive")
    if len(set(args.methods)) != len(args.methods):
        raise ValueError("--methods must not contain duplicates")


def _new_payload(args: argparse.Namespace, model_config: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "running",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_config": {
            "n_values": list(args.n_values),
            "l_values": list(args.l_values),
            "methods": list(args.methods),
            "warmups": args.warmups,
            "repetitions": args.repetitions,
            "bootstrap_resamples": args.bootstrap_resamples,
            "seed": args.seed,
            "peak_hbm_bandwidth_gbps_declared": args.peak_hbm_bandwidth_gbps,
            "allow_short_run": bool(args.allow_short_run),
        },
        "model": model_config,
        "method_semantics": {
            "ar": "L serial one-token teacher-forcing forwards from cached prefix",
            "pf": "one L-token target-prefix parallel forward",
            "tx_map": (
                "unfused eager-PyTorch physical position map and KV copy only; no complete decode boundary"
            ),
            "tx_b1": (
                "map L-1 KV, clone/append physical cache, one final-token boundary forward"
            ),
            "ideal_b1": (
                "non-deployable oracle: exact target cache through L-1 prepared outside timing; only final-token forward is charged"
            ),
            "full": "one full N+L recomputation used as the gold-state timing baseline",
        },
        "primary_gold_method": "pf",
        "gold_method_note": (
            "PF is the primary target-prefix gold execution; full independently recomputes N+L as a state/timing cross-check"
        ),
        "measurement_notes": [
            "CUDA events measure synchronized device elapsed time.",
            "Host wall time includes Python dispatch and synchronization.",
            "Every warmup and measured block contains every active method once in seeded random order.",
            "All byte counts are theoretical minimum useful KV payload traffic, not profiler-measured HBM transactions.",
            "Derived useful-payload bandwidth is a lower bound and is not measured hardware utilization.",
            "Dense FLOPs are analytical matmul estimates and exclude operations listed per method.",
            "tx_map cannot continue generation and is not a fused-kernel or alias upper bound.",
            "ideal_b1 excludes all gold-cache preparation, cloning, mapping, concatenation, and alias costs by definition.",
            "If ideal_b1 is no faster than PF execution, no TX-B1 implementation with a mandatory boundary forward can beat PF for that case.",
            "TX RoPE is an unfused PyTorch FP32-safe implementation; source and target coefficients are charged each invocation.",
            "Input prefill is measured separately and excluded from time-to-span-completion summaries.",
        ],
        "tx_alias_analytic_only": {
            "implemented": False,
            "measured": False,
            "metadata_cost": "one contiguous-span descriptor under an engine-specific alias design",
            "physical_kv_copy_bytes": 0,
            "caveat": (
                "requires a position-aware attention kernel and does not repair causal-prefix-dependent KV content"
            ),
        },
        "prefix_prefills": [],
        "cases": [],
    }


def _resume_or_initialize_payload(
    args: argparse.Namespace, model_config: dict[str, Any]
) -> dict[str, Any]:
    if args.output.exists():
        if args.overwrite:
            return _new_payload(args, model_config)
        if not args.resume:
            raise FileExistsError(
                f"output {args.output} exists; pass --resume or --overwrite explicitly"
            )
        payload = json.loads(args.output.read_text(encoding="utf-8"))
        expected = _new_payload(args, model_config)
        if payload.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("resume file has incompatible schema_version")
        if payload.get("run_config") != expected["run_config"]:
            raise ValueError("resume file run_config differs from current arguments")
        if payload.get("model") != model_config:
            raise ValueError("resume file model/environment metadata differs")
        payload["status"] = "running"
        return payload
    return _new_payload(args, model_config)


def run(args: argparse.Namespace) -> None:
    _validate_run_arguments(args)
    if transformers.__version__ != PINNED_TRANSFORMERS_VERSION:
        raise RuntimeError(
            f"this harness is locked to transformers=={PINNED_TRANSFORMERS_VERSION}, "
            f"found {transformers.__version__}"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if str(config["torch_dtype"]) != "bfloat16":
        raise ValueError("E1 is locked to BF16")
    if str(config["attention_implementation"]) != "eager":
        raise ValueError("E1 is locked to eager attention")

    device = torch.device(str(config["runtime_device_with_cuda_visible_devices"]))
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    model_path = args.model_root / str(config["model_revision"])
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=bool(config["trust_remote_code"]),
        dtype=torch.bfloat16,
        attn_implementation="eager",
    ).to(device)
    model.eval()
    if next(model.parameters()).dtype != torch.bfloat16:
        raise RuntimeError("loaded model is not BF16")
    if str(model.config._attn_implementation) != "eager":
        raise RuntimeError("loaded model is not using eager attention")

    dimensions = _model_dimensions(model)
    logit_kwarg_name, logit_kwargs = _last_logit_kwarg(model)
    gpu_properties = torch.cuda.get_device_properties(device)
    model_metadata = {
        "model_id": config["model_id"],
        "model_revision": config["model_revision"],
        "model_path": str(model_path),
        "model_class": type(model).__name__,
        "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
        "parameter_bytes": dimensions.parameter_bytes,
        "dtype": str(next(model.parameters()).dtype),
        "attention_implementation": str(model.config._attn_implementation),
        "batch_size": 1,
        "dimensions": {
            "layers": dimensions.layers,
            "hidden_size": dimensions.hidden_size,
            "intermediate_size": dimensions.intermediate_size,
            "attention_heads": dimensions.attention_heads,
            "kv_heads": dimensions.kv_heads,
            "head_dim": dimensions.head_dim,
            "vocab_size": dimensions.vocab_size,
            "dtype_bytes": dimensions.dtype_bytes,
            "kv_bytes_per_token": dimensions.kv_bytes_per_token,
        },
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "runtime_device": str(device),
        "physical_gpu_index_from_config": config["physical_gpu_index"],
        "visible_gpu_name": gpu_properties.name,
        "visible_gpu_total_memory_bytes": int(gpu_properties.total_memory),
        "visible_gpu_compute_capability": [gpu_properties.major, gpu_properties.minor],
        "last_logit_forward_kwarg": logit_kwarg_name,
        "benchmark_script_sha256": _file_sha256(Path(__file__).resolve()),
        "hf_cache_utility_sha256": _file_sha256(
            PROJECT_ROOT / "src/direct_kv/hf_qwen.py"
        ),
        "model_config_sha256": _file_sha256(args.config),
    }
    payload = _resume_or_initialize_payload(args, model_metadata)
    completed = {
        case["case_key"]
        for case in payload["cases"]
        if case.get("status") in {"complete", "complete_with_failures", "infeasible"}
    }
    cache_ops = _load_cache_operations()

    max_position_embeddings = int(model.config.max_position_embeddings)
    for n in args.n_values:
        pending_lengths = [
            length
            for length in args.l_values
            if _case_key(n, length) not in completed
        ]
        if not pending_lengths:
            continue

        prefix_ids = _make_prefix_ids(
            n=n,
            vocab_size=dimensions.vocab_size,
            seed=args.seed + n,
            device=device,
        )
        prefix_warmup_samples: list[dict[str, Any]] = []
        for block_index in range(args.warmups):
            prefix_measurement = _measure_prefix_prefill(
                model=model,
                prefix_ids=prefix_ids,
                device=device,
                cache_length=cache_ops["cache_sequence_length"],
                logit_kwargs=logit_kwargs,
            )
            prefix_measurement.sample["block_index"] = block_index
            prefix_warmup_samples.append(prefix_measurement.sample)
            prefix_measurement.result = None
            del prefix_measurement

        prefix_measured_samples: list[dict[str, Any]] = []
        prefix_cache: Any | None = None
        for block_index in range(args.repetitions):
            prefix_measurement = _measure_prefix_prefill(
                model=model,
                prefix_ids=prefix_ids,
                device=device,
                cache_length=cache_ops["cache_sequence_length"],
                logit_kwargs=logit_kwargs,
            )
            prefix_measurement.sample["block_index"] = block_index
            prefix_measured_samples.append(prefix_measurement.sample)
            next_prefix_cache = prefix_measurement.result
            prefix_measurement.result = None
            if prefix_cache is not None:
                del prefix_cache
            prefix_cache = next_prefix_cache
            del prefix_measurement
        if prefix_cache is None:
            raise RuntimeError("prefix prefill did not retain its final measured cache")

        prefix_prefill_key = f"N={n}"
        prefix_record = {
            "prefix_prefill_key": prefix_prefill_key,
            "n": n,
            "warmup_samples": prefix_warmup_samples,
            "measured_samples": prefix_measured_samples,
            "summary": _summarize_prefix_samples(
                prefix_measured_samples,
                resamples=args.bootstrap_resamples,
                seed=_stable_summary_seed(args.seed, prefix_prefill_key),
            ),
        }
        payload["prefix_prefills"] = [
            record
            for record in payload.get("prefix_prefills", [])
            if record.get("prefix_prefill_key") != prefix_prefill_key
        ]
        payload["prefix_prefills"].append(prefix_record)
        _write_json_atomic(args.output, payload)
        source_layers = _extract_prefix_layers(prefix_cache)

        for length in pending_lengths:
            case_key = _case_key(n, length)
            if length > n:
                case = {
                    "case_key": case_key,
                    "status": "infeasible",
                    "reason": "oracle source span length L exceeds existing context N",
                    "n": n,
                    "span_length": length,
                }
                payload["cases"].append(case)
                _write_json_atomic(args.output, payload)
                continue
            if n + length > max_position_embeddings:
                case = {
                    "case_key": case_key,
                    "status": "infeasible",
                    "reason": (
                        f"target length N+L={n + length} exceeds max_position_embeddings="
                        f"{max_position_embeddings}"
                    ),
                    "n": n,
                    "span_length": length,
                }
                payload["cases"].append(case)
                _write_json_atomic(args.output, payload)
                continue

            source_start = (n - length) // 2
            span_ids = prefix_ids[:, source_start : source_start + length]
            accounting = {
                method: workload_accounting(
                    method, n=n, span_length=length, dimensions=dimensions
                )
                for method in args.methods
            }
            operations: dict[
                str,
                tuple[
                    Callable[[Callable[[str], None]], Any],
                    Callable[[Any], None] | None,
                ],
            ] = {
                method: _make_method_operation(
                    method,
                    model=model,
                    prefix_ids=prefix_ids,
                    span_ids=span_ids,
                    prefix_cache=prefix_cache,
                    source_layers=source_layers,
                    source_start=source_start,
                    cache_ops=cache_ops,
                    logit_kwargs=logit_kwargs,
                )
                for method in args.methods
                if method != "ideal_b1"
            }
            case: dict[str, Any] = {
                "case_key": case_key,
                "status": "running",
                "n": n,
                "span_length": length,
                "source_start": source_start,
                "source_end": source_start + length,
                "target_start": n,
                "prefix_prefill_key": prefix_prefill_key,
                "workload_accounting": accounting,
                "warmup_samples": [],
                "measured_samples": [],
                "failures": [],
            }
            payload["cases"].append(case)
            _write_json_atomic(args.output, payload)

            active_methods = list(args.methods)
            warmup_orders = balanced_random_orders(
                active_methods,
                args.warmups,
                seed=_stable_summary_seed(args.seed, case_key, "warmup-order"),
            )
            for block_index, order in enumerate(warmup_orders):
                for order_index, method in enumerate(order):
                    if method not in active_methods:
                        continue
                    ideal_state: Any | None = None
                    try:
                        operation, validator, ideal_state = _operation_for_invocation(
                            method,
                            static_operations=operations,
                            model=model,
                            prefix_ids=prefix_ids,
                            span_ids=span_ids,
                            prefix_cache=prefix_cache,
                            source_layers=source_layers,
                            source_start=source_start,
                            cache_ops=cache_ops,
                            logit_kwargs=logit_kwargs,
                        )
                        timed = _timed_cuda_run(
                            operation,
                            device=device,
                            validator=validator,
                        )
                    except torch.OutOfMemoryError as exc:
                        torch.cuda.empty_cache()
                        failure = {
                            "stage": "warmup",
                            "block_index": block_index,
                            "method": method,
                            "type": "OutOfMemoryError",
                            "message": str(exc),
                        }
                        case["failures"].append(failure)
                        active_methods.remove(method)
                        if not args.continue_on_oom:
                            raise
                        continue
                    sample = timed.sample
                    sample.update(
                        {
                            "block_index": block_index,
                            "order_index": order_index,
                            "method": method,
                        }
                    )
                    _record_phase_aggregate_fields(sample, method=method)
                    _record_bandwidth_fields(
                        sample,
                        accounting[method],
                        peak_hbm_bandwidth_gbps=args.peak_hbm_bandwidth_gbps,
                    )
                    case["warmup_samples"].append(sample)
                    del operation, validator, ideal_state

            measured_orders = balanced_random_orders(
                active_methods,
                args.repetitions,
                seed=_stable_summary_seed(args.seed, case_key, "measured-order"),
            )
            for block_index, order in enumerate(measured_orders):
                for order_index, method in enumerate(order):
                    if method not in active_methods:
                        continue
                    ideal_state = None
                    try:
                        operation, validator, ideal_state = _operation_for_invocation(
                            method,
                            static_operations=operations,
                            model=model,
                            prefix_ids=prefix_ids,
                            span_ids=span_ids,
                            prefix_cache=prefix_cache,
                            source_layers=source_layers,
                            source_start=source_start,
                            cache_ops=cache_ops,
                            logit_kwargs=logit_kwargs,
                        )
                        timed = _timed_cuda_run(
                            operation,
                            device=device,
                            validator=validator,
                        )
                    except torch.OutOfMemoryError as exc:
                        torch.cuda.empty_cache()
                        failure = {
                            "stage": "measured",
                            "block_index": block_index,
                            "method": method,
                            "type": "OutOfMemoryError",
                            "message": str(exc),
                        }
                        case["failures"].append(failure)
                        active_methods.remove(method)
                        if not args.continue_on_oom:
                            raise
                        continue
                    sample = timed.sample
                    sample.update(
                        {
                            "block_index": block_index,
                            "order_index": order_index,
                            "method": method,
                        }
                    )
                    _record_phase_aggregate_fields(sample, method=method)
                    _record_bandwidth_fields(
                        sample,
                        accounting[method],
                        peak_hbm_bandwidth_gbps=args.peak_hbm_bandwidth_gbps,
                    )
                    case["measured_samples"].append(sample)
                    del operation, validator, ideal_state

                # Preserve complete raw blocks during a long run.
                _write_json_atomic(args.output, payload)

            case["summary"] = {
                method: _summarize_method_samples(
                    [
                        sample
                        for sample in case["measured_samples"]
                        if sample["method"] == method
                    ],
                    resamples=args.bootstrap_resamples,
                    seed=args.seed,
                    method=method,
                )
                for method in args.methods
            }
            if (
                "ideal_b1" in args.methods
                and "pf" in args.methods
                and case["summary"]["ideal_b1"].get("count", 0) > 0
                and case["summary"]["pf"].get("count", 0) > 0
            ):
                ideal_median = float(
                    case["summary"]["ideal_b1"]["metrics"][
                        "execution_only_cuda_ms"
                    ]["median"]
                )
                pf_median = float(
                    case["summary"]["pf"]["metrics"]["execution_only_cuda_ms"][
                        "median"
                    ]
                )
                case["ideal_b1_vs_pf_falsifier"] = {
                    "ideal_b1_execution_median_ms": ideal_median,
                    "pf_execution_median_ms": pf_median,
                    "ideal_b1_over_pf": ideal_median / pf_median,
                    "ideal_b1_not_faster_than_pf": ideal_median >= pf_median,
                    "interpretation": (
                        "when true, any TX-B1 path that must additionally map or materialize state cannot beat PF in this case"
                    ),
                }
            case["status"] = "complete" if not case["failures"] else "complete_with_failures"
            _write_json_atomic(args.output, payload)
            del operations, span_ids

        del source_layers, prefix_cache, prefix_ids
        gc.collect()
        torch.cuda.empty_cache()

    payload["status"] = "complete"
    payload["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    _write_json_atomic(args.output, payload)
    print(json.dumps({"output": str(args.output), "status": "complete"}))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/models/qwen2.5-1.5b-base.yaml",
    )
    parser.add_argument(
        "--model-root",
        type=Path,
        default=PROJECT_ROOT / "artifacts/models/qwen2.5-1.5b-base",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results/raw/remote/e1/oracle_benchmark.json",
    )
    parser.add_argument("--n-values", nargs="+", type=_positive_int, default=DEFAULT_N_VALUES)
    parser.add_argument("--l-values", nargs="+", type=_positive_int, default=DEFAULT_L_VALUES)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--warmups", type=_positive_int, default=DEFAULT_WARMUPS)
    parser.add_argument("--repetitions", type=_positive_int, default=DEFAULT_REPETITIONS)
    parser.add_argument(
        "--bootstrap-resamples",
        type=_positive_int,
        default=DEFAULT_BOOTSTRAP_RESAMPLES,
    )
    parser.add_argument("--seed", type=int, default=20260720)
    parser.add_argument("--peak-hbm-bandwidth-gbps", type=float)
    parser.add_argument(
        "--allow-short-run",
        action="store_true",
        help="permit non-reportable warmup/repetition counts for smoke testing",
    )
    parser.add_argument("--continue-on-oom", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
