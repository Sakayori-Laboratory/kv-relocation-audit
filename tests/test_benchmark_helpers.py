from __future__ import annotations

import pytest

from experiments.e1_oracle_benchmark import (
    ModelDimensions,
    balanced_random_orders,
    bootstrap_timing_summary,
    estimate_dense_forward_flops,
    _record_phase_aggregate_fields,
    workload_accounting,
)


def dimensions() -> ModelDimensions:
    return ModelDimensions(
        layers=2,
        hidden_size=32,
        intermediate_size=64,
        attention_heads=4,
        kv_heads=2,
        head_dim=8,
        vocab_size=128,
        dtype_bytes=2,
        parameter_bytes=10_000,
    )


def test_balanced_random_orders_are_seeded_complete_blocks() -> None:
    methods = ("ar", "pf", "tx_map", "tx_b1", "full")
    first = balanced_random_orders(methods, 12, seed=91)
    second = balanced_random_orders(methods, 12, seed=91)
    assert first == second
    assert len(first) == 12
    assert all(sorted(order) == sorted(methods) for order in first)
    assert len({tuple(order) for order in first}) > 1


def test_bootstrap_summary_reports_expected_point_statistics() -> None:
    result = bootstrap_timing_summary([1.0, 2.0, 3.0, 4.0], resamples=2_000, seed=7)
    assert result["count"] == 4
    assert result["median"] == 2.5
    assert result["p95"] == pytest.approx(3.85)
    assert result["bootstrap_median_ci95_low"] <= result["median"]
    assert result["bootstrap_median_ci95_high"] >= result["median"]


def test_workload_accounting_exposes_cache_copy_and_nonconstant_span_work() -> None:
    dims = dimensions()
    assert dims.kv_bytes_per_token == 2 * 2 * 2 * 8 * 2

    short = workload_accounting("tx_map", n=128, span_length=4, dimensions=dims)
    long = workload_accounting("tx_map", n=128, span_length=8, dimensions=dims)
    assert long["minimum_useful_kv_bytes_end_to_end"] == 2 * short[
        "minimum_useful_kv_bytes_end_to_end"
    ]
    assert long["estimated_rope_transform_flops"] == 2 * short[
        "estimated_rope_transform_flops"
    ]

    pf = workload_accounting("pf", n=128, span_length=8, dimensions=dims)
    assert pf["minimum_useful_kv_bytes_by_phase"]["prefix_cache_clone"] == (
        2 * 128 * dims.kv_bytes_per_token
    )
    assert pf["model_forward_calls"] == 1

    ar = workload_accounting("ar", n=128, span_length=8, dimensions=dims)
    assert ar["model_forward_calls"] == 8
    assert ar["estimated_dense_model_flops"] > pf["estimated_dense_model_flops"]

    ideal = workload_accounting(
        "ideal_b1", n=128, span_length=8, dimensions=dims
    )
    assert ideal["model_forward_calls"] == 1
    assert list(ideal["minimum_useful_kv_bytes_by_phase"]) == [
        "oracle_boundary_model_forward"
    ]
    assert ideal["estimated_dense_model_flops"] < pf["estimated_dense_model_flops"]


def test_dense_flop_estimate_validates_shapes_and_scales_with_context() -> None:
    dims = dimensions()
    short = estimate_dense_forward_flops(
        dims, query_tokens=4, attended_tokens=64
    )
    long = estimate_dense_forward_flops(
        dims, query_tokens=4, attended_tokens=128
    )
    assert long > short > 0
    with pytest.raises(ValueError, match="cannot exceed"):
        estimate_dense_forward_flops(dims, query_tokens=5, attended_tokens=4)


def test_execution_only_excludes_clone_but_txb1_charges_concat() -> None:
    sample = {
        "cuda_end_to_end_ms": 11.0,
        "phase_cuda_ms": {
            "rope_coefficients": 1.0,
            "position_map_and_value_copy": 2.0,
            "prefix_cache_clone": 3.0,
            "cache_concat": 4.0,
            "boundary_model_forward": 1.0,
        },
    }
    _record_phase_aggregate_fields(sample, method="tx_b1")
    assert sample["execution_only_cuda_ms"] == 8.0
    assert sample["cache_clone_cuda_ms"] == 3.0
    assert sample["cache_concat_cuda_ms"] == 4.0
    assert sample["cache_materialization_cuda_ms"] == 9.0
