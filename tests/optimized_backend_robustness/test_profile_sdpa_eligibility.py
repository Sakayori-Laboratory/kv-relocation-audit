from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import importlib.util
import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as torch_functional


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = (
    PROJECT_ROOT
    / "experiments"
    / "optimized_backend_robustness"
    / "profile_sdpa_eligibility.py"
)
SPEC = importlib.util.spec_from_file_location("profile_sdpa_eligibility", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
eligibility = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(eligibility)


def fused_profile() -> dict:
    return {
        "dispatch": {
            "fused_non_math_operator_pass": True,
        },
        "sdpa_signatures": {
            "shape_control_passed": True,
        },
    }


def passing_controls() -> dict[str, dict[str, bool]]:
    return {
        label: {"passed": True} for label in ("pf_replay", "tx_boundary", "decode_one")
    }


def test_dispatch_classifier_requires_explicit_fused_operator() -> None:
    generic = eligibility.classify_attention_dispatch(
        ["aten::scaled_dot_product_attention"], ["some_kernel"]
    )
    assert generic["fused_non_math_operator_pass"] is False

    fused = eligibility.classify_attention_dispatch(
        [
            "aten::scaled_dot_product_attention",
            "aten::_scaled_dot_product_flash_attention",
        ],
        ["flash_fwd_kernel"],
    )
    assert fused["fused_non_math_operator_pass"] is True
    assert fused["has_fused_operator"] is True
    assert fused["has_math_operator"] is False


def test_sdpa_capture_records_signature_and_restores_function() -> None:
    original = torch_functional.scaled_dot_product_attention
    query = torch.randn(1, 2, 3, 4)
    key = torch.randn(1, 2, 3, 4)
    value = torch.randn(1, 2, 3, 4)
    with eligibility.capture_sdpa_calls() as records:
        result = torch_functional.scaled_dot_product_attention(query, key, value)
    assert result.shape == query.shape
    assert torch_functional.scaled_dot_product_attention is original
    assert len(records) == 1
    assert records[0]["query_shape"] == [1, 2, 3, 4]
    assert records[0]["mask_shape"] is None
    assert records[0]["device_type"] == "cpu"


def test_dispatch_classifier_rejects_mixed_math_dispatch() -> None:
    mixed = eligibility.classify_attention_dispatch(
        [
            "aten::_scaled_dot_product_flash_attention",
            "aten::_scaled_dot_product_attention_math",
        ],
        ["flash_fwd_kernel"],
    )
    assert mixed["has_fused_operator"] is True
    assert mixed["has_math_operator"] is True
    assert mixed["fused_non_math_operator_pass"] is False


def test_signature_summary_checks_layers_shapes_mask_and_dtype() -> None:
    record = {
        "query_shape": [1, 32, 512, 64],
        "key_shape": [1, 32, 2560, 64],
        "value_shape": [1, 32, 2560, 64],
        "mask_shape": [1, 1, 512, 2560],
        "mask_dtype": "torch.bool",
        "query_dtype": "torch.bfloat16",
        "device_type": "cuda",
        "dropout_p": 0.0,
        "is_causal": False,
        "scale": None,
        "enable_gqa": False,
    }
    summary = eligibility.summarize_sdpa_signatures(
        [record] * 24,
        expected_layers=24,
        expected_query_length=512,
        expected_key_length=2560,
        expected_mask_shape=(1, 1, 512, 2560),
    )
    assert summary["shape_control_passed"] is True
    assert summary["call_count"] == 24
    assert summary["unique_signatures"][0]["count"] == 24

    bad = eligibility.summarize_sdpa_signatures(
        [record] * 23,
        expected_layers=24,
        expected_query_length=512,
        expected_key_length=2560,
        expected_mask_shape=(1, 1, 512, 2560),
    )
    assert bad["shape_control_passed"] is False

    wrong_mask_dtype = dict(record)
    wrong_mask_dtype["mask_dtype"] = "torch.float32"
    bad_mask = eligibility.summarize_sdpa_signatures(
        [wrong_mask_dtype] * 24,
        expected_layers=24,
        expected_query_length=512,
        expected_key_length=2560,
        expected_mask_shape=(1, 1, 512, 2560),
    )
    assert bad_mask["shape_control_passed"] is False


def test_gate_allows_only_predeclared_sdpa_with_fused_pf() -> None:
    profiles = {
        label: fused_profile() for label in ("pf_replay", "tx_boundary", "decode_one")
    }
    decision = eligibility.evaluate_eligibility(
        profiles,
        passing_controls(),
        loaded_attention_backend="sdpa",
        runtime_contract_passed=True,
    )
    assert decision["decision"] == "ELIGIBLE_FOR_FORMAL_SDPA_ROBUSTNESS"
    assert decision["formal_timing_permitted"] is True
    assert decision["backend_fallback_permitted"] is False


def test_gate_stops_on_pf_math_dispatch_without_trying_fallback() -> None:
    profiles = {
        label: fused_profile() for label in ("pf_replay", "tx_boundary", "decode_one")
    }
    profiles["pf_replay"] = {
        "dispatch": {"fused_non_math_operator_pass": False},
        "sdpa_signatures": {"shape_control_passed": True},
    }
    decision = eligibility.evaluate_eligibility(
        profiles,
        passing_controls(),
        loaded_attention_backend="sdpa",
        runtime_contract_passed=True,
    )
    assert decision["decision"] == "STOP_NO_FUSED_PF_DISPATCH"
    assert decision["formal_timing_permitted"] is False
    assert decision["backend_fallback_permitted"] is False


def test_gate_stops_on_endpoint_control_failure() -> None:
    profiles = {
        label: fused_profile() for label in ("pf_replay", "tx_boundary", "decode_one")
    }
    controls = passing_controls()
    controls["tx_boundary"] = {"passed": False}
    decision = eligibility.evaluate_eligibility(
        profiles,
        controls,
        loaded_attention_backend="sdpa",
        runtime_contract_passed=True,
    )
    assert decision["decision"] == "STOP_CONTROL_FAILURE"
    assert decision["formal_timing_permitted"] is False


def test_runtime_contract_accepts_only_physical_gpu_one() -> None:
    eligibility.validate_runtime_contract("1", visible_device_count=1)
    with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES=1"):
        eligibility.validate_runtime_contract("0", visible_device_count=1)
    with pytest.raises(RuntimeError, match="exactly one"):
        eligibility.validate_runtime_contract("1", visible_device_count=2)


def test_atomic_receipt_is_append_only(tmp_path: Path) -> None:
    path = tmp_path / "receipt.json"
    eligibility.atomic_create_json(path, {"status": "first"})
    assert json.loads(path.read_text(encoding="utf-8")) == {"status": "first"}
    with pytest.raises(FileExistsError):
        eligibility.atomic_create_json(path, {"status": "second"})
    assert json.loads(path.read_text(encoding="utf-8")) == {"status": "first"}


def test_protocol_has_single_backend() -> None:
    protocol = (
        PROJECT_ROOT
        / "experiments"
        / "optimized_backend_robustness"
        / "PROTOCOL.md"
    ).read_text(encoding="utf-8")
    assert eligibility.ATTENTION_BACKEND == "sdpa"
    assert eligibility.PHYSICAL_GPU_INDEX == 1
    assert "No other backend is eligible" in protocol
    assert "frozen on 2026-07-21" in protocol
    assert canonicalized_sha256_file(eligibility.PROTOCOL_PATH) == eligibility.PROTOCOL_SHA256
    eligibility.verify_frozen_protocol()
