from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import pytest
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = PROJECT_ROOT / "experiments" / "optimized_backend_robustness"
sys.path.insert(0, str(EXPERIMENT_DIR))

import analyze_sdpa_robustness as analysis  # noqa: E402
import run_sdpa_robustness as formal  # noqa: E402


def fake_manifest() -> dict:
    samples = []
    for index in range(90):
        token_hashes = {
            name: hashlib.sha256(f"{index}:{name}".encode()).hexdigest()
            for name in ("A", "B", "C", "bridge", "target_prefix")
        }
        samples.append(
            {
                "sample_id": f"sample-{index:03d}",
                "global_index": index,
                "content_seed": (11, 23, 47)[index // 30],
                "regimes": {
                    formal.PRIMARY_REGIME: {
                        "n": 2048,
                        "l": 512,
                        "b": 64,
                        "token_hashes": token_hashes,
                    }
                },
            }
        )
    return {"samples": samples}


def test_formal_case_plan_is_deterministic_and_globally_balanced() -> None:
    first = formal.build_case_plan(fake_manifest())
    second = formal.build_case_plan(fake_manifest())
    assert first == second
    assert len(first) == 90
    assert [row["global_index"] for row in first] == list(range(90))
    first_method_counts = {method: 0 for method in formal.METHODS}
    for row in first:
        assert len(row["repeat_method_orders"]) == 3
        assert row["repeat_method_orders"][1] == list(
            reversed(row["repeat_method_orders"][0])
        )
        assert row["repeat_method_orders"][2] == row["repeat_method_orders"][0]
        for order in row["repeat_method_orders"]:
            first_method_counts[order[0]] += 1
    assert first_method_counts == {"pf": 135, "tx_b1": 135}


def test_warmup_schedule_alternates_and_has_ten_paired_blocks() -> None:
    orders = formal.warmup_orders()
    assert len(orders) == 10
    assert orders[0] == ["pf", "tx_b1"]
    assert orders[1] == ["tx_b1", "pf"]
    assert sum(order[0] == "pf" for order in orders) == 5
    assert sum(order[0] == "tx_b1" for order in orders) == 5


def test_append_only_jsonl_roundtrip_and_tamper_rejection(tmp_path: Path) -> None:
    path = tmp_path / "cases.jsonl"
    first_hash = formal.append_jsonl(path, {"case_id": "a", "value": 1})
    second_hash = formal.append_jsonl(path, {"case_id": "b", "value": 2})
    records = formal.load_jsonl(path)
    assert [record["case_id"] for record in records] == ["a", "b"]
    assert records[0]["canonical_payload_sha256_without_this_field"] == first_hash
    assert records[1]["canonical_payload_sha256_without_this_field"] == second_hash

    lines = path.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[1])
    tampered["value"] = 3
    lines[1] = json.dumps(tampered, sort_keys=True, separators=(",", ":"))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="canonical hash mismatch"):
        formal.load_jsonl(path)


def test_resume_rejects_identity_only_record_without_endpoint_hash_evidence() -> None:
    plan = formal.build_case_plan(fake_manifest())
    expected = plan[0]
    record = {
        "schema_version": formal.SCHEMA_VERSION,
        "status": "complete",
        "case_id": expected["case_id"],
        "sample_id": expected["sample_id"],
        "global_index": expected["global_index"],
        "content_seed": expected["content_seed"],
        "n": formal.N_TOKENS,
        "l": formal.L_TOKENS,
        "h": formal.CONTINUATION_TOKENS,
        "run_fingerprint": "fingerprint",
        "attention_implementation": formal.ATTENTION_BACKEND,
        "repeat_method_orders": expected["repeat_method_orders"],
        "token_hashes": expected["token_hashes"],
        "contains_token_id_arrays": False,
        "contains_decoded_text": False,
    }
    with pytest.raises(RuntimeError, match="endpoint controls"):
        formal.validate_existing_prefix([record], plan, run_fingerprint="fingerprint")


def test_timing_record_preserves_all_phases_and_uses_a3_token_hash() -> None:
    generated = torch.arange(64, dtype=torch.long).reshape(1, 64)
    sample = {
        "phase_cuda_ms": {
            "prefix_cache_clone": 1.0,
            "parallel_model_forward": 3.0,
            "greedy_continuation_64": 6.0,
        },
        "cuda_end_to_end_ms": 10.0,
        "host_wall_ms": 10.5,
        "host_minus_cuda_ms": 0.5,
        "peak_incremental_allocated_bytes": 100,
        "peak_incremental_reserved_bytes": 200,
    }
    record = formal.timed_sample_record(
        sample,
        method="pf",
        repeat_index=0,
        order_index=0,
        endpoint_cache_length=2623,
        generated=generated,
    )
    assert record["replay_completion_cuda_ms"] == pytest.approx(4.0)
    assert record["task_completion_cuda_ms"] == pytest.approx(10.0)
    assert record["phase_cuda_ms"] == sample["phase_cuda_ms"]
    expected = formal.canonical_sha256(list(range(64)))
    assert record["generated_sha256"] == expected
    bad = dict(sample)
    bad["phase_cuda_ms"] = {"operation": 10.0}
    with pytest.raises(RuntimeError, match="emitted phase set"):
        formal.timed_sample_record(
            bad,
            method="pf",
            repeat_index=0,
            order_index=0,
            endpoint_cache_length=2623,
            generated=generated,
        )


def test_timing_hash_controls_require_three_stable_repeats() -> None:
    digest = hashlib.sha256(b"stable").hexdigest()
    timings = [
        {"method": method, "generated_sha256": digest}
        for method in formal.METHODS
        for _ in range(3)
    ]
    continuation = {method: {"greedy_sha256": digest} for method in formal.METHODS}
    controls = formal.verify_timing_hash_controls(timings, continuation)
    assert controls["all_passed"] is True

    timings[-1] = {"method": "tx_b1", "generated_sha256": "0" * 64}
    failed = formal.verify_timing_hash_controls(timings, continuation)
    assert failed["all_passed"] is False


def test_eligibility_receipt_validator_binds_hash_and_pass(
    monkeypatch, tmp_path: Path
) -> None:
    payload = {
        "status": "complete",
        "decision": {
            "decision": "ELIGIBLE_FOR_FORMAL_SDPA_ROBUSTNESS",
            "formal_timing_permitted": True,
            "pf_fused_non_math_dispatch_passed": True,
        },
        "candidate": {
            "attention_implementation_loaded": "sdpa",
            "torch_compile": False,
            "cuda_graph_capture": False,
            "batch_size": 1,
        },
    }
    payload["canonical_payload_sha256_without_this_field"] = formal.canonical_sha256(
        payload
    )
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    monkeypatch.setattr(
        formal, "EXPECTED_ELIGIBILITY_RECEIPT_SHA256", canonicalized_sha256_file(path)
    )
    assert formal.validate_eligibility_receipt(path)["status"] == "complete"
    payload["candidate"]["batch_size"] = 2
    path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    monkeypatch.setattr(
        formal, "EXPECTED_ELIGIBILITY_RECEIPT_SHA256", canonicalized_sha256_file(path)
    )
    with pytest.raises(RuntimeError, match="canonical hash mismatch"):
        formal.validate_eligibility_receipt(path)


def test_formal_freeze_binds_stage_and_rejects_tampering(
    monkeypatch, tmp_path: Path
) -> None:
    assert formal.validate_formal_freeze(formal.FORMAL_FREEZE_PATH)["status"] == "frozen"

    freeze = tmp_path / "FORMAL_FREEZE.json"
    protocol_sha = canonicalized_sha256_file(formal.FORMAL_PROTOCOL_PATH)
    monkeypatch.setattr(formal, "EXPECTED_FORMAL_PROTOCOL_SHA256", protocol_sha)
    payload = {
        "schema_version": formal.FREEZE_SCHEMA_VERSION,
        "status": "frozen",
        "protocol_sha256": protocol_sha,
        "bound_sha256": {
            name: canonicalized_sha256_file(path)
            for name, path in formal.formal_binding_paths().items()
        },
    }
    payload["canonical_payload_sha256_without_this_field"] = formal.canonical_sha256(
        payload
    )
    freeze.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    assert formal.validate_formal_freeze(freeze)["status"] == "frozen"
    payload["bound_sha256"]["formal_tests"] = "0" * 64
    payload["canonical_payload_sha256_without_this_field"] = formal.canonical_sha256(
        {
            k: v
            for k, v in payload.items()
            if k != "canonical_payload_sha256_without_this_field"
        }
    )
    freeze.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="does not bind"):
        formal.validate_formal_freeze(freeze)


def test_eligibility_provenance_rejects_shared_dependency_drift(
    tmp_path: Path,
) -> None:
    driver = tmp_path / "driver.py"
    manifest = tmp_path / "manifest.json"
    driver.write_text("before\n", encoding="utf-8")
    manifest.write_text("{}\n", encoding="utf-8")
    paths = {"eligibility_driver": driver, "sample_manifest": manifest}
    receipt = {
        "provenance_sha256": {
            name: canonicalized_sha256_file(path) for name, path in paths.items()
        }
    }
    assert (
        formal.validate_eligibility_provenance(receipt, paths)
        == receipt["provenance_sha256"]
    )
    driver.write_text("after\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="drift detected"):
        formal.validate_eligibility_provenance(receipt, paths)


def test_environment_validator_rejects_eligibility_runtime_drift(
    monkeypatch,
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    physical = {
        "physical_index": 1,
        "uuid": "GPU-test",
        "name": "test-gpu",
        "memory_total_mib": 96_000,
    }
    runtime = {
        "host": platform.node(),
        "python": sys.version.replace("\n", " "),
        "torch": str(torch.__version__),
        "transformers": formal.transformers.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "logical_cuda_device_count": 1,
        "logical_device_name": physical["name"],
        "sdpa_flags": formal.current_sdpa_flags(),
        "physical_gpu": dict(physical),
    }
    receipt = {
        "runtime": runtime,
        "candidate": {
            "dtype": "torch.bfloat16",
            "tf32_allowed": False,
            "attention_implementation_loaded": "sdpa",
        },
    }
    assert formal.validate_environment_against_eligibility(
        receipt, visible_device_count=1, physical_gpu=physical
    )["torch"] == str(torch.__version__)
    receipt["runtime"]["torch"] = "drifted"
    with pytest.raises(RuntimeError, match="runtime differs"):
        formal.validate_environment_against_eligibility(
            receipt, visible_device_count=1, physical_gpu=physical
        )


def test_top1_and_em_hash_logic_rejects_internal_contradictions() -> None:
    analysis.validate_top1_relationships(
        [True, False], [True, True], [True, False], name="valid"
    )
    with pytest.raises(RuntimeError, match="contradiction"):
        analysis.validate_top1_relationships([True], [False], [True], name="invalid")
    analysis.validate_em_hash_equivalence(True, "a" * 64, "a" * 64, name="valid")
    with pytest.raises(RuntimeError, match="sequence hashes"):
        analysis.validate_em_hash_equivalence(True, "a" * 64, "b" * 64, name="invalid")


def test_analyzer_binds_full_manifest_contract() -> None:
    plan = formal.build_case_plan(fake_manifest())
    provenance = {"sample_manifest": "a" * 64, "formal_runner": "b" * 64}
    payload = formal.build_run_manifest_payload(
        plan=plan,
        provenance=provenance,
        sample_manifest_sha256=provenance["sample_manifest"],
        eligibility_receipt_sha256=formal.EXPECTED_ELIGIBILITY_RECEIPT_SHA256,
        formal_protocol_sha256=formal.EXPECTED_FORMAL_PROTOCOL_SHA256,
        formal_freeze_sha256="c" * 64,
        physical_gpu_uuid="GPU-test",
    )
    assert (
        analysis.validate_run_manifest(
            payload,
            expected_plan=plan,
            expected_provenance=provenance,
            formal_freeze_sha256="c" * 64,
            expected_gpu_uuid="GPU-test",
        )
        == plan
    )
    payload["repeat_order_seed"] += 1
    with pytest.raises(RuntimeError, match="repeat_order_seed"):
        analysis.validate_run_manifest(
            payload,
            expected_plan=plan,
            expected_provenance=provenance,
            formal_freeze_sha256="c" * 64,
            expected_gpu_uuid="GPU-test",
        )


def synthetic_flat_rows(*, tx_accuracy: float = 0.98) -> list[dict]:
    rows = []
    plan = formal.build_case_plan(fake_manifest())
    for index in range(90):
        pf_replay = 12.0 + 0.01 * index
        tx_replay = 10.0 + 0.01 * index
        pf_task = 102.0 + 0.01 * index
        tx_task = 100.0 + 0.01 * index
        row = {
            "case_id": f"case-{index:03d}",
            "global_index": index,
            "content_seed": (11, 23, 47)[index // 30],
            "repeat_method_orders": plan[index]["repeat_method_orders"],
            "pf_accuracy": 0.99,
            "tx_accuracy": tx_accuracy,
            "tx_minus_pf_accuracy": tx_accuracy - 0.99,
            "pf_nll": 1.0,
            "tx_nll": 1.1,
            "kl_pf_to_tx": 0.1,
            "js": 0.05,
            "tv": 0.1,
            "top1_agreement": 0.99,
            "immediate_top1_agreement": 1.0,
            "greedy_token_agreement": 0.98,
            "greedy_em64": 0.96,
            "pf_replay_completion_cuda_ms": pf_replay,
            "tx_b1_replay_completion_cuda_ms": tx_replay,
            "pf_minus_tx_replay_cuda_ms": pf_replay - tx_replay,
            "pf_task_completion_cuda_ms": pf_task,
            "tx_b1_task_completion_cuda_ms": tx_task,
            "pf_minus_tx_task_cuda_ms": pf_task - tx_task,
            "pf_task_completion_host_wall_ms": pf_task + 0.5,
            "tx_b1_task_completion_host_wall_ms": tx_task + 0.5,
            "pf_minus_tx_task_host_ms": pf_task - tx_task,
            "pf_peak_incremental_allocated_bytes": 1000.0,
            "tx_b1_peak_incremental_allocated_bytes": 900.0,
            "pf_minus_tx_peak_incremental_allocated_bytes": 100.0,
            "pf_peak_incremental_reserved_bytes": 2000.0,
            "tx_b1_peak_incremental_reserved_bytes": 1900.0,
            "pf_minus_tx_peak_incremental_reserved_bytes": 100.0,
            "pf_over_tx_replay_casewise_ratio": pf_replay / tx_replay,
            "pf_over_tx_task_casewise_ratio": pf_task / tx_task,
        }
        for method in formal.METHODS:
            row[f"{method}_replay_completion_cuda_ms_repeat_std"] = 0.1
            row[f"{method}_task_completion_cuda_ms_repeat_std"] = 0.2
        rows.append(row)
    return rows


def test_analysis_uses_ratio_of_case_means_and_reports_casewise_ratios() -> None:
    rows = synthetic_flat_rows()
    result = analysis.summarize_rows(rows)
    expected_replay = sum(row["pf_replay_completion_cuda_ms"] for row in rows) / sum(
        row["tx_b1_replay_completion_cuda_ms"] for row in rows
    )
    expected_task = sum(row["pf_task_completion_cuda_ms"] for row in rows) / sum(
        row["tx_b1_task_completion_cuda_ms"] for row in rows
    )
    assert result["replay_pf_over_tx_ratio_of_means"][
        "ratio_of_means"
    ] == pytest.approx(expected_replay)
    assert result["task_pf_over_tx_ratio_of_means"]["ratio_of_means"] == pytest.approx(
        expected_task
    )
    assert len(result["casewise_ratios"]) == 90
    assert result["quality_gate"]["passed"] is True
    assert result["task_speed_gate"]["passed"] is True
    assert result["joint_contract_passed"] is True
    assert result["order_balance"]["overall_first"] == {"pf": 135, "tx_b1": 135}
    assert "secondary_host_task_pf_over_tx_ratio_of_means" in result


def test_analysis_joint_contract_fails_large_quality_loss() -> None:
    result = analysis.summarize_rows(synthetic_flat_rows(tx_accuracy=0.70))
    assert result["quality_gate"]["passed"] is False
    assert result["task_speed_gate"]["passed"] is True
    assert result["joint_contract_passed"] is False


def test_formal_protocol_freeze_state_and_backend_are_explicit() -> None:
    protocol = (EXPERIMENT_DIR / "FORMAL_PROTOCOL.md").read_text(encoding="utf-8")
    driver = (EXPERIMENT_DIR / "run_sdpa_robustness.py").read_text(encoding="utf-8")
    assert "Execution remains disabled" in protocol
    assert "No post-outcome alternate" in protocol
    if formal.is_sha256(formal.EXPECTED_FORMAL_PROTOCOL_SHA256):
        assert (
            formal.validate_formal_freeze(formal.FORMAL_FREEZE_PATH)["status"]
            == "frozen"
        )
    else:
        assert formal.EXPECTED_FORMAL_PROTOCOL_SHA256.startswith("UNFROZEN_")
    assert "backend_fallback_permitted" in driver
    assert formal.ATTENTION_BACKEND == "sdpa"
    assert formal.PHYSICAL_GPU_INDEX == 1
