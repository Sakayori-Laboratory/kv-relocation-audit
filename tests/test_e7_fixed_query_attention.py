from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

import e7_fixed_query_attention as e7  # noqa: E402


def _attention() -> dict[str, list[float]]:
    js = [0.001] * e7.EXPECTED_QUERY_HEADS
    return {
        "full_js_nats_by_head": js,
        "full_js_over_ln2_by_head": [value / math.log(2.0) for value in js],
        "full_tv_by_head": [0.02] * e7.EXPECTED_QUERY_HEADS,
        "mapped_gold_mass_by_head": [0.2] * e7.EXPECTED_QUERY_HEADS,
        "mapped_raw_mass_by_head": [0.19] * e7.EXPECTED_QUERY_HEADS,
        "mapped_abs_mass_delta_by_head": [0.01] * e7.EXPECTED_QUERY_HEADS,
        "mapped_conditional_js_nats_by_head": [0.002] * e7.EXPECTED_QUERY_HEADS,
    }


def _effects() -> dict[str, float]:
    gold, delta_k, delta_v, interaction, joint = 1.0, 0.1, 0.2, 0.03, 0.22
    return {
        "gold_output_l2": gold,
        "delta_k_l2": delta_k,
        "delta_v_l2": delta_v,
        "delta_interaction_l2": interaction,
        "delta_joint_l2": joint,
        "delta_k_relative_to_gold_output": delta_k / gold,
        "delta_v_relative_to_gold_output": delta_v / gold,
        "delta_interaction_relative_to_gold_output": interaction / gold,
        "delta_joint_relative_to_gold_output": joint / gold,
        "log_v_to_k_l2_ratio": math.log(
            (delta_v + e7.EPSILON) / (delta_k + e7.EPSILON)
        ),
        "decomposition_residual_l2": 0.0,
        "decomposition_residual_relative_to_joint": 0.0,
    }


def _anchor(role: str) -> dict[str, object]:
    return {
        "role": role,
        "layers": [
            {
                "layer": layer,
                "attention": _attention(),
                "effects": _effects(),
                "correctness": {
                    "manual_natural_attention_weights_exact": True,
                    "manual_natural_projected_output_exact": True,
                    "probabilities_finite_nonnegative_normalized": True,
                    "decomposition_residual_within_tolerance": True,
                },
            }
            for layer in range(e7.EXPECTED_LAYERS)
        ],
    }


def _tensor_error() -> dict[str, object]:
    return {
        "shape": [1, e7.EXPECTED_KV_HEADS, e7.MAPPED_TOKENS, e7.EXPECTED_HEAD_DIM],
        "dtype": "torch.bfloat16",
        "max_abs": 0.1,
        "mean_abs": 0.01,
        "relative_l2": 0.02,
        "actual_finite": True,
        "expected_finite": True,
    }


def _synthetic_case(
    entry: dict[str, object], fingerprint: str, shard: int
) -> dict[str, object]:
    parent_path = PROJECT_ROOT / str(entry["e5_case"]["path"])
    parent = json.loads(parent_path.read_text(encoding="utf-8"))
    raw = parent["paths"]["tx_raw"]
    logits_hash = e7.canonical_sha256(raw["boundary_logits_vs_pf_split"])
    cache_hash = e7.canonical_sha256(raw["boundary_cache_vs_pf_split"])
    aggregate_gates = {
        "manual_natural_attention_weights_exact_all_layers": True,
        "manual_natural_projected_output_exact_all_layers": True,
        "probabilities_finite_nonnegative_normalized_all_layers": True,
        "decomposition_residual_within_tolerance_all_layers": True,
    }
    return {
        "schema_version": e7.CASE_SCHEMA_VERSION,
        "status": "complete",
        "case_id": entry["case_id"],
        "sample_id": entry["sample_id"],
        "global_index": entry["global_index"],
        "content_seed": entry["content_seed"],
        "regime": e7.PRIMARY_REGIME,
        "n": e7.N_TOKENS,
        "l": e7.L_TOKENS,
        "mapped_tokens": e7.MAPPED_TOKENS,
        "boundary_position": e7.BOUNDARY_POSITION,
        "run_fingerprint": fingerprint,
        "protocol_sha256": e7.PROTOCOL_SHA256,
        "shard": {"index": shard, "count": e7.NUM_SHARDS},
        "token_hashes": entry["token_hashes"],
        "e5_case": entry["e5_case"],
        "designed_after_e6_outcomes_known": True,
        "axes_selected_after_e5_component_outcome": True,
        "conditional_same_case_mechanistic_followup": True,
        "selection_adjusted_confirmatory_inference": False,
        "e6_outcomes_used_to_select_layers_heads_cases_or_metrics": False,
        "fixed_query_local_operator_diagnostic_not_a_model_path_or_repair": True,
        "query_anchor_order": list(e7.QUERY_ANCHORS),
        "mapped_state_errors": [
            {"layer": layer, "key": _tensor_error(), "value": _tensor_error()}
            for layer in range(e7.EXPECTED_LAYERS)
        ],
        "anchors": {
            "gold": _anchor("primary_recipient_prefix_query"),
            "raw": _anchor("secondary_raw_query_sensitivity"),
        },
        "correctness_gates": {
            "fresh_raw_boundary_logits_exact_e5": True,
            "fresh_raw_boundary_cache_exact_e5": True,
            "raw_and_gold_segments_unchanged": True,
            "gold_anchor": aggregate_gates,
            "raw_anchor": dict(aggregate_gates),
            "all_passed": True,
        },
        "e5_raw_boundary_anchor": {
            "fresh_logits_canonical_sha256": logits_hash,
            "parent_logits_canonical_sha256": logits_hash,
            "fresh_cache_canonical_sha256": cache_hash,
            "parent_cache_canonical_sha256": cache_hash,
        },
        "instrumented_wall_seconds_not_a_performance_metric": 0.5,
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
        "completed_at": "2026-07-20T12:00:00Z",
    }


def test_protocol_chronology_and_plan_retain_all_e5_cases() -> None:
    protocol = PROJECT_ROOT / "experiments/E7_PROTOCOL.md"
    assert e7.sha256_file(protocol) == e7.PROTOCOL_SHA256
    text = protocol.read_text(encoding="utf-8")
    assert "Designed after E6 outcomes were known:** yes" in text
    assert "E6 outcomes used to choose an E7 layer, head, case, or metric:** no" in text
    e7.verify_parent_files()
    manifest = e7.load_verified_sample_manifest(
        PROJECT_ROOT / "results/e4/wikitext2_replay_sample_manifest.json"
    )
    plan = e7.primary_case_plan(manifest)
    assert len(plan) == 90
    assert [item["global_index"] for item in plan] == list(range(90))
    assert {item["content_seed"] for item in plan} == {11, 23, 47}
    assert all(item["case_id"].startswith("e7--") for item in plan)


def test_prepare_manifest_is_cpu_only_idempotent_and_drift_rejecting(
    tmp_path: Path,
) -> None:
    payload = {
        "schema_version": e7.RUN_SCHEMA_VERSION,
        "protocol_sha256": e7.PROTOCOL_SHA256,
        "plan": [],
    }
    first, path = e7.ensure_prepared_manifest(tmp_path / "raw", payload)
    second, _ = e7.ensure_prepared_manifest(tmp_path / "raw", payload)
    assert first == second
    assert path.is_file()
    with pytest.raises(RuntimeError, match="payload differs"):
        e7.ensure_prepared_manifest(
            tmp_path / "raw", {**payload, "plan": [{"case_id": "drift"}]}
        )


def test_fixed_query_distribution_and_four_cell_decomposition_cpu() -> None:
    torch = pytest.importorskip("torch")
    module = SimpleNamespace(
        num_key_value_groups=1,
        scaling=1 / math.sqrt(2),
        o_proj=torch.nn.Linear(4, 4, bias=False).to(dtype=torch.bfloat16),
    )
    query = torch.tensor([[[[0.5, -0.25]], [[0.2, 0.1]]]], dtype=torch.bfloat16)
    gold_keys = torch.tensor(
        [
            [
                [[0.1, 0.2], [0.3, -0.1], [0.0, 0.4]],
                [[0.2, 0.0], [0.1, 0.2], [-0.2, 0.3]],
            ]
        ],
        dtype=torch.bfloat16,
    )
    raw_keys = gold_keys.clone()
    raw_keys[..., 1, :] += torch.tensor([0.1, -0.05], dtype=torch.bfloat16)
    gold_values = (
        torch.arange(12, dtype=torch.float32).reshape(1, 2, 3, 2).to(torch.bfloat16)
        / 10
    )
    raw_values = gold_values.clone()
    raw_values[..., 1, :] += torch.tensor([0.2, -0.1], dtype=torch.bfloat16)
    gold_probs = e7._attention_probabilities(torch, module, query, gold_keys, None)
    raw_probs = e7._attention_probabilities(torch, module, query, raw_keys, None)
    # Temporarily adapt the frozen distribution helper's support constants.
    normalized_gold = e7._normalize_probabilities(torch, gold_probs)
    normalized_raw = e7._normalize_probabilities(torch, raw_probs)
    assert torch.allclose(
        normalized_gold.sum(-1), torch.ones_like(normalized_gold[..., 0])
    )
    assert not torch.equal(normalized_gold, normalized_raw)
    effects = e7._effect_metrics(
        torch, module, gold_probs, raw_probs, gold_values, raw_values
    )
    assert effects["delta_k_l2"] > 0
    assert effects["delta_v_l2"] > 0
    assert effects["decomposition_residual_relative_to_joint"] <= 1e-5


def test_gqa_repeat_and_projected_output_reshape_regression() -> None:
    torch = pytest.importorskip("torch")
    module = SimpleNamespace(
        num_key_value_groups=2,
        scaling=1 / math.sqrt(2),
        o_proj=torch.nn.Linear(8, 8, bias=False).to(dtype=torch.bfloat16),
    )
    query = (
        torch.arange(8, dtype=torch.float32).reshape(1, 4, 1, 2).to(torch.bfloat16) / 10
    )
    keys = (
        torch.arange(12, dtype=torch.float32).reshape(1, 2, 3, 2).to(torch.bfloat16)
        / 10
    )
    values = torch.flip(keys, dims=(-2,))
    probabilities = e7._attention_probabilities(torch, module, query, keys, None)
    assert probabilities.shape == (1, 4, 1, 3)
    projected = e7._project_attention_exec(torch, module, probabilities, values)
    projected_fp32 = e7._project_attention_fp32(torch, module, probabilities, values)
    assert projected.shape == projected_fp32.shape == (1, 1, 8)
    expanded = e7._repeat_kv(torch, values, 2)
    assert torch.equal(expanded[:, 0], expanded[:, 1])
    assert torch.equal(expanded[:, 2], expanded[:, 3])
    assert not torch.equal(expanded[:, 0], expanded[:, 2])


def test_natural_anchor_cell_selects_matching_kv_cell() -> None:
    pg, pr, vg, vr = object(), object(), object(), object()
    assert e7._natural_anchor_cell("gold", pg, pr, vg, vr) == (pg, vg)
    assert e7._natural_anchor_cell("raw", pg, pr, vg, vr) == (pr, vr)
    with pytest.raises(ValueError):
        e7._natural_anchor_cell("other", pg, pr, vg, vr)


def test_distribution_metrics_rejects_zero_mapped_mass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(e7, "EXPECTED_QUERY_HEADS", 1)
    monkeypatch.setattr(e7, "N_TOKENS", 1)
    monkeypatch.setattr(e7, "MAPPED_TOKENS", 1)
    monkeypatch.setattr(e7, "TOTAL_BOUNDARY_KEYS", 3)
    gold = torch.tensor([[[[0.5, 0.0, 0.5]]]])
    raw = torch.tensor([[[[0.4, 0.0, 0.6]]]])
    with pytest.raises(RuntimeError, match="mapped-span attention mass is zero"):
        e7._distribution_metrics(torch, gold, raw)


def test_strict_case_schema_recomputes_parent_anchor_and_rejects_tampering() -> None:
    sample_manifest = e7.load_verified_sample_manifest(
        PROJECT_ROOT / "results/e4/wikitext2_replay_sample_manifest.json"
    )
    entry = e7.primary_case_plan(sample_manifest)[0]
    shard = int(entry["global_index"]) % 2
    payload = _synthetic_case(entry, "f" * 64, shard)
    e7.validate_existing_case(
        payload, entry, run_fingerprint="f" * 64, shard_index=shard
    )
    tampered = copy.deepcopy(payload)
    tampered["anchors"]["gold"]["layers"][0]["attention"]["full_js_over_ln2_by_head"][
        0
    ] += 0.01
    with pytest.raises(RuntimeError, match="normalized JS"):
        e7.validate_existing_case(
            tampered, entry, run_fingerprint="f" * 64, shard_index=shard
        )
    private = copy.deepcopy(payload)
    private["prediction_token_ids"] = [1, 2]
    with pytest.raises(RuntimeError):
        e7.validate_existing_case(
            private, entry, run_fingerprint="f" * 64, shard_index=shard
        )


def test_first_attempt_state_and_atomic_create_are_non_overwriting(
    tmp_path: Path,
) -> None:
    manifest = {
        "prepared_at": "2026-07-20T11:00:00Z",
        "run_fingerprint": "a" * 64,
    }
    selected = [{"case_id": "e7--a"}]
    state, prior = e7.build_shard_attempt_state(
        output_root=tmp_path,
        shard_path=tmp_path / "shards/shard-000-of-002.json",
        manifest=manifest,
        selected=selected,
        shard_index=0,
        runtime={"bound": True},
        previous=None,
        attempt_started_at="2026-07-20T11:01:00Z",
    )
    assert prior == {}
    assert state["status"] == "running"
    assert state["attempt_index"] == 0
    target = tmp_path / "atomic.json"
    e7.atomic_create_json(target, {"first": True})
    with pytest.raises(FileExistsError):
        e7.atomic_create_json(target, {"first": False})
    assert json.loads(target.read_text(encoding="utf-8")) == {"first": True}


def test_complete_environment_freeze_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    snapshot = (
        PROJECT_ROOT / e7.FROZEN_LIVE_IMPORT_FILES["complete_postrun_pip_freeze"][0]
    )
    result = SimpleNamespace(stdout=snapshot.read_text(encoding="utf-8"))
    monkeypatch.setattr(e7.subprocess, "run", lambda *args, **kwargs: result)
    assert e7.verify_running_environment_freeze() == e7.POSTRUN_FREEZE_SHA256
    result.stdout += "unexpected==1\n"
    with pytest.raises(RuntimeError, match="pip freeze differs"):
        e7.verify_running_environment_freeze()


def test_orphan_failure_is_safely_adopted(tmp_path: Path) -> None:
    entry = {"case_id": "e7--a", "global_index": 0}
    previous = {
        "status": "running",
        "attempt_index": 0,
        "attempt_started_at": "2026-07-20T12:00:00Z",
        "failure_history": [],
        "failures": [],
    }
    failure_path = tmp_path / "shard_000_of_002/failures/e7--a/attempt-000.json"
    e7.atomic_create_json(
        failure_path,
        {
            "case_id": "e7--a",
            "attempt_index": 0,
            "error_type": "RuntimeError",
            "sanitized_error_code": "e7_case_execution_failed",
            "contains_decoded_text": False,
            "contains_token_id_arrays": False,
            "failed_at": "2026-07-20T12:01:00Z",
        },
    )
    recovered, count = e7.adopt_orphan_failure_evidence(
        tmp_path, previous, [entry], shard_index=0
    )
    assert count == 1
    assert recovered["failures"] == recovered["failure_history"]
