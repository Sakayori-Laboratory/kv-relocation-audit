from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from e5b_qwen_analyze import (  # noqa: E402
    BOOTSTRAP_RESAMPLES,
    CONTENT_SEEDS,
    CONTRAST_SPECS,
    EXPECTED_LAYERS,
    K_PATCH_PATH,
    MIDDLE_PATH,
    PARTIAL_PATHS,
    PATH_IDS,
    PATH_SPECS,
    PF_CHUNK_PATH,
    PROTOCOL_SHA256,
    PROTOCOL_VERSION,
    RAW_PATH,
    RUN_SCHEMA_VERSION,
    V_PATCH_PATH,
    _validate_budget,
    _validate_raw_quality_pair,
    _validate_run_manifest,
    _expected_all_path_greedy_subset,
    build_cross_model_secondary,
    build_statistics,
    centered_bootstrap_p_value,
    canonical_sha256,
    holm_adjust,
    max_t_simultaneous_intervals,
    stratified_bootstrap_indices,
)


PATH_ACCURACY = {
    PF_CHUNK_PATH: 0.90,
    "pf_split_gold": 0.90,
    RAW_PATH: 0.50,
    "tx_raw_gold_boundary_kv": 0.52,
    "token_tail_q05": 0.70,
    "token_front_q15": 0.60,
    "token_tail_q15": 0.82,
    "token_top_state_error_oracle_q15": 0.70,
    "token_tail_q30": 0.88,
    MIDDLE_PATH: 0.75,
    K_PATCH_PATH: 0.60,
    V_PATCH_PATH: 0.88,
}


def synthetic_plan(*, prefix: str = "q15") -> list[dict]:
    plan = []
    for global_index in range(90):
        seed = CONTENT_SEEDS[global_index // 30]
        plan.append(
            {
                "case_id": f"{prefix}-case-{global_index:03d}",
                "sample_id": f"qwen25-wt2-s{seed}-g{global_index:03d}",
                "global_index": global_index,
                "content_seed": seed,
                "run_all_path_greedy_64": False,
            }
        )
    selected = set(_expected_all_path_greedy_subset(plan))
    for entry in plan:
        entry["run_all_path_greedy_64"] = entry["sample_id"] in selected
    return plan


def synthetic_rows(
    plan: list[dict],
    *,
    accuracy_override: dict[str, float] | None = None,
) -> list[dict]:
    points = dict(PATH_ACCURACY)
    if accuracy_override:
        points.update(accuracy_override)
    rows = []
    for entry in plan:
        case_shift = ((entry["global_index"] % 5) - 2) * 0.001
        for path_id in PATH_IDS:
            accuracy = points[path_id] + case_shift
            row = {
                "case_id": entry["case_id"],
                "sample_id": entry["sample_id"],
                "global_index": entry["global_index"],
                "content_seed": entry["content_seed"],
                "path_id": path_id,
                "corpus_top1_accuracy": accuracy,
                "corpus_nll_nats": 2.0 - 0.5 * accuracy,
                "gold_to_candidate_kl_nats": max(0.0, 0.90 - accuracy),
                "gold_candidate_js_nats": max(0.0, 0.90 - accuracy) / 4,
                "gold_candidate_total_variation": max(0.0, 0.90 - accuracy) / 2,
                "gold_candidate_top1_agreement": accuracy,
                "b0_corpus_top1_accuracy": accuracy,
                "b1_to_b63_corpus_top1_accuracy": accuracy,
                "b0_kl_nats": max(0.0, 0.90 - accuracy),
                "b1_to_b63_kl_nats": max(0.0, 0.90 - accuracy),
                "boundary_kl_nats": max(0.0, 0.90 - accuracy),
                "boundary_js_nats": max(0.0, 0.90 - accuracy) / 4,
                "boundary_total_variation": max(0.0, 0.90 - accuracy) / 2,
                "boundary_top1_agreement": float(accuracy >= 0.89),
                "boundary_logits_relative_l2": max(0.0, 0.90 - accuracy),
                "boundary_key_relative_l2_by_layer": [0.1] * EXPECTED_LAYERS,
                "boundary_value_relative_l2_by_layer": [0.2] * EXPECTED_LAYERS,
                "oracle_budget": {"path": path_id},
            }
            if entry["run_all_path_greedy_64"]:
                row["greedy_vs_gold_exact_match"] = path_id in {
                    PF_CHUNK_PATH,
                    "pf_split_gold",
                    "token_tail_q30",
                    V_PATCH_PATH,
                }
            if path_id == RAW_PATH:
                row["raw_boundary_vs_pf_chunk_top1_agreement"] = 0.0
                row["raw_teacher_vs_pf_chunk_top1_agreement"] = accuracy
                row["raw_greedy_vs_pf_chunk_exact_match"] = False
            rows.append(row)
    return rows


def valid_run_manifest(*, variant: str = "qwen2p5_1p5b_base") -> dict:
    plan = synthetic_plan(prefix=variant)
    for entry in plan:
        entry["case_id"] = f"{variant}--{entry['sample_id']}"
        entry["regime"] = "primary_n2048_l512"
        entry["run_raw_control_greedy_64"] = True
        entry["token_hashes"] = {
            name: canonical_sha256([entry["global_index"], name])
            for name in ("C", "A", "B", "bridge", "target_prefix")
        }
    labels = ["E5b"] if variant == "qwen2p5_1p5b_base" else ["E4c", "E5c"]
    model = {
        "variant": variant,
        "experiment_labels": labels,
        "model_id": (
            "Qwen/Qwen2.5-1.5B"
            if variant == "qwen2p5_1p5b_base"
            else "Qwen/Qwen2.5-7B-Instruct"
        ),
        "revision": (
            "8faed761d45a263340a0528343f099c05c9a4323"
            if variant == "qwen2p5_1p5b_base"
            else "a09a35458c702b33eeacc393d103063234e8bc28"
        ),
        "kv_heads": 2 if variant == "qwen2p5_1p5b_base" else 4,
        "layers": 28,
        "head_dim": 128,
        "local_slug": (
            "qwen2.5-1.5b-base"
            if variant == "qwen2p5_1p5b_base"
            else "qwen2.5-7b-instruct"
        ),
        "config_relative": (
            "configs/models/qwen2.5-1.5b-base.yaml"
            if variant == "qwen2p5_1p5b_base"
            else "configs/models/qwen2.5-7b-instruct.yaml"
        ),
        "model_manifest_relative": (
            "results/environment/remote/model_manifest_qwen2.5_1.5b_replication.json"
            if variant == "qwen2p5_1p5b_base"
            else "results/environment/remote/model_manifest_qwen2.5_7b_instruct.json"
        ),
        "output_relative": (
            "results/raw/remote/e5b/qwen_replication_v1"
            if variant == "qwen2p5_1p5b_base"
            else "results/raw/remote/e4c_e5c/qwen7b_replication_v1"
        ),
        "hidden_size": 1536 if variant == "qwen2p5_1p5b_base" else 3584,
        "query_heads": 12 if variant == "qwen2p5_1p5b_base" else 28,
        "max_position_embeddings": (
            131072 if variant == "qwen2p5_1p5b_base" else 32768
        ),
        "rope_theta": 1_000_000.0,
        "parameter_count": (
            1_543_714_304 if variant == "qwen2p5_1p5b_base" else 7_615_616_512
        ),
        "memory_ceiling_bytes": (
            None if variant == "qwen2p5_1p5b_base" else 32 * 1024**3
        ),
    }
    selected = [entry["sample_id"] for entry in plan if entry["run_all_path_greedy_64"]]
    provenance_names = {
        "protocol",
        "runner",
        "builder",
        "sample_manifest",
        "dataset_log",
        "tokenizer_identity",
        "analyzer",
        "cache_interventions",
        "cache_helper",
        "rope_helper",
        "e1_execution_helper",
        "model_config_yaml",
        "checkpoint_manifest",
        "checkpoint_manifest_builder",
        "environment_00_pip_freeze.txt",
        "environment_01_python_torch.txt",
        "environment_02_experiment.txt",
        "environment_03_torch-cu130.txt",
        "e4_protocol",
        "e4_runner",
        "e5_protocol",
        "e5_runner",
        "e5_analyzer",
        "e5_completion",
        "e5_analysis",
    }
    analyzer_path = PROJECT_ROOT / "experiments/e5b_qwen_analyze.py"
    provenance = {name: "0" * 64 for name in provenance_names}
    provenance["protocol"] = PROTOCOL_SHA256
    provenance["analyzer"] = (
        canonicalized_sha256_file(analyzer_path)
    )
    payload = {
        "schema_version": RUN_SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "protocol_sha256": PROTOCOL_SHA256,
        "variant": variant,
        "experiment_labels": labels,
        "model": model,
        "dtype": "torch.bfloat16",
        "attention_implementation": "eager",
        "batch_size": 1,
        "workload": {
            "regime": "primary_n2048_l512",
            "n": 2048,
            "l": 512,
            "mapped_tokens": 511,
            "b": 64,
            "source_start": 128,
            "sample_manifest_canonical_sha256": "1" * 64,
        },
        "num_shards": 2,
        "shard_assignment": "sample global_index modulo 2",
        "paths": list(PATH_SPECS),
        "plan": plan,
        "greedy_plan": {
            "raw_control_paths": [PF_CHUNK_PATH, RAW_PATH],
            "raw_control_case_count": 90,
            "oracle_all_path_case_count": 30,
            "oracle_all_path_sample_ids": selected,
            "oracle_all_path_sample_ids_canonical_sha256": canonical_sha256(selected),
            "oracle_subset_selection": (
                "lowest SHA256(qwen-anatomy-greedy-v1|sample_id), ten per seed"
            ),
            "horizon": 64,
            "ignore_eos": True,
        },
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
        "timing_claim_allowed": False,
        "oracle_interventions_are_not_repairs": True,
        "provenance_sha256": provenance,
    }
    return {
        **payload,
        "run_fingerprint": canonical_sha256(payload),
        "prepared_at": "2026-07-20T00:00:00Z",
        "status": "prepared_before_protocol_model_forward",
    }


def tensor_error() -> dict:
    return {
        "max_abs": 0.0,
        "mean_abs": 0.0,
        "relative_l2": 0.0,
        "cosine_error": 0.0,
        "actual_finite": True,
        "expected_finite": True,
    }


def test_exact_frozen_path_and_family_sizes() -> None:
    assert len(PATH_IDS) == 12
    assert len(PARTIAL_PATHS) == 9
    assert len(CONTRAST_SPECS) == 3


def test_stratified_bootstrap_is_deterministic_and_keeps_stratum_sizes() -> None:
    strata = [seed for seed in CONTENT_SEEDS for _ in range(30)]
    first = stratified_bootstrap_indices(strata)
    second = stratified_bootstrap_indices(strata)
    assert first.shape == (BOOTSTRAP_RESAMPLES, 90)
    assert np.array_equal(first, second)
    labels = np.asarray(strata)
    assert all(
        (labels[first[:, start : start + 30]] == seed).all()
        for start, seed in zip((0, 30, 60), CONTENT_SEEDS, strict=True)
    )


def test_frozen_greedy_subset_is_ten_per_stratum_and_hash_ranked() -> None:
    plan = synthetic_plan()
    subset = _expected_all_path_greedy_subset(plan)
    assert len(subset) == 30
    assert len(set(subset)) == 30
    assert all(
        sum(f"-s{seed}-" in sample_id for sample_id in subset) == 10
        for seed in CONTENT_SEEDS
    )


def test_statistics_emit_absolute_and_normalized_families_and_labels() -> None:
    plan = synthetic_plan()
    result = build_statistics(synthetic_rows(plan), plan=plan)
    assert result["normalized_recovery_contract"]["defined"] is True
    assert (
        len(result["simultaneous_inference"]["accuracy_improvement_over_raw"]["paths"])
        == 9
    )
    assert len(result["simultaneous_inference"]["normalized_recovery"]["paths"]) == 9
    assert len(result["preregistered_contrasts"]) == 3
    assert result["raw_quality_equivalence"]["passed"] is False
    assert result["anatomy_eligibility"]["eligible"] is True
    assert result["replication_labels"]["v_dominance"]["label"] == "replicated"
    assert result["replication_labels"]["tail_localization"]["label"] == "replicated"
    assert (
        result["replication_labels"]["error_magnitude_misranking"]["label"]
        == "replicated"
    )
    assert (
        result["replication_labels"]["normalized_middle_block_sufficiency"]["label"]
        == "replicated"
    )


def test_normalized_recovery_is_undefined_without_discarding_absolute_results() -> None:
    plan = synthetic_plan()
    all_equal = {path_id: 0.6 for path_id in PATH_IDS}
    result = build_statistics(
        synthetic_rows(plan, accuracy_override=all_equal), plan=plan
    )
    assert result["normalized_recovery_contract"]["defined"] is False
    assert result["simultaneous_inference"]["normalized_recovery"] is None
    assert result["simultaneous_inference"]["accuracy_improvement_over_raw"] is not None
    assert all(
        row["normalized_recovery_R"] is None for row in result["path_statistics"]
    )
    assert all(
        item["label"] == "not_evaluable_no_failure_target"
        for item in result["replication_labels"].values()
    )


def test_cross_model_secondary_is_paired_and_has_frozen_direction() -> None:
    small_plan = synthetic_plan(prefix="small")
    large_plan = synthetic_plan(prefix="large")
    small_rows = synthetic_rows(small_plan)
    large_rows = synthetic_rows(
        large_plan,
        accuracy_override={
            RAW_PATH: 0.60,
            K_PATCH_PATH: 0.66,
            V_PATCH_PATH: 0.86,
        },
    )
    result = build_cross_model_secondary(small_rows, small_plan, large_rows, large_plan)
    raw = result["metrics"]["raw_task_loss"]
    assert raw["direction"] == "Qwen2.5-7B-Instruct minus Qwen2.5-1.5B"
    assert raw["paired_difference"]["point_estimate"] == pytest.approx(-0.10)
    component = result["metrics"]["value_patch_minus_key_patch_accuracy"]
    assert component["qwen1p5b_point"] == pytest.approx(0.28)
    assert component["qwen7b_point"] == pytest.approx(0.20)


def test_cross_model_secondary_rejects_nonidentical_case_manifest() -> None:
    small_plan = synthetic_plan(prefix="small")
    large_plan = synthetic_plan(prefix="large")
    large_plan = copy.deepcopy(large_plan)
    large_plan[12]["sample_id"] = "different-sample"
    with pytest.raises(RuntimeError, match="identical ordered Qwen cases"):
        build_cross_model_secondary(
            synthetic_rows(small_plan),
            small_plan,
            synthetic_rows(large_plan),
            large_plan,
        )


def test_max_t_centered_p_value_and_holm_edge_cases() -> None:
    points = np.asarray([0.0, 0.0])
    estimates = np.tile(points, (100, 1))
    family = max_t_simultaneous_intervals(points, estimates)
    assert family["active_conditions"] == 0
    assert family["ci95_low"] == pytest.approx(points)
    assert centered_bootstrap_p_value(0.2, np.full(10_000, 0.2)) == pytest.approx(
        1 / 10_001
    )
    adjusted = holm_adjust([0.03, 0.01, 0.04])
    assert adjusted == pytest.approx([0.06, 0.03, 0.06])


def test_run_manifest_validator_accepts_exact_contract_and_rejects_subset_drift(
    tmp_path: Path,
) -> None:
    manifest = valid_run_manifest()
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    loaded, entries = _validate_run_manifest(path, variant="qwen2p5_1p5b_base")
    assert loaded["run_fingerprint"] == manifest["run_fingerprint"]
    assert len(entries) == 90

    drifted = copy.deepcopy(manifest)
    drifted["plan"][0]["run_all_path_greedy_64"] = not drifted["plan"][0][
        "run_all_path_greedy_64"
    ]
    payload = {
        key: value
        for key, value in drifted.items()
        if key not in {"run_fingerprint", "prepared_at", "status"}
    }
    drifted["run_fingerprint"] = canonical_sha256(payload)
    path.write_text(json.dumps(drifted), encoding="utf-8")
    with pytest.raises(RuntimeError, match="greedy subset"):
        _validate_run_manifest(path, variant="qwen2p5_1p5b_base")


@pytest.mark.parametrize("kv_heads", [2, 4])
def test_role_specific_component_budget_recomputes_exact_cells(kv_heads: int) -> None:
    spec = next(item for item in PATH_SPECS if item["path"] == V_PATCH_PATH)
    tokens = list(range(511))
    layers = list(range(28))
    total = 2 * 28 * kv_heads * 128 * 511
    restored = 511 * 28 * kv_heads * 128
    budget = {
        "accounting_scope": (
            "logical overwritten tensor payload; not recomputation cost or measured traffic"
        ),
        "components": "value",
        "selected_token_indices": tokens,
        "selected_layer_indices": layers,
        "total_tokens": 511,
        "selected_tokens": 511,
        "total_layers": 28,
        "selected_layers": 28,
        "selected_component_count": 1,
        "logical_restored_elements": restored,
        "logical_total_segment_elements": total,
        "logical_restored_bytes": restored * 2,
        "logical_total_segment_bytes": total * 2,
        "token_fraction": 1.0,
        "layer_fraction": 1.0,
        "restored_element_fraction": 0.5,
        "restored_byte_fraction": 0.5,
        "selected_token_indices_sha256": canonical_sha256(tokens),
    }
    result = _validate_budget(budget, case_id="synthetic", spec=spec, kv_heads=kv_heads)
    assert result["logical_restored_elements"] == restored
    assert result["fraction"] == pytest.approx(0.5)

    corrupt = dict(budget)
    corrupt["logical_total_segment_elements"] += 1
    with pytest.raises(RuntimeError, match="logical_total_segment_elements"):
        _validate_budget(corrupt, case_id="synthetic", spec=spec, kv_heads=kv_heads)


def test_raw_quality_pair_reconciles_teacher_paths_and_greedy_hashes() -> None:
    correct = [index % 2 == 0 for index in range(64)]
    nll = [1.0] * 64
    pf_row = {
        "candidate_correct_vector": correct,
        "corpus_nll_nats": 1.0,
    }
    raw_row = {
        "candidate_correct_vector": correct,
        "corpus_nll_nats": 1.0,
    }
    comparison = {
        "exact_match": True,
        "token_agreement": [True] * 64,
        "token_agreement_rate": 1.0,
        "first_mismatch": None,
    }
    pair = {
        "boundary_pf_chunk_vs_tx_raw": {
            "kl_nats": 0.0,
            "js_nats": 0.0,
            "total_variation": 0.0,
            "top1_agreement": 1.0,
        },
        "teacher_forced_pf_chunk_vs_tx_raw": {
            "horizon": 64,
            "pf_chunk": {
                "corpus_top1_correct": correct,
                "corpus_nll_nats": nll,
            },
            "tx_raw": {
                "corpus_top1_correct": correct,
                "corpus_nll_nats": nll,
            },
            "paired": {
                "kl_pf_to_tx_nats": [0.0] * 64,
                "js_nats": [0.0] * 64,
                "total_variation": [0.0] * 64,
                "top1_agreement": [True] * 64,
            },
        },
        "greedy_64": {
            "pf_chunk_sha256": "a" * 64,
            "tx_raw_sha256": "a" * 64,
            "tx_raw_vs_pf_chunk": comparison,
        },
    }
    result = _validate_raw_quality_pair(
        pair, case_id="synthetic", pf_row=pf_row, raw_row=raw_row
    )
    assert result["greedy_exact_match"] is True
    assert result["teacher_top1_agreement"] == 1.0

    pair["greedy_64"]["tx_raw_sha256"] = "b" * 64
    with pytest.raises(RuntimeError, match="hashes disagree"):
        _validate_raw_quality_pair(
            pair, case_id="synthetic", pf_row=pf_row, raw_row=raw_row
        )
