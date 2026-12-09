from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import pytest
import torch


transformers = pytest.importorskip("transformers")
if transformers.__version__ != "5.14.1":
    pytest.skip(
        "E5 runner is pinned to transformers==5.14.1",
        allow_module_level=True,
    )


PROJECT_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from e5_failure_anatomy import (  # noqa: E402
    B_TOKENS,
    CONTENT_SEEDS,
    EXPECTED_HEAD_DIM,
    EXPECTED_KV_HEADS,
    EXPECTED_LAYERS,
    MAPPED_TOKENS,
    N_TOKENS,
    PRIMARY_REGIME,
    PROTOCOL_SHA256,
    _path_masks,
    _safe_logits_metrics,
    assert_public_payload,
    build_fingerprint_payload,
    case_artifact_path,
    ensure_prepared_manifest,
    finalize_if_complete,
    greedy_subset_ids,
    intervention_specs,
    primary_case_plan,
    protocol_hash_random_indices,
    select_indices,
    shard_plan,
    validate_existing_case,
)


def frozen_sample_manifest() -> dict:
    return json.loads(
        (PROJECT_ROOT / "results/e4/wikitext2_replay_sample_manifest.json").read_text(
            encoding="utf-8"
        )
    )


def test_frozen_intervention_grid_has_27_paths_and_24_partial_interventions() -> None:
    specs = intervention_specs()
    names = [item["path"] for item in specs]
    assert len(names) == len(set(names)) == 27
    assert names[:4] == [
        "pf_chunk_e4",
        "pf_split_gold",
        "tx_raw",
        "tx_raw_gold_boundary_kv",
    ]
    assert sum(item["axis"] != "control" for item in specs) == 24
    assert [
        item["token_count"] for item in specs if item.get("strategy") == "front"
    ] == [
        26,
        77,
        154,
    ]
    assert names[-8:] == [
        "layers_00_03",
        "layers_04_07",
        "layers_08_11",
        "layers_12_15",
        "layers_16_19",
        "layers_20_23",
        "gold_K_raw_V",
        "raw_K_gold_V",
    ]


def test_primary_plan_is_exactly_90_cases_two_balanced_shards() -> None:
    plan = primary_case_plan(frozen_sample_manifest(), bind_e4_cases=False)
    assert len(plan) == 90
    assert [
        sum(item["content_seed"] == seed for item in plan) for seed in CONTENT_SEEDS
    ] == [
        30,
        30,
        30,
    ]
    shard0 = shard_plan(plan, shard_index=0, num_shards=2)
    shard1 = shard_plan(plan, shard_index=1, num_shards=2)
    assert len(shard0) == len(shard1) == 45
    assert {item["case_id"] for item in shard0}.isdisjoint(
        item["case_id"] for item in shard1
    )
    assert sum(item["run_greedy_64"] for item in plan) == 30
    assert all(item["global_index"] % 2 == 0 for item in shard0)
    path = case_artifact_path(Path("raw"), shard0[0], shard_index=0)
    assert path.parent.as_posix() == "raw/shard_000_of_002/cases"


def test_greedy_subset_uses_direct_frozen_hash_ranking_ten_per_seed() -> None:
    samples = frozen_sample_manifest()["samples"]
    selected = greedy_subset_ids(samples)
    assert len(selected) == len(set(selected)) == 30
    by_id = {item["sample_id"]: item for item in samples}
    for seed in CONTENT_SEEDS:
        actual = [
            sample_id
            for sample_id in selected
            if by_id[sample_id]["content_seed"] == seed
        ]
        expected = sorted(
            (item for item in samples if item["content_seed"] == seed),
            key=lambda item: (
                hashlib.sha256(
                    f"e5-greedy-subset-v1|{item['sample_id']}".encode()
                ).digest(),
                item["sample_id"],
            ),
        )[:10]
        assert actual == [item["sample_id"] for item in expected]


def test_token_masks_have_exact_counts_and_protocol_random_is_deterministic() -> None:
    raw = tuple(
        (torch.zeros(1, 1, MAPPED_TOKENS, 1), torch.zeros(1, 1, MAPPED_TOKENS, 1))
        for _ in range(24)
    )
    gold = tuple((key + 1, value + 2) for key, value in raw)
    scores = tuple(float(index) for index in range(MAPPED_TOKENS))
    lookup = {item["path"]: item for item in intervention_specs()}
    front, layers, components = _path_masks(
        lookup["token_front_q05"],
        case_id="e5--case",
        raw_segment=raw,
        gold_segment=gold,
        top_error_scores=scores,
    )
    assert front == tuple(range(26))
    assert layers == tuple(range(24)) and components == "both"
    first = _path_masks(
        lookup["token_random_q15"],
        case_id="e5--case",
        raw_segment=raw,
        gold_segment=gold,
        top_error_scores=scores,
    )[0]
    second = _path_masks(
        lookup["token_random_q15"],
        case_id="e5--case",
        raw_segment=raw,
        gold_segment=gold,
        top_error_scores=scores,
    )[0]
    assert first == second and len(first) == 77 and len(set(first)) == 77
    top = _path_masks(
        lookup["token_top_state_error_oracle_q05"],
        case_id="e5--case",
        raw_segment=raw,
        gold_segment=gold,
        top_error_scores=scores,
    )[0]
    assert top == tuple(range(MAPPED_TOKENS - 26, MAPPED_TOKENS))


def test_prepared_manifest_is_idempotent_and_refuses_fingerprint_drift(
    tmp_path: Path,
) -> None:
    payload = build_fingerprint_payload([], {"e5_runner": "test"})
    first, path = ensure_prepared_manifest(tmp_path, payload)
    second, _ = ensure_prepared_manifest(tmp_path, payload)
    assert first == second
    assert first["protocol_sha256"] == PROTOCOL_SHA256
    assert path.is_file()
    drifted = dict(payload)
    drifted["model_revision"] = "drifted"
    with pytest.raises(RuntimeError, match="payload differs|fingerprint mismatch"):
        ensure_prepared_manifest(tmp_path, drifted)

    tampered = json.loads(path.read_text(encoding="utf-8"))
    tampered["model_id"] = "tampered-with-fingerprint-retained"
    path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(RuntimeError, match="payload differs"):
        ensure_prepared_manifest(tmp_path, payload)


def test_safe_boundary_metrics_and_privacy_guard_remove_token_values() -> None:
    candidate = torch.tensor([[0.0, 2.0, 1.0]])
    gold = torch.tensor([[0.0, 2.0, 1.0]])
    metrics = _safe_logits_metrics(candidate, gold)
    assert "candidate_top1_token_id" not in metrics
    assert "gold_top1_token_id" not in metrics
    assert_public_payload({"token_hashes": {"A": "abc"}, "correct": [True, False]})
    with pytest.raises(RuntimeError, match="token-ID"):
        assert_public_payload({"prediction_token_ids": [1, 2, 3]})
    with pytest.raises(RuntimeError, match="text"):
        assert_public_payload({"decoded_text": "forbidden"})


def minimal_case(entry: dict, fingerprint: str, *, split_correct: int = 64) -> dict:
    def sequence_metrics() -> dict:
        return {
            "exact_match": True,
            "token_agreement": [True] * B_TOKENS,
            "token_agreement_rate": 1.0,
            "first_mismatch": None,
        }

    def standard_budget(
        tokens: list[int],
        layers: list[int],
        components: str,
        *,
        include_hash: bool,
    ) -> dict:
        component_count = 2 if components == "both" else 1
        total_elements = (
            2 * EXPECTED_LAYERS * EXPECTED_KV_HEADS * EXPECTED_HEAD_DIM * MAPPED_TOKENS
        )
        restored_elements = (
            len(tokens)
            * len(layers)
            * component_count
            * EXPECTED_KV_HEADS
            * EXPECTED_HEAD_DIM
        )
        payload = {
            "total_tokens": MAPPED_TOKENS,
            "selected_tokens": len(tokens),
            "selected_token_indices": tokens,
            "token_fraction": len(tokens) / MAPPED_TOKENS,
            "total_layers": EXPECTED_LAYERS,
            "selected_layers": len(layers),
            "selected_layer_indices": layers,
            "layer_fraction": len(layers) / EXPECTED_LAYERS,
            "components": components,
            "selected_component_count": component_count,
            "logical_restored_elements": restored_elements,
            "logical_total_segment_elements": total_elements,
            "restored_element_fraction": restored_elements / total_elements,
            "logical_restored_bytes": 2 * restored_elements,
            "logical_total_segment_bytes": 2 * total_elements,
            "restored_byte_fraction": restored_elements / total_elements,
            "accounting_scope": (
                "logical overwritten tensor payload; not recomputation cost or measured traffic"
            ),
        }
        if include_hash:
            from e5_failure_anatomy import canonical_sha256

            payload["selected_token_indices_sha256"] = canonical_sha256(tokens)
        return payload

    def budget_for(spec: dict) -> dict | None:
        name = spec["path"]
        all_tokens = list(range(MAPPED_TOKENS))
        all_layers = list(range(EXPECTED_LAYERS))
        if name == "pf_chunk_e4":
            return None
        if name == "tx_raw_gold_boundary_kv":
            return {
                "scope": "boundary token outside mapped L-1 denominator",
                "selected_boundary_tokens": 1,
                "components": "both",
                "selected_layers": EXPECTED_LAYERS,
            }
        if name == "pf_split_gold":
            return standard_budget(all_tokens, all_layers, "both", include_hash=False)
        if name == "tx_raw":
            return standard_budget([], all_layers, "both", include_hash=False)
        if spec["axis"] == "token":
            count = spec["token_count"]
            strategy = spec["strategy"]
            if strategy in {"front", "center", "tail"}:
                tokens = list(select_indices(MAPPED_TOKENS, count, strategy))
            elif strategy == "random":
                tokens = list(
                    protocol_hash_random_indices(
                        MAPPED_TOKENS,
                        count,
                        case_id=entry["case_id"],
                        budget_label=spec["budget_label"],
                    )
                )
            else:
                tokens = list(range(count))
            return standard_budget(tokens, all_layers, "both", include_hash=True)
        if spec["axis"] == "layer":
            layers = list(range(spec["layer_start"], spec["layer_end_exclusive"]))
            return standard_budget(all_tokens, layers, "both", include_hash=True)
        return standard_budget(
            all_tokens, all_layers, spec["components"], include_hash=True
        )

    paths = {}
    for spec in intervention_specs():
        correct = (
            split_correct if spec["path"] in {"pf_chunk_e4", "pf_split_gold"} else 63
        )
        correctness = [True] * correct + [False] * (B_TOKENS - correct)
        paths[spec["path"]] = {
            "boundary_logits_vs_pf_split": {},
            "boundary_cache_vs_pf_split": {
                "position": N_TOKENS + MAPPED_TOKENS,
                "layers": [
                    {"layer": layer, "key": {}, "value": {}}
                    for layer in range(EXPECTED_LAYERS)
                ],
            },
            "continuation": {
                "horizon": B_TOKENS,
                "gold": {
                    "corpus_top1_correct": [True] * B_TOKENS,
                    "corpus_nll_nats": [0.0] * B_TOKENS,
                },
                "candidate": {
                    "corpus_top1_correct": correctness,
                    "corpus_nll_nats": [0.0] * B_TOKENS,
                },
                "gold_vs_candidate": {
                    "kl_pf_to_tx_nats": [0.0] * B_TOKENS,
                    "js_nats": [0.0] * B_TOKENS,
                    "total_variation": [0.0] * B_TOKENS,
                    "top1_agreement": [True] * B_TOKENS,
                },
                "b0": {
                    "tokens": 1,
                    "candidate_accuracy": float(correctness[0]),
                    "candidate_mean_nll_nats": 0.0,
                    "mean_kl_gold_to_candidate_nats": 0.0,
                },
                "b1_to_b63": {
                    "tokens": B_TOKENS - 1,
                    "candidate_accuracy": sum(correctness[1:]) / (B_TOKENS - 1),
                    "candidate_mean_nll_nats": 0.0,
                    "mean_kl_gold_to_candidate_nats": 0.0,
                },
            },
            "oracle_state_budget": budget_for(spec),
            "greedy_64": (
                {
                    "candidate_sha256": "0" * 64,
                    "gold_sha256": "0" * 64,
                    "candidate_vs_gold": sequence_metrics(),
                    "candidate_vs_corpus": sequence_metrics(),
                }
                if entry["run_greedy_64"]
                else None
            ),
        }
    return {
        "schema_version": "e5-failure-anatomy-case-v1",
        "status": "complete",
        "case_id": entry["case_id"],
        "sample_id": entry["sample_id"],
        "global_index": entry["global_index"],
        "content_seed": entry["content_seed"],
        "regime": PRIMARY_REGIME,
        "n": N_TOKENS,
        "l": MAPPED_TOKENS + 1,
        "b": B_TOKENS,
        "run_fingerprint": fingerprint,
        "protocol_sha256": PROTOCOL_SHA256,
        "shard": {"index": entry["global_index"] % 2, "count": 2},
        "oracle_address": True,
        "oracle_causal_intervention_not_a_deployable_repair": True,
        "run_greedy_64": entry["run_greedy_64"],
        "token_hashes": entry["token_hashes"],
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
        "e4_reproduction": {
            "expected_case": entry.get("e4_case"),
            "pf_chunk_boolean_correctness_exact": True,
            "tx_raw_boolean_correctness_exact": True,
            "aggregate_accuracy_tolerance_implied_by_exact_arrays": 1e-6,
        },
        "full_gold_hybrid_equals_pf_split": True,
        "immutable_segments_unchanged_across_conditions": True,
        "paths": paths,
    }


def test_resume_identity_and_complete_finalization_are_pure_and_exact(
    tmp_path: Path,
) -> None:
    plan = primary_case_plan(frozen_sample_manifest(), bind_e4_cases=False)
    fingerprint = "frozen-test-fingerprint"
    manifest = {"run_fingerprint": fingerprint, "plan": plan}
    for entry in plan:
        shard = entry["global_index"] % 2
        path = case_artifact_path(tmp_path, entry, shard_index=shard)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = minimal_case(entry, fingerprint)
        validate_existing_case(
            payload, entry, run_fingerprint=fingerprint, shard_index=shard
        )
        path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        validate_existing_case(
            json.loads(path.read_text(encoding="utf-8")),
            entry,
            run_fingerprint=fingerprint,
            shard_index=shard,
        )
    completion = finalize_if_complete(tmp_path, manifest, require_complete=True)
    assert completion is not None
    assert completion["complete_cases"] == 90
    assert completion["greedy_cases"] == 30
    assert completion["full_gold_hybrid_all_equal_pf_split"] is True
    assert (
        completion["aggregate_accuracy"]["pf_split_schedule_gate_at_most_0.01"] is True
    )

    corrupt = minimal_case(plan[0], "wrong")
    with pytest.raises(RuntimeError, match="run_fingerprint"):
        validate_existing_case(
            corrupt,
            plan[0],
            run_fingerprint=fingerprint,
            shard_index=0,
        )


def test_resume_validation_rejects_case_evidence_tampering() -> None:
    entry = primary_case_plan(frozen_sample_manifest(), bind_e4_cases=False)[0]
    fingerprint = "frozen-test-fingerprint"
    valid = minimal_case(entry, fingerprint)

    token_tamper = copy.deepcopy(valid)
    token_tamper["token_hashes"]["A"] = "tampered"
    with pytest.raises(RuntimeError, match="token_hashes"):
        validate_existing_case(
            token_tamper,
            entry,
            run_fingerprint=fingerprint,
            shard_index=entry["global_index"] % 2,
        )

    boolean_tamper = copy.deepcopy(valid)
    boolean_tamper["paths"]["tx_raw"]["continuation"]["candidate"][
        "corpus_top1_correct"
    ].pop()
    with pytest.raises(RuntimeError, match="64 Booleans"):
        validate_existing_case(
            boolean_tamper,
            entry,
            run_fingerprint=fingerprint,
            shard_index=entry["global_index"] % 2,
        )

    budget_tamper = copy.deepcopy(valid)
    budget_tamper["paths"]["token_front_q05"]["oracle_state_budget"][
        "selected_tokens"
    ] += 1
    with pytest.raises(RuntimeError, match="budget field selected_tokens"):
        validate_existing_case(
            budget_tamper,
            entry,
            run_fingerprint=fingerprint,
            shard_index=entry["global_index"] % 2,
        )

    flag_tamper = copy.deepcopy(valid)
    flag_tamper["full_gold_hybrid_equals_pf_split"] = False
    with pytest.raises(RuntimeError, match="full_gold_hybrid"):
        validate_existing_case(
            flag_tamper,
            entry,
            run_fingerprint=fingerprint,
            shard_index=entry["global_index"] % 2,
        )
