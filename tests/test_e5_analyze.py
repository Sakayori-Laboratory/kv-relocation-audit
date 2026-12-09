from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from e5_analyze import (  # noqa: E402
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    CASE_SCHEMA_VERSION,
    COMPLETION_SCHEMA_VERSION,
    CONTENT_SEEDS,
    EXPECTED_HEAD_DIM,
    EXPECTED_KV_HEADS,
    EXPECTED_LAYERS,
    FROZEN_E4_HASHES,
    GOLD_PATH,
    MAPPED_TOKENS,
    MODEL_ID,
    MODEL_REVISION,
    PATH_IDS,
    PATH_SPECS,
    PRIMARY_REGIME,
    PROTOCOL_SHA256,
    PROTOCOL_VERSION,
    RAW_PATH,
    RUN_SCHEMA_VERSION,
    analyze,
    canonical_sha256,
    centered_bootstrap_p_value,
    holm_adjust,
    max_t_simultaneous_intervals,
    sha256_file,
    stratified_bootstrap_indices,
)


def _json_write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _tensor_error(relative_l2: float) -> dict[str, Any]:
    return {
        "shape": [1, EXPECTED_KV_HEADS, 1, EXPECTED_HEAD_DIM],
        "dtype": "torch.bfloat16",
        "max_abs": relative_l2,
        "mean_abs": relative_l2 / 2,
        "relative_l2": relative_l2,
        "cosine_error": min(relative_l2, 1.0),
        "actual_finite": True,
        "expected_finite": True,
    }


def _comparison(exact: bool) -> dict[str, Any]:
    agreements = [True] * 64 if exact else [True] * 32 + [False] * 32
    return {
        "exact_match": exact,
        "token_agreement": agreements,
        "token_agreement_rate": sum(agreements) / 64,
        "first_mismatch": None if exact else 32,
    }


def _random_indices(case_id: str, budget_label: str, count: int) -> list[int]:
    ranked = sorted(
        range(MAPPED_TOKENS),
        key=lambda token: (
            hashlib.sha256(
                f"e5-token-random-v1|{case_id}|{budget_label}|{token}".encode()
            ).digest(),
            token,
        ),
    )
    return sorted(ranked[:count])


def _selected_cells(
    spec: dict[str, Any], case_id: str
) -> tuple[list[int], list[int], str]:
    path_id = spec["path"]
    if path_id == GOLD_PATH:
        return list(range(MAPPED_TOKENS)), list(range(EXPECTED_LAYERS)), "both"
    if path_id == RAW_PATH:
        return [], list(range(EXPECTED_LAYERS)), "both"
    if spec["axis"] == "token":
        count = int(spec["token_count"])
        strategy = spec["strategy"]
        if strategy == "front":
            tokens = list(range(count))
        elif strategy == "center":
            start = (MAPPED_TOKENS - count) // 2
            tokens = list(range(start, start + count))
        elif strategy == "tail":
            tokens = list(range(MAPPED_TOKENS - count, MAPPED_TOKENS))
        elif strategy == "random":
            tokens = _random_indices(case_id, spec["budget_label"], count)
        else:
            tokens = list(range(MAPPED_TOKENS - count, MAPPED_TOKENS))
        return tokens, list(range(EXPECTED_LAYERS)), "both"
    if spec["axis"] == "layer":
        return (
            list(range(MAPPED_TOKENS)),
            list(range(spec["layer_start"], spec["layer_end_exclusive"])),
            "both",
        )
    if spec["axis"] == "component":
        return (
            list(range(MAPPED_TOKENS)),
            list(range(EXPECTED_LAYERS)),
            spec["components"],
        )
    raise AssertionError(f"no mapped-segment budget for {path_id}")


def _budget(spec: dict[str, Any], case_id: str) -> dict[str, Any] | None:
    path_id = spec["path"]
    if path_id == "pf_chunk_e4":
        return None
    if path_id == "tx_raw_gold_boundary_kv":
        return {
            "scope": "boundary token outside mapped L-1 denominator",
            "selected_boundary_tokens": 1,
            "components": "both",
            "selected_layers": EXPECTED_LAYERS,
        }
    tokens, layers, components = _selected_cells(spec, case_id)
    component_count = 2 if components == "both" else 1
    total = 2 * EXPECTED_LAYERS * EXPECTED_KV_HEADS * EXPECTED_HEAD_DIM * MAPPED_TOKENS
    restored = (
        len(tokens)
        * len(layers)
        * component_count
        * EXPECTED_KV_HEADS
        * EXPECTED_HEAD_DIM
    )
    result = {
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
        "logical_restored_elements": restored,
        "logical_total_segment_elements": total,
        "restored_element_fraction": restored / total,
        "logical_restored_bytes": restored * 2,
        "logical_total_segment_bytes": total * 2,
        "restored_byte_fraction": restored / total,
        "accounting_scope": (
            "logical overwritten tensor payload; not recomputation cost or measured traffic"
        ),
    }
    if path_id not in {
        "pf_chunk_e4",
        "pf_split_gold",
        "tx_raw",
        "tx_raw_gold_boundary_kv",
    }:
        result["selected_token_indices_sha256"] = canonical_sha256(tokens)
    return result


RECOVERY = {
    "pf_chunk_e4": 1.0,
    "pf_split_gold": 1.0,
    "tx_raw": 0.0,
    "tx_raw_gold_boundary_kv": 0.10,
    "token_front_q05": 0.65,
    "token_center_q05": 0.20,
    "token_tail_q05": 0.10,
    "token_random_q05": 0.12,
    "token_top_state_error_oracle_q05": 0.70,
    "token_front_q15": 0.80,
    "token_center_q15": 0.35,
    "token_tail_q15": 0.20,
    "token_random_q15": 0.25,
    "token_top_state_error_oracle_q15": 0.85,
    "token_front_q30": 0.90,
    "token_center_q30": 0.45,
    "token_tail_q30": 0.30,
    "token_random_q30": 0.35,
    "token_top_state_error_oracle_q30": 0.95,
    "layers_00_03": 0.60,
    "layers_04_07": 0.22,
    "layers_08_11": 0.20,
    "layers_12_15": 0.18,
    "layers_16_19": 0.15,
    "layers_20_23": 0.08,
    "gold_K_raw_V": 0.85,
    "raw_K_gold_V": 0.20,
}


def _path_result(
    spec: dict[str, Any],
    *,
    case_id: str,
    global_index: int,
    gold_correct: list[bool],
    raw_count: int,
    gold_count: int,
    run_greedy: bool,
) -> dict[str, Any]:
    path_id = spec["path"]
    recovery = RECOVERY[path_id]
    gap_count = gold_count - raw_count
    case_jitter = ((global_index + PATH_IDS.index(path_id)) % 3) - 1
    if path_id in {"pf_chunk_e4", GOLD_PATH}:
        candidate_count = gold_count
    elif path_id == RAW_PATH:
        candidate_count = raw_count
    else:
        candidate_count = raw_count + round(recovery * gap_count) + case_jitter
    candidate_count = max(0, min(64, candidate_count))
    candidate_correct = [index < candidate_count for index in range(64)]
    raw_kl = 1.0 + 0.002 * global_index
    target_kl = raw_kl * max(0.0, 1.0 - recovery)
    kl = [target_kl] * 64
    if path_id == "tx_raw_gold_boundary_kv":
        kl[0] = raw_kl
        remainder = max(0.0, (64 * target_kl - raw_kl) / 63)
        kl[1:] = [remainder] * 63
    if path_id in {"pf_chunk_e4", GOLD_PATH}:
        kl = [0.0] * 64
    candidate_nll = [1.0 + value for value in kl]
    top1_agreement = [index < candidate_count for index in range(64)]
    boundary_kl = (
        raw_kl if path_id in {RAW_PATH, "tx_raw_gold_boundary_kv"} else target_kl
    )
    relative = boundary_kl / 2
    cache_layers = [
        {
            "layer": layer,
            "key": _tensor_error(relative + layer * 1e-4),
            "value": _tensor_error(relative / 2 + layer * 1e-4),
        }
        for layer in range(EXPECTED_LAYERS)
    ]
    result: dict[str, Any] = {
        "boundary_logits_vs_pf_split": {
            "kl_nats": boundary_kl,
            "js_nats": min(boundary_kl / 4, 0.5),
            "total_variation": min(boundary_kl / 3, 1.0),
            "top1_agreement": float(recovery >= 0.5),
            "top5_set_agreement": min(1.0, recovery),
            "candidate_vs_gold_tensor": _tensor_error(relative),
        },
        "boundary_cache_vs_pf_split": {"position": 2559, "layers": cache_layers},
        "continuation": {
            "horizon": 64,
            "gold": {
                "corpus_top1_correct": gold_correct,
                "corpus_nll_nats": [1.0] * 64,
            },
            "candidate": {
                "corpus_top1_correct": candidate_correct,
                "corpus_nll_nats": candidate_nll,
            },
            "gold_vs_candidate": {
                "kl_pf_to_tx_nats": kl,
                "js_nats": [min(value / 4, 0.5) for value in kl],
                "total_variation": [min(value / 3, 1.0) for value in kl],
                "top1_agreement": top1_agreement,
            },
            "b0": {
                "tokens": 1,
                "candidate_accuracy": float(candidate_correct[0]),
                "candidate_mean_nll_nats": candidate_nll[0],
                "mean_kl_gold_to_candidate_nats": kl[0],
            },
            "b1_to_b63": {
                "tokens": 63,
                "candidate_accuracy": sum(candidate_correct[1:]) / 63,
                "candidate_mean_nll_nats": sum(candidate_nll[1:]) / 63,
                "mean_kl_gold_to_candidate_nats": sum(kl[1:]) / 63,
            },
        },
        "oracle_state_budget": _budget(spec, case_id),
        "greedy_64": None,
    }
    if run_greedy:
        exact = recovery >= 0.75
        result["greedy_64"] = {
            "candidate_sha256": hashlib.sha256(
                f"candidate|{case_id}|{path_id}".encode()
            ).hexdigest(),
            "gold_sha256": hashlib.sha256(f"gold|{case_id}".encode()).hexdigest(),
            "candidate_vs_gold": _comparison(exact),
            "candidate_vs_corpus": _comparison(exact),
        }
    return result


def _write_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    raw_root = tmp_path / "raw"
    output_root = tmp_path / "analysis"
    e4_root = tmp_path / "e4_cases"
    plan: list[dict[str, Any]] = []
    case_inputs: list[dict[str, Any]] = []
    for global_index in range(90):
        seed = CONTENT_SEEDS[global_index // 30]
        sample_id = f"synthetic-s{seed}-g{global_index:03d}"
        case_id = f"e5--{sample_id}"
        raw_count = 12 + global_index % 5
        gold_count = 48 + global_index % 3
        pf_correct = [index < gold_count for index in range(64)]
        tx_correct = [index < raw_count for index in range(64)]
        e4_path = e4_root / f"{sample_id}.json"
        _json_write(
            e4_path,
            {
                "sample_id": sample_id,
                "continuation": {
                    "pf": {"corpus_top1_correct": pf_correct},
                    "tx_b1": {"corpus_top1_correct": tx_correct},
                },
            },
        )
        entry = {
            "case_id": case_id,
            "sample_id": sample_id,
            "global_index": global_index,
            "content_seed": seed,
            "regime": PRIMARY_REGIME,
            "run_greedy_64": False,
            "token_hashes": {
                name: hashlib.sha256(f"{sample_id}|{name}".encode()).hexdigest()
                for name in ("A", "B", "C", "bridge", "target_prefix")
            },
            "e4_case": {"path": str(e4_path), "sha256": canonicalized_sha256_file(e4_path)},
        }
        plan.append(entry)
        case_inputs.append(
            {
                "entry": entry,
                "raw_count": raw_count,
                "gold_count": gold_count,
                "gold_correct": pf_correct,
            }
        )

    greedy_ids: list[str] = []
    for seed in CONTENT_SEEDS:
        group = [entry for entry in plan if entry["content_seed"] == seed]
        ranked = sorted(
            group,
            key=lambda entry: (
                hashlib.sha256(
                    f"e5-greedy-subset-v1|{entry['sample_id']}".encode()
                ).digest(),
                entry["sample_id"],
            ),
        )
        greedy_ids.extend(entry["sample_id"] for entry in ranked[:10])
    greedy_set = set(greedy_ids)
    for entry in plan:
        entry["run_greedy_64"] = entry["sample_id"] in greedy_set
    declared_greedy_ids = [
        entry["sample_id"] for entry in plan if entry["run_greedy_64"]
    ]

    provenance = {
        **FROZEN_E4_HASHES,
        "e5_protocol": PROTOCOL_SHA256,
        "e5_runner": hashlib.sha256(b"synthetic runner").hexdigest(),
        "intervention_helper": hashlib.sha256(b"synthetic intervention").hexdigest(),
        "cache_helper": hashlib.sha256(b"synthetic cache").hexdigest(),
        "rope_helper": hashlib.sha256(b"synthetic rope").hexdigest(),
        "model_config": hashlib.sha256(b"synthetic config").hexdigest(),
        "dataset_log": hashlib.sha256(b"synthetic dataset").hexdigest(),
        "model_manifest": hashlib.sha256(b"synthetic model").hexdigest(),
    }
    fingerprint_payload = {
        "schema_version": RUN_SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "protocol_sha256": PROTOCOL_SHA256,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "dtype": "torch.bfloat16",
        "attention_implementation": "eager",
        "workload": {"regime": PRIMARY_REGIME, "n": 2048, "l": 512, "b": 64},
        "num_shards": 2,
        "shard_assignment": "sample_global_index modulo 2",
        "paths": list(PATH_SPECS),
        "plan": plan,
        "greedy_subset": {
            "count": 30,
            "sample_ids": declared_greedy_ids,
            "canonical_sha256": canonical_sha256(declared_greedy_ids),
            "selection": ("lowest SHA256(e5-greedy-subset-v1|sample_id), ten per seed"),
        },
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
        "performance_claim_allowed": False,
        "provenance_sha256": provenance,
    }
    run_fingerprint = canonical_sha256(fingerprint_payload)
    manifest = {
        **fingerprint_payload,
        "run_fingerprint": run_fingerprint,
        "prepared_at": "synthetic",
        "status": "prepared_before_e5_model_execution",
    }
    _json_write(raw_root / "manifest.json", manifest)

    case_evidence: list[dict[str, Any]] = []
    accuracies = {path_id: [] for path_id in PATH_IDS}
    for item in case_inputs:
        entry = item["entry"]
        case_id = entry["case_id"]
        paths = {
            spec["path"]: _path_result(
                dict(spec),
                case_id=case_id,
                global_index=entry["global_index"],
                gold_correct=item["gold_correct"],
                raw_count=item["raw_count"],
                gold_count=item["gold_count"],
                run_greedy=entry["run_greedy_64"],
            )
            for spec in PATH_SPECS
        }
        for path_id, result in paths.items():
            accuracies[path_id].append(
                sum(result["continuation"]["candidate"]["corpus_top1_correct"]) / 64
            )
        payload = {
            "schema_version": CASE_SCHEMA_VERSION,
            "status": "complete",
            "case_id": case_id,
            "sample_id": entry["sample_id"],
            "global_index": entry["global_index"],
            "content_seed": entry["content_seed"],
            "regime": PRIMARY_REGIME,
            "n": 2048,
            "l": 512,
            "b": 64,
            "run_fingerprint": run_fingerprint,
            "protocol_sha256": PROTOCOL_SHA256,
            "shard": {"index": entry["global_index"] % 2, "count": 2},
            "oracle_address": True,
            "oracle_causal_intervention_not_a_deployable_repair": True,
            "run_greedy_64": entry["run_greedy_64"],
            "token_hashes": entry["token_hashes"],
            "e4_reproduction": {
                "expected_case": entry["e4_case"],
                "pf_chunk_boolean_correctness_exact": True,
                "tx_raw_boolean_correctness_exact": True,
                "aggregate_accuracy_tolerance_implied_by_exact_arrays": 1e-6,
            },
            "full_gold_hybrid_equals_pf_split": True,
            "immutable_segments_unchanged_across_conditions": True,
            "paths": paths,
            "instrumented_wall_seconds_not_a_performance_metric": 1.0,
            "contains_decoded_text": False,
            "contains_token_id_arrays": False,
            "completed_at": "synthetic",
        }
        shard = entry["global_index"] % 2
        case_path = raw_root / f"shard_{shard:03d}_of_002" / "cases" / f"{case_id}.json"
        _json_write(case_path, payload)
        case_evidence.append(
            {
                "case_id": case_id,
                "path": str(case_path),
                "sha256": canonicalized_sha256_file(case_path),
            }
        )

    aggregate = {
        path_id: float(np.mean(values)) for path_id, values in accuracies.items()
    }
    split_difference = abs(aggregate[GOLD_PATH] - aggregate["pf_chunk_e4"])
    completion = {
        "schema_version": COMPLETION_SCHEMA_VERSION,
        "status": "complete",
        "run_fingerprint": run_fingerprint,
        "complete_cases": 90,
        "greedy_cases": 30,
        "e4_reproduction_all_exact": True,
        "full_gold_hybrid_all_equal_pf_split": True,
        "aggregate_accuracy": {
            "pf_chunk_e4": aggregate["pf_chunk_e4"],
            "pf_split_gold": aggregate[GOLD_PATH],
            "tx_raw": aggregate[RAW_PATH],
            "absolute_pf_split_minus_pf_chunk": split_difference,
            "pf_split_schedule_gate_at_most_0.01": True,
        },
        "case_evidence": case_evidence,
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
        "completed_at": "synthetic",
    }
    _json_write(raw_root / "completion.json", completion)
    return raw_root, PROJECT_ROOT / "experiments/E5_PROTOCOL.md", output_root


def test_stratified_bootstrap_is_deterministic_and_keeps_stratum_sizes() -> None:
    strata = [11] * 3 + [23] * 2 + [47] * 4
    first = stratified_bootstrap_indices(strata, resamples=100, seed=BOOTSTRAP_SEED)
    second = stratified_bootstrap_indices(strata, resamples=100, seed=BOOTSTRAP_SEED)
    assert np.array_equal(first, second)
    labels = np.asarray(strata)
    for draw in first:
        assert Counter(labels[draw]) == Counter({11: 3, 23: 2, 47: 4})


def test_max_t_degenerate_conditions_and_centered_holm_contract() -> None:
    points = [0.25, 0.5]
    estimates = np.tile(np.asarray(points), (20, 1))
    family = max_t_simultaneous_intervals(points, estimates)
    assert family["critical_value"] == 0.0
    assert family["degenerate"] == [True, True]
    assert family["ci95_low"] == points
    assert family["ci95_high"] == points

    bootstrap = np.asarray([-0.1, 0.0, 0.1, 0.3])
    expected = (1 + 2) / (len(bootstrap) + 1)
    assert centered_bootstrap_p_value(0.2, bootstrap) == expected
    adjusted = holm_adjust([0.01, 0.04, 0.03])
    assert adjusted == pytest.approx([0.03, 0.06, 0.06])


def test_full_synthetic_e5_plan_writes_all_frozen_outputs(tmp_path: Path) -> None:
    raw_root, protocol, output_root = _write_fixture(tmp_path)
    analysis = analyze(
        raw_root=raw_root,
        protocol_path=protocol,
        output_root=output_root,
        source_root=tmp_path,
    )
    assert analysis["status"] == "complete"
    assert analysis["counts"] == {
        "complete_cases": 90,
        "case_path_rows": 2430,
        "paths_per_case": 27,
        "partial_interventions": 24,
        "greedy_cases": 30,
        "greedy_case_path_evaluations": 810,
    }
    assert analysis["statistics_contract"]["bootstrap_resamples"] == BOOTSTRAP_RESAMPLES
    assert len(analysis["path_statistics"]) == 27
    assert len(analysis["simultaneous_inference"]["normalized_recovery"]["paths"]) == 24
    assert len(analysis["preregistered_contrasts"]) == 8
    assert analysis["correctness_gates"]["all_gates_passed"] is True
    assert analysis["frozen_interpretation"]["localized_effect"] is True
    assert analysis["frozen_interpretation"]["dominant_component"] == "gold_K_raw_V"
    assert sorted(path.name for path in output_root.iterdir()) == [
        "analysis.json",
        "case_rows.csv",
        "group_rows.csv",
    ]
    with (output_root / "case_rows.csv").open(newline="", encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 2430
    with (output_root / "group_rows.csv").open(newline="", encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 27


def test_incomplete_case_plan_is_rejected_before_output(tmp_path: Path) -> None:
    raw_root, protocol, output_root = _write_fixture(tmp_path)
    next(raw_root.glob("shard_*/cases/*.json")).unlink()
    with pytest.raises(RuntimeError, match="exactly 90"):
        analyze(
            raw_root=raw_root,
            protocol_path=protocol,
            output_root=output_root,
            source_root=tmp_path,
        )
    assert not output_root.exists()


def test_wrong_frozen_random_mask_is_rejected(tmp_path: Path) -> None:
    raw_root, protocol, output_root = _write_fixture(tmp_path)
    case_path = next(raw_root.glob("shard_*/cases/*.json"))
    case = json.loads(case_path.read_text(encoding="utf-8"))
    budget = case["paths"]["token_random_q05"]["oracle_state_budget"]
    budget["selected_token_indices"][0] = budget["selected_token_indices"][1]
    _json_write(case_path, case)
    completion_path = raw_root / "completion.json"
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    for evidence in completion["case_evidence"]:
        if evidence["case_id"] == case["case_id"]:
            evidence["sha256"] = canonicalized_sha256_file(case_path)
    _json_write(completion_path, completion)
    with pytest.raises(RuntimeError, match="duplicate/out-of-range token indices"):
        analyze(
            raw_root=raw_root,
            protocol_path=protocol,
            output_root=output_root,
            source_root=tmp_path,
        )
    assert not output_root.exists()
