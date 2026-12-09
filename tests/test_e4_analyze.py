from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from e4_analyze import (  # noqa: E402
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    CASE_SCHEMA_VERSION,
    CONTINUATION_TOKENS,
    PRIMARY_REGIME,
    PROTOCOL_VERSION,
    REGIME_SALTS,
    REGIME_SPECS,
    RUN_SCHEMA_VERSION,
    SAMPLE_SCHEMA_VERSION,
    SHARD_SCHEMA_VERSION,
    analyze,
    bootstrap_indices,
    build_group,
    canonical_payload_sha256,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _token_hashes(sample_index: int, regime_index: int) -> dict[str, str]:
    return {
        name: hashlib.sha256(
            f"{sample_index}|{regime_index}|{name}".encode()
        ).hexdigest()
        for name in ("A", "B", "C", "bridge", "target_prefix")
    }


def _write_fixture(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    protocol = tmp_path / "E4_PROTOCOL.md"
    protocol.write_text(
        "synthetic frozen E4 protocol for CPU tests\n", encoding="utf-8"
    )
    samples = []
    for global_index in range(90):
        content_seed = (11, 23, 47)[global_index // 30]
        sample_id = f"synthetic-s{content_seed}-g{global_index:03d}"
        regimes = {}
        for regime_index, (regime, spec) in enumerate(REGIME_SPECS.items()):
            regimes[regime] = {
                "n": spec["n"],
                "l": spec["l"],
                "b": spec["b"],
                "copy_ratio": spec["l"] / (spec["l"] + spec["b"]),
                "token_hashes": _token_hashes(global_index, regime_index),
            }
        samples.append(
            {
                "sample_id": sample_id,
                "content_seed": content_seed,
                "global_index": global_index,
                "regimes": regimes,
            }
        )
    manifest = {
        "schema_version": SAMPLE_SCHEMA_VERSION,
        "protocol": {"version": PROTOCOL_VERSION, "sha256": _sha256(protocol)},
        "samples": samples,
    }
    manifest["canonical_payload_sha256_without_this_field"] = canonical_payload_sha256(
        manifest
    )
    sample_manifest = tmp_path / "sample_manifest.json"
    sample_manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    sample_manifest_sha256 = _sha256(sample_manifest)

    raw_root = tmp_path / "raw"
    plan = []
    for regime, spec in REGIME_SPECS.items():
        schedule = random.Random(BOOTSTRAP_SEED + REGIME_SALTS[regime])
        for global_index in range(spec["expected_cases"]):
            sample = samples[global_index]
            methods = ["pf", "tx_b1"]
            schedule.shuffle(methods)
            plan.append(
                {
                    "case_id": f"{regime}--{sample['sample_id']}",
                    "sample_id": sample["sample_id"],
                    "global_index": global_index,
                    "content_seed": sample["content_seed"],
                    "regime": regime,
                    "method_order": methods,
                }
            )
    fingerprint_payload = {
        "schema_version": RUN_SCHEMA_VERSION,
        "plan": plan,
        "num_shards": 2,
        "warmups_per_method_per_regime_per_gpu": 10,
    }
    run_fingerprint = canonical_payload_sha256(fingerprint_payload)
    run_manifest = {
        **fingerprint_payload,
        "run_fingerprint": run_fingerprint,
        "created_at": "synthetic",
        "planned_cases": 190,
        "contains_corpus_or_token_id_arrays": False,
    }
    raw_root.mkdir(parents=True)
    run_manifest_path = raw_root / "manifest.json"
    run_manifest_path.write_text(
        json.dumps(run_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    case_evidence: dict[int, list[dict[str, str]]] = {0: [], 1: []}
    for regime_index, (regime, spec) in enumerate(REGIME_SPECS.items()):
        schedule = random.Random(BOOTSTRAP_SEED + REGIME_SALTS[regime])
        for global_index in range(spec["expected_cases"]):
            sample = samples[global_index]
            methods = ["pf", "tx_b1"]
            schedule.shuffle(methods)
            order = {method: index for index, method in enumerate(methods)}
            correct = [index % 2 == 0 for index in range(CONTINUATION_TOKENS)]
            agrees = [True] * CONTINUATION_TOKENS
            greedy_hash = hashlib.sha256(
                f"greedy|{regime}|{global_index}".encode()
            ).hexdigest()
            case = {
                "schema_version": CASE_SCHEMA_VERSION,
                "status": "complete",
                "case_id": f"{regime}--{sample['sample_id']}",
                "sample_id": sample["sample_id"],
                "content_seed": sample["content_seed"],
                "global_index": global_index,
                "regime": regime,
                "n": spec["n"],
                "l": spec["l"],
                "b": spec["b"],
                "copy_ratio": spec["l"] / (spec["l"] + spec["b"]),
                "sample_manifest_sha256": sample_manifest_sha256,
                "protocol_sha256": _sha256(protocol),
                "run_fingerprint": run_fingerprint,
                "shard": {"index": global_index % 2, "count": 2},
                "oracle_address": True,
                "method_order": methods,
                "contains_decoded_text": False,
                "contains_token_id_arrays": False,
                "token_hashes": sample["regimes"][regime]["token_hashes"],
                "continuation": {
                    "horizon": CONTINUATION_TOKENS,
                    "pf": {
                        "corpus_top1_correct": correct,
                        "corpus_nll_nats": [2.0] * CONTINUATION_TOKENS,
                        "greedy_sha256": greedy_hash,
                        "greedy_vs_corpus": {
                            "exact_match": True,
                            "token_agreement": [True] * CONTINUATION_TOKENS,
                            "token_agreement_rate": 1.0,
                            "first_mismatch": None,
                        },
                    },
                    "tx_b1": {
                        "corpus_top1_correct": correct,
                        "corpus_nll_nats": [2.1] * CONTINUATION_TOKENS,
                        "greedy_sha256": greedy_hash,
                        "greedy_vs_corpus": {
                            "exact_match": True,
                            "token_agreement": [True] * CONTINUATION_TOKENS,
                            "token_agreement_rate": 1.0,
                            "first_mismatch": None,
                        },
                    },
                    "pf_vs_tx_b1": {
                        "kl_pf_to_tx_nats": [0.02] * CONTINUATION_TOKENS,
                        "js_nats": [0.005] * CONTINUATION_TOKENS,
                        "total_variation": [0.03] * CONTINUATION_TOKENS,
                        "top1_agreement": agrees,
                        "greedy_exact_match": True,
                        "greedy_token_agreement": [True] * CONTINUATION_TOKENS,
                        "greedy_token_agreement_rate": 1.0,
                        "greedy_first_mismatch": None,
                    },
                },
                "timing": {
                    "input_prefill": {
                        "cuda_end_to_end_ms": 20.0,
                        "host_wall_ms": 21.0,
                        "peak_incremental_allocated_bytes": 1_000_000,
                    },
                    "pf": {
                        "method_order_index": order["pf"],
                        "phase_cuda_ms": {"replay": 6.0, "continuation": 4.0},
                        "replay_completion_cuda_ms": 6.0,
                        "task_completion_cuda_ms": 10.0,
                        "task_completion_host_wall_ms": 11.0,
                        "peak_incremental_allocated_bytes": 2_000_000,
                        "replay_workload_accounting": {"copied_tokens": spec["l"]},
                    },
                    "tx_b1": {
                        "method_order_index": order["tx_b1"],
                        "phase_cuda_ms": {"replay": 4.0, "continuation": 4.0},
                        "replay_completion_cuda_ms": 4.0,
                        "task_completion_cuda_ms": 8.0,
                        "task_completion_host_wall_ms": 9.0,
                        "peak_incremental_allocated_bytes": 2_100_000,
                        "replay_workload_accounting": {"mapped_tokens": spec["l"] - 1},
                    },
                },
                "timing_scope": {
                    "input_prefill_separate_and_not_credited_to_replay": True,
                    "task_completion_includes_replay_and_fixed_64_greedy_tokens": True,
                    "quality_recomputation_excluded_from_timing": True,
                    "fixed_horizon_ignores_eos": True,
                    "byte_counts_are_analytical_minimum_not_measured_hbm": True,
                },
            }
            shard_index = global_index % 2
            case_dir = raw_root / f"shard_{shard_index:03d}_of_002" / "cases"
            case_dir.mkdir(parents=True, exist_ok=True)
            case_path = case_dir / f"{case['case_id']}.json"
            case_path.write_text(
                json.dumps(case, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            case_evidence[shard_index].append(
                {
                    "case_id": case["case_id"],
                    "path": str(case_path),
                    "sha256": _sha256(case_path),
                }
            )
    shards_root = raw_root / "shards"
    shards_root.mkdir()
    for shard_index in (0, 1):
        planned_ids = [
            entry["case_id"]
            for entry in plan
            if entry["global_index"] % 2 == shard_index
        ]
        shard_manifest = {
            "schema_version": SHARD_SCHEMA_VERSION,
            "status": "complete",
            "run_fingerprint": run_fingerprint,
            "shard_index": shard_index,
            "num_shards": 2,
            "planned_case_ids": planned_ids,
            "run_manifest": {
                "path": str(run_manifest_path),
                "sha256": _sha256(run_manifest_path),
            },
            "completed_cases": case_evidence[shard_index],
            "resume_skipped_cases": [],
            "failures": [],
        }
        (shards_root / f"shard-{shard_index:03d}-of-002.json").write_text(
            json.dumps(shard_manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    output_root = tmp_path / "analysis"
    return raw_root, sample_manifest, protocol, output_root


def test_stratified_bootstrap_keeps_complete_cluster_stratum_sizes() -> None:
    strata = [11] * 3 + [23] * 2 + [47] * 4
    first = bootstrap_indices(strata, resamples=50, seed=BOOTSTRAP_SEED)
    second = bootstrap_indices(strata, resamples=50, seed=BOOTSTRAP_SEED)
    assert np.array_equal(first, second)
    labels = np.asarray(strata)
    for draw in first:
        assert {seed: int(np.sum(labels[draw] == seed)) for seed in (11, 23, 47)} == {
            11: 3,
            23: 2,
            47: 4,
        }


def test_full_synthetic_plan_aggregates_token_metrics_and_passes_gate(
    tmp_path: Path,
) -> None:
    raw_root, sample_manifest, protocol, output_root = _write_fixture(tmp_path)
    analysis = analyze(
        raw_root=raw_root,
        sample_manifest_path=sample_manifest,
        protocol_path=protocol,
        output_root=output_root,
    )
    assert analysis["counts"]["atomic_case_files"] == 190
    assert analysis["statistics_contract"]["bootstrap_resamples"] == BOOTSTRAP_RESAMPLES
    assert (
        analysis["primary_decision"]["e4_task_accuracy_outcome"]
        == "PASS_E4_TASK_ACCURACY_COMPONENT"
    )
    assert (
        analysis["primary_decision"]["cross_stage_full_frozen_positive_region"][
            "status"
        ]
        == "NOT_DETERMINED_BY_E4_ANALYZER_ALONE"
    )
    primary = analysis["group_statistics"][0]
    assert primary["metric_summaries"]["pf_corpus_top1_accuracy"]["mean"] == 0.5
    assert primary["metric_summaries"]["tx_b1_corpus_nll_nats"][
        "mean"
    ] == pytest.approx(2.1)
    assert primary["metric_summaries"]["pf_minus_tx_b1_cuda_ms"][
        "bootstrap_mean_ci95_low"
    ] == pytest.approx(2.0)
    assert primary["pf_over_tx_b1_cuda_speedup"]["ratio_of_means"] == pytest.approx(
        1.25
    )
    assert primary["task_accuracy_gate"]["passed"] is True
    assert sorted(path.name for path in output_root.iterdir()) == [
        "analysis.json",
        "case_rows.csv",
        "group_rows.csv",
    ]
    with (output_root / "case_rows.csv").open(newline="", encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 190


def test_one_point_five_six_percent_loss_strictly_fails_task_gate() -> None:
    rows = []
    defaults = {
        metric: 0.0
        for metric in (
            "pf_corpus_top1_accuracy",
            "tx_b1_corpus_top1_accuracy",
            "tx_minus_pf_corpus_top1_accuracy",
            "pf_corpus_nll_nats",
            "tx_b1_corpus_nll_nats",
            "tx_minus_pf_corpus_nll_nats",
            "pf_to_tx_kl_nats",
            "pf_tx_js_nats",
            "pf_tx_total_variation",
            "pf_tx_top1_agreement",
            "immediate_top1_agreement",
            "pf_tx_greedy_token_agreement",
            "pf_corpus_greedy_token_agreement",
            "tx_b1_corpus_greedy_token_agreement",
            "pf_tx_greedy_em64",
            "pf_corpus_greedy_em64",
            "tx_b1_corpus_greedy_em64",
            "input_prefill_cuda_ms",
            "input_prefill_host_wall_ms",
            "input_prefill_peak_incremental_allocated_bytes",
            "pf_replay_completion_cuda_ms",
            "tx_b1_replay_completion_cuda_ms",
            "pf_minus_tx_b1_replay_cuda_ms",
            "pf_task_completion_cuda_ms",
            "tx_b1_task_completion_cuda_ms",
            "pf_minus_tx_b1_cuda_ms",
            "pf_task_completion_host_wall_ms",
            "tx_b1_task_completion_host_wall_ms",
            "pf_minus_tx_b1_host_wall_ms",
            "pf_peak_incremental_allocated_bytes",
            "tx_b1_peak_incremental_allocated_bytes",
            "tx_minus_pf_peak_incremental_allocated_bytes",
        )
    }
    for global_index in range(90):
        row = dict(defaults)
        row.update(
            {
                "global_index": global_index,
                "content_seed": (11, 23, 47)[global_index // 30],
                "pf_corpus_top1_accuracy": 0.5,
                "tx_b1_corpus_top1_accuracy": 31 / 64,
                "tx_minus_pf_corpus_top1_accuracy": -1 / 64,
                "pf_corpus_nll_nats": 2.0,
                "tx_b1_corpus_nll_nats": 2.1,
                "immediate_top1_agreement": 1.0,
                "pf_tx_greedy_em64": 1.0,
                "pf_task_completion_cuda_ms": 10.0,
                "tx_b1_task_completion_cuda_ms": 8.0,
                "pf_minus_tx_b1_cuda_ms": 2.0,
            }
        )
        rows.append(row)
    group = build_group(PRIMARY_REGIME, rows)
    assert group["task_accuracy_gate"][
        "point_pf_minus_tx_accuracy_loss"
    ] == pytest.approx(1 / 64)
    assert group["task_accuracy_gate"]["passed"] is False
    assert (
        group["secondary_e4_observed_components"]["all_observed_components_passed"]
        is False
    )


def test_incomplete_plan_is_rejected_before_any_output(tmp_path: Path) -> None:
    raw_root, sample_manifest, protocol, output_root = _write_fixture(tmp_path)
    next(raw_root.rglob("cases/*.json")).unlink()
    with pytest.raises(RuntimeError, match="expected exactly 190"):
        analyze(
            raw_root=raw_root,
            sample_manifest_path=sample_manifest,
            protocol_path=protocol,
            output_root=output_root,
        )
    assert not output_root.exists()


def test_shard_case_hash_mismatch_is_rejected(tmp_path: Path) -> None:
    raw_root, sample_manifest, protocol, output_root = _write_fixture(tmp_path)
    shard_path = raw_root / "shards" / "shard-000-of-002.json"
    shard = json.loads(shard_path.read_text(encoding="utf-8"))
    shard["completed_cases"][0]["sha256"] = "0" * 64
    shard_path.write_text(
        json.dumps(shard, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="case SHA mismatch"):
        analyze(
            raw_root=raw_root,
            sample_manifest_path=sample_manifest,
            protocol_path=protocol,
            output_root=output_root,
        )
    assert not output_root.exists()
