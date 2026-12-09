from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from e4e_analyze import (  # noqa: E402
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    CASE_SCHEMA_VERSION,
    COMPLETION_SCHEMA_VERSION,
    EXPECTED_CHECKPOINT,
    EXPECTED_RUNTIME,
    PROTOCOL_PATH,
    PROTOCOL_SHA256,
    RUN_SCHEMA_VERSION,
    SAMPLE_SCHEMA_VERSION,
    SHARD_SCHEMA_VERSION,
    analyze,
    bootstrap_indices,
    canonical_sha256,
    expected_provenance,
    repository_relative_or_input,
    sha256_file,
)


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _greedy(exact: bool = True) -> dict:
    values = [exact] * 64
    return {
        "exact_match": exact,
        "token_agreement": values,
        "token_agreement_rate": float(exact),
        "first_mismatch": None if exact else 0,
    }


def _fixture(tmp_path: Path, *, raw_loss: bool = False) -> tuple[Path, Path, Path]:
    samples = []
    for index in range(30):
        repo = ("flask", "requests", "httpx")[index // 10]
        samples.append(
            {
                "case_id": f"{repo}-{index:02d}",
                "global_index": index,
                "identity": {"repo": repo},
                "token_geometry": {
                    "n": 2048,
                    "l": 512,
                    "b": 64,
                    "source_start": 500,
                    "target_start": 2048,
                    "maximum_model_input_position_id": 2622,
                    "maximum_predicted_position_id": 2623,
                    "new_hunk_overlap_token_count": 20,
                    "new_hunk_overlap_tokens_in_first_b": 20,
                },
                "token_hashes": {
                    name: _hash(f"{index}-{name}")
                    for name in (
                        "A",
                        "B",
                        "prefix",
                        "old_window",
                        "source_header",
                        "target_header",
                    )
                },
            }
        )
    sample = {
        "schema_version": SAMPLE_SCHEMA_VERSION,
        "status": "frozen_before_e4e_model_forward",
        "protocol": {
            "path": "experiments/E4E_PROTOCOL.md",
            "version": "e4e-code-diff-replay-v1",
            "sha256": PROTOCOL_SHA256,
        },
        "builder": {
            "path": "scripts/prepare_e4e_code_diff.py",
            "sha256": canonicalized_sha256_file(PROJECT_ROOT / "scripts/prepare_e4e_code_diff.py"),
            "python": "3.12.3 synthetic",
            "runtime": {
                **EXPECTED_RUNTIME,
                "python_full_sha256": _hash("3.12.3 synthetic"),
            },
            "model_forward_executed": False,
        },
        "model": {
            "id": "HuggingFaceTB/SmolLM2-1.7B",
            "revision": "effd688a12921b4cc83e3312b6feb579f70f9c71",
            "dtype": "bfloat16",
            "attention_implementation": "eager",
        },
        "tokenizer": {},
        "geometry": {
            "n": 2048,
            "l": 512,
            "b": 64,
            "maximum_model_input_position_id": 2622,
            "maximum_predicted_position_id": 2623,
        },
        "repositories": [],
        "filter_count_log": {},
        "selection": {
            "pre_freeze_eligible_pool_counts": {
                "flask": 23,
                "requests": 18,
                "httpx": 88,
            },
            "selected_identity_sha256": (
                "0e1684df882fe9abc544d66f34f19ec743306410cf18165b4e9b915ca15c126c"
            ),
            "maximum_cases_per_path": 3,
        },
        "samples": samples,
        "assertions": {},
        "privacy": {},
    }
    sample["canonical_payload_sha256_without_this_field"] = canonical_sha256(sample)
    sample_path = tmp_path / "sample_manifest.json"
    _write_json(sample_path, sample)
    sample_sha = canonicalized_sha256_file(sample_path)

    rng = random.Random(BOOTSTRAP_SEED)
    plan = []
    for item in samples:
        methods = ["pf", "tx_b1"]
        rng.shuffle(methods)
        plan.append(
            {
                "case_id": item["case_id"],
                "global_index": item["global_index"],
                "repository": item["identity"]["repo"],
                "method_order": methods,
            }
        )
    raw_root = tmp_path / "raw"
    run_base = {
        "schema_version": RUN_SCHEMA_VERSION,
        "status": "prepared_before_e4e_model_execution",
        "model_id": "HuggingFaceTB/SmolLM2-1.7B",
        "model_revision": "effd688a12921b4cc83e3312b6feb579f70f9c71",
        "dtype": "torch.bfloat16",
        "attention_implementation": "eager",
        "runtime": {
            **EXPECTED_RUNTIME,
            "python_full_sha256": _hash("3.12.3 synthetic"),
        },
        "checkpoint": EXPECTED_CHECKPOINT,
        "determinism": {
            "cublas_workspace_config": ":4096:8",
            "tf32": False,
            "float32_matmul_precision": "highest",
            "deterministic_algorithms": True,
        },
        "quality_only": True,
        "timing_reportable": False,
        "methods": ["pf", "tx_b1"],
        "method_semantics": {
            "pf": "clone target-prefix cache and parallel-forward all 512 copied tokens",
            "tx_b1": "position-map source KV for 511 tokens and forward copied boundary token",
        },
        "geometry": {"n": 2048, "l": 512, "b": 64},
        "order_seed": BOOTSTRAP_SEED,
        "order_generation": "one Python random.Random stream over sample-manifest order",
        "num_shards": 2,
        "shard_assignment": "global_index modulo num_shards",
        "plan": plan,
        "provenance_sha256": expected_provenance(sample_path),
        "contains_source_code_text": False,
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
    }
    run_fingerprint = canonical_sha256(run_base)
    run = {
        **run_base,
        "run_fingerprint": run_fingerprint,
        "prepared_at": "2026-07-20T00:00:00Z",
    }
    run_path = raw_root / "manifest.json"
    _write_json(run_path, run)

    evidence = {0: [], 1: []}
    completion = []
    for entry, selected in zip(plan, samples, strict=True):
        pf_correct = [True] * 64
        tx_correct = [True] * 64
        agreement = [True] * 64
        if raw_loss:
            tx_correct[0] = False
            agreement[0] = False
        greedy_hash = _hash(f"greedy-{entry['case_id']}")
        case = {
            "schema_version": CASE_SCHEMA_VERSION,
            "status": "complete",
            "case_id": entry["case_id"],
            "global_index": entry["global_index"],
            "repository": entry["repository"],
            "method_order": entry["method_order"],
            "run_fingerprint": run_fingerprint,
            "sample_manifest_sha256": sample_sha,
            "protocol_sha256": PROTOCOL_SHA256,
            "shard": {"index": entry["global_index"] % 2, "count": 2},
            "oracle_address": True,
            "quality_only": True,
            "timing_reportable": False,
            "geometry": {
                "n": 2048,
                "l": 512,
                "b": 64,
                "source_start": 500,
                "target_start": 2048,
            },
            "new_hunk_overlap": {
                "new_hunk_overlap_token_count": 20,
                "new_hunk_overlap_tokens_in_first_b": 20,
                "fraction_of_b": 20 / 64,
            },
            "token_hashes": selected["token_hashes"],
            "continuation": {
                "horizon": 64,
                "pf": {
                    "corpus_top1_correct": pf_correct,
                    "corpus_nll_nats": [1.0] * 64,
                    "greedy_sha256": greedy_hash,
                    "greedy_vs_corpus": _greedy(),
                },
                "tx_b1": {
                    "corpus_top1_correct": tx_correct,
                    "corpus_nll_nats": [1.1] * 64,
                    "greedy_sha256": greedy_hash,
                    "greedy_vs_corpus": _greedy(),
                },
                "pf_vs_tx_b1": {
                    "kl_pf_to_tx_nats": [0.02] * 64,
                    "js_nats": [0.005] * 64,
                    "total_variation": [0.03] * 64,
                    "top1_agreement": agreement,
                    "greedy_exact_match": True,
                    "greedy_token_agreement": [True] * 64,
                    "greedy_token_agreement_rate": 1.0,
                    "greedy_first_mismatch": None,
                },
            },
            "correctness_gates": {
                "all_repository_blob_and_token_hashes_reconstructed_before_model_load": True,
                "pf_replay_cache_length": 2560,
                "tx_replay_cache_length": 2560,
                "pf_teacher_cache_length": 2623,
                "tx_teacher_cache_length": 2623,
                "prediction_horizon": 64,
                "alignment_first_logit_predicts_b0": True,
                "complete_method_paths_follow_frozen_order": True,
            },
            "contains_source_code_text": False,
            "contains_decoded_text": False,
            "contains_token_id_arrays": False,
            "completed_at": "2026-07-20T00:00:30Z",
        }
        shard_index = entry["global_index"] % 2
        case_path = (
            raw_root
            / f"shard_{shard_index:03d}_of_002"
            / "cases"
            / f"{entry['case_id']}.json"
        )
        _write_json(case_path, case)
        item = {
            "case_id": entry["case_id"],
            "path": str(case_path),
            "sha256": canonicalized_sha256_file(case_path),
        }
        evidence[shard_index].append(item)
        completion.append(item)
    for shard_index in range(2):
        guard_stamp = f"20260720T00000{shard_index}Z"
        guard_relative = (
            f"results/environment/remote/preflight/{guard_stamp}_gpu{shard_index}.txt"
        )
        guard_path = tmp_path / guard_relative
        guard_path.parent.mkdir(parents=True, exist_ok=True)
        guard_path.write_text(f"synthetic guard {shard_index}\n", encoding="utf-8")
        shard = {
            "schema_version": SHARD_SCHEMA_VERSION,
            "status": "complete",
            "run_fingerprint": run_fingerprint,
            "shard_index": shard_index,
            "num_shards": 2,
            "planned_case_ids": [
                entry["case_id"]
                for entry in plan
                if entry["global_index"] % 2 == shard_index
            ],
            "run_manifest": {
                "path": repository_relative_or_input(run_path),
                "sha256": canonicalized_sha256_file(run_path),
            },
            "runtime": {
                **EXPECTED_RUNTIME,
                "python_full_sha256": _hash("3.12.3 synthetic"),
                "cublas_workspace_config": ":4096:8",
                "deterministic_algorithms": True,
                "tf32": False,
                "float32_matmul_precision": "highest",
                "physical_gpu_index": shard_index,
                "visible_gpu": "NVIDIA RTX PRO 6000 synthetic",
                "guard_preflight": {
                    "path": guard_relative,
                    "sha256": canonicalized_sha256_file(guard_path),
                    "recorded_at": f"2026-07-20T00:00:0{shard_index}Z",
                    "age_seconds_at_validation": 1.0,
                    "mtime_age_seconds_at_validation": 1.0,
                    "physical_gpu_index": shard_index,
                    "preexisting_compute_process_count": 0,
                },
                "entry_nvidia_smi": {"rows_sha256": _hash(f"entry-{shard_index}")},
                "loaded_model": {
                    "model_class": "LlamaForCausalLM",
                    "config_class": "LlamaConfig",
                    "parameter_count": 1_711_376_384,
                    "parameter_dtype": "torch.bfloat16",
                    "num_hidden_layers": 24,
                    "num_attention_heads": 32,
                    "num_key_value_heads": 32,
                    "head_dim": 64,
                    "rope_parameters": {
                        "rope_theta": 130000,
                        "rope_type": "default",
                    },
                    "attention_implementation": "eager",
                    "tied_embeddings": True,
                },
            },
            "completed_cases": evidence[shard_index],
            "resume_skipped_cases": [],
            "failures": [],
            "started_at": "2026-07-20T00:01:00Z",
            "completed_at": "2026-07-20T00:02:00Z",
            "final_nvidia_smi": {"rows_sha256": _hash(f"final-{shard_index}")},
        }
        _write_json(raw_root / "shards" / f"shard-{shard_index:03d}-of-002.json", shard)
    _write_json(
        raw_root / "completion.json",
        {
            "schema_version": COMPLETION_SCHEMA_VERSION,
            "status": "complete",
            "run_fingerprint": run_fingerprint,
            "case_count": 30,
            "case_artifacts": completion,
            "contains_source_code_text": False,
            "contains_decoded_text": False,
            "contains_token_id_arrays": False,
            "completed_at": "2026-07-20T00:03:00Z",
        },
    )
    return raw_root, sample_path, tmp_path / "analysis"


def test_stratified_bootstrap_keeps_ten_cases_per_repository() -> None:
    strata = ["flask"] * 10 + ["requests"] * 10 + ["httpx"] * 10
    first = bootstrap_indices(strata, resamples=100, seed=BOOTSTRAP_SEED)
    second = bootstrap_indices(strata, resamples=100, seed=BOOTSTRAP_SEED)
    assert np.array_equal(first, second)
    labels = np.asarray(strata)
    for draw in first:
        assert {repo: int(np.sum(labels[draw] == repo)) for repo in strata[::10]} == {
            "flask": 10,
            "requests": 10,
            "httpx": 10,
        }


def test_full_quality_equivalent_fixture_passes_and_writes_three_artifacts(
    tmp_path: Path,
) -> None:
    raw_root, sample_path, output_root = _fixture(tmp_path)
    result = analyze(
        raw_root=raw_root,
        sample_manifest_path=sample_path,
        protocol_path=PROTOCOL_PATH,
        output_root=output_root,
        guard_artifact_root=tmp_path,
    )
    assert result["verdict"] == "PASS_CODE_DIFF_QUALITY_SIDE_ONLY"
    assert result["quality_gate"]["passed"] is True
    assert result["quality_gate"]["greedy_em64_numerator"] == 30
    assert result["counts"]["bootstrap_resamples"] == BOOTSTRAP_RESAMPLES
    assert sorted(path.name for path in output_root.iterdir()) == [
        "analysis.json",
        "case_rows.csv",
        "per_step_rows.csv",
    ]


def test_one_token_per_case_loss_is_a_frozen_no_go(tmp_path: Path) -> None:
    raw_root, sample_path, output_root = _fixture(tmp_path, raw_loss=True)
    result = analyze(
        raw_root=raw_root,
        sample_manifest_path=sample_path,
        protocol_path=PROTOCOL_PATH,
        output_root=output_root,
        guard_artifact_root=tmp_path,
    )
    assert result["verdict"] == "NO_GO_CODE_DIFF_QUALITY"
    assert result["quality_gate"]["point_loss_at_most_one_percentage_point"] is False
    assert (
        result["quality_gate"][
            "teacher_disagreement_point_at_most_one_percentage_point"
        ]
        is False
    )
    assert result["quality_gate"]["immediate_top1_agreement_at_least_0_99"] is False


def test_analyzer_rejects_incomplete_shard_even_when_cases_exist(
    tmp_path: Path,
) -> None:
    raw_root, sample_path, output_root = _fixture(tmp_path)
    shard_path = raw_root / "shards/shard-000-of-002.json"
    shard = json.loads(shard_path.read_text(encoding="utf-8"))
    shard["status"] = "running"
    _write_json(shard_path, shard)
    with pytest.raises(RuntimeError, match="shard completion"):
        analyze(
            raw_root=raw_root,
            sample_manifest_path=sample_path,
            protocol_path=PROTOCOL_PATH,
            output_root=output_root,
            guard_artifact_root=tmp_path,
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("prepared_at", "2026-07-20T00:01:01Z", "before run preparation"),
        ("guard_recorded_at", "2026-07-20T00:01:01Z", "recorded after"),
        ("guard_age", 62.0, "validation postdates"),
    ],
)
def test_analyzer_rejects_preparation_or_guard_chronology_drift(
    tmp_path: Path, field: str, value: object, message: str
) -> None:
    raw_root, sample_path, output_root = _fixture(tmp_path)
    if field == "prepared_at":
        run_path = raw_root / "manifest.json"
        run = json.loads(run_path.read_text(encoding="utf-8"))
        run["prepared_at"] = value
        _write_json(run_path, run)
        for shard_index in range(2):
            shard_path = raw_root / "shards" / f"shard-{shard_index:03d}-of-002.json"
            shard = json.loads(shard_path.read_text(encoding="utf-8"))
            shard["run_manifest"]["sha256"] = canonicalized_sha256_file(run_path)
            _write_json(shard_path, shard)
    else:
        shard_path = raw_root / "shards/shard-000-of-002.json"
        shard = json.loads(shard_path.read_text(encoding="utf-8"))
        guard = shard["runtime"]["guard_preflight"]
        if field == "guard_recorded_at":
            guard["recorded_at"] = value
            guard["path"] = (
                "results/environment/remote/preflight/"
                "20260720T000101Z_gpu0.txt"
            )
            guard_path = tmp_path / guard["path"]
            guard_path.write_text("synthetic guard 0\n", encoding="utf-8")
            guard["sha256"] = canonicalized_sha256_file(guard_path)
        else:
            guard["age_seconds_at_validation"] = value
        _write_json(shard_path, shard)
    with pytest.raises(RuntimeError, match=message):
        analyze(
            raw_root=raw_root,
            sample_manifest_path=sample_path,
            protocol_path=PROTOCOL_PATH,
            output_root=output_root,
            guard_artifact_root=tmp_path,
        )
