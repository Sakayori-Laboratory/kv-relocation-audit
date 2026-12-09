from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest
import torch


transformers = pytest.importorskip("transformers")
if transformers.__version__ != "5.14.1":
    pytest.skip(
        "E4 runner helpers are pinned to transformers==5.14.1",
        allow_module_level=True,
    )


PROJECT_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from e4_wikitext_replay import (  # noqa: E402
    atomic_create_json,
    atomic_replace_json,
    case_artifact_path,
    corpus_distribution_metrics,
    frozen_case_plan,
    load_and_validate_existing_case,
    reconstruct_regime_tokens,
    resolve_project_path,
    sequence_comparison,
    shard_case_plan,
    verify_frozen_source_hashes,
)
from prepare_e4_wikitext import build_sample_manifest  # noqa: E402


def synthetic_manifest() -> tuple[list[int], dict]:
    stream = list(range(100_000))
    manifest = build_sample_manifest(
        stream,
        dataset_evidence={},
        tokenizer_evidence={},
        builder_sha256="synthetic",
    )
    return stream, manifest


def test_relative_cli_paths_resolve_under_project_root() -> None:
    resolved = resolve_project_path(Path("results/raw/remote/e4/example"))
    assert resolved == (PROJECT_ROOT / "results/raw/remote/e4/example").resolve()
    assert resolved.relative_to(PROJECT_ROOT.resolve()).as_posix() == (
        "results/raw/remote/e4/example"
    )


def test_reconstruction_verifies_every_hash_and_rejects_tampering() -> None:
    stream, manifest = synthetic_manifest()
    sample = manifest["samples"][0]
    rebuilt = reconstruct_regime_tokens(stream, sample, "primary_n2048_l512")
    assert len(rebuilt["target_prefix"]) == 2048
    assert rebuilt["target_prefix"][128:640] == rebuilt["A"]

    tampered = copy.deepcopy(sample)
    tampered["regimes"]["primary_n2048_l512"]["token_hashes"]["B"] = "0" * 64
    with pytest.raises(RuntimeError, match="B hash mismatch"):
        reconstruct_regime_tokens(stream, tampered, "primary_n2048_l512")


def test_frozen_orders_precede_two_way_modulo_sharding() -> None:
    _, manifest = synthetic_manifest()
    first = frozen_case_plan(manifest)
    second = frozen_case_plan(manifest)
    assert first == second
    assert len(first) == 190
    shard0 = shard_case_plan(first, shard_index=0, num_shards=2)
    shard1 = shard_case_plan(first, shard_index=1, num_shards=2)
    assert len(shard0) == len(shard1) == 95
    assert {entry["case_id"] for entry in shard0}.isdisjoint(
        entry["case_id"] for entry in shard1
    )
    assert {entry["case_id"] for entry in shard0 + shard1} == {
        entry["case_id"] for entry in first
    }
    assert all(entry["global_index"] % 2 == 0 for entry in shard0)
    assert all(entry["global_index"] % 2 == 1 for entry in shard1)
    path = case_artifact_path(
        Path("raw"), shard0[0], shard_index=0, num_shards=2
    )
    assert path.parent.as_posix() == "raw/shard_000_of_002/cases"
    assert path.name == f"{shard0[0]['case_id']}.json"


def test_distribution_metrics_align_initial_and_63_teacher_predictions() -> None:
    gold_ids = torch.tensor([[0, 1]], dtype=torch.long)
    pf = torch.tensor([[[4.0, 0.0, -1.0], [0.0, 4.0, -1.0]]])
    tx = pf.clone()
    # Exercise the helper with its frozen horizon without creating token IDs in output.
    pf = pf.repeat(1, 32, 1)
    tx = tx.repeat(1, 32, 1)
    gold_ids = gold_ids.repeat(1, 32)
    metrics = corpus_distribution_metrics(pf, tx, gold_ids)
    assert len(metrics["pf"]["corpus_nll_nats"]) == 64
    assert all(metrics["pf"]["corpus_top1_correct"])
    assert all(metrics["tx_b1"]["corpus_top1_correct"])
    assert all(value == pytest.approx(0.0) for value in metrics["pf_vs_tx_b1"]["kl_pf_to_tx_nats"])
    assert all(metrics["pf_vs_tx_b1"]["top1_agreement"])
    serialized = json.dumps(metrics)
    assert "token_ids" not in serialized


def test_sequence_comparison_has_no_token_values() -> None:
    gold = list(range(64))
    candidate = list(gold)
    candidate[7] = 999
    metrics = sequence_comparison(candidate, gold)
    assert metrics["exact_match"] is False
    assert metrics["first_mismatch"] == 7
    assert metrics["token_agreement_rate"] == pytest.approx(63 / 64)
    assert candidate not in metrics.values() and gold not in metrics.values()


def test_atomic_case_create_refuses_overwrite_and_progress_replace_is_complete(
    tmp_path: Path,
) -> None:
    case_path = tmp_path / "case.json"
    atomic_create_json(case_path, {"status": "complete", "value": 1})
    with pytest.raises(FileExistsError):
        atomic_create_json(case_path, {"status": "complete", "value": 2})
    assert json.loads(case_path.read_text()) == {"status": "complete", "value": 1}

    progress = tmp_path / "nested" / "shard.json"
    atomic_replace_json(progress, {"status": "running"})
    atomic_replace_json(progress, {"status": "complete"})
    assert json.loads(progress.read_text()) == {"status": "complete"}
    assert not list(progress.parent.glob(".*.tmp"))


def test_frozen_source_hash_check_rejects_drift() -> None:
    from e4_wikitext_replay import FROZEN_SOURCE_SHA256

    verify_frozen_source_hashes(dict(FROZEN_SOURCE_SHA256))
    drifted = dict(FROZEN_SOURCE_SHA256)
    drifted["generic_rope_helper"] = "0" * 64
    with pytest.raises(RuntimeError, match="generic_rope_helper"):
        verify_frozen_source_hashes(drifted)


def test_resume_rejects_deliberately_corrupt_case_identity(tmp_path: Path) -> None:
    _, manifest = synthetic_manifest()
    entry = frozen_case_plan(manifest)[0]
    sample = manifest["samples"][entry["global_index"]]
    record = sample["regimes"][entry["regime"]]
    fingerprint = "frozen-test-fingerprint"
    payload = {
        "schema_version": "e4-wikitext2-replay-case-v1",
        "status": "complete",
        "case_id": entry["case_id"],
        "sample_id": entry["sample_id"],
        "content_seed": entry["content_seed"],
        "global_index": entry["global_index"],
        "regime": entry["regime"],
        "n": record["n"],
        "l": record["l"],
        "b": record["b"],
        "copy_ratio": record["copy_ratio"],
        "sample_manifest_sha256": (
            "a5c268fe349d038f70821bef051cc1a2114e06f2f8bcf74250014917ecd220e8"
        ),
        "protocol_sha256": (
            "f880b82e8dc28d56287986f9337e629223a014b1ec207c8093da306d51bbbb7c"
        ),
        "run_fingerprint": fingerprint,
        "shard": {"index": 0, "count": 2},
        "oracle_address": True,
        "method_order": entry["method_order"],
        "token_hashes": record["token_hashes"],
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
        "continuation": {},
        "timing": {},
    }
    path = tmp_path / "case.json"
    atomic_create_json(path, payload)
    _, observed_sha = load_and_validate_existing_case(
        path,
        plan_entry=entry,
        sample_manifest=manifest,
        run_fingerprint=fingerprint,
        shard_index=0,
        num_shards=2,
    )
    assert observed_sha == __import__("hashlib").sha256(path.read_bytes()).hexdigest()

    corrupt = dict(payload)
    corrupt["token_hashes"] = dict(payload["token_hashes"])
    corrupt["token_hashes"]["A"] = "0" * 64
    atomic_replace_json(path, corrupt)
    with pytest.raises(RuntimeError, match="token_hashes"):
        load_and_validate_existing_case(
            path,
            plan_entry=entry,
            sample_manifest=manifest,
            run_fingerprint=fingerprint,
            shard_index=0,
            num_shards=2,
        )
