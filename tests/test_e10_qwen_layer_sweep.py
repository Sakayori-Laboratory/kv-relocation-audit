from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import hashlib
import json
from pathlib import Path

import pytest

from experiments import e10_qwen_layer_sweep as e10


def _sample_manifest() -> dict:
    samples = []
    global_index = 0
    for seed in (11, 23, 47):
        for rank in range(30):
            samples.append(
                {
                    "sample_id": f"qwen25-wt2-s{seed}-r{rank:02d}-g{global_index:03d}",
                    "global_index": global_index,
                    "content_seed": seed,
                    "regimes": {
                        e10.qwen.PRIMARY_REGIME: {
                            "n": 2048,
                            "l": 512,
                            "b": 64,
                            "token_hashes": {
                                "prefix": hashlib.sha256(
                                    f"prefix-{global_index}".encode()
                                ).hexdigest(),
                                "span": hashlib.sha256(
                                    f"span-{global_index}".encode()
                                ).hexdigest(),
                            },
                        }
                    },
                }
            )
            global_index += 1
    return {"samples": samples}


def test_normalized_depth_partition_is_exhaustive_and_preserves_middle() -> None:
    specs = e10.normalized_depth_blocks()
    assert len(specs) == 6
    assert [spec["layer_indices"] for spec in specs] == [
        [0, 1, 2, 3, 4],
        [5, 6, 7, 8],
        [9, 10, 11, 12, 13],
        [14, 15, 16, 17, 18],
        [19, 20, 21, 22],
        [23, 24, 25, 26, 27],
    ]
    assert [layer for spec in specs for layer in spec["layer_indices"]] == list(
        range(28)
    )
    assert specs[2]["path"] == e10.MIDDLE_PATH
    assert tuple(spec["path"] for spec in specs) == e10.BLOCK_PATHS


@pytest.mark.parametrize("variant", sorted(e10.qwen.MODEL_SPECS))
def test_case_plan_reuses_exact_order_without_greedy(variant: str) -> None:
    plan = e10.case_plan(_sample_manifest(), variant=variant)
    assert len(plan) == 90
    assert [entry["global_index"] for entry in plan] == list(range(90))
    assert {entry["content_seed"] for entry in plan} == {11, 23, 47}
    assert all(entry["case_id"].startswith(f"e10--{variant}--") for entry in plan)
    assert all("greedy" not in key for entry in plan for key in entry)
    assert len(e10.shard_plan(plan, shard_index=0)) == 45
    assert len(e10.shard_plan(plan, shard_index=1)) == 45


def test_fingerprint_binds_no_timing_or_greedy() -> None:
    manifest = {
        "canonical_payload_sha256_without_this_field": "a" * 64,
    }
    plan = e10.case_plan(_sample_manifest(), variant="qwen2p5_1p5b_base")
    payload = e10.fingerprint_payload(
        spec=e10.qwen.MODEL_SPECS["qwen2p5_1p5b_base"],
        sample_manifest=manifest,
        plan=plan,
        provenance={"protocol": e10.PROTOCOL_SHA256},
    )
    assert payload["paths"][0]["path"] == e10.GOLD_PATH
    assert payload["paths"][1]["path"] == e10.RAW_PATH
    assert [path["path"] for path in payload["paths"][2:]] == list(e10.BLOCK_PATHS)
    assert payload["timing_claim_allowed"] is False
    assert payload["greedy_generation_allowed"] is False
    assert payload["oracle_interventions_are_not_repairs"] is True


def test_prepared_manifest_requires_exact_reconstruction() -> None:
    payload = {"schema_version": e10.RUN_SCHEMA_VERSION, "value": 3}
    manifest = {
        **payload,
        "run_fingerprint": e10.qwen.canonical_sha256(payload),
        "prepared_at": "2026-07-21T00:00:00Z",
        "status": "prepared_before_any_e10_model_forward",
    }
    e10.validate_manifest(manifest, payload)
    changed = dict(manifest)
    changed["value"] = 4
    with pytest.raises(RuntimeError, match="reconstructed contract"):
        e10.validate_manifest(changed, payload)


def test_protocol_sidecar_matches_protocol_bytes() -> None:
    root = Path(__file__).resolve().parents[1]
    protocol = root / "experiments/E10_QWEN_LAYER_SWEEP_PROTOCOL.md"
    sidecar = root / "experiments/E10_QWEN_LAYER_SWEEP_PROTOCOL.sha256"
    assert canonicalized_sha256_file(protocol) == e10.PROTOCOL_SHA256
    assert sidecar.read_text(encoding="utf-8").strip() == (
        f"{e10.PROTOCOL_SHA256}  E10_QWEN_LAYER_SWEEP_PROTOCOL.md"
    )


def test_persisted_path_validation_is_order_independent_but_exact() -> None:
    canonical_round_trip = json.loads(
        json.dumps({path: {} for path in e10.PATH_IDS}, sort_keys=True)
    )
    assert tuple(canonical_round_trip) != e10.PATH_IDS
    e10._validate_persisted_path_set(canonical_round_trip)  # pylint: disable=protected-access

    missing = dict(canonical_round_trip)
    missing.pop(next(iter(missing)))
    with pytest.raises(RuntimeError, match="path set"):
        e10._validate_persisted_path_set(missing)  # pylint: disable=protected-access

    extra = {**canonical_round_trip, "undeclared_path": {}}
    with pytest.raises(RuntimeError, match="path set"):
        e10._validate_persisted_path_set(extra)  # pylint: disable=protected-access


def test_parent_evidence_hashes_are_still_exact() -> None:
    observed = e10.verify_parent_files()
    assert set(observed) == set(e10.PARENT_FROZEN_FILES)


def test_parent_case_binding_is_resolved_through_completion_ledger() -> None:
    binding = e10._verified_parent_case_binding(  # pylint: disable=protected-access
        "qwen2p5_1p5b_base--qwen25-wt2-s11-r00-g000",
        variant="qwen2p5_1p5b_base",
    )
    path = Path(__file__).resolve().parents[1] / binding["path"]
    assert path.is_file()
    assert e10.canonicalized_sha256_file(path) == binding["sha256"]
