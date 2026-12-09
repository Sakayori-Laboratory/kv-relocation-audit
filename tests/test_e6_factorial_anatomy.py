from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import copy
import json
import math
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

import e6_factorial_anatomy as e6  # noqa: E402


def frozen_plan() -> list[dict]:
    manifest = e6.load_verified_sample_manifest(
        PROJECT_ROOT / e6.FROZEN_PARENT_FILES["e4_sample_manifest"][0]
    )
    return e6.primary_case_plan(manifest)


def _budget(spec: dict) -> dict:
    tokens, layers, components = e6.expected_mask(spec)
    component_count = 2 if components == "both" else 1
    total = (
        2
        * e6.EXPECTED_LAYERS
        * e6.EXPECTED_KV_HEADS
        * e6.EXPECTED_HEAD_DIM
        * e6.MAPPED_TOKENS
    )
    restored = (
        len(tokens)
        * len(layers)
        * component_count
        * e6.EXPECTED_KV_HEADS
        * e6.EXPECTED_HEAD_DIM
    )
    result = {
        "total_tokens": e6.MAPPED_TOKENS,
        "selected_tokens": len(tokens),
        "selected_token_indices": list(tokens),
        "token_fraction": len(tokens) / e6.MAPPED_TOKENS,
        "total_layers": e6.EXPECTED_LAYERS,
        "selected_layers": len(layers),
        "selected_layer_indices": list(layers),
        "layer_fraction": len(layers) / e6.EXPECTED_LAYERS,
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
    if spec["path"] not in {e6.RAW_PATH, e6.GOLD_PATH}:
        result["selected_token_indices_sha256"] = e6.canonical_sha256(list(tokens))
    return result


def synthetic_case(entry: dict, fingerprint: str) -> dict:
    parent = json.loads(
        (PROJECT_ROOT / entry["e5_case"]["path"]).read_text(encoding="utf-8")
    )
    paths = {}
    for spec in e6.PATH_SPECS:
        e6_path = spec["path"]
        source = e6.E5_ANCHORS.get(e6_path, "tx_raw")
        result = copy.deepcopy(parent["paths"][source])
        result["oracle_state_budget"] = _budget(spec)
        paths[e6_path] = result
    reproduction = e6.anchor_reproduction(
        paths, parent, run_greedy=entry["run_greedy_64"]
    )
    return {
        "schema_version": e6.CASE_SCHEMA_VERSION,
        "status": "complete",
        "case_id": entry["case_id"],
        "sample_id": entry["sample_id"],
        "global_index": entry["global_index"],
        "content_seed": entry["content_seed"],
        "regime": e6.PRIMARY_REGIME,
        "n": e6.N_TOKENS,
        "l": e6.L_TOKENS,
        "b": e6.B_TOKENS,
        "run_fingerprint": fingerprint,
        "protocol_sha256": e6.PROTOCOL_SHA256,
        "shard": {"index": entry["global_index"] % 2, "count": 2},
        "oracle_address": True,
        "oracle_causal_interaction_not_a_deployable_repair": True,
        "run_greedy_64": entry["run_greedy_64"],
        "token_hashes": entry["token_hashes"],
        "path_order": list(e6.PATH_IDS),
        "e5_case": entry["e5_case"],
        "e5_anchor_reproduction": reproduction,
        "full_gold_hybrid_equals_pf_split": True,
        "immutable_segments_unchanged_across_conditions": True,
        "paths": paths,
        "instrumented_wall_seconds_not_a_performance_metric": 1.0,
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
        "completed_at": "2026-07-20T00:00:00Z",
    }


def _unit_runtime(output_root: Path, physical_gpu: int = 0) -> dict:
    preflight_path = sorted(
        (PROJECT_ROOT / "results/environment/remote/preflight").glob(
            f"*_gpu{physical_gpu}.txt"
        )
    )[-1]
    return {
        "python": "3.12.3 (unit test)",
        "torch": e6.EXPECTED_TORCH_VERSION,
        "transformers": e6.EXPECTED_TRANSFORMERS_VERSION,
        "cuda_runtime": e6.EXPECTED_CUDA_RUNTIME,
        "visible_gpu": "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
        "physical_gpu_index": physical_gpu,
        "cuda_visible_devices": str(physical_gpu),
        "cublas_workspace_config": e6.EXPECTED_CUBLAS_WORKSPACE_CONFIG,
        "last_logit_forward_kwarg": "logits_to_keep",
        "manifest_sha256": canonicalized_sha256_file(output_root / "manifest.json"),
        "gpu_guard_preflight": {
            "path": preflight_path.relative_to(PROJECT_ROOT).as_posix(),
            "sha256": canonicalized_sha256_file(preflight_path),
        },
    }


def _failed_shard_fixture(
    output_root: Path, *, status: str
) -> tuple[dict, dict, Path]:
    entry = frozen_plan()[0]
    manifest = {
        "run_fingerprint": "fingerprint",
        "prepared_at": "2026-07-20T00:00:00Z",
        "plan": [entry],
    }
    e6.atomic_replace_json(output_root / "manifest.json", manifest)
    shard_path = output_root / "shards/shard-000-of-002.json"
    state, prior = e6.build_shard_attempt_state(
        output_root=output_root,
        shard_path=shard_path,
        manifest=manifest,
        selected=[entry],
        shard_index=0,
        runtime=_unit_runtime(output_root),
        previous=None,
        attempt_started_at="2026-07-20T00:00:01Z",
    )
    assert prior == {}
    failure_path = (
        output_root
        / "shard_000_of_002/failures"
        / entry["case_id"]
        / "attempt-000.json"
    )
    e6.atomic_create_json(
        failure_path,
        {
            "case_id": entry["case_id"],
            "attempt_index": 0,
            "error_type": "RuntimeError",
            "sanitized_error_code": "e6_case_execution_failed",
            "contains_decoded_text": False,
            "contains_token_id_arrays": False,
            "failed_at": "2026-07-20T00:00:02Z",
        },
    )
    failure_record = {
        "case_id": entry["case_id"],
        "attempt_index": 0,
        "path": e6.public_case_evidence_path(output_root, failure_path),
        "sha256": canonicalized_sha256_file(failure_path),
    }
    state["failures"] = [failure_record]
    state["failure_history"] = [failure_record]
    state["status"] = status
    if status == "retryable_failed":
        state["attempt_finished_at"] = "2026-07-20T00:00:03Z"
    e6.atomic_replace_json(shard_path, state)
    return manifest, entry, shard_path


def test_grid_is_exact_cartesian_product_plus_raw_and_tiny_budget() -> None:
    assert len(e6.PATH_IDS) == len(set(e6.PATH_IDS)) == 13
    assert e6.PATH_IDS[0] == "tx_raw"
    expected = {
        e6.path_id(token, layer, component)
        for token, _ in e6.TOKEN_SCOPES
        for layer, _ in e6.LAYER_SCOPES
        for component in e6.COMPONENT_SCOPES
    }
    assert set(e6.PATH_IDS[1:]) == expected
    tiny = e6.PATH_SPECS[e6.PATH_IDS.index(e6.TINY_PATH)]
    assert math.isclose(tiny["oracle_fraction"], 26 / 511 * 4 / 24 * 0.5)
    tokens, layers, components = e6.expected_mask(tiny)
    assert tokens == tuple(range(485, 511))
    assert layers == (8, 9, 10, 11)
    assert components == "value"


def test_plan_binds_exact_e5_cases_and_greedy_subset() -> None:
    plan = frozen_plan()
    assert len(plan) == 90
    assert [sum(item["content_seed"] == seed for item in plan) for seed in (11, 23, 47)] == [
        30,
        30,
        30,
    ]
    assert [
        sum(item["content_seed"] == seed and item["run_greedy_64"] for item in plan)
        for seed in (11, 23, 47)
    ] == [10, 10, 10]
    for entry in plan:
        parent = PROJECT_ROOT / entry["e5_case"]["path"]
        assert parent.is_file()
        assert canonicalized_sha256_file(parent) == entry["e5_case"]["sha256"]
    assert len(e6.shard_plan(plan, shard_index=0, num_shards=2)) == 45
    assert len(e6.shard_plan(plan, shard_index=1, num_shards=2)) == 45


def test_prepare_only_manifest_is_cpu_safe_idempotent_and_drift_rejecting(
    tmp_path: Path,
) -> None:
    plan = frozen_plan()
    payload = e6.build_fingerprint_payload(plan, {"e6_runner": "unit-test"})
    first, path = e6.ensure_prepared_manifest(tmp_path, payload)
    second, _ = e6.ensure_prepared_manifest(tmp_path, payload)
    assert first == second
    assert first["status"] == "prepared_before_e6_model_execution"
    assert path.is_file()
    drift = copy.deepcopy(payload)
    drift["paths"][1]["token_count"] = 510
    with pytest.raises(RuntimeError, match="payload differs"):
        e6.ensure_prepared_manifest(tmp_path, drift)


def test_candidate_prepare_only_path_does_not_import_gpu_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The parent thread performs the final protocol-hash freeze after audit.
    monkeypatch.setattr(
        e6,
        "PROTOCOL_SHA256",
        canonicalized_sha256_file(PROJECT_ROOT / "experiments/E6_PROTOCOL.md"),
    )
    e6.main(["--prepare-only", "--output-root", str(tmp_path / "prepared")])
    manifest = json.loads(
        (tmp_path / "prepared/manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["paths"] == list(e6.PATH_SPECS)
    assert len(manifest["plan"]) == 90
    assert manifest["greedy_subset"]["count"] == 30


def test_case_validation_recomputes_parent_anchors_and_rejects_tampering() -> None:
    entry = frozen_plan()[0]
    fingerprint = "synthetic-e6-fingerprint"
    payload = synthetic_case(entry, fingerprint)
    e6.validate_existing_case(
        payload,
        entry,
        run_fingerprint=fingerprint,
        shard_index=entry["global_index"] % 2,
    )

    anchor_tamper = copy.deepcopy(payload)
    anchor_tamper["paths"][e6.RAW_PATH]["continuation"]["candidate"][
        "corpus_top1_correct"
    ][0] ^= True
    with pytest.raises(RuntimeError, match="inconsistent|anchor reproduction"):
        e6.validate_existing_case(
            anchor_tamper,
            entry,
            run_fingerprint=fingerprint,
            shard_index=0,
        )

    kl_tamper = copy.deepcopy(payload)
    kl_tamper["paths"][e6.RAW_PATH]["boundary_logits_vs_pf_split"]["kl_nats"] += 1e-4
    with pytest.raises(RuntimeError, match="scientific-result anchor reproduction"):
        e6.validate_existing_case(
            kl_tamper,
            entry,
            run_fingerprint=fingerprint,
            shard_index=0,
        )

    boundary_tamper = copy.deepcopy(payload)
    boundary_tamper["paths"][e6.RAW_PATH]["boundary_cache_vs_pf_split"]["layers"][
        0
    ]["value"]["relative_l2"] += 1e-4
    with pytest.raises(RuntimeError, match="scientific-result anchor reproduction"):
        e6.validate_existing_case(
            boundary_tamper,
            entry,
            run_fingerprint=fingerprint,
            shard_index=0,
        )

    budget_tamper = copy.deepcopy(payload)
    budget_tamper["paths"][e6.TINY_PATH]["oracle_state_budget"][
        "selected_tokens"
    ] += 1
    with pytest.raises(RuntimeError, match="budget field selected_tokens"):
        e6.validate_existing_case(
            budget_tamper,
            entry,
            run_fingerprint=fingerprint,
            shard_index=0,
        )


def test_privacy_gate_and_running_peer_finalizer_behavior(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="forbidden text field"):
        e6.assert_public_payload({"nested": {"decoded_text": "private"}})
    with pytest.raises(RuntimeError, match="forbidden token-ID field"):
        e6.assert_public_payload({"nested": {"prediction_ids": [1, 2, 3]}})
    plan = frozen_plan()
    manifest = {
        "run_fingerprint": "fingerprint",
        "prepared_at": "2026-07-20T00:00:00Z",
        "plan": plan,
    }
    e6.atomic_replace_json(tmp_path / "manifest.json", manifest)
    preflight_path = sorted(
        (PROJECT_ROOT / "results/environment/remote/preflight").glob("*_gpu0.txt")
    )[-1]
    shard0 = {
        "schema_version": e6.SHARD_SCHEMA_VERSION,
        "status": "running",
        "run_fingerprint": "fingerprint",
        "shard_index": 0,
        "num_shards": 2,
        "planned_case_ids": [
            item["case_id"] for item in plan if item["global_index"] % 2 == 0
        ],
        "completed_cases": [],
        "resume_skipped_cases": [],
        "failures": [],
        "failure_history": [],
        "attempt_index": 0,
        "attempt_history": [],
        "runtime": {
            "python": "3.12.3 (unit test)",
            "torch": e6.EXPECTED_TORCH_VERSION,
            "transformers": e6.EXPECTED_TRANSFORMERS_VERSION,
            "cuda_runtime": e6.EXPECTED_CUDA_RUNTIME,
            "visible_gpu": "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
            "physical_gpu_index": 0,
            "cuda_visible_devices": "0",
            "cublas_workspace_config": e6.EXPECTED_CUBLAS_WORKSPACE_CONFIG,
            "last_logit_forward_kwarg": "logits_to_keep",
            "manifest_sha256": canonicalized_sha256_file(tmp_path / "manifest.json"),
            "gpu_guard_preflight": {
                "path": preflight_path.relative_to(PROJECT_ROOT).as_posix(),
                "sha256": canonicalized_sha256_file(preflight_path),
            },
        },
        "started_at": "2026-07-20T00:00:01Z",
        "attempt_started_at": "2026-07-20T00:00:01Z",
    }
    e6.atomic_replace_json(tmp_path / "shards/shard-000-of-002.json", shard0)
    assert e6.finalize_if_complete(tmp_path, manifest, require_complete=False) is None
    bad_time = copy.deepcopy(shard0)
    bad_time["started_at"] = "2026-07-19T23:59:59Z"
    e6.atomic_replace_json(tmp_path / "shards/shard-000-of-002.json", bad_time)
    with pytest.raises(RuntimeError, match="started before"):
        e6.finalize_if_complete(tmp_path, manifest, require_complete=False)

    case_entry = plan[0]
    case_path = e6.case_artifact_path(tmp_path, case_entry, shard_index=0)
    e6.atomic_create_json(case_path, synthetic_case(case_entry, "fingerprint"))
    case_digest = canonicalized_sha256_file(case_path)
    duplicate = copy.deepcopy(shard0)
    record = {"case_id": case_entry["case_id"], "sha256": case_digest}
    duplicate["completed_cases"] = [record]
    duplicate["resume_skipped_cases"] = [record]
    e6.atomic_replace_json(tmp_path / "shards/shard-000-of-002.json", duplicate)
    with pytest.raises(RuntimeError, match="overlaps"):
        e6.finalize_if_complete(tmp_path, manifest, require_complete=False)

    shard0["run_fingerprint"] = "drift"
    e6.atomic_replace_json(tmp_path / "shards/shard-000-of-002.json", shard0)
    with pytest.raises(RuntimeError, match="shard identity differs"):
        e6.finalize_if_complete(tmp_path, manifest, require_complete=False)


def test_strict_nested_schema_and_synchronized_tamper_are_rejected(
    tmp_path: Path,
) -> None:
    entry = frozen_plan()[0]
    payload = synthetic_case(entry, "fingerprint")
    extra_boundary = copy.deepcopy(payload)
    extra_boundary["paths"][e6.RAW_PATH]["boundary_logits_vs_pf_split"][
        "prediction_ids"
    ] = [1]
    with pytest.raises(RuntimeError, match="boundary-logits schema differs"):
        e6.validate_existing_case(
            extra_boundary, entry, run_fingerprint="fingerprint", shard_index=0
        )
    extra_continuation = copy.deepcopy(payload)
    extra_continuation["paths"][e6.RAW_PATH]["continuation"]["extra"] = 1
    with pytest.raises(RuntimeError, match="continuation metrics differ"):
        e6.validate_existing_case(
            extra_continuation, entry, run_fingerprint="fingerprint", shard_index=0
        )
    extra_greedy = copy.deepcopy(payload)
    extra_greedy["paths"][e6.RAW_PATH]["greedy_64"]["candidate_vs_gold"][
        "extra"
    ] = 1
    with pytest.raises(RuntimeError, match="sequence-comparison schema differs"):
        e6.validate_existing_case(
            extra_greedy, entry, run_fingerprint="fingerprint", shard_index=0
        )

    case_path = tmp_path / "case.json"
    e6.atomic_create_json(case_path, payload)
    original_digest = canonicalized_sha256_file(case_path)
    original_record = {
        "case_id": entry["case_id"],
        "path": e6.public_case_evidence_path(tmp_path, case_path),
        "sha256": original_digest,
    }
    e6.validate_case_evidence_record(
        original_record,
        output_root=tmp_path,
        case_path=case_path,
        entry=entry,
        shard_digest=original_digest,
    )
    wrong_path_record = {**original_record, "path": "cases/redirected.json"}
    with pytest.raises(RuntimeError, match="identity/path/hash"):
        e6.validate_case_evidence_record(
            wrong_path_record,
            output_root=tmp_path,
            case_path=case_path,
            entry=entry,
            shard_digest=original_digest,
        )
    tampered = copy.deepcopy(payload)
    tampered["instrumented_wall_seconds_not_a_performance_metric"] = 2.0
    e6.atomic_replace_json(case_path, tampered)
    synchronized_completion_record = {
        **original_record,
        "sha256": canonicalized_sha256_file(case_path),
    }
    with pytest.raises(RuntimeError, match="independent shard evidence"):
        e6.validate_case_evidence_record(
            synchronized_completion_record,
            output_root=tmp_path,
            case_path=case_path,
            entry=entry,
            shard_digest=original_digest,
        )


def test_parent_completion_lineage_and_live_dependency_drift_are_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = json.loads(
        (PROJECT_ROOT / e6.FROZEN_PARENT_FILES["e5_manifest"][0]).read_text()
    )
    completion = json.loads(
        (PROJECT_ROOT / e6.FROZEN_PARENT_FILES["e5_completion"][0]).read_text()
    )
    evidence = e6._validate_e5_completion_payload(completion, manifest)
    assert len(evidence) == 90
    tampered = copy.deepcopy(completion)
    tampered["case_evidence"][0]["case_id"] = "e5--wrong"
    with pytest.raises(RuntimeError, match="differs from its run plan"):
        e6._validate_e5_completion_payload(tampered, manifest)

    original_sha = e6.sha256_file
    metrics_path = (PROJECT_ROOT / "src/direct_kv/metrics.py").resolve()

    def drifted_sha(path: Path) -> str:
        if Path(path).resolve() == metrics_path:
            return "0" * 64
        return original_sha(Path(path))

    monkeypatch.setattr(e6, "sha256_file", drifted_sha)
    with pytest.raises(RuntimeError, match="distribution_metrics_helper"):
        e6.verify_parent_files()


def test_first_prepare_cleanliness_and_timestamp_validation(tmp_path: Path) -> None:
    plan = frozen_plan()
    payload = e6.build_fingerprint_payload(plan, {"e6_runner": "unit-test"})
    dirty = tmp_path / "dirty"
    (dirty / "shard_000_of_002/cases").mkdir(parents=True)
    (dirty / "shard_000_of_002/cases/preexisting.json").write_text("{}")
    with pytest.raises(RuntimeError, match="otherwise empty output root"):
        e6.ensure_prepared_manifest(dirty, payload)

    clean = tmp_path / "clean"
    manifest, _ = e6.ensure_prepared_manifest(clean, payload)
    malformed = copy.deepcopy(manifest)
    malformed["prepared_at"] = "not-a-utc-time"
    with pytest.raises(RuntimeError, match="UTC Z timestamp"):
        e6.validate_prepared_manifest(malformed, payload)


def test_retryable_failed_resume_success_preserves_failure_audit_chain(
    tmp_path: Path,
) -> None:
    manifest, entry, shard_path = _failed_shard_fixture(
        tmp_path, status="retryable_failed"
    )
    previous = json.loads(shard_path.read_text())
    assert (
        e6._validate_shard_manifest(
            previous,
            manifest,
            tmp_path,
            shard_index=0,
            allow_running=True,
            allow_retryable_failures=True,
        )
        is None
    )
    with pytest.raises(RuntimeError, match="not finalizable"):
        e6._validate_shard_manifest(
            previous,
            manifest,
            tmp_path,
            shard_index=0,
            allow_running=True,
        )

    resumed, prior = e6.build_shard_attempt_state(
        output_root=tmp_path,
        shard_path=shard_path,
        manifest=manifest,
        selected=[entry],
        shard_index=0,
        runtime=_unit_runtime(tmp_path),
        previous=previous,
        attempt_started_at="2026-07-20T00:00:04Z",
    )
    assert prior == {}
    assert resumed["status"] == "running"
    assert resumed["attempt_index"] == 1
    assert resumed["failures"] == []
    assert resumed["failure_history"] == previous["failure_history"]
    assert len(resumed["attempt_history"]) == 1
    e6.atomic_replace_json(shard_path, resumed)

    case_path = e6.case_artifact_path(tmp_path, entry, shard_index=0)
    case = synthetic_case(entry, "fingerprint")
    case["completed_at"] = "2026-07-20T00:00:05Z"
    e6.atomic_create_json(case_path, case)
    resumed["completed_cases"] = [
        {"case_id": entry["case_id"], "sha256": canonicalized_sha256_file(case_path)}
    ]
    resumed["status"] = "complete"
    resumed["completed_at"] = "2026-07-20T00:00:06Z"
    e6.atomic_replace_json(shard_path, resumed)
    complete_hashes = e6._validate_shard_manifest(
        resumed,
        manifest,
        tmp_path,
        shard_index=0,
        allow_running=False,
    )
    assert complete_hashes == {entry["case_id"]: canonicalized_sha256_file(case_path)}
    assert resumed["failure_history"] == previous["failure_history"]
    for record in resumed["failure_history"]:
        assert canonicalized_sha256_file(
            e6._resolve_public_output_path(tmp_path, record["path"])
        ) == record["sha256"]


def test_running_failure_crash_can_resume_without_swallowing_failure(
    tmp_path: Path,
) -> None:
    manifest, entry, shard_path = _failed_shard_fixture(tmp_path, status="running")
    previous = json.loads(shard_path.read_text())
    assert previous["failures"] == previous["failure_history"]
    with pytest.raises(RuntimeError, match="predates the previous attempt"):
        e6.build_shard_attempt_state(
            output_root=tmp_path,
            shard_path=shard_path,
            manifest=manifest,
            selected=[entry],
            shard_index=0,
            runtime=_unit_runtime(tmp_path),
            previous=previous,
            attempt_started_at="2026-07-20T00:00:00Z",
        )
    resumed, _ = e6.build_shard_attempt_state(
        output_root=tmp_path,
        shard_path=shard_path,
        manifest=manifest,
        selected=[entry],
        shard_index=0,
        runtime=_unit_runtime(tmp_path),
        previous=previous,
        attempt_started_at="2026-07-20T00:00:04Z",
    )
    assert resumed["attempt_index"] == 1
    assert resumed["failures"] == []
    assert resumed["failure_history"] == previous["failure_history"]
    assert resumed["attempt_history"][0]["status"] == "running"
    archived = e6._resolve_public_output_path(
        tmp_path, resumed["attempt_history"][0]["path"]
    )
    assert canonicalized_sha256_file(archived) == resumed["attempt_history"][0]["sha256"]
    hash_tamper = copy.deepcopy(resumed)
    hash_tamper["resumed_from_shard_sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match="resumed-from hash"):
        e6._validate_shard_manifest(
            hash_tamper,
            manifest,
            tmp_path,
            shard_index=0,
            allow_running=True,
            allow_retryable_failures=True,
        )


def test_complete_shard_repeat_is_immutable_noop(tmp_path: Path) -> None:
    manifest, entry, shard_path = _failed_shard_fixture(
        tmp_path, status="retryable_failed"
    )
    previous = json.loads(shard_path.read_text())
    resumed, _ = e6.build_shard_attempt_state(
        output_root=tmp_path,
        shard_path=shard_path,
        manifest=manifest,
        selected=[entry],
        shard_index=0,
        runtime=_unit_runtime(tmp_path),
        previous=previous,
        attempt_started_at="2026-07-20T00:00:04Z",
    )
    case_path = e6.case_artifact_path(tmp_path, entry, shard_index=0)
    case = synthetic_case(entry, "fingerprint")
    case["completed_at"] = "2026-07-20T00:00:05Z"
    e6.atomic_create_json(case_path, case)
    resumed["completed_cases"] = [
        {"case_id": entry["case_id"], "sha256": canonicalized_sha256_file(case_path)}
    ]
    resumed["status"] = "complete"
    resumed["completed_at"] = "2026-07-20T00:00:06Z"
    e6.atomic_replace_json(shard_path, resumed)
    completion_path = tmp_path / "completion.json"
    e6.atomic_create_json(completion_path, {"immutable_sentinel": True})
    shard_before = shard_path.read_bytes()
    completion_before = completion_path.read_bytes()
    first = e6.complete_shard_noop_if_present(
        tmp_path, manifest, shard_index=0, resume=True
    )
    second = e6.complete_shard_noop_if_present(
        tmp_path, manifest, shard_index=0, resume=True
    )
    assert first == second
    assert shard_path.read_bytes() == shard_before
    assert completion_path.read_bytes() == completion_before
    with pytest.raises(RuntimeError, match="must not start another attempt"):
        e6.build_shard_attempt_state(
            output_root=tmp_path,
            shard_path=shard_path,
            manifest=manifest,
            selected=[entry],
            shard_index=0,
            runtime=_unit_runtime(tmp_path),
            previous=resumed,
            attempt_started_at="2026-07-20T00:00:07Z",
        )
