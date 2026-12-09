from __future__ import annotations

import copy
import hashlib
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import e4e_code_diff_replay as e4e_runner  # noqa: E402
from e4e_code_diff_replay import (  # noqa: E402
    build_prepared_run_payload,
    case_artifact_path,
    finalize_if_complete,
    frozen_case_plan,
    latest_guard_preflight,
    load_prepared_run_manifest,
    prepare_run_manifest,
    sanitized_failure_payload,
    shard_case_plan,
    validate_complete_shard_resume,
    validate_e0_evidence,
    validate_existing_case_identity,
)


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def synthetic_manifest() -> dict:
    samples = []
    for index in range(30):
        repo = ("flask", "requests", "httpx")[index // 10]
        samples.append(
            {
                "case_id": f"{repo}-{index:02d}",
                "global_index": index,
                "identity": {"repo": repo},
                "token_hashes": {
                    name: _hash(f"{index}-{name}") for name in ("A", "B", "prefix")
                },
                "token_geometry": {"source_start": 500},
            }
        )
    return {"samples": samples}


def test_frozen_execution_order_precedes_modulo_sharding() -> None:
    manifest = synthetic_manifest()
    first = frozen_case_plan(manifest)
    second = frozen_case_plan(manifest)
    assert first == second
    assert len(first) == 30
    assert all(sorted(entry["method_order"]) == ["pf", "tx_b1"] for entry in first)
    shard0 = shard_case_plan(first, shard_index=0, num_shards=2)
    shard1 = shard_case_plan(first, shard_index=1, num_shards=2)
    assert len(shard0) == len(shard1) == 15
    assert {entry["case_id"] for entry in shard0}.isdisjoint(
        entry["case_id"] for entry in shard1
    )
    path = case_artifact_path(Path("raw"), shard0[0], shard_index=0, num_shards=2)
    assert path.parent.as_posix() == "raw/shard_000_of_002/cases"


def test_prepare_is_immutable_and_execution_requires_exact_prepared_payload(
    tmp_path: Path,
) -> None:
    plan = frozen_case_plan(synthetic_manifest())
    provenance = {"protocol": "a" * 64, "sample_manifest": "b" * 64}
    contract = build_prepared_run_payload(
        plan=plan,
        provenance=provenance,
        runtime={"python": [3, 12, 3]},
        checkpoint={"parameter_count": 1_711_376_384},
        num_shards=2,
    )
    prepared, path = prepare_run_manifest(tmp_path, contract)
    assert prepared["status"] == "prepared_before_e4e_model_execution"
    loaded, loaded_path = load_prepared_run_manifest(tmp_path, contract)
    assert loaded == prepared and loaded_path == path

    drift = copy.deepcopy(contract)
    drift["order_seed"] += 1
    with pytest.raises(RuntimeError, match="fingerprint"):
        load_prepared_run_manifest(tmp_path, drift)


def test_case_identity_rejects_timing_or_token_hash_drift() -> None:
    manifest = synthetic_manifest()
    entry = frozen_case_plan(manifest)[0]
    sample = manifest["samples"][0]
    kwargs = {
        "plan_entry": entry,
        "sample": sample,
        "run_fingerprint": "run-fingerprint",
        "sample_manifest_sha256": "c" * 64,
        "shard_index": 0,
        "num_shards": 2,
    }
    payload = {
        "schema_version": "e4e-code-diff-replay-case-v1",
        "status": "complete",
        "case_id": entry["case_id"],
        "global_index": entry["global_index"],
        "repository": entry["repository"],
        "method_order": entry["method_order"],
        "run_fingerprint": "run-fingerprint",
        "sample_manifest_sha256": "c" * 64,
        "protocol_sha256": "097d871b728d1c47148284f68976377452d57ae93604423da4227ca4d167f8f7",
        "shard": {"index": 0, "count": 2},
        "oracle_address": True,
        "quality_only": True,
        "timing_reportable": False,
        "contains_source_code_text": False,
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
        "token_hashes": sample["token_hashes"],
        "continuation": {},
    }
    validate_existing_case_identity(payload, **kwargs)

    with_timing = dict(payload)
    with_timing["timing"] = {"cuda_ms": 1.0}
    with pytest.raises(RuntimeError, match="timing"):
        validate_existing_case_identity(with_timing, **kwargs)

    drift = copy.deepcopy(payload)
    drift["token_hashes"]["A"] = "d" * 64
    with pytest.raises(RuntimeError, match="token_hashes"):
        validate_existing_case_identity(drift, **kwargs)


def test_failure_payload_hashes_but_never_serializes_private_diagnostic() -> None:
    private = "/private/host/path secret decoded output"
    payload = sanitized_failure_payload(
        RuntimeError(private),
        case_id="case-00",
        run_fingerprint="run",
        failed_at="2026-07-20T00:00:00Z",
    )
    serialized = str(payload)
    assert private not in serialized
    assert payload["error_type"] == "RuntimeError"
    assert payload["contains_error_message"] is False
    assert payload["contains_traceback"] is False
    assert payload["contains_host_or_command"] is False
    assert (
        payload["private_diagnostic_sha256"]
        == hashlib.sha256(f"RuntimeError:{private}".encode()).hexdigest()
    )


def test_exact_smollm2_e0_evidence_is_bound_and_tampering_fails(
    tmp_path: Path,
) -> None:
    source = PROJECT_ROOT / "results/raw/remote/e0/smollm2_e0_correctness_v2.json"
    assert (
        validate_e0_evidence(source)
        == "89f8d428d3908127c4e594cfe00caaf2363b16b365b671a9bf734b1824a55b2f"
    )
    payload = json.loads(source.read_text(encoding="utf-8"))
    payload["checks"][0]["passed"] = False
    tampered = tmp_path / "tampered_e0.json"
    tampered.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(RuntimeError, match="evidence hash"):
        validate_e0_evidence(tampered)


def test_guard_uses_actual_fresh_preflight_path_and_rejects_wrong_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(e4e_runner, "PROJECT_ROOT", tmp_path)
    directory = tmp_path / "results/environment/remote/preflight"
    directory.mkdir(parents=True)
    now = datetime.now(timezone.utc).replace(microsecond=0)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    path = directory / f"{stamp}_gpu1.txt"
    path.write_text(
        "\n".join(
            [
                now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "selected_physical_gpu=1",
                "gpu_row=1, GPU-uuid, NVIDIA RTX PRO 6000, 0, 0, 30",
                "preexisting_compute_process_count=0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    evidence = latest_guard_preflight(1)
    assert evidence["path"] == (
        f"results/environment/remote/preflight/{stamp}_gpu1.txt"
    )
    assert evidence["preexisting_compute_process_count"] == 0

    path.write_text(path.read_text().replace("selected_physical_gpu=1", "=0"))
    with pytest.raises(RuntimeError, match="wrong physical GPU"):
        latest_guard_preflight(1)


def test_incomplete_resume_with_case_files_is_rejected(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    case_dir = raw_root / "shard_000_of_002/cases"
    case_dir.mkdir(parents=True)
    (case_dir / "partial.json").write_text("{}\n", encoding="utf-8")
    manifest = synthetic_manifest()
    plan = frozen_case_plan(manifest)
    with pytest.raises(RuntimeError, match="incomplete E4e resume"):
        validate_complete_shard_resume(
            shard_path=raw_root / "shards/shard-000-of-002.json",
            raw_root=raw_root,
            run_manifest={"run_fingerprint": "run", "runtime": {}},
            run_manifest_path=tmp_path / "manifest.json",
            sample_manifest=manifest,
            sample_manifest_sha256="a" * 64,
            shard_plan=shard_case_plan(plan, shard_index=0, num_shards=2),
            shard_index=0,
            num_shards=2,
        )


def _finalize_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, peer_status: str
) -> tuple[Path, dict]:
    monkeypatch.setattr(e4e_runner, "PROJECT_ROOT", tmp_path)
    raw_root = tmp_path / "results/raw/remote/e4e/code_diff_replay_v1"
    run_path = raw_root / "manifest.json"
    run_path.parent.mkdir(parents=True)
    run_path.write_text("{}\n", encoding="utf-8")
    run = {
        "num_shards": 2,
        "run_fingerprint": "run-fingerprint",
        "plan": [
            {"case_id": "case-0", "global_index": 0},
            {"case_id": "case-1", "global_index": 1},
        ],
    }
    for shard_index in range(2):
        case_path = (
            raw_root
            / f"shard_{shard_index:03d}_of_002/cases/case-{shard_index}.json"
        )
        completed = []
        status = "complete" if shard_index == 0 else peer_status
        if status == "complete":
            case_path.parent.mkdir(parents=True)
            case_path.write_text(f"{{\"case\": {shard_index}}}\n", encoding="utf-8")
            completed = [
                {
                    "case_id": f"case-{shard_index}",
                    "path": case_path.relative_to(tmp_path).as_posix(),
                    "sha256": e4e_runner.sha256_file(case_path),
                }
            ]
        shard = {
            "schema_version": e4e_runner.SHARD_SCHEMA_VERSION,
            "status": status,
            "run_fingerprint": run["run_fingerprint"],
            "shard_index": shard_index,
            "num_shards": 2,
            "planned_case_ids": [f"case-{shard_index}"],
            "run_manifest": {
                "path": run_path.relative_to(tmp_path).as_posix(),
                "sha256": e4e_runner.sha256_file(run_path),
            },
            "completed_cases": completed,
            "resume_skipped_cases": [],
            "failures": [],
        }
        shard_path = raw_root / "shards" / f"shard-{shard_index:03d}-of-002.json"
        shard_path.parent.mkdir(parents=True, exist_ok=True)
        shard_path.write_text(json.dumps(shard), encoding="utf-8")
    return raw_root, run


def test_finalize_defers_a_valid_running_peer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_root, run = _finalize_fixture(tmp_path, monkeypatch, peer_status="running")
    assert finalize_if_complete(raw_root, run) is None
    assert not (raw_root / "completion.json").exists()


def test_finalize_rejects_identity_drift_in_a_running_peer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_root, run = _finalize_fixture(tmp_path, monkeypatch, peer_status="running")
    peer_path = raw_root / "shards/shard-001-of-002.json"
    peer = json.loads(peer_path.read_text(encoding="utf-8"))
    peer["run_fingerprint"] = "drift"
    peer_path.write_text(json.dumps(peer), encoding="utf-8")
    with pytest.raises(RuntimeError, match="invalid E4e shard manifest"):
        finalize_if_complete(raw_root, run)


def test_finalize_two_complete_shards_is_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_root, run = _finalize_fixture(tmp_path, monkeypatch, peer_status="complete")
    first = finalize_if_complete(raw_root, run)
    completion_path = raw_root / "completion.json"
    first_sha = e4e_runner.sha256_file(completion_path)
    second = finalize_if_complete(raw_root, run)
    assert first is not None and second is not None
    assert e4e_runner.sha256_file(completion_path) == first_sha
    stored = json.loads(completion_path.read_text(encoding="utf-8"))
    assert stored["case_count"] == 30
    assert [row["case_id"] for row in stored["case_artifacts"]] == [
        "case-0",
        "case-1",
    ]


def test_finalize_two_complete_shards_publish_concurrently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_root, run = _finalize_fixture(tmp_path, monkeypatch, peer_status="complete")
    original_create = e4e_runner.atomic_create_json
    barrier = threading.Barrier(2)

    def racing_create(path: Path, payload: dict) -> None:
        if path.name == "completion.json":
            barrier.wait(timeout=5.0)
        original_create(path, payload)

    monkeypatch.setattr(e4e_runner, "atomic_create_json", racing_create)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: finalize_if_complete(raw_root, run), range(2)))
    assert all(result is not None for result in results)
    stored = json.loads((raw_root / "completion.json").read_text(encoding="utf-8"))
    assert len(stored["case_artifacts"]) == 2
