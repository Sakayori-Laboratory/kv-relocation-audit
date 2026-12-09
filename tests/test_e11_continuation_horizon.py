from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import copy
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


transformers = pytest.importorskip("transformers")
if transformers.__version__ != "5.14.1":
    pytest.skip(
        "E11 helpers are pinned to transformers==5.14.1", allow_module_level=True
    )


PROJECT_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

import e11_continuation_horizon as e11  # noqa: E402


def frozen_sample_manifest() -> dict:
    return json.loads(
        (PROJECT_ROOT / e11.E4_SAMPLE_MANIFEST).read_text(encoding="utf-8")
    )


def test_protocol_hash_path_grid_and_horizons() -> None:
    protocol = PROJECT_ROOT / "experiments/E11_PROTOCOL.md"
    assert canonicalized_sha256_file(protocol) == e11.PROTOCOL_SHA256
    sidecar = (PROJECT_ROOT / "experiments/E11_PROTOCOL.sha256").read_text(
        encoding="utf-8"
    )
    assert sidecar == f"{e11.PROTOCOL_SHA256}  experiments/E11_PROTOCOL.md\n"
    assert e11.HORIZONS == (1, 4, 16, 64, 256)
    assert [row["path_id"] for row in e11.path_specs()] == [
        "pf",
        "tx_b1",
        "ideal_b1",
    ]
    assert e11.path_specs()[-1]["oracle"] is True
    assert e11.path_specs()[1]["candidate_for_decision"] is True
    assert e11.REPORTABLE_PHYSICAL_GPU_INDEX == 1
    assert e11.DEFAULT_OUTPUT_ROOT.name == "continuation_horizon_v1_4"


def test_complete_execution_amendment_chain_is_bound() -> None:
    paths = {
        f"e11_execution_amendment_v1_{version}": PROJECT_ROOT
        / f"experiments/E11_EXECUTION_AMENDMENT_V1_{version}.md"
        for version in range(1, 5)
    }
    assert all(path.is_file() for path in paths.values())
    runner = (PROJECT_ROOT / "experiments/e11_continuation_horizon.py").read_text(
        encoding="utf-8"
    )
    for name in paths:
        assert f'"{name}"' in runner


def test_reportable_cli_rejects_gpu_zero() -> None:
    with pytest.raises(SystemExit):
        e11.parse_args(["--shard-index", "0", "--physical-gpu-index", "0"])
    args = e11.parse_args(
        ["--shard-index", "0", "--physical-gpu-index", "1"]
    )
    assert args.physical_gpu_index == e11.REPORTABLE_PHYSICAL_GPU_INDEX


def test_plan_reuses_e4_and_balances_three_path_orders() -> None:
    plan = e11.primary_case_plan(frozen_sample_manifest(), bind_e4_cases=False)
    assert len(plan) == 90
    assert Counter(row["content_seed"] for row in plan) == Counter(
        {11: 30, 23: 30, 47: 30}
    )
    for position in range(3):
        assert Counter(row["timing_order"][position] for row in plan) == Counter(
            {"pf": 30, "tx_b1": 30, "ideal_b1": 30}
        )
    assert len(e11.shard_plan(plan, shard_index=0, num_shards=2)) == 45
    assert len(e11.shard_plan(plan, shard_index=1, num_shards=2)) == 45


class FakeCache:
    def __init__(self, length: int):
        self.length = length


class FakeModel:
    def __call__(
        self, *, input_ids: torch.Tensor, past_key_values: FakeCache, **_: object
    ) -> SimpleNamespace:
        return SimpleNamespace(
            logits=torch.zeros(1, int(input_ids.shape[1]), 8),
            past_key_values=FakeCache(
                past_key_values.length + int(input_ids.shape[1])
            ),
        )


def test_one_trajectory_marks_all_cumulative_horizons(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_endpoint(path_id: str, **_: object) -> SimpleNamespace:
        assert path_id == "pf"
        return SimpleNamespace(
            logits=torch.zeros(1, 1, 8), past_key_values=FakeCache(12)
        )

    monkeypatch.setattr(e11, "_endpoint_output", fake_endpoint)
    phases: list[str] = []
    operation = e11.make_timed_horizon_operation(
        "pf",
        model=FakeModel(),
        prefix_cache=FakeCache(8),
        source_layers=(),
        span_ids=torch.tensor([[1, 2, 3, 4]]),
        logit_kwargs={},
    )
    cache, generated = operation(phases.append)
    assert cache.length == 12 + e11.MAX_HORIZON - 1
    assert tuple(generated.shape) == (1, e11.MAX_HORIZON)
    assert phases == [
        "continuation_h001_h001",
        "continuation_h002_h004",
        "continuation_h005_h016",
        "continuation_h017_h064",
        "continuation_h065_h256",
    ]


def test_timing_summary_and_validation() -> None:
    dimensions = SimpleNamespace(
        layers=2,
        hidden_size=32,
        intermediate_size=64,
        attention_heads=4,
        kv_heads=2,
        head_dim=8,
        vocab_size=64,
        parameter_bytes=1234,
        kv_bytes_per_token=128,
    )
    sample = {
        "phase_cuda_ms": {
            "prefix_cache_clone": 1.0,
            "parallel_model_forward": 2.0,
            "continuation_h001_h001": 0.1,
            "continuation_h002_h004": 3.0,
            "continuation_h005_h016": 12.0,
            "continuation_h017_h064": 48.0,
            "continuation_h065_h256": 192.0,
        },
        "host_wall_ms": 259.0,
        "cuda_end_to_end_ms": 258.1,
        "host_minus_cuda_ms": 0.9,
        "peak_incremental_allocated_bytes": 100,
        "peak_incremental_reserved_bytes": 200,
    }
    record = e11.summarize_timing(sample, path_id="pf", dimensions=dimensions)
    assert record["replay_completion_cuda_ms"] == 3.0
    assert record["task_completion_cuda_ms_by_horizon"]["1"] == 3.1
    assert record["task_completion_cuda_ms_by_horizon"]["256"] == 258.1
    e11.validate_timing_record(record, path_id="pf")
    persisted = json.loads(json.dumps(record, sort_keys=True))
    assert list(persisted["task_completion_cuda_ms_by_horizon"]) != [
        str(value) for value in e11.HORIZONS
    ]
    e11.validate_timing_record(persisted, path_id="pf")
    bad = copy.deepcopy(record)
    bad["task_completion_cuda_ms_by_horizon"]["16"] = 1.0
    with pytest.raises(RuntimeError, match="not monotone"):
        e11.validate_timing_record(bad, path_id="pf")

    inconsistent = copy.deepcopy(record)
    inconsistent["task_completion_cuda_ms_by_horizon"]["16"] += 0.01
    with pytest.raises(RuntimeError, match="cumulative phases"):
        e11.validate_timing_record(inconsistent, path_id="pf")


def test_e4_parent_cases_are_bound_through_fixed_shard_ledgers() -> None:
    evidence, manifest = e11.verified_e4_parent_evidence(frozen_sample_manifest())
    assert len(evidence) == 90
    assert len(manifest["plan"]) == 190
    first = evidence["primary_n2048_l512--wt2-s11-r00-g000"]
    path = PROJECT_ROOT / first["path"]
    assert canonicalized_sha256_file(path) == first["sha256"]


def test_manifest_tamper_and_prepare_only_no_model_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fingerprint = {
        "schema_version": "test",
        "horizons": list(e11.HORIZONS),
        "paths": e11.path_specs(),
    }
    manifest, path = e11.ensure_prepared_manifest(tmp_path / "unit", fingerprint)
    assert manifest["status"] == "prepared_before_any_e11_model_forward"
    e11.validate_prepared_manifest(manifest, fingerprint)
    tampered = copy.deepcopy(manifest)
    tampered["horizons"][-1] = 255
    path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(RuntimeError, match="payload differs"):
        e11.ensure_prepared_manifest(tmp_path / "unit", fingerprint)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("prepare-only must not load model or tokenizer")

    monkeypatch.setattr(e11.AutoModelForCausalLM, "from_pretrained", forbidden)
    monkeypatch.setattr(e11.AutoTokenizer, "from_pretrained", forbidden)
    output = tmp_path / "prepared"
    e11.main(["--prepare-only", "--output-root", str(output)])
    prepared = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert prepared["status"] == "prepared_before_any_e11_model_forward"
    assert prepared["horizons"] == list(e11.HORIZONS)
    assert len(prepared["plan"]) == 90
    assert {
        key
        for key in prepared["provenance_sha256"]
        if key.startswith("e11_execution_amendment_v1_")
    } == {
        "e11_execution_amendment_v1_1",
        "e11_execution_amendment_v1_2",
        "e11_execution_amendment_v1_3",
        "e11_execution_amendment_v1_4",
    }
    assert prepared["runtime_contract"]["reportable_physical_gpu_index"] == 1
    assert prepared["runtime_contract"]["shard_execution"] == "serial"


def test_privacy_guard() -> None:
    e11.assert_public_payload(
        {"token_hashes": {"A": "abc"}, "top1_agreement": [True]}
    )
    with pytest.raises(RuntimeError, match="forbidden"):
        e11.assert_public_payload({"prediction_token_ids": [1, 2]})
    with pytest.raises(RuntimeError, match="forbidden"):
        e11.assert_public_payload({"decoded_text": "secret"})


def test_persisted_path_validation_is_order_independent_and_exact() -> None:
    paths = json.loads(json.dumps({path: {} for path in e11.PATH_IDS}, sort_keys=True))
    assert tuple(paths) != e11.PATH_IDS
    e11._validate_persisted_path_set(paths)  # pylint: disable=protected-access
    with pytest.raises(RuntimeError, match="path grid"):
        e11._validate_persisted_path_set(  # pylint: disable=protected-access
            {**paths, "undeclared": {}}
        )
