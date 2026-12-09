from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import copy
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


transformers = pytest.importorskip("transformers")
if transformers.__version__ != "5.14.1":
    pytest.skip(
        "E8 execution helpers are pinned to transformers==5.14.1",
        allow_module_level=True,
    )


PROJECT_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

import e8_reachable_tail_replay as e8  # noqa: E402
from direct_kv.hf_qwen import cache_sequence_length  # noqa: E402
from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402


def frozen_sample_manifest() -> dict:
    return json.loads(
        (PROJECT_ROOT / e8.E4_SAMPLE_MANIFEST).read_text(encoding="utf-8")
    )


def test_protocol_hash_and_frozen_path_grid() -> None:
    protocol = PROJECT_ROOT / "experiments/E8_PROTOCOL.md"
    assert canonicalized_sha256_file(protocol) == e8.PROTOCOL_SHA256
    specs = e8.path_specs()
    assert [row["k"] for row in specs] == [1, 27, 78, 155, 512]
    assert [row["mapped_tokens"] for row in specs] == [511, 485, 434, 357, 0]
    assert specs[0]["endpoint"] == "tx_b1"
    assert specs[-1]["endpoint"] == "pf"


def test_plan_reuses_exact_e4_cases_e5_greedy_subset_and_balanced_orders() -> None:
    manifest = frozen_sample_manifest()
    plan = e8.primary_case_plan(manifest, bind_e4_cases=False)
    e5_plan = e8.e5.primary_case_plan(manifest, bind_e4_cases=False)
    assert len(plan) == 90
    assert [row["sample_id"] for row in plan] == [row["sample_id"] for row in e5_plan]
    assert {row["sample_id"] for row in plan if row["run_greedy_64"]} == {
        row["sample_id"] for row in e5_plan if row["run_greedy_64"]
    }
    for position in range(len(e8.PATH_IDS)):
        assert {
            path: sum(row["timing_order"][position] == path for row in plan)
            for path in e8.PATH_IDS
        } == {path: 18 for path in e8.PATH_IDS}
    assert len(e8.shard_plan(plan, shard_index=0, num_shards=2)) == 45
    assert len(e8.shard_plan(plan, shard_index=1, num_shards=2)) == 45


class FakeCache:
    def __init__(self, length: int):
        self.length = length


class FakeModel:
    def __init__(self):
        self.inputs: list[torch.Tensor] = []

    def __call__(
        self, *, input_ids: torch.Tensor, past_key_values: FakeCache, **_: object
    ):
        self.inputs.append(input_ids.clone())
        length = past_key_values.length + int(input_ids.shape[1])
        logits = torch.zeros(1, int(input_ids.shape[1]), 8, dtype=torch.float64)
        return SimpleNamespace(logits=logits, past_key_values=FakeCache(length))


def test_reachable_primitive_maps_l_minus_k_and_forwards_exactly_k() -> None:
    source = ((torch.zeros(1, 1, 8, 2), torch.ones(1, 1, 8, 2)),)
    source_before = tuple((key.clone(), value.clone()) for key, value in source)
    calls: list[dict] = []

    def mapper(**kwargs):
        calls.append(kwargs)
        length = kwargs["length"]
        return (
            ((torch.zeros(1, 1, length, 2), torch.ones(1, 1, length, 2)),)
            if length
            else ()
        )

    def clone(cache: FakeCache) -> FakeCache:
        return FakeCache(cache.length)

    def append(cache: FakeCache, suffix) -> FakeCache:
        if suffix:
            cache.length += int(suffix[0][0].shape[-2])
        return cache

    model = FakeModel()
    span = torch.tensor([[10, 11, 12, 13]])
    phases: list[str] = []
    output = e8.reachable_tail_output(
        model=model,
        prefix_cache=FakeCache(6),
        source_layers=source,
        source_start=1,
        n_value=6,
        span_ids=span,
        k=1,
        logit_kwargs={},
        finish_phase=phases.append,
        map_source_segment=mapper,
        clone_cache=clone,
        append_cache=append,
        cache_length=lambda cache: cache.length,
    )
    assert calls[-1]["length"] == 3
    assert calls[-1]["target_start"] == 6
    assert model.inputs[-1].tolist() == [[13]]
    assert output.past_key_values.length == 10
    assert phases[-3:] == [
        "prefix_cache_clone",
        "cache_concat",
        "tail_chunk_model_forward",
    ]

    output = e8.reachable_tail_output(
        model=model,
        prefix_cache=FakeCache(6),
        source_layers=source,
        source_start=1,
        n_value=6,
        span_ids=span,
        k=4,
        logit_kwargs={},
        finish_phase=lambda _name: None,
        map_source_segment=mapper,
        clone_cache=clone,
        append_cache=append,
        cache_length=lambda cache: cache.length,
    )
    assert calls[-1]["length"] == 0
    assert model.inputs[-1].tolist() == [[10, 11, 12, 13]]
    assert output.past_key_values.length == 10
    for actual, expected in zip(source, source_before, strict=True):
        torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
        torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)


@pytest.mark.parametrize("bad", [True, 0, -1, 5, 1.0])
def test_reachable_primitive_rejects_invalid_k(bad: object) -> None:
    source = ((torch.zeros(1, 1, 8, 2), torch.ones(1, 1, 8, 2)),)
    with pytest.raises((TypeError, ValueError)):
        e8.reachable_tail_output(
            model=FakeModel(),
            prefix_cache=FakeCache(6),
            source_layers=source,
            source_start=1,
            n_value=6,
            span_ids=torch.tensor([[1, 2, 3, 4]]),
            k=bad,  # type: ignore[arg-type]
            logit_kwargs={},
            finish_phase=lambda _name: None,
            map_source_segment=lambda **_: (),
            clone_cache=lambda cache: FakeCache(cache.length),
            append_cache=lambda cache, _suffix: cache,
            cache_length=lambda cache: cache.length,
        )


def _tiny_llama() -> LlamaForCausalLM:
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=8,
        max_position_embeddings=128,
    )
    torch.manual_seed(20260728)
    return LlamaForCausalLM(config).eval().double()


def _assert_outputs_exact(left: object, right: object) -> None:
    torch.testing.assert_close(left.logits, right.logits, rtol=0, atol=0)
    left_layers = e8.dynamic_cache_to_tensors(left.past_key_values)
    right_layers = e8.dynamic_cache_to_tensors(right.past_key_values)
    for left_pair, right_pair in zip(left_layers, right_layers, strict=True):
        for left_tensor, right_tensor in zip(left_pair, right_pair, strict=True):
            torch.testing.assert_close(left_tensor, right_tensor, rtol=0, atol=0)


def test_tiny_random_llama_endpoints_and_middle_path_on_cpu() -> None:
    """No checkpoint/download: exercise the real mapper and length-zero endpoint."""

    model = _tiny_llama()
    prefix_ids = torch.tensor([[3, 4, 5, 6, 7, 8, 9, 10]])
    span_ids = prefix_ids[:, 1:5].clone()
    with torch.inference_mode():
        prefix = model(input_ids=prefix_ids, use_cache=True)
        source_layers = e8.e1._extract_prefix_layers(prefix.past_key_values)
        prefix_snapshot = tuple(
            (key.clone(), value.clone()) for key, value in source_layers
        )
        tx = e8.e4._replay_output(
            "tx_b1",
            model=model,
            prefix_cache=prefix.past_key_values,
            source_layers=source_layers,
            source_start=1,
            n_value=8,
            span_ids=span_ids,
            logit_kwargs={},
            finish_phase=lambda _name: None,
        )
        k1 = e8.reachable_tail_output(
            model=model,
            prefix_cache=prefix.past_key_values,
            source_layers=source_layers,
            source_start=1,
            n_value=8,
            span_ids=span_ids,
            k=1,
            logit_kwargs={},
            finish_phase=lambda _name: None,
        )
        middle = e8.reachable_tail_output(
            model=model,
            prefix_cache=prefix.past_key_values,
            source_layers=source_layers,
            source_start=1,
            n_value=8,
            span_ids=span_ids,
            k=2,
            logit_kwargs={},
            finish_phase=lambda _name: None,
        )
        pf = e8.e4._replay_output(
            "pf",
            model=model,
            prefix_cache=prefix.past_key_values,
            source_layers=source_layers,
            source_start=1,
            n_value=8,
            span_ids=span_ids,
            logit_kwargs={},
            finish_phase=lambda _name: None,
        )
        # This path deliberately reaches _map_source_segment(length=0).
        k4 = e8.reachable_tail_output(
            model=model,
            prefix_cache=prefix.past_key_values,
            source_layers=source_layers,
            source_start=1,
            n_value=8,
            span_ids=span_ids,
            k=4,
            logit_kwargs={},
            finish_phase=lambda _name: None,
        )

    _assert_outputs_exact(k1, tx)
    _assert_outputs_exact(k4, pf)
    assert cache_sequence_length(middle.past_key_values) == 12
    assert cache_sequence_length(prefix.past_key_values) == 8
    for actual, expected in zip(source_layers, prefix_snapshot, strict=True):
        torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
        torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)


def test_work_accounting_timing_schema_and_manifest_tamper(tmp_path: Path) -> None:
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
    k1 = e8.workload_accounting(k=1, n_value=8, span_length=4, dimensions=dimensions)
    pf = e8.workload_accounting(k=4, n_value=8, span_length=4, dimensions=dimensions)
    assert k1["mapped_tokens"] == 3 and pf["mapped_tokens"] == 0
    assert k1["estimated_rope_transform_flops"] > pf["estimated_rope_transform_flops"]
    assert k1["estimated_dense_model_flops"] < pf["estimated_dense_model_flops"]

    timed_sample = {
        "phase_cuda_ms": {
            "rope_coefficients": 0.1,
            "position_map_and_value_copy": 0.2,
            "prefix_cache_clone": 0.3,
            "cache_concat": 0.4,
            "tail_chunk_model_forward": 0.5,
            "greedy_continuation_64": 2.0,
        },
        "cuda_end_to_end_ms": 3.5,
        "host_wall_ms": 3.6,
        "host_minus_cuda_ms": 0.1,
        "peak_incremental_allocated_bytes": 100,
        "peak_incremental_reserved_bytes": 200,
    }
    record = e8.summarize_timing(
        timed_sample, k=27, n_value=e8.N_TOKENS, dimensions=dimensions
    )
    e8.validate_timing_record(record, path_id="tail_k027", k=27)
    bad_record = copy.deepcopy(record)
    del bad_record["phase_cuda_ms"]["cache_concat"]
    with pytest.raises(RuntimeError, match="phase timing schema"):
        e8.validate_timing_record(bad_record, path_id="tail_k027", k=27)

    fingerprint = {"schema_version": "test", "plan": [], "paths": e8.path_specs()}
    manifest, path = e8.ensure_prepared_manifest(tmp_path, fingerprint)
    assert manifest["status"] == "prepared_before_any_e8_model_forward"
    e8.validate_prepared_manifest(manifest, fingerprint)
    tampered = copy.deepcopy(manifest)
    tampered["paths"][0]["k"] = 2
    path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(RuntimeError, match="payload differs"):
        e8.ensure_prepared_manifest(tmp_path, fingerprint)


def test_prepare_only_builds_temp_manifest_without_loading_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*_args, **_kwargs):
        raise AssertionError("prepare-only must not load a model or tokenizer")

    monkeypatch.setattr(e8.AutoModelForCausalLM, "from_pretrained", forbidden)
    monkeypatch.setattr(e8.AutoTokenizer, "from_pretrained", forbidden)
    output = tmp_path / "cpu-only-prepare"
    e8.main(["--prepare-only", "--output-root", str(output)])
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "prepared_before_any_e8_model_forward"
    assert manifest["no_e8_model_outcomes_before_prepare"] is True
    assert manifest["paths"] == e8.path_specs()
    assert len(manifest["plan"]) == 90


def test_privacy_guard_rejects_token_arrays_and_decoded_text() -> None:
    e8.assert_public_payload({"token_hashes": {"A": "abc"}, "correct": [True]})
    with pytest.raises(RuntimeError, match="forbidden"):
        e8.assert_public_payload({"prediction_token_ids": [1, 2]})
    with pytest.raises(RuntimeError, match="forbidden"):
        e8.assert_public_payload({"decoded_text": "secret"})
