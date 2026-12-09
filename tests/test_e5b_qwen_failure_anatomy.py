from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import copy
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest


transformers = pytest.importorskip("transformers")
if transformers.__version__ != "5.14.1":
    pytest.skip(
        "Qwen replication runner is pinned to transformers==5.14.1",
        allow_module_level=True,
    )


PROJECT_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

import e5b_qwen_failure_anatomy as qwen  # noqa: E402


def sample_manifest() -> dict:
    return qwen.load_verified_sample_manifest(
        PROJECT_ROOT / "results/e5b/qwen_replication_v1/"
        "qwen_wikitext2_replay_sample_manifest.json",
        PROJECT_ROOT / "results/environment/remote/"
        "qwen_replication_wikitext_dataset_manifest.json",
        PROJECT_ROOT
        / "results/environment/remote/qwen_replication_tokenizer_identity.json",
    )


def test_frozen_protocol_identity_model_evidence_and_path_grid() -> None:
    assert qwen.PROTOCOL_SHA256 == canonicalized_sha256_file(
        PROJECT_ROOT / "experiments/E5B_E4C_E5C_PROTOCOL.md"
    )
    assert qwen.normalized_middle_layers() == (9, 10, 11, 12, 13)
    specs = qwen.intervention_specs()
    assert tuple(item["path"] for item in specs) == qwen.PATH_IDS
    assert len(specs) == len({item["path"] for item in specs}) == 12
    assert [
        item["token_count"] for item in specs if item.get("strategy") == "tail"
    ] == [
        26,
        77,
        154,
    ]
    one = qwen.MODEL_SPECS["qwen2p5_1p5b_base"]
    seven = qwen.MODEL_SPECS["qwen2p5_7b_instruct"]
    assert one.parameter_count == 1_543_714_304
    assert one.model_manifest_relative.endswith(
        "model_manifest_qwen2.5_1.5b_replication.json"
    )
    assert seven.parameter_count == 7_615_616_512
    assert seven.model_manifest_relative.endswith(
        "model_manifest_qwen2.5_7b_instruct.json"
    )
    assert qwen._checkpoint_role(one) == "e5b_1p5b"
    assert qwen._checkpoint_role(seven) == "e4c_e5c_7b"


@pytest.mark.parametrize("variant", sorted(qwen.MODEL_SPECS))
def test_qwen_native_plan_is_90_balanced_cases_and_two_balanced_shards(
    variant: str,
) -> None:
    manifest = sample_manifest()
    plan = qwen.primary_case_plan(manifest, variant=variant)
    assert len(plan) == len({item["case_id"] for item in plan}) == 90
    assert Counter(item["content_seed"] for item in plan) == Counter(
        {11: 30, 23: 30, 47: 30}
    )
    assert sum(item["run_raw_control_greedy_64"] for item in plan) == 90
    assert sum(item["run_all_path_greedy_64"] for item in plan) == 30
    shards = [
        qwen.shard_plan(plan, shard_index=index, num_shards=2) for index in (0, 1)
    ]
    assert [len(items) for items in shards] == [45, 45]
    assert {item["case_id"] for item in shards[0]}.isdisjoint(
        item["case_id"] for item in shards[1]
    )
    assert all(
        item["global_index"] % 2 == index
        for index, items in enumerate(shards)
        for item in items
    )


def test_cross_model_plan_pairs_the_same_qwen_samples_and_greedy_subset() -> None:
    manifest = sample_manifest()
    left = qwen.primary_case_plan(manifest, variant="qwen2p5_1p5b_base")
    right = qwen.primary_case_plan(manifest, variant="qwen2p5_7b_instruct")
    assert [item["sample_id"] for item in left] == [item["sample_id"] for item in right]
    assert [item["token_hashes"] for item in left] == [
        item["token_hashes"] for item in right
    ]
    left_subset = [item["sample_id"] for item in left if item["run_all_path_greedy_64"]]
    right_subset = [
        item["sample_id"] for item in right if item["run_all_path_greedy_64"]
    ]
    assert left_subset == right_subset
    by_id = {item["sample_id"]: item for item in manifest["samples"]}
    assert Counter(by_id[item]["content_seed"] for item in left_subset) == Counter(
        {11: 10, 23: 10, 47: 10}
    )


def _budget(
    spec: qwen.ModelSpec,
    tokens: list[int],
    layers: list[int],
    components: str,
    *,
    include_hash: bool,
) -> dict:
    component_count = 2 if components == "both" else 1
    total = 2 * 28 * spec.kv_heads * 128 * 511
    restored = len(tokens) * len(layers) * component_count * spec.kv_heads * 128
    result = {
        "total_tokens": 511,
        "selected_tokens": len(tokens),
        "selected_token_indices": tokens,
        "token_fraction": len(tokens) / 511,
        "total_layers": 28,
        "selected_layers": len(layers),
        "selected_layer_indices": layers,
        "layer_fraction": len(layers) / 28,
        "components": components,
        "selected_component_count": component_count,
        "logical_restored_elements": restored,
        "logical_total_segment_elements": total,
        "restored_element_fraction": restored / total,
        "logical_restored_bytes": 2 * restored,
        "logical_total_segment_bytes": 2 * total,
        "restored_byte_fraction": restored / total,
        "accounting_scope": (
            "logical overwritten tensor payload; not recomputation cost or measured traffic"
        ),
    }
    if include_hash:
        result["selected_token_indices_sha256"] = qwen.canonical_sha256(tokens)
    return result


@pytest.mark.parametrize("variant", sorted(qwen.MODEL_SPECS))
def test_every_frozen_oracle_budget_has_exact_mask_and_bf16_accounting(
    variant: str,
) -> None:
    model = qwen.MODEL_SPECS[variant]
    all_tokens = list(range(511))
    all_layers = list(range(28))
    for path in qwen.intervention_specs():
        path_id = path["path"]
        if path_id == qwen.PF_CHUNK_PATH:
            value = None
        elif path_id == qwen.BOUNDARY_PATH:
            value = {
                "scope": "boundary token outside mapped L-1 denominator",
                "selected_boundary_tokens": 1,
                "components": "both",
                "selected_layers": 28,
            }
        else:
            axis = path["axis"]
            if path_id == qwen.PF_SPLIT_PATH:
                tokens, layers, components = all_tokens, all_layers, "both"
            elif path_id == qwen.RAW_PATH:
                tokens, layers, components = [], all_layers, "both"
            elif axis == "token":
                count = path["token_count"]
                if path["strategy"] == "front":
                    tokens = list(range(count))
                elif path["strategy"] == "tail":
                    tokens = list(range(511 - count, 511))
                else:
                    tokens = list(range(count))
                layers, components = all_layers, "both"
            elif axis == "layer":
                tokens, layers, components = all_tokens, path["layer_indices"], "both"
            else:
                tokens, layers, components = all_tokens, all_layers, path["components"]
            value = _budget(
                model,
                tokens,
                layers,
                components,
                include_hash=path_id not in {qwen.PF_SPLIT_PATH, qwen.RAW_PATH},
            )
        qwen._validate_budget(value, path, model)
    corrupted = copy.deepcopy(value)
    assert isinstance(corrupted, dict)
    corrupted["logical_total_segment_elements"] += 1
    with pytest.raises(RuntimeError, match="budget field"):
        qwen._validate_budget(corrupted, qwen.intervention_specs()[-1], model)


def test_prepared_manifest_is_atomic_idempotent_and_refuses_drift(
    tmp_path: Path,
) -> None:
    manifest = sample_manifest()
    spec = qwen.MODEL_SPECS["qwen2p5_1p5b_base"]
    plan = qwen.primary_case_plan(manifest, variant=spec.variant)
    fingerprint = qwen.build_fingerprint_payload(
        spec=spec,
        plan=plan,
        sample_manifest=manifest,
        provenance={"runner": "a" * 64},
    )
    first, path = qwen.ensure_prepared_manifest(tmp_path, fingerprint)
    second, _ = qwen.ensure_prepared_manifest(tmp_path, fingerprint)
    assert first == second
    assert first["status"] == "prepared_before_protocol_model_forward"
    assert first["run_fingerprint"] == qwen.canonical_sha256(fingerprint)
    drift = copy.deepcopy(fingerprint)
    drift["model"]["revision"] = "drift"
    with pytest.raises(RuntimeError, match="differs|fingerprint"):
        qwen.ensure_prepared_manifest(tmp_path, drift)
    tampered = json.loads(path.read_text(encoding="utf-8"))
    tampered["batch_size"] = 2
    path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(RuntimeError, match="differs"):
        qwen.require_prepared_manifest(tmp_path, fingerprint)


def test_prepare_only_cli_cannot_reach_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_fingerprint = {
        "schema_version": qwen.RUN_SCHEMA_VERSION,
        "protocol_sha256": qwen.PROTOCOL_SHA256,
        "variant": "qwen2p5_1p5b_base",
        "plan": [],
    }
    monkeypatch.setattr(
        qwen,
        "_build_execution_contract",
        lambda _args, _spec: ({}, [], fake_fingerprint),
    )

    def forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("prepare-only reached model loading")

    monkeypatch.setattr(qwen.AutoModelForCausalLM, "from_pretrained", forbidden)
    qwen.main(
        [
            "--variant",
            "qwen2p5_1p5b_base",
            "--prepare-only",
            "--output-root",
            str(tmp_path),
        ]
    )
    payload = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert payload["status"] == "prepared_before_protocol_model_forward"
    assert payload["run_fingerprint"] == qwen.canonical_sha256(fake_fingerprint)


def test_completion_is_atomic_evidence_index_and_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_data = sample_manifest()
    spec = qwen.MODEL_SPECS["qwen2p5_1p5b_base"]
    plan = qwen.primary_case_plan(manifest_data, variant=spec.variant)
    run_manifest = {"run_fingerprint": "f" * 64, "plan": plan}
    monkeypatch.setattr(qwen, "validate_existing_case", lambda *_args, **_kwargs: None)
    for entry in plan:
        shard = entry["global_index"] % 2
        path = qwen.case_artifact_path(tmp_path, entry, shard_index=shard)
        payload = {
            "greedy_plan": {
                "raw_control_greedy_64": True,
                "all_path_greedy_64": entry["run_all_path_greedy_64"],
            },
            "paths": {
                path_id: {
                    "continuation": {"candidate": {"corpus_top1_correct": [True] * 64}}
                }
                for path_id in (qwen.PF_CHUNK_PATH, qwen.PF_SPLIT_PATH, qwen.RAW_PATH)
            },
        }
        qwen.e4.atomic_create_json(path, payload)
    first = qwen.finalize_if_complete(
        tmp_path, run_manifest, spec, require_complete=True
    )
    second = qwen.finalize_if_complete(
        tmp_path, run_manifest, spec, require_complete=True
    )
    assert first == second
    assert first is not None
    assert first["complete_cases"] == first["raw_control_greedy_cases"] == 90
    assert first["all_path_greedy_cases"] == 30
    assert len(first["case_evidence"]) == 90
    assert first["aggregate_accuracy"][qwen.PF_SPLIT_PATH] == 1.0


def test_two_shards_can_race_to_the_same_atomic_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_data = sample_manifest()
    spec = qwen.MODEL_SPECS["qwen2p5_1p5b_base"]
    plan = qwen.primary_case_plan(manifest_data, variant=spec.variant)
    run_manifest = {"run_fingerprint": "a" * 64, "plan": plan}
    monkeypatch.setattr(qwen, "validate_existing_case", lambda *_args, **_kwargs: None)
    for entry in plan:
        path = qwen.case_artifact_path(
            tmp_path, entry, shard_index=entry["global_index"] % 2
        )
        qwen.e4.atomic_create_json(
            path,
            {
                "greedy_plan": {
                    "raw_control_greedy_64": True,
                    "all_path_greedy_64": entry["run_all_path_greedy_64"],
                },
                "paths": {
                    path_id: {
                        "continuation": {
                            "candidate": {"corpus_top1_correct": [True] * 64}
                        }
                    }
                    for path_id in (
                        qwen.PF_CHUNK_PATH,
                        qwen.PF_SPLIT_PATH,
                        qwen.RAW_PATH,
                    )
                },
            },
        )
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(
                qwen.finalize_if_complete,
                tmp_path,
                run_manifest,
                spec,
                require_complete=True,
            )
            for _ in range(2)
        ]
    results = [future.result() for future in futures]
    assert results[0] is not None and results[0] == results[1]
    assert (
        json.loads((tmp_path / "completion.json").read_text(encoding="utf-8"))
        == results[0]
    )


def test_model_yaml_and_parent_hashes_are_strict() -> None:
    for spec in qwen.MODEL_SPECS.values():
        config = json.loads(
            json.dumps(
                __import__("yaml").safe_load(
                    (PROJECT_ROOT / spec.config_relative).read_text(encoding="utf-8")
                )
            )
        )
        qwen.validate_model_config_yaml(config, spec)
        config["attention_implementation"] = "sdpa"
        with pytest.raises(RuntimeError, match="YAML"):
            qwen.validate_model_config_yaml(config, spec)
    observed = qwen.verify_parent_frozen_files()
    assert observed == {
        key: value[1] for key, value in qwen.PARENT_FROZEN_FILES.items()
    }


def test_deterministic_cuda_environment_requires_frozen_cublas_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    with pytest.raises(RuntimeError, match="CUBLAS_WORKSPACE_CONFIG"):
        qwen.require_deterministic_cuda_environment()
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    with pytest.raises(RuntimeError, match="CUBLAS_WORKSPACE_CONFIG"):
        qwen.require_deterministic_cuda_environment()
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    assert qwen.require_deterministic_cuda_environment() == ":4096:8"


@pytest.mark.parametrize("variant", sorted(qwen.MODEL_SPECS))
def test_default_rope_validator_accepts_only_old_or_exact_hf5_schema(
    variant: str,
) -> None:
    spec = qwen.MODEL_SPECS[variant]
    old = SimpleNamespace(rope_theta=1_000_000.0, rope_scaling=None)
    assert qwen.validate_default_rope_schema(old, spec) == 1_000_000.0

    exact_default = {
        "rope_theta": 1_000_000.0,
        "rope_type": "default",
    }
    hf5 = SimpleNamespace(
        rope_parameters=dict(exact_default),
        rope_scaling=dict(exact_default),
    )
    assert qwen.validate_default_rope_schema(hf5, spec) == 1_000_000.0

    invalid = [
        SimpleNamespace(
            rope_theta=1_000_000.0,
            rope_parameters=dict(exact_default),
            rope_scaling=dict(exact_default),
        ),
        SimpleNamespace(
            rope_parameters={"rope_theta": 1_000_000.0, "rope_type": "dynamic"},
            rope_scaling={"rope_theta": 1_000_000.0, "rope_type": "dynamic"},
        ),
        SimpleNamespace(
            rope_parameters={**exact_default, "factor": 1.0},
            rope_scaling={**exact_default, "factor": 1.0},
        ),
        SimpleNamespace(
            rope_parameters=dict(exact_default),
            rope_scaling=None,
        ),
        SimpleNamespace(rope_theta=500_000.0, rope_scaling=None),
    ]
    for config in invalid:
        with pytest.raises(RuntimeError, match="RoPE|rope_theta"):
            qwen.validate_default_rope_schema(config, spec)


def test_attention_backend_validator_reads_hf5_property_and_backing_field() -> None:
    eager = SimpleNamespace(
        _attn_implementation="eager",
        _attn_implementation_internal="eager",
    )
    assert qwen.validate_loaded_attention_backend(eager) == "eager"
    for config in (
        SimpleNamespace(
            _attn_implementation="sdpa",
            _attn_implementation_internal="sdpa",
        ),
        SimpleNamespace(
            _attn_implementation="eager",
            _attn_implementation_internal="sdpa",
        ),
        SimpleNamespace(_attn_implementation="eager"),
    ):
        with pytest.raises(RuntimeError, match="eager attention"):
            qwen.validate_loaded_attention_backend(config)
