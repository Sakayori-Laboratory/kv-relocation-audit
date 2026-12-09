#!/usr/bin/env python3
"""Frozen joint Qwen quality/anatomy replication runner.

This runner implements the pre-outcome contract in
``E5B_E4C_E5C_PROTOCOL.md`` for the pinned Qwen2.5-1.5B base and
Qwen2.5-7B-Instruct checkpoints.  It never reports timing.  The CPU-only
``--prepare-only`` phase binds an exact model variant, Qwen-native sample
manifest, 12-path plan, code, and environment evidence before any reportable
model forward.  GPU execution refuses to proceed without that prepared
manifest.

All gold-state replacements are oracle causal probes.  They are not reachable
repair algorithms and their logical state-cell budgets are not runtime costs.
Case artifacts contain metric arrays and hashes, never decoded text or token-ID
arrays.
"""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import transformers
import yaml
from torch import Tensor
from transformers import AutoModelForCausalLM, AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import e1_oracle_benchmark as e1  # noqa: E402
import e4_wikitext_replay as e4  # noqa: E402
import e5_failure_anatomy as e5  # noqa: E402
import build_qwen_checkpoint_manifests as checkpoint_evidence  # noqa: E402
import prepare_qwen_replication_wikitext as qwen_data  # noqa: E402
from direct_kv.cache_interventions import (  # noqa: E402
    normalized_token_error_scores,
    restoration_budget,
    restore_segment_from_gold,
    select_indices,
)
from direct_kv.hf_qwen import (  # noqa: E402
    cache_sequence_length,
    clone_dynamic_cache,
    dynamic_cache_from_tensors,
    dynamic_cache_to_tensors,
)
from direct_kv.hf_rope import native_rotary_cos_sin, rotary_family  # noqa: E402
from e2_transplant_quality import logits_metrics, sha256_file, tensor_error  # noqa: E402


CASE_SCHEMA_VERSION = "qwen-kv-relocation-replication-case-v1"
RUN_SCHEMA_VERSION = "qwen-kv-relocation-replication-run-v1"
SHARD_SCHEMA_VERSION = "qwen-kv-relocation-replication-shard-v1"
COMPLETION_SCHEMA_VERSION = "qwen-kv-relocation-replication-completion-v1"
PROTOCOL_VERSION = "qwen-kv-relocation-replication-v1.0"
PROTOCOL_SHA256 = "62cce47ac8e1f23d97f3033771bc4de5bc930818a3ab7883964cd584e11eb7f7"
EXPECTED_TRANSFORMERS_VERSION = "5.14.1"

PRIMARY_REGIME = "primary_n2048_l512"
N_TOKENS = 2_048
L_TOKENS = 512
MAPPED_TOKENS = L_TOKENS - 1
B_TOKENS = 64
SOURCE_START = 128
CONTENT_SEEDS = (11, 23, 47)
CASES_PER_SEED = 30
EXPECTED_CASES = 90
ORACLE_GREEDY_CASES_PER_SEED = 10
NUM_SHARDS = 2
EXPECTED_LAYERS = 28
EXPECTED_HEAD_DIM = 128
TOKEN_COUNTS = {"0.05": 26, "0.15": 77, "0.30": 154}

PF_CHUNK_PATH = "pf_chunk_qwen_anchor"
PF_SPLIT_PATH = "pf_split_gold"
RAW_PATH = "tx_raw"
BOUNDARY_PATH = "tx_raw_gold_boundary_kv"
PATH_IDS = (
    PF_CHUNK_PATH,
    PF_SPLIT_PATH,
    RAW_PATH,
    BOUNDARY_PATH,
    "token_tail_q05",
    "token_front_q15",
    "token_tail_q15",
    "token_top_state_error_oracle_q15",
    "token_tail_q30",
    "layers_norm_08_11_of_24__qwen_09_13",
    "gold_K_raw_V",
    "raw_K_gold_V",
)
RAW_GREEDY_PATHS = (PF_CHUNK_PATH, RAW_PATH)


@dataclass(frozen=True)
class ModelSpec:
    """Exact protocol-visible identity and architecture for one run."""

    variant: str
    experiment_labels: tuple[str, ...]
    model_id: str
    revision: str
    local_slug: str
    config_relative: str
    model_manifest_relative: str
    output_relative: str
    hidden_size: int
    query_heads: int
    kv_heads: int
    layers: int
    head_dim: int
    max_position_embeddings: int
    rope_theta: float
    parameter_count: int | None
    memory_ceiling_bytes: int | None


MODEL_SPECS: dict[str, ModelSpec] = {
    "qwen2p5_1p5b_base": ModelSpec(
        variant="qwen2p5_1p5b_base",
        experiment_labels=("E5b",),
        model_id="Qwen/Qwen2.5-1.5B",
        revision="8faed761d45a263340a0528343f099c05c9a4323",
        local_slug="qwen2.5-1.5b-base",
        config_relative="configs/models/qwen2.5-1.5b-base.yaml",
        model_manifest_relative=(
            "results/environment/remote/model_manifest_qwen2.5_1.5b_replication.json"
        ),
        output_relative="results/raw/remote/e5b/qwen_replication_v1",
        hidden_size=1_536,
        query_heads=12,
        kv_heads=2,
        layers=28,
        head_dim=128,
        max_position_embeddings=131_072,
        rope_theta=1_000_000.0,
        parameter_count=1_543_714_304,
        memory_ceiling_bytes=None,
    ),
    "qwen2p5_7b_instruct": ModelSpec(
        variant="qwen2p5_7b_instruct",
        experiment_labels=("E4c", "E5c"),
        model_id="Qwen/Qwen2.5-7B-Instruct",
        revision="a09a35458c702b33eeacc393d103063234e8bc28",
        local_slug="qwen2.5-7b-instruct",
        config_relative="configs/models/qwen2.5-7b-instruct.yaml",
        model_manifest_relative=(
            "results/environment/remote/model_manifest_qwen2.5_7b_instruct.json"
        ),
        output_relative="results/raw/remote/e4c_e5c/qwen7b_replication_v1",
        hidden_size=3_584,
        query_heads=28,
        kv_heads=4,
        layers=28,
        head_dim=128,
        max_position_embeddings=32_768,
        rope_theta=1_000_000.0,
        parameter_count=7_615_616_512,
        memory_ceiling_bytes=32 * 1024**3,
    ),
}


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def resolve_project_path(path: Path) -> Path:
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def normalized_middle_layers() -> tuple[int, ...]:
    """Map Smol layers [8,12) to 28 layers by the frozen center rule."""

    selected = tuple(
        layer
        for layer in range(EXPECTED_LAYERS)
        if 2 * EXPECTED_LAYERS * 8 <= 24 * (2 * layer + 1) < 2 * EXPECTED_LAYERS * 12
    )
    if selected != (9, 10, 11, 12, 13):
        raise AssertionError("frozen normalized layer map changed")
    return selected


def intervention_specs() -> list[dict[str, Any]]:
    """Return the exact ordered 12-path protocol grid."""

    middle = normalized_middle_layers()
    specs = [
        {"path": PF_CHUNK_PATH, "axis": "control", "oracle_fraction": 1.0},
        {"path": PF_SPLIT_PATH, "axis": "control", "oracle_fraction": 1.0},
        {"path": RAW_PATH, "axis": "control", "oracle_fraction": 0.0},
        {
            "path": BOUNDARY_PATH,
            "axis": "boundary_control",
            "oracle_fraction": None,
        },
        {
            "path": "token_tail_q05",
            "axis": "token",
            "strategy": "tail",
            "budget_label": "0.05",
            "token_count": 26,
            "oracle_fraction": 26 / MAPPED_TOKENS,
        },
        {
            "path": "token_front_q15",
            "axis": "token",
            "strategy": "front",
            "budget_label": "0.15",
            "token_count": 77,
            "oracle_fraction": 77 / MAPPED_TOKENS,
        },
        {
            "path": "token_tail_q15",
            "axis": "token",
            "strategy": "tail",
            "budget_label": "0.15",
            "token_count": 77,
            "oracle_fraction": 77 / MAPPED_TOKENS,
        },
        {
            "path": "token_top_state_error_oracle_q15",
            "axis": "token",
            "strategy": "top_state_error_oracle",
            "budget_label": "0.15",
            "token_count": 77,
            "oracle_fraction": 77 / MAPPED_TOKENS,
        },
        {
            "path": "token_tail_q30",
            "axis": "token",
            "strategy": "tail",
            "budget_label": "0.30",
            "token_count": 154,
            "oracle_fraction": 154 / MAPPED_TOKENS,
        },
        {
            "path": "layers_norm_08_11_of_24__qwen_09_13",
            "axis": "layer",
            "layer_indices": list(middle),
            "oracle_fraction": len(middle) / EXPECTED_LAYERS,
        },
        {
            "path": "gold_K_raw_V",
            "axis": "component",
            "components": "key",
            "oracle_fraction": 0.5,
        },
        {
            "path": "raw_K_gold_V",
            "axis": "component",
            "components": "value",
            "oracle_fraction": 0.5,
        },
    ]
    if tuple(item["path"] for item in specs) != PATH_IDS:
        raise AssertionError("Qwen replication path order changed")
    if len(specs) != 12 or len({item["path"] for item in specs}) != 12:
        raise AssertionError("Qwen replication requires 12 unique paths")
    return specs


def oracle_greedy_subset_ids(samples: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    """Select the frozen ten-per-stratum all-path greedy subset."""

    selected: list[str] = []
    for seed in CONTENT_SEEDS:
        group = [item for item in samples if int(item["content_seed"]) == seed]
        if len(group) != CASES_PER_SEED:
            raise RuntimeError(f"content seed {seed} must contain 30 samples")
        ranked = sorted(
            group,
            key=lambda item: (
                hashlib.sha256(
                    f"qwen-anatomy-greedy-v1|{item['sample_id']}".encode("utf-8")
                ).digest(),
                str(item["sample_id"]),
            ),
        )
        selected.extend(
            str(item["sample_id"]) for item in ranked[:ORACLE_GREEDY_CASES_PER_SEED]
        )
    if len(selected) != 30 or len(set(selected)) != 30:
        raise AssertionError("oracle greedy subset must contain 30 unique samples")
    return tuple(selected)


def load_verified_sample_manifest(
    sample_manifest_path: Path,
    dataset_log_path: Path,
    tokenizer_identity_path: Path,
) -> dict[str, Any]:
    """Verify the complete builder-produced Qwen data evidence chain."""

    return qwen_data.load_verified_sample_manifest(
        sample_manifest_path,
        dataset_log_path,
        tokenizer_identity_path,
    )


def verify_manifest_token_hashes(
    token_stream: Sequence[int], manifest: Mapping[str, Any]
) -> None:
    """Reconstruct every reportable case and the warmup from the Qwen stream."""

    samples = manifest.get("samples")
    if not isinstance(samples, list) or len(samples) != EXPECTED_CASES:
        raise RuntimeError("Qwen sample manifest must contain 90 samples")
    for sample in samples:
        e4.reconstruct_regime_tokens(token_stream, sample, PRIMARY_REGIME)
    warmup = manifest.get("warmup")
    if not isinstance(warmup, Mapping):
        raise RuntimeError("Qwen sample manifest lacks its warmup")
    e4.reconstruct_regime_tokens(token_stream, warmup, PRIMARY_REGIME)


def primary_case_plan(
    sample_manifest: Mapping[str, Any], *, variant: str
) -> list[dict[str, Any]]:
    """Bind the model-specific case IDs to one cross-model-identical cohort."""

    if variant not in MODEL_SPECS:
        raise ValueError(f"unknown model variant {variant!r}")
    samples = sorted(
        sample_manifest.get("samples", []), key=lambda item: int(item["global_index"])
    )
    greedy_ids = frozenset(oracle_greedy_subset_ids(samples))
    plan: list[dict[str, Any]] = []
    for expected_index, sample in enumerate(samples):
        if int(sample["global_index"]) != expected_index:
            raise RuntimeError("Qwen sample global indices must be exactly 0..89")
        record = sample.get("regimes", {}).get(PRIMARY_REGIME)
        if not isinstance(record, Mapping):
            raise RuntimeError(f"sample {sample.get('sample_id')} lacks primary regime")
        if (int(record["n"]), int(record["l"]), int(record["b"])) != (
            N_TOKENS,
            L_TOKENS,
            B_TOKENS,
        ):
            raise RuntimeError("Qwen primary case dimensions changed")
        sample_id = str(sample["sample_id"])
        plan.append(
            {
                "case_id": f"{variant}--{sample_id}",
                "sample_id": sample_id,
                "global_index": expected_index,
                "content_seed": int(sample["content_seed"]),
                "regime": PRIMARY_REGIME,
                "run_raw_control_greedy_64": True,
                "run_all_path_greedy_64": sample_id in greedy_ids,
                "token_hashes": dict(record["token_hashes"]),
            }
        )
    counts = Counter(item["content_seed"] for item in plan)
    if len(plan) != EXPECTED_CASES or counts != Counter({11: 30, 23: 30, 47: 30}):
        raise RuntimeError("Qwen plan must have 90 cases, 30 per content seed")
    if len({item["case_id"] for item in plan}) != EXPECTED_CASES:
        raise RuntimeError("Qwen replication case IDs are not unique")
    return plan


def shard_plan(
    plan: Sequence[Mapping[str, Any]], *, shard_index: int, num_shards: int
) -> list[dict[str, Any]]:
    if num_shards != NUM_SHARDS or not 0 <= shard_index < NUM_SHARDS:
        raise ValueError("reportable Qwen replication requires exactly two shards")
    return [
        dict(item)
        for item in plan
        if int(item["global_index"]) % NUM_SHARDS == shard_index
    ]


def case_artifact_path(
    output_root: Path, entry: Mapping[str, Any], *, shard_index: int
) -> Path:
    return (
        output_root
        / f"shard_{shard_index:03d}_of_{NUM_SHARDS:03d}"
        / "cases"
        / f"{entry['case_id']}.json"
    )


def model_spec_payload(spec: ModelSpec) -> dict[str, Any]:
    payload = asdict(spec)
    payload["experiment_labels"] = list(spec.experiment_labels)
    return payload


PARENT_FROZEN_FILES = {
    "e4_protocol": (
        "experiments/E4_PROTOCOL.md",
        "f880b82e8dc28d56287986f9337e629223a014b1ec207c8093da306d51bbbb7c",
    ),
    "e4_runner": (
        "experiments/e4_wikitext_replay.py",
        "4f9db4747b4640227155304767f07c9514c24c66c2912a6c9f19f464206e3b2e",
    ),
    "e5_protocol": (
        "experiments/E5_PROTOCOL.md",
        "7132dc95374e4f7d61d5038058b6ecc501f3f4e5afdacd8c7ef3c65d2ef335a4",
    ),
    "e5_runner": (
        "experiments/e5_failure_anatomy.py",
        "ffe4b3e29e0419548a0de155713c57d46fc487e1a69543633cad58fafb0bb409",
    ),
    "e5_analyzer": (
        "experiments/e5_analyze.py",
        "a2e881a9f1457f05b81cb84d10d58c1015823e2fe05ea4632a14eafd6814cc04",
    ),
    "e5_completion": (
        "results/raw/remote/e5/causal_patching_v1/completion.json",
        "613efdea76c311e485ac27235131893e4529593ed81c907da26b7ce927fc1ff9",
    ),
    "e5_analysis": (
        "results/e5/causal_patching_v1/analysis.json",
        "5dd9e5111cd17dbd305021f49e4b7d199f40ffa4b93ce96d1a1b3a3a8eac0583",
    ),
}


def verify_parent_frozen_files() -> dict[str, str]:
    observed: dict[str, str] = {}
    for name, (relative, expected) in PARENT_FROZEN_FILES.items():
        actual = canonicalized_sha256_file(PROJECT_ROOT / relative)
        if actual != expected:
            raise RuntimeError(
                f"immutable parent hash mismatch for {name}: "
                f"expected {expected}, got {actual}"
            )
        observed[name] = actual
    return observed


def provenance_hashes(
    *,
    builder_path: Path,
    sample_manifest_path: Path,
    dataset_log_path: Path,
    tokenizer_identity_path: Path,
    analyzer_path: Path,
    config_path: Path,
    model_manifest_path: Path,
    checkpoint_builder_path: Path,
    environment_evidence: Sequence[Path],
) -> dict[str, str]:
    """Hash every protocol-required code and evidence input."""

    observed = verify_parent_frozen_files()
    paths = {
        "protocol": PROJECT_ROOT / "experiments/E5B_E4C_E5C_PROTOCOL.md",
        "runner": Path(__file__),
        "builder": builder_path,
        "sample_manifest": sample_manifest_path,
        "dataset_log": dataset_log_path,
        "tokenizer_identity": tokenizer_identity_path,
        "analyzer": analyzer_path,
        "cache_interventions": PROJECT_ROOT / "src/direct_kv/cache_interventions.py",
        "cache_helper": PROJECT_ROOT / "src/direct_kv/hf_qwen.py",
        "rope_helper": PROJECT_ROOT / "src/direct_kv/hf_rope.py",
        "e1_execution_helper": PROJECT_ROOT / "experiments/e1_oracle_benchmark.py",
        "model_config_yaml": config_path,
        "checkpoint_manifest": model_manifest_path,
        "checkpoint_manifest_builder": checkpoint_builder_path,
    }
    for index, path in enumerate(environment_evidence):
        paths[f"environment_{index:02d}_{path.name}"] = path
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"missing provenance input {name}: {path}")
        observed[name] = canonicalized_sha256_file(path)
    if observed["protocol"] != PROTOCOL_SHA256:
        raise RuntimeError("joint Qwen replication protocol hash mismatch")
    return observed


def build_fingerprint_payload(
    *,
    spec: ModelSpec,
    plan: Sequence[Mapping[str, Any]],
    sample_manifest: Mapping[str, Any],
    provenance: Mapping[str, str],
) -> dict[str, Any]:
    oracle_subset = [
        str(item["sample_id"]) for item in plan if bool(item["run_all_path_greedy_64"])
    ]
    return {
        "schema_version": RUN_SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "protocol_sha256": PROTOCOL_SHA256,
        "variant": spec.variant,
        "experiment_labels": list(spec.experiment_labels),
        "model": model_spec_payload(spec),
        "dtype": "torch.bfloat16",
        "attention_implementation": "eager",
        "batch_size": 1,
        "workload": {
            "regime": PRIMARY_REGIME,
            "n": N_TOKENS,
            "l": L_TOKENS,
            "mapped_tokens": MAPPED_TOKENS,
            "b": B_TOKENS,
            "source_start": SOURCE_START,
            "sample_manifest_canonical_sha256": sample_manifest[
                "canonical_payload_sha256_without_this_field"
            ],
        },
        "num_shards": NUM_SHARDS,
        "shard_assignment": "sample global_index modulo 2",
        "paths": intervention_specs(),
        "plan": [dict(item) for item in plan],
        "greedy_plan": {
            "raw_control_paths": list(RAW_GREEDY_PATHS),
            "raw_control_case_count": EXPECTED_CASES,
            "oracle_all_path_case_count": len(oracle_subset),
            "oracle_all_path_sample_ids": oracle_subset,
            "oracle_all_path_sample_ids_canonical_sha256": canonical_sha256(
                oracle_subset
            ),
            "oracle_subset_selection": (
                "lowest SHA256(qwen-anatomy-greedy-v1|sample_id), ten per seed"
            ),
            "horizon": B_TOKENS,
            "ignore_eos": True,
        },
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
        "timing_claim_allowed": False,
        "oracle_interventions_are_not_repairs": True,
        "provenance_sha256": dict(provenance),
    }


def validate_prepared_manifest(
    manifest: Mapping[str, Any], fingerprint_payload: Mapping[str, Any]
) -> None:
    dynamic_keys = {"run_fingerprint", "prepared_at", "status"}
    if set(manifest) != set(fingerprint_payload) | dynamic_keys:
        raise RuntimeError("prepared Qwen manifest fields differ from frozen schema")
    reconstructed = {key: manifest.get(key) for key in fingerprint_payload}
    if reconstructed != dict(fingerprint_payload):
        raise RuntimeError("prepared Qwen manifest differs from reconstructed plan")
    expected = canonical_sha256(fingerprint_payload)
    if manifest.get("run_fingerprint") != expected:
        raise RuntimeError("prepared Qwen manifest fingerprint mismatch")
    if manifest.get("status") != "prepared_before_protocol_model_forward":
        raise RuntimeError("prepared Qwen manifest has invalid status")
    if not isinstance(manifest.get("prepared_at"), str) or not manifest["prepared_at"]:
        raise RuntimeError("prepared Qwen manifest lacks preparation timestamp")


def ensure_prepared_manifest(
    output_root: Path, fingerprint_payload: Mapping[str, Any]
) -> tuple[dict[str, Any], Path]:
    path = output_root / "manifest.json"
    payload = {
        **dict(fingerprint_payload),
        "run_fingerprint": canonical_sha256(fingerprint_payload),
        "prepared_at": e4.utc_now(),
        "status": "prepared_before_protocol_model_forward",
    }
    if not path.exists():
        try:
            e4.atomic_create_json(path, payload)
        except FileExistsError:
            pass
    existing = json.loads(path.read_text(encoding="utf-8"))
    validate_prepared_manifest(existing, fingerprint_payload)
    return existing, path


def require_prepared_manifest(
    output_root: Path, fingerprint_payload: Mapping[str, Any]
) -> tuple[dict[str, Any], Path]:
    path = output_root / "manifest.json"
    if not path.is_file():
        raise RuntimeError("run --prepare-only before any protocol model execution")
    existing = json.loads(path.read_text(encoding="utf-8"))
    validate_prepared_manifest(existing, fingerprint_payload)
    return existing, path


def _slice_segment(
    cache: Any, start: int, end: int
) -> tuple[tuple[Tensor, Tensor], ...]:
    return tuple(
        (key[..., start:end, :].clone(), value[..., start:end, :].clone())
        for key, value in dynamic_cache_to_tensors(cache)
    )


def _append_segment(prefix_cache: Any, segment: Sequence[tuple[Tensor, Tensor]]) -> Any:
    cache = clone_dynamic_cache(prefix_cache)
    return e1._append_cache_in_place(cache, segment)  # pylint: disable=protected-access


def _cache_exact(left: Any, right: Any) -> bool:
    left_layers = dynamic_cache_to_tensors(left)
    right_layers = dynamic_cache_to_tensors(right)
    return len(left_layers) == len(right_layers) and all(
        torch.equal(left_tensor, right_tensor)
        for left_pair, right_pair in zip(left_layers, right_layers, strict=True)
        for left_tensor, right_tensor in zip(left_pair, right_pair, strict=True)
    )


def _segment_unchanged(
    actual: Sequence[tuple[Tensor, Tensor]],
    snapshot: Sequence[tuple[Tensor, Tensor]],
) -> bool:
    return len(actual) == len(snapshot) and all(
        torch.equal(left, right)
        for actual_pair, snapshot_pair in zip(actual, snapshot, strict=True)
        for left, right in zip(actual_pair, snapshot_pair, strict=True)
    )


def _safe_logits_metrics(candidate: Tensor, gold: Tensor) -> dict[str, Any]:
    result = logits_metrics(candidate, gold)
    result.pop("candidate_top1_token_id", None)
    result.pop("gold_top1_token_id", None)
    return result


def _boundary_cache_metrics(candidate: Any, gold: Any, position: int) -> dict[str, Any]:
    candidate_layers = tuple((layer.keys, layer.values) for layer in candidate.layers)
    gold_layers = tuple((layer.keys, layer.values) for layer in gold.layers)
    if len(candidate_layers) != EXPECTED_LAYERS or len(gold_layers) != EXPECTED_LAYERS:
        raise AssertionError("boundary cache layer count mismatch")
    layers = []
    for layer, (candidate_pair, gold_pair) in enumerate(
        zip(candidate_layers, gold_layers, strict=True)
    ):
        layers.append(
            {
                "layer": layer,
                "key": tensor_error(
                    candidate_pair[0][..., position : position + 1, :],
                    gold_pair[0][..., position : position + 1, :],
                ),
                "value": tensor_error(
                    candidate_pair[1][..., position : position + 1, :],
                    gold_pair[1][..., position : position + 1, :],
                ),
            }
        )
    return {"position": position, "layers": layers}


def _teacher_logits(
    model: Any, initial_output: Any, continuation_ids: Tensor
) -> Tensor:
    teacher = model(
        input_ids=continuation_ids[:, :-1],
        past_key_values=clone_dynamic_cache(initial_output.past_key_values),
        use_cache=True,
    )
    if cache_sequence_length(teacher.past_key_values) != N_TOKENS + L_TOKENS + 63:
        raise AssertionError("teacher-forced cache length mismatch")
    return torch.cat((initial_output.logits[:, -1:, :], teacher.logits), dim=1)


def _continuation_metrics(
    gold_logits: Tensor, candidate_logits: Tensor, continuation_ids: Tensor
) -> dict[str, Any]:
    metrics = e4.corpus_distribution_metrics(
        gold_logits, candidate_logits, continuation_ids
    )
    result = {
        "horizon": B_TOKENS,
        "gold": metrics["pf"],
        "candidate": metrics["tx_b1"],
        "gold_vs_candidate": metrics["pf_vs_tx_b1"],
    }
    for label, indices in (("b0", slice(0, 1)), ("b1_to_b63", slice(1, 64))):
        correct = result["candidate"]["corpus_top1_correct"][indices]
        nll = result["candidate"]["corpus_nll_nats"][indices]
        kl = result["gold_vs_candidate"]["kl_pf_to_tx_nats"][indices]
        result[label] = {
            "tokens": len(correct),
            "candidate_accuracy": float(sum(correct) / len(correct)),
            "candidate_mean_nll_nats": float(sum(nll) / len(nll)),
            "mean_kl_gold_to_candidate_nats": float(sum(kl) / len(kl)),
        }
    return result


def _greedy_path_metrics(
    candidate: Sequence[int],
    pf_split_gold: Sequence[int],
    corpus_ids: Tensor,
) -> dict[str, Any]:
    corpus = [int(value) for value in corpus_ids[0].detach().cpu().tolist()]
    return {
        "candidate_sha256": e4.token_hash(candidate),
        "pf_split_gold_sha256": e4.token_hash(pf_split_gold),
        "candidate_vs_pf_split_gold": e4.sequence_comparison(candidate, pf_split_gold),
        "candidate_vs_corpus": e4.sequence_comparison(candidate, corpus),
    }


def _full_cache_boundary_patch(raw_output: Any, gold_output: Any, position: int) -> Any:
    raw = dynamic_cache_to_tensors(raw_output.past_key_values)
    gold = dynamic_cache_to_tensors(gold_output.past_key_values)
    restored = restore_segment_from_gold(
        raw,
        gold,
        token_indices=(position,),
        layer_indices=tuple(range(EXPECTED_LAYERS)),
        components="both",
    )
    return dynamic_cache_from_tensors(restored)


def _path_mask(
    spec: Mapping[str, Any], *, top_error_scores: Sequence[float]
) -> tuple[tuple[int, ...], tuple[int, ...], str]:
    all_tokens = tuple(range(MAPPED_TOKENS))
    all_layers = tuple(range(EXPECTED_LAYERS))
    axis = str(spec["axis"])
    if axis == "token":
        count = int(spec["token_count"])
        strategy = str(spec["strategy"])
        if strategy in {"front", "tail"}:
            tokens = select_indices(MAPPED_TOKENS, count, strategy)
        elif strategy == "top_state_error_oracle":
            tokens = select_indices(
                MAPPED_TOKENS,
                count,
                "top-error",
                error_scores=top_error_scores,
            )
        else:  # pragma: no cover - fixed spec assertion
            raise AssertionError(f"unexpected token strategy {strategy}")
        return tokens, all_layers, "both"
    if axis == "layer":
        return all_tokens, tuple(int(value) for value in spec["layer_indices"]), "both"
    if axis == "component":
        return all_tokens, all_layers, str(spec["components"])
    raise ValueError(f"path {spec['path']} has no mapped-segment mask")


def _build_hybrid_output(
    model: Any,
    prefix_cache: Any,
    boundary_ids: Tensor,
    raw_segment: Sequence[tuple[Tensor, Tensor]],
    gold_segment: Sequence[tuple[Tensor, Tensor]],
    *,
    token_indices: Sequence[int],
    layer_indices: Sequence[int],
    components: str,
    logit_kwargs: Mapping[str, int],
) -> tuple[Any, dict[str, Any]]:
    restored = restore_segment_from_gold(
        raw_segment,
        gold_segment,
        token_indices=token_indices,
        layer_indices=layer_indices,
        components=components,
    )
    budget = restoration_budget(
        raw_segment,
        token_indices=token_indices,
        layer_indices=layer_indices,
        components=components,
    )
    cache = _append_segment(prefix_cache, restored)
    output = model(
        input_ids=boundary_ids,
        past_key_values=cache,
        use_cache=True,
        **dict(logit_kwargs),
    )
    return output, budget


def _evaluate_path(
    model: Any,
    output: Any,
    pf_split: Any,
    gold_teacher_logits: Tensor,
    continuation_ids: Tensor,
    *,
    candidate_teacher_logits: Tensor | None,
    run_all_path_greedy: bool,
    pf_split_greedy: Sequence[int] | None,
    candidate_greedy: Sequence[int] | None,
    logit_kwargs: Mapping[str, int],
    budget: Mapping[str, Any] | None,
) -> dict[str, Any]:
    teacher_logits = (
        candidate_teacher_logits
        if candidate_teacher_logits is not None
        else _teacher_logits(model, output, continuation_ids)
    )
    greedy: dict[str, Any] | None = None
    if run_all_path_greedy:
        if pf_split_greedy is None:
            raise AssertionError("all-path greedy case lacks PF-split reference")
        if candidate_greedy is None:
            candidate_greedy = e4.greedy_continuation_64(
                model, output, logit_kwargs=dict(logit_kwargs)
            )
        greedy = _greedy_path_metrics(
            candidate_greedy, pf_split_greedy, continuation_ids
        )
    result = {
        "boundary_logits_vs_pf_split": _safe_logits_metrics(
            output.logits[:, -1, :], pf_split.logits[:, -1, :]
        ),
        "boundary_cache_vs_pf_split": _boundary_cache_metrics(
            output.past_key_values,
            pf_split.past_key_values,
            N_TOKENS + MAPPED_TOKENS,
        ),
        "continuation": _continuation_metrics(
            gold_teacher_logits, teacher_logits, continuation_ids
        ),
        "oracle_state_budget": dict(budget) if budget is not None else None,
        "greedy_64": greedy,
    }
    return result


def _raw_quality_pair(
    pf_chunk: Any,
    tx_raw: Any,
    pf_teacher_logits: Tensor,
    tx_teacher_logits: Tensor,
    pf_greedy: Sequence[int],
    tx_greedy: Sequence[int],
    continuation_ids: Tensor,
) -> dict[str, Any]:
    teacher = e4.corpus_distribution_metrics(
        pf_teacher_logits, tx_teacher_logits, continuation_ids
    )
    return {
        "boundary_pf_chunk_vs_tx_raw": _safe_logits_metrics(
            tx_raw.logits[:, -1, :], pf_chunk.logits[:, -1, :]
        ),
        "teacher_forced_pf_chunk_vs_tx_raw": {
            "horizon": B_TOKENS,
            "pf_chunk": teacher["pf"],
            "tx_raw": teacher["tx_b1"],
            "paired": teacher["pf_vs_tx_b1"],
        },
        "greedy_64": {
            "pf_chunk_sha256": e4.token_hash(pf_greedy),
            "tx_raw_sha256": e4.token_hash(tx_greedy),
            "tx_raw_vs_pf_chunk": e4.sequence_comparison(tx_greedy, pf_greedy),
        },
    }


def _find_sample(manifest: Mapping[str, Any], sample_id: str) -> Mapping[str, Any]:
    matches = [
        item
        for item in manifest.get("samples", [])
        if item.get("sample_id") == sample_id
    ]
    if len(matches) != 1:
        raise RuntimeError(f"expected exactly one Qwen sample {sample_id!r}")
    return matches[0]


def _validate_cache_layout(cache: Any, spec: ModelSpec, expected_length: int) -> None:
    layers = dynamic_cache_to_tensors(cache)
    if len(layers) != spec.layers:
        raise RuntimeError("cache layer count differs from the frozen model spec")
    expected_shape = (1, spec.kv_heads, expected_length, spec.head_dim)
    for layer, (key, value) in enumerate(layers):
        if tuple(key.shape) != expected_shape or tuple(value.shape) != expected_shape:
            raise RuntimeError(
                f"layer {layer} cache shape differs from {expected_shape}: "
                f"K={tuple(key.shape)}, V={tuple(value.shape)}"
            )
        if key.dtype != torch.bfloat16 or value.dtype != torch.bfloat16:
            raise RuntimeError("cache dtype differs from frozen BF16 path")


def run_one_case(
    model: Any,
    sample_manifest: Mapping[str, Any],
    token_stream: Sequence[int],
    entry: Mapping[str, Any],
    spec: ModelSpec,
    *,
    run_fingerprint: str,
    shard_index: int,
    logit_kwargs: Mapping[str, int],
) -> dict[str, Any]:
    """Execute one complete 12-path case under the frozen paired schedule."""

    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    sample = _find_sample(sample_manifest, str(entry["sample_id"]))
    rebuilt = e4.reconstruct_regime_tokens(token_stream, sample, PRIMARY_REGIME)
    prefix_ids = torch.tensor(
        [rebuilt["target_prefix"]], device="cuda:0", dtype=torch.long
    )
    span_ids = torch.tensor([rebuilt["A"]], device="cuda:0", dtype=torch.long)
    continuation_ids = torch.tensor([rebuilt["B"]], device="cuda:0", dtype=torch.long)
    if (
        tuple(prefix_ids.shape) != (1, N_TOKENS)
        or tuple(span_ids.shape) != (1, L_TOKENS)
        or tuple(continuation_ids.shape) != (1, B_TOKENS)
    ):
        raise AssertionError("reconstructed Qwen case has wrong tensor lengths")
    boundary_ids = span_ids[:, -1:]

    prefix_output = model(input_ids=prefix_ids, use_cache=True, **dict(logit_kwargs))
    prefix_cache = prefix_output.past_key_values
    _validate_cache_layout(prefix_cache, spec, N_TOKENS)
    source_layers = e1._extract_prefix_layers(  # pylint: disable=protected-access
        prefix_cache
    )

    pf_chunk = model(
        input_ids=span_ids,
        past_key_values=clone_dynamic_cache(prefix_cache),
        use_cache=True,
        **dict(logit_kwargs),
    )
    _validate_cache_layout(pf_chunk.past_key_values, spec, N_TOKENS + L_TOKENS)
    pf_body = model(
        input_ids=span_ids[:, :-1],
        past_key_values=clone_dynamic_cache(prefix_cache),
        use_cache=True,
        **dict(logit_kwargs),
    )
    _validate_cache_layout(pf_body.past_key_values, spec, N_TOKENS + MAPPED_TOKENS)
    gold_segment = _slice_segment(
        pf_body.past_key_values, N_TOKENS, N_TOKENS + MAPPED_TOKENS
    )
    pf_split = model(
        input_ids=boundary_ids,
        past_key_values=clone_dynamic_cache(pf_body.past_key_values),
        use_cache=True,
        **dict(logit_kwargs),
    )
    _validate_cache_layout(pf_split.past_key_values, spec, N_TOKENS + L_TOKENS)

    raw_segment = e1._map_source_segment(  # pylint: disable=protected-access
        model=model,
        source_layers=source_layers,
        source_start=SOURCE_START,
        target_start=N_TOKENS,
        length=MAPPED_TOKENS,
        qwen2_rotary_cos_sin=native_rotary_cos_sin,
        remap_post_rope_keys=e4.remap_post_rope_keys,
        finish_phase=lambda _name: None,
    )
    raw_cache = _append_segment(prefix_cache, raw_segment)
    tx_raw = model(
        input_ids=boundary_ids,
        past_key_values=raw_cache,
        use_cache=True,
        **dict(logit_kwargs),
    )
    _validate_cache_layout(tx_raw.past_key_values, spec, N_TOKENS + L_TOKENS)

    raw_anchor = e4._replay_output(  # pylint: disable=protected-access
        "tx_b1",
        model=model,
        prefix_cache=prefix_cache,
        source_layers=source_layers,
        source_start=SOURCE_START,
        n_value=N_TOKENS,
        span_ids=span_ids,
        logit_kwargs=dict(logit_kwargs),
        finish_phase=lambda _name: None,
    )
    raw_anchor_logits_exact = torch.equal(raw_anchor.logits, tx_raw.logits)
    raw_anchor_cache_exact = _cache_exact(
        raw_anchor.past_key_values, tx_raw.past_key_values
    )
    if not raw_anchor_logits_exact or not raw_anchor_cache_exact:
        raise RuntimeError("independent E4-style raw anchor differs from tx_raw")

    raw_snapshot = tuple((key.clone(), value.clone()) for key, value in raw_segment)
    gold_snapshot = tuple((key.clone(), value.clone()) for key, value in gold_segment)
    full_gold, full_budget = _build_hybrid_output(
        model,
        prefix_cache,
        boundary_ids,
        raw_segment,
        gold_segment,
        token_indices=tuple(range(MAPPED_TOKENS)),
        layer_indices=tuple(range(EXPECTED_LAYERS)),
        components="both",
        logit_kwargs=logit_kwargs,
    )
    full_gold_exact = torch.equal(full_gold.logits, pf_split.logits) and _cache_exact(
        full_gold.past_key_values, pf_split.past_key_values
    )
    if not full_gold_exact or not math.isclose(
        float(full_budget["restored_element_fraction"]), 1.0, abs_tol=0.0
    ):
        raise RuntimeError("100% gold hybrid failed to reproduce PF-split exactly")

    pf_split_teacher = _teacher_logits(model, pf_split, continuation_ids)
    pf_chunk_teacher = _teacher_logits(model, pf_chunk, continuation_ids)
    tx_raw_teacher = _teacher_logits(model, tx_raw, continuation_ids)
    raw_anchor_teacher = _teacher_logits(model, raw_anchor, continuation_ids)
    anchor_correct = (
        (raw_anchor_teacher.argmax(dim=-1) == continuation_ids)
        .detach()
        .cpu()
        .reshape(-1)
        .tolist()
    )
    raw_correct = (
        (tx_raw_teacher.argmax(dim=-1) == continuation_ids)
        .detach()
        .cpu()
        .reshape(-1)
        .tolist()
    )
    raw_anchor_correctness_exact = anchor_correct == raw_correct
    if not raw_anchor_correctness_exact:
        raise RuntimeError("raw anchor and tx_raw Boolean correctness differ")

    pf_chunk_greedy = e4.greedy_continuation_64(
        model, pf_chunk, logit_kwargs=dict(logit_kwargs)
    )
    tx_raw_greedy = e4.greedy_continuation_64(
        model, tx_raw, logit_kwargs=dict(logit_kwargs)
    )
    run_all_greedy = bool(entry["run_all_path_greedy_64"])
    pf_split_greedy = (
        e4.greedy_continuation_64(model, pf_split, logit_kwargs=dict(logit_kwargs))
        if run_all_greedy
        else None
    )

    empty_budget = restoration_budget(
        raw_segment,
        token_indices=(),
        layer_indices=tuple(range(EXPECTED_LAYERS)),
        components="both",
    )
    paths: dict[str, Any] = {}
    paths[PF_CHUNK_PATH] = _evaluate_path(
        model,
        pf_chunk,
        pf_split,
        pf_split_teacher,
        continuation_ids,
        candidate_teacher_logits=pf_chunk_teacher,
        run_all_path_greedy=run_all_greedy,
        pf_split_greedy=pf_split_greedy,
        candidate_greedy=pf_chunk_greedy,
        logit_kwargs=logit_kwargs,
        budget=None,
    )
    paths[PF_SPLIT_PATH] = _evaluate_path(
        model,
        pf_split,
        pf_split,
        pf_split_teacher,
        continuation_ids,
        candidate_teacher_logits=pf_split_teacher,
        run_all_path_greedy=run_all_greedy,
        pf_split_greedy=pf_split_greedy,
        candidate_greedy=pf_split_greedy,
        logit_kwargs=logit_kwargs,
        budget=full_budget,
    )
    paths[RAW_PATH] = _evaluate_path(
        model,
        tx_raw,
        pf_split,
        pf_split_teacher,
        continuation_ids,
        candidate_teacher_logits=tx_raw_teacher,
        run_all_path_greedy=run_all_greedy,
        pf_split_greedy=pf_split_greedy,
        candidate_greedy=tx_raw_greedy,
        logit_kwargs=logit_kwargs,
        budget=empty_budget,
    )

    boundary_cache = _full_cache_boundary_patch(
        tx_raw, pf_split, N_TOKENS + MAPPED_TOKENS
    )
    boundary_proxy = type("BoundaryOutput", (), {})()
    boundary_proxy.logits = tx_raw.logits
    boundary_proxy.past_key_values = boundary_cache
    paths[BOUNDARY_PATH] = _evaluate_path(
        model,
        boundary_proxy,
        pf_split,
        pf_split_teacher,
        continuation_ids,
        candidate_teacher_logits=None,
        run_all_path_greedy=run_all_greedy,
        pf_split_greedy=pf_split_greedy,
        candidate_greedy=None,
        logit_kwargs=logit_kwargs,
        budget={
            "scope": "boundary token outside mapped L-1 denominator",
            "selected_boundary_tokens": 1,
            "components": "both",
            "selected_layers": EXPECTED_LAYERS,
        },
    )

    top_error_scores = normalized_token_error_scores(raw_segment, gold_segment)
    for path_spec in intervention_specs()[4:]:
        tokens, layers, components = _path_mask(
            path_spec, top_error_scores=top_error_scores
        )
        output, budget = _build_hybrid_output(
            model,
            prefix_cache,
            boundary_ids,
            raw_segment,
            gold_segment,
            token_indices=tokens,
            layer_indices=layers,
            components=components,
            logit_kwargs=logit_kwargs,
        )
        budget["selected_token_indices_sha256"] = canonical_sha256(list(tokens))
        paths[str(path_spec["path"])] = _evaluate_path(
            model,
            output,
            pf_split,
            pf_split_teacher,
            continuation_ids,
            candidate_teacher_logits=None,
            run_all_path_greedy=run_all_greedy,
            pf_split_greedy=pf_split_greedy,
            candidate_greedy=None,
            logit_kwargs=logit_kwargs,
            budget=budget,
        )
        del output

    if tuple(paths) != PATH_IDS:
        raise AssertionError("case path order differs from frozen 12-path grid")
    segments_unchanged = _segment_unchanged(
        raw_segment, raw_snapshot
    ) and _segment_unchanged(gold_segment, gold_snapshot)
    if not segments_unchanged:
        raise RuntimeError("an intervention mutated immutable raw/gold state")

    peak_allocated = int(torch.cuda.max_memory_allocated())
    memory_passed = (
        spec.memory_ceiling_bytes is None or peak_allocated <= spec.memory_ceiling_bytes
    )
    if not memory_passed:
        raise RuntimeError("formal case exceeded frozen 7B memory ceiling")
    payload = {
        "schema_version": CASE_SCHEMA_VERSION,
        "status": "complete",
        "case_id": entry["case_id"],
        "sample_id": entry["sample_id"],
        "global_index": entry["global_index"],
        "content_seed": entry["content_seed"],
        "regime": PRIMARY_REGIME,
        "variant": spec.variant,
        "model_id": spec.model_id,
        "model_revision": spec.revision,
        "n": N_TOKENS,
        "l": L_TOKENS,
        "b": B_TOKENS,
        "run_fingerprint": run_fingerprint,
        "protocol_sha256": PROTOCOL_SHA256,
        "shard": {"index": shard_index, "count": NUM_SHARDS},
        "oracle_address": True,
        "oracle_causal_intervention_not_a_deployable_repair": True,
        "greedy_plan": {
            "raw_control_greedy_64": True,
            "all_path_greedy_64": run_all_greedy,
        },
        "token_hashes": dict(entry["token_hashes"]),
        "correctness_gates": {
            "independent_raw_anchor_boundary_logits_exact": raw_anchor_logits_exact,
            "independent_raw_anchor_cache_exact": raw_anchor_cache_exact,
            "independent_raw_anchor_boolean_correctness_exact": (
                raw_anchor_correctness_exact
            ),
            "full_gold_hybrid_equals_pf_split": full_gold_exact,
            "immutable_segments_unchanged_across_conditions": segments_unchanged,
            "cache_lengths": {
                "prefix": N_TOKENS,
                "pf_body": N_TOKENS + MAPPED_TOKENS,
                "boundary": N_TOKENS + L_TOKENS,
                "teacher_final": N_TOKENS + L_TOKENS + 63,
            },
        },
        "raw_quality_pair": _raw_quality_pair(
            pf_chunk,
            tx_raw,
            pf_chunk_teacher,
            tx_raw_teacher,
            pf_chunk_greedy,
            tx_raw_greedy,
            continuation_ids,
        ),
        "paths": paths,
        "resource_accounting": {
            "instrumented_wall_seconds_not_a_performance_metric": float(
                time.perf_counter() - started
            ),
            "peak_allocated_bytes_not_a_timing_metric": peak_allocated,
            "memory_ceiling_bytes": spec.memory_ceiling_bytes,
            "memory_ceiling_passed": memory_passed,
        },
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
        "completed_at": e4.utc_now(),
    }
    e5.assert_public_payload(payload)
    del (
        prefix_output,
        prefix_cache,
        source_layers,
        pf_chunk,
        pf_body,
        pf_split,
        raw_cache,
        tx_raw,
        raw_anchor,
        full_gold,
        pf_split_teacher,
        pf_chunk_teacher,
        tx_raw_teacher,
        raw_anchor_teacher,
        pf_chunk_greedy,
        tx_raw_greedy,
        pf_split_greedy,
        prefix_ids,
        span_ids,
        continuation_ids,
        boundary_ids,
    )
    gc.collect()
    torch.cuda.empty_cache()
    return payload


def _require_finite_tree(value: Any, *, name: str) -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            _require_finite_tree(child, name=f"{name}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _require_finite_tree(child, name=f"{name}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise RuntimeError(f"{name} contains a non-finite value")
    elif value is not None and not isinstance(value, (str, int, float, bool)):
        raise RuntimeError(f"{name} contains an unsupported value")


def _expected_mask(
    path_spec: Mapping[str, Any], budget: Mapping[str, Any]
) -> tuple[list[int], list[int], str]:
    path = str(path_spec["path"])
    all_tokens = list(range(MAPPED_TOKENS))
    all_layers = list(range(EXPECTED_LAYERS))
    if path == PF_SPLIT_PATH:
        return all_tokens, all_layers, "both"
    if path == RAW_PATH:
        return [], all_layers, "both"
    axis = str(path_spec["axis"])
    if axis == "token":
        count = int(path_spec["token_count"])
        strategy = str(path_spec["strategy"])
        if strategy == "front":
            tokens = list(range(count))
        elif strategy == "tail":
            tokens = list(range(MAPPED_TOKENS - count, MAPPED_TOKENS))
        elif strategy == "top_state_error_oracle":
            tokens = budget.get("selected_token_indices")
            if (
                not isinstance(tokens, list)
                or len(tokens) != count
                or tokens != sorted(set(tokens))
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or not 0 <= value < MAPPED_TOKENS
                    for value in tokens
                )
            ):
                raise RuntimeError("stored top-error oracle mask is malformed")
        else:  # pragma: no cover
            raise AssertionError("unexpected frozen token strategy")
        return list(tokens), all_layers, "both"
    if axis == "layer":
        return all_tokens, [int(value) for value in path_spec["layer_indices"]], "both"
    if axis == "component":
        return all_tokens, all_layers, str(path_spec["components"])
    raise RuntimeError(f"path {path} does not have a standard mapped-state budget")


def _validate_budget(value: Any, path_spec: Mapping[str, Any], spec: ModelSpec) -> None:
    path = str(path_spec["path"])
    if path == PF_CHUNK_PATH:
        if value is not None:
            raise RuntimeError("PF chunk anchor must not report an oracle budget")
        return
    if path == BOUNDARY_PATH:
        if value != {
            "scope": "boundary token outside mapped L-1 denominator",
            "selected_boundary_tokens": 1,
            "components": "both",
            "selected_layers": EXPECTED_LAYERS,
        }:
            raise RuntimeError("boundary-control budget differs from protocol")
        return
    if not isinstance(value, Mapping):
        raise RuntimeError(f"path {path} lacks standard oracle-state budget")
    expected_keys = {
        "total_tokens",
        "selected_tokens",
        "selected_token_indices",
        "token_fraction",
        "total_layers",
        "selected_layers",
        "selected_layer_indices",
        "layer_fraction",
        "components",
        "selected_component_count",
        "logical_restored_elements",
        "logical_total_segment_elements",
        "restored_element_fraction",
        "logical_restored_bytes",
        "logical_total_segment_bytes",
        "restored_byte_fraction",
        "accounting_scope",
    }
    if path not in {PF_SPLIT_PATH, RAW_PATH}:
        expected_keys.add("selected_token_indices_sha256")
    if set(value) != expected_keys:
        raise RuntimeError(f"path {path} oracle budget schema differs")
    tokens, layers, components = _expected_mask(path_spec, value)
    if value["selected_token_indices"] != tokens:
        raise RuntimeError(f"path {path} token mask differs")
    if value["selected_layer_indices"] != layers:
        raise RuntimeError(f"path {path} layer mask differs")
    if value["components"] != components:
        raise RuntimeError(f"path {path} component mask differs")
    component_count = 2 if components == "both" else 1
    total_elements = 2 * EXPECTED_LAYERS * spec.kv_heads * spec.head_dim * MAPPED_TOKENS
    restored_elements = (
        len(tokens) * len(layers) * component_count * spec.kv_heads * spec.head_dim
    )
    exact = {
        "total_tokens": MAPPED_TOKENS,
        "selected_tokens": len(tokens),
        "total_layers": EXPECTED_LAYERS,
        "selected_layers": len(layers),
        "selected_component_count": component_count,
        "logical_restored_elements": restored_elements,
        "logical_total_segment_elements": total_elements,
        "logical_restored_bytes": 2 * restored_elements,
        "logical_total_segment_bytes": 2 * total_elements,
    }
    for key, expected in exact.items():
        if value.get(key) != expected:
            raise RuntimeError(f"path {path} has invalid budget field {key}")
    fractions = {
        "token_fraction": len(tokens) / MAPPED_TOKENS,
        "layer_fraction": len(layers) / EXPECTED_LAYERS,
        "restored_element_fraction": restored_elements / total_elements,
        "restored_byte_fraction": restored_elements / total_elements,
    }
    for key, expected in fractions.items():
        if not math.isclose(float(value.get(key)), expected, abs_tol=1e-15):
            raise RuntimeError(f"path {path} has invalid budget fraction {key}")
    if value["accounting_scope"] != (
        "logical overwritten tensor payload; not recomputation cost or measured traffic"
    ):
        raise RuntimeError(f"path {path} budget accounting scope differs")
    if path not in {PF_SPLIT_PATH, RAW_PATH} and value[
        "selected_token_indices_sha256"
    ] != canonical_sha256(tokens):
        raise RuntimeError(f"path {path} token-mask hash differs")


def _validate_sequence_comparison(value: Any, *, name: str) -> None:
    if not isinstance(value, Mapping) or set(value) != {
        "exact_match",
        "token_agreement",
        "token_agreement_rate",
        "first_mismatch",
    }:
        raise RuntimeError(f"{name} sequence comparison schema differs")
    agreement = value["token_agreement"]
    if (
        not isinstance(agreement, list)
        or len(agreement) != B_TOKENS
        or any(not isinstance(item, bool) for item in agreement)
    ):
        raise RuntimeError(f"{name} token agreement is malformed")
    if value["exact_match"] != all(agreement):
        raise RuntimeError(f"{name} exact-match flag is inconsistent")
    if not math.isclose(
        float(value["token_agreement_rate"]),
        sum(agreement) / B_TOKENS,
        abs_tol=1e-15,
    ):
        raise RuntimeError(f"{name} agreement rate is inconsistent")


def _validate_path_result(
    value: Any,
    *,
    path_spec: Mapping[str, Any],
    spec: ModelSpec,
    run_all_greedy: bool,
) -> None:
    path = str(path_spec["path"])
    if not isinstance(value, Mapping) or set(value) != {
        "boundary_logits_vs_pf_split",
        "boundary_cache_vs_pf_split",
        "continuation",
        "oracle_state_budget",
        "greedy_64",
    }:
        raise RuntimeError(f"path {path} result schema differs")
    boundary = value["boundary_cache_vs_pf_split"]
    if (
        not isinstance(boundary, Mapping)
        or boundary.get("position") != N_TOKENS + MAPPED_TOKENS
        or not isinstance(boundary.get("layers"), list)
        or len(boundary["layers"]) != EXPECTED_LAYERS
    ):
        raise RuntimeError(f"path {path} boundary-cache metrics differ")
    continuation = value["continuation"]
    if not isinstance(continuation, Mapping) or continuation.get("horizon") != B_TOKENS:
        raise RuntimeError(f"path {path} continuation schema differs")
    for role in ("gold", "candidate"):
        metrics = continuation.get(role)
        if (
            not isinstance(metrics, Mapping)
            or not isinstance(metrics.get("corpus_top1_correct"), list)
            or len(metrics["corpus_top1_correct"]) != B_TOKENS
            or any(
                not isinstance(item, bool) for item in metrics["corpus_top1_correct"]
            )
            or not isinstance(metrics.get("corpus_nll_nats"), list)
            or len(metrics["corpus_nll_nats"]) != B_TOKENS
        ):
            raise RuntimeError(f"path {path} {role} continuation metrics differ")
    greedy = value["greedy_64"]
    if run_all_greedy:
        if not isinstance(greedy, Mapping) or set(greedy) != {
            "candidate_sha256",
            "pf_split_gold_sha256",
            "candidate_vs_pf_split_gold",
            "candidate_vs_corpus",
        }:
            raise RuntimeError(f"path {path} all-path greedy schema differs")
        _validate_sequence_comparison(
            greedy["candidate_vs_pf_split_gold"],
            name=f"{path}.candidate_vs_pf_split_gold",
        )
        _validate_sequence_comparison(
            greedy["candidate_vs_corpus"], name=f"{path}.candidate_vs_corpus"
        )
    elif greedy is not None:
        raise RuntimeError(f"path {path} has out-of-plan all-path greedy output")
    _validate_budget(value["oracle_state_budget"], path_spec, spec)
    _require_finite_tree(value, name=f"paths.{path}")


def validate_existing_case(
    payload: Mapping[str, Any],
    entry: Mapping[str, Any],
    spec: ModelSpec,
    *,
    run_fingerprint: str,
    shard_index: int,
) -> None:
    expected_keys = {
        "schema_version",
        "status",
        "case_id",
        "sample_id",
        "global_index",
        "content_seed",
        "regime",
        "variant",
        "model_id",
        "model_revision",
        "n",
        "l",
        "b",
        "run_fingerprint",
        "protocol_sha256",
        "shard",
        "oracle_address",
        "oracle_causal_intervention_not_a_deployable_repair",
        "greedy_plan",
        "token_hashes",
        "correctness_gates",
        "raw_quality_pair",
        "paths",
        "resource_accounting",
        "contains_decoded_text",
        "contains_token_id_arrays",
        "completed_at",
    }
    if set(payload) != expected_keys:
        raise RuntimeError("Qwen case top-level schema differs")
    expected_identity = {
        "schema_version": CASE_SCHEMA_VERSION,
        "status": "complete",
        "case_id": entry["case_id"],
        "sample_id": entry["sample_id"],
        "global_index": entry["global_index"],
        "content_seed": entry["content_seed"],
        "regime": PRIMARY_REGIME,
        "variant": spec.variant,
        "model_id": spec.model_id,
        "model_revision": spec.revision,
        "n": N_TOKENS,
        "l": L_TOKENS,
        "b": B_TOKENS,
        "run_fingerprint": run_fingerprint,
        "protocol_sha256": PROTOCOL_SHA256,
        "shard": {"index": shard_index, "count": NUM_SHARDS},
        "oracle_address": True,
        "oracle_causal_intervention_not_a_deployable_repair": True,
        "greedy_plan": {
            "raw_control_greedy_64": True,
            "all_path_greedy_64": bool(entry["run_all_path_greedy_64"]),
        },
        "token_hashes": entry["token_hashes"],
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
    }
    for key, expected in expected_identity.items():
        if payload.get(key) != expected:
            raise RuntimeError(f"Qwen case identity mismatch: {key}")
    gates = payload["correctness_gates"]
    if gates != {
        "independent_raw_anchor_boundary_logits_exact": True,
        "independent_raw_anchor_cache_exact": True,
        "independent_raw_anchor_boolean_correctness_exact": True,
        "full_gold_hybrid_equals_pf_split": True,
        "immutable_segments_unchanged_across_conditions": True,
        "cache_lengths": {
            "prefix": 2048,
            "pf_body": 2559,
            "boundary": 2560,
            "teacher_final": 2623,
        },
    }:
        raise RuntimeError("Qwen case correctness gates differ")
    paths = payload["paths"]
    if not isinstance(paths, Mapping) or tuple(paths) != PATH_IDS:
        raise RuntimeError("Qwen case path set/order differs")
    for path_spec in intervention_specs():
        _validate_path_result(
            paths[str(path_spec["path"])],
            path_spec=path_spec,
            spec=spec,
            run_all_greedy=bool(entry["run_all_path_greedy_64"]),
        )
    raw_pair = payload["raw_quality_pair"]
    if not isinstance(raw_pair, Mapping) or set(raw_pair) != {
        "boundary_pf_chunk_vs_tx_raw",
        "teacher_forced_pf_chunk_vs_tx_raw",
        "greedy_64",
    }:
        raise RuntimeError("raw-quality pair schema differs")
    raw_greedy = raw_pair["greedy_64"]
    if not isinstance(raw_greedy, Mapping) or set(raw_greedy) != {
        "pf_chunk_sha256",
        "tx_raw_sha256",
        "tx_raw_vs_pf_chunk",
    }:
        raise RuntimeError("raw-quality greedy schema differs")
    _validate_sequence_comparison(
        raw_greedy["tx_raw_vs_pf_chunk"], name="raw_quality_pair.greedy"
    )
    resources = payload["resource_accounting"]
    if not isinstance(resources, Mapping) or set(resources) != {
        "instrumented_wall_seconds_not_a_performance_metric",
        "peak_allocated_bytes_not_a_timing_metric",
        "memory_ceiling_bytes",
        "memory_ceiling_passed",
    }:
        raise RuntimeError("case resource-accounting schema differs")
    if resources["memory_ceiling_passed"] is not True:
        raise RuntimeError("case memory ceiling failed")
    if resources["memory_ceiling_bytes"] != spec.memory_ceiling_bytes:
        raise RuntimeError("case memory ceiling identity differs")
    _require_finite_tree(payload, name="case")
    e5.assert_public_payload(payload)


def finalize_if_complete(
    output_root: Path,
    manifest: Mapping[str, Any],
    spec: ModelSpec,
    *,
    require_complete: bool,
) -> dict[str, Any] | None:
    cases: list[Mapping[str, Any]] = []
    evidence: list[dict[str, Any]] = []
    for entry in manifest["plan"]:
        shard_index = int(entry["global_index"]) % NUM_SHARDS
        path = case_artifact_path(output_root, entry, shard_index=shard_index)
        if not path.is_file():
            if require_complete:
                raise RuntimeError(f"missing Qwen case: {entry['case_id']}")
            return None
        before = canonicalized_sha256_file(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        validate_existing_case(
            payload,
            entry,
            spec,
            run_fingerprint=str(manifest["run_fingerprint"]),
            shard_index=shard_index,
        )
        if canonicalized_sha256_file(path) != before:
            raise RuntimeError("case changed during finalization validation")
        cases.append(payload)
        try:
            public_path = str(path.relative_to(PROJECT_ROOT))
        except ValueError:
            public_path = str(path.relative_to(output_root))
        evidence.append(
            {"case_id": entry["case_id"], "path": public_path, "sha256": before}
        )

    def accuracy(path_id: str) -> float:
        return float(
            sum(
                sum(
                    case["paths"][path_id]["continuation"]["candidate"][
                        "corpus_top1_correct"
                    ]
                )
                / B_TOKENS
                for case in cases
            )
            / len(cases)
        )

    pf_chunk_accuracy = accuracy(PF_CHUNK_PATH)
    pf_split_accuracy = accuracy(PF_SPLIT_PATH)
    tx_raw_accuracy = accuracy(RAW_PATH)
    split_difference = abs(pf_split_accuracy - pf_chunk_accuracy)
    if split_difference > 0.01 + 1e-15:
        raise RuntimeError("PF-split versus PF-chunk exceeds one percentage point")
    completion = {
        "schema_version": COMPLETION_SCHEMA_VERSION,
        "status": "complete",
        "variant": spec.variant,
        "model_id": spec.model_id,
        "model_revision": spec.revision,
        "run_fingerprint": manifest["run_fingerprint"],
        "complete_cases": len(cases),
        "raw_control_greedy_cases": sum(
            case["greedy_plan"]["raw_control_greedy_64"] for case in cases
        ),
        "all_path_greedy_cases": sum(
            case["greedy_plan"]["all_path_greedy_64"] for case in cases
        ),
        "correctness_gates": {
            "all_case_gates_passed": True,
            "pf_split_schedule_gate_at_most_0_01": True,
            "memory_ceiling_all_passed": True,
        },
        "aggregate_accuracy": {
            PF_CHUNK_PATH: pf_chunk_accuracy,
            PF_SPLIT_PATH: pf_split_accuracy,
            RAW_PATH: tx_raw_accuracy,
            "absolute_pf_split_minus_pf_chunk": split_difference,
        },
        "case_evidence": evidence,
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
        "completed_at": e4.utc_now(),
    }
    path = output_root / "completion.json"
    if not path.exists():
        try:
            e4.atomic_create_json(path, completion)
            return completion
        except FileExistsError:
            # The other fixed shard may have finalized the identical evidence
            # between our existence check and append-only creation.
            pass
    existing = json.loads(path.read_text(encoding="utf-8"))
    left = {key: value for key, value in existing.items() if key != "completed_at"}
    right = {key: value for key, value in completion.items() if key != "completed_at"}
    if left != right:
        raise RuntimeError("existing completion differs from current case evidence")
    return existing


def _tokenizer_spec(role: str) -> Mapping[str, Any]:
    matches = [item for item in qwen_data.TOKENIZER_SPECS if item["model_role"] == role]
    if len(matches) != 1:
        raise RuntimeError(f"expected one frozen tokenizer specification for {role}")
    return matches[0]


def _checkpoint_role(spec: ModelSpec) -> str:
    return "e5b_1p5b" if spec.variant == "qwen2p5_1p5b_base" else "e4c_e5c_7b"


def require_deterministic_cuda_environment() -> str:
    """Require cuBLAS' deterministic workspace before any CUDA model work."""

    expected = ":4096:8"
    observed = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if observed != expected:
        raise RuntimeError(
            "deterministic CUDA execution requires "
            f"CUBLAS_WORKSPACE_CONFIG={expected}; got {observed!r}"
        )
    return observed


def validate_model_config_yaml(config: Mapping[str, Any], spec: ModelSpec) -> None:
    expected = {
        "model_id": spec.model_id,
        "local_slug": spec.local_slug,
        "model_revision": spec.revision,
        "tokenizer_id": spec.model_id,
        "tokenizer_revision": spec.revision,
        "license": "Apache-2.0",
        "trust_remote_code": False,
        "torch_dtype": "bfloat16",
        "attention_implementation": "eager",
        "runtime_device_with_cuda_visible_devices": "cuda:0",
    }
    mismatches = {
        key: {"expected": value, "observed": config.get(key, "<missing>")}
        for key, value in expected.items()
        if config.get(key) != value
    }
    if mismatches:
        raise RuntimeError(f"model YAML differs from frozen contract: {mismatches}")


def rebuild_verified_token_stream(
    *,
    model_path: Path,
    dataset_root: Path,
    sample_manifest: Mapping[str, Any],
    role: str,
) -> list[int]:
    """Rebuild and verify this revision's tokenizer stream before model loading."""

    qwen_data.verify_tokenizer_files(model_path, _tokenizer_spec(role))
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    token_stream = e4.rebuild_token_stream(
        dataset_root, tokenizer, dict(sample_manifest)
    )
    verify_manifest_token_hashes(token_stream, sample_manifest)
    return token_stream


def validate_default_rope_schema(config: Any, spec: ModelSpec) -> float:
    """Accept only the old unscaled or exact HF 5 default-Qwen2 schema.

    Transformers 5.14 migrates Qwen2's scalar ``rope_theta`` into identical
    ``rope_parameters`` and legacy-alias ``rope_scaling`` dictionaries.  A
    dictionary whose ``rope_type`` is exactly ``default`` is not a scaling
    method.  Any additional field, non-default type, mismatch between the two
    dictionaries, or hybrid old/new representation is rejected.
    """

    old_theta_present = hasattr(config, "rope_theta")
    rope_parameters = getattr(config, "rope_parameters", None)
    rope_scaling = getattr(config, "rope_scaling", None)
    if old_theta_present:
        if rope_parameters is not None or rope_scaling is not None:
            raise RuntimeError("Qwen RoPE config mixes old and HF 5 schemas")
        try:
            theta = float(config.rope_theta)
        except (TypeError, ValueError) as error:
            raise RuntimeError("old-schema rope_theta is not numeric") from error
        if theta != spec.rope_theta:
            raise RuntimeError(
                f"old-schema rope_theta {theta} differs from {spec.rope_theta}"
            )
        return theta

    expected_default = {
        "rope_theta": spec.rope_theta,
        "rope_type": "default",
    }
    if rope_parameters != expected_default or rope_scaling != expected_default:
        raise RuntimeError(
            "HF 5 Qwen RoPE must use identical exact-default rope_parameters "
            "and rope_scaling dictionaries"
        )
    return spec.rope_theta


def validate_loaded_attention_backend(config: Any) -> str:
    """Verify the canonical HF 5 attention property and its backing field."""

    implementation = getattr(config, "_attn_implementation", None)
    internal = getattr(config, "_attn_implementation_internal", None)
    if implementation != "eager" or internal != "eager":
        raise RuntimeError(
            "loaded model did not retain eager attention: "
            f"property={implementation!r}, internal={internal!r}"
        )
    return "eager"


def validate_loaded_model(model: Any, spec: ModelSpec) -> None:
    config = model.config
    rope_theta = validate_default_rope_schema(config, spec)
    observed = {
        "hidden_size": int(config.hidden_size),
        "query_heads": int(config.num_attention_heads),
        "kv_heads": int(config.num_key_value_heads),
        "layers": int(config.num_hidden_layers),
        "head_dim": int(
            getattr(
                config,
                "head_dim",
                int(config.hidden_size) // int(config.num_attention_heads),
            )
        ),
        "max_position_embeddings": int(config.max_position_embeddings),
        "rope_theta": rope_theta,
    }
    expected = {
        "hidden_size": spec.hidden_size,
        "query_heads": spec.query_heads,
        "kv_heads": spec.kv_heads,
        "layers": spec.layers,
        "head_dim": spec.head_dim,
        "max_position_embeddings": spec.max_position_embeddings,
        "rope_theta": spec.rope_theta,
    }
    if observed != expected:
        raise RuntimeError(
            f"loaded Qwen architecture mismatch: {observed} != {expected}"
        )
    if rotary_family(model) != "qwen2":
        raise RuntimeError("replication requires the model-native Qwen2 RoPE family")
    if bool(getattr(config, "use_sliding_window", False)):
        raise RuntimeError("replication forbids sliding-window attention")
    validate_loaded_attention_backend(config)
    parameters = tuple(model.parameters())
    if any(parameter.dtype != torch.bfloat16 for parameter in parameters):
        raise RuntimeError("loaded model parameters are not uniformly BF16")
    if any(parameter.device.type != "cuda" for parameter in parameters):
        raise RuntimeError(
            "loaded model parameters are not all on the single CUDA device"
        )
    count = sum(parameter.numel() for parameter in parameters)
    if spec.parameter_count is not None and count != spec.parameter_count:
        raise RuntimeError(
            f"loaded parameter count {count} differs from {spec.parameter_count}"
        )


def warmup_memory_gate(
    model: Any,
    sample_manifest: Mapping[str, Any],
    token_stream: Sequence[int],
    spec: ModelSpec,
    *,
    logit_kwargs: Mapping[str, int],
) -> int:
    """Exercise the reportable state shapes once without publishing outcomes."""

    rebuilt = e4.reconstruct_regime_tokens(
        token_stream, sample_manifest["warmup"], PRIMARY_REGIME
    )
    prefix_ids = torch.tensor(
        [rebuilt["target_prefix"]], device="cuda:0", dtype=torch.long
    )
    span_ids = torch.tensor([rebuilt["A"]], device="cuda:0", dtype=torch.long)
    continuation_ids = torch.tensor([rebuilt["B"]], device="cuda:0", dtype=torch.long)
    torch.cuda.reset_peak_memory_stats()
    prefix = model(input_ids=prefix_ids, use_cache=True, **dict(logit_kwargs))
    source_layers = e1._extract_prefix_layers(  # pylint: disable=protected-access
        prefix.past_key_values
    )
    pf_body = model(
        input_ids=span_ids[:, :-1],
        past_key_values=clone_dynamic_cache(prefix.past_key_values),
        use_cache=True,
        **dict(logit_kwargs),
    )
    pf_split = model(
        input_ids=span_ids[:, -1:],
        past_key_values=clone_dynamic_cache(pf_body.past_key_values),
        use_cache=True,
        **dict(logit_kwargs),
    )
    gold_segment = _slice_segment(
        pf_body.past_key_values, N_TOKENS, N_TOKENS + MAPPED_TOKENS
    )
    raw_segment = e1._map_source_segment(  # pylint: disable=protected-access
        model=model,
        source_layers=source_layers,
        source_start=SOURCE_START,
        target_start=N_TOKENS,
        length=MAPPED_TOKENS,
        qwen2_rotary_cos_sin=native_rotary_cos_sin,
        remap_post_rope_keys=e4.remap_post_rope_keys,
        finish_phase=lambda _name: None,
    )
    hybrid, _ = _build_hybrid_output(
        model,
        prefix.past_key_values,
        span_ids[:, -1:],
        raw_segment,
        gold_segment,
        token_indices=tuple(range(MAPPED_TOKENS)),
        layer_indices=tuple(range(EXPECTED_LAYERS)),
        components="value",
        logit_kwargs=logit_kwargs,
    )
    teacher = _teacher_logits(model, hybrid, continuation_ids)
    if tuple(teacher.shape[:2]) != (1, B_TOKENS):
        raise RuntimeError("warmup teacher-forced shape differs from protocol")
    peak = int(torch.cuda.max_memory_allocated())
    if spec.memory_ceiling_bytes is not None and peak > spec.memory_ceiling_bytes:
        raise RuntimeError(
            f"warmup peak {peak} exceeds frozen ceiling {spec.memory_ceiling_bytes}"
        )
    del (
        prefix,
        source_layers,
        pf_body,
        pf_split,
        gold_segment,
        raw_segment,
        hybrid,
        teacher,
        prefix_ids,
        span_ids,
        continuation_ids,
    )
    gc.collect()
    torch.cuda.empty_cache()
    return peak


def _public_path(path: Path, output_root: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path.relative_to(output_root))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=sorted(MODEL_SPECS), required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--finalize-only", action="store_true")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--model-root", type=Path, default=Path("artifacts/models"))
    parser.add_argument(
        "--dataset-root", type=Path, default=Path("artifacts/datasets/wikitext")
    )
    parser.add_argument(
        "--sample-manifest",
        type=Path,
        default=Path(
            "results/e5b/qwen_replication_v1/"
            "qwen_wikitext2_replay_sample_manifest.json"
        ),
    )
    parser.add_argument(
        "--dataset-log",
        type=Path,
        default=Path(
            "results/environment/remote/"
            "qwen_replication_wikitext_dataset_manifest.json"
        ),
    )
    parser.add_argument(
        "--tokenizer-identity",
        type=Path,
        default=Path(
            "results/environment/remote/qwen_replication_tokenizer_identity.json"
        ),
    )
    parser.add_argument(
        "--builder",
        type=Path,
        default=Path("scripts/prepare_qwen_replication_wikitext.py"),
    )
    parser.add_argument(
        "--checkpoint-builder",
        type=Path,
        default=Path("scripts/build_qwen_checkpoint_manifests.py"),
    )
    parser.add_argument(
        "--analyzer",
        type=Path,
        default=Path("experiments/e5b_qwen_analyze.py"),
    )
    parser.add_argument("--model-manifest", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument(
        "--environment-evidence", type=Path, action="append", default=None
    )
    parser.add_argument("--shard-index", type=int, choices=(0, 1))
    parser.add_argument("--num-shards", type=int, default=NUM_SHARDS)
    parser.add_argument("--physical-gpu-index", type=int, choices=(0, 1))
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args(argv)


def _resolve_cli_paths(args: argparse.Namespace, spec: ModelSpec) -> None:
    if args.config is None:
        args.config = Path(spec.config_relative)
    if args.model_manifest is None:
        args.model_manifest = Path(spec.model_manifest_relative)
    if args.output_root is None:
        args.output_root = Path(spec.output_relative)
    if args.environment_evidence is None:
        args.environment_evidence = [
            Path("results/environment/remote/pip_freeze.txt"),
            Path("results/environment/remote/python_torch.txt"),
            Path("requirements/experiment.txt"),
            Path("requirements/torch-cu130.txt"),
        ]
    for field in (
        "config",
        "model_root",
        "dataset_root",
        "sample_manifest",
        "dataset_log",
        "tokenizer_identity",
        "builder",
        "checkpoint_builder",
        "analyzer",
        "model_manifest",
        "output_root",
    ):
        setattr(args, field, resolve_project_path(getattr(args, field)))
    args.environment_evidence = [
        resolve_project_path(path) for path in args.environment_evidence
    ]


def _build_execution_contract(
    args: argparse.Namespace, spec: ModelSpec
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    sample_manifest = load_verified_sample_manifest(
        args.sample_manifest, args.dataset_log, args.tokenizer_identity
    )
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if not isinstance(config, Mapping):
        raise RuntimeError("model YAML is not an object")
    validate_model_config_yaml(config, spec)
    provenance = provenance_hashes(
        builder_path=args.builder,
        sample_manifest_path=args.sample_manifest,
        dataset_log_path=args.dataset_log,
        tokenizer_identity_path=args.tokenizer_identity,
        analyzer_path=args.analyzer,
        config_path=args.config,
        model_manifest_path=args.model_manifest,
        checkpoint_builder_path=args.checkpoint_builder,
        environment_evidence=args.environment_evidence,
    )
    plan = primary_case_plan(sample_manifest, variant=spec.variant)
    fingerprint = build_fingerprint_payload(
        spec=spec,
        plan=plan,
        sample_manifest=sample_manifest,
        provenance=provenance,
    )
    return sample_manifest, plan, fingerprint


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    spec = MODEL_SPECS[args.variant]
    _resolve_cli_paths(args, spec)
    if args.prepare_only and args.finalize_only:
        raise ValueError("--prepare-only and --finalize-only are mutually exclusive")
    if args.num_shards != NUM_SHARDS:
        raise ValueError("reportable Qwen replication requires exactly two shards")

    sample_manifest, plan, fingerprint_payload = _build_execution_contract(args, spec)
    if args.prepare_only:
        manifest, path = ensure_prepared_manifest(args.output_root, fingerprint_payload)
        print(
            json.dumps(
                {
                    "action": "prepared",
                    "variant": spec.variant,
                    "path": str(path),
                    "run_fingerprint": manifest["run_fingerprint"],
                    "planned_cases": len(plan),
                    "model_forward_executed": False,
                },
                sort_keys=True,
            )
        )
        return

    manifest, manifest_path = require_prepared_manifest(
        args.output_root, fingerprint_payload
    )
    if args.finalize_only:
        completion = finalize_if_complete(
            args.output_root, manifest, spec, require_complete=True
        )
        if completion is None:  # pragma: no cover - require_complete contract
            raise AssertionError("required finalization returned no completion")
        print(
            json.dumps(
                {
                    "action": "finalized",
                    "variant": spec.variant,
                    "complete_cases": completion["complete_cases"],
                    "completion": str(args.output_root / "completion.json"),
                },
                sort_keys=True,
            )
        )
        return

    if sys.version_info[:2] != (3, 12):
        raise RuntimeError(f"formal execution requires CPython 3.12, got {sys.version}")
    if transformers.__version__ != EXPECTED_TRANSFORMERS_VERSION:
        raise RuntimeError(
            f"Qwen replication requires transformers {EXPECTED_TRANSFORMERS_VERSION}, "
            f"got {transformers.__version__}"
        )
    if torch.__version__ != "2.12.1+cu130" or torch.version.cuda != "13.0":
        raise RuntimeError(
            f"frozen torch/CUDA build mismatch: {torch.__version__}/{torch.version.cuda}"
        )
    if args.shard_index is None or args.physical_gpu_index is None:
        raise ValueError("GPU execution requires shard and physical GPU indices")
    cublas_workspace_config = require_deterministic_cuda_environment()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.physical_gpu_index):
        raise RuntimeError("GPU guard must expose the declared physical GPU only")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("GPU guard must expose exactly one CUDA device")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    gpu_name = torch.cuda.get_device_name(device)
    if "RTX PRO 6000" not in gpu_name:
        raise RuntimeError(f"unexpected reportable GPU: {gpu_name}")
    preflight = e4.latest_guard_preflight(args.physical_gpu_index)

    model_path = args.model_root / spec.local_slug / spec.revision
    checkpoint_payload = json.loads(args.model_manifest.read_text(encoding="utf-8"))
    role = _checkpoint_role(spec)
    checkpoint_evidence.validate_checkpoint_manifest(
        checkpoint_payload, model_path, role
    )
    token_stream = rebuild_verified_token_stream(
        model_path=model_path,
        dataset_root=args.dataset_root,
        sample_manifest=sample_manifest,
        role=role,
    )

    seed = 20260722 + int(args.shard_index)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="eager",
        )
        .to(device)
        .eval()
    )
    validate_loaded_model(model, spec)
    logit_name, logit_kwargs = e1._last_logit_kwarg(  # pylint: disable=protected-access
        model
    )
    with torch.inference_mode():
        warmup_peak = warmup_memory_gate(
            model,
            sample_manifest,
            token_stream,
            spec,
            logit_kwargs=logit_kwargs,
        )

    selected = shard_plan(
        plan, shard_index=args.shard_index, num_shards=args.num_shards
    )
    shard_path = (
        args.output_root
        / "shards"
        / f"shard-{args.shard_index:03d}-of-{NUM_SHARDS:03d}.json"
    )
    state: dict[str, Any] = {
        "schema_version": SHARD_SCHEMA_VERSION,
        "status": "running",
        "variant": spec.variant,
        "run_fingerprint": manifest["run_fingerprint"],
        "shard_index": args.shard_index,
        "num_shards": NUM_SHARDS,
        "planned_case_ids": [entry["case_id"] for entry in selected],
        "completed_cases": [],
        "resume_skipped_cases": [],
        "failures": [],
        "runtime": {
            "python": sys.version.replace("\n", " "),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda_runtime": torch.version.cuda,
            "visible_gpu": gpu_name,
            "physical_gpu_index": args.physical_gpu_index,
            "cublas_workspace_config": cublas_workspace_config,
            "last_logit_forward_kwarg": logit_name,
            "manifest_sha256": canonicalized_sha256_file(manifest_path),
            "checkpoint_manifest_sha256": canonicalized_sha256_file(args.model_manifest),
            "gpu_preflight_path": preflight["path"],
            "gpu_preflight_sha256": preflight["sha256"],
            "warmup_peak_allocated_bytes_not_a_result": warmup_peak,
        },
        "started_at": e4.utc_now(),
    }
    prior_case_hashes: dict[str, str] = {}
    if shard_path.exists():
        previous_sha256 = canonicalized_sha256_file(shard_path)
        previous = json.loads(shard_path.read_text(encoding="utf-8"))
        identity = {
            "schema_version": SHARD_SCHEMA_VERSION,
            "variant": spec.variant,
            "run_fingerprint": manifest["run_fingerprint"],
            "shard_index": args.shard_index,
            "num_shards": NUM_SHARDS,
            "planned_case_ids": [entry["case_id"] for entry in selected],
        }
        for key, expected in identity.items():
            if previous.get(key) != expected:
                raise RuntimeError(f"Qwen shard resume identity mismatch: {key}")
        if not args.resume:
            raise FileExistsError(f"shard progress already exists: {shard_path}")
        for field in ("completed_cases", "resume_skipped_cases"):
            records = previous.get(field, [])
            if not isinstance(records, list):
                raise RuntimeError(f"Qwen shard resume field {field} is malformed")
            for record in records:
                if not isinstance(record, Mapping) or set(record) != {
                    "case_id",
                    "sha256",
                }:
                    raise RuntimeError(f"Qwen shard resume field {field} is malformed")
                case_id = str(record["case_id"])
                digest = str(record["sha256"])
                if (
                    case_id in prior_case_hashes
                    and prior_case_hashes[case_id] != digest
                ):
                    raise RuntimeError("Qwen shard records conflicting case hashes")
                prior_case_hashes[case_id] = digest
        state["resumed_from_shard_sha256"] = previous_sha256
        state["prior_recorded_case_hashes"] = prior_case_hashes
    e4.atomic_replace_json(shard_path, state)

    with torch.inference_mode():
        for entry in selected:
            case_path = case_artifact_path(
                args.output_root, entry, shard_index=args.shard_index
            )
            recorded = prior_case_hashes.get(str(entry["case_id"]))
            if recorded is not None and not case_path.exists():
                raise RuntimeError(f"recorded case disappeared: {entry['case_id']}")
            if case_path.exists():
                if not args.resume:
                    raise FileExistsError(f"case already exists: {case_path}")
                before = canonicalized_sha256_file(case_path)
                existing = json.loads(case_path.read_text(encoding="utf-8"))
                validate_existing_case(
                    existing,
                    entry,
                    spec,
                    run_fingerprint=str(manifest["run_fingerprint"]),
                    shard_index=args.shard_index,
                )
                if before != canonicalized_sha256_file(case_path):
                    raise RuntimeError("case changed during resume validation")
                if recorded is not None and recorded != before:
                    raise RuntimeError("case hash differs from prior shard evidence")
                state["resume_skipped_cases"].append(
                    {"case_id": entry["case_id"], "sha256": before}
                )
                e4.atomic_replace_json(shard_path, state)
                continue
            try:
                payload = run_one_case(
                    model,
                    sample_manifest,
                    token_stream,
                    entry,
                    spec,
                    run_fingerprint=str(manifest["run_fingerprint"]),
                    shard_index=args.shard_index,
                    logit_kwargs=logit_kwargs,
                )
                validate_existing_case(
                    payload,
                    entry,
                    spec,
                    run_fingerprint=str(manifest["run_fingerprint"]),
                    shard_index=args.shard_index,
                )
                e4.atomic_create_json(case_path, payload)
                state["completed_cases"].append(
                    {"case_id": entry["case_id"], "sha256": canonicalized_sha256_file(case_path)}
                )
                print(
                    json.dumps(
                        {
                            "action": "complete",
                            "variant": spec.variant,
                            "case_id": entry["case_id"],
                            "shard": args.shard_index,
                        },
                        sort_keys=True,
                    )
                )
            except Exception as error:  # preserve exact plan for a resumable rerun
                failure = {
                    "case_id": entry["case_id"],
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "contains_decoded_text": False,
                    "contains_token_id_arrays": False,
                    "failed_at": e4.utc_now(),
                }
                failure_path = case_path.parent.parent / "failures" / case_path.name
                e4.atomic_replace_json(failure_path, failure)
                state["failures"].append(
                    {
                        "case_id": entry["case_id"],
                        "failure": _public_path(failure_path, args.output_root),
                    }
                )
                print(
                    json.dumps(
                        {
                            "action": "failure",
                            "variant": spec.variant,
                            "case_id": entry["case_id"],
                            "error_type": type(error).__name__,
                        },
                        sort_keys=True,
                    ),
                    file=sys.stderr,
                )
            finally:
                e4.atomic_replace_json(shard_path, state)

    state["status"] = "complete" if not state["failures"] else "complete_with_failures"
    state["completed_at"] = e4.utc_now()
    e4.atomic_replace_json(shard_path, state)
    finalize_if_complete(args.output_root, manifest, spec, require_complete=False)
    if state["failures"]:
        raise RuntimeError(
            f"Qwen shard completed with {len(state['failures'])} failures"
        )


if __name__ == "__main__":
    main()
