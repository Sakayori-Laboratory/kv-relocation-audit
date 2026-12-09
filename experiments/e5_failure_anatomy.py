#!/usr/bin/env python3
"""Frozen E5 oracle causal-patching audit for copied-span KV relocation.

E5 reuses only the 90 immutable E4 primary WikiText-2 cases.  It creates a
schedule-matched PF-split gold cache, restores preregistered token/layer/K/V
subsets of raw TX-B1 from that gold cache, and measures continuation quality.
Gold restoration is a mechanistic intervention, not an executable repair.

The runner deliberately has a CPU-only ``--prepare-only`` phase.  That phase
binds the immutable E5 plan to the runner/helper/E4 hashes before any model is
loaded.  Reportable GPU shards refuse to run without the matching manifest.
Case artifacts contain metric arrays and hashes, never corpus text, prediction
token IDs, or gold token IDs.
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
from pathlib import Path
from typing import Any, Sequence

import torch
import transformers
import yaml
from torch import Tensor
from transformers import AutoModelForCausalLM, AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

import e1_oracle_benchmark as e1  # noqa: E402
import e4_wikitext_replay as e4  # noqa: E402
from direct_kv.cache_interventions import (  # noqa: E402
    normalized_token_error_scores,
    protocol_hash_random_indices,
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


SCHEMA_VERSION = "e5-failure-anatomy-case-v1"
RUN_SCHEMA_VERSION = "e5-failure-anatomy-run-v1"
SHARD_SCHEMA_VERSION = "e5-failure-anatomy-shard-v1"
COMPLETION_SCHEMA_VERSION = "e5-failure-anatomy-completion-v1"
PROTOCOL_SHA256 = "7132dc95374e4f7d61d5038058b6ecc501f3f4e5afdacd8c7ef3c65d2ef335a4"
MODEL_REVISION = "effd688a12921b4cc83e3312b6feb579f70f9c71"
MODEL_ID = "HuggingFaceTB/SmolLM2-1.7B"
EXPECTED_TRANSFORMERS_VERSION = "5.14.1"
PRIMARY_REGIME = "primary_n2048_l512"
N_TOKENS = 2_048
L_TOKENS = 512
MAPPED_TOKENS = L_TOKENS - 1
B_TOKENS = 64
CONTENT_SEEDS = (11, 23, 47)
EXPECTED_LAYERS = 24
EXPECTED_KV_HEADS = 32
EXPECTED_HEAD_DIM = 64
NUM_SHARDS = 2
TOKEN_BUDGETS = (("0.05", 26), ("0.15", 77), ("0.30", 154))
TOKEN_STRATEGIES = (
    "front",
    "center",
    "tail",
    "random",
    "top_state_error_oracle",
)
LAYER_BLOCKS = tuple((start, start + 4) for start in range(0, 24, 4))
CONTROL_PATHS = (
    "pf_chunk_e4",
    "pf_split_gold",
    "tx_raw",
    "tx_raw_gold_boundary_kv",
)
COMPONENT_PATHS = ("gold_K_raw_V", "raw_K_gold_V")
E4_FROZEN_FILES = {
    "e4_protocol": (
        "experiments/E4_PROTOCOL.md",
        "f880b82e8dc28d56287986f9337e629223a014b1ec207c8093da306d51bbbb7c",
    ),
    "e4_runner": (
        "experiments/e4_wikitext_replay.py",
        "4f9db4747b4640227155304767f07c9514c24c66c2912a6c9f19f464206e3b2e",
    ),
    "e4_analyzer": (
        "experiments/e4_analyze.py",
        "3b0ac0c86ea4315157ca6f6f0deecc75fa211c1eab851fba79832b800067e3bf",
    ),
    "e4_sample_manifest": (
        "results/e4/wikitext2_replay_sample_manifest.json",
        "a5c268fe349d038f70821bef051cc1a2114e06f2f8bcf74250014917ecd220e8",
    ),
    "e4_run_manifest": (
        "results/raw/remote/e4/wikitext2_replay_v1/manifest.json",
        "0312bc495eba553958617f73cdeccb95a4828adea1c090c4ca6f7475d53de66f",
    ),
    "e4_analysis": (
        "results/e4/analysis_v1/analysis.json",
        "30123314a4ff78c07036354bf97b213f975c87962c9d0230d41b0e9c90dddc37",
    ),
}


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def resolve_project_path(path: Path) -> Path:
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def intervention_specs() -> list[dict[str, Any]]:
    """Return the frozen ordered set of 27 reportable paths."""

    specs: list[dict[str, Any]] = [
        {"path": "pf_chunk_e4", "axis": "control", "oracle_fraction": 1.0},
        {"path": "pf_split_gold", "axis": "control", "oracle_fraction": 1.0},
        {"path": "tx_raw", "axis": "control", "oracle_fraction": 0.0},
        {
            "path": "tx_raw_gold_boundary_kv",
            "axis": "boundary_control",
            "oracle_fraction": None,
        },
    ]
    for budget_label, token_count in TOKEN_BUDGETS:
        suffix = budget_label.replace("0.", "q")
        for strategy in TOKEN_STRATEGIES:
            specs.append(
                {
                    "path": f"token_{strategy}_{suffix}",
                    "axis": "token",
                    "strategy": strategy,
                    "budget_label": budget_label,
                    "token_count": token_count,
                    "oracle_fraction": token_count / MAPPED_TOKENS,
                }
            )
    for start, end in LAYER_BLOCKS:
        specs.append(
            {
                "path": f"layers_{start:02d}_{end - 1:02d}",
                "axis": "layer",
                "layer_start": start,
                "layer_end_exclusive": end,
                "oracle_fraction": 4 / EXPECTED_LAYERS,
            }
        )
    specs.extend(
        [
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
    )
    if len(specs) != 27 or len({item["path"] for item in specs}) != 27:
        raise AssertionError("E5 must define exactly 27 unique paths")
    if sum(item["axis"] not in {"control"} for item in specs) != 24:
        raise AssertionError("E5 must define exactly 24 partial interventions")
    return specs


def greedy_subset_ids(samples: Sequence[dict[str, Any]]) -> tuple[str, ...]:
    """Select ten outcome-independent sample IDs per frozen content seed."""

    selected: list[str] = []
    for seed in CONTENT_SEEDS:
        group = [item for item in samples if int(item["content_seed"]) == seed]
        if len(group) != 30:
            raise RuntimeError(f"content seed {seed} must contain exactly 30 samples")
        ranked = sorted(
            group,
            key=lambda item: (
                hashlib.sha256(
                    f"e5-greedy-subset-v1|{item['sample_id']}".encode("utf-8")
                ).digest(),
                str(item["sample_id"]),
            ),
        )
        selected.extend(str(item["sample_id"]) for item in ranked[:10])
    if len(selected) != 30 or len(set(selected)) != 30:
        raise AssertionError("greedy subset must contain 30 unique samples")
    return tuple(selected)


def _e4_case_path(sample: dict[str, Any]) -> Path:
    shard = int(sample["global_index"]) % NUM_SHARDS
    case_id = f"{PRIMARY_REGIME}--{sample['sample_id']}"
    return (
        PROJECT_ROOT
        / "results/raw/remote/e4/wikitext2_replay_v1"
        / f"shard_{shard:03d}_of_{NUM_SHARDS:03d}"
        / "cases"
        / f"{case_id}.json"
    )


def primary_case_plan(
    sample_manifest: dict[str, Any], *, bind_e4_cases: bool
) -> list[dict[str, Any]]:
    samples = sorted(
        sample_manifest.get("samples", []), key=lambda item: item["global_index"]
    )
    greedy_ids = frozenset(greedy_subset_ids(samples))
    plan: list[dict[str, Any]] = []
    for sample in samples:
        record = sample.get("regimes", {}).get(PRIMARY_REGIME)
        if record is None:
            raise RuntimeError(f"sample {sample.get('sample_id')} lacks primary regime")
        if (int(record["n"]), int(record["l"]), int(record["b"])) != (
            N_TOKENS,
            L_TOKENS,
            B_TOKENS,
        ):
            raise RuntimeError("E5 primary case dimensions drifted from the protocol")
        entry: dict[str, Any] = {
            "case_id": f"e5--{sample['sample_id']}",
            "sample_id": str(sample["sample_id"]),
            "global_index": int(sample["global_index"]),
            "content_seed": int(sample["content_seed"]),
            "regime": PRIMARY_REGIME,
            "run_greedy_64": str(sample["sample_id"]) in greedy_ids,
            "token_hashes": dict(record["token_hashes"]),
        }
        if bind_e4_cases:
            e4_path = _e4_case_path(sample)
            if not e4_path.is_file():
                raise FileNotFoundError(f"missing frozen E4 primary case: {e4_path}")
            expected = json.loads(e4_path.read_text(encoding="utf-8"))
            if expected.get("case_id") != f"{PRIMARY_REGIME}--{sample['sample_id']}":
                raise RuntimeError("E4 primary case identity mismatch")
            entry["e4_case"] = {
                "path": str(e4_path.relative_to(PROJECT_ROOT)),
                "sha256": canonicalized_sha256_file(e4_path),
            }
        plan.append(entry)
    counts = Counter(item["content_seed"] for item in plan)
    if len(plan) != 90 or counts != Counter({11: 30, 23: 30, 47: 30}):
        raise RuntimeError("E5 plan must contain exactly 90 primary cases, 30 per seed")
    if len({item["case_id"] for item in plan}) != 90:
        raise RuntimeError("E5 case IDs are not unique")
    return plan


def shard_plan(
    plan: Sequence[dict[str, Any]], *, shard_index: int, num_shards: int
) -> list[dict[str, Any]]:
    if num_shards != NUM_SHARDS or not 0 <= shard_index < NUM_SHARDS:
        raise ValueError("reportable E5 requires exactly two shards")
    return [dict(item) for item in plan if int(item["global_index"]) % 2 == shard_index]


def case_artifact_path(
    output_root: Path, entry: dict[str, Any], *, shard_index: int
) -> Path:
    return (
        output_root
        / f"shard_{shard_index:03d}_of_{NUM_SHARDS:03d}"
        / "cases"
        / f"{entry['case_id']}.json"
    )


def verify_e4_immutable_files() -> dict[str, str]:
    observed: dict[str, str] = {}
    for name, (relative, expected) in E4_FROZEN_FILES.items():
        path = PROJECT_ROOT / relative
        actual = canonicalized_sha256_file(path)
        if actual != expected:
            raise RuntimeError(
                f"frozen E4 hash mismatch for {name}: expected {expected}, got {actual}"
            )
        observed[name] = actual
    return observed


def provenance_hashes(config_path: Path) -> dict[str, str]:
    frozen = verify_e4_immutable_files()
    paths = {
        "e5_protocol": PROJECT_ROOT / "experiments/E5_PROTOCOL.md",
        "e5_runner": Path(__file__),
        "intervention_helper": PROJECT_ROOT / "src/direct_kv/cache_interventions.py",
        "cache_helper": PROJECT_ROOT / "src/direct_kv/hf_qwen.py",
        "rope_helper": PROJECT_ROOT / "src/direct_kv/hf_rope.py",
        "model_config": config_path,
        "dataset_log": PROJECT_ROOT
        / "results/environment/remote/e4_wikitext_dataset_manifest.json",
        "model_manifest": PROJECT_ROOT
        / "results/environment/remote/model_manifest_smollm2_1.7b.json",
    }
    observed = {name: canonicalized_sha256_file(path) for name, path in paths.items()}
    if observed["e5_protocol"] != PROTOCOL_SHA256:
        raise RuntimeError("frozen E5 protocol hash mismatch")
    return {**frozen, **observed}


def build_fingerprint_payload(
    plan: Sequence[dict[str, Any]], provenance: dict[str, str]
) -> dict[str, Any]:
    greedy = [item["sample_id"] for item in plan if item["run_greedy_64"]]
    return {
        "schema_version": RUN_SCHEMA_VERSION,
        "protocol_version": "e5-kv-causal-patching-v1.0",
        "protocol_sha256": PROTOCOL_SHA256,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "dtype": "torch.bfloat16",
        "attention_implementation": "eager",
        "workload": {"regime": PRIMARY_REGIME, "n": 2048, "l": 512, "b": 64},
        "num_shards": NUM_SHARDS,
        "shard_assignment": "sample_global_index modulo 2",
        "paths": intervention_specs(),
        "plan": list(plan),
        "greedy_subset": {
            "count": 30,
            "sample_ids": greedy,
            "canonical_sha256": canonical_sha256(greedy),
            "selection": "lowest SHA256(e5-greedy-subset-v1|sample_id), ten per seed",
        },
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
        "performance_claim_allowed": False,
        "provenance_sha256": provenance,
    }


def ensure_prepared_manifest(
    output_root: Path, fingerprint_payload: dict[str, Any]
) -> tuple[dict[str, Any], Path]:
    fingerprint = canonical_sha256(fingerprint_payload)
    path = output_root / "manifest.json"
    payload = {
        **fingerprint_payload,
        "run_fingerprint": fingerprint,
        "prepared_at": e4.utc_now(),
        "status": "prepared_before_e5_model_execution",
    }
    if not path.exists():
        try:
            e4.atomic_create_json(path, payload)
        except FileExistsError:
            pass
    existing = json.loads(path.read_text(encoding="utf-8"))
    validate_prepared_manifest(existing, fingerprint_payload)
    return existing, path


def validate_prepared_manifest(
    manifest: dict[str, Any], fingerprint_payload: dict[str, Any]
) -> None:
    """Deeply bind a prepared manifest to the reconstructed frozen payload."""

    dynamic_keys = {"run_fingerprint", "prepared_at", "status"}
    if set(manifest) != set(fingerprint_payload) | dynamic_keys:
        raise RuntimeError("E5 prepared manifest fields differ from the frozen schema")
    reconstructed = {key: manifest.get(key) for key in fingerprint_payload}
    if reconstructed != fingerprint_payload:
        raise RuntimeError("E5 prepared manifest payload differs from the frozen plan")
    expected_fingerprint = canonical_sha256(fingerprint_payload)
    if manifest.get("run_fingerprint") != expected_fingerprint:
        raise RuntimeError("E5 prepared manifest fingerprint mismatch")
    if manifest.get("status") != "prepared_before_e5_model_execution":
        raise RuntimeError("E5 prepared manifest has an invalid status")
    if not isinstance(manifest.get("prepared_at"), str) or not manifest["prepared_at"]:
        raise RuntimeError("E5 prepared manifest lacks its preparation timestamp")


def require_prepared_manifest(
    output_root: Path, fingerprint_payload: dict[str, Any]
) -> tuple[dict[str, Any], Path]:
    path = output_root / "manifest.json"
    if not path.is_file():
        raise RuntimeError("run --prepare-only before any E5 model execution")
    existing = json.loads(path.read_text(encoding="utf-8"))
    validate_prepared_manifest(existing, fingerprint_payload)
    return existing, path


def _slice_segment(
    cache: Any, start: int, end: int
) -> tuple[tuple[Tensor, Tensor], ...]:
    layers = dynamic_cache_to_tensors(cache)
    return tuple(
        (key[..., start:end, :].clone(), value[..., start:end, :].clone())
        for key, value in layers
    )


def _append_segment(prefix_cache: Any, segment: Sequence[tuple[Tensor, Tensor]]) -> Any:
    cache = clone_dynamic_cache(prefix_cache)
    return e1._append_cache_in_place(cache, segment)  # pylint: disable=protected-access


def _segment_unchanged(
    actual: Sequence[tuple[Tensor, Tensor]],
    snapshot: Sequence[tuple[Tensor, Tensor]],
) -> bool:
    return all(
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
    if len(candidate_layers) != len(gold_layers):
        raise AssertionError("boundary cache layer count mismatch")
    rows = []
    for layer, (candidate_pair, gold_pair) in enumerate(
        zip(candidate_layers, gold_layers, strict=True)
    ):
        rows.append(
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
    return {"position": position, "layers": rows}


def _teacher_logits(
    model: Any,
    initial_output: Any,
    continuation_ids: Tensor,
) -> Tensor:
    teacher = model(
        input_ids=continuation_ids[:, :-1],
        past_key_values=clone_dynamic_cache(initial_output.past_key_values),
        use_cache=True,
    )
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


def _greedy_metrics(
    model: Any,
    candidate_output: Any,
    gold_tokens: Sequence[int],
    corpus_ids: Tensor,
    *,
    logit_kwargs: dict[str, int],
) -> dict[str, Any]:
    candidate = e4.greedy_continuation_64(
        model, candidate_output, logit_kwargs=logit_kwargs
    )
    corpus = [int(value) for value in corpus_ids[0].detach().cpu().tolist()]
    return {
        "candidate_sha256": e4.token_hash(candidate),
        "gold_sha256": e4.token_hash(gold_tokens),
        "candidate_vs_gold": e4.sequence_comparison(candidate, gold_tokens),
        "candidate_vs_corpus": e4.sequence_comparison(candidate, corpus),
    }


def _full_cache_boundary_patch(raw_output: Any, gold_output: Any, position: int) -> Any:
    raw = dynamic_cache_to_tensors(raw_output.past_key_values)
    gold = dynamic_cache_to_tensors(gold_output.past_key_values)
    restored = restore_segment_from_gold(
        raw,
        gold,
        token_indices=(position,),
        layer_indices=tuple(range(len(raw))),
        components="both",
    )
    return dynamic_cache_from_tensors(restored)


def _path_masks(
    spec: dict[str, Any],
    *,
    case_id: str,
    raw_segment: Sequence[tuple[Tensor, Tensor]],
    gold_segment: Sequence[tuple[Tensor, Tensor]],
    top_error_scores: Sequence[float],
) -> tuple[tuple[int, ...], tuple[int, ...], str]:
    axis = spec["axis"]
    all_tokens = tuple(range(MAPPED_TOKENS))
    all_layers = tuple(range(EXPECTED_LAYERS))
    if axis == "token":
        count = int(spec["token_count"])
        strategy = str(spec["strategy"])
        if strategy in {"front", "center", "tail"}:
            tokens = select_indices(MAPPED_TOKENS, count, strategy)
        elif strategy == "random":
            tokens = protocol_hash_random_indices(
                MAPPED_TOKENS,
                count,
                case_id=case_id,
                budget_label=str(spec["budget_label"]),
            )
        elif strategy == "top_state_error_oracle":
            tokens = select_indices(
                MAPPED_TOKENS,
                count,
                "top-error",
                error_scores=top_error_scores,
            )
        else:  # pragma: no cover - frozen spec assertion
            raise AssertionError(f"unknown token strategy {strategy}")
        return tokens, all_layers, "both"
    if axis == "layer":
        layers = tuple(
            range(int(spec["layer_start"]), int(spec["layer_end_exclusive"]))
        )
        return all_tokens, layers, "both"
    if axis == "component":
        return all_tokens, all_layers, str(spec["components"])
    raise ValueError(f"path {spec['path']} has no mapped-segment mask")


def _evaluate_path(
    model: Any,
    output: Any,
    gold_output: Any,
    gold_teacher_logits: Tensor,
    continuation_ids: Tensor,
    *,
    run_greedy: bool,
    gold_greedy: Sequence[int] | None,
    logit_kwargs: dict[str, int],
    budget: dict[str, Any] | None,
) -> dict[str, Any]:
    candidate_logits = _teacher_logits(model, output, continuation_ids)
    result: dict[str, Any] = {
        "boundary_logits_vs_pf_split": _safe_logits_metrics(
            output.logits[:, -1, :], gold_output.logits[:, -1, :]
        ),
        "boundary_cache_vs_pf_split": _boundary_cache_metrics(
            output.past_key_values,
            gold_output.past_key_values,
            N_TOKENS + MAPPED_TOKENS,
        ),
        "continuation": _continuation_metrics(
            gold_teacher_logits, candidate_logits, continuation_ids
        ),
        "oracle_state_budget": budget,
        "greedy_64": None,
    }
    if run_greedy:
        if gold_greedy is None:
            raise AssertionError("greedy subset lacks gold greedy continuation")
        result["greedy_64"] = _greedy_metrics(
            model,
            output,
            gold_greedy,
            continuation_ids,
            logit_kwargs=logit_kwargs,
        )
    del candidate_logits
    return result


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
    logit_kwargs: dict[str, int],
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
        **logit_kwargs,
    )
    return output, budget


def run_one_case(
    model: Any,
    sample_manifest: dict[str, Any],
    token_stream: Sequence[int],
    entry: dict[str, Any],
    expected_e4: dict[str, Any],
    *,
    run_fingerprint: str,
    shard_index: int,
    logit_kwargs: dict[str, int],
) -> dict[str, Any]:
    started = time.perf_counter()
    sample = e4.find_sample(sample_manifest, entry["sample_id"])
    rebuilt = e4.reconstruct_regime_tokens(token_stream, sample, PRIMARY_REGIME)
    prefix_ids = torch.tensor(
        [rebuilt["target_prefix"]], device="cuda:0", dtype=torch.long
    )
    span_ids = torch.tensor([rebuilt["A"]], device="cuda:0", dtype=torch.long)
    continuation_ids = torch.tensor([rebuilt["B"]], device="cuda:0", dtype=torch.long)
    boundary_ids = span_ids[:, -1:]

    prefix_output = model(input_ids=prefix_ids, use_cache=True, **logit_kwargs)
    prefix_cache = prefix_output.past_key_values
    if cache_sequence_length(prefix_cache) != N_TOKENS:
        raise AssertionError("target-prefix cache length mismatch")
    source_layers = e1._extract_prefix_layers(prefix_cache)  # pylint: disable=protected-access

    pf_chunk = model(
        input_ids=span_ids,
        past_key_values=clone_dynamic_cache(prefix_cache),
        use_cache=True,
        **logit_kwargs,
    )
    pf_body = model(
        input_ids=span_ids[:, :-1],
        past_key_values=clone_dynamic_cache(prefix_cache),
        use_cache=True,
        **logit_kwargs,
    )
    gold_segment = _slice_segment(
        pf_body.past_key_values, N_TOKENS, N_TOKENS + MAPPED_TOKENS
    )
    pf_split = model(
        input_ids=boundary_ids,
        past_key_values=clone_dynamic_cache(pf_body.past_key_values),
        use_cache=True,
        **logit_kwargs,
    )
    raw_segment = e1._map_source_segment(  # pylint: disable=protected-access
        model=model,
        source_layers=source_layers,
        source_start=128,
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
        **logit_kwargs,
    )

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
    full_gold_exact = torch.equal(full_gold.logits, pf_split.logits) and all(
        torch.equal(left, right)
        for left_pair, right_pair in zip(
            dynamic_cache_to_tensors(full_gold.past_key_values),
            dynamic_cache_to_tensors(pf_split.past_key_values),
            strict=True,
        )
        for left, right in zip(left_pair, right_pair, strict=True)
    )
    if not full_gold_exact or not math.isclose(
        float(full_budget["restored_element_fraction"]), 1.0, abs_tol=0.0
    ):
        raise RuntimeError("100% gold hybrid failed to reproduce PF-split exactly")

    gold_teacher_logits = _teacher_logits(model, pf_split, continuation_ids)
    gold_greedy = (
        e4.greedy_continuation_64(model, pf_split, logit_kwargs=logit_kwargs)
        if entry["run_greedy_64"]
        else None
    )
    empty_budget = restoration_budget(
        raw_segment,
        token_indices=(),
        layer_indices=tuple(range(EXPECTED_LAYERS)),
        components="both",
    )
    paths: dict[str, Any] = {}
    paths["pf_chunk_e4"] = _evaluate_path(
        model,
        pf_chunk,
        pf_split,
        gold_teacher_logits,
        continuation_ids,
        run_greedy=entry["run_greedy_64"],
        gold_greedy=gold_greedy,
        logit_kwargs=logit_kwargs,
        budget=None,
    )
    paths["pf_split_gold"] = _evaluate_path(
        model,
        pf_split,
        pf_split,
        gold_teacher_logits,
        continuation_ids,
        run_greedy=entry["run_greedy_64"],
        gold_greedy=gold_greedy,
        logit_kwargs=logit_kwargs,
        budget=full_budget,
    )
    paths["tx_raw"] = _evaluate_path(
        model,
        tx_raw,
        pf_split,
        gold_teacher_logits,
        continuation_ids,
        run_greedy=entry["run_greedy_64"],
        gold_greedy=gold_greedy,
        logit_kwargs=logit_kwargs,
        budget=empty_budget,
    )
    boundary_cache = _full_cache_boundary_patch(
        tx_raw, pf_split, N_TOKENS + MAPPED_TOKENS
    )
    boundary_proxy = type("BoundaryOutput", (), {})()
    boundary_proxy.logits = tx_raw.logits
    boundary_proxy.past_key_values = boundary_cache
    paths["tx_raw_gold_boundary_kv"] = _evaluate_path(
        model,
        boundary_proxy,
        pf_split,
        gold_teacher_logits,
        continuation_ids,
        run_greedy=entry["run_greedy_64"],
        gold_greedy=gold_greedy,
        logit_kwargs=logit_kwargs,
        budget={
            "scope": "boundary token outside mapped L-1 denominator",
            "selected_boundary_tokens": 1,
            "components": "both",
            "selected_layers": EXPECTED_LAYERS,
        },
    )

    top_error_scores = normalized_token_error_scores(raw_segment, gold_segment)
    specs = intervention_specs()
    for spec in specs:
        if spec["path"] in CONTROL_PATHS:
            continue
        tokens, layers, components = _path_masks(
            spec,
            case_id=entry["case_id"],
            raw_segment=raw_segment,
            gold_segment=gold_segment,
            top_error_scores=top_error_scores,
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
        paths[spec["path"]] = _evaluate_path(
            model,
            output,
            pf_split,
            gold_teacher_logits,
            continuation_ids,
            run_greedy=entry["run_greedy_64"],
            gold_greedy=gold_greedy,
            logit_kwargs=logit_kwargs,
            budget=budget,
        )
        del output

    expected_paths = [item["path"] for item in specs]
    if list(paths) != expected_paths:
        raise AssertionError("case path order differs from frozen 27-path grid")
    if not _segment_unchanged(raw_segment, raw_snapshot) or not _segment_unchanged(
        gold_segment, gold_snapshot
    ):
        raise RuntimeError("an intervention mutated an immutable raw/gold segment")

    pf_correct = paths["pf_chunk_e4"]["continuation"]["candidate"][
        "corpus_top1_correct"
    ]
    tx_correct = paths["tx_raw"]["continuation"]["candidate"]["corpus_top1_correct"]
    expected_pf = expected_e4["continuation"]["pf"]["corpus_top1_correct"]
    expected_tx = expected_e4["continuation"]["tx_b1"]["corpus_top1_correct"]
    if pf_correct != expected_pf or tx_correct != expected_tx:
        raise RuntimeError(
            "E5 PF-chunk/raw TX-B1 failed exact E4 correctness reproduction"
        )

    payload = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "case_id": entry["case_id"],
        "sample_id": entry["sample_id"],
        "global_index": entry["global_index"],
        "content_seed": entry["content_seed"],
        "regime": PRIMARY_REGIME,
        "n": N_TOKENS,
        "l": L_TOKENS,
        "b": B_TOKENS,
        "run_fingerprint": run_fingerprint,
        "protocol_sha256": PROTOCOL_SHA256,
        "shard": {"index": shard_index, "count": NUM_SHARDS},
        "oracle_address": True,
        "oracle_causal_intervention_not_a_deployable_repair": True,
        "run_greedy_64": bool(entry["run_greedy_64"]),
        "token_hashes": entry["token_hashes"],
        "e4_reproduction": {
            "expected_case": entry["e4_case"],
            "pf_chunk_boolean_correctness_exact": True,
            "tx_raw_boolean_correctness_exact": True,
            "aggregate_accuracy_tolerance_implied_by_exact_arrays": 1e-6,
        },
        "full_gold_hybrid_equals_pf_split": True,
        "immutable_segments_unchanged_across_conditions": True,
        "paths": paths,
        "instrumented_wall_seconds_not_a_performance_metric": float(
            time.perf_counter() - started
        ),
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
        "completed_at": e4.utc_now(),
    }
    del (
        prefix_output,
        prefix_cache,
        source_layers,
        pf_chunk,
        pf_body,
        pf_split,
        tx_raw,
        raw_cache,
        full_gold,
        gold_teacher_logits,
        gold_greedy,
        prefix_ids,
        span_ids,
        continuation_ids,
        boundary_ids,
    )
    gc.collect()
    torch.cuda.empty_cache()
    return payload


def _require_boolean_array(value: Any, *, length: int, name: str) -> None:
    if (
        not isinstance(value, list)
        or len(value) != length
        or any(not isinstance(item, bool) for item in value)
    ):
        raise RuntimeError(f"{name} must contain exactly {length} Booleans")


def _require_finite_metric_tree(value: Any, *, name: str) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            _require_finite_metric_tree(child, name=f"{name}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _require_finite_metric_tree(child, name=f"{name}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise RuntimeError(f"{name} contains a non-finite metric")
    elif value is not None and not isinstance(value, (str, int, float, bool)):
        raise RuntimeError(f"{name} contains an unsupported JSON value")


def _validate_sequence_comparison(value: Any, *, name: str) -> None:
    expected_keys = {
        "exact_match",
        "token_agreement",
        "token_agreement_rate",
        "first_mismatch",
    }
    if not isinstance(value, dict) or set(value) != expected_keys:
        raise RuntimeError(f"{name} has an invalid sequence-comparison schema")
    _require_boolean_array(
        value["token_agreement"], length=B_TOKENS, name=f"{name}.token_agreement"
    )
    if value["exact_match"] != all(value["token_agreement"]):
        raise RuntimeError(f"{name}.exact_match is inconsistent")
    expected_rate = sum(value["token_agreement"]) / B_TOKENS
    if not math.isclose(
        float(value["token_agreement_rate"]), expected_rate, abs_tol=1e-15
    ):
        raise RuntimeError(f"{name}.token_agreement_rate is inconsistent")
    first = next(
        (
            index
            for index, agreement in enumerate(value["token_agreement"])
            if not agreement
        ),
        None,
    )
    if value["first_mismatch"] != first:
        raise RuntimeError(f"{name}.first_mismatch is inconsistent")


def _validate_path_metrics(result: Any, *, path_name: str, run_greedy: bool) -> None:
    expected_keys = {
        "boundary_logits_vs_pf_split",
        "boundary_cache_vs_pf_split",
        "continuation",
        "oracle_state_budget",
        "greedy_64",
    }
    if not isinstance(result, dict) or set(result) != expected_keys:
        raise RuntimeError(f"E5 path {path_name} has an invalid result schema")

    boundary = result["boundary_cache_vs_pf_split"]
    if (
        not isinstance(boundary, dict)
        or set(boundary) != {"position", "layers"}
        or boundary["position"] != N_TOKENS + MAPPED_TOKENS
        or not isinstance(boundary["layers"], list)
        or len(boundary["layers"]) != EXPECTED_LAYERS
    ):
        raise RuntimeError(f"E5 path {path_name} has invalid boundary-cache metrics")
    for layer_index, row in enumerate(boundary["layers"]):
        if (
            not isinstance(row, dict)
            or set(row) != {"layer", "key", "value"}
            or row["layer"] != layer_index
        ):
            raise RuntimeError(f"E5 path {path_name} has an invalid boundary layer")

    continuation = result["continuation"]
    if not isinstance(continuation, dict) or set(continuation) != {
        "horizon",
        "gold",
        "candidate",
        "gold_vs_candidate",
        "b0",
        "b1_to_b63",
    }:
        raise RuntimeError(f"E5 path {path_name} has invalid continuation metrics")
    if continuation["horizon"] != B_TOKENS:
        raise RuntimeError(f"E5 path {path_name} has the wrong horizon")
    for label in ("gold", "candidate"):
        item = continuation[label]
        if not isinstance(item, dict) or set(item) != {
            "corpus_top1_correct",
            "corpus_nll_nats",
        }:
            raise RuntimeError(f"E5 path {path_name} has invalid {label} metrics")
        _require_boolean_array(
            item["corpus_top1_correct"],
            length=B_TOKENS,
            name=f"{path_name}.{label}.corpus_top1_correct",
        )
        if (
            not isinstance(item["corpus_nll_nats"], list)
            or len(item["corpus_nll_nats"]) != B_TOKENS
        ):
            raise RuntimeError(f"E5 path {path_name} has invalid {label} NLL")
    paired = continuation["gold_vs_candidate"]
    if not isinstance(paired, dict) or set(paired) != {
        "kl_pf_to_tx_nats",
        "js_nats",
        "total_variation",
        "top1_agreement",
    }:
        raise RuntimeError(f"E5 path {path_name} has invalid paired metrics")
    for metric in ("kl_pf_to_tx_nats", "js_nats", "total_variation"):
        if not isinstance(paired[metric], list) or len(paired[metric]) != B_TOKENS:
            raise RuntimeError(f"E5 path {path_name} has invalid {metric}")
    _require_boolean_array(
        paired["top1_agreement"],
        length=B_TOKENS,
        name=f"{path_name}.top1_agreement",
    )
    for label, tokens in (("b0", 1), ("b1_to_b63", B_TOKENS - 1)):
        item = continuation[label]
        if not isinstance(item, dict) or set(item) != {
            "tokens",
            "candidate_accuracy",
            "candidate_mean_nll_nats",
            "mean_kl_gold_to_candidate_nats",
        }:
            raise RuntimeError(f"E5 path {path_name} has invalid {label} summary")
        if item["tokens"] != tokens:
            raise RuntimeError(f"E5 path {path_name} has invalid {label} count")

    greedy = result["greedy_64"]
    if run_greedy:
        if not isinstance(greedy, dict) or set(greedy) != {
            "candidate_sha256",
            "gold_sha256",
            "candidate_vs_gold",
            "candidate_vs_corpus",
        }:
            raise RuntimeError(f"E5 path {path_name} lacks frozen greedy metrics")
        for hash_name in ("candidate_sha256", "gold_sha256"):
            digest = greedy[hash_name]
            if (
                not isinstance(digest, str)
                or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)
            ):
                raise RuntimeError(f"E5 path {path_name} has an invalid greedy hash")
        _validate_sequence_comparison(
            greedy["candidate_vs_gold"], name=f"{path_name}.candidate_vs_gold"
        )
        _validate_sequence_comparison(
            greedy["candidate_vs_corpus"], name=f"{path_name}.candidate_vs_corpus"
        )
    elif greedy is not None:
        raise RuntimeError(f"E5 path {path_name} has out-of-plan greedy metrics")
    _require_finite_metric_tree(result, name=f"paths.{path_name}")


def _validate_standard_budget(
    budget: Any,
    *,
    path_name: str,
    token_indices: Sequence[int],
    layer_indices: Sequence[int],
    components: str,
    require_index_hash: bool,
) -> None:
    if not isinstance(budget, dict):
        raise RuntimeError(f"E5 path {path_name} lacks its oracle-state budget")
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
    if require_index_hash:
        expected_keys.add("selected_token_indices_sha256")
    if set(budget) != expected_keys:
        raise RuntimeError(f"E5 path {path_name} has an invalid budget schema")
    tokens = list(token_indices)
    layers = list(layer_indices)
    component_count = 2 if components == "both" else 1
    if budget["selected_token_indices"] != tokens:
        raise RuntimeError(f"E5 path {path_name} token mask differs from its plan")
    if budget["selected_layer_indices"] != layers:
        raise RuntimeError(f"E5 path {path_name} layer mask differs from its plan")
    if budget["components"] != components:
        raise RuntimeError(f"E5 path {path_name} component mask differs from its plan")
    total_elements = (
        2 * EXPECTED_LAYERS * EXPECTED_KV_HEADS * EXPECTED_HEAD_DIM * MAPPED_TOKENS
    )
    restored_elements = (
        len(tokens)
        * len(layers)
        * component_count
        * EXPECTED_KV_HEADS
        * EXPECTED_HEAD_DIM
    )
    exact_values = {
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
    for key, expected in exact_values.items():
        if budget[key] != expected:
            raise RuntimeError(f"E5 path {path_name} has an invalid budget field {key}")
    fractions = {
        "token_fraction": len(tokens) / MAPPED_TOKENS,
        "layer_fraction": len(layers) / EXPECTED_LAYERS,
        "restored_element_fraction": restored_elements / total_elements,
        "restored_byte_fraction": restored_elements / total_elements,
    }
    for key, expected in fractions.items():
        if not math.isclose(float(budget[key]), expected, abs_tol=1e-15):
            raise RuntimeError(f"E5 path {path_name} has an invalid budget fraction")
    if budget["accounting_scope"] != (
        "logical overwritten tensor payload; not recomputation cost or measured traffic"
    ):
        raise RuntimeError(f"E5 path {path_name} has an invalid accounting scope")
    if require_index_hash and budget[
        "selected_token_indices_sha256"
    ] != canonical_sha256(tokens):
        raise RuntimeError(f"E5 path {path_name} has an invalid token-mask hash")


def _validate_path_budget(
    result: dict[str, Any], spec: dict[str, Any], *, case_id: str
) -> None:
    path_name = str(spec["path"])
    budget = result["oracle_state_budget"]
    if path_name == "pf_chunk_e4":
        if budget is not None:
            raise RuntimeError("pf_chunk_e4 must not claim an oracle-state budget")
        return
    if path_name == "tx_raw_gold_boundary_kv":
        expected = {
            "scope": "boundary token outside mapped L-1 denominator",
            "selected_boundary_tokens": 1,
            "components": "both",
            "selected_layers": EXPECTED_LAYERS,
        }
        if budget != expected:
            raise RuntimeError(
                "boundary-cache control budget differs from the protocol"
            )
        return

    all_tokens = tuple(range(MAPPED_TOKENS))
    all_layers = tuple(range(EXPECTED_LAYERS))
    require_hash = False
    if path_name == "pf_split_gold":
        tokens, layers, components = all_tokens, all_layers, "both"
    elif path_name == "tx_raw":
        tokens, layers, components = (), all_layers, "both"
    elif spec["axis"] == "token":
        count = int(spec["token_count"])
        strategy = str(spec["strategy"])
        if strategy in {"front", "center", "tail"}:
            tokens = select_indices(MAPPED_TOKENS, count, strategy)
        elif strategy == "random":
            tokens = protocol_hash_random_indices(
                MAPPED_TOKENS,
                count,
                case_id=case_id,
                budget_label=str(spec["budget_label"]),
            )
        else:
            stored = (
                budget.get("selected_token_indices")
                if isinstance(budget, dict)
                else None
            )
            if (
                not isinstance(stored, list)
                or len(stored) != count
                or any(
                    not isinstance(value, int) or isinstance(value, bool)
                    for value in stored
                )
                or stored != sorted(set(stored))
                or any(not 0 <= value < MAPPED_TOKENS for value in stored)
            ):
                raise RuntimeError("top-error oracle mask is malformed")
            tokens = tuple(stored)
        layers, components, require_hash = all_layers, "both", True
    elif spec["axis"] == "layer":
        tokens = all_tokens
        layers = tuple(
            range(int(spec["layer_start"]), int(spec["layer_end_exclusive"]))
        )
        components, require_hash = "both", True
    elif spec["axis"] == "component":
        tokens, layers = all_tokens, all_layers
        components, require_hash = str(spec["components"]), True
    else:  # pragma: no cover - frozen grid assertion
        raise AssertionError(f"unknown E5 budget path {path_name}")
    _validate_standard_budget(
        budget,
        path_name=path_name,
        token_indices=tokens,
        layer_indices=layers,
        components=components,
        require_index_hash=require_hash,
    )


def validate_existing_case(
    payload: dict[str, Any],
    entry: dict[str, Any],
    *,
    run_fingerprint: str,
    shard_index: int,
) -> None:
    expected = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "case_id": entry["case_id"],
        "sample_id": entry["sample_id"],
        "global_index": entry["global_index"],
        "content_seed": entry["content_seed"],
        "regime": PRIMARY_REGIME,
        "n": N_TOKENS,
        "l": L_TOKENS,
        "b": B_TOKENS,
        "run_fingerprint": run_fingerprint,
        "protocol_sha256": PROTOCOL_SHA256,
        "shard": {"index": shard_index, "count": NUM_SHARDS},
        "oracle_address": True,
        "oracle_causal_intervention_not_a_deployable_repair": True,
        "run_greedy_64": entry["run_greedy_64"],
        "token_hashes": entry["token_hashes"],
        "full_gold_hybrid_equals_pf_split": True,
        "immutable_segments_unchanged_across_conditions": True,
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise RuntimeError(f"existing E5 case identity mismatch: {key}")
    reproduction = payload.get("e4_reproduction")
    if not isinstance(reproduction, dict) or reproduction != {
        "expected_case": entry.get("e4_case"),
        "pf_chunk_boolean_correctness_exact": True,
        "tx_raw_boolean_correctness_exact": True,
        "aggregate_accuracy_tolerance_implied_by_exact_arrays": 1e-6,
    }:
        raise RuntimeError("existing E5 case has invalid E4 reproduction evidence")
    specs = intervention_specs()
    paths = payload.get("paths", {})
    if not isinstance(paths, dict) or set(paths) != {item["path"] for item in specs}:
        raise RuntimeError("existing E5 case does not contain the frozen 27 paths")
    for spec in specs:
        path_name = str(spec["path"])
        result = paths[path_name]
        _validate_path_metrics(
            result, path_name=path_name, run_greedy=bool(entry["run_greedy_64"])
        )
        _validate_path_budget(result, spec, case_id=entry["case_id"])
    if "e4_case" in entry:
        expected_e4 = _load_expected_e4(entry)
        if (
            paths["pf_chunk_e4"]["continuation"]["candidate"]["corpus_top1_correct"]
            != expected_e4["continuation"]["pf"]["corpus_top1_correct"]
        ):
            raise RuntimeError("resumed PF-chunk correctness differs from frozen E4")
        if (
            paths["tx_raw"]["continuation"]["candidate"]["corpus_top1_correct"]
            != expected_e4["continuation"]["tx_b1"]["corpus_top1_correct"]
        ):
            raise RuntimeError("resumed TX-B1 correctness differs from frozen E4")
    assert_public_payload(payload)


def assert_public_payload(value: Any, *, key_path: tuple[str, ...] = ()) -> None:
    """Reject accidental text/token arrays from a case artifact."""

    if isinstance(value, dict):
        for key, child in value.items():
            lowered = str(key).lower()
            if lowered in {"token_ids", "prediction_token_ids", "gold_token_ids"}:
                raise RuntimeError(
                    f"forbidden token-ID field: {'.'.join(key_path + (str(key),))}"
                )
            if lowered in {"decoded_text", "corpus_text", "raw_text"}:
                raise RuntimeError(
                    f"forbidden text field: {'.'.join(key_path + (str(key),))}"
                )
            assert_public_payload(child, key_path=key_path + (str(key),))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            assert_public_payload(child, key_path=key_path + (str(index),))


def _load_expected_e4(entry: dict[str, Any]) -> dict[str, Any]:
    evidence = entry["e4_case"]
    path = PROJECT_ROOT / evidence["path"]
    if canonicalized_sha256_file(path) != evidence["sha256"]:
        raise RuntimeError(f"frozen E4 case changed: {entry['sample_id']}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("sample_id") != entry["sample_id"]:
        raise RuntimeError("frozen E4 expected-case sample mismatch")
    return payload


def finalize_if_complete(
    output_root: Path, manifest: dict[str, Any], *, require_complete: bool
) -> dict[str, Any] | None:
    cases: list[dict[str, Any]] = []
    evidence = []
    for entry in manifest["plan"]:
        shard_index = int(entry["global_index"]) % 2
        path = case_artifact_path(output_root, entry, shard_index=shard_index)
        if not path.is_file():
            if require_complete:
                raise RuntimeError(
                    f"missing E5 case for finalization: {entry['case_id']}"
                )
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        validate_existing_case(
            payload,
            entry,
            run_fingerprint=manifest["run_fingerprint"],
            shard_index=shard_index,
        )
        cases.append(payload)
        try:
            public_path = str(path.relative_to(PROJECT_ROOT))
        except ValueError:
            public_path = str(path.relative_to(output_root))
        evidence.append(
            {
                "case_id": entry["case_id"],
                "path": public_path,
                "sha256": canonicalized_sha256_file(path),
            }
        )

    def accuracy(path_name: str) -> float:
        values = [
            sum(
                case["paths"][path_name]["continuation"]["candidate"][
                    "corpus_top1_correct"
                ]
            )
            / B_TOKENS
            for case in cases
        ]
        return float(sum(values) / len(values))

    pf_chunk_accuracy = accuracy("pf_chunk_e4")
    pf_split_accuracy = accuracy("pf_split_gold")
    tx_accuracy = accuracy("tx_raw")
    split_difference = abs(pf_split_accuracy - pf_chunk_accuracy)
    if split_difference > 0.01 + 1e-15:
        raise RuntimeError("PF-split versus E4 PF-chunk exceeds one percentage point")
    completion = {
        "schema_version": COMPLETION_SCHEMA_VERSION,
        "status": "complete",
        "run_fingerprint": manifest["run_fingerprint"],
        "complete_cases": len(cases),
        "greedy_cases": sum(bool(case["run_greedy_64"]) for case in cases),
        "e4_reproduction_all_exact": all(
            case["e4_reproduction"]["pf_chunk_boolean_correctness_exact"]
            and case["e4_reproduction"]["tx_raw_boolean_correctness_exact"]
            for case in cases
        ),
        "full_gold_hybrid_all_equal_pf_split": all(
            case["full_gold_hybrid_equals_pf_split"] for case in cases
        ),
        "aggregate_accuracy": {
            "pf_chunk_e4": pf_chunk_accuracy,
            "pf_split_gold": pf_split_accuracy,
            "tx_raw": tx_accuracy,
            "absolute_pf_split_minus_pf_chunk": split_difference,
            "pf_split_schedule_gate_at_most_0.01": True,
        },
        "case_evidence": evidence,
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
        "completed_at": e4.utc_now(),
    }
    path = output_root / "completion.json"
    if not path.exists():
        e4.atomic_create_json(path, completion)
    else:
        existing = json.loads(path.read_text(encoding="utf-8"))
        existing_static = {
            key: value for key, value in existing.items() if key != "completed_at"
        }
        completion_static = {
            key: value for key, value in completion.items() if key != "completed_at"
        }
        if existing_static != completion_static:
            raise RuntimeError(
                "existing E5 completion differs from current case evidence"
            )
        return existing
    return completion


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--finalize-only", action="store_true")
    parser.add_argument(
        "--config", type=Path, default=Path("configs/models/smollm2-1.7b-base.yaml")
    )
    parser.add_argument(
        "--model-root", type=Path, default=Path("artifacts/models/smollm2-1.7b-base")
    )
    parser.add_argument(
        "--dataset-root", type=Path, default=Path("artifacts/datasets/wikitext")
    )
    parser.add_argument(
        "--sample-manifest",
        type=Path,
        default=Path("results/e4/wikitext2_replay_sample_manifest.json"),
    )
    parser.add_argument(
        "--dataset-log",
        type=Path,
        default=Path("results/environment/remote/e4_wikitext_dataset_manifest.json"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("results/raw/remote/e5/causal_patching_v1"),
    )
    parser.add_argument("--shard-index", type=int, choices=(0, 1))
    parser.add_argument("--num-shards", type=int, default=2)
    parser.add_argument("--physical-gpu-index", type=int, choices=(0, 1))
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    for field in (
        "config",
        "model_root",
        "dataset_root",
        "sample_manifest",
        "dataset_log",
        "output_root",
    ):
        setattr(args, field, resolve_project_path(getattr(args, field)))
    if args.prepare_only and args.finalize_only:
        raise ValueError("--prepare-only and --finalize-only are mutually exclusive")
    if args.num_shards != NUM_SHARDS:
        raise ValueError("reportable E5 requires exactly two shards")

    sample_manifest = e4.load_verified_sample_manifest(args.sample_manifest)
    e4.verify_dataset_log(args.dataset_log)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config["model_revision"] != MODEL_REVISION:
        raise RuntimeError("E5 model revision differs from frozen protocol")
    if (
        config["torch_dtype"] != "bfloat16"
        or config["attention_implementation"] != "eager"
    ):
        raise RuntimeError("E5 is frozen to BF16 eager attention")
    provenance = provenance_hashes(args.config)
    plan = primary_case_plan(sample_manifest, bind_e4_cases=True)
    fingerprint_payload = build_fingerprint_payload(plan, provenance)

    if args.prepare_only:
        manifest, path = ensure_prepared_manifest(args.output_root, fingerprint_payload)
        print(
            json.dumps(
                {
                    "action": "prepared",
                    "path": str(path),
                    "run_fingerprint": manifest["run_fingerprint"],
                    "planned_cases": len(plan),
                }
            )
        )
        return

    manifest, manifest_path = require_prepared_manifest(
        args.output_root, fingerprint_payload
    )
    if args.finalize_only:
        completion = finalize_if_complete(
            args.output_root, manifest, require_complete=True
        )
        print(
            json.dumps(
                {
                    "action": "finalized",
                    "complete_cases": completion["complete_cases"],
                    "completion": str(args.output_root / "completion.json"),
                }
            )
        )
        return

    if transformers.__version__ != EXPECTED_TRANSFORMERS_VERSION:
        raise RuntimeError(
            f"E5 requires transformers {EXPECTED_TRANSFORMERS_VERSION}, got {transformers.__version__}"
        )
    if args.shard_index is None or args.physical_gpu_index is None:
        raise ValueError(
            "GPU execution requires --shard-index and --physical-gpu-index"
        )
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.physical_gpu_index):
        raise RuntimeError("run E5 through GPU guard with the declared physical GPU")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("GPU guard must expose exactly one CUDA device")
    device = torch.device("cuda:0")
    e4.latest_guard_preflight(args.physical_gpu_index)

    model_path = args.model_root / MODEL_REVISION
    e4.verify_tokenizer_files(model_path, sample_manifest)
    e4.verify_model_files(
        model_path,
        PROJECT_ROOT / "results/environment/remote/model_manifest_smollm2_1.7b.json",
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    token_stream = e4.rebuild_token_stream(
        args.dataset_root, tokenizer, sample_manifest
    )
    e4.verify_all_manifest_token_hashes(token_stream, sample_manifest)

    torch.manual_seed(20260721 + args.shard_index)
    torch.cuda.set_device(device)
    torch.cuda.manual_seed_all(20260721 + args.shard_index)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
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
    if (
        rotary_family(model) != "llama"
        or int(model.config.max_position_embeddings) != 8192
    ):
        raise RuntimeError(
            "E5 expected default Llama RoPE within the 8192-position window"
        )
    head_dim = int(model.config.hidden_size) // int(model.config.num_attention_heads)
    architecture = (
        int(model.config.num_hidden_layers),
        int(model.config.num_key_value_heads),
        head_dim,
    )
    if architecture != (EXPECTED_LAYERS, EXPECTED_KV_HEADS, EXPECTED_HEAD_DIM):
        raise RuntimeError(f"E5 architecture mismatch: {architecture}")
    if str(model.config._attn_implementation) != "eager":
        raise RuntimeError("loaded model did not retain eager attention")
    logit_name, logit_kwargs = e1._last_logit_kwarg(model)  # pylint: disable=protected-access

    selected = shard_plan(
        plan, shard_index=args.shard_index, num_shards=args.num_shards
    )
    shard_path = (
        args.output_root / "shards" / f"shard-{args.shard_index:03d}-of-002.json"
    )
    state = {
        "schema_version": SHARD_SCHEMA_VERSION,
        "status": "running",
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
            "visible_gpu": torch.cuda.get_device_name(device),
            "physical_gpu_index": args.physical_gpu_index,
            "last_logit_forward_kwarg": logit_name,
            "manifest_sha256": canonicalized_sha256_file(manifest_path),
        },
        "started_at": e4.utc_now(),
    }
    prior_case_hashes: dict[str, str] = {}
    if shard_path.exists():
        previous_sha256 = canonicalized_sha256_file(shard_path)
        previous = json.loads(shard_path.read_text(encoding="utf-8"))
        expected_previous = {
            "schema_version": SHARD_SCHEMA_VERSION,
            "run_fingerprint": manifest["run_fingerprint"],
            "shard_index": args.shard_index,
            "num_shards": NUM_SHARDS,
            "planned_case_ids": [entry["case_id"] for entry in selected],
        }
        for key, value in expected_previous.items():
            if previous.get(key) != value:
                raise RuntimeError(f"E5 shard resume identity mismatch: {key}")
        if not args.resume:
            raise FileExistsError(f"shard progress already exists: {shard_path}")
        for field in ("completed_cases", "resume_skipped_cases"):
            records = previous.get(field, [])
            if not isinstance(records, list):
                raise RuntimeError(f"E5 shard resume field {field} is malformed")
            for record in records:
                if not isinstance(record, dict) or set(record) != {"case_id", "sha256"}:
                    raise RuntimeError(f"E5 shard resume field {field} is malformed")
                case_id = record["case_id"]
                digest = record["sha256"]
                if (
                    case_id in prior_case_hashes
                    and prior_case_hashes[case_id] != digest
                ):
                    raise RuntimeError("E5 shard records conflicting case hashes")
                prior_case_hashes[case_id] = digest
        state["resumed_from_shard_sha256"] = previous_sha256
        state["prior_recorded_case_hashes"] = prior_case_hashes
    e4.atomic_replace_json(shard_path, state)

    with torch.inference_mode():
        for entry in selected:
            case_path = case_artifact_path(
                args.output_root, entry, shard_index=args.shard_index
            )
            recorded_sha256 = prior_case_hashes.get(entry["case_id"])
            if recorded_sha256 is not None and not case_path.exists():
                raise RuntimeError(
                    f"recorded E5 case disappeared before resume: {entry['case_id']}"
                )
            if case_path.exists():
                if not args.resume:
                    raise FileExistsError(f"case already exists: {case_path}")
                before = canonicalized_sha256_file(case_path)
                existing = json.loads(case_path.read_text(encoding="utf-8"))
                validate_existing_case(
                    existing,
                    entry,
                    run_fingerprint=manifest["run_fingerprint"],
                    shard_index=args.shard_index,
                )
                if before != canonicalized_sha256_file(case_path):
                    raise RuntimeError(
                        "existing E5 case changed during resume validation"
                    )
                if recorded_sha256 is not None and before != recorded_sha256:
                    raise RuntimeError(
                        "existing E5 case hash differs from prior shard evidence"
                    )
                state["resume_skipped_cases"].append(
                    {"case_id": entry["case_id"], "sha256": before}
                )
                e4.atomic_replace_json(shard_path, state)
                continue
            try:
                expected_e4 = _load_expected_e4(entry)
                payload = run_one_case(
                    model,
                    sample_manifest,
                    token_stream,
                    entry,
                    expected_e4,
                    run_fingerprint=manifest["run_fingerprint"],
                    shard_index=args.shard_index,
                    logit_kwargs=logit_kwargs,
                )
                assert_public_payload(payload)
                e4.atomic_create_json(case_path, payload)
                state["completed_cases"].append(
                    {"case_id": entry["case_id"], "sha256": canonicalized_sha256_file(case_path)}
                )
                print(
                    json.dumps(
                        {
                            "action": "complete",
                            "case_id": entry["case_id"],
                            "shard": args.shard_index,
                        }
                    )
                )
            except (
                Exception
            ) as error:  # preserve remaining exact plan for resumable execution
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
                        "failure": str(failure_path.relative_to(PROJECT_ROOT)),
                    }
                )
                print(
                    json.dumps(
                        {
                            "action": "failure",
                            "case_id": entry["case_id"],
                            "error_type": type(error).__name__,
                        }
                    ),
                    file=sys.stderr,
                )
            finally:
                e4.atomic_replace_json(shard_path, state)

    state["status"] = "complete" if not state["failures"] else "complete_with_failures"
    state["completed_at"] = e4.utc_now()
    e4.atomic_replace_json(shard_path, state)
    finalize_if_complete(args.output_root, manifest, require_complete=False)
    if state["failures"]:
        raise RuntimeError(f"E5 shard completed with {len(state['failures'])} failures")


if __name__ == "__main__":
    main()
