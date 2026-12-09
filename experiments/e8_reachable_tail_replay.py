#!/usr/bin/env python3
"""Frozen E8 executable tail-recomputation audit.

E8 is append-only and was designed after E5/E6 outcomes.  It maps the first
``L-k`` copied-token KV cells, forwards the final ``k`` copied tokens in one
ordinary model call, and evaluates the returned reachable endpoint.  The
CPU-only ``--prepare-only`` path freezes the complete plan before any E8 model
forward; importing this module never instantiates or loads a model.
"""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import sys
import traceback
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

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
import e5_failure_anatomy as e5  # noqa: E402
from direct_kv.hf_qwen import (  # noqa: E402
    cache_sequence_length,
    clone_dynamic_cache,
    dynamic_cache_to_tensors,
)
from direct_kv.hf_rope import native_rotary_cos_sin, rotary_family  # noqa: E402
from e2_transplant_quality import sha256_file  # noqa: E402


SCHEMA_VERSION = "e8-reachable-tail-case-v1"
RUN_SCHEMA_VERSION = "e8-reachable-tail-run-v1"
SHARD_SCHEMA_VERSION = "e8-reachable-tail-shard-v1"
COMPLETION_SCHEMA_VERSION = "e8-reachable-tail-completion-v1"
PROTOCOL_SHA256 = "5fcafb5f22f0b94252e53e1c5664e9f4b10d4be06bba64524ae885a9641c54ed"
PROTOCOL_VERSION = "e8-reachable-tail-recompute-v1.0"

MODEL_ID = "HuggingFaceTB/SmolLM2-1.7B"
MODEL_REVISION = "effd688a12921b4cc83e3312b6feb579f70f9c71"
EXPECTED_TRANSFORMERS_VERSION = "5.14.1"
PRIMARY_REGIME = "primary_n2048_l512"
N_TOKENS = 2_048
L_TOKENS = 512
B_TOKENS = 64
SOURCE_START = 128
K_VALUES = (1, 27, 78, 155, 512)
PATH_IDS = tuple(f"tail_k{k:03d}" for k in K_VALUES)
CONTENT_SEEDS = (11, 23, 47)
NUM_SHARDS = 2
WARMUPS = 10
ORDER_SEED = 20_260_728
EXPECTED_LAYERS = 24
EXPECTED_KV_HEADS = 32
EXPECTED_HEAD_DIM = 64

E4_SAMPLE_MANIFEST = Path("results/e4/wikitext2_replay_sample_manifest.json")
E4_SAMPLE_MANIFEST_SHA256 = (
    "a5c268fe349d038f70821bef051cc1a2114e06f2f8bcf74250014917ecd220e8"
)
E4_RAW_ROOT = Path("results/raw/remote/e4/wikitext2_replay_v1")
DEFAULT_OUTPUT_ROOT = Path("results/raw/remote/e8/reachable_tail_v1")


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


def path_specs() -> list[dict[str, Any]]:
    """Return the frozen ordered reachable-recomputation grid."""

    result = [
        {
            "path_id": path_id,
            "k": k,
            "mapped_tokens": L_TOKENS - k,
            "recomputed_tokens": k,
            "recomputed_fraction": k / L_TOKENS,
            "endpoint": "tx_b1" if k == 1 else "pf" if k == L_TOKENS else None,
        }
        for path_id, k in zip(PATH_IDS, K_VALUES, strict=True)
    ]
    if [row["k"] for row in result] != list(K_VALUES):
        raise AssertionError("E8 path grid order drifted")
    return result


def _balanced_orders(count: int) -> list[list[str]]:
    """Outcome-independent, exactly balanced cyclic path orders."""

    if count <= 0:
        raise ValueError("order count must be positive")
    paths = list(PATH_IDS)
    offset = ORDER_SEED % len(paths)
    return [
        [paths[(offset + index + column) % len(paths)] for column in range(len(paths))]
        for index in range(count)
    ]


def _e4_primary_case_path(sample: Mapping[str, Any]) -> Path:
    shard = int(sample["global_index"]) % NUM_SHARDS
    case_id = f"{PRIMARY_REGIME}--{sample['sample_id']}"
    return (
        PROJECT_ROOT
        / E4_RAW_ROOT
        / f"shard_{shard:03d}_of_{NUM_SHARDS:03d}"
        / "cases"
        / f"{case_id}.json"
    )


def primary_case_plan(
    sample_manifest: Mapping[str, Any], *, bind_e4_cases: bool
) -> list[dict[str, Any]]:
    """Reuse the exact E4 primary cases and E5 greedy subset."""

    samples = sorted(
        sample_manifest.get("samples", []), key=lambda row: int(row["global_index"])
    )
    if len(samples) != 90:
        raise RuntimeError("E8 requires exactly 90 E4 samples")
    greedy = frozenset(e5.greedy_subset_ids(samples))
    orders = _balanced_orders(len(samples))
    plan: list[dict[str, Any]] = []
    for sample, order in zip(samples, orders, strict=True):
        record = sample.get("regimes", {}).get(PRIMARY_REGIME)
        if record is None:
            raise RuntimeError(
                f"sample {sample.get('sample_id')} lacks E4 primary regime"
            )
        if (int(record["n"]), int(record["l"]), int(record["b"])) != (
            N_TOKENS,
            L_TOKENS,
            B_TOKENS,
        ):
            raise RuntimeError("E8 case dimensions drifted from the frozen cell")
        entry: dict[str, Any] = {
            "case_id": f"e8--{sample['sample_id']}",
            "sample_id": str(sample["sample_id"]),
            "global_index": int(sample["global_index"]),
            "content_seed": int(sample["content_seed"]),
            "regime": PRIMARY_REGIME,
            "run_greedy_64": str(sample["sample_id"]) in greedy,
            "timing_order": order,
            "token_hashes": dict(record["token_hashes"]),
        }
        if bind_e4_cases:
            path = _e4_primary_case_path(sample)
            if not path.is_file():
                raise FileNotFoundError(f"missing frozen E4 primary case: {path}")
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("sample_id") != sample["sample_id"]:
                raise RuntimeError("E4 case/sample identity mismatch")
            entry["e4_case"] = {
                "path": str(path.relative_to(PROJECT_ROOT)),
                "sha256": canonicalized_sha256_file(path),
            }
        plan.append(entry)

    counts = Counter(int(row["content_seed"]) for row in plan)
    if counts != Counter({11: 30, 23: 30, 47: 30}):
        raise RuntimeError("E8 must preserve three balanced content-seed strata")
    if sum(bool(row["run_greedy_64"]) for row in plan) != 30:
        raise RuntimeError("E8 must preserve the frozen 30-case E5 greedy subset")
    positions = Counter(
        (position, path)
        for row in plan
        for position, path in enumerate(row["timing_order"])
    )
    expected = len(plan) // len(PATH_IDS)
    if any(
        positions[(position, path)] != expected
        for position in range(5)
        for path in PATH_IDS
    ):
        raise RuntimeError("E8 timing order is not exactly balanced")
    return plan


def shard_plan(
    plan: Sequence[Mapping[str, Any]], *, shard_index: int, num_shards: int
) -> list[dict[str, Any]]:
    if num_shards != NUM_SHARDS or not 0 <= shard_index < NUM_SHARDS:
        raise ValueError("reportable E8 requires exactly two valid shards")
    return [
        dict(row)
        for row in plan
        if int(row["global_index"]) % NUM_SHARDS == shard_index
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


def provenance_hashes(config_path: Path, dataset_log: Path) -> dict[str, str]:
    paths = {
        "e8_protocol": PROJECT_ROOT / "experiments/E8_PROTOCOL.md",
        "e8_runner": Path(__file__),
        "e8_analyzer": PROJECT_ROOT / "experiments/e8_analyze.py",
        "e1_runner": PROJECT_ROOT / "experiments/e1_oracle_benchmark.py",
        "e4_runner": PROJECT_ROOT / "experiments/e4_wikitext_replay.py",
        "e5_runner": PROJECT_ROOT / "experiments/e5_failure_anatomy.py",
        "cache_helper": PROJECT_ROOT / "src/direct_kv/hf_qwen.py",
        "rope_helper": PROJECT_ROOT / "src/direct_kv/hf_rope.py",
        "model_config": config_path,
        "dataset_log": dataset_log,
        "model_manifest": PROJECT_ROOT
        / "results/environment/remote/model_manifest_smollm2_1.7b.json",
        "e4_sample_manifest": PROJECT_ROOT / E4_SAMPLE_MANIFEST,
        "e4_run_manifest": PROJECT_ROOT / E4_RAW_ROOT / "manifest.json",
        "e5_protocol": PROJECT_ROOT / "experiments/E5_PROTOCOL.md",
        "e5_manifest": PROJECT_ROOT
        / "results/raw/remote/e5/causal_patching_v1/manifest.json",
        "e5_completion": PROJECT_ROOT
        / "results/raw/remote/e5/causal_patching_v1/completion.json",
        "e6_protocol": PROJECT_ROOT / "experiments/E6_PROTOCOL.md",
        "e6_manifest": PROJECT_ROOT
        / "results/raw/remote/e6/factorial_anatomy_v1/manifest.json",
        "e6_completion": PROJECT_ROOT
        / "results/raw/remote/e6/factorial_anatomy_v1/completion.json",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing E8 provenance: " + ", ".join(missing))
    observed = {name: canonicalized_sha256_file(path) for name, path in paths.items()}
    if observed["e8_protocol"] != PROTOCOL_SHA256:
        raise RuntimeError("E8 protocol changed after its hash was frozen")
    if observed["e4_sample_manifest"] != E4_SAMPLE_MANIFEST_SHA256:
        raise RuntimeError("frozen E4 sample manifest changed")
    return observed


def build_fingerprint_payload(
    plan: Sequence[Mapping[str, Any]], provenance: Mapping[str, str]
) -> dict[str, Any]:
    greedy = [row["sample_id"] for row in plan if row["run_greedy_64"]]
    return {
        "schema_version": RUN_SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "protocol_sha256": PROTOCOL_SHA256,
        "designed_after_e5_e6_outcomes": True,
        "no_e8_model_outcomes_before_prepare": True,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "dtype": "torch.bfloat16",
        "attention_implementation": "eager",
        "workload": {
            "regime": PRIMARY_REGIME,
            "n": N_TOKENS,
            "l": L_TOKENS,
            "b": B_TOKENS,
            "source_start": SOURCE_START,
        },
        "paths": path_specs(),
        "warmups_per_path_per_gpu": WARMUPS,
        "num_shards": NUM_SHARDS,
        "shard_assignment": "sample_global_index modulo 2",
        "plan": [dict(row) for row in plan],
        "greedy_subset": {
            "count": 30,
            "sample_ids": greedy,
            "canonical_sha256": canonical_sha256(greedy),
            "selection": (
                "identical to E5: ten lowest SHA256(e5-greedy-subset-v1|sample_id) "
                "per content seed"
            ),
        },
        "quality_horizon": B_TOKENS,
        "timing_includes_fixed_64_greedy": True,
        "input_prefill_timed_separately": True,
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
        "provenance_sha256": dict(provenance),
    }


def validate_prepared_manifest(
    manifest: Mapping[str, Any], fingerprint_payload: Mapping[str, Any]
) -> None:
    dynamic = {"run_fingerprint", "prepared_at", "status"}
    if set(manifest) != set(fingerprint_payload) | dynamic:
        raise RuntimeError("E8 prepared manifest fields differ")
    if {key: manifest[key] for key in fingerprint_payload} != dict(fingerprint_payload):
        raise RuntimeError("E8 prepared manifest payload differs")
    if manifest.get("run_fingerprint") != canonical_sha256(fingerprint_payload):
        raise RuntimeError("E8 prepared manifest fingerprint differs")
    if manifest.get("status") != "prepared_before_any_e8_model_forward":
        raise RuntimeError("E8 manifest lacks the pre-forward status")
    if not isinstance(manifest.get("prepared_at"), str) or not manifest["prepared_at"]:
        raise RuntimeError("E8 manifest lacks a preparation timestamp")


def ensure_prepared_manifest(
    output_root: Path, fingerprint_payload: Mapping[str, Any]
) -> tuple[dict[str, Any], Path]:
    path = output_root / "manifest.json"
    payload = {
        **dict(fingerprint_payload),
        "run_fingerprint": canonical_sha256(fingerprint_payload),
        "prepared_at": e4.utc_now(),
        "status": "prepared_before_any_e8_model_forward",
    }
    if not path.exists():
        e4.atomic_create_json(path, payload)
    existing = json.loads(path.read_text(encoding="utf-8"))
    validate_prepared_manifest(existing, fingerprint_payload)
    return existing, path


def require_prepared_manifest(
    output_root: Path, fingerprint_payload: Mapping[str, Any]
) -> tuple[dict[str, Any], Path]:
    path = output_root / "manifest.json"
    if not path.is_file():
        raise RuntimeError("run E8 --prepare-only before any model execution")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    validate_prepared_manifest(manifest, fingerprint_payload)
    return manifest, path


def _require_k(k: int, *, length: int) -> int:
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("tail recomputation budget k must be an integer")
    if isinstance(length, bool) or not isinstance(length, int) or length <= 0:
        raise ValueError("copied span length must be a positive integer")
    if not 1 <= k <= length:
        raise ValueError(f"tail recomputation budget must be in [1,{length}]")
    return k


def reachable_tail_output(
    *,
    model: Any,
    prefix_cache: Any,
    source_layers: Sequence[tuple[Tensor, Tensor]],
    source_start: int,
    n_value: int,
    span_ids: Tensor,
    k: int,
    logit_kwargs: Mapping[str, int],
    finish_phase: Callable[[str], None],
    map_source_segment: Callable[..., tuple[tuple[Tensor, Tensor], ...]] | None = None,
    clone_cache: Callable[[Any], Any] | None = None,
    append_cache: Callable[[Any, Sequence[tuple[Tensor, Tensor]]], Any] | None = None,
    cache_length: Callable[[Any], int] | None = None,
) -> Any:
    """Return an executable endpoint after mapping ``L-k`` and forwarding ``k``.

    Dependency injection keeps the execution contract CPU-unit-testable.  The
    reportable path uses the same native-RoPE mapper/cache helpers as E4 TX-B1.
    """

    if span_ids.ndim != 2 or int(span_ids.shape[0]) != 1:
        raise ValueError("E8 span_ids must have shape [1,L]")
    length = int(span_ids.shape[1])
    k = _require_k(k, length=length)
    if (
        isinstance(source_start, bool)
        or not isinstance(source_start, int)
        or source_start < 0
    ):
        raise ValueError("source_start must be a nonnegative integer")
    if isinstance(n_value, bool) or not isinstance(n_value, int) or n_value <= 0:
        raise ValueError("n_value must be a positive integer")
    if not source_layers:
        raise ValueError("source cache cannot be empty")
    source_length = int(source_layers[0][0].shape[-2])
    if source_start + (length - k) > source_length:
        raise IndexError("mapped source prefix falls outside the source cache")

    mapper = map_source_segment or e1._map_source_segment  # pylint: disable=protected-access
    cloner = clone_cache or clone_dynamic_cache
    appender = append_cache or e1._append_cache_in_place  # pylint: disable=protected-access
    length_fn = cache_length or cache_sequence_length
    mapped_length = length - k
    mapped = mapper(
        model=model,
        source_layers=source_layers,
        source_start=source_start,
        target_start=n_value,
        length=mapped_length,
        qwen2_rotary_cos_sin=native_rotary_cos_sin,
        remap_post_rope_keys=e4.remap_post_rope_keys,
        finish_phase=finish_phase,
    )
    cache = cloner(prefix_cache)
    finish_phase("prefix_cache_clone")
    cache = appender(cache, mapped)
    finish_phase("cache_concat")
    if int(length_fn(cache)) != n_value + mapped_length:
        raise AssertionError("E8 pre-forward cache length differs")
    output = model(
        input_ids=span_ids[:, mapped_length:],
        past_key_values=cache,
        use_cache=True,
        **dict(logit_kwargs),
    )
    finish_phase("tail_chunk_model_forward")
    if int(length_fn(output.past_key_values)) != n_value + length:
        raise AssertionError("E8 output cache length differs")
    return output


def workload_accounting(
    *, k: int, n_value: int, span_length: int, dimensions: Any
) -> dict[str, Any]:
    k = _require_k(k, length=span_length)
    if n_value <= 0:
        raise ValueError("n_value must be positive")
    mapped = span_length - k
    kv_token = int(dimensions.kv_bytes_per_token)
    phases = {
        "rope_coefficients": 0,
        "position_map_and_value_copy": 2 * mapped * kv_token,
        "prefix_cache_clone": 2 * n_value * kv_token,
        "cache_concat": 2 * (n_value + mapped) * kv_token,
        "tail_chunk_model_forward": (n_value + span_length) * kv_token,
    }
    transform_flops = (
        12
        * int(dimensions.layers)
        * int(dimensions.kv_heads)
        * int(dimensions.head_dim)
        * mapped
    )
    model_flops = e1.estimate_dense_forward_flops(
        dimensions,
        query_tokens=k,
        attended_tokens=n_value + span_length,
    )
    return {
        "k": k,
        "mapped_tokens": mapped,
        "model_forward_calls": 1,
        "estimated_dense_model_flops": int(model_flops),
        "estimated_rope_transform_flops": int(transform_flops),
        "kv_bytes_per_token": kv_token,
        "minimum_useful_kv_bytes_by_phase": phases,
        "minimum_useful_kv_bytes_end_to_end": int(sum(phases.values())),
        "model_parameter_bytes": int(dimensions.parameter_bytes),
        "flop_estimate_excludes": [
            "normalization",
            "activation",
            "RoPE coefficient generation",
            "masking",
            "softmax",
            "framework overhead",
        ],
    }


def make_timed_task_operation(
    *,
    k: int,
    model: Any,
    prefix_cache: Any,
    source_layers: Sequence[tuple[Tensor, Tensor]],
    source_start: int,
    n_value: int,
    span_ids: Tensor,
    logit_kwargs: Mapping[str, int],
) -> Callable[[Callable[[str], None]], Any]:
    """Return reachable replay plus exactly 64 greedy predictions."""

    def operation(finish_phase: Callable[[str], None]) -> Any:
        output = reachable_tail_output(
            model=model,
            prefix_cache=prefix_cache,
            source_layers=source_layers,
            source_start=source_start,
            n_value=n_value,
            span_ids=span_ids,
            k=k,
            logit_kwargs=logit_kwargs,
            finish_phase=finish_phase,
        )
        cache = output.past_key_values
        logits = output.logits[:, -1, :]
        generated = []
        for step in range(B_TOKENS):
            next_token = torch.argmax(logits, dim=-1)
            generated.append(next_token)
            if step + 1 == B_TOKENS:
                break
            output = model(
                input_ids=next_token.reshape(1, 1),
                past_key_values=cache,
                use_cache=True,
                **dict(logit_kwargs),
            )
            cache = output.past_key_values
            logits = output.logits[:, -1, :]
        finish_phase("greedy_continuation_64")
        return cache, torch.stack(generated, dim=1)

    return operation


def _validate_timed_result(expected_cache_length: int) -> Callable[[Any], None]:
    def validate(result: Any) -> None:
        cache, generated = result
        if cache_sequence_length(cache) != expected_cache_length:
            raise AssertionError("E8 timed result cache length differs")
        if tuple(generated.shape) != (1, B_TOKENS):
            raise AssertionError("E8 timed result must contain 64 predictions")

    return validate


def summarize_timing(
    sample: Mapping[str, Any], *, k: int, n_value: int, dimensions: Any
) -> dict[str, Any]:
    continuation_ms = float(sample["phase_cuda_ms"]["greedy_continuation_64"])
    replay_ms = float(sample["cuda_end_to_end_ms"]) - continuation_ms
    if replay_ms < 0:
        raise AssertionError("E8 replay timing is negative")
    return {
        "phase_cuda_ms": dict(sample["phase_cuda_ms"]),
        "replay_completion_cuda_ms": replay_ms,
        "task_completion_cuda_ms": float(sample["cuda_end_to_end_ms"]),
        "task_completion_host_wall_ms": float(sample["host_wall_ms"]),
        "host_minus_cuda_ms": float(sample["host_minus_cuda_ms"]),
        "greedy_continuation_64_cuda_ms": continuation_ms,
        "continuation_inter_token_latency_cuda_ms": continuation_ms / 63.0,
        "peak_incremental_allocated_bytes": int(
            sample["peak_incremental_allocated_bytes"]
        ),
        "peak_incremental_reserved_bytes": int(
            sample["peak_incremental_reserved_bytes"]
        ),
        "effective_expanded_tokens_per_second": float(
            (L_TOKENS + B_TOKENS) * 1000.0 / float(sample["cuda_end_to_end_ms"])
        ),
        "replay_workload_accounting": workload_accounting(
            k=k, n_value=n_value, span_length=L_TOKENS, dimensions=dimensions
        ),
    }


def _cache_exact(left: Any, right: Any) -> bool:
    left_layers = dynamic_cache_to_tensors(left)
    right_layers = dynamic_cache_to_tensors(right)
    return len(left_layers) == len(right_layers) and all(
        torch.equal(left_tensor, right_tensor)
        for left_pair, right_pair in zip(left_layers, right_layers, strict=True)
        for left_tensor, right_tensor in zip(left_pair, right_pair, strict=True)
    )


def _snapshot_layers(
    layers: Sequence[tuple[Tensor, Tensor]],
) -> tuple[tuple[Tensor, Tensor], ...]:
    return tuple((key.clone(), value.clone()) for key, value in layers)


def _layers_unchanged(
    actual: Sequence[tuple[Tensor, Tensor]],
    expected: Sequence[tuple[Tensor, Tensor]],
) -> bool:
    return all(
        torch.equal(left, right)
        for actual_pair, expected_pair in zip(actual, expected, strict=True)
        for left, right in zip(actual_pair, expected_pair, strict=True)
    )


def _evaluate_quality_path(
    *,
    model: Any,
    output: Any,
    pf_output: Any,
    gold_teacher_logits: Tensor,
    continuation_ids: Tensor,
    k: int,
    run_greedy: bool,
    gold_greedy: Sequence[int] | None,
    logit_kwargs: Mapping[str, int],
) -> dict[str, Any]:
    candidate_logits = e5._teacher_logits(  # pylint: disable=protected-access
        model, output, continuation_ids
    )
    result: dict[str, Any] = {
        "boundary_logits_vs_pf": e5._safe_logits_metrics(  # pylint: disable=protected-access
            output.logits[:, -1, :], pf_output.logits[:, -1, :]
        ),
        "boundary_cache_vs_pf": e5._boundary_cache_metrics(  # pylint: disable=protected-access
            output.past_key_values,
            pf_output.past_key_values,
            N_TOKENS + L_TOKENS - 1,
        ),
        "continuation": e5._continuation_metrics(  # pylint: disable=protected-access
            gold_teacher_logits, candidate_logits, continuation_ids
        ),
        "greedy_64": None,
        "execution_budget": {
            "k": k,
            "mapped_tokens": L_TOKENS - k,
            "recomputed_tokens": k,
            "recomputed_fraction": k / L_TOKENS,
            "accounting_scope": (
                "copied tokens forwarded by the frozen model; not oracle state cells"
            ),
        },
    }
    if run_greedy:
        if gold_greedy is None:
            raise AssertionError("E8 greedy subset lacks PF greedy reference")
        result["greedy_64"] = e5._greedy_metrics(  # pylint: disable=protected-access
            model,
            output,
            gold_greedy,
            continuation_ids,
            logit_kwargs=dict(logit_kwargs),
        )
    del candidate_logits
    return result


def _load_expected_e4(entry: Mapping[str, Any]) -> dict[str, Any]:
    evidence = entry.get("e4_case")
    if not isinstance(evidence, Mapping):
        raise RuntimeError("E8 entry lacks a bound E4 case")
    path = PROJECT_ROOT / str(evidence["path"])
    if canonicalized_sha256_file(path) != evidence["sha256"]:
        raise RuntimeError("frozen E4 case hash changed")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("sample_id") != entry["sample_id"]:
        raise RuntimeError("frozen E4 sample identity changed")
    return payload


def _e4_tx_endpoint_exact(
    result: Mapping[str, Any], expected_e4: Mapping[str, Any], *, run_greedy: bool
) -> bool:
    continuation = result["continuation"]
    expected = expected_e4["continuation"]
    checks = [
        continuation["candidate"]
        == {
            key: expected["tx_b1"][key]
            for key in ("corpus_top1_correct", "corpus_nll_nats")
        },
        continuation["gold"]
        == {
            key: expected["pf"][key]
            for key in ("corpus_top1_correct", "corpus_nll_nats")
        },
        continuation["gold_vs_candidate"]
        == {
            key: expected["pf_vs_tx_b1"][key]
            for key in (
                "kl_pf_to_tx_nats",
                "js_nats",
                "total_variation",
                "top1_agreement",
            )
        },
    ]
    if run_greedy:
        greedy = result["greedy_64"]
        checks.extend(
            [
                greedy["candidate_sha256"] == expected["tx_b1"]["greedy_sha256"],
                greedy["gold_sha256"] == expected["pf"]["greedy_sha256"],
                greedy["candidate_vs_corpus"] == expected["tx_b1"]["greedy_vs_corpus"],
                greedy["candidate_vs_gold"]
                == {
                    "exact_match": expected["pf_vs_tx_b1"]["greedy_exact_match"],
                    "token_agreement": expected["pf_vs_tx_b1"][
                        "greedy_token_agreement"
                    ],
                    "token_agreement_rate": expected["pf_vs_tx_b1"][
                        "greedy_token_agreement_rate"
                    ],
                    "first_mismatch": expected["pf_vs_tx_b1"]["greedy_first_mismatch"],
                },
            ]
        )
    return all(checks)


def run_one_case(
    model: Any,
    sample_manifest: Mapping[str, Any],
    token_stream: Sequence[int],
    entry: Mapping[str, Any],
    *,
    run_fingerprint: str,
    shard_index: int,
    device: torch.device,
    dimensions: Any,
    logit_kwargs: Mapping[str, int],
) -> dict[str, Any]:
    sample = e4.find_sample(dict(sample_manifest), str(entry["sample_id"]))
    rebuilt = e4.reconstruct_regime_tokens(token_stream, sample, PRIMARY_REGIME)
    prefix_ids = torch.tensor(
        [rebuilt["target_prefix"]], device=device, dtype=torch.long
    )
    span_ids = torch.tensor([rebuilt["A"]], device=device, dtype=torch.long)
    continuation_ids = torch.tensor([rebuilt["B"]], device=device, dtype=torch.long)

    prefix_timed = e1._measure_prefix_prefill(  # pylint: disable=protected-access
        model=model,
        prefix_ids=prefix_ids,
        device=device,
        cache_length=cache_sequence_length,
        logit_kwargs=dict(logit_kwargs),
    )
    prefix_cache = prefix_timed.result
    prefix_timed.result = None
    if prefix_cache is None or cache_sequence_length(prefix_cache) != N_TOKENS:
        raise RuntimeError("E8 target-prefix prefill failed")
    source_layers = e1._extract_prefix_layers(prefix_cache)  # pylint: disable=protected-access
    source_snapshot = _snapshot_layers(source_layers)

    timing: dict[str, Any] = {"input_prefill": prefix_timed.sample}
    for path_id in entry["timing_order"]:
        k = K_VALUES[PATH_IDS.index(path_id)]
        operation = make_timed_task_operation(
            k=k,
            model=model,
            prefix_cache=prefix_cache,
            source_layers=source_layers,
            source_start=SOURCE_START,
            n_value=N_TOKENS,
            span_ids=span_ids,
            logit_kwargs=logit_kwargs,
        )
        timed = e1._timed_cuda_run(  # pylint: disable=protected-access
            operation,
            device=device,
            validator=_validate_timed_result(N_TOKENS + L_TOKENS + B_TOKENS - 1),
            retain_result=False,
        )
        timing[path_id] = summarize_timing(
            timed.sample, k=k, n_value=N_TOKENS, dimensions=dimensions
        )
        del timed

    pf_reference = e4._replay_output(  # pylint: disable=protected-access
        "pf",
        model=model,
        prefix_cache=prefix_cache,
        source_layers=source_layers,
        source_start=SOURCE_START,
        n_value=N_TOKENS,
        span_ids=span_ids,
        logit_kwargs=dict(logit_kwargs),
        finish_phase=lambda _name: None,
    )
    gold_teacher_logits = e5._teacher_logits(  # pylint: disable=protected-access
        model, pf_reference, continuation_ids
    )
    gold_greedy = (
        e4.greedy_continuation_64(model, pf_reference, logit_kwargs=dict(logit_kwargs))
        if entry["run_greedy_64"]
        else None
    )
    paths: dict[str, Any] = {}
    pf_endpoint_exact = False
    for path_id, k in zip(PATH_IDS, K_VALUES, strict=True):
        output = reachable_tail_output(
            model=model,
            prefix_cache=prefix_cache,
            source_layers=source_layers,
            source_start=SOURCE_START,
            n_value=N_TOKENS,
            span_ids=span_ids,
            k=k,
            logit_kwargs=logit_kwargs,
            finish_phase=lambda _name: None,
        )
        if k == L_TOKENS:
            pf_endpoint_exact = torch.equal(
                output.logits, pf_reference.logits
            ) and _cache_exact(output.past_key_values, pf_reference.past_key_values)
            if not pf_endpoint_exact:
                raise RuntimeError("E8 k=512 failed exact PF endpoint reproduction")
        paths[path_id] = _evaluate_quality_path(
            model=model,
            output=output,
            pf_output=pf_reference,
            gold_teacher_logits=gold_teacher_logits,
            continuation_ids=continuation_ids,
            k=k,
            run_greedy=bool(entry["run_greedy_64"]),
            gold_greedy=gold_greedy,
            logit_kwargs=logit_kwargs,
        )
        del output

    expected_e4 = _load_expected_e4(entry)
    tx_endpoint_exact = _e4_tx_endpoint_exact(
        paths[PATH_IDS[0]], expected_e4, run_greedy=bool(entry["run_greedy_64"])
    )
    if not tx_endpoint_exact:
        raise RuntimeError("E8 k=1 failed exact frozen E4 TX-B1 reproduction")
    if not _layers_unchanged(source_layers, source_snapshot):
        raise RuntimeError("E8 mutated immutable recipient-prefix/source state")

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
        "source_start": SOURCE_START,
        "run_fingerprint": run_fingerprint,
        "protocol_sha256": PROTOCOL_SHA256,
        "shard": {"index": shard_index, "count": NUM_SHARDS},
        "oracle_address": True,
        "reachable_tail_recomputation": True,
        "designed_after_e5_e6_outcomes": True,
        "run_greedy_64": bool(entry["run_greedy_64"]),
        "timing_order": list(entry["timing_order"]),
        "path_order": list(PATH_IDS),
        "token_hashes": entry["token_hashes"],
        "e4_case": entry["e4_case"],
        "endpoint_gates": {
            "k1_exact_frozen_e4_tx_b1": tx_endpoint_exact,
            "k512_logits_and_cache_exact_pf": pf_endpoint_exact,
        },
        "immutable_prefix_source_state_unchanged": True,
        "paths": paths,
        "timing": timing,
        "timing_scope": {
            "input_prefill_separate_and_not_credited_to_replay": True,
            "task_completion_includes_replay_and_fixed_64_greedy_tokens": True,
            "quality_recomputation_excluded_from_timing": True,
            "fixed_horizon_ignores_eos": True,
            "byte_counts_are_analytical_minimum_not_measured_hbm": True,
        },
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
        "completed_at": e4.utc_now(),
    }
    assert_public_payload(payload)
    del (
        pf_reference,
        gold_teacher_logits,
        gold_greedy,
        source_snapshot,
        source_layers,
        prefix_cache,
        prefix_ids,
        span_ids,
        continuation_ids,
    )
    gc.collect()
    torch.cuda.empty_cache()
    return payload


def _require_bool_vector(value: Any, *, label: str) -> None:
    if (
        not isinstance(value, list)
        or len(value) != B_TOKENS
        or any(type(x) is not bool for x in value)
    ):
        raise RuntimeError(f"{label} must contain exactly 64 Booleans")


def _require_finite_tree(value: Any, *, label: str) -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            _require_finite_tree(child, label=f"{label}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _require_finite_tree(child, label=f"{label}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise RuntimeError(f"{label} contains a non-finite value")
    elif value is not None and not isinstance(value, (str, int, float, bool)):
        raise RuntimeError(f"{label} contains a non-JSON value")


def validate_timing_record(value: Any, *, path_id: str, k: int) -> None:
    expected_fields = {
        "phase_cuda_ms",
        "replay_completion_cuda_ms",
        "task_completion_cuda_ms",
        "task_completion_host_wall_ms",
        "host_minus_cuda_ms",
        "greedy_continuation_64_cuda_ms",
        "continuation_inter_token_latency_cuda_ms",
        "peak_incremental_allocated_bytes",
        "peak_incremental_reserved_bytes",
        "effective_expanded_tokens_per_second",
        "replay_workload_accounting",
    }
    if not isinstance(value, Mapping) or set(value) != expected_fields:
        raise RuntimeError(f"E8 timing schema differs for {path_id}")
    phases = value["phase_cuda_ms"]
    expected_phases = {
        "rope_coefficients",
        "position_map_and_value_copy",
        "prefix_cache_clone",
        "cache_concat",
        "tail_chunk_model_forward",
        "greedy_continuation_64",
    }
    if not isinstance(phases, Mapping) or set(phases) != expected_phases:
        raise RuntimeError(f"E8 phase timing schema differs for {path_id}")
    for phase, duration in phases.items():
        if (
            isinstance(duration, bool)
            or not isinstance(duration, (int, float))
            or not math.isfinite(float(duration))
            or float(duration) < 0
        ):
            raise RuntimeError(f"E8 phase {phase} is invalid for {path_id}")
    for field in (
        "replay_completion_cuda_ms",
        "task_completion_cuda_ms",
        "task_completion_host_wall_ms",
        "greedy_continuation_64_cuda_ms",
        "continuation_inter_token_latency_cuda_ms",
        "effective_expanded_tokens_per_second",
    ):
        number = value[field]
        if (
            isinstance(number, bool)
            or not isinstance(number, (int, float))
            or not math.isfinite(float(number))
            or float(number) < 0
        ):
            raise RuntimeError(f"E8 timing field {field} is invalid for {path_id}")
    host_minus_cuda = value["host_minus_cuda_ms"]
    if (
        isinstance(host_minus_cuda, bool)
        or not isinstance(host_minus_cuda, (int, float))
        or not math.isfinite(float(host_minus_cuda))
    ):
        raise RuntimeError(f"E8 host/CUDA timing delta is invalid for {path_id}")
    for field in (
        "peak_incremental_allocated_bytes",
        "peak_incremental_reserved_bytes",
    ):
        number = value[field]
        if isinstance(number, bool) or not isinstance(number, int) or number < 0:
            raise RuntimeError(f"E8 memory field {field} is invalid for {path_id}")
    accounting = value["replay_workload_accounting"]
    if (
        not isinstance(accounting, Mapping)
        or accounting.get("k") != k
        or accounting.get("mapped_tokens") != L_TOKENS - k
        or accounting.get("model_forward_calls") != 1
        or set(accounting.get("minimum_useful_kv_bytes_by_phase", {}))
        != expected_phases - {"greedy_continuation_64"}
    ):
        raise RuntimeError(f"E8 work accounting differs for {path_id}")


def assert_public_payload(value: Any, *, key_path: tuple[str, ...] = ()) -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            lowered = str(key).lower()
            if lowered in {
                "token_ids",
                "prediction_ids",
                "prediction_token_ids",
                "gold_token_ids",
                "decoded_text",
                "corpus_text",
                "raw_text",
            }:
                raise RuntimeError(
                    f"forbidden E8 field: {'.'.join(key_path + (str(key),))}"
                )
            assert_public_payload(child, key_path=key_path + (str(key),))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            assert_public_payload(child, key_path=key_path + (str(index),))


def validate_existing_case(
    payload: Mapping[str, Any],
    entry: Mapping[str, Any],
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
        "source_start": SOURCE_START,
        "run_fingerprint": run_fingerprint,
        "protocol_sha256": PROTOCOL_SHA256,
        "shard": {"index": shard_index, "count": NUM_SHARDS},
        "oracle_address": True,
        "reachable_tail_recomputation": True,
        "designed_after_e5_e6_outcomes": True,
        "run_greedy_64": entry["run_greedy_64"],
        "timing_order": entry["timing_order"],
        "path_order": list(PATH_IDS),
        "token_hashes": entry["token_hashes"],
        "e4_case": entry.get("e4_case"),
        "endpoint_gates": {
            "k1_exact_frozen_e4_tx_b1": True,
            "k512_logits_and_cache_exact_pf": True,
        },
        "immutable_prefix_source_state_unchanged": True,
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise RuntimeError(f"existing E8 case identity differs: {key}")
    paths = payload.get("paths")
    if not isinstance(paths, Mapping) or list(paths) != list(PATH_IDS):
        raise RuntimeError("existing E8 case path grid differs")
    for path_id, k in zip(PATH_IDS, K_VALUES, strict=True):
        result = paths[path_id]
        if result.get("execution_budget") != {
            "k": k,
            "mapped_tokens": L_TOKENS - k,
            "recomputed_tokens": k,
            "recomputed_fraction": k / L_TOKENS,
            "accounting_scope": "copied tokens forwarded by the frozen model; not oracle state cells",
        }:
            raise RuntimeError(f"existing E8 budget differs for {path_id}")
        continuation = result.get("continuation", {})
        for label in ("gold", "candidate"):
            _require_bool_vector(
                continuation.get(label, {}).get("corpus_top1_correct"),
                label=f"{path_id}.{label}.correct",
            )
        _require_bool_vector(
            continuation.get("gold_vs_candidate", {}).get("top1_agreement"),
            label=f"{path_id}.top1_agreement",
        )
        greedy = result.get("greedy_64")
        if bool(entry["run_greedy_64"]):
            if not isinstance(greedy, Mapping):
                raise RuntimeError(f"existing E8 greedy result missing for {path_id}")
            _require_bool_vector(
                greedy.get("candidate_vs_gold", {}).get("token_agreement"),
                label=f"{path_id}.greedy_agreement",
            )
        elif greedy is not None:
            raise RuntimeError(f"unexpected greedy result for {path_id}")
    timing = payload.get("timing")
    if not isinstance(timing, Mapping) or set(timing) != {"input_prefill", *PATH_IDS}:
        raise RuntimeError("existing E8 timing grid differs")
    for path_id, k in zip(PATH_IDS, K_VALUES, strict=True):
        validate_timing_record(timing[path_id], path_id=path_id, k=k)
    _require_finite_tree(payload, label="case")
    assert_public_payload(payload)


def finalize_if_complete(
    output_root: Path, manifest: Mapping[str, Any], *, require_complete: bool
) -> dict[str, Any] | None:
    evidence = []
    greedy_count = 0
    for entry in manifest["plan"]:
        shard_index = int(entry["global_index"]) % NUM_SHARDS
        path = case_artifact_path(output_root, entry, shard_index=shard_index)
        if not path.is_file():
            if require_complete:
                raise RuntimeError(f"missing E8 case {entry['case_id']}")
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        validate_existing_case(
            payload,
            entry,
            run_fingerprint=str(manifest["run_fingerprint"]),
            shard_index=shard_index,
        )
        greedy_count += int(bool(payload["run_greedy_64"]))
        evidence.append(
            {
                "case_id": entry["case_id"],
                "path": str(path.relative_to(PROJECT_ROOT)),
                "sha256": canonicalized_sha256_file(path),
            }
        )
    completion = {
        "schema_version": COMPLETION_SCHEMA_VERSION,
        "status": "complete",
        "run_fingerprint": manifest["run_fingerprint"],
        "complete_cases": len(evidence),
        "greedy_cases": greedy_count,
        "all_k1_exact_frozen_e4_tx_b1": True,
        "all_k512_logits_and_cache_exact_pf": True,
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
        left = {key: value for key, value in existing.items() if key != "completed_at"}
        right = {
            key: value for key, value in completion.items() if key != "completed_at"
        }
        if left != right:
            raise RuntimeError("existing E8 completion differs from case evidence")
        return existing
    return completion


def warmup(
    *,
    model: Any,
    rebuilt: Mapping[str, Sequence[int]],
    device: torch.device,
    logit_kwargs: Mapping[str, int],
) -> None:
    prefix_ids = torch.tensor(
        [rebuilt["target_prefix"]], device=device, dtype=torch.long
    )
    span_ids = torch.tensor([rebuilt["A"]], device=device, dtype=torch.long)
    prefix_cache = model(
        input_ids=prefix_ids, use_cache=True, **dict(logit_kwargs)
    ).past_key_values
    source_layers = e1._extract_prefix_layers(prefix_cache)  # pylint: disable=protected-access
    for _ in range(WARMUPS):
        for k in K_VALUES:
            result = make_timed_task_operation(
                k=k,
                model=model,
                prefix_cache=prefix_cache,
                source_layers=source_layers,
                source_start=SOURCE_START,
                n_value=N_TOKENS,
                span_ids=span_ids,
                logit_kwargs=logit_kwargs,
            )(lambda _name: None)
            del result
            torch.cuda.synchronize(device)
    del prefix_cache, source_layers, prefix_ids, span_ids
    gc.collect()
    torch.cuda.empty_cache()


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
    parser.add_argument("--sample-manifest", type=Path, default=E4_SAMPLE_MANIFEST)
    parser.add_argument(
        "--dataset-log",
        type=Path,
        default=Path("results/environment/remote/e4_wikitext_dataset_manifest.json"),
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--shard-index", type=int, choices=(0, 1))
    parser.add_argument("--num-shards", type=int, default=NUM_SHARDS)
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
        raise ValueError("reportable E8 requires exactly two shards")

    sample_manifest = e4.load_verified_sample_manifest(args.sample_manifest)
    e4.verify_dataset_log(args.dataset_log)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config["model_revision"] != MODEL_REVISION:
        raise RuntimeError("E8 model revision differs")
    if (
        config["torch_dtype"] != "bfloat16"
        or config["attention_implementation"] != "eager"
    ):
        raise RuntimeError("E8 is frozen to BF16 eager attention")
    plan = primary_case_plan(sample_manifest, bind_e4_cases=True)
    provenance = provenance_hashes(args.config, args.dataset_log)
    fingerprint_payload = build_fingerprint_payload(plan, provenance)

    if args.prepare_only:
        manifest, path = ensure_prepared_manifest(args.output_root, fingerprint_payload)
        print(
            json.dumps(
                {
                    "action": "prepared",
                    "path": str(path),
                    "planned_cases": len(plan),
                    "run_fingerprint": manifest["run_fingerprint"],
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
                {"action": "finalized", "complete_cases": completion["complete_cases"]}
            )
        )
        return

    if transformers.__version__ != EXPECTED_TRANSFORMERS_VERSION:
        raise RuntimeError(
            f"E8 requires transformers {EXPECTED_TRANSFORMERS_VERSION}, got {transformers.__version__}"
        )
    if args.shard_index is None or args.physical_gpu_index is None:
        raise ValueError("E8 GPU execution requires shard and physical GPU indices")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.physical_gpu_index):
        raise RuntimeError("run E8 through GPU guard with the declared physical GPU")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("GPU guard must expose exactly one CUDA device")
    device = torch.device("cuda:0")
    guard = e4.latest_guard_preflight(args.physical_gpu_index)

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

    torch.manual_seed(ORDER_SEED + args.shard_index)
    torch.cuda.set_device(device)
    torch.cuda.manual_seed_all(ORDER_SEED + args.shard_index)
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
        raise RuntimeError("E8 expected native Llama RoPE within 8192 positions")
    architecture = (
        int(model.config.num_hidden_layers),
        int(model.config.num_key_value_heads),
        int(model.config.hidden_size) // int(model.config.num_attention_heads),
    )
    if architecture != (EXPECTED_LAYERS, EXPECTED_KV_HEADS, EXPECTED_HEAD_DIM):
        raise RuntimeError(f"E8 architecture differs: {architecture}")
    if str(model.config._attn_implementation) != "eager":
        raise RuntimeError("E8 loaded model did not retain eager attention")
    dimensions = e1._model_dimensions(model)  # pylint: disable=protected-access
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
        "planned_case_ids": [row["case_id"] for row in selected],
        "completed_cases": [],
        "resume_skipped_cases": [],
        "failures": [],
        "runtime": {
            "host": platform.node(),
            "python": sys.version.replace("\n", " "),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda_runtime": torch.version.cuda,
            "visible_gpu": torch.cuda.get_device_name(device),
            "physical_gpu_index": args.physical_gpu_index,
            "last_logit_forward_kwarg": logit_name,
            "manifest_sha256": canonicalized_sha256_file(manifest_path),
            "guard_preflight": guard,
        },
        "started_at": e4.utc_now(),
    }
    if shard_path.exists() and not args.resume:
        raise FileExistsError(f"E8 shard already exists: {shard_path}")
    if shard_path.exists():
        prior = json.loads(shard_path.read_text(encoding="utf-8"))
        if prior.get("run_fingerprint") != manifest["run_fingerprint"]:
            raise RuntimeError("E8 shard resume fingerprint differs")
        state["resumed_from_sha256"] = canonicalized_sha256_file(shard_path)
    e4.atomic_replace_json(shard_path, state)

    pending = []
    for entry in selected:
        path = case_artifact_path(args.output_root, entry, shard_index=args.shard_index)
        if path.exists():
            if not args.resume:
                raise FileExistsError(f"E8 case exists: {path}")
            payload = json.loads(path.read_text(encoding="utf-8"))
            validate_existing_case(
                payload,
                entry,
                run_fingerprint=manifest["run_fingerprint"],
                shard_index=args.shard_index,
            )
            state["resume_skipped_cases"].append(
                {"case_id": entry["case_id"], "sha256": canonicalized_sha256_file(path)}
            )
        else:
            pending.append(entry)

    failures = []
    with torch.inference_mode():
        if pending:
            rebuilt = e4.reconstruct_regime_tokens(
                token_stream, sample_manifest["warmup"], PRIMARY_REGIME
            )
            warmup(
                model=model, rebuilt=rebuilt, device=device, logit_kwargs=logit_kwargs
            )
            state["warmup"] = {
                "sample_id": sample_manifest["warmup"]["sample_id"],
                "paths": list(PATH_IDS),
                "invocations_per_path": WARMUPS,
                "complete": True,
            }
            e4.atomic_replace_json(shard_path, state)
        for entry in pending:
            path = case_artifact_path(
                args.output_root, entry, shard_index=args.shard_index
            )
            try:
                payload = run_one_case(
                    model,
                    sample_manifest,
                    token_stream,
                    entry,
                    run_fingerprint=manifest["run_fingerprint"],
                    shard_index=args.shard_index,
                    device=device,
                    dimensions=dimensions,
                    logit_kwargs=logit_kwargs,
                )
                e4.atomic_create_json(path, payload)
                state["completed_cases"].append(
                    {"case_id": entry["case_id"], "sha256": canonicalized_sha256_file(path)}
                )
                e4.atomic_replace_json(shard_path, state)
                print(json.dumps({"action": "complete", "case_id": entry["case_id"]}))
            except Exception as exc:  # pragma: no cover - guarded remote execution
                failure = {
                    "case_id": entry["case_id"],
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                }
                failures.append(failure)
                state["failures"].append(failure)
                e4.atomic_replace_json(shard_path, state)
                break

    state["status"] = "failed" if failures else "complete"
    state["completed_at"] = e4.utc_now()
    e4.atomic_replace_json(shard_path, state)
    if failures:
        raise RuntimeError(f"E8 shard failed: {failures[0]['message']}")
    finalize_if_complete(args.output_root, manifest, require_complete=False)
    print(json.dumps({"action": "shard_complete", "shard": args.shard_index}))


if __name__ == "__main__":
    main()
