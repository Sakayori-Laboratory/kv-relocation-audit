#!/usr/bin/env python3
"""Validate and analyze the formal SDPA robustness JSONL evidence."""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
sys.path.insert(0, str(EXPERIMENT_DIR))

import e4_analyze as e4_analysis  # noqa: E402
import run_sdpa_robustness as formal  # noqa: E402


ANALYSIS_SCHEMA_VERSION = "sdpa-formal-analysis-v1"
ANALYSIS_RECEIPT_SCHEMA_VERSION = "sdpa-formal-analysis-receipt-v1"
BOOTSTRAP_RESAMPLES = formal.BOOTSTRAP_RESAMPLES
BOOTSTRAP_SEED = formal.BOOTSTRAP_SEED
TASK_LOSS_LIMIT = 0.01
IMMEDIATE_TOP1_GATE = 0.99
GREEDY_EM64_GATE = 0.95


def frozen_source_args(formal_freeze_path: Path) -> argparse.Namespace:
    return argparse.Namespace(
        sample_manifest=formal.PROJECT_ROOT
        / "results/e4/wikitext2_replay_sample_manifest.json",
        dataset_log=formal.PROJECT_ROOT
        / "results/environment/remote/e4_wikitext_dataset_manifest.json",
        model_manifest=formal.PROJECT_ROOT
        / "results/environment/remote/model_manifest_smollm2_1.7b.json",
        eligibility_receipt=formal.PROJECT_ROOT
        / "runs/a10/eligibility_receipt.json",
        formal_freeze=formal_freeze_path,
    )


def require_number(
    value: Any,
    *,
    name: str,
    positive: bool = False,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError(f"{name} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise RuntimeError(f"{name} must be finite")
    if positive and number <= 0.0:
        raise RuntimeError(f"{name} must be positive")
    if minimum is not None and number < minimum:
        raise RuntimeError(f"{name} is below {minimum}")
    if maximum is not None and number > maximum:
        raise RuntimeError(f"{name} is above {maximum}")
    return number


def boolean_vector(value: Any, *, name: str, length: int = 64) -> list[bool]:
    if (
        not isinstance(value, list)
        or len(value) != length
        or any(not isinstance(item, bool) for item in value)
    ):
        raise RuntimeError(f"{name} must contain exactly {length} booleans")
    return list(value)


def numeric_vector(
    value: Any,
    *,
    name: str,
    length: int = 64,
    minimum: float | None = None,
    maximum: float | None = None,
) -> list[float]:
    if not isinstance(value, list) or len(value) != length:
        raise RuntimeError(f"{name} must contain exactly {length} numbers")
    return [
        require_number(
            item,
            name=f"{name}[{index}]",
            minimum=minimum,
            maximum=maximum,
        )
        for index, item in enumerate(value)
    ]


def require_sha256(value: Any, *, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise RuntimeError(f"{name} must be a lowercase SHA-256 digest")
    return value


def validate_top1_relationships(
    pf_correct: Sequence[bool],
    tx_correct: Sequence[bool],
    agreement: Sequence[bool],
    *,
    name: str,
) -> None:
    for index, (pf_passed, tx_passed, agreed) in enumerate(
        zip(pf_correct, tx_correct, agreement, strict=True)
    ):
        if (pf_passed and tx_passed and not agreed) or (
            pf_passed != tx_passed and agreed
        ):
            raise RuntimeError(f"{name} contradiction at {index}")


def validate_em_hash_equivalence(
    exact_match: bool, left_hash: str, right_hash: str, *, name: str
) -> None:
    if exact_match is not (left_hash == right_hash):
        raise RuntimeError(f"{name} disagrees with sequence hashes")


def validate_run_manifest(
    payload: Mapping[str, Any],
    *,
    expected_plan: Sequence[Mapping[str, Any]],
    expected_provenance: Mapping[str, str],
    formal_freeze_sha256: str,
    expected_gpu_uuid: str,
) -> list[dict[str, Any]]:
    exact = {
        "schema_version": formal.RUN_SCHEMA_VERSION,
        "status": "planned",
        "model_id": formal.MODEL_ID,
        "model_revision": formal.MODEL_REVISION,
        "dtype": "torch.bfloat16",
        "attention_implementation": formal.ATTENTION_BACKEND,
        "batch_size": 1,
        "torch_compile": False,
        "cuda_graph_capture": False,
        "tf32_allowed": False,
        "physical_gpu_index": formal.PHYSICAL_GPU_INDEX,
        "physical_gpu_uuid": expected_gpu_uuid,
        "logical_device": "cuda:0",
        "n": formal.N_TOKENS,
        "l": formal.L_TOKENS,
        "h": formal.CONTINUATION_TOKENS,
        "source_start": formal.SOURCE_START,
        "methods": list(formal.METHODS),
        "warmup_blocks": formal.WARMUP_BLOCKS,
        "warmup_orders": formal.warmup_orders(),
        "timing_repeats_per_case": formal.TIMING_REPEATS,
        "repeat_order_seed": formal.ORDER_SEED,
        "bootstrap_seed": formal.BOOTSTRAP_SEED,
        "bootstrap_resamples": formal.BOOTSTRAP_RESAMPLES,
        "sample_manifest_sha256": expected_provenance["sample_manifest"],
        "eligibility_receipt_sha256": formal.EXPECTED_ELIGIBILITY_RECEIPT_SHA256,
        "formal_protocol_sha256": formal.EXPECTED_FORMAL_PROTOCOL_SHA256,
        "formal_freeze_sha256": formal_freeze_sha256,
        "provenance_sha256": dict(expected_provenance),
        "contains_token_id_arrays": False,
        "contains_decoded_text": False,
    }
    for name, expected in exact.items():
        if payload.get(name) != expected:
            raise RuntimeError(f"formal run manifest contract mismatch: {name}")
    allowed_keys = set(exact) | {"timing_estimand", "plan", "run_fingerprint"}
    if set(payload) != allowed_keys:
        raise RuntimeError("formal run manifest field set mismatch")
    expected_estimand = {
        "replay": "cache-inclusive method work through copied-span endpoint",
        "task": "cache-inclusive replay plus fixed 64-token greedy continuation",
        "headline_clock": "CUDA events",
        "gate_clock": "CUDA events",
        "host_wall_role": "secondary diagnostic only",
        "input_prefill_excluded": True,
        "quality_recomputation_excluded": True,
    }
    if payload.get("timing_estimand") != expected_estimand:
        raise RuntimeError("formal run manifest timing estimand mismatch")
    claimed = payload.get("run_fingerprint")
    canonical = dict(payload)
    canonical.pop("run_fingerprint", None)
    if claimed != formal.canonical_sha256(canonical):
        raise RuntimeError("formal run fingerprint mismatch")
    plan = payload.get("plan")
    if plan != [dict(entry) for entry in expected_plan]:
        raise RuntimeError("formal run plan differs from the frozen A3 plan")
    case_ids = [entry.get("case_id") for entry in plan]
    if len(set(case_ids)) != formal.EXPECTED_CASES:
        raise RuntimeError("formal run plan has duplicate case IDs")
    first_counts = Counter(
        order[0] for entry in plan for order in entry.get("repeat_method_orders", [])
    )
    if first_counts != Counter({"pf": 135, "tx_b1": 135}):
        raise RuntimeError("formal run plan is not globally order-balanced")
    return [dict(entry) for entry in plan]


def validate_completion_receipt(
    payload: Mapping[str, Any],
    *,
    raw_jsonl: Path,
    run_manifest_path: Path,
    run_manifest: Mapping[str, Any],
    formal_freeze_path: Path,
    eligibility_receipt_path: Path,
) -> None:
    claimed = payload.get("canonical_payload_sha256_without_this_field")
    canonical = dict(payload)
    canonical.pop("canonical_payload_sha256_without_this_field", None)
    if claimed != formal.canonical_sha256(canonical):
        raise RuntimeError("formal completion receipt canonical hash mismatch")
    plan = run_manifest["plan"]
    expected = {
        "schema_version": formal.COMPLETION_SCHEMA_VERSION,
        "status": "complete",
        "case_count": formal.EXPECTED_CASES,
        "expected_case_count": formal.EXPECTED_CASES,
        "first_case_id": plan[0]["case_id"],
        "last_case_id": plan[-1]["case_id"],
        "run_fingerprint": run_manifest["run_fingerprint"],
        "timed_method_invocations": (
            formal.EXPECTED_CASES * len(formal.METHODS) * formal.TIMING_REPEATS
        ),
        "warmup_method_invocations": formal.WARMUP_BLOCKS * len(formal.METHODS),
        "method_first_counts": {"pf": 135, "tx_b1": 135},
        "raw_jsonl": raw_jsonl.relative_to(formal.PROJECT_ROOT).as_posix(),
        "raw_jsonl_sha256": canonicalized_sha256_file(raw_jsonl),
        "run_manifest": run_manifest_path.relative_to(formal.PROJECT_ROOT).as_posix(),
        "run_manifest_sha256": canonicalized_sha256_file(run_manifest_path),
        "eligibility_receipt": eligibility_receipt_path.relative_to(
            formal.PROJECT_ROOT
        ).as_posix(),
        "eligibility_receipt_sha256": formal.EXPECTED_ELIGIBILITY_RECEIPT_SHA256,
        "formal_protocol_sha256": formal.EXPECTED_FORMAL_PROTOCOL_SHA256,
        "formal_freeze": formal_freeze_path.relative_to(formal.PROJECT_ROOT).as_posix(),
        "formal_freeze_sha256": canonicalized_sha256_file(formal_freeze_path),
        "all_endpoint_controls_passed": True,
        "all_timing_hash_controls_passed": True,
        "contains_token_id_arrays": False,
        "contains_decoded_text": False,
    }
    for name, expected_value in expected.items():
        if payload.get(name) != expected_value:
            raise RuntimeError(f"formal completion receipt mismatch: {name}")
    if set(payload) != set(expected) | {
        "completed_at",
        "canonical_payload_sha256_without_this_field",
    }:
        raise RuntimeError("formal completion receipt field set mismatch")
    if not str(payload.get("completed_at", "")).endswith("Z"):
        raise RuntimeError("formal completion receipt timestamp is malformed")


def validate_greedy_comparison(value: Any, *, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise RuntimeError(f"{name} must be a mapping")
    vector = boolean_vector(value.get("token_agreement"), name=f"{name}.vector")
    exact = bool(all(vector))
    rate = float(sum(vector) / len(vector))
    first_mismatch = next((i for i, passed in enumerate(vector) if not passed), None)
    if (
        value.get("exact_match") is not exact
        or not math.isclose(
            require_number(
                value.get("token_agreement_rate"),
                name=f"{name}.rate",
                minimum=0.0,
                maximum=1.0,
            ),
            rate,
            rel_tol=0.0,
            abs_tol=1e-15,
        )
        or value.get("first_mismatch") != first_mismatch
    ):
        raise RuntimeError(f"{name} disagrees with its token agreement vector")
    return {
        "exact_match": exact,
        "token_agreement_rate": rate,
        "first_mismatch": first_mismatch,
    }


def validate_timing_repeats(
    timings: Any,
    *,
    expected_orders: Sequence[Sequence[str]],
    continuation: Mapping[str, Any],
    case_id: str,
) -> dict[str, Any]:
    if not isinstance(timings, list) or len(timings) != 6:
        raise RuntimeError(f"{case_id} must have six timing records")
    by_method: dict[str, list[dict[str, Any]]] = {
        method: [] for method in formal.METHODS
    }
    observed_orders: list[list[str]] = []
    for repeat_index in range(formal.TIMING_REPEATS):
        repeat_rows = [
            row for row in timings if row.get("repeat_index") == repeat_index
        ]
        repeat_rows.sort(key=lambda row: int(row.get("order_index", -1)))
        if [row.get("order_index") for row in repeat_rows] != [0, 1]:
            raise RuntimeError(
                f"{case_id} repeat {repeat_index} order indices mismatch"
            )
        order = [row.get("method") for row in repeat_rows]
        if order != list(expected_orders[repeat_index]):
            raise RuntimeError(f"{case_id} repeat {repeat_index} method order mismatch")
        observed_orders.append(order)
        for row in repeat_rows:
            method = row["method"]
            if method not in by_method:
                raise RuntimeError(f"{case_id} has unknown method {method!r}")
            phases = row.get("phase_cuda_ms")
            if (
                not isinstance(phases, Mapping)
                or "greedy_continuation_64" not in phases
            ):
                raise RuntimeError(f"{case_id}/{method} has malformed phase timing")
            phase_values = {
                str(name): require_number(
                    value,
                    name=f"{case_id}.{method}.{name}",
                    minimum=0.0,
                )
                for name, value in phases.items()
            }
            if set(phase_values) != formal.EXPECTED_PHASES[method]:
                raise RuntimeError(f"{case_id}/{method} phase set mismatch")
            task_ms = require_number(
                row.get("task_completion_cuda_ms"),
                name=f"{case_id}.{method}.task_ms",
                positive=True,
            )
            replay_ms = require_number(
                row.get("replay_completion_cuda_ms"),
                name=f"{case_id}.{method}.replay_ms",
                positive=True,
            )
            if not math.isclose(sum(phase_values.values()), task_ms, abs_tol=0.05):
                raise RuntimeError(f"{case_id}/{method} phases do not sum to task time")
            if not math.isclose(
                task_ms - phase_values["greedy_continuation_64"],
                replay_ms,
                abs_tol=1e-6,
            ):
                raise RuntimeError(f"{case_id}/{method} replay time is inconsistent")
            require_number(
                row.get("task_completion_host_wall_ms"),
                name=f"{case_id}.{method}.host_ms",
                positive=True,
            )
            if row.get("endpoint_cache_length") != 2623:
                raise RuntimeError(f"{case_id}/{method} timed endpoint cache mismatch")
            if row.get("generated_shape") != [1, 64]:
                raise RuntimeError(f"{case_id}/{method} generated shape mismatch")
            generated_hash = require_sha256(
                row.get("generated_sha256"),
                name=f"{case_id}.{method}.generated_sha256",
            )
            expected_hash = require_sha256(
                continuation[method].get("greedy_sha256"),
                name=f"{case_id}.{method}.quality_hash",
            )
            if generated_hash != expected_hash:
                raise RuntimeError(f"{case_id}/{method} timing/quality hash mismatch")
            clean = dict(row)
            clean["phase_cuda_ms"] = phase_values
            by_method[method].append(clean)
    if observed_orders != [list(order) for order in expected_orders]:
        raise RuntimeError(f"{case_id} repeat schedule mismatch")
    for method, rows in by_method.items():
        if len(rows) != formal.TIMING_REPEATS:
            raise RuntimeError(f"{case_id}/{method} repeat count mismatch")
        if len({row["generated_sha256"] for row in rows}) != 1:
            raise RuntimeError(f"{case_id}/{method} timing hashes are unstable")
    return by_method


def flatten_case(
    record: Mapping[str, Any],
    *,
    expected: Mapping[str, Any],
    run_fingerprint: str,
    expected_gpu_uuid: str,
    eligibility_runtime: Mapping[str, Any],
) -> dict[str, Any]:
    case_id = str(expected["case_id"])
    formal.validate_completed_record_controls(record)
    exact = {
        "schema_version": formal.SCHEMA_VERSION,
        "status": "complete",
        "case_id": case_id,
        "sample_id": expected["sample_id"],
        "global_index": expected["global_index"],
        "content_seed": expected["content_seed"],
        "regime": formal.PRIMARY_REGIME,
        "n": formal.N_TOKENS,
        "l": formal.L_TOKENS,
        "h": formal.CONTINUATION_TOKENS,
        "run_fingerprint": run_fingerprint,
        "attention_implementation": formal.ATTENTION_BACKEND,
        "repeat_method_orders": expected["repeat_method_orders"],
        "token_hashes": expected["token_hashes"],
        "contains_token_id_arrays": False,
        "contains_decoded_text": False,
    }
    for name, value in exact.items():
        if record.get(name) != value:
            raise RuntimeError(f"{case_id} failed identity control {name}")
    if (
        record.get("endpoint_controls", {}).get("all_passed") is not True
        or record.get("timing_hash_controls", {}).get("all_passed") is not True
    ):
        raise RuntimeError(f"{case_id} failed endpoint/hash controls")
    runtime = record.get("runtime", {})
    physical_gpu = runtime.get("physical_gpu", {})
    stable_runtime = {
        "python": eligibility_runtime.get("python"),
        "torch": eligibility_runtime.get("torch"),
        "transformers": eligibility_runtime.get("transformers"),
        "cuda_runtime": eligibility_runtime.get("cuda_runtime"),
        "cuda_visible_devices": eligibility_runtime.get("cuda_visible_devices"),
        "logical_cuda_device_count": eligibility_runtime.get(
            "logical_cuda_device_count"
        ),
        "logical_device_name": eligibility_runtime.get("logical_device_name"),
        "last_logit_forward_kwarg": eligibility_runtime.get("last_logit_forward_kwarg"),
        "sdpa_flags": eligibility_runtime.get("sdpa_flags"),
    }
    if (
        runtime.get("attention_implementation_loaded") != formal.ATTENTION_BACKEND
        or runtime.get("torch_compile") is not False
        or runtime.get("cuda_graph_capture") is not False
        or runtime.get("tf32_allowed") is not False
        or physical_gpu.get("physical_index") != formal.PHYSICAL_GPU_INDEX
        or physical_gpu.get("uuid") != expected_gpu_uuid
        or physical_gpu.get("name")
        != eligibility_runtime.get("physical_gpu", {}).get("name")
        or physical_gpu.get("memory_total_mib")
        != eligibility_runtime.get("physical_gpu", {}).get("memory_total_mib")
        or any(runtime.get(name) != value for name, value in stable_runtime.items())
    ):
        raise RuntimeError(f"{case_id} runtime/backend evidence mismatch")

    continuation = record.get("continuation")
    if not isinstance(continuation, Mapping) or continuation.get("horizon") != 64:
        raise RuntimeError(f"{case_id} continuation contract mismatch")
    pf_correct = boolean_vector(
        continuation.get("pf", {}).get("corpus_top1_correct"),
        name=f"{case_id}.pf_correct",
    )
    tx_correct = boolean_vector(
        continuation.get("tx_b1", {}).get("corpus_top1_correct"),
        name=f"{case_id}.tx_correct",
    )
    pf_nll = numeric_vector(
        continuation.get("pf", {}).get("corpus_nll_nats"),
        name=f"{case_id}.pf_nll",
        minimum=0.0,
    )
    tx_nll = numeric_vector(
        continuation.get("tx_b1", {}).get("corpus_nll_nats"),
        name=f"{case_id}.tx_nll",
        minimum=0.0,
    )
    paired = continuation.get("pf_vs_tx_b1", {})
    top1_agreement = boolean_vector(
        paired.get("top1_agreement"), name=f"{case_id}.top1_agreement"
    )
    validate_top1_relationships(
        pf_correct,
        tx_correct,
        top1_agreement,
        name=f"{case_id} top-1 correctness/agreement",
    )
    kl = numeric_vector(
        paired.get("kl_pf_to_tx_nats"), name=f"{case_id}.kl", minimum=0.0
    )
    js = numeric_vector(
        paired.get("js_nats"),
        name=f"{case_id}.js",
        minimum=0.0,
        maximum=math.log(2.0) + 1e-6,
    )
    tv = numeric_vector(
        paired.get("total_variation"),
        name=f"{case_id}.tv",
        minimum=0.0,
        maximum=1.0,
    )
    greedy = validate_greedy_comparison(
        {
            "exact_match": paired.get("greedy_exact_match"),
            "token_agreement": paired.get("greedy_token_agreement"),
            "token_agreement_rate": paired.get("greedy_token_agreement_rate"),
            "first_mismatch": paired.get("greedy_first_mismatch"),
        },
        name=f"{case_id}.greedy_pf_tx",
    )
    pf_greedy_hash = require_sha256(
        continuation.get("pf", {}).get("greedy_sha256"),
        name=f"{case_id}.pf_greedy_sha256",
    )
    tx_greedy_hash = require_sha256(
        continuation.get("tx_b1", {}).get("greedy_sha256"),
        name=f"{case_id}.tx_greedy_sha256",
    )
    validate_em_hash_equivalence(
        greedy["exact_match"],
        pf_greedy_hash,
        tx_greedy_hash,
        name=f"{case_id} PF-relative EM64",
    )
    corpus_hash = require_sha256(
        expected["token_hashes"].get("B"), name=f"{case_id}.corpus_B_sha256"
    )
    for method, greedy_hash in (("pf", pf_greedy_hash), ("tx_b1", tx_greedy_hash)):
        versus_corpus = validate_greedy_comparison(
            continuation.get(method, {}).get("greedy_vs_corpus"),
            name=f"{case_id}.{method}.greedy_vs_corpus",
        )
        validate_em_hash_equivalence(
            versus_corpus["exact_match"],
            greedy_hash,
            corpus_hash,
            name=f"{case_id}/{method} corpus EM64",
        )
    timings = validate_timing_repeats(
        record.get("timing_repeats"),
        expected_orders=expected["repeat_method_orders"],
        continuation=continuation,
        case_id=case_id,
    )
    row: dict[str, Any] = {
        "case_id": case_id,
        "global_index": int(expected["global_index"]),
        "content_seed": int(expected["content_seed"]),
        "repeat_method_orders": [
            list(order) for order in expected["repeat_method_orders"]
        ],
        "pf_accuracy": float(np.mean(pf_correct)),
        "tx_accuracy": float(np.mean(tx_correct)),
        "tx_minus_pf_accuracy": float(np.mean(tx_correct) - np.mean(pf_correct)),
        "pf_nll": float(np.mean(pf_nll)),
        "tx_nll": float(np.mean(tx_nll)),
        "kl_pf_to_tx": float(np.mean(kl)),
        "js": float(np.mean(js)),
        "tv": float(np.mean(tv)),
        "top1_agreement": float(np.mean(top1_agreement)),
        "immediate_top1_agreement": float(top1_agreement[0]),
        "greedy_token_agreement": greedy["token_agreement_rate"],
        "greedy_em64": float(greedy["exact_match"]),
    }
    for method, method_rows in timings.items():
        for field in (
            "replay_completion_cuda_ms",
            "task_completion_cuda_ms",
            "task_completion_host_wall_ms",
            "peak_incremental_allocated_bytes",
            "peak_incremental_reserved_bytes",
        ):
            values = [float(item[field]) for item in method_rows]
            row[f"{method}_{field}"] = float(np.mean(values))
            row[f"{method}_{field}_repeat_std"] = float(np.std(values, ddof=1))
        phase_names = sorted(
            set().union(*(item["phase_cuda_ms"].keys() for item in method_rows))
        )
        for phase_name in phase_names:
            if any(phase_name not in item["phase_cuda_ms"] for item in method_rows):
                raise RuntimeError(
                    f"{case_id}/{method} phase set changes across repeats"
                )
            row[f"{method}_phase_{phase_name}_cuda_ms"] = float(
                np.mean([item["phase_cuda_ms"][phase_name] for item in method_rows])
            )
    row["pf_over_tx_replay_casewise_ratio"] = float(
        row["pf_replay_completion_cuda_ms"] / row["tx_b1_replay_completion_cuda_ms"]
    )
    row["pf_over_tx_task_casewise_ratio"] = float(
        row["pf_task_completion_cuda_ms"] / row["tx_b1_task_completion_cuda_ms"]
    )
    row["pf_minus_tx_replay_cuda_ms"] = float(
        row["pf_replay_completion_cuda_ms"] - row["tx_b1_replay_completion_cuda_ms"]
    )
    row["pf_minus_tx_task_cuda_ms"] = float(
        row["pf_task_completion_cuda_ms"] - row["tx_b1_task_completion_cuda_ms"]
    )
    row["pf_over_tx_task_host_casewise_ratio"] = float(
        row["pf_task_completion_host_wall_ms"]
        / row["tx_b1_task_completion_host_wall_ms"]
    )
    row["pf_minus_tx_task_host_ms"] = float(
        row["pf_task_completion_host_wall_ms"]
        - row["tx_b1_task_completion_host_wall_ms"]
    )
    for memory_name in (
        "peak_incremental_allocated_bytes",
        "peak_incremental_reserved_bytes",
    ):
        row[f"pf_minus_tx_{memory_name}"] = float(
            row[f"pf_{memory_name}"] - row[f"tx_b1_{memory_name}"]
        )
    return row


def quantile_summary(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0 or not np.isfinite(array).all():
        raise ValueError("casewise ratio vector is invalid")
    return {
        "minimum": float(array.min()),
        "p05": float(np.quantile(array, 0.05, method="linear")),
        "median": float(np.median(array)),
        "p95": float(np.quantile(array, 0.95, method="linear")),
        "maximum": float(array.max()),
    }


def summarize_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if len(rows) != formal.EXPECTED_CASES:
        raise RuntimeError("formal analysis requires exactly 90 rows")
    ordered = sorted(rows, key=lambda row: int(row["global_index"]))
    strata = [int(row["content_seed"]) for row in ordered]
    if Counter(strata) != Counter({11: 30, 23: 30, 47: 30}):
        raise RuntimeError("formal content-seed strata mismatch")
    indices = e4_analysis.bootstrap_indices(
        strata, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
    )

    mean_fields = (
        "pf_accuracy",
        "tx_accuracy",
        "tx_minus_pf_accuracy",
        "pf_nll",
        "tx_nll",
        "kl_pf_to_tx",
        "js",
        "tv",
        "top1_agreement",
        "immediate_top1_agreement",
        "greedy_token_agreement",
        "greedy_em64",
        "pf_replay_completion_cuda_ms",
        "tx_b1_replay_completion_cuda_ms",
        "pf_minus_tx_replay_cuda_ms",
        "pf_task_completion_cuda_ms",
        "tx_b1_task_completion_cuda_ms",
        "pf_minus_tx_task_cuda_ms",
        "pf_task_completion_host_wall_ms",
        "tx_b1_task_completion_host_wall_ms",
        "pf_minus_tx_task_host_ms",
        "pf_peak_incremental_allocated_bytes",
        "tx_b1_peak_incremental_allocated_bytes",
        "pf_minus_tx_peak_incremental_allocated_bytes",
        "pf_peak_incremental_reserved_bytes",
        "tx_b1_peak_incremental_reserved_bytes",
        "pf_minus_tx_peak_incremental_reserved_bytes",
    )
    dynamic_phase_fields = sorted(
        field
        for field in set.intersection(*(set(row) for row in ordered))
        if "_phase_" in field and field.endswith("_cuda_ms")
    )
    summaries = {
        field: e4_analysis.bootstrap_mean_summary(
            [float(row[field]) for row in ordered], indices
        )
        for field in (*mean_fields, *dynamic_phase_fields)
    }
    replay_ratio = e4_analysis.bootstrap_ratio_summary(
        [float(row["pf_replay_completion_cuda_ms"]) for row in ordered],
        [float(row["tx_b1_replay_completion_cuda_ms"]) for row in ordered],
        indices,
    )
    task_ratio = e4_analysis.bootstrap_ratio_summary(
        [float(row["pf_task_completion_cuda_ms"]) for row in ordered],
        [float(row["tx_b1_task_completion_cuda_ms"]) for row in ordered],
        indices,
    )
    host_task_ratio = e4_analysis.bootstrap_ratio_summary(
        [float(row["pf_task_completion_host_wall_ms"]) for row in ordered],
        [float(row["tx_b1_task_completion_host_wall_ms"]) for row in ordered],
        indices,
    )
    accuracy_delta = summaries["tx_minus_pf_accuracy"]
    task_delta = summaries["pf_minus_tx_task_cuda_ms"]
    quality_gate = {
        "point_loss_at_most_one_percentage_point": bool(
            -accuracy_delta["mean"] <= TASK_LOSS_LIMIT + 1e-12
        ),
        "lower_ci_at_least_minus_one_percentage_point": bool(
            accuracy_delta["bootstrap_mean_ci95_low"] >= -TASK_LOSS_LIMIT - 1e-12
        ),
        "immediate_top1_at_least_0_99": bool(
            summaries["immediate_top1_agreement"]["mean"] >= IMMEDIATE_TOP1_GATE
        ),
        "greedy_em64_at_least_0_95": bool(
            summaries["greedy_em64"]["mean"] >= GREEDY_EM64_GATE
        ),
    }
    quality_gate["passed"] = bool(all(quality_gate.values()))
    speed_gate = {
        "positive_mean_pf_minus_tx_task_ms": bool(task_delta["mean"] > 0.0),
        "positive_lower_ci_pf_minus_tx_task_ms": bool(
            task_delta["bootstrap_mean_ci95_low"] > 0.0
        ),
    }
    speed_gate["passed"] = bool(all(speed_gate.values()))

    casewise = [
        {
            "case_id": row["case_id"],
            "global_index": int(row["global_index"]),
            "content_seed": int(row["content_seed"]),
            "pf_over_tx_replay_ratio": float(row["pf_over_tx_replay_casewise_ratio"]),
            "pf_over_tx_task_ratio": float(row["pf_over_tx_task_casewise_ratio"]),
            "pf_minus_tx_replay_cuda_ms": float(row["pf_minus_tx_replay_cuda_ms"]),
            "pf_minus_tx_task_cuda_ms": float(row["pf_minus_tx_task_cuda_ms"]),
        }
        for row in ordered
    ]
    repeat_dispersion = {}
    for method in formal.METHODS:
        for scope in ("replay", "task"):
            field = (
                f"{method}_replay_completion_cuda_ms_repeat_std"
                if scope == "replay"
                else f"{method}_task_completion_cuda_ms_repeat_std"
            )
            repeat_dispersion[f"{method}_{scope}_repeat_std_ms"] = {
                "mean": float(np.mean([float(row[field]) for row in ordered])),
                "median": float(np.median([float(row[field]) for row in ordered])),
                "maximum": float(np.max([float(row[field]) for row in ordered])),
            }

    order_balance = {
        "overall_first": {"pf": 0, "tx_b1": 0},
        "by_repeat": {
            str(index): {"pf": 0, "tx_b1": 0} for index in range(formal.TIMING_REPEATS)
        },
    }
    for row in ordered:
        for repeat_index, order in enumerate(row["repeat_method_orders"]):
            first = str(order[0])
            order_balance["overall_first"][first] += 1
            order_balance["by_repeat"][str(repeat_index)][first] += 1

    return {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "status": "complete",
        "population": {
            "cases": len(ordered),
            "continuation_tokens_per_method": len(ordered) * 64,
            "content_seed_counts": {"11": 30, "23": 30, "47": 30},
            "timing_repeats_per_case_method": formal.TIMING_REPEATS,
        },
        "statistics_contract": {
            "case_latency_estimator": "arithmetic mean of three paired repeats",
            "headline_speed_estimator": "ratio of 90 case-level means",
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_unit": "complete 64-token case",
            "bootstrap_stratification": "content_seed",
            "confidence": 0.95,
        },
        "metric_summaries": summaries,
        "replay_pf_over_tx_ratio_of_means": replay_ratio,
        "task_pf_over_tx_ratio_of_means": task_ratio,
        "secondary_host_task_pf_over_tx_ratio_of_means": host_task_ratio,
        "casewise_ratio_summaries": {
            "replay": quantile_summary(
                [row["pf_over_tx_replay_ratio"] for row in casewise]
            ),
            "task": quantile_summary(
                [row["pf_over_tx_task_ratio"] for row in casewise]
            ),
        },
        "casewise_ratios": casewise,
        "repeat_dispersion": repeat_dispersion,
        "order_balance": order_balance,
        "quality_gate": quality_gate,
        "task_speed_gate": speed_gate,
        "joint_contract_passed": bool(quality_gate["passed"] and speed_gate["passed"]),
        "claim_scope": (
            "One SmolLM2-1.7B, BF16, batch-one HF-SDPA point on one RTX PRO "
            "6000 Blackwell GPU; no CUDA Graphs, compile, or serving backend."
        ),
    }


def analyze(
    raw_root: Path, output_root: Path, formal_freeze_path: Path
) -> dict[str, Any]:
    formal.validate_formal_freeze(formal_freeze_path)
    source_args = frozen_source_args(formal_freeze_path)
    expected_provenance = formal.source_hashes(source_args)
    eligibility_receipt = formal.validate_eligibility_receipt(
        source_args.eligibility_receipt
    )
    formal.validate_eligibility_provenance(
        eligibility_receipt, formal.eligibility_provenance_paths(source_args)
    )
    e4_data = formal.eligibility.load_project_dependencies()["e4"]
    sample_manifest = e4_data.load_verified_sample_manifest(source_args.sample_manifest)
    expected_plan = formal.build_case_plan(sample_manifest)
    run_manifest_path = raw_root / "run_manifest.json"
    raw_jsonl = raw_root / "cases.jsonl"
    completion_path = raw_root / "completion_receipt.json"
    for path in (run_manifest_path, raw_jsonl, completion_path):
        if not path.is_file():
            raise FileNotFoundError(f"missing formal SDPA evidence: {path}")
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    plan = validate_run_manifest(
        run_manifest,
        expected_plan=expected_plan,
        expected_provenance=expected_provenance,
        formal_freeze_sha256=canonicalized_sha256_file(formal_freeze_path),
        expected_gpu_uuid=str(eligibility_receipt["runtime"]["physical_gpu"]["uuid"]),
    )
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    validate_completion_receipt(
        completion,
        raw_jsonl=raw_jsonl,
        run_manifest_path=run_manifest_path,
        run_manifest=run_manifest,
        formal_freeze_path=formal_freeze_path,
        eligibility_receipt_path=source_args.eligibility_receipt,
    )
    records = formal.load_jsonl(raw_jsonl)
    if len(records) != formal.EXPECTED_CASES:
        raise RuntimeError("formal raw JSONL does not contain exactly 90 cases")
    rows = [
        flatten_case(
            record,
            expected=plan[index],
            run_fingerprint=str(run_manifest["run_fingerprint"]),
            expected_gpu_uuid=str(run_manifest["physical_gpu_uuid"]),
            eligibility_runtime=eligibility_receipt["runtime"],
        )
        for index, record in enumerate(records)
    ]
    analysis = summarize_rows(rows)
    analysis["evidence"] = {
        "run_manifest": run_manifest_path.relative_to(PROJECT_ROOT).as_posix(),
        "run_manifest_sha256": canonicalized_sha256_file(run_manifest_path),
        "raw_jsonl": raw_jsonl.relative_to(PROJECT_ROOT).as_posix(),
        "raw_jsonl_sha256": canonicalized_sha256_file(raw_jsonl),
        "completion_receipt": completion_path.relative_to(PROJECT_ROOT).as_posix(),
        "completion_receipt_sha256": canonicalized_sha256_file(completion_path),
        "eligibility_receipt_sha256": formal.EXPECTED_ELIGIBILITY_RECEIPT_SHA256,
        "formal_protocol_sha256": canonicalized_sha256_file(formal.FORMAL_PROTOCOL_PATH),
        "formal_freeze": formal_freeze_path.relative_to(formal.PROJECT_ROOT).as_posix(),
        "formal_freeze_sha256": canonicalized_sha256_file(formal_freeze_path),
        "formal_runner_sha256": expected_provenance["formal_runner"],
        "formal_analyzer_sha256": expected_provenance["formal_analyzer"],
        "formal_tests_sha256": expected_provenance["formal_tests"],
    }
    analysis["canonical_payload_sha256_without_this_field"] = formal.canonical_sha256(
        analysis
    )

    output_root.mkdir(parents=True, exist_ok=True)
    analysis_path = output_root / "analysis.json"
    casewise_path = output_root / "casewise_ratios.jsonl"
    receipt_path = output_root / "analysis_receipt.json"
    if any(path.exists() for path in (analysis_path, casewise_path, receipt_path)):
        raise FileExistsError(
            "analysis output is append-only; choose a new output version"
        )
    for row in analysis["casewise_ratios"]:
        formal.append_jsonl(casewise_path, row)
    formal.atomic_create_json(analysis_path, analysis)
    receipt: dict[str, Any] = {
        "schema_version": ANALYSIS_RECEIPT_SCHEMA_VERSION,
        "status": "complete",
        "analysis_sha256": canonicalized_sha256_file(analysis_path),
        "casewise_ratios_sha256": canonicalized_sha256_file(casewise_path),
        "raw_jsonl_sha256": canonicalized_sha256_file(raw_jsonl),
        "formal_protocol_sha256": canonicalized_sha256_file(formal.FORMAL_PROTOCOL_PATH),
        "formal_freeze_sha256": canonicalized_sha256_file(formal_freeze_path),
        "formal_runner_sha256": expected_provenance["formal_runner"],
        "formal_analyzer_sha256": expected_provenance["formal_analyzer"],
        "formal_tests_sha256": expected_provenance["formal_tests"],
        "case_count": formal.EXPECTED_CASES,
        "joint_contract_passed": analysis["joint_contract_passed"],
    }
    receipt["canonical_payload_sha256_without_this_field"] = formal.canonical_sha256(
        receipt
    )
    formal.atomic_create_json(receipt_path, receipt)
    return analysis


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--formal-freeze",
        type=Path,
        default=Path("runs/a10/formal_freeze.json"),
    )
    args = parser.parse_args(argv)
    args.raw_root = formal.resolve_project_path(args.raw_root)
    args.output_root = formal.resolve_project_path(args.output_root)
    args.formal_freeze = formal.resolve_project_path(args.formal_freeze)
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    analysis = analyze(args.raw_root, args.output_root, args.formal_freeze)
    print(
        json.dumps(
            {
                "replay_ratio": analysis["replay_pf_over_tx_ratio_of_means"],
                "task_ratio": analysis["task_pf_over_tx_ratio_of_means"],
                "quality_gate": analysis["quality_gate"],
                "task_speed_gate": analysis["task_speed_gate"],
                "joint_contract_passed": analysis["joint_contract_passed"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
