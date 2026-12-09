#!/usr/bin/env python3
"""Reportable, resumable E2 Direct-KV-Transplant quality sweep.

Each case is committed atomically to an independent JSON artifact.  The driver
supports deterministic sharding and resumes only when the complete run
fingerprint matches.  It evaluates raw, oracle-address TX-B1 without a selector,
repair, gate, or learned component.  The primary gold is target-prefix parallel
forward (PF), not serial teacher forcing.
"""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import hashlib
import json
import os
import platform
import sys
import time
import traceback
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import transformers
import yaml
from torch import Tensor
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from direct_kv.cases import (  # noqa: E402
    DEFAULT_SEEDS,
    DEFAULT_SPAN_LENGTHS,
    PrefixRelation,
    TokenCase,
    iter_token_cases,
)
from direct_kv.hf_qwen import (  # noqa: E402
    cache_sequence_length,
    clone_dynamic_cache,
    transplant_qwen2_cache_segment,
)
from e2_transplant_quality import (  # noqa: E402
    add_e0_context,
    cache_region_metrics,
    greedy_continuation,
    load_and_validate_e0,
    logits_metrics,
    sha256_file,
    tensor_error,
)


SCHEMA_VERSION = "e2-quality-full-v1"
DEFAULT_HORIZONS = (1, 4, 16, 64)
LOCAL_CONTEXT_WINDOW = 32
REPEATABILITY_SEED = 11
REPEATED_GRAFT_COUNTS = (1, 2, 4)
REPEATED_GRAFT_LENGTHS = (32, 128)
ALL_RELATIONS = tuple(PrefixRelation)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_write_json(path: Path, payload: Any) -> None:
    """Durably replace one owned artifact without exposing partial JSON."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(
                payload,
                handle,
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary.exists():
            temporary.unlink()


def parse_int_csv(raw: str, *, allowed: Iterable[int], name: str) -> tuple[int, ...]:
    allowed_values = tuple(allowed)
    try:
        values = tuple(int(piece.strip()) for piece in raw.split(",") if piece.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"{name} must be comma-separated integers") from error
    if not values or len(values) != len(set(values)):
        raise argparse.ArgumentTypeError(f"{name} must be non-empty and unique")
    unsupported = [value for value in values if value not in allowed_values]
    if unsupported:
        raise argparse.ArgumentTypeError(
            f"{name} values {unsupported} are outside {allowed_values}"
        )
    return values


def parse_relations(raw: str) -> tuple[PrefixRelation, ...]:
    lookup = {relation.value: relation for relation in ALL_RELATIONS}
    names = tuple(piece.strip() for piece in raw.split(",") if piece.strip())
    if not names or len(names) != len(set(names)):
        raise argparse.ArgumentTypeError("relations must be non-empty and unique")
    unknown = [name for name in names if name not in lookup]
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown relations: {unknown}")
    return tuple(lookup[name] for name in names)


def levenshtein_distance(left: Sequence[int], right: Sequence[int]) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for row, left_value in enumerate(left, start=1):
        current = [row]
        for column, right_value in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (left_value != right_value),
                )
            )
        previous = current
    return previous[-1]


def longest_common_suffix(left: Sequence[int], right: Sequence[int]) -> int:
    count = 0
    for left_value, right_value in zip(reversed(left), reversed(right)):
        if left_value != right_value:
            break
        count += 1
    return count


def normalized_edit_distance(left: Sequence[int], right: Sequence[int]) -> float:
    return float(levenshtein_distance(left, right) / max(len(left), len(right), 1))


def prefix_features(case: TokenCase) -> dict[str, Any]:
    source = case.source_prefix_ids
    target = case.target_prefix_ids
    window = min(LOCAL_CONTEXT_WINDOW, max(len(source), len(target)))
    source_local = source[-window:]
    target_local = target[-window:]
    local_distance = normalized_edit_distance(source_local, target_local)
    return {
        "source_prefix_tokens": len(source),
        "target_prefix_tokens": len(target),
        "token_levenshtein_distance": levenshtein_distance(source, target),
        "normalized_token_prefix_edit_distance": normalized_edit_distance(source, target),
        "local_context_window_tokens": window,
        "local_context_normalized_edit_distance": local_distance,
        "local_context_edit_similarity": float(1.0 - local_distance),
        "longest_common_suffix_tokens": longest_common_suffix(source, target),
        "physical_source_target_start_distance": int(
            case.target_span_start - case.source_span_start
        ),
        "logical_source_target_start_distance": int(
            case.target_span_positions[0] - case.source_span_positions[0]
        ),
        "same_request": case.is_single_request,
    }


def continuation_metrics(
    candidate: Sequence[int],
    gold: Sequence[int],
    *,
    horizons: Sequence[int],
) -> dict[str, Any]:
    maximum = max(horizons)
    if len(candidate) != maximum or len(gold) != maximum:
        raise AssertionError("continuations do not cover the requested maximum horizon")
    agreements = [left == right for left, right in zip(candidate, gold, strict=True)]
    first_mismatch = next((index for index, match in enumerate(agreements) if not match), None)
    return {
        "horizons": list(horizons),
        "fixed_horizon_ignores_eos_stop": True,
        "candidate_token_ids": list(candidate),
        "gold_token_ids": list(gold),
        "exact_match": {
            str(horizon): float(list(candidate[:horizon]) == list(gold[:horizon]))
            for horizon in horizons
        },
        "token_agreement_rate": float(sum(agreements) / maximum),
        "first_mismatch_zero_based": first_mismatch,
    }


def run_forward(
    model: Any,
    input_ids: Tensor,
    *,
    logical_positions: Tensor,
    cache: DynamicCache | None = None,
    output_hidden_states: bool = False,
) -> Any:
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("E2 supports batch size one")
    if logical_positions.ndim != 1 or logical_positions.numel() != input_ids.shape[1]:
        raise ValueError("logical positions must align with input IDs")
    past_length = 0 if cache is None else cache_sequence_length(cache)
    new_length = int(input_ids.shape[1])
    physical_positions = torch.arange(
        past_length,
        past_length + new_length,
        device=input_ids.device,
        dtype=torch.long,
    )
    attention_mask = torch.ones(
        (1, past_length + new_length), device=input_ids.device, dtype=torch.long
    )
    output = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=logical_positions.unsqueeze(0),
        cache_position=physical_positions,
        past_key_values=cache,
        use_cache=True,
        output_hidden_states=output_hidden_states,
        return_dict=True,
    )
    if cache_sequence_length(output.past_key_values) != past_length + new_length:
        raise AssertionError("cache length mismatch")
    if not torch.isfinite(output.logits).all():
        raise AssertionError("non-finite logits")
    return output


def hidden_comparison(source: Tensor, target: Tensor) -> dict[str, Any]:
    metrics = tensor_error(source, target)
    return {
        **metrics,
        "cosine_similarity": float(1.0 - metrics["cosine_error"]),
    }


def execute_tx_b1_at_positions(
    model: Any,
    *,
    source_cache: DynamicCache,
    candidate_prefix_cache: DynamicCache,
    source_start: int,
    span_ids: Sequence[int],
    source_positions: Sequence[int],
    target_positions: Sequence[int],
    device: torch.device,
) -> Any:
    if len(span_ids) < 2 or len(source_positions) != len(span_ids) or len(target_positions) != len(span_ids):
        raise ValueError("TX-B1 needs aligned source/target positions and at least two tokens")
    mapped = transplant_qwen2_cache_segment(
        model,
        candidate_prefix_cache,
        source_cache,
        source_start,
        source_start + len(span_ids) - 1,
        source_positions=source_positions[:-1],
        target_positions=target_positions[:-1],
    )
    return run_forward(
        model,
        torch.tensor([[span_ids[-1]]], device=device, dtype=torch.long),
        logical_positions=torch.tensor(
            [target_positions[-1]], device=device, dtype=torch.long
        ),
        cache=mapped,
    )


def build_exact_states(
    model: Any,
    case: TokenCase,
    *,
    device: torch.device,
) -> dict[str, Any]:
    """Build schedule-matched source and target PF states plus representations."""

    target_prefix_ids = torch.tensor(
        [case.target_prefix_ids], device=device, dtype=torch.long
    )
    target_prefix_positions = torch.arange(
        case.target_position_offset,
        case.target_position_offset + len(case.target_prefix_ids),
        device=device,
        dtype=torch.long,
    )
    target_prefix_output = run_forward(
        model,
        target_prefix_ids,
        logical_positions=target_prefix_positions,
        output_hidden_states=True,
    )
    target_prefix_cache = target_prefix_output.past_key_values
    target_span_output = run_forward(
        model,
        torch.tensor([case.span_ids], device=device, dtype=torch.long),
        logical_positions=torch.tensor(
            case.target_span_positions, device=device, dtype=torch.long
        ),
        cache=clone_dynamic_cache(target_prefix_cache),
        output_hidden_states=True,
    )

    if case.relation is PrefixRelation.WITHIN_REQUEST:
        source_end = case.source_span_start + case.span_length
        if source_end > cache_sequence_length(target_prefix_cache):
            raise AssertionError("source span is absent from same-request target prefix")
        source_cache = target_prefix_cache
        source_origin = "slice_of_same_request_target_prefix_cache"
        source_prefix_hidden = target_prefix_output.hidden_states[-1][
            :, case.source_span_start - 1, :
        ]
        source_first_span_hidden = target_prefix_output.hidden_states[-1][
            :, case.source_span_start, :
        ]
    else:
        source_prefix_output = run_forward(
            model,
            torch.tensor([case.source_prefix_ids], device=device, dtype=torch.long),
            logical_positions=torch.arange(
                case.source_position_offset,
                case.source_position_offset + len(case.source_prefix_ids),
                device=device,
                dtype=torch.long,
            ),
            output_hidden_states=True,
        )
        source_span_output = run_forward(
            model,
            torch.tensor([case.span_ids], device=device, dtype=torch.long),
            logical_positions=torch.tensor(
                case.source_span_positions, device=device, dtype=torch.long
            ),
            cache=clone_dynamic_cache(source_prefix_output.past_key_values),
            output_hidden_states=True,
        )
        source_cache = source_span_output.past_key_values
        source_origin = "source_prefix_prefill_plus_source_span_parallel_forward"
        source_prefix_hidden = source_prefix_output.hidden_states[-1][:, -1, :]
        source_first_span_hidden = source_span_output.hidden_states[-1][:, 0, :]

    target_prefix_hidden = target_prefix_output.hidden_states[-1][:, -1, :]
    target_first_span_hidden = target_span_output.hidden_states[-1][:, 0, :]
    return {
        "target_prefix_cache": target_prefix_cache,
        "gold_pf": target_span_output,
        "source_cache": source_cache,
        "source_origin": source_origin,
        "representations": {
            "last_hidden_prefix_endpoint_source_vs_target": hidden_comparison(
                source_prefix_hidden, target_prefix_hidden
            ),
            "last_hidden_same_first_copied_token_source_vs_target": hidden_comparison(
                source_first_span_hidden, target_first_span_hidden
            ),
        },
    }


def repeated_graft_scan(
    model: Any,
    case: TokenCase,
    *,
    device: torch.device,
    base_prefix_cache: DynamicCache,
    source_cache: DynamicCache,
    e0: dict[str, Any],
    horizons: Sequence[int],
) -> dict[str, Any]:
    """Accumulate 1/2/4 grafts separated by a fixed teacher-forced bridge."""

    if case.relation is not PrefixRelation.WITHIN_REQUEST:
        raise ValueError("repeated graft scan is defined only for within-request cases")
    if not case.bridge_ids:
        raise ValueError("repeated graft protocol requires the fixed case bridge")
    gold_cache = clone_dynamic_cache(base_prefix_cache)
    candidate_cache = clone_dynamic_cache(base_prefix_cache)
    checkpoints = []
    bridge_propagation = []
    source_positions = case.source_span_positions
    maximum_grafts = max(REPEATED_GRAFT_COUNTS)
    for graft_index in range(1, maximum_grafts + 1):
        target_start = cache_sequence_length(gold_cache)
        if cache_sequence_length(candidate_cache) != target_start:
            raise AssertionError("gold and candidate physical lengths diverged")
        target_positions = tuple(range(target_start, target_start + case.span_length))
        gold_span = run_forward(
            model,
            torch.tensor([case.span_ids], device=device, dtype=torch.long),
            logical_positions=torch.tensor(target_positions, device=device, dtype=torch.long),
            cache=gold_cache,
        )
        candidate_span = execute_tx_b1_at_positions(
            model,
            source_cache=source_cache,
            candidate_prefix_cache=candidate_cache,
            source_start=case.source_span_start,
            span_ids=case.span_ids,
            source_positions=source_positions,
            target_positions=target_positions,
            device=device,
        )
        gold_cache = gold_span.past_key_values
        candidate_cache = candidate_span.past_key_values

        if graft_index in REPEATED_GRAFT_COUNTS:
            mapped = cache_region_metrics(
                candidate_cache,
                gold_cache,
                actual_start=target_start,
                expected_start=target_start,
                length=case.span_length - 1,
            )
            boundary = cache_region_metrics(
                candidate_cache,
                gold_cache,
                actual_start=target_start + case.span_length - 1,
                expected_start=target_start + case.span_length - 1,
                length=1,
            )
            immediate = logits_metrics(
                candidate_span.logits[:, -1, :], gold_span.logits[:, -1, :]
            )
            maximum_horizon = max(horizons)
            gold_tokens = greedy_continuation(
                model,
                gold_span.logits[:, -1, :],
                gold_cache,
                target_position_offset=0,
                device=device,
                horizon=maximum_horizon,
            )
            candidate_tokens = greedy_continuation(
                model,
                candidate_span.logits[:, -1, :],
                candidate_cache,
                target_position_offset=0,
                device=device,
                horizon=maximum_horizon,
            )
            checkpoints.append(
                {
                    "graft_count": graft_index,
                    "target_span_start": target_start,
                    "source_target_distance": target_start - case.source_span_start,
                    "mapped_L_minus_1": add_e0_context(mapped, e0),
                    "recomputed_boundary": add_e0_context(boundary, e0),
                    "immediate_logits": immediate,
                    "greedy_continuation": continuation_metrics(
                        candidate_tokens, gold_tokens, horizons=horizons
                    ),
                }
            )

        if graft_index < maximum_grafts:
            bridge_start = cache_sequence_length(gold_cache)
            bridge_positions = torch.arange(
                bridge_start,
                bridge_start + len(case.bridge_ids),
                device=device,
                dtype=torch.long,
            )
            gold_bridge = run_forward(
                model,
                torch.tensor([case.bridge_ids], device=device, dtype=torch.long),
                logical_positions=bridge_positions,
                cache=gold_cache,
            )
            candidate_bridge = run_forward(
                model,
                torch.tensor([case.bridge_ids], device=device, dtype=torch.long),
                logical_positions=bridge_positions,
                cache=candidate_cache,
            )
            gold_cache = gold_bridge.past_key_values
            candidate_cache = candidate_bridge.past_key_values
            bridge_propagation.append(
                {
                    "after_graft_count": graft_index,
                    "bridge_start": bridge_start,
                    "bridge_tokens": len(case.bridge_ids),
                    "endpoint_logits_candidate_vs_gold": logits_metrics(
                        candidate_bridge.logits[:, -1, :], gold_bridge.logits[:, -1, :]
                    ),
                }
            )

    return {
        "protocol": (
            "Start from exact same-request target-prefix cache P+source_span+bridge. "
            "At each cycle, gold performs one PF of the copied span and candidate "
            "performs TX-B1 from the original source occurrence. Between cycles, "
            "both paths teacher-force the identical fixed case bridge token IDs; "
            "candidate distributions never choose bridge tokens."
        ),
        "gold_bridge_teacher_forced": True,
        "bridge_token_ids_sha256": canonical_sha256(list(case.bridge_ids)),
        "bridge_tokens": len(case.bridge_ids),
        "graft_counts": list(REPEATED_GRAFT_COUNTS),
        "checkpoints": checkpoints,
        "bridge_propagation": bridge_propagation,
    }


def run_case(
    model: Any,
    case: TokenCase,
    *,
    device: torch.device,
    e0: dict[str, Any],
    horizons: Sequence[int],
    run_fingerprint: str,
    enable_repeated_graft_scan: bool = True,
) -> dict[str, Any]:
    started_at = utc_now()
    start_time = time.perf_counter()
    states = build_exact_states(model, case, device=device)
    target_prefix_cache = states["target_prefix_cache"]
    source_cache = states["source_cache"]
    gold_pf = states["gold_pf"]
    tx = execute_tx_b1_at_positions(
        model,
        source_cache=source_cache,
        candidate_prefix_cache=target_prefix_cache,
        source_start=case.source_span_start,
        span_ids=case.span_ids,
        source_positions=case.source_span_positions,
        target_positions=case.target_span_positions,
        device=device,
    )
    target_start = case.target_span_start
    mapped = cache_region_metrics(
        tx.past_key_values,
        gold_pf.past_key_values,
        actual_start=target_start,
        expected_start=target_start,
        length=case.span_length - 1,
    )
    boundary = cache_region_metrics(
        tx.past_key_values,
        gold_pf.past_key_values,
        actual_start=target_start + case.span_length - 1,
        expected_start=target_start + case.span_length - 1,
        length=1,
    )
    immediate = logits_metrics(tx.logits[:, -1, :], gold_pf.logits[:, -1, :])
    maximum_horizon = max(horizons)
    gold_tokens = greedy_continuation(
        model,
        gold_pf.logits[:, -1, :],
        gold_pf.past_key_values,
        target_position_offset=case.target_position_offset,
        device=device,
        horizon=maximum_horizon,
    )
    candidate_tokens = greedy_continuation(
        model,
        tx.logits[:, -1, :],
        tx.past_key_values,
        target_position_offset=case.target_position_offset,
        device=device,
        horizon=maximum_horizon,
    )

    repeatability: dict[str, Any]
    if case.seed == REPEATABILITY_SEED:
        tx_repeat = execute_tx_b1_at_positions(
            model,
            source_cache=source_cache,
            candidate_prefix_cache=target_prefix_cache,
            source_start=case.source_span_start,
            span_ids=case.span_ids,
            source_positions=case.source_span_positions,
            target_positions=case.target_span_positions,
            device=device,
        )
        repeatability = {
            "measured": True,
            "representative_seed": REPEATABILITY_SEED,
            "cache": cache_region_metrics(
                tx_repeat.past_key_values,
                tx.past_key_values,
                actual_start=target_start,
                expected_start=target_start,
                length=case.span_length,
            ),
            "immediate_logits": logits_metrics(
                tx_repeat.logits[:, -1, :], tx.logits[:, -1, :]
            ),
        }
    else:
        repeatability = {
            "measured": False,
            "reason": "measured once per relation-by-length cell at seed 11",
            "representative_seed": REPEATABILITY_SEED,
        }

    repeated = None
    if (
        enable_repeated_graft_scan
        and
        case.seed == 11
        and case.relation is PrefixRelation.WITHIN_REQUEST
        and case.span_length in REPEATED_GRAFT_LENGTHS
    ):
        repeated = repeated_graft_scan(
            model,
            case,
            device=device,
            base_prefix_cache=target_prefix_cache,
            source_cache=source_cache,
            e0=e0,
            horizons=horizons,
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "run_fingerprint": run_fingerprint,
        "case_id": case.case_id,
        "seed": case.seed,
        "relation": case.relation.value,
        "span_length": case.span_length,
        "started_at": started_at,
        "completed_at": utc_now(),
        "instrumented_wall_seconds_not_a_performance_metric": float(
            time.perf_counter() - start_time
        ),
        "oracle_address": True,
        "source_cache_origin": states["source_origin"],
        "primary_gold": "target-prefix parallel forward over all L copied tokens",
        "tx_b1": "map source KV for L-1 and forward copied boundary token once",
        "token_hashes": {
            "source_prefix": canonical_sha256(list(case.source_prefix_ids)),
            "target_prefix": canonical_sha256(list(case.target_prefix_ids)),
            "span": canonical_sha256(list(case.span_ids)),
        },
        "prefix_features": prefix_features(case),
        "representation_similarity": states["representations"],
        "cache_quality_vs_pf": {
            "mapped_L_minus_1": add_e0_context(mapped, e0),
            "recomputed_boundary_token": add_e0_context(boundary, e0),
        },
        "immediate_logits_vs_pf": {
            **immediate,
            "e0_logits_relative_l2_tolerance": float(
                e0["tolerances"]["logits_relative_l2"]
            ),
        },
        "greedy_continuation_vs_pf": continuation_metrics(
            candidate_tokens, gold_tokens, horizons=horizons
        ),
        "same_method_repeatability": repeatability,
        "repeated_graft_scan": repeated,
    }


def aggregate_raw_rows(case_payloads: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for payload in case_payloads:
        if payload.get("status") != "complete":
            continue
        groups[(payload["relation"], int(payload["span_length"]))].append(payload)
    rows = []
    for (relation, length), group in sorted(groups.items()):
        metric_vectors: dict[str, list[float]] = defaultdict(list)
        for payload in group:
            immediate = payload["immediate_logits_vs_pf"]
            cache = payload["cache_quality_vs_pf"]
            continuation = payload["greedy_continuation_vs_pf"]["exact_match"]
            metric_vectors["kl_nats"].append(float(immediate["kl_nats"]))
            metric_vectors["total_variation"].append(float(immediate["total_variation"]))
            metric_vectors["logits_relative_l2"].append(
                float(immediate["candidate_vs_gold_tensor"]["relative_l2"])
            )
            metric_vectors["top1_agreement"].append(float(immediate["top1_agreement"]))
            metric_vectors["mapped_key_relative_l2_max"].append(
                float(cache["mapped_L_minus_1"]["maxima"]["max_key_relative_l2"])
            )
            metric_vectors["mapped_value_relative_l2_max"].append(
                float(cache["mapped_L_minus_1"]["maxima"]["max_value_relative_l2"])
            )
            for horizon, value in continuation.items():
                metric_vectors[f"greedy_exact_match_{horizon}"].append(float(value))
        row: dict[str, Any] = {"relation": relation, "span_length": length, "n": len(group)}
        for name, values in metric_vectors.items():
            row[name] = {
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
            }
        rows.append(row)
    return rows


def write_summary(
    shard_root: Path,
    *,
    manifest: dict[str, Any],
    plan: Sequence[TokenCase],
) -> dict[str, Any]:
    completed = []
    artifacts = []
    failures = []
    for case in plan:
        path = shard_root / "cases" / f"{case.case_id}.json"
        failure_path = shard_root / "failures" / f"{case.case_id}.json"
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("run_fingerprint") == manifest["run_fingerprint"]:
                completed.append(payload)
                artifacts.append(
                    {
                        "case_id": case.case_id,
                        "path": str(path),
                        "sha256": canonicalized_sha256_file(path),
                        "status": payload.get("status"),
                    }
                )
        if failure_path.exists() and not path.exists():
            failures.append(
                {
                    "case_id": case.case_id,
                    "path": str(failure_path),
                    "sha256": canonicalized_sha256_file(failure_path),
                }
            )
    summary = {
        "schema_version": SCHEMA_VERSION,
        "run_fingerprint": manifest["run_fingerprint"],
        "updated_at": utc_now(),
        "status": (
            "complete"
            if len(completed) == len(plan) and not failures
            else "partial_with_failures" if failures else "partial"
        ),
        "planned_cases": len(plan),
        "completed_cases": len(completed),
        "failed_cases": len(failures),
        "case_artifacts": artifacts,
        "unresolved_failures": failures,
        "raw_group_summary": aggregate_raw_rows(completed),
    }
    atomic_write_json(shard_root / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=Path("configs/models/qwen2.5-1.5b-base.yaml")
    )
    parser.add_argument(
        "--model-root", type=Path, default=Path("artifacts/models/qwen2.5-1.5b-base")
    )
    parser.add_argument(
        "--e0-result",
        type=Path,
        default=Path("results/raw/remote/e0/e0_correctness.json"),
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("results/raw/remote/e2/full")
    )
    parser.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    parser.add_argument(
        "--relations", default=",".join(relation.value for relation in ALL_RELATIONS)
    )
    parser.add_argument(
        "--span-lengths", default=",".join(map(str, DEFAULT_SPAN_LENGTHS))
    )
    parser.add_argument("--horizons", default=",".join(map(str, DEFAULT_HORIZONS)))
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--max-cases", type=int)
    parser.add_argument(
        "--resume", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--continue-on-error", action=argparse.BooleanOptionalAction, default=True
    )
    args = parser.parse_args()

    seeds = parse_int_csv(args.seeds, allowed=DEFAULT_SEEDS, name="seeds")
    relations = parse_relations(args.relations)
    lengths = parse_int_csv(
        args.span_lengths, allowed=DEFAULT_SPAN_LENGTHS, name="span-lengths"
    )
    horizons = parse_int_csv(
        args.horizons, allowed=DEFAULT_HORIZONS, name="horizons"
    )
    if tuple(sorted(horizons)) != horizons or max(horizons) != 64:
        raise ValueError("reportable E2 horizons must be increasing and include 64")
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("shard-index must be in [0, num-shards)")
    if args.max_cases is not None and args.max_cases < 1:
        raise ValueError("max-cases must be positive")

    e0 = load_and_validate_e0(args.e0_result)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if transformers.__version__ != "5.14.1":
        raise RuntimeError("E2 full sweep requires transformers 5.14.1")
    if config["torch_dtype"] != "bfloat16" or config["attention_implementation"] != "eager":
        raise RuntimeError("E2 full sweep is pinned to BF16 eager attention")
    device = torch.device(str(config["runtime_device_with_cuda_visible_devices"]))
    if device.type != "cuda" or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("run through the GPU guard with exactly one visible CUDA device")

    model_path = args.model_root / str(config["model_revision"])
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=bool(config["trust_remote_code"]),
    )
    full_plan = [
        case
        for case in iter_token_cases(tokenizer, seeds=seeds, span_lengths=lengths)
        if case.relation in relations
    ]
    plan = [
        case
        for global_index, case in enumerate(full_plan)
        if global_index % args.num_shards == args.shard_index
    ]
    if args.max_cases is not None:
        plan = plan[: args.max_cases]
    if not plan:
        raise RuntimeError("selected shard contains no cases")

    script_path = Path(__file__)
    fingerprint_payload = {
        "schema_version": SCHEMA_VERSION,
        "script_sha256": canonicalized_sha256_file(script_path),
        "pilot_helper_sha256": canonicalized_sha256_file(
            PROJECT_ROOT / "experiments" / "e2_transplant_quality.py"
        ),
        "config_sha256": canonicalized_sha256_file(args.config),
        "e0_sha256": canonicalized_sha256_file(args.e0_result),
        "model_revision": config["model_revision"],
        "tokenizer_revision": config["tokenizer_revision"],
        "seeds": list(seeds),
        "relations": [relation.value for relation in relations],
        "span_lengths": list(lengths),
        "horizons": list(horizons),
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "max_cases": args.max_cases,
        "case_ids": [case.case_id for case in plan],
    }
    run_fingerprint = canonical_sha256(fingerprint_payload)
    shard_root = args.output_root / (
        f"shard_{args.shard_index:03d}_of_{args.num_shards:03d}"
    )
    manifest_path = shard_root / "manifest.json"
    manifest = {
        **fingerprint_payload,
        "run_fingerprint": run_fingerprint,
        "created_at": utc_now(),
        "host": platform.node(),
        "python": sys.version.replace("\n", " "),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "visible_gpu": torch.cuda.get_device_name(device),
        "planned_cases": len(plan),
        "primary_gold": "target-prefix PF",
        "paired_source_schedule": "source-prefix prefill plus source-span PF",
        "repeatability_seed": REPEATABILITY_SEED,
        "no_repair_selector_or_training": True,
    }
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("run_fingerprint") != run_fingerprint:
            raise RuntimeError(
                f"resume fingerprint mismatch at {manifest_path}; use a new output root"
            )
        manifest = existing
    else:
        atomic_write_json(manifest_path, manifest)

    torch.manual_seed(20260720)
    torch.cuda.set_device(device)
    torch.cuda.manual_seed_all(20260720)
    torch.use_deterministic_algorithms(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=bool(config["trust_remote_code"]),
        dtype=torch.bfloat16,
        attn_implementation="eager",
    ).to(device)
    model.eval()
    if model.config._attn_implementation != "eager" or next(model.parameters()).dtype != torch.bfloat16:
        raise AssertionError("model runtime differs from frozen BF16 eager configuration")
    maximum_position = int(model.config.max_position_embeddings)

    failures_this_attempt = []
    completed_this_attempt = 0
    with torch.inference_mode():
        for case_index, case in enumerate(plan, start=1):
            case_path = shard_root / "cases" / f"{case.case_id}.json"
            if case_path.exists():
                existing = json.loads(case_path.read_text(encoding="utf-8"))
                if (
                    args.resume
                    and existing.get("status") in ("complete", "skipped")
                    and existing.get("run_fingerprint") == run_fingerprint
                ):
                    print(
                        json.dumps(
                            {"case": case.case_id, "action": "resume-skip", "index": case_index}
                        ),
                        flush=True,
                    )
                    continue
                raise RuntimeError(f"case artifact already exists: {case_path}")

            repeated_extra = (
                4 * case.span_length + 3 * len(case.bridge_ids)
                if case.seed == 11
                and case.relation is PrefixRelation.WITHIN_REQUEST
                and case.span_length in REPEATED_GRAFT_LENGTHS
                else case.span_length
            )
            required_position = max(
                case.source_span_positions[-1],
                case.target_position_offset
                + case.target_span_start
                + repeated_extra
                + max(horizons),
            )
            if required_position >= maximum_position:
                payload = {
                    "schema_version": SCHEMA_VERSION,
                    "status": "skipped",
                    "run_fingerprint": run_fingerprint,
                    "case_id": case.case_id,
                    "reason": "required position exceeds model max_position_embeddings",
                    "required_position": required_position,
                    "max_position_embeddings": maximum_position,
                }
                atomic_write_json(case_path, payload)
                completed_this_attempt += 1
                continue
            try:
                payload = run_case(
                    model,
                    case,
                    device=device,
                    e0=e0,
                    horizons=horizons,
                    run_fingerprint=run_fingerprint,
                )
                atomic_write_json(case_path, payload)
                completed_this_attempt += 1
                print(
                    json.dumps(
                        {
                            "case": case.case_id,
                            "action": "complete",
                            "index": case_index,
                            "planned": len(plan),
                            "top1": payload["immediate_logits_vs_pf"]["top1_agreement"],
                            "em64": payload["greedy_continuation_vs_pf"]["exact_match"]["64"],
                        }
                    ),
                    flush=True,
                )
            except Exception as error:  # noqa: BLE001 - raw failure evidence is required
                failure = {
                    "schema_version": SCHEMA_VERSION,
                    "status": "failed",
                    "run_fingerprint": run_fingerprint,
                    "case_id": case.case_id,
                    "failed_at": utc_now(),
                    "exception_type": type(error).__name__,
                    "exception_message": str(error),
                    "traceback": traceback.format_exc(),
                }
                failure_path = shard_root / "failures" / f"{case.case_id}.json"
                atomic_write_json(failure_path, failure)
                failures_this_attempt.append(failure)
                print(json.dumps(failure), file=sys.stderr, flush=True)
                if not args.continue_on_error:
                    break
            write_summary(shard_root, manifest=manifest, plan=plan)

    torch.cuda.synchronize(device)
    summary = write_summary(shard_root, manifest=manifest, plan=plan)
    print(
        json.dumps(
            {
                "status": summary["status"],
                "shard_root": str(shard_root),
                "completed_this_attempt": completed_this_attempt,
                "failures_this_attempt": len(failures_this_attempt),
                "summary_sha256": canonicalized_sha256_file(shard_root / "summary.json"),
            }
        ),
        flush=True,
    )
    if failures_this_attempt:
        raise RuntimeError(
            f"{len(failures_this_attempt)} case(s) failed; inspect artifacts and resume"
        )


if __name__ == "__main__":
    main()
