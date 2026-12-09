#!/usr/bin/env python3
"""Pre-registered E2 quality refinement at the measured E1 break-even frontier.

This is a new, append-only experiment.  It leaves the completed E2 v1 grids
untouched and evaluates matched within-request cases at exactly N=8192 and
L={320,384,448}, with seeds {11,23,47}.  Every case contains both the full E2
quality protocol and the 64-token teacher-forced gold-path diagnostic.

The non-standard span lengths deliberately do not modify the frozen canonical
case generator.  Instead, each span is a deterministic prefix of that seed's
canonical L=512 within-request span and is checked by a local invariant audit.
"""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import json
import os
import platform
import sys
import traceback
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import transformers
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from direct_kv.cases import PrefixRelation, TokenCase, iter_token_cases  # noqa: E402
from direct_kv.hf_qwen import clone_dynamic_cache  # noqa: E402
from e2_matched_context_stress import (  # noqa: E402
    FILLER_PROTOCOL_VERSION,
    deterministic_natural_filler_ids,
)
from e2_teacher_forced_diagnostic import (  # noqa: E402
    DIAGNOSTIC_SCHEMA_VERSION,
    sequence_logits_metrics,
)
from e2_transplant_quality import load_and_validate_e0, sha256_file  # noqa: E402
from e2_transplant_quality_full import (  # noqa: E402
    DEFAULT_HORIZONS,
    atomic_write_json,
    build_exact_states,
    canonical_sha256,
    execute_tx_b1_at_positions,
    parse_int_csv,
    run_case,
    run_forward,
    utc_now,
)


SCHEMA_VERSION = "e2-frontier-refinement-v1"
PROTOCOL_VERSION = "matched-within-request-frontier-v1"
DEFAULT_SEEDS = (11, 23, 47)
DEFAULT_LENGTHS = (320, 384, 448)
TARGET_PREFIX_LENGTH = 8192
CANONICAL_PARENT_LENGTH = 512
HORIZONS = DEFAULT_HORIZONS
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20260723
QUALITY_GATE = {
    "immediate_top1_agreement_mean_min": 0.99,
    "greedy_exact_match_64_mean_min": 0.95,
}


def build_frontier_case(
    base: TokenCase,
    tokenizer: Any,
    *,
    span_length: int,
    target_prefix_length: int = TARGET_PREFIX_LENGTH,
) -> tuple[TokenCase, dict[str, Any]]:
    """Build an exact-N case from a frozen canonical L=512 source case."""

    if base.relation is not PrefixRelation.WITHIN_REQUEST:
        raise ValueError("frontier construction requires a within-request base")
    if base.span_length != CANONICAL_PARENT_LENGTH:
        raise ValueError("frontier construction requires a canonical L=512 parent")
    if span_length not in DEFAULT_LENGTHS:
        raise ValueError(f"unsupported frontier length: {span_length}")

    span_ids = tuple(base.span_ids[:span_length])
    fixed_without_filler = (
        base.source_span_start + span_length + len(base.bridge_ids)
    )
    filler_count = target_prefix_length - fixed_without_filler
    if filler_count < 0:
        raise ValueError("target prefix is too short for the fixed case pieces")
    filler = deterministic_natural_filler_ids(
        tokenizer, seed=base.seed, token_count=filler_count
    )
    # Preserve the same immediate repetition cue as the completed stress grid.
    extended_bridge = filler + base.bridge_ids
    request_ids = base.source_prefix_ids + span_ids + extended_bridge + span_ids
    display = tokenizer.decode(
        request_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    case = replace(
        base,
        case_id=(
            f"s{base.seed}-within-frontier-N{target_prefix_length}-L{span_length}"
        ),
        span_length=span_length,
        span_ids=span_ids,
        source_input_ids=request_ids,
        target_input_ids=request_ids,
        target_span_start=target_prefix_length,
        bridge_ids=extended_bridge,
        source_display_text=display,
        target_display_text=display,
        span_display_text=tokenizer.decode(
            span_ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        ),
    )
    validate_frontier_case(case, target_prefix_length=target_prefix_length)
    protocol = {
        "version": PROTOCOL_VERSION,
        "target_prefix_length_exact_N": target_prefix_length,
        "source_span_start": case.source_span_start,
        "target_span_start": case.target_span_start,
        "source_target_distance": case.target_span_start - case.source_span_start,
        "filler_protocol": FILLER_PROTOCOL_VERSION,
        "filler_tokens": filler_count,
        "filler_token_ids_sha256": canonical_sha256(list(filler)),
        "original_bridge_tokens": len(base.bridge_ids),
        "extended_bridge_tokens": len(extended_bridge),
        "extended_bridge_token_ids_sha256": canonical_sha256(
            list(extended_bridge)
        ),
        "span_token_ids_sha256": canonical_sha256(list(span_ids)),
        "canonical_parent_span_length": CANONICAL_PARENT_LENGTH,
        "canonical_parent_span_token_ids_sha256": canonical_sha256(
            list(base.span_ids)
        ),
        "span_is_exact_prefix_of_frozen_parent": True,
        "assembly": (
            "source_prefix + truncated_canonical_span + deterministic_natural_filler "
            "+ original_request_bridge + identical_truncated_canonical_span"
        ),
    }
    return case, protocol


def validate_frontier_case(
    case: TokenCase, *, target_prefix_length: int = TARGET_PREFIX_LENGTH
) -> None:
    """Audit invariants without widening the frozen case generator's L grid."""

    if case.relation is not PrefixRelation.WITHIN_REQUEST:
        raise ValueError("frontier case must be same-request")
    if case.span_length not in DEFAULT_LENGTHS:
        raise ValueError("frontier case has an unregistered span length")
    if len(case.span_ids) != case.span_length:
        raise ValueError("span length and token IDs disagree")
    if case.source_input_ids != case.target_input_ids:
        raise ValueError("same-request source and target sequences differ")
    if len(case.target_prefix_ids) != target_prefix_length:
        raise ValueError("target prefix is not exactly the registered N")
    source_slice = case.source_input_ids[
        case.source_span_start : case.source_span_start + case.span_length
    ]
    target_slice = case.target_input_ids[
        case.target_span_start : case.target_span_start + case.span_length
    ]
    if source_slice != case.span_ids or target_slice != case.span_ids:
        raise ValueError("source/target span IDs are not exactly identical")
    expected = (
        case.source_prefix_ids + case.span_ids + case.bridge_ids + case.span_ids
    )
    if case.source_input_ids != expected:
        raise ValueError("frontier request assembly is inconsistent")
    expected_target_start = (
        case.source_span_start + case.span_length + len(case.bridge_ids)
    )
    if case.target_span_start != expected_target_start:
        raise ValueError("target start is inconsistent with assembly")
    if case.source_position_offset != 0 or case.target_position_offset != 0:
        raise ValueError("frontier experiment uses one unshifted coordinate system")


def run_teacher_forced_gold_path(
    model: Any,
    case: TokenCase,
    quality_payload: dict[str, Any],
    *,
    device: torch.device,
) -> dict[str, Any]:
    """Reconstruct both histories and compare along the same PF gold path."""

    gold_token_ids = quality_payload["greedy_continuation_vs_pf"][
        "gold_token_ids"
    ]
    if len(gold_token_ids) != max(HORIZONS):
        raise RuntimeError("full E2 payload lacks its 64-token PF gold path")
    states = build_exact_states(model, case, device=device)
    gold_pf = states["gold_pf"]
    tx = execute_tx_b1_at_positions(
        model,
        source_cache=states["source_cache"],
        candidate_prefix_cache=states["target_prefix_cache"],
        source_start=case.source_span_start,
        span_ids=case.span_ids,
        source_positions=case.source_span_positions,
        target_positions=case.target_span_positions,
        device=device,
    )
    continuation_ids = torch.tensor(
        [gold_token_ids], device=device, dtype=torch.long
    )
    start_position = case.target_span_start + case.span_length
    logical_positions = torch.arange(
        start_position,
        start_position + len(gold_token_ids),
        device=device,
        dtype=torch.long,
    )
    gold_teacher = run_forward(
        model,
        continuation_ids,
        logical_positions=logical_positions,
        cache=clone_dynamic_cache(gold_pf.past_key_values),
    )
    candidate_teacher = run_forward(
        model,
        continuation_ids,
        logical_positions=logical_positions,
        cache=clone_dynamic_cache(tx.past_key_values),
    )
    return {
        "schema_version": DIAGNOSTIC_SCHEMA_VERSION,
        "protocol": (
            "Reconstruct PF-gold and TX-B1 post-span caches, then feed both the "
            "same 64 token IDs selected by the PF greedy path in one parallel "
            "teacher-forced chunk. Step h is measured after consuming h fixed "
            "gold tokens; this is open-loop and distinct from greedy EM."
        ),
        "closed_loop_generation": False,
        "steps": len(gold_token_ids),
        "gold_path_token_ids_sha256": canonical_sha256(gold_token_ids),
        "metrics": sequence_logits_metrics(
            candidate_teacher.logits,
            gold_teacher.logits,
            horizons=HORIZONS,
        ),
    }


def bootstrap_mean(values: Sequence[float], *, rng: np.random.Generator) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise ValueError("cannot summarize an empty metric")
    samples = rng.choice(
        array, size=(BOOTSTRAP_RESAMPLES, array.size), replace=True
    ).mean(axis=1)
    return {
        "n_seeds": int(array.size),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "min": float(array.min()),
        "max": float(array.max()),
        "bootstrap_seed_level_mean_ci95_low": float(np.quantile(samples, 0.025)),
        "bootstrap_seed_level_mean_ci95_high": float(np.quantile(samples, 0.975)),
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
    }


def load_e1_latency(path: Path) -> tuple[dict[int, dict[str, Any]], str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows: dict[int, dict[str, Any]] = {}
    for case in payload.get("cases", []):
        length = int(case.get("span_length", -1))
        if int(case.get("n", -1)) != TARGET_PREFIX_LENGTH or length not in DEFAULT_LENGTHS:
            continue
        pf = case["summary"]["pf"]["metrics"]["execution_only_cuda_ms"]
        tx = case["summary"]["tx_b1"]["metrics"]["execution_only_cuda_ms"]
        rows[length] = {
            "source_case_key": case["case_key"],
            "timing_scope": "execution_only_cuda_ms",
            "pf_median_ms": float(pf["median"]),
            "pf_bootstrap_median_ci95": [
                float(pf["bootstrap_median_ci95_low"]),
                float(pf["bootstrap_median_ci95_high"]),
            ],
            "tx_b1_median_ms": float(tx["median"]),
            "tx_b1_bootstrap_median_ci95": [
                float(tx["bootstrap_median_ci95_low"]),
                float(tx["bootstrap_median_ci95_high"]),
            ],
            "pf_over_tx_b1_speedup": float(pf["median"] / tx["median"]),
            "tx_b1_faster_than_pf": bool(tx["median"] < pf["median"]),
            "e1_measurement_samples_per_method": int(pf["count"]),
        }
    missing = sorted(set(DEFAULT_LENGTHS) - set(rows))
    if missing:
        raise RuntimeError(f"E1 join lacks registered frontier lengths: {missing}")
    return rows, canonicalized_sha256_file(path)


def summarize_groups(
    payloads: Sequence[dict[str, Any]],
    *,
    e1_rows: dict[int, dict[str, Any]],
    e1_path: Path,
    e1_sha256: str,
) -> list[dict[str, Any]]:
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for payload in payloads:
        grouped[int(payload["span_length"])].append(payload)
    rows = []
    for length in DEFAULT_LENGTHS:
        group = sorted(grouped.get(length, []), key=lambda item: int(item["seed"]))
        if not group:
            continue
        rng = np.random.default_rng(BOOTSTRAP_SEED + length)
        values: dict[str, list[float]] = defaultdict(list)
        for payload in group:
            immediate = payload["immediate_logits_vs_pf"]
            cache = payload["cache_quality_vs_pf"]["mapped_L_minus_1"]["maxima"]
            greedy = payload["greedy_continuation_vs_pf"]
            teacher = payload["teacher_forced_gold_path"]["metrics"][
                "horizon_aggregates"
            ]["64"]
            values["mapped_key_relative_l2_max"].append(
                float(cache["max_key_relative_l2"])
            )
            values["mapped_value_relative_l2_max"].append(
                float(cache["max_value_relative_l2"])
            )
            values["immediate_kl_nats"].append(float(immediate["kl_nats"]))
            values["immediate_total_variation"].append(
                float(immediate["total_variation"])
            )
            values["immediate_logits_relative_l2"].append(
                float(immediate["candidate_vs_gold_tensor"]["relative_l2"])
            )
            values["immediate_top1_agreement"].append(
                float(immediate["top1_agreement"])
            )
            values["greedy_exact_match_64"].append(
                float(greedy["exact_match"]["64"])
            )
            for name in (
                "kl_nats",
                "js_nats",
                "total_variation",
                "logits_relative_l2",
                "top1_agreement",
                "top5_set_agreement",
            ):
                values[f"teacher_64_step_{name}_mean"].append(
                    float(teacher[name]["mean"])
                )
        summarized = {
            name: bootstrap_mean(metric_values, rng=rng)
            for name, metric_values in sorted(values.items())
        }
        quality_pass = bool(
            summarized["immediate_top1_agreement"]["mean"]
            >= QUALITY_GATE["immediate_top1_agreement_mean_min"]
            and summarized["greedy_exact_match_64"]["mean"]
            >= QUALITY_GATE["greedy_exact_match_64_mean_min"]
        )
        latency = e1_rows[length]
        rows.append(
            {
                "target_prefix_length_N": TARGET_PREFIX_LENGTH,
                "span_length": length,
                "seeds": [int(payload["seed"]) for payload in group],
                "n_seeds": len(group),
                "metrics": summarized,
                "pre_registered_quality_gate": {
                    "thresholds": QUALITY_GATE,
                    "pass": quality_pass,
                    "evaluated_on_seed_means": True,
                },
                "e1_latency_join": {
                    **latency,
                    "source_artifact": str(e1_path),
                    "source_artifact_sha256": e1_sha256,
                    "join_keys": {"N": TARGET_PREFIX_LENGTH, "L": length},
                    "same_model_runtime_and_primitive_but_not_same_token_content": True,
                },
                "matched_quality_and_speed_gate": bool(
                    quality_pass and latency["tx_b1_faster_than_pf"]
                ),
            }
        )
    return rows


def write_summary(
    output_root: Path,
    *,
    run_fingerprint: str,
    plan: Sequence[tuple[TokenCase, dict[str, Any]]],
    e1_rows: dict[int, dict[str, Any]],
    e1_path: Path,
    e1_sha256: str,
) -> dict[str, Any]:
    completed = []
    artifacts = []
    failures = []
    for case, _ in plan:
        path = output_root / "cases" / f"{case.case_id}.json"
        failure_path = output_root / "failures" / f"{case.case_id}.json"
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("run_fingerprint") == run_fingerprint:
                completed.append(payload)
                artifacts.append(
                    {
                        "case_id": case.case_id,
                        "path": str(path),
                        "sha256": canonicalized_sha256_file(path),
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
    group_rows = summarize_groups(
        completed,
        e1_rows=e1_rows,
        e1_path=e1_path,
        e1_sha256=e1_sha256,
    )
    summary = {
        "schema_version": SCHEMA_VERSION,
        "run_fingerprint": run_fingerprint,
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
        "quality_gate": QUALITY_GATE,
        "group_rows": group_rows,
        "matched_quality_and_speed_qualifying_lengths": [
            row["span_length"]
            for row in group_rows
            if row["matched_quality_and_speed_gate"]
        ],
    }
    atomic_write_json(output_root / "summary.json", summary)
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
        "--e1-result",
        type=Path,
        default=Path(
            "results/raw/remote/e1/"
            "oracle_break_even_n8192_seed20260720_with_peak.json"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("results/raw/remote/e2/frontier_refinement_v1"),
    )
    parser.add_argument("--seeds", default="11,23,47")
    parser.add_argument("--lengths", default="320,384,448")
    parser.add_argument("--max-cases", type=int)
    parser.add_argument(
        "--resume", action=argparse.BooleanOptionalAction, default=True
    )
    args = parser.parse_args()

    seeds = parse_int_csv(args.seeds, allowed=DEFAULT_SEEDS, name="seeds")
    lengths = parse_int_csv(args.lengths, allowed=DEFAULT_LENGTHS, name="lengths")
    if args.max_cases is not None and args.max_cases < 1:
        raise ValueError("max-cases must be positive")
    e0 = load_and_validate_e0(args.e0_result)
    e1_rows, e1_sha256 = load_e1_latency(args.e1_result)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if transformers.__version__ != "5.14.1":
        raise RuntimeError("frontier refinement requires transformers 5.14.1")
    device = torch.device(str(config["runtime_device_with_cuda_visible_devices"]))
    if (
        device.type != "cuda"
        or not torch.cuda.is_available()
        or torch.cuda.device_count() != 1
    ):
        raise RuntimeError("run through GPU guard with exactly one visible CUDA GPU")

    model_path = args.model_root / str(config["model_revision"])
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=bool(config["trust_remote_code"]),
    )
    bases = {
        case.seed: case
        for case in iter_token_cases(
            tokenizer,
            seeds=seeds,
            span_lengths=(CANONICAL_PARENT_LENGTH,),
        )
        if case.relation is PrefixRelation.WITHIN_REQUEST
    }
    full_plan = [
        build_frontier_case(bases[seed], tokenizer, span_length=length)
        for seed in seeds
        for length in lengths
    ]
    plan = full_plan[: args.max_cases] if args.max_cases is not None else full_plan
    if not plan:
        raise RuntimeError("selected frontier plan is empty")

    fingerprint_payload = {
        "schema_version": SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "script_sha256": canonicalized_sha256_file(Path(__file__)),
        "full_driver_sha256": canonicalized_sha256_file(
            PROJECT_ROOT / "experiments" / "e2_transplant_quality_full.py"
        ),
        "teacher_diagnostic_sha256": canonicalized_sha256_file(
            PROJECT_ROOT / "experiments" / "e2_teacher_forced_diagnostic.py"
        ),
        "matched_stress_helper_sha256": canonicalized_sha256_file(
            PROJECT_ROOT / "experiments" / "e2_matched_context_stress.py"
        ),
        "config_sha256": canonicalized_sha256_file(args.config),
        "e0_sha256": canonicalized_sha256_file(args.e0_result),
        "e1_sha256": e1_sha256,
        "e1_path": str(args.e1_result),
        "model_revision": config["model_revision"],
        "tokenizer_revision": config["tokenizer_revision"],
        "seeds": list(seeds),
        "lengths": list(lengths),
        "target_prefix_length_N": TARGET_PREFIX_LENGTH,
        "horizons": list(HORIZONS),
        "teacher_forced_steps": 64,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "quality_gate": QUALITY_GATE,
        "max_cases": args.max_cases,
        "case_ids": [case.case_id for case, _ in plan],
    }
    run_fingerprint = canonical_sha256(fingerprint_payload)
    manifest_path = args.output_root / "manifest.json"
    manifest = {
        **fingerprint_payload,
        "run_fingerprint": run_fingerprint,
        "created_at": utc_now(),
        "host": platform.node(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "visible_gpu": torch.cuda.get_device_name(device),
        "planned_cases": len(plan),
        "append_only_new_result_directory": True,
        "frozen_v1_results_not_modified": True,
        "oracle_address": True,
        "no_repair_selector_gate_or_training": True,
        "primary_gold": "target-prefix PF at exact N=8192",
    }
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("run_fingerprint") != run_fingerprint:
            raise RuntimeError("resume fingerprint mismatch; use a fresh output root")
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
    maximum_position = int(model.config.max_position_embeddings)

    failures = []
    with torch.inference_mode():
        for index, (case, protocol) in enumerate(plan, start=1):
            case_path = args.output_root / "cases" / f"{case.case_id}.json"
            if case_path.exists():
                payload = json.loads(case_path.read_text(encoding="utf-8"))
                if args.resume and payload.get("run_fingerprint") == run_fingerprint:
                    print(
                        json.dumps({"case": case.case_id, "action": "resume-skip"}),
                        flush=True,
                    )
                    continue
                raise RuntimeError(f"case artifact already exists: {case_path}")
            required_position = (
                case.target_span_start + case.span_length + max(HORIZONS)
            )
            if required_position >= maximum_position:
                raise RuntimeError(
                    f"{case.case_id} requires position {required_position}, "
                    f"model maximum is {maximum_position}"
                )
            try:
                payload = run_case(
                    model,
                    case,
                    device=device,
                    e0=e0,
                    horizons=HORIZONS,
                    run_fingerprint=run_fingerprint,
                    enable_repeated_graft_scan=False,
                )
                payload["schema_version"] = SCHEMA_VERSION
                payload["frontier_refinement"] = protocol
                payload["teacher_forced_gold_path"] = run_teacher_forced_gold_path(
                    model, case, payload, device=device
                )
                atomic_write_json(case_path, payload)
                print(
                    json.dumps(
                        {
                            "case": case.case_id,
                            "action": "complete",
                            "index": index,
                            "planned": len(plan),
                            "top1": payload["immediate_logits_vs_pf"][
                                "top1_agreement"
                            ],
                            "em64": payload["greedy_continuation_vs_pf"][
                                "exact_match"
                            ]["64"],
                            "teacher_top1_64_mean": payload[
                                "teacher_forced_gold_path"
                            ]["metrics"]["horizon_aggregates"]["64"][
                                "top1_agreement"
                            ]["mean"],
                        }
                    ),
                    flush=True,
                )
            except Exception as error:  # noqa: BLE001
                failure = {
                    "schema_version": SCHEMA_VERSION,
                    "status": "failed",
                    "run_fingerprint": run_fingerprint,
                    "case_id": case.case_id,
                    "failed_at": utc_now(),
                    "exception_type": type(error).__name__,
                    "exception_message": str(error),
                    "traceback": traceback.format_exc(),
                    "frontier_refinement": protocol,
                }
                atomic_write_json(
                    args.output_root / "failures" / f"{case.case_id}.json",
                    failure,
                )
                failures.append(failure)
                print(json.dumps(failure), file=sys.stderr, flush=True)
            write_summary(
                args.output_root,
                run_fingerprint=run_fingerprint,
                plan=plan,
                e1_rows=e1_rows,
                e1_path=args.e1_result,
                e1_sha256=e1_sha256,
            )

    torch.cuda.synchronize(device)
    summary = write_summary(
        args.output_root,
        run_fingerprint=run_fingerprint,
        plan=plan,
        e1_rows=e1_rows,
        e1_path=args.e1_result,
        e1_sha256=e1_sha256,
    )
    print(
        json.dumps(
            {
                "status": summary["status"],
                "output_root": str(args.output_root),
                "summary_sha256": canonicalized_sha256_file(args.output_root / "summary.json"),
                "qualifying_lengths": summary[
                    "matched_quality_and_speed_qualifying_lengths"
                ],
                "failures_this_attempt": len(failures),
            }
        ),
        flush=True,
    )
    if failures:
        raise RuntimeError(f"{len(failures)} frontier case(s) failed")


if __name__ == "__main__":
    main()
