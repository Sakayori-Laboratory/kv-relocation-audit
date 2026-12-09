#!/usr/bin/env python3
"""Second-architecture replication of matched-context TX-B1 quality.

This driver is intentionally narrower than the primary Qwen2 E2 sweep.  It
evaluates the frozen SmolLM2/Llama checkpoint at the preregistered stress-span
lengths and records both closed-loop greedy agreement and an open-loop,
gold-token teacher-forced 64-step distribution trace.  The same target-prefix
parallel forward (PF) remains gold.

The driver never extrapolates beyond ``max_position_embeddings``.  Requested
infeasible cells are materialized as explicit ``skipped`` artifacts, and an
automatically derived maximum legal N is included so the long-context regime
can still be tested without silently truncating any token sequence.
"""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import hashlib
import json
import os
import platform
import sys
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import transformers
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from direct_kv.cases import PrefixRelation, TokenCase, iter_token_cases  # noqa: E402
from direct_kv.hf_qwen import cache_sequence_length, clone_dynamic_cache  # noqa: E402
from direct_kv.hf_rope import (  # noqa: E402
    rotary_family,
    transplant_rope_cache_segment,
)
from e2_matched_context_stress import (  # noqa: E402
    FILLER_PROTOCOL_VERSION,
    build_stress_case,
)
from e2_teacher_forced_diagnostic import sequence_logits_metrics  # noqa: E402
from e2_transplant_quality import (  # noqa: E402
    add_e0_context,
    cache_region_metrics,
    greedy_continuation,
    load_and_validate_e0,
    logits_metrics,
    sha256_file,
)


SCHEMA_VERSION = "e2-second-model-matched-v1"
DEFAULT_SEEDS = (11, 23, 47)
DEFAULT_N_VALUES = (2048, 8192)
DEFAULT_L_VALUES = (128, 256, 512)
HORIZONS = (1, 4, 16, 64)
CONTINUATION_TOKENS = max(HORIZONS)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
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
    finally:
        if temporary.exists():
            temporary.unlink()


def parse_positive_int_csv(raw: str, *, name: str) -> tuple[int, ...]:
    try:
        values = tuple(int(piece.strip()) for piece in raw.split(",") if piece.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"{name} must be comma-separated integers"
        ) from error
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError(f"{name} must contain positive integers")
    if len(values) != len(set(values)):
        raise argparse.ArgumentTypeError(f"{name} values must be unique")
    return values


def run_forward(
    model: Any,
    input_ids: torch.Tensor,
    *,
    logical_positions: torch.Tensor,
    cache: DynamicCache | None = None,
) -> Any:
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("second-model E2 supports batch size one")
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
        return_dict=True,
    )
    if cache_sequence_length(output.past_key_values) != past_length + new_length:
        raise AssertionError("cache length mismatch")
    if not torch.isfinite(output.logits).all():
        raise AssertionError("non-finite logits")
    return output


def execute_tx_b1(
    model: Any,
    case: TokenCase,
    *,
    device: torch.device,
    target_prefix_cache: DynamicCache,
) -> Any:
    mapped = transplant_rope_cache_segment(
        model,
        target_prefix_cache,
        target_prefix_cache,
        case.source_span_start,
        case.source_span_start + case.span_length - 1,
        source_positions=case.source_span_positions[:-1],
        target_positions=case.target_span_positions[:-1],
    )
    return run_forward(
        model,
        torch.tensor([[case.span_ids[-1]]], device=device, dtype=torch.long),
        logical_positions=torch.tensor(
            [case.target_span_positions[-1]], device=device, dtype=torch.long
        ),
        cache=mapped,
    )


def context_requirement(
    *, target_prefix_length: int, span_length: int, continuation_tokens: int
) -> dict[str, int]:
    total_positions = target_prefix_length + span_length + continuation_tokens
    return {
        "target_prefix_tokens_N": target_prefix_length,
        "span_tokens_L": span_length,
        "teacher_forced_continuation_tokens_H": continuation_tokens,
        "required_total_positions_N_plus_L_plus_H": total_positions,
        "maximum_position_id_N_plus_L_plus_H_minus_1": total_positions - 1,
    }


def closed_loop_metrics(
    candidate: Sequence[int],
    gold: Sequence[int],
    *,
    horizons: Sequence[int] = HORIZONS,
) -> dict[str, Any]:
    if len(candidate) != len(gold) or not horizons or max(horizons) > len(gold):
        raise ValueError("closed-loop sequences do not cover every requested horizon")
    agreements = [left == right for left, right in zip(candidate, gold, strict=True)]
    first_mismatch = next(
        (index for index, agreement in enumerate(agreements) if not agreement), None
    )
    return {
        "horizons": list(horizons),
        "fixed_horizon_ignores_eos_stop": True,
        "candidate_token_ids": list(candidate),
        "gold_token_ids": list(gold),
        "exact_match": {
            str(horizon): float(list(candidate[:horizon]) == list(gold[:horizon]))
            for horizon in horizons
        },
        "token_agreement_rate": float(sum(agreements) / len(agreements)),
        "first_mismatch_zero_based": first_mismatch,
    }


def run_case(
    model: Any,
    case: TokenCase,
    *,
    device: torch.device,
    e0: dict[str, Any],
    protocol: dict[str, Any],
    run_fingerprint: str,
) -> dict[str, Any]:
    target_prefix = torch.tensor(
        [case.target_prefix_ids], device=device, dtype=torch.long
    )
    prefix_positions = torch.arange(
        case.target_position_offset,
        case.target_position_offset + case.target_span_start,
        device=device,
        dtype=torch.long,
    )
    target_prefix_output = run_forward(
        model, target_prefix, logical_positions=prefix_positions
    )
    target_prefix_cache = target_prefix_output.past_key_values

    span_ids = torch.tensor([case.span_ids], device=device, dtype=torch.long)
    span_positions = torch.tensor(
        case.target_span_positions, device=device, dtype=torch.long
    )
    gold_pf = run_forward(
        model,
        span_ids,
        logical_positions=span_positions,
        cache=clone_dynamic_cache(target_prefix_cache),
    )
    tx = execute_tx_b1(
        model,
        case,
        device=device,
        target_prefix_cache=target_prefix_cache,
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

    gold_tokens = greedy_continuation(
        model,
        gold_pf.logits[:, -1, :],
        gold_pf.past_key_values,
        target_position_offset=case.target_position_offset,
        device=device,
        horizon=CONTINUATION_TOKENS,
    )
    candidate_tokens = greedy_continuation(
        model,
        tx.logits[:, -1, :],
        tx.past_key_values,
        target_position_offset=case.target_position_offset,
        device=device,
        horizon=CONTINUATION_TOKENS,
    )

    continuation_ids = torch.tensor([gold_tokens], device=device, dtype=torch.long)
    continuation_start = case.target_span_start + case.span_length
    continuation_positions = torch.arange(
        case.target_position_offset + continuation_start,
        case.target_position_offset + continuation_start + CONTINUATION_TOKENS,
        device=device,
        dtype=torch.long,
    )
    gold_teacher = run_forward(
        model,
        continuation_ids,
        logical_positions=continuation_positions,
        cache=clone_dynamic_cache(gold_pf.past_key_values),
    )
    candidate_teacher = run_forward(
        model,
        continuation_ids,
        logical_positions=continuation_positions,
        cache=clone_dynamic_cache(tx.past_key_values),
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "run_fingerprint": run_fingerprint,
        "case_id": case.case_id,
        "seed": case.seed,
        "relation": case.relation.value,
        "span_length": case.span_length,
        "target_prefix_length_N": case.target_span_start,
        "source_target_distance": case.target_span_start - case.source_span_start,
        "oracle_address": True,
        "primary_gold": "target-prefix parallel forward over all L copied tokens",
        "tx_b1": "position-map source KV for L-1 and forward copied boundary token once",
        "matched_context_stress": protocol,
        "context_requirement": context_requirement(
            target_prefix_length=case.target_span_start,
            span_length=case.span_length,
            continuation_tokens=CONTINUATION_TOKENS,
        ),
        "token_hashes": {
            "target_prefix": canonical_sha256(list(case.target_prefix_ids)),
            "span": canonical_sha256(list(case.span_ids)),
            "gold_continuation": canonical_sha256(gold_tokens),
        },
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
        "greedy_continuation_vs_pf": closed_loop_metrics(
            candidate_tokens, gold_tokens, horizons=HORIZONS
        ),
        "teacher_forced_gold_path_vs_pf": {
            "protocol": (
                "Both PF and TX-B1 caches consume the identical 64 token IDs "
                "selected by the PF greedy path in one parallel chunk."
            ),
            "closed_loop_generation": False,
            "metrics": sequence_logits_metrics(
                candidate_teacher.logits, gold_teacher.logits, horizons=HORIZONS
            ),
        },
        "completed_at": utc_now(),
    }


def aggregate(payloads: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for payload in payloads:
        groups[(payload["target_prefix_length_N"], payload["span_length"])].append(
            payload
        )
    rows = []
    for (n_value, length), group in sorted(groups.items()):
        values: dict[str, list[float]] = defaultdict(list)
        for payload in group:
            immediate = payload["immediate_logits_vs_pf"]
            values["immediate_kl_nats"].append(float(immediate["kl_nats"]))
            values["immediate_total_variation"].append(
                float(immediate["total_variation"])
            )
            values["immediate_top1_agreement"].append(
                float(immediate["top1_agreement"])
            )
            closed = payload["greedy_continuation_vs_pf"]["exact_match"]
            teacher = payload["teacher_forced_gold_path_vs_pf"]["metrics"][
                "horizon_aggregates"
            ]
            for horizon in HORIZONS:
                key = str(horizon)
                values[f"greedy_exact_match_{horizon}"].append(float(closed[key]))
                values[f"tf_mean_kl_{horizon}"].append(
                    float(teacher[key]["kl_nats"]["mean"])
                )
                values[f"tf_mean_tv_{horizon}"].append(
                    float(teacher[key]["total_variation"]["mean"])
                )
                values[f"tf_top1_rate_{horizon}"].append(
                    float(teacher[key]["top1_agreement"]["mean"])
                )
        row: dict[str, Any] = {
            "target_prefix_length_N": n_value,
            "span_length": length,
            "n_seeds": len(group),
        }
        for name, samples in values.items():
            row[name] = {
                "mean": float(np.mean(samples)),
                "median": float(np.median(samples)),
                "min": float(np.min(samples)),
                "max": float(np.max(samples)),
                "samples": samples,
            }
        rows.append(row)
    return rows


def write_summary(
    output_root: Path,
    *,
    run_fingerprint: str,
    case_ids: Sequence[str],
) -> dict[str, Any]:
    completed = []
    skipped = []
    failures = []
    artifacts = []
    for case_id in case_ids:
        path = output_root / "cases" / f"{case_id}.json"
        failure_path = output_root / "failures" / f"{case_id}.json"
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("run_fingerprint") == run_fingerprint:
                if payload.get("status") == "complete":
                    completed.append(payload)
                elif payload.get("status") == "skipped":
                    skipped.append(payload)
                artifacts.append(
                    {
                        "case_id": case_id,
                        "path": str(path),
                        "sha256": canonicalized_sha256_file(path),
                        "status": payload.get("status"),
                    }
                )
        if failure_path.exists() and not path.exists():
            failures.append(
                {
                    "case_id": case_id,
                    "path": str(failure_path),
                    "sha256": canonicalized_sha256_file(failure_path),
                }
            )
    accounted = len(completed) + len(skipped)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "run_fingerprint": run_fingerprint,
        "updated_at": utc_now(),
        "status": (
            "complete"
            if accounted == len(case_ids) and not failures
            else "partial_with_failures" if failures else "partial"
        ),
        "planned_cases": len(case_ids),
        "completed_cases": len(completed),
        "skipped_window_infeasible_cases": len(skipped),
        "failed_cases": len(failures),
        "case_artifacts": artifacts,
        "unresolved_failures": failures,
        "raw_group_summary": aggregate(completed),
    }
    atomic_write_json(output_root / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/models/smollm2-1.7b-base.yaml"),
    )
    parser.add_argument(
        "--model-root",
        type=Path,
        default=Path("artifacts/models/smollm2-1.7b-base"),
    )
    parser.add_argument(
        "--e0-result",
        type=Path,
        default=Path("results/raw/remote/e0/smollm2_e0_correctness_v2.json"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("results/raw/remote/e2/second_model_smollm2_v1"),
    )
    parser.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    parser.add_argument("--n-values", default=",".join(map(str, DEFAULT_N_VALUES)))
    parser.add_argument("--l-values", default=",".join(map(str, DEFAULT_L_VALUES)))
    parser.add_argument(
        "--include-auto-max-legal-n", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--max-cases", type=int)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    if transformers.__version__ != "5.14.1":
        raise RuntimeError("second-model replication requires transformers 5.14.1")
    seeds = parse_positive_int_csv(args.seeds, name="seeds")
    requested_n_values = parse_positive_int_csv(args.n_values, name="n-values")
    lengths = parse_positive_int_csv(args.l_values, name="l-values")
    if any(length not in DEFAULT_L_VALUES for length in lengths):
        raise ValueError(f"l-values must be selected from {DEFAULT_L_VALUES}")
    if args.max_cases is not None and args.max_cases < 1:
        raise ValueError("max-cases must be positive")

    e0 = load_and_validate_e0(args.e0_result)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if e0.get("model", {}).get("revision") != config["model_revision"]:
        raise RuntimeError("E0 result revision does not match second-model config")
    if config["torch_dtype"] != "bfloat16" or config["attention_implementation"] != "eager":
        raise RuntimeError("replication is pinned to BF16 eager attention")
    device = torch.device(str(config["runtime_device_with_cuda_visible_devices"]))
    if device.type != "cuda" or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("run through GPU guard with exactly one visible CUDA device")

    model_path = args.model_root / str(config["model_revision"])
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=bool(config["trust_remote_code"]),
    )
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
    family = rotary_family(model)
    maximum_positions = int(model.config.max_position_embeddings)
    auto_max_n = maximum_positions - max(lengths) - CONTINUATION_TOKENS
    if auto_max_n <= 0:
        raise RuntimeError("model context cannot fit the requested maximum span and continuation")
    n_values = tuple(sorted(set(requested_n_values) | ({auto_max_n} if args.include_auto_max_legal_n else set())))

    bases = {
        (case.seed, case.span_length): case
        for case in iter_token_cases(tokenizer, seeds=seeds, span_lengths=lengths)
        if case.relation is PrefixRelation.WITHIN_REQUEST
    }
    plan: list[tuple[TokenCase, dict[str, Any]]] = []
    for seed in seeds:
        for n_value in n_values:
            for length in lengths:
                plan.append(
                    build_stress_case(
                        bases[(seed, length)],
                        tokenizer,
                        target_prefix_length=n_value,
                    )
                )
    if args.max_cases is not None:
        plan = plan[: args.max_cases]
    if not plan:
        raise RuntimeError("empty replication plan")

    fingerprint_payload = {
        "schema_version": SCHEMA_VERSION,
        "script_sha256": canonicalized_sha256_file(Path(__file__)),
        "generic_rope_helper_sha256": canonicalized_sha256_file(
            PROJECT_ROOT / "src" / "direct_kv" / "hf_rope.py"
        ),
        "cache_helper_sha256": canonicalized_sha256_file(
            PROJECT_ROOT / "src" / "direct_kv" / "hf_qwen.py"
        ),
        "case_builder_sha256": canonicalized_sha256_file(
            PROJECT_ROOT / "src" / "direct_kv" / "cases.py"
        ),
        "stress_builder_sha256": canonicalized_sha256_file(
            PROJECT_ROOT / "experiments" / "e2_matched_context_stress.py"
        ),
        "teacher_metric_sha256": canonicalized_sha256_file(
            PROJECT_ROOT / "experiments" / "e2_teacher_forced_diagnostic.py"
        ),
        "config_sha256": canonicalized_sha256_file(args.config),
        "e0_sha256": canonicalized_sha256_file(args.e0_result),
        "model_revision": config["model_revision"],
        "tokenizer_revision": config["tokenizer_revision"],
        "rotary_family": family,
        "seeds": list(seeds),
        "requested_n_values": list(requested_n_values),
        "actual_n_values": list(n_values),
        "l_values": list(lengths),
        "continuation_tokens_H": CONTINUATION_TOKENS,
        "max_position_embeddings": maximum_positions,
        "auto_max_legal_n_for_max_selected_l": auto_max_n,
        "context_length_formula": "N + L + H <= max_position_embeddings",
        "maximum_position_id_formula": "N + L + H - 1",
        "nominal_window_extrapolation_allowed": False,
        "filler_protocol": FILLER_PROTOCOL_VERSION,
        "max_cases": args.max_cases,
        "case_ids": [case.case_id for case, _ in plan],
    }
    run_fingerprint = canonical_sha256(fingerprint_payload)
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
        "model_class": type(model).__name__,
        "planned_cases": len(plan),
        "primary_gold": "target-prefix PF",
        "no_repair_selector_training_or_position_extrapolation": True,
    }
    manifest_path = args.output_root / "manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("run_fingerprint") != run_fingerprint:
            raise RuntimeError("resume fingerprint mismatch; use a new output root")
        manifest = existing
    else:
        atomic_write_json(manifest_path, manifest)

    failures_this_attempt = []
    with torch.inference_mode():
        for index, (case, protocol) in enumerate(plan, start=1):
            case_path = args.output_root / "cases" / f"{case.case_id}.json"
            if case_path.exists():
                existing = json.loads(case_path.read_text(encoding="utf-8"))
                if args.resume and existing.get("run_fingerprint") == run_fingerprint:
                    print(json.dumps({"case": case.case_id, "action": "resume-skip"}), flush=True)
                    continue
                raise RuntimeError(f"case artifact already exists: {case_path}")

            requirement = context_requirement(
                target_prefix_length=case.target_span_start,
                span_length=case.span_length,
                continuation_tokens=CONTINUATION_TOKENS,
            )
            if requirement["required_total_positions_N_plus_L_plus_H"] > maximum_positions:
                skipped = {
                    "schema_version": SCHEMA_VERSION,
                    "status": "skipped",
                    "run_fingerprint": run_fingerprint,
                    "case_id": case.case_id,
                    "seed": case.seed,
                    "span_length": case.span_length,
                    "target_prefix_length_N": case.target_span_start,
                    "reason": "nominal_context_window_infeasible",
                    "quality_failure": False,
                    "position_extrapolation_attempted": False,
                    "max_position_embeddings": maximum_positions,
                    "context_requirement": requirement,
                    "matched_context_stress": protocol,
                    "completed_at": utc_now(),
                }
                atomic_write_json(case_path, skipped)
                print(
                    json.dumps(
                        {"case": case.case_id, "action": "window-infeasible-skip"}
                    ),
                    flush=True,
                )
                continue
            try:
                payload = run_case(
                    model,
                    case,
                    device=device,
                    e0=e0,
                    protocol=protocol,
                    run_fingerprint=run_fingerprint,
                )
                atomic_write_json(case_path, payload)
                print(
                    json.dumps(
                        {
                            "case": case.case_id,
                            "action": "complete",
                            "index": index,
                            "planned": len(plan),
                            "immediate_kl": payload["immediate_logits_vs_pf"]["kl_nats"],
                            "tf64_mean_kl": payload["teacher_forced_gold_path_vs_pf"]["metrics"]["horizon_aggregates"]["64"]["kl_nats"]["mean"],
                        }
                    ),
                    flush=True,
                )
            except Exception as error:
                failure_path = args.output_root / "failures" / f"{case.case_id}.json"
                failure = {
                    "schema_version": SCHEMA_VERSION,
                    "status": "failed",
                    "run_fingerprint": run_fingerprint,
                    "case_id": case.case_id,
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "traceback": traceback.format_exc(),
                    "failed_at": utc_now(),
                }
                atomic_write_json(failure_path, failure)
                failures_this_attempt.append(failure)
                print(json.dumps({"case": case.case_id, "action": "failed", "error": str(error)}), flush=True)

    summary = write_summary(
        args.output_root,
        run_fingerprint=run_fingerprint,
        case_ids=[case.case_id for case, _ in plan],
    )
    print(json.dumps(summary, sort_keys=True), flush=True)
    if failures_this_attempt or summary["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
