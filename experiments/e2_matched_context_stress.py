#!/usr/bin/env python3
"""Matched-context E2 stress grid for the E1 latency break-even regimes.

The target prefix is exactly N tokens.  An exact canonical source span occurs
near the beginning; deterministic natural-language filler lengthens the bridge,
and the same canonical span IDs begin again at physical position N.  This makes
quality directly joinable to E1 at N={2048,8192}, L={128,256,512}.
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
from e2_transplant_quality import load_and_validate_e0, sha256_file  # noqa: E402
from e2_transplant_quality_full import (  # noqa: E402
    SCHEMA_VERSION,
    atomic_write_json,
    canonical_sha256,
    parse_int_csv,
    run_case,
    utc_now,
)


STRESS_SCHEMA_VERSION = "e2-matched-context-stress-v1"
DEFAULT_SEEDS = (11, 23, 47)
DEFAULT_N_VALUES = (2048, 8192)
DEFAULT_L_VALUES = (128, 256, 512)
HORIZONS = (1, 4, 16, 64)
FILLER_PROTOCOL_VERSION = "natural-paragraph-token-stream-v1"


def _encode(tokenizer: Any, text: str) -> list[int]:
    values = tokenizer.encode(text, add_special_tokens=False)
    if hasattr(values, "tolist"):
        values = values.tolist()
    return [int(value) for value in values]


def deterministic_natural_filler_ids(
    tokenizer: Any,
    *,
    seed: int,
    token_count: int,
) -> tuple[int, ...]:
    """Produce exactly token_count IDs from deterministic natural paragraphs."""

    if token_count < 0:
        raise ValueError("token_count must be non-negative")
    output: list[int] = []
    paragraph_index = 0
    places = ("municipal archive", "field station", "navigation office")
    instruments = ("brass gauge", "paper ledger", "optical level", "sealed clock")
    while len(output) < token_count:
        place = places[(seed + paragraph_index) % len(places)]
        instrument = instruments[(seed * 3 + paragraph_index) % len(instruments)]
        paragraph = (
            f"\n\nFiller memorandum {seed}-{paragraph_index} records an ordinary shift at "
            f"the {place}. A technician inspected the {instrument}, compared the "
            "dated checklist with the cabinet inventory, and noted that every "
            "measurement remained within its documented tolerance. Two colleagues "
            "reviewed the note, resolved a minor scheduling question, and filed the "
            "signed page in chronological order. This deterministic background text "
            "does not alter the exact archival passage requested after the bridge."
        )
        encoded = _encode(tokenizer, paragraph)
        if not encoded:
            raise RuntimeError("tokenizer produced an empty filler paragraph")
        output.extend(encoded)
        paragraph_index += 1
    return tuple(output[:token_count])


def build_stress_case(
    base: TokenCase,
    tokenizer: Any,
    *,
    target_prefix_length: int,
) -> tuple[TokenCase, dict[str, Any]]:
    if base.relation is not PrefixRelation.WITHIN_REQUEST:
        raise ValueError("stress construction requires a within-request base case")
    fixed_without_filler = (
        base.source_span_start + base.span_length + len(base.bridge_ids)
    )
    filler_count = target_prefix_length - fixed_without_filler
    if filler_count < 0:
        raise ValueError(
            f"N={target_prefix_length} is too short for fixed source/span/bridge "
            f"length {fixed_without_filler}"
        )
    filler = deterministic_natural_filler_ids(
        tokenizer, seed=base.seed, token_count=filler_count
    )
    # Put the ordinary filler before the original request bridge so the same
    # natural repetition cue remains the immediate local target context.
    extended_bridge = filler + base.bridge_ids
    source_prefix = base.source_prefix_ids
    request_ids = source_prefix + base.span_ids + extended_bridge + base.span_ids
    case = replace(
        base,
        case_id=(
            f"s{base.seed}-within-stress-N{target_prefix_length}-L{base.span_length}"
        ),
        source_input_ids=request_ids,
        target_input_ids=request_ids,
        target_span_start=target_prefix_length,
        bridge_ids=extended_bridge,
        source_display_text=tokenizer.decode(
            request_ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        ),
        target_display_text=tokenizer.decode(
            request_ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        ),
    )
    case.validate()
    if len(case.target_prefix_ids) != target_prefix_length:
        raise AssertionError("stress target prefix is not exactly N tokens")
    if case.source_input_ids[
        case.source_span_start : case.source_span_start + case.span_length
    ] != case.span_ids:
        raise AssertionError("source canonical span IDs changed")
    if case.target_input_ids[
        case.target_span_start : case.target_span_start + case.span_length
    ] != case.span_ids:
        raise AssertionError("target canonical span IDs changed")
    protocol = {
        "version": FILLER_PROTOCOL_VERSION,
        "target_prefix_length_exact_N": target_prefix_length,
        "source_span_start": case.source_span_start,
        "target_span_start": case.target_span_start,
        "source_target_distance": case.target_span_start - case.source_span_start,
        "filler_tokens": filler_count,
        "filler_token_ids_sha256": canonical_sha256(list(filler)),
        "original_bridge_tokens": len(base.bridge_ids),
        "extended_bridge_tokens": len(extended_bridge),
        "extended_bridge_token_ids_sha256": canonical_sha256(list(extended_bridge)),
        "span_token_ids_sha256": canonical_sha256(list(case.span_ids)),
        "assembly": (
            "source_prefix + canonical_span + deterministic_natural_filler + "
            "original_request_bridge + identical_canonical_span"
        ),
        "natural_filler_encoded_as_independent_numbered_paragraphs": True,
    }
    return case, protocol


def raw_group_summary(payloads: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for payload in payloads:
        groups[(
            int(payload["matched_context_stress"]["target_prefix_length_exact_N"]),
            int(payload["span_length"]),
        )].append(payload)
    rows = []
    for (n_value, length), group in sorted(groups.items()):
        metrics: dict[str, list[float]] = defaultdict(list)
        for payload in group:
            immediate = payload["immediate_logits_vs_pf"]
            cache = payload["cache_quality_vs_pf"]
            exact = payload["greedy_continuation_vs_pf"]["exact_match"]
            metrics["kl_nats"].append(float(immediate["kl_nats"]))
            metrics["total_variation"].append(float(immediate["total_variation"]))
            metrics["logits_relative_l2"].append(
                float(immediate["candidate_vs_gold_tensor"]["relative_l2"])
            )
            metrics["top1_agreement"].append(float(immediate["top1_agreement"]))
            metrics["mapped_key_relative_l2_max"].append(
                float(cache["mapped_L_minus_1"]["maxima"]["max_key_relative_l2"])
            )
            metrics["mapped_value_relative_l2_max"].append(
                float(cache["mapped_L_minus_1"]["maxima"]["max_value_relative_l2"])
            )
            for horizon, value in exact.items():
                metrics[f"greedy_exact_match_{horizon}"].append(float(value))
        row: dict[str, Any] = {
            "target_prefix_length_N": n_value,
            "span_length": length,
            "n_seeds": len(group),
        }
        for name, values in metrics.items():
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
    run_fingerprint: str,
    plan: Sequence[tuple[TokenCase, dict[str, Any]]],
) -> dict[str, Any]:
    payloads = []
    artifacts = []
    failures = []
    for case, _ in plan:
        path = shard_root / "cases" / f"{case.case_id}.json"
        failure_path = shard_root / "failures" / f"{case.case_id}.json"
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("run_fingerprint") == run_fingerprint:
                payloads.append(payload)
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
    summary = {
        "schema_version": STRESS_SCHEMA_VERSION,
        "run_fingerprint": run_fingerprint,
        "updated_at": utc_now(),
        "status": (
            "complete"
            if len(payloads) == len(plan) and not failures
            else "partial_with_failures" if failures else "partial"
        ),
        "planned_cases": len(plan),
        "completed_cases": len(payloads),
        "failed_cases": len(failures),
        "case_artifacts": artifacts,
        "unresolved_failures": failures,
        "raw_group_summary": raw_group_summary(payloads),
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
        "--output-root",
        type=Path,
        default=Path("results/raw/remote/e2/matched_context_stress"),
    )
    parser.add_argument("--seeds", default="11,23,47")
    parser.add_argument("--n-values", default="2048,8192")
    parser.add_argument("--l-values", default="128,256,512")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--max-cases", type=int)
    parser.add_argument(
        "--resume", action=argparse.BooleanOptionalAction, default=True
    )
    args = parser.parse_args()

    seeds = parse_int_csv(args.seeds, allowed=DEFAULT_SEEDS, name="seeds")
    n_values = parse_int_csv(
        args.n_values, allowed=DEFAULT_N_VALUES, name="n-values"
    )
    lengths = parse_int_csv(
        args.l_values, allowed=DEFAULT_L_VALUES, name="l-values"
    )
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("invalid shard selection")
    if args.max_cases is not None and args.max_cases < 1:
        raise ValueError("max-cases must be positive")

    e0 = load_and_validate_e0(args.e0_result)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if transformers.__version__ != "5.14.1":
        raise RuntimeError("matched stress requires transformers 5.14.1")
    device = torch.device(str(config["runtime_device_with_cuda_visible_devices"]))
    if device.type != "cuda" or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("run through GPU guard with one visible CUDA device")
    model_path = args.model_root / str(config["model_revision"])
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=bool(config["trust_remote_code"]),
    )
    bases = {
        (case.seed, case.span_length): case
        for case in iter_token_cases(tokenizer, seeds=seeds, span_lengths=lengths)
        if case.relation is PrefixRelation.WITHIN_REQUEST
    }
    full_plan = []
    for seed in seeds:
        for n_value in n_values:
            for length in lengths:
                full_plan.append(
                    build_stress_case(
                        bases[(seed, length)],
                        tokenizer,
                        target_prefix_length=n_value,
                    )
                )
    plan = [
        item
        for global_index, item in enumerate(full_plan)
        if global_index % args.num_shards == args.shard_index
    ]
    if args.max_cases is not None:
        plan = plan[: args.max_cases]
    if not plan:
        raise RuntimeError("selected stress shard has no cases")

    fingerprint_payload = {
        "schema_version": STRESS_SCHEMA_VERSION,
        "script_sha256": canonicalized_sha256_file(Path(__file__)),
        "full_driver_sha256": canonicalized_sha256_file(
            PROJECT_ROOT / "experiments" / "e2_transplant_quality_full.py"
        ),
        "pilot_helper_sha256": canonicalized_sha256_file(
            PROJECT_ROOT / "experiments" / "e2_transplant_quality.py"
        ),
        "config_sha256": canonicalized_sha256_file(args.config),
        "e0_sha256": canonicalized_sha256_file(args.e0_result),
        "model_revision": config["model_revision"],
        "tokenizer_revision": config["tokenizer_revision"],
        "seeds": list(seeds),
        "n_values": list(n_values),
        "l_values": list(lengths),
        "horizons": list(HORIZONS),
        "filler_protocol": FILLER_PROTOCOL_VERSION,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "max_cases": args.max_cases,
        "case_ids": [case.case_id for case, _ in plan],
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
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "visible_gpu": torch.cuda.get_device_name(device),
        "planned_cases": len(plan),
        "primary_gold": "target-prefix PF at exact N",
        "no_repair_selector_or_training": True,
    }
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("run_fingerprint") != run_fingerprint:
            raise RuntimeError("stress resume fingerprint mismatch; use a new output root")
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
            case_path = shard_root / "cases" / f"{case.case_id}.json"
            if case_path.exists():
                payload = json.loads(case_path.read_text(encoding="utf-8"))
                if args.resume and payload.get("run_fingerprint") == run_fingerprint:
                    print(json.dumps({"case": case.case_id, "action": "resume-skip"}), flush=True)
                    continue
                raise RuntimeError(f"case artifact already exists: {case_path}")
            required_position = case.target_span_start + case.span_length + max(HORIZONS)
            if required_position >= maximum_position:
                payload = {
                    "schema_version": STRESS_SCHEMA_VERSION,
                    "status": "skipped",
                    "run_fingerprint": run_fingerprint,
                    "case_id": case.case_id,
                    "reason": "required position exceeds model maximum",
                    "required_position": required_position,
                    "max_position_embeddings": maximum_position,
                    "matched_context_stress": protocol,
                }
                atomic_write_json(case_path, payload)
                continue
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
                payload["schema_version"] = STRESS_SCHEMA_VERSION
                payload["matched_context_stress"] = protocol
                atomic_write_json(case_path, payload)
                print(
                    json.dumps(
                        {
                            "case": case.case_id,
                            "action": "complete",
                            "index": index,
                            "planned": len(plan),
                            "top1": payload["immediate_logits_vs_pf"]["top1_agreement"],
                            "em64": payload["greedy_continuation_vs_pf"]["exact_match"]["64"],
                        }
                    ),
                    flush=True,
                )
            except Exception as error:  # noqa: BLE001
                failure = {
                    "schema_version": STRESS_SCHEMA_VERSION,
                    "status": "failed",
                    "run_fingerprint": run_fingerprint,
                    "case_id": case.case_id,
                    "failed_at": utc_now(),
                    "exception_type": type(error).__name__,
                    "exception_message": str(error),
                    "traceback": traceback.format_exc(),
                    "matched_context_stress": protocol,
                }
                atomic_write_json(
                    shard_root / "failures" / f"{case.case_id}.json", failure
                )
                failures.append(failure)
                print(json.dumps(failure), file=sys.stderr, flush=True)
            write_summary(
                shard_root, run_fingerprint=run_fingerprint, plan=plan
            )

    torch.cuda.synchronize(device)
    summary = write_summary(shard_root, run_fingerprint=run_fingerprint, plan=plan)
    print(
        json.dumps(
            {
                "status": summary["status"],
                "shard_root": str(shard_root),
                "summary_sha256": canonicalized_sha256_file(shard_root / "summary.json"),
                "failures_this_attempt": len(failures),
            }
        ),
        flush=True,
    )
    if failures:
        raise RuntimeError(f"{len(failures)} matched-context case(s) failed")


if __name__ == "__main__":
    main()
