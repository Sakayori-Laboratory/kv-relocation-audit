#!/usr/bin/env python3
"""Long-distance coordinate-only control for the second-model E2 replication.

Source and target runs use identical token IDs, masks, and two-call schedules.
Only every target logical position is shifted close to the checkpoint's nominal
context limit.  This isolates numerical error in de-rotating/re-rotating cached
keys from the changed-causal-prefix error measured by matched within-request E2.
"""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import json
import os
import platform
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
import transformers
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from direct_kv.cases import PrefixRelation, iter_token_cases  # noqa: E402
from direct_kv.hf_qwen import clone_dynamic_cache  # noqa: E402
from direct_kv.hf_rope import (  # noqa: E402
    rotary_family,
    transplant_rope_cache_segment,
)
from e2_second_model_replication import (  # noqa: E402
    HORIZONS,
    atomic_write_json,
    canonical_sha256,
    closed_loop_metrics,
    run_forward,
    utc_now,
)
from e2_teacher_forced_diagnostic import sequence_logits_metrics  # noqa: E402
from e2_transplant_quality import (  # noqa: E402
    cache_region_metrics,
    greedy_continuation,
    load_and_validate_e0,
    logits_metrics,
    sha256_file,
)


SCHEMA_VERSION = "e0-long-coordinate-second-model-v1"
SEEDS = (11, 23, 47)
LENGTHS = (128, 256, 512)
CONTINUATION_TOKENS = 64


def run_control_case(
    model: Any,
    case: Any,
    *,
    device: torch.device,
    e0: dict[str, Any],
) -> dict[str, Any]:
    source_prefix_ids = torch.tensor(
        [case.source_prefix_ids], device=device, dtype=torch.long
    )
    target_prefix_ids = torch.tensor(
        [case.target_prefix_ids], device=device, dtype=torch.long
    )
    source_prefix_positions = torch.arange(
        case.source_position_offset,
        case.source_position_offset + case.source_span_start,
        device=device,
        dtype=torch.long,
    )
    target_prefix_positions = torch.arange(
        case.target_position_offset,
        case.target_position_offset + case.target_span_start,
        device=device,
        dtype=torch.long,
    )
    source_prefix = run_forward(
        model, source_prefix_ids, logical_positions=source_prefix_positions
    )
    target_prefix = run_forward(
        model, target_prefix_ids, logical_positions=target_prefix_positions
    )
    span_ids = torch.tensor([case.span_ids], device=device, dtype=torch.long)
    source_span = run_forward(
        model,
        span_ids,
        logical_positions=torch.tensor(
            case.source_span_positions, device=device, dtype=torch.long
        ),
        cache=clone_dynamic_cache(source_prefix.past_key_values),
    )
    gold = run_forward(
        model,
        span_ids,
        logical_positions=torch.tensor(
            case.target_span_positions, device=device, dtype=torch.long
        ),
        cache=clone_dynamic_cache(target_prefix.past_key_values),
    )
    mapped = transplant_rope_cache_segment(
        model,
        target_prefix.past_key_values,
        source_span.past_key_values,
        case.source_span_start,
        case.source_span_start + case.span_length - 1,
        source_positions=case.source_span_positions[:-1],
        target_positions=case.target_span_positions[:-1],
    )
    tx = run_forward(
        model,
        torch.tensor([[case.span_ids[-1]]], device=device, dtype=torch.long),
        logical_positions=torch.tensor(
            [case.target_span_positions[-1]], device=device, dtype=torch.long
        ),
        cache=mapped,
    )
    target_start = case.target_span_start
    mapped_metrics = cache_region_metrics(
        tx.past_key_values,
        gold.past_key_values,
        actual_start=target_start,
        expected_start=target_start,
        length=case.span_length - 1,
    )
    boundary_metrics = cache_region_metrics(
        tx.past_key_values,
        gold.past_key_values,
        actual_start=target_start + case.span_length - 1,
        expected_start=target_start + case.span_length - 1,
        length=1,
    )
    immediate = logits_metrics(tx.logits[:, -1, :], gold.logits[:, -1, :])
    gold_tokens = greedy_continuation(
        model,
        gold.logits[:, -1, :],
        gold.past_key_values,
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
    continuation_start = case.target_position_offset + target_start + case.span_length
    continuation_positions = torch.arange(
        continuation_start,
        continuation_start + CONTINUATION_TOKENS,
        device=device,
        dtype=torch.long,
    )
    continuation_ids = torch.tensor([gold_tokens], device=device, dtype=torch.long)
    gold_teacher = run_forward(
        model,
        continuation_ids,
        logical_positions=continuation_positions,
        cache=clone_dynamic_cache(gold.past_key_values),
    )
    candidate_teacher = run_forward(
        model,
        continuation_ids,
        logical_positions=continuation_positions,
        cache=clone_dynamic_cache(tx.past_key_values),
    )
    key_tolerance = float(e0["tolerances"]["key_relative_l2"])
    value_tolerance = float(e0["tolerances"]["value_relative_l2"])
    logits_tolerance = float(e0["tolerances"]["logits_relative_l2"])
    checks = {
        "mapped_key_relative_l2_within_e0": bool(
            mapped_metrics["maxima"]["max_key_relative_l2"] <= key_tolerance
        ),
        "mapped_value_relative_l2_within_e0": bool(
            mapped_metrics["maxima"]["max_value_relative_l2"] <= value_tolerance
        ),
        "immediate_logits_relative_l2_within_e0": bool(
            immediate["candidate_vs_gold_tensor"]["relative_l2"] <= logits_tolerance
        ),
    }
    return {
        "case_id": case.case_id,
        "seed": case.seed,
        "span_length": case.span_length,
        "source_position_offset": case.source_position_offset,
        "target_position_offset": case.target_position_offset,
        "source_span_start": case.source_span_start,
        "target_span_start": case.target_span_start,
        "maximum_consumed_target_position_id": int(
            continuation_positions[-1].item()
        ),
        "tokens_prefix_and_span_identical": bool(
            case.source_input_ids == case.target_input_ids
        ),
        "only_logical_position_offset_differs": True,
        "source_and_target_forward_schedule": "prefix PF then span PF",
        "cache_quality_vs_shifted_gold": {
            "mapped_L_minus_1": mapped_metrics,
            "recomputed_boundary_token": boundary_metrics,
        },
        "immediate_logits_vs_shifted_gold": immediate,
        "greedy_continuation_vs_shifted_gold": closed_loop_metrics(
            candidate_tokens, gold_tokens
        ),
        "teacher_forced_gold_path_vs_shifted_gold": sequence_logits_metrics(
            candidate_teacher.logits, gold_teacher.logits
        ),
        "frozen_e0_tolerances": {
            "key_relative_l2": key_tolerance,
            "value_relative_l2": value_tolerance,
            "logits_relative_l2": logits_tolerance,
        },
        "checks": checks,
        "status": "pass" if all(checks.values()) else "fail",
    }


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
        "--output",
        type=Path,
        default=Path("results/raw/remote/e0/smollm2_long_coordinate_control.json"),
    )
    args = parser.parse_args()

    if transformers.__version__ != "5.14.1":
        raise RuntimeError("long-coordinate control requires transformers 5.14.1")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    e0 = load_and_validate_e0(args.e0_result)
    if e0["model"]["revision"] != config["model_revision"]:
        raise RuntimeError("E0 revision mismatch")
    device = torch.device(str(config["runtime_device_with_cuda_visible_devices"]))
    if device.type != "cuda" or torch.cuda.device_count() != 1:
        raise RuntimeError("run through GPU guard with one visible CUDA device")
    model_path = args.model_root / str(config["model_revision"])
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    torch.manual_seed(20260720)
    torch.cuda.set_device(device)
    torch.cuda.manual_seed_all(20260720)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    ).to(device).eval()
    maximum_positions = int(model.config.max_position_embeddings)
    bases = [
        case
        for case in iter_token_cases(
            tokenizer, seeds=SEEDS, span_lengths=LENGTHS
        )
        if case.relation is PrefixRelation.COORDINATE_SHIFT
    ]
    cases = []
    with torch.inference_mode():
        for base in bases:
            # One offset per seed leaves room for the largest selected span and
            # all 64 teacher-forced tokens. Smaller L therefore has extra room.
            target_offset = (
                maximum_positions
                - base.target_span_start
                - max(LENGTHS)
                - CONTINUATION_TOKENS
            )
            if target_offset <= 0:
                raise RuntimeError("nominal context cannot fit long-coordinate control")
            case = replace(
                base,
                case_id=f"s{base.seed}-long-coordinate-L{base.span_length}",
                target_position_offset=target_offset,
            )
            case.validate()
            result = run_control_case(
                model, case, device=device, e0=e0
            )
            cases.append(result)
            print(
                json.dumps(
                    {
                        "case": case.case_id,
                        "status": result["status"],
                        "logits_relative_l2": result["immediate_logits_vs_shifted_gold"]["candidate_vs_gold_tensor"]["relative_l2"],
                    }
                ),
                flush=True,
            )
    payload = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "E0_long_distance_coordinate_only",
        "status": "pass" if all(case["status"] == "pass" for case in cases) else "fail",
        "model": {
            "id": config["model_id"],
            "revision": config["model_revision"],
            "class": type(model).__name__,
            "rotary_family": rotary_family(model),
            "dtype": str(next(model.parameters()).dtype),
            "max_position_embeddings": maximum_positions,
        },
        "runtime": {
            "host": platform.node(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "visible_gpu": torch.cuda.get_device_name(device),
        },
        "protocol": {
            "causal_prefix_tokens_identical": True,
            "source_and_target_masks_identical": True,
            "source_and_target_schedules_identical": True,
            "target_positions_shifted_near_nominal_context_limit": True,
            "nominal_window_extrapolation": False,
            "continuation_tokens": CONTINUATION_TOKENS,
            "interpretation": (
                "Observed error is a long-distance RoPE/BF16 numerical control, "
                "not evidence about changed causal prefixes."
            ),
        },
        "provenance": {
            "script_sha256": canonicalized_sha256_file(Path(__file__)),
            "generic_rope_helper_sha256": canonicalized_sha256_file(
                PROJECT_ROOT / "src" / "direct_kv" / "hf_rope.py"
            ),
            "e0_sha256": canonicalized_sha256_file(args.e0_result),
            "config_sha256": canonicalized_sha256_file(args.config),
            "case_plan_sha256": canonical_sha256(
                [(case["case_id"], case["target_position_offset"]) for case in cases]
            ),
        },
        "cases": cases,
        "completed_at": utc_now(),
    }
    atomic_write_json(args.output, payload)
    print(json.dumps({"status": payload["status"], "output": str(args.output)}))
    if payload["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
