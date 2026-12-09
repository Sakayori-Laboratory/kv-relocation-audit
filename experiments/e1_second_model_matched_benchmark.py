#!/usr/bin/env python3
"""Matched SmolLM2 PF versus TX-B1 latency at two decisive E2 cells.

Each invocation measures one controlled-case seed in an independent process.
The exact natural-language target prefix and canonical copied span are rebuilt
with the E2 case generator, and their hashes must match a completed second-model
quality artifact before timing begins.  PF and TX-B1 are interleaved in a
seeded random order for every warmup and measured block.

CUDA-event phase times and synchronized host wall times are reported.  KV byte
counts are analytical minimum useful payload, not profiler-measured HBM traffic;
their bandwidth fields are lower bounds and are not hardware utilization.
"""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import gc
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch
import transformers
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

import e1_oracle_benchmark as e1  # noqa: E402
from direct_kv.cases import PrefixRelation, iter_token_cases  # noqa: E402
from direct_kv.hf_qwen import cache_sequence_length, clone_dynamic_cache  # noqa: E402
from direct_kv.hf_rope import native_rotary_cos_sin, rotary_family  # noqa: E402
from direct_kv.hf_qwen import remap_post_rope_keys  # noqa: E402
from e2_matched_context_stress import build_stress_case  # noqa: E402
from e2_second_model_replication import canonical_sha256, utc_now  # noqa: E402
from e2_transplant_quality import sha256_file  # noqa: E402


SCHEMA_VERSION = "e1-second-model-matched-v1"
METHODS = ("pf", "tx_b1")
N_VALUES = (2048, 7616)
SPAN_LENGTH = 512
DEFAULT_WARMUPS = 10
DEFAULT_REPETITIONS = 30
DEFAULT_BOOTSTRAP_RESAMPLES = 5000
DEFAULT_DECLARED_PEAK_HBM_GBPS = 1792.0


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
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


def capture_nvidia_snapshot() -> dict[str, Any]:
    commands = {
        "gpus": [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,memory.used,utilization.gpu,temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
        "compute_apps": [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ],
    }
    output = {}
    for name, command in commands.items():
        completed = subprocess.run(
            command, check=False, capture_output=True, text=True, timeout=15
        )
        output[name] = {
            "command": command,
            "returncode": completed.returncode,
            "stdout": completed.stdout.strip(),
            "stderr": completed.stderr.strip(),
        }
    return output


def latest_guard_preflight(physical_gpu_index: int) -> dict[str, Any] | None:
    root = PROJECT_ROOT / "results/environment/remote/preflight"
    candidates = sorted(
        root.glob(f"*_gpu{physical_gpu_index}.txt"),
        key=lambda path: path.stat().st_mtime_ns,
    )
    if not candidates:
        return None
    path = candidates[-1]
    return {
        "path": str(path.relative_to(PROJECT_ROOT)),
        "sha256": canonicalized_sha256_file(path),
        "content": path.read_text(encoding="utf-8"),
    }


def generic_cache_ops() -> dict[str, Any]:
    # e1's phase implementation asks for a qwen-named callback; the callback
    # here is explicitly the generic Qwen2/Llama native-RoPE dispatcher.
    return {
        "cache_sequence_length": cache_sequence_length,
        "clone_dynamic_cache": clone_dynamic_cache,
        "qwen2_rotary_cos_sin": native_rotary_cos_sin,
        "remap_post_rope_keys": remap_post_rope_keys,
    }


def load_matched_case(
    tokenizer: Any,
    *,
    case_seed: int,
    n_value: int,
) -> tuple[Any, dict[str, Any]]:
    base = next(
        case
        for case in iter_token_cases(
            tokenizer, seeds=(case_seed,), span_lengths=(SPAN_LENGTH,)
        )
        if case.relation is PrefixRelation.WITHIN_REQUEST
    )
    return build_stress_case(base, tokenizer, target_prefix_length=n_value)


def verify_quality_artifact(
    quality_root: Path,
    case: Any,
) -> dict[str, Any]:
    path = quality_root / "cases" / f"{case.case_id}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "complete":
        raise RuntimeError(f"quality artifact is not complete: {path}")
    expected_prefix_hash = canonical_sha256(list(case.target_prefix_ids))
    expected_span_hash = canonical_sha256(list(case.span_ids))
    hashes = payload.get("token_hashes", {})
    if hashes.get("target_prefix") != expected_prefix_hash:
        raise RuntimeError(f"quality prefix hash mismatch: {path}")
    if hashes.get("span") != expected_span_hash:
        raise RuntimeError(f"quality span hash mismatch: {path}")
    return {
        "path": str(path),
        "sha256": canonicalized_sha256_file(path),
        "case_id": case.case_id,
        "run_fingerprint": payload["run_fingerprint"],
        "target_prefix_sha256": expected_prefix_hash,
        "span_sha256": expected_span_hash,
        "quality_metrics": {
            "immediate_kl_nats": payload["immediate_logits_vs_pf"]["kl_nats"],
            "immediate_total_variation": payload["immediate_logits_vs_pf"][
                "total_variation"
            ],
            "immediate_top1_agreement": payload["immediate_logits_vs_pf"][
                "top1_agreement"
            ],
            "greedy_exact_match_64": payload["greedy_continuation_vs_pf"][
                "exact_match"
            ]["64"],
            "teacher_forced_64_mean_kl": payload[
                "teacher_forced_gold_path_vs_pf"
            ]["metrics"]["horizon_aggregates"]["64"]["kl_nats"]["mean"],
            "teacher_forced_64_mean_tv": payload[
                "teacher_forced_gold_path_vs_pf"
            ]["metrics"]["horizon_aggregates"]["64"]["total_variation"]["mean"],
        },
    }


def measure_prefix(
    model: Any,
    prefix_ids: torch.Tensor,
    *,
    device: torch.device,
    logit_kwargs: dict[str, int],
    warmups: int,
    repetitions: int,
    bootstrap_resamples: int,
    order_seed: int,
) -> tuple[Any, dict[str, Any]]:
    warmup_samples = []
    for block_index in range(warmups):
        timed = e1._measure_prefix_prefill(  # pylint: disable=protected-access
            model=model,
            prefix_ids=prefix_ids,
            device=device,
            cache_length=cache_sequence_length,
            logit_kwargs=logit_kwargs,
        )
        timed.sample["block_index"] = block_index
        warmup_samples.append(timed.sample)
        timed.result = None
        del timed

    measured_samples = []
    retained_cache = None
    for block_index in range(repetitions):
        timed = e1._measure_prefix_prefill(  # pylint: disable=protected-access
            model=model,
            prefix_ids=prefix_ids,
            device=device,
            cache_length=cache_sequence_length,
            logit_kwargs=logit_kwargs,
        )
        timed.sample["block_index"] = block_index
        measured_samples.append(timed.sample)
        next_cache = timed.result
        timed.result = None
        if retained_cache is not None:
            del retained_cache
        retained_cache = next_cache
        del timed
    if retained_cache is None:
        raise RuntimeError("prefix measurement did not retain a cache")
    return retained_cache, {
        "warmup_samples": warmup_samples,
        "measured_samples": measured_samples,
        "summary": e1._summarize_prefix_samples(  # pylint: disable=protected-access
            measured_samples,
            resamples=bootstrap_resamples,
            seed=e1._stable_summary_seed(  # pylint: disable=protected-access
                order_seed, f"prefix-N{prefix_ids.shape[1]}"
            ),
        ),
    }


def benchmark_case(
    model: Any,
    case: Any,
    *,
    device: torch.device,
    dimensions: Any,
    logit_kwargs: dict[str, int],
    warmups: int,
    repetitions: int,
    bootstrap_resamples: int,
    order_seed: int,
    peak_hbm_bandwidth_gbps: float,
) -> dict[str, Any]:
    n_value = case.target_span_start
    prefix_ids = torch.tensor(
        [case.target_prefix_ids], device=device, dtype=torch.long
    )
    span_ids = torch.tensor([case.span_ids], device=device, dtype=torch.long)
    prefix_cache, prefix_timing = measure_prefix(
        model,
        prefix_ids,
        device=device,
        logit_kwargs=logit_kwargs,
        warmups=warmups,
        repetitions=repetitions,
        bootstrap_resamples=bootstrap_resamples,
        order_seed=order_seed,
    )
    source_layers = e1._extract_prefix_layers(prefix_cache)  # pylint: disable=protected-access
    cache_ops = generic_cache_ops()
    accounting = {
        method: e1.workload_accounting(
            method,
            n=n_value,
            span_length=SPAN_LENGTH,
            dimensions=dimensions,
        )
        for method in METHODS
    }
    operations = {
        method: e1._make_method_operation(  # pylint: disable=protected-access
            method,
            model=model,
            prefix_ids=prefix_ids,
            span_ids=span_ids,
            prefix_cache=prefix_cache,
            source_layers=source_layers,
            source_start=case.source_span_start,
            cache_ops=cache_ops,
            logit_kwargs=logit_kwargs,
        )
        for method in METHODS
    }

    def execute_blocks(blocks: int, stage: str) -> list[dict[str, Any]]:
        samples = []
        orders = e1.balanced_random_orders(
            METHODS,
            blocks,
            seed=e1._stable_summary_seed(  # pylint: disable=protected-access
                order_seed, case.case_id, stage
            ),
        )
        for block_index, order in enumerate(orders):
            for order_index, method in enumerate(order):
                operation, validator = operations[method]
                timed = e1._timed_cuda_run(  # pylint: disable=protected-access
                    operation, device=device, validator=validator
                )
                sample = timed.sample
                sample.update(
                    {
                        "stage": stage,
                        "block_index": block_index,
                        "order_index": order_index,
                        "method": method,
                    }
                )
                e1._record_phase_aggregate_fields(  # pylint: disable=protected-access
                    sample, method=method
                )
                e1._record_bandwidth_fields(  # pylint: disable=protected-access
                    sample,
                    accounting[method],
                    peak_hbm_bandwidth_gbps=peak_hbm_bandwidth_gbps,
                )
                samples.append(sample)
        return samples

    warmup_samples = execute_blocks(warmups, "warmup")
    measured_samples = execute_blocks(repetitions, "measured")
    summary = {
        method: e1._summarize_method_samples(  # pylint: disable=protected-access
            [sample for sample in measured_samples if sample["method"] == method],
            resamples=bootstrap_resamples,
            seed=e1._stable_summary_seed(  # pylint: disable=protected-access
                order_seed, case.case_id, method
            ),
            method=method,
        )
        for method in METHODS
    }
    pf_median = float(
        summary["pf"]["metrics"]["cuda_end_to_end_ms"]["median"]
    )
    tx_median = float(
        summary["tx_b1"]["metrics"]["cuda_end_to_end_ms"]["median"]
    )
    pf_execution = float(
        summary["pf"]["metrics"]["execution_only_cuda_ms"]["median"]
    )
    tx_execution = float(
        summary["tx_b1"]["metrics"]["execution_only_cuda_ms"]["median"]
    )
    result = {
        "case_id": case.case_id,
        "status": "complete",
        "n": n_value,
        "span_length": SPAN_LENGTH,
        "source_start": case.source_span_start,
        "source_end": case.source_span_start + SPAN_LENGTH,
        "target_start": n_value,
        "token_hashes": {
            "target_prefix": canonical_sha256(list(case.target_prefix_ids)),
            "span": canonical_sha256(list(case.span_ids)),
        },
        "prefix_prefill_excluded_from_span_completion": prefix_timing,
        "workload_accounting": accounting,
        "warmup_samples": warmup_samples,
        "measured_samples": measured_samples,
        "summary": summary,
        "matched_comparison": {
            "pf_cuda_median_ms": pf_median,
            "tx_b1_cuda_median_ms": tx_median,
            "tx_b1_over_pf": tx_median / pf_median,
            "pf_over_tx_b1_speedup": pf_median / tx_median,
            "tx_b1_faster_end_to_end": tx_median < pf_median,
            "pf_execution_only_median_ms": pf_execution,
            "tx_b1_execution_only_median_ms": tx_execution,
            "tx_b1_over_pf_execution_only": tx_execution / pf_execution,
        },
    }
    del operations, source_layers, prefix_cache, prefix_ids, span_ids
    gc.collect()
    torch.cuda.empty_cache()
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-seed", type=int, choices=(11, 23, 47), required=True)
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
        "--quality-root",
        type=Path,
        default=Path("results/raw/remote/e2/second_model_smollm2_v1"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmups", type=int, default=DEFAULT_WARMUPS)
    parser.add_argument("--repetitions", type=int, default=DEFAULT_REPETITIONS)
    parser.add_argument(
        "--bootstrap-resamples", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES
    )
    parser.add_argument(
        "--peak-hbm-bandwidth-gbps",
        type=float,
        default=DEFAULT_DECLARED_PEAK_HBM_GBPS,
    )
    parser.add_argument("--allow-short-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    if transformers.__version__ != "5.14.1":
        raise RuntimeError("matched benchmark requires transformers 5.14.1")
    if min(args.warmups, args.repetitions, args.bootstrap_resamples) <= 0:
        raise ValueError("timing and bootstrap counts must be positive")
    if not args.allow_short_run and (
        args.warmups < DEFAULT_WARMUPS or args.repetitions < DEFAULT_REPETITIONS
    ):
        raise ValueError("reportable runs require at least 10 warmups and 30 repetitions")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config["torch_dtype"] != "bfloat16" or config["attention_implementation"] != "eager":
        raise RuntimeError("benchmark is pinned to BF16 eager attention")
    device = torch.device(str(config["runtime_device_with_cuda_visible_devices"]))
    if device.type != "cuda" or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("run through GPU guard with exactly one visible CUDA device")

    entry_gpu_snapshot = capture_nvidia_snapshot()
    physical_gpu_index = int(config["physical_gpu_index"])
    guard_preflight = latest_guard_preflight(physical_gpu_index)
    order_seed = 20260720 + args.case_seed
    torch.manual_seed(order_seed)
    torch.cuda.set_device(device)
    torch.cuda.manual_seed_all(order_seed)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    model_path = args.model_root / str(config["model_revision"])
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    ).to(device).eval()
    if rotary_family(model) != "llama":
        raise RuntimeError("second-model benchmark expected Llama rotary family")
    dimensions = e1._model_dimensions(model)  # pylint: disable=protected-access
    logit_kwarg_name, logit_kwargs = e1._last_logit_kwarg(  # pylint: disable=protected-access
        model
    )
    if int(model.config.max_position_embeddings) < max(N_VALUES) + SPAN_LENGTH:
        raise RuntimeError("selected latency cell exceeds nominal context")

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "running",
        "started_at": utc_now(),
        "case_seed": args.case_seed,
        "independent_process_order_seed": order_seed,
        "run_config": {
            "n_values": list(N_VALUES),
            "span_length": SPAN_LENGTH,
            "methods": list(METHODS),
            "warmups": args.warmups,
            "repetitions": args.repetitions,
            "bootstrap_resamples": args.bootstrap_resamples,
            "randomized_complete_method_set_per_block": True,
            "peak_hbm_bandwidth_gbps_declared": args.peak_hbm_bandwidth_gbps,
            "allow_short_run": args.allow_short_run,
        },
        "model": {
            "id": config["model_id"],
            "revision": config["model_revision"],
            "class": type(model).__name__,
            "parameter_count": int(sum(p.numel() for p in model.parameters())),
            "dtype": str(next(model.parameters()).dtype),
            "attention_implementation": str(model.config._attn_implementation),
            "max_position_embeddings": int(model.config.max_position_embeddings),
            "dimensions": {
                "layers": dimensions.layers,
                "hidden_size": dimensions.hidden_size,
                "intermediate_size": dimensions.intermediate_size,
                "attention_heads": dimensions.attention_heads,
                "kv_heads": dimensions.kv_heads,
                "head_dim": dimensions.head_dim,
                "vocab_size": dimensions.vocab_size,
                "kv_bytes_per_token": dimensions.kv_bytes_per_token,
            },
        },
        "runtime": {
            "host": platform.node(),
            "python": sys.version.replace("\n", " "),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda_runtime": torch.version.cuda,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "visible_gpu": torch.cuda.get_device_name(device),
            "physical_gpu_index_from_config": physical_gpu_index,
            "last_logit_forward_kwarg": logit_kwarg_name,
            "entry_nvidia_smi_snapshot": entry_gpu_snapshot,
            "guard_preflight": guard_preflight,
        },
        "provenance": {
            "script_sha256": canonicalized_sha256_file(Path(__file__)),
            "e1_timing_dependency_sha256": canonicalized_sha256_file(
                PROJECT_ROOT / "experiments/e1_oracle_benchmark.py"
            ),
            "generic_rope_helper_sha256": canonicalized_sha256_file(
                PROJECT_ROOT / "src/direct_kv/hf_rope.py"
            ),
            "cache_helper_sha256": canonicalized_sha256_file(
                PROJECT_ROOT / "src/direct_kv/hf_qwen.py"
            ),
            "case_builder_sha256": canonicalized_sha256_file(
                PROJECT_ROOT / "src/direct_kv/cases.py"
            ),
            "stress_builder_sha256": canonicalized_sha256_file(
                PROJECT_ROOT / "experiments/e2_matched_context_stress.py"
            ),
            "config_sha256": canonicalized_sha256_file(args.config),
        },
        "measurement_notes": [
            "CUDA events measure synchronized device time; host wall includes dispatch and synchronization.",
            "Prefix prefill is measured separately and excluded from time-to-span-completion.",
            "PF and TX-B1 receive independent mutable clones of the exact same prefix cache.",
            "TX-B1 charges RoPE coefficient generation, L-1 key remapping/value copying, prefix cloning, DynamicCache concatenation, and one copied boundary-token forward.",
            "Byte counts are analytical minimum useful KV payload, not measured HBM transactions.",
            "The useful-payload fraction of declared peak is a lower bound, not hardware utilization.",
        ],
        "cases": [],
    }
    atomic_write_json(args.output, payload)
    for n_value in N_VALUES:
        case, stress_protocol = load_matched_case(
            tokenizer, case_seed=args.case_seed, n_value=n_value
        )
        quality = verify_quality_artifact(args.quality_root, case)
        result = benchmark_case(
            model,
            case,
            device=device,
            dimensions=dimensions,
            logit_kwargs=logit_kwargs,
            warmups=args.warmups,
            repetitions=args.repetitions,
            bootstrap_resamples=args.bootstrap_resamples,
            order_seed=order_seed,
            peak_hbm_bandwidth_gbps=args.peak_hbm_bandwidth_gbps,
        )
        result["matched_quality_artifact"] = quality
        result["matched_context_stress"] = stress_protocol
        payload["cases"].append(result)
        atomic_write_json(args.output, payload)
        print(
            json.dumps(
                {
                    "case": case.case_id,
                    **result["matched_comparison"],
                }
            ),
            flush=True,
        )
    payload["status"] = "complete"
    payload["completed_at"] = utc_now()
    atomic_write_json(args.output, payload)
    print(json.dumps({"status": "complete", "output": str(args.output)}))


if __name__ == "__main__":
    main()
