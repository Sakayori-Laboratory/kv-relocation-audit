#!/usr/bin/env python3
"""Gold-path teacher-forced continuation diagnostic for completed E2 cases.

Both PF-gold and TX-B1 histories receive the same 64 token continuation chosen
by the PF greedy path in the preregistered sweep.  This opens the feedback loop:
per-step distribution differences measure state error without allowing an early
argmax flip to change all subsequent input tokens.  Greedy EM remains a separate
closed-loop sensitivity metric in the original case artifacts.
"""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import json
import os
import platform
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import transformers
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from direct_kv.cases import PrefixRelation, TokenCase, iter_token_cases  # noqa: E402
from direct_kv.hf_qwen import clone_dynamic_cache  # noqa: E402
from e2_matched_context_stress import build_stress_case  # noqa: E402
from e2_transplant_quality import load_and_validate_e0, sha256_file  # noqa: E402
from e2_transplant_quality_full import (  # noqa: E402
    ALL_RELATIONS,
    DEFAULT_HORIZONS,
    SCHEMA_VERSION,
    atomic_write_json,
    build_exact_states,
    canonical_sha256,
    execute_tx_b1_at_positions,
    parse_int_csv,
    parse_relations,
    run_forward,
    utc_now,
)


DIAGNOSTIC_SCHEMA_VERSION = "e2-teacher-forced-gold-path-v1"
DEFAULT_SEEDS = (11, 23, 47)
DEFAULT_LENGTHS = (4, 8, 16, 32, 64, 128, 256, 512)
STRESS_N_VALUES = (2048, 8192)
STRESS_LENGTHS = (128, 256, 512)
HORIZONS = DEFAULT_HORIZONS


@dataclass(frozen=True)
class DiagnosticJob:
    dataset: str
    case: TokenCase
    source_artifact: Path

    @property
    def job_id(self) -> str:
        return f"{self.dataset}--{self.case.case_id}"


def sequence_logits_metrics(
    candidate: torch.Tensor,
    gold: torch.Tensor,
    *,
    horizons: Sequence[int] = HORIZONS,
) -> dict[str, Any]:
    """Vectorized per-step KL/JS/TV/L2/top-k metrics on the GPU."""

    if candidate.shape != gold.shape or candidate.ndim != 3 or candidate.shape[0] != 1:
        raise ValueError("teacher logits must be aligned [1, steps, vocabulary]")
    candidate_values = candidate.detach().float()[0]
    gold_values = gold.detach().float()[0]
    if not torch.isfinite(candidate_values).all() or not torch.isfinite(gold_values).all():
        raise AssertionError("non-finite teacher-forced logits")
    gold_log_probabilities = torch.log_softmax(gold_values, dim=-1)
    candidate_log_probabilities = torch.log_softmax(candidate_values, dim=-1)
    gold_probabilities = torch.exp(gold_log_probabilities)
    candidate_probabilities = torch.exp(candidate_log_probabilities)
    kl = torch.sum(
        gold_probabilities * (gold_log_probabilities - candidate_log_probabilities),
        dim=-1,
    ).clamp_min(0.0)
    log_mixture = torch.logaddexp(
        gold_log_probabilities, candidate_log_probabilities
    ) - torch.log(torch.tensor(2.0, device=gold.device))
    js = 0.5 * (
        torch.sum(gold_probabilities * (gold_log_probabilities - log_mixture), dim=-1)
        + torch.sum(
            candidate_probabilities * (candidate_log_probabilities - log_mixture),
            dim=-1,
        )
    ).clamp_min(0.0)
    total_variation = 0.5 * torch.sum(
        torch.abs(gold_probabilities - candidate_probabilities), dim=-1
    )
    difference = candidate_values - gold_values
    logits_relative_l2 = torch.linalg.vector_norm(difference, dim=-1) / torch.clamp_min(
        torch.linalg.vector_norm(gold_values, dim=-1),
        torch.finfo(torch.float32).tiny,
    )
    gold_top1 = torch.argmax(gold_values, dim=-1)
    candidate_top1 = torch.argmax(candidate_values, dim=-1)
    top1 = candidate_top1.eq(gold_top1).float()
    gold_top5 = torch.topk(gold_values, k=5, dim=-1).indices
    candidate_top5 = torch.topk(candidate_values, k=5, dim=-1).indices
    top5 = (
        candidate_top5.unsqueeze(-1).eq(gold_top5.unsqueeze(-2)).any(dim=-1).sum(dim=-1).float()
        / 5.0
    )
    names_and_tensors = {
        "kl_nats": kl,
        "js_nats": js,
        "total_variation": total_variation,
        "logits_relative_l2": logits_relative_l2,
        "top1_agreement": top1,
        "top5_set_agreement": top5,
    }
    per_step = []
    cpu_values = {
        name: values.detach().cpu().tolist() for name, values in names_and_tensors.items()
    }
    for index in range(candidate.shape[1]):
        per_step.append(
            {
                "gold_tokens_consumed": index + 1,
                **{name: float(values[index]) for name, values in cpu_values.items()},
                "candidate_top1_token_id": int(candidate_top1[index].item()),
                "gold_top1_token_id": int(gold_top1[index].item()),
            }
        )
    if not horizons or max(horizons) > candidate.shape[1]:
        raise ValueError("requested horizons exceed the observed teacher-forced steps")
    horizon_aggregates = {}
    for horizon in horizons:
        horizon_metrics = {}
        for name, values in cpu_values.items():
            prefix = values[:horizon]
            horizon_metrics[name] = {
                "mean": float(sum(prefix) / horizon),
                "max": float(max(prefix)),
                "endpoint": float(prefix[-1]),
            }
        horizon_aggregates[str(horizon)] = horizon_metrics
    return {
        "steps": int(candidate.shape[1]),
        "per_step": per_step,
        "horizon_aggregates": horizon_aggregates,
    }


def run_diagnostic_job(
    model: Any,
    job: DiagnosticJob,
    *,
    device: torch.device,
    run_fingerprint: str,
) -> dict[str, Any]:
    source_payload = json.loads(job.source_artifact.read_text(encoding="utf-8"))
    if source_payload.get("status") != "complete" or source_payload.get("case_id") != job.case.case_id:
        raise RuntimeError(f"invalid completed source artifact: {job.source_artifact}")
    gold_token_ids = source_payload["greedy_continuation_vs_pf"]["gold_token_ids"]
    if len(gold_token_ids) != max(HORIZONS):
        raise RuntimeError("source artifact does not contain the full 64-token PF gold path")

    states = build_exact_states(model, job.case, device=device)
    gold_pf = states["gold_pf"]
    tx = execute_tx_b1_at_positions(
        model,
        source_cache=states["source_cache"],
        candidate_prefix_cache=states["target_prefix_cache"],
        source_start=job.case.source_span_start,
        span_ids=job.case.span_ids,
        source_positions=job.case.source_span_positions,
        target_positions=job.case.target_span_positions,
        device=device,
    )
    continuation_ids = torch.tensor([gold_token_ids], device=device, dtype=torch.long)
    start_position = job.case.target_span_start + job.case.span_length
    logical_positions = torch.arange(
        job.case.target_position_offset + start_position,
        job.case.target_position_offset + start_position + len(gold_token_ids),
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
        "status": "complete",
        "run_fingerprint": run_fingerprint,
        "dataset": job.dataset,
        "job_id": job.job_id,
        "case_id": job.case.case_id,
        "seed": job.case.seed,
        "relation": job.case.relation.value,
        "span_length": job.case.span_length,
        "target_prefix_length_N": job.case.target_span_start,
        "source_target_distance": (
            job.case.target_span_start - job.case.source_span_start
        ),
        "source_artifact": str(job.source_artifact),
        "source_artifact_sha256": canonicalized_sha256_file(job.source_artifact),
        "protocol": (
            "Reconstruct PF-gold and TX-B1 post-span caches, then feed both the "
            "same 64 token IDs selected by the completed PF greedy path in one "
            "parallel teacher-forced chunk. Output at step h is the next-token "
            "distribution after consuming h fixed gold tokens."
        ),
        "gold_path_token_ids_sha256": canonical_sha256(gold_token_ids),
        "closed_loop_generation": False,
        "metrics": sequence_logits_metrics(
            candidate_teacher.logits, gold_teacher.logits
        ),
        "completed_at": utc_now(),
    }


def build_jobs(
    tokenizer: Any,
    *,
    standard_root: Path,
    stress_root: Path,
    datasets: Sequence[str],
    seeds: Sequence[int],
    relations: Sequence[PrefixRelation],
    lengths: Sequence[int],
) -> list[DiagnosticJob]:
    jobs = []
    if "standard" in datasets:
        for case in iter_token_cases(tokenizer, seeds=seeds, span_lengths=lengths):
            if case.relation not in relations:
                continue
            jobs.append(
                DiagnosticJob(
                    dataset="standard",
                    case=case,
                    source_artifact=standard_root / "cases" / f"{case.case_id}.json",
                )
            )
    if "stress" in datasets:
        base_lookup = {
            (case.seed, case.span_length): case
            for case in iter_token_cases(
                tokenizer, seeds=seeds, span_lengths=STRESS_LENGTHS
            )
            if case.relation is PrefixRelation.WITHIN_REQUEST
        }
        for seed in seeds:
            for n_value in STRESS_N_VALUES:
                for length in STRESS_LENGTHS:
                    case, _ = build_stress_case(
                        base_lookup[(seed, length)],
                        tokenizer,
                        target_prefix_length=n_value,
                    )
                    jobs.append(
                        DiagnosticJob(
                            dataset="stress",
                            case=case,
                            source_artifact=stress_root / "cases" / f"{case.case_id}.json",
                        )
                    )
    missing = [str(job.source_artifact) for job in jobs if not job.source_artifact.exists()]
    if missing:
        raise FileNotFoundError(f"missing {len(missing)} source case artifacts; first={missing[0]}")
    return jobs


def write_summary(
    output_root: Path,
    *,
    run_fingerprint: str,
    jobs: Sequence[DiagnosticJob],
) -> dict[str, Any]:
    artifacts = []
    completed = []
    failures = []
    for job in jobs:
        path = output_root / "cases" / f"{job.job_id}.json"
        failure_path = output_root / "failures" / f"{job.job_id}.json"
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("run_fingerprint") == run_fingerprint:
                completed.append(payload)
                artifacts.append(
                    {"job_id": job.job_id, "path": str(path), "sha256": canonicalized_sha256_file(path)}
                )
        if failure_path.exists() and not path.exists():
            failures.append(
                {
                    "job_id": job.job_id,
                    "path": str(failure_path),
                    "sha256": canonicalized_sha256_file(failure_path),
                }
            )
    summary = {
        "schema_version": DIAGNOSTIC_SCHEMA_VERSION,
        "run_fingerprint": run_fingerprint,
        "updated_at": utc_now(),
        "status": (
            "complete"
            if len(completed) == len(jobs) and not failures
            else "partial_with_failures" if failures else "partial"
        ),
        "planned_jobs": len(jobs),
        "completed_jobs": len(completed),
        "failed_jobs": len(failures),
        "case_artifacts": artifacts,
        "unresolved_failures": failures,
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
        "--standard-root",
        type=Path,
        default=Path("results/raw/remote/e2/full_v1/shard_000_of_001"),
    )
    parser.add_argument(
        "--stress-root",
        type=Path,
        default=Path("results/raw/remote/e2/matched_context_stress_v1/shard_000_of_001"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("results/raw/remote/e2/teacher_forced_v1"),
    )
    parser.add_argument("--datasets", default="standard,stress")
    parser.add_argument("--seeds", default="11,23,47")
    parser.add_argument(
        "--relations", default=",".join(relation.value for relation in ALL_RELATIONS)
    )
    parser.add_argument("--lengths", default=",".join(map(str, DEFAULT_LENGTHS)))
    parser.add_argument("--max-jobs", type=int)
    parser.add_argument(
        "--resume", action=argparse.BooleanOptionalAction, default=True
    )
    args = parser.parse_args()

    datasets = tuple(piece.strip() for piece in args.datasets.split(",") if piece.strip())
    if not datasets or any(dataset not in ("standard", "stress") for dataset in datasets):
        raise ValueError("datasets must select standard and/or stress")
    seeds = parse_int_csv(args.seeds, allowed=DEFAULT_SEEDS, name="seeds")
    relations = parse_relations(args.relations)
    lengths = parse_int_csv(args.lengths, allowed=DEFAULT_LENGTHS, name="lengths")
    if args.max_jobs is not None and args.max_jobs < 1:
        raise ValueError("max-jobs must be positive")

    load_and_validate_e0(args.e0_result)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if transformers.__version__ != "5.14.1":
        raise RuntimeError("teacher-forced diagnostic requires transformers 5.14.1")
    device = torch.device(str(config["runtime_device_with_cuda_visible_devices"]))
    if device.type != "cuda" or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("run through GPU guard with one visible CUDA device")
    model_path = args.model_root / str(config["model_revision"])
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=bool(config["trust_remote_code"]),
    )
    jobs = build_jobs(
        tokenizer,
        standard_root=args.standard_root,
        stress_root=args.stress_root,
        datasets=datasets,
        seeds=seeds,
        relations=relations,
        lengths=lengths,
    )
    if args.max_jobs is not None:
        jobs = jobs[: args.max_jobs]
    fingerprint_payload = {
        "schema_version": DIAGNOSTIC_SCHEMA_VERSION,
        "script_sha256": canonicalized_sha256_file(Path(__file__)),
        "full_driver_sha256": canonicalized_sha256_file(
            PROJECT_ROOT / "experiments" / "e2_transplant_quality_full.py"
        ),
        "stress_driver_sha256": canonicalized_sha256_file(
            PROJECT_ROOT / "experiments" / "e2_matched_context_stress.py"
        ),
        "config_sha256": canonicalized_sha256_file(args.config),
        "e0_sha256": canonicalized_sha256_file(args.e0_result),
        "datasets": list(datasets),
        "seeds": list(seeds),
        "relations": [relation.value for relation in relations],
        "lengths": list(lengths),
        "horizons": list(HORIZONS),
        "max_jobs": args.max_jobs,
        "job_ids": [job.job_id for job in jobs],
        "source_artifact_hashes": {
            job.job_id: canonicalized_sha256_file(job.source_artifact) for job in jobs
        },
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
        "planned_jobs": len(jobs),
        "closed_loop_generation": False,
        "no_repair_selector_or_training": True,
    }
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("run_fingerprint") != run_fingerprint:
            raise RuntimeError("diagnostic resume fingerprint mismatch; use a new output root")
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

    failures = []
    with torch.inference_mode():
        for index, job in enumerate(jobs, start=1):
            path = args.output_root / "cases" / f"{job.job_id}.json"
            if path.exists():
                payload = json.loads(path.read_text(encoding="utf-8"))
                if args.resume and payload.get("run_fingerprint") == run_fingerprint:
                    print(json.dumps({"job": job.job_id, "action": "resume-skip"}), flush=True)
                    continue
                raise RuntimeError(f"diagnostic artifact already exists: {path}")
            try:
                payload = run_diagnostic_job(
                    model, job, device=device, run_fingerprint=run_fingerprint
                )
                atomic_write_json(path, payload)
                print(
                    json.dumps(
                        {
                            "job": job.job_id,
                            "action": "complete",
                            "index": index,
                            "planned": len(jobs),
                            "top1_rate_64": payload["metrics"]["horizon_aggregates"]["64"]["top1_agreement"]["mean"],
                        }
                    ),
                    flush=True,
                )
            except Exception as error:  # noqa: BLE001
                failure = {
                    "schema_version": DIAGNOSTIC_SCHEMA_VERSION,
                    "status": "failed",
                    "run_fingerprint": run_fingerprint,
                    "job_id": job.job_id,
                    "failed_at": utc_now(),
                    "exception_type": type(error).__name__,
                    "exception_message": str(error),
                    "traceback": traceback.format_exc(),
                }
                atomic_write_json(
                    args.output_root / "failures" / f"{job.job_id}.json", failure
                )
                failures.append(failure)
                print(json.dumps(failure), file=sys.stderr, flush=True)
            write_summary(
                args.output_root, run_fingerprint=run_fingerprint, jobs=jobs
            )

    torch.cuda.synchronize(device)
    summary = write_summary(
        args.output_root, run_fingerprint=run_fingerprint, jobs=jobs
    )
    print(
        json.dumps(
            {
                "status": summary["status"],
                "completed": summary["completed_jobs"],
                "planned": summary["planned_jobs"],
                "failures": len(failures),
                "summary_sha256": canonicalized_sha256_file(args.output_root / "summary.json"),
            }
        ),
        flush=True,
    )
    if failures:
        raise RuntimeError(f"{len(failures)} teacher-forced diagnostic job(s) failed")


if __name__ == "__main__":
    main()
