#!/usr/bin/env python3
"""Frozen E11 continuation-horizon and task-ceiling audit.

Importing this module never loads a tokenizer or model.  ``--prepare-only``
hash-binds the complete plan before any reportable E11 model forward.  The GPU
path then measures PF, raw TX-B1, and a non-deployable Ideal-B1 ceiling along
one 256-token greedy trajectory with cumulative horizon events.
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
from direct_kv.hf_qwen import (  # noqa: E402
    cache_sequence_length,
    clone_dynamic_cache,
    dynamic_cache_to_tensors,
)
from direct_kv.hf_rope import rotary_family  # noqa: E402
from e2_transplant_quality import sha256_file  # noqa: E402


SCHEMA_VERSION = "e11-continuation-horizon-case-v1.4"
RUN_SCHEMA_VERSION = "e11-continuation-horizon-run-v1.4"
SHARD_SCHEMA_VERSION = "e11-continuation-horizon-shard-v1.4"
COMPLETION_SCHEMA_VERSION = "e11-continuation-horizon-completion-v1.4"
PROTOCOL_VERSION = "e11-continuation-horizon-v1.4"
PROTOCOL_SHA256 = "a793a13a8501ac4de311967f6ca0d69a0fb9b4f27b0a2b813d07a11cd55f80f5"

MODEL_ID = "HuggingFaceTB/SmolLM2-1.7B"
MODEL_REVISION = "effd688a12921b4cc83e3312b6feb579f70f9c71"
EXPECTED_TRANSFORMERS_VERSION = "5.14.1"
EXPECTED_PYTHON = (3, 12)
EXPECTED_TORCH_VERSION = "2.12.1+cu130"
EXPECTED_CUDA_RUNTIME = "13.0"
EXPECTED_CUBLAS_WORKSPACE_CONFIG = ":4096:8"
PRIMARY_REGIME = "primary_n2048_l512"
N_TOKENS = 2_048
L_TOKENS = 512
SOURCE_START = 128
HORIZONS = (1, 4, 16, 64, 256)
MAX_HORIZON = HORIZONS[-1]
PATH_IDS = ("pf", "tx_b1", "ideal_b1")
CONTENT_SEEDS = (11, 23, 47)
NUM_SHARDS = 2
REPORTABLE_PHYSICAL_GPU_INDEX = int(os.environ.get("KV_RELOCATION_PHYSICAL_GPU", "1"))
WARMUPS = 10
ORDER_SEED = 20_260_729
EXPECTED_LAYERS = 24
EXPECTED_KV_HEADS = 32
EXPECTED_HEAD_DIM = 64

E4_SAMPLE_MANIFEST = Path("results/e4/wikitext2_replay_sample_manifest.json")
E4_SAMPLE_MANIFEST_SHA256 = (
    "a5c268fe349d038f70821bef051cc1a2114e06f2f8bcf74250014917ecd220e8"
)
E4_RAW_ROOT = Path("results/raw/remote/e4/wikitext2_replay_v1")
E4_RUN_MANIFEST_SHA256 = (
    "0312bc495eba553958617f73cdeccb95a4828adea1c090c4ca6f7475d53de66f"
)
E4_SHARD_MANIFEST_SHA256 = {
    0: "692e562d215a7107bb34433f61de4c95045d27272853c8710aafb23d02ae8ac9",
    1: "53da1675e1a9d959d6e88fd75199230e1822c355b612a8cb0a98611fbb0a37d9",
}
DEFAULT_OUTPUT_ROOT = Path("results/raw/remote/e11/continuation_horizon_v1_4")


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def resolve_project_path(path: Path) -> Path:
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def path_specs() -> list[dict[str, Any]]:
    return [
        {
            "path_id": "pf",
            "endpoint": "target-prefix parallel prefill",
            "candidate_for_decision": False,
            "oracle": False,
        },
        {
            "path_id": "tx_b1",
            "endpoint": "map L-1 source KV and forward boundary token",
            "candidate_for_decision": True,
            "oracle": False,
        },
        {
            "path_id": "ideal_b1",
            "endpoint": "free recipient-gold L-1 state then boundary token",
            "candidate_for_decision": False,
            "oracle": True,
        },
    ]


def _balanced_orders(count: int) -> list[list[str]]:
    if count <= 0 or count % len(PATH_IDS):
        raise ValueError("E11 order count must be positive and divisible by three")
    offset = ORDER_SEED % len(PATH_IDS)
    return [
        [
            PATH_IDS[(offset + row_index + column) % len(PATH_IDS)]
            for column in range(len(PATH_IDS))
        ]
        for row_index in range(count)
    ]


def _e4_primary_case_path(sample: Mapping[str, Any]) -> Path:
    shard = int(sample["global_index"]) % NUM_SHARDS
    return (
        PROJECT_ROOT
        / E4_RAW_ROOT
        / f"shard_{shard:03d}_of_{NUM_SHARDS:03d}"
        / "cases"
        / f"{PRIMARY_REGIME}--{sample['sample_id']}.json"
    )


def verified_e4_parent_evidence(
    sample_manifest: Mapping[str, Any],
) -> tuple[dict[str, Mapping[str, Any]], Mapping[str, Any]]:
    """Verify E4's frozen run/shard ledgers and every bound primary case."""

    run_manifest_path = PROJECT_ROOT / E4_RAW_ROOT / "manifest.json"
    if canonicalized_sha256_file(run_manifest_path) != E4_RUN_MANIFEST_SHA256:
        raise RuntimeError("immutable E4 run manifest hash changed")
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    run_fingerprint = str(run_manifest.get("run_fingerprint"))
    parent_plan = run_manifest.get("plan")
    if not isinstance(parent_plan, list) or len(parent_plan) != 190:
        raise RuntimeError("immutable E4 run plan differs")
    parent_by_id = {str(row["case_id"]): row for row in parent_plan}
    if len(parent_by_id) != len(parent_plan):
        raise RuntimeError("immutable E4 run plan contains duplicate cases")

    evidence_by_id: dict[str, Mapping[str, Any]] = {}
    for shard_index in range(NUM_SHARDS):
        shard_path = (
            PROJECT_ROOT
            / E4_RAW_ROOT
            / "shards"
            / f"shard-{shard_index:03d}-of-{NUM_SHARDS:03d}.json"
        )
        if canonicalized_sha256_file(shard_path) != E4_SHARD_MANIFEST_SHA256[shard_index]:
            raise RuntimeError(f"immutable E4 shard {shard_index} hash changed")
        shard = json.loads(shard_path.read_text(encoding="utf-8"))
        if (
            shard.get("status") != "complete"
            or shard.get("shard_index") != shard_index
            or shard.get("num_shards") != NUM_SHARDS
            or shard.get("run_fingerprint") != run_fingerprint
            or shard.get("failures") != []
        ):
            raise RuntimeError(f"immutable E4 shard {shard_index} contract differs")
        completed = shard.get("completed_cases")
        if not isinstance(completed, list) or len(completed) != 95:
            raise RuntimeError(f"immutable E4 shard {shard_index} evidence differs")
        for item in completed:
            case_id = str(item.get("case_id"))
            if case_id in evidence_by_id:
                raise RuntimeError("immutable E4 evidence contains duplicate cases")
            evidence_by_id[case_id] = item
    if len(evidence_by_id) != len(parent_plan):
        raise RuntimeError("immutable E4 evidence does not cover its run plan")

    verified: dict[str, Mapping[str, Any]] = {}
    for sample in sample_manifest.get("samples", []):
        case_id = f"{PRIMARY_REGIME}--{sample['sample_id']}"
        parent_entry = parent_by_id.get(case_id)
        item = evidence_by_id.get(case_id)
        if parent_entry is None or item is None:
            raise RuntimeError(f"immutable E4 evidence lacks {case_id}")
        expected_path = _e4_primary_case_path(sample).resolve()
        recorded_path = resolve_project_path(Path(str(item.get("path"))))
        if recorded_path != expected_path:
            raise RuntimeError(f"immutable E4 case path differs for {case_id}")
        recorded_sha = str(item.get("sha256"))
        if canonicalized_sha256_file(recorded_path) != recorded_sha:
            raise RuntimeError(f"immutable E4 case hash differs for {case_id}")
        payload = json.loads(recorded_path.read_text(encoding="utf-8"))
        e4.validate_existing_case_identity(
            payload,
            plan_entry=dict(parent_entry),
            sample_manifest=dict(sample_manifest),
            run_fingerprint=run_fingerprint,
            shard_index=int(sample["global_index"]) % NUM_SHARDS,
            num_shards=NUM_SHARDS,
        )
        verified[case_id] = {
            "path": recorded_path.relative_to(PROJECT_ROOT).as_posix(),
            "sha256": recorded_sha,
        }
    if len(verified) != 90:
        raise RuntimeError("immutable E4 primary evidence must contain 90 cases")
    return verified, run_manifest


def primary_case_plan(
    sample_manifest: Mapping[str, Any], *, bind_e4_cases: bool
) -> list[dict[str, Any]]:
    samples = sorted(
        sample_manifest.get("samples", []), key=lambda row: int(row["global_index"])
    )
    if len(samples) != 90:
        raise RuntimeError("E11 requires exactly 90 E4 primary cases")
    orders = _balanced_orders(len(samples))
    parent_evidence: Mapping[str, Mapping[str, Any]] = {}
    if bind_e4_cases:
        parent_evidence, _run_manifest = verified_e4_parent_evidence(sample_manifest)
    plan: list[dict[str, Any]] = []
    for sample, timing_order in zip(samples, orders, strict=True):
        record = sample.get("regimes", {}).get(PRIMARY_REGIME)
        if record is None or (
            int(record["n"]), int(record["l"]), int(record["b"])
        ) != (N_TOKENS, L_TOKENS, 64):
            raise RuntimeError("E11 workload drifted from the E4 primary cell")
        entry: dict[str, Any] = {
            "case_id": f"e11--{sample['sample_id']}",
            "sample_id": str(sample["sample_id"]),
            "global_index": int(sample["global_index"]),
            "content_seed": int(sample["content_seed"]),
            "regime": PRIMARY_REGIME,
            "timing_order": timing_order,
            "token_hashes": dict(record["token_hashes"]),
        }
        if bind_e4_cases:
            parent_case_id = f"{PRIMARY_REGIME}--{sample['sample_id']}"
            entry["e4_case"] = dict(parent_evidence[parent_case_id])
        plan.append(entry)

    if Counter(row["content_seed"] for row in plan) != Counter(
        {11: 30, 23: 30, 47: 30}
    ):
        raise RuntimeError("E11 content strata differ from E4")
    positions = Counter(
        (position, path)
        for row in plan
        for position, path in enumerate(row["timing_order"])
    )
    if any(
        positions[(position, path)] != 30
        for position in range(len(PATH_IDS))
        for path in PATH_IDS
    ):
        raise RuntimeError("E11 path order is not exactly balanced")
    return plan


def shard_plan(
    plan: Sequence[Mapping[str, Any]], *, shard_index: int, num_shards: int
) -> list[dict[str, Any]]:
    if num_shards != NUM_SHARDS or not 0 <= shard_index < NUM_SHARDS:
        raise ValueError("reportable E11 requires exactly two valid shards")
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
        "e11_protocol": PROJECT_ROOT / "experiments/E11_PROTOCOL.md",
        "e11_protocol_sidecar": PROJECT_ROOT / "experiments/E11_PROTOCOL.sha256",
        "e11_execution_amendment_v1_1": PROJECT_ROOT
        / "experiments/E11_EXECUTION_AMENDMENT_V1_1.md",
        "e11_execution_amendment_v1_2": PROJECT_ROOT
        / "experiments/E11_EXECUTION_AMENDMENT_V1_2.md",
        "e11_execution_amendment_v1_3": PROJECT_ROOT
        / "experiments/E11_EXECUTION_AMENDMENT_V1_3.md",
        "e11_execution_amendment_v1_4": PROJECT_ROOT
        / "experiments/E11_EXECUTION_AMENDMENT_V1_4.md",
        "e11_runner": Path(__file__),
        "e11_analyzer": PROJECT_ROOT / "experiments/e11_analyze.py",
        "e1_runner": PROJECT_ROOT / "experiments/e1_oracle_benchmark.py",
        "e4_runner": PROJECT_ROOT / "experiments/e4_wikitext_replay.py",
        "cache_helper": PROJECT_ROOT / "src/direct_kv/hf_qwen.py",
        "rope_helper": PROJECT_ROOT / "src/direct_kv/hf_rope.py",
        "model_config": config_path,
        "dataset_log": dataset_log,
        "model_manifest": PROJECT_ROOT
        / "results/environment/remote/model_manifest_smollm2_1.7b.json",
        "e4_sample_manifest": PROJECT_ROOT / E4_SAMPLE_MANIFEST,
        "e4_run_manifest": PROJECT_ROOT / E4_RAW_ROOT / "manifest.json",
        "e4_shard_000": PROJECT_ROOT
        / E4_RAW_ROOT
        / "shards/shard-000-of-002.json",
        "e4_shard_001": PROJECT_ROOT
        / E4_RAW_ROOT
        / "shards/shard-001-of-002.json",
        "environment_pip_freeze": PROJECT_ROOT
        / "results/environment/remote/pip_freeze.txt",
        "environment_python_torch": PROJECT_ROOT
        / "results/environment/remote/python_torch.txt",
        "requirements_experiment": PROJECT_ROOT / "requirements/experiment.txt",
        "requirements_torch": PROJECT_ROOT / "requirements/torch-cu130.txt",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing E11 provenance: " + ", ".join(missing))
    observed = {name: canonicalized_sha256_file(path) for name, path in paths.items()}
    if observed["e11_protocol"] != PROTOCOL_SHA256:
        raise RuntimeError("E11 protocol changed after freeze")
    if observed["e4_sample_manifest"] != E4_SAMPLE_MANIFEST_SHA256:
        raise RuntimeError("E4 sample manifest changed")
    if observed["e4_run_manifest"] != E4_RUN_MANIFEST_SHA256:
        raise RuntimeError("E4 run manifest changed")
    for shard_index in range(NUM_SHARDS):
        if observed[f"e4_shard_{shard_index:03d}"] != E4_SHARD_MANIFEST_SHA256[
            shard_index
        ]:
            raise RuntimeError(f"E4 shard {shard_index} manifest changed")
    return observed


def build_fingerprint_payload(
    plan: Sequence[Mapping[str, Any]], provenance: Mapping[str, str]
) -> dict[str, Any]:
    return {
        "schema_version": RUN_SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "protocol_sha256": PROTOCOL_SHA256,
        "designed_after_e4_e8_outcomes": True,
        "no_e11_model_forward_before_prepare": True,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "dtype": "torch.bfloat16",
        "attention_implementation": "eager",
        "runtime_contract": {
            "python_major_minor": list(EXPECTED_PYTHON),
            "torch": EXPECTED_TORCH_VERSION,
            "cuda_runtime": EXPECTED_CUDA_RUNTIME,
            "transformers": EXPECTED_TRANSFORMERS_VERSION,
            "cublas_workspace_config": EXPECTED_CUBLAS_WORKSPACE_CONFIG,
            "gpu_name_contains": "RTX PRO 6000",
            "reportable_physical_gpu_index": REPORTABLE_PHYSICAL_GPU_INDEX,
            "shard_execution": "serial",
            "deterministic_algorithms": True,
        },
        "workload": {
            "regime": PRIMARY_REGIME,
            "n": N_TOKENS,
            "l": L_TOKENS,
            "source_start": SOURCE_START,
        },
        "horizons": list(HORIZONS),
        "maximum_horizon": MAX_HORIZON,
        "paths": path_specs(),
        "warmups_per_path_per_gpu": WARMUPS,
        "num_shards": NUM_SHARDS,
        "shard_assignment": "sample_global_index modulo 2",
        "plan": [dict(row) for row in plan],
        "timing_design": "one 256-token greedy trajectory with cumulative events",
        "quality_design": "E4 reproduction through 64 plus PF-trajectory alignment through 256",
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
        raise RuntimeError("E11 prepared manifest fields differ")
    if {key: manifest[key] for key in fingerprint_payload} != dict(
        fingerprint_payload
    ):
        raise RuntimeError("E11 prepared manifest payload differs")
    if manifest.get("run_fingerprint") != canonical_sha256(fingerprint_payload):
        raise RuntimeError("E11 prepared manifest fingerprint differs")
    if manifest.get("status") != "prepared_before_any_e11_model_forward":
        raise RuntimeError("E11 manifest lacks pre-forward status")


def ensure_prepared_manifest(
    output_root: Path, fingerprint_payload: Mapping[str, Any]
) -> tuple[dict[str, Any], Path]:
    path = output_root / "manifest.json"
    payload = {
        **dict(fingerprint_payload),
        "run_fingerprint": canonical_sha256(fingerprint_payload),
        "prepared_at": e4.utc_now(),
        "status": "prepared_before_any_e11_model_forward",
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
        raise RuntimeError("run E11 --prepare-only before model execution")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    validate_prepared_manifest(manifest, fingerprint_payload)
    return manifest, path


def _ideal_working_cache(
    model: Any,
    prefix_cache: Any,
    span_ids: Tensor,
    logit_kwargs: Mapping[str, int],
) -> Any:
    return e1._prepare_ideal_b1_cache(  # pylint: disable=protected-access
        model=model,
        prefix_cache=prefix_cache,
        span_ids=span_ids,
        cache_ops=e4.generic_cache_ops(),
        logit_kwargs=dict(logit_kwargs),
    )


def _endpoint_output(
    path_id: str,
    *,
    model: Any,
    prefix_cache: Any,
    source_layers: Sequence[tuple[Tensor, Tensor]],
    span_ids: Tensor,
    logit_kwargs: Mapping[str, int],
    finish_phase: Callable[[str], None],
    ideal_cache: Any | None = None,
) -> Any:
    if path_id in {"pf", "tx_b1"}:
        return e4._replay_output(  # pylint: disable=protected-access
            path_id,
            model=model,
            prefix_cache=prefix_cache,
            source_layers=source_layers,
            source_start=SOURCE_START,
            n_value=N_TOKENS,
            span_ids=span_ids,
            logit_kwargs=dict(logit_kwargs),
            finish_phase=finish_phase,
        )
    if path_id == "ideal_b1":
        if ideal_cache is None:
            raise ValueError("Ideal-B1 requires state prepared outside timing")
        output = model(
            input_ids=span_ids[:, -1:],
            past_key_values=ideal_cache,
            use_cache=True,
            **dict(logit_kwargs),
        )
        finish_phase("oracle_boundary_model_forward")
        return output
    raise ValueError(f"unknown E11 path {path_id!r}")


def continuation_phase_name(previous: int, horizon: int) -> str:
    if horizon not in HORIZONS or previous not in (0, *HORIZONS[:-1]):
        raise ValueError("invalid E11 horizon phase")
    start = previous + 1
    return f"continuation_h{start:03d}_h{horizon:03d}"


def make_timed_horizon_operation(
    path_id: str,
    *,
    model: Any,
    prefix_cache: Any,
    source_layers: Sequence[tuple[Tensor, Tensor]],
    span_ids: Tensor,
    logit_kwargs: Mapping[str, int],
    ideal_cache: Any | None = None,
) -> Callable[[Callable[[str], None]], tuple[Any, Tensor]]:
    """Build one replay plus a single 256-token cumulative trajectory."""

    def operation(finish_phase: Callable[[str], None]) -> tuple[Any, Tensor]:
        output = _endpoint_output(
            path_id,
            model=model,
            prefix_cache=prefix_cache,
            source_layers=source_layers,
            span_ids=span_ids,
            logit_kwargs=logit_kwargs,
            finish_phase=finish_phase,
            ideal_cache=ideal_cache,
        )
        cache = output.past_key_values
        logits = output.logits[:, -1, :]
        generated: list[Tensor] = []
        previous_horizon = 0
        for step in range(1, MAX_HORIZON + 1):
            next_token = torch.argmax(logits, dim=-1)
            generated.append(next_token)
            if step in HORIZONS:
                finish_phase(continuation_phase_name(previous_horizon, step))
                previous_horizon = step
            if step == MAX_HORIZON:
                break
            output = model(
                input_ids=next_token.reshape(1, 1),
                past_key_values=cache,
                use_cache=True,
                **dict(logit_kwargs),
            )
            cache = output.past_key_values
            logits = output.logits[:, -1, :]
        return cache, torch.stack(generated, dim=1)

    return operation


def _validate_timed_result(result: tuple[Any, Tensor]) -> None:
    cache, generated = result
    if cache_sequence_length(cache) != N_TOKENS + L_TOKENS + MAX_HORIZON - 1:
        raise AssertionError("E11 final timed cache length differs")
    if tuple(generated.shape) != (1, MAX_HORIZON):
        raise AssertionError("E11 timed generation length differs")


def summarize_timing(
    sample: Mapping[str, Any], *, path_id: str, dimensions: Any
) -> dict[str, Any]:
    phases = dict(sample["phase_cuda_ms"])
    elapsed = 0.0
    replay = 0.0
    task: dict[str, float] = {}
    continuation: dict[str, float] = {}
    seen_continuation = False
    for name, milliseconds in phases.items():
        value = float(milliseconds)
        elapsed += value
        if name.startswith("continuation_"):
            seen_continuation = True
            horizon = int(name.rsplit("h", 1)[1])
            task[str(horizon)] = elapsed
            continuation[str(horizon)] = elapsed - replay
        elif seen_continuation:
            raise RuntimeError("E11 replay phase appears after continuation")
        else:
            replay += value
    if list(map(int, task)) != list(HORIZONS):
        raise RuntimeError("E11 cumulative horizon timing grid differs")
    accounting = e1.workload_accounting(
        path_id, n=N_TOKENS, span_length=L_TOKENS, dimensions=dimensions
    )
    return {
        "path_id": path_id,
        "phase_cuda_ms": phases,
        "replay_completion_cuda_ms": replay,
        "task_completion_cuda_ms_by_horizon": task,
        "continuation_cuda_ms_by_horizon": continuation,
        "task_completion_host_wall_ms_h256": float(sample["host_wall_ms"]),
        "cuda_end_to_end_ms_h256": float(sample["cuda_end_to_end_ms"]),
        "host_minus_cuda_ms_h256": float(sample["host_minus_cuda_ms"]),
        "peak_incremental_allocated_bytes": int(
            sample["peak_incremental_allocated_bytes"]
        ),
        "peak_incremental_reserved_bytes": int(
            sample["peak_incremental_reserved_bytes"]
        ),
        "replay_workload_accounting": accounting,
        "ideal_state_preparation_excluded": path_id == "ideal_b1",
    }


def _teacher_logits(model: Any, initial_output: Any, continuation_ids: Tensor) -> Tensor:
    if tuple(continuation_ids.shape) != (1, MAX_HORIZON):
        raise ValueError("E11 common continuation must contain 256 tokens")
    teacher = model(
        input_ids=continuation_ids[:, :-1],
        past_key_values=clone_dynamic_cache(initial_output.past_key_values),
        use_cache=True,
    )
    result = torch.cat((initial_output.logits[:, -1:, :], teacher.logits), dim=1)
    if result.shape[:2] != (1, MAX_HORIZON):
        raise RuntimeError("E11 teacher logits misaligned")
    return result


def aligned_distribution_metrics(
    pf_logits: Tensor, candidate_logits: Tensor
) -> dict[str, list[Any]]:
    if pf_logits.shape != candidate_logits.shape or pf_logits.shape[1] != MAX_HORIZON:
        raise ValueError("E11 aligned logits differ")
    pf_logp = torch.log_softmax(pf_logits.detach().float()[0], dim=-1)
    candidate_logp = torch.log_softmax(candidate_logits.detach().float()[0], dim=-1)
    pf_prob = torch.exp(pf_logp)
    candidate_prob = torch.exp(candidate_logp)
    mixture = torch.logaddexp(pf_logp, candidate_logp) - math.log(2.0)
    kl = torch.sum(pf_prob * (pf_logp - candidate_logp), dim=-1).clamp_min(0.0)
    js = (
        0.5
        * (
            torch.sum(pf_prob * (pf_logp - mixture), dim=-1)
            + torch.sum(candidate_prob * (candidate_logp - mixture), dim=-1)
        )
    ).clamp(min=0.0, max=math.log(2.0))
    tv = (0.5 * torch.sum(torch.abs(pf_prob - candidate_prob), dim=-1)).clamp(
        0.0, 1.0
    )
    agreement = torch.argmax(pf_logp, dim=-1).eq(
        torch.argmax(candidate_logp, dim=-1)
    )
    return {
        "kl_pf_to_candidate_nats": [float(value) for value in kl.cpu().tolist()],
        "js_nats": [float(value) for value in js.cpu().tolist()],
        "total_variation": [float(value) for value in tv.cpu().tolist()],
        "top1_agreement": [bool(value) for value in agreement.cpu().tolist()],
    }


def sequence_comparison(candidate: Sequence[int], reference: Sequence[int]) -> dict[str, Any]:
    if len(candidate) != MAX_HORIZON or len(reference) != MAX_HORIZON:
        raise ValueError("E11 sequence comparison requires 256-token sequences")
    agreement = [left == right for left, right in zip(candidate, reference, strict=True)]
    first = next((index for index, value in enumerate(agreement) if not value), None)
    return {
        "exact_match": bool(all(agreement)),
        "token_agreement": agreement,
        "token_agreement_rate": float(sum(agreement) / len(agreement)),
        "first_mismatch": first,
    }


def _snapshot_layers(
    layers: Sequence[tuple[Tensor, Tensor]],
) -> tuple[tuple[Tensor, Tensor], ...]:
    return tuple((key.clone(), value.clone()) for key, value in layers)


def _layers_unchanged(
    layers: Sequence[tuple[Tensor, Tensor]],
    snapshot: Sequence[tuple[Tensor, Tensor]],
) -> bool:
    return all(
        torch.equal(actual, frozen)
        for pair, frozen_pair in zip(layers, snapshot, strict=True)
        for actual, frozen in zip(pair, frozen_pair, strict=True)
    )


def _cache_max_abs(left: Any, right: Any) -> float:
    errors = [
        float(torch.max(torch.abs(a.detach().float() - b.detach().float())).item())
        for left_pair, right_pair in zip(
            dynamic_cache_to_tensors(left), dynamic_cache_to_tensors(right), strict=True
        )
        for a, b in zip(left_pair, right_pair, strict=True)
    ]
    return max(errors, default=0.0)


def _load_expected_e4(entry: Mapping[str, Any]) -> dict[str, Any]:
    binding = entry.get("e4_case")
    if not isinstance(binding, Mapping):
        raise RuntimeError("E11 plan lacks E4 binding")
    path = PROJECT_ROOT / str(binding["path"])
    if canonicalized_sha256_file(path) != binding["sha256"]:
        raise RuntimeError("frozen E4 case hash changed")
    return json.loads(path.read_text(encoding="utf-8"))


def _evaluate_e4_reproduction(
    model: Any,
    pf_output: Any,
    tx_output: Any,
    continuation_ids: Tensor,
    expected_e4: Mapping[str, Any],
    *,
    logit_kwargs: Mapping[str, int],
) -> dict[str, Any]:
    observed = e4.build_continuation_quality(
        model,
        pf_output,
        tx_output,
        continuation_ids,
        logit_kwargs=dict(logit_kwargs),
    )
    if observed != expected_e4.get("continuation"):
        raise RuntimeError("E11 failed exact frozen E4 continuation reproduction")
    return {
        "exact": True,
        "e4_continuation_sha256": canonical_sha256(observed),
    }


def assert_public_payload(value: Any, *, key_path: tuple[str, ...] = ()) -> None:
    forbidden = ("decoded", "text", "token_ids", "input_ids", "prediction_ids")
    if isinstance(value, Mapping):
        for key, child in value.items():
            lowered = str(key).lower()
            if lowered in {"contains_decoded_text", "contains_token_id_arrays"}:
                if child is not False:
                    raise RuntimeError(
                        f"E11 privacy declaration must be false: "
                        f"{'.'.join(key_path + (str(key),))}"
                    )
                continue
            if any(term in lowered for term in forbidden):
                raise RuntimeError(f"forbidden E11 field: {'.'.join(key_path + (str(key),))}")
            assert_public_payload(child, key_path=key_path + (str(key),))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            assert_public_payload(child, key_path=key_path + (str(index),))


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
    prefix_ids = torch.tensor([rebuilt["target_prefix"]], device=device, dtype=torch.long)
    span_ids = torch.tensor([rebuilt["A"]], device=device, dtype=torch.long)
    continuation_64 = torch.tensor([rebuilt["B"]], device=device, dtype=torch.long)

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
        raise RuntimeError("E11 target-prefix prefill failed")
    source_layers = e1._extract_prefix_layers(prefix_cache)  # pylint: disable=protected-access
    source_snapshot = _snapshot_layers(source_layers)

    timing: dict[str, Any] = {"input_prefill": prefix_timed.sample}
    generated: dict[str, list[int]] = {}
    for path_id in entry["timing_order"]:
        ideal_cache = (
            _ideal_working_cache(model, prefix_cache, span_ids, logit_kwargs)
            if path_id == "ideal_b1"
            else None
        )
        operation = make_timed_horizon_operation(
            path_id,
            model=model,
            prefix_cache=prefix_cache,
            source_layers=source_layers,
            span_ids=span_ids,
            logit_kwargs=logit_kwargs,
            ideal_cache=ideal_cache,
        )
        timed = e1._timed_cuda_run(  # pylint: disable=protected-access
            operation,
            device=device,
            validator=_validate_timed_result,
            retain_result=True,
        )
        final_cache, generated_tensor = timed.result
        generated[path_id] = [int(value) for value in generated_tensor[0].cpu().tolist()]
        timing[path_id] = summarize_timing(
            timed.sample, path_id=path_id, dimensions=dimensions
        )
        timed.result = None
        del final_cache, generated_tensor, timed, ideal_cache

    endpoints: dict[str, Any] = {}
    for path_id in PATH_IDS:
        ideal_cache = (
            _ideal_working_cache(model, prefix_cache, span_ids, logit_kwargs)
            if path_id == "ideal_b1"
            else None
        )
        endpoints[path_id] = _endpoint_output(
            path_id,
            model=model,
            prefix_cache=prefix_cache,
            source_layers=source_layers,
            span_ids=span_ids,
            logit_kwargs=logit_kwargs,
            finish_phase=lambda _name: None,
            ideal_cache=ideal_cache,
        )
        del ideal_cache

    expected_e4 = _load_expected_e4(entry)
    reproduction = _evaluate_e4_reproduction(
        model,
        endpoints["pf"],
        endpoints["tx_b1"],
        continuation_64,
        expected_e4,
        logit_kwargs=logit_kwargs,
    )
    for path_id, e4_label in (("pf", "pf"), ("tx_b1", "tx_b1")):
        first64_hash = e4.token_hash(generated[path_id][:64])
        if first64_hash != expected_e4["continuation"][e4_label]["greedy_sha256"]:
            raise RuntimeError(f"E11 {path_id} failed E4 greedy-64 reproduction")

    split_cache = _ideal_working_cache(model, prefix_cache, span_ids, logit_kwargs)
    split_reference = model(
        input_ids=span_ids[:, -1:],
        past_key_values=split_cache,
        use_cache=True,
        **dict(logit_kwargs),
    )
    ideal_logit_error = float(
        torch.max(
            torch.abs(
                endpoints["ideal_b1"].logits.detach().float()
                - split_reference.logits.detach().float()
            )
        ).item()
    )
    ideal_cache_error = _cache_max_abs(
        endpoints["ideal_b1"].past_key_values, split_reference.past_key_values
    )
    if ideal_logit_error != 0.0 or ideal_cache_error != 0.0:
        raise RuntimeError("E11 Ideal-B1 failed split-schedule endpoint gate")

    common_tokens = torch.tensor([generated["pf"]], device=device, dtype=torch.long)
    pf_teacher = _teacher_logits(model, endpoints["pf"], common_tokens)
    paths: dict[str, Any] = {}
    for path_id in PATH_IDS:
        candidate_teacher = (
            pf_teacher
            if path_id == "pf"
            else _teacher_logits(model, endpoints[path_id], common_tokens)
        )
        paths[path_id] = {
            "pf_trajectory_alignment": aligned_distribution_metrics(
                pf_teacher, candidate_teacher
            ),
            "greedy_256": {
                "candidate_sha256": e4.token_hash(generated[path_id]),
                "pf_sha256": e4.token_hash(generated["pf"]),
                "candidate_vs_pf": sequence_comparison(
                    generated[path_id], generated["pf"]
                ),
            },
        }

    ideal_vs_pf_logits = aligned_distribution_metrics(
        pf_teacher, _teacher_logits(model, endpoints["ideal_b1"], common_tokens)
    )
    if not _layers_unchanged(source_layers, source_snapshot):
        raise RuntimeError("E11 mutated immutable recipient-prefix/source state")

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
        "source_start": SOURCE_START,
        "horizons": list(HORIZONS),
        "run_fingerprint": run_fingerprint,
        "protocol_sha256": PROTOCOL_SHA256,
        "shard": {"index": shard_index, "count": NUM_SHARDS},
        "oracle_address": True,
        "path_order": list(PATH_IDS),
        "timing_order": list(entry["timing_order"]),
        "token_hashes": entry["token_hashes"],
        "e4_case": entry["e4_case"],
        "correctness_gates": {
            "e4_pf_tx_continuation_exact": reproduction["exact"],
            "e4_continuation_sha256": reproduction["e4_continuation_sha256"],
            "pf_tx_first64_greedy_hashes_exact_e4": True,
            "ideal_split_endpoint_logit_max_abs": ideal_logit_error,
            "ideal_split_endpoint_cache_max_abs": ideal_cache_error,
            "ideal_split_endpoint_exact": True,
            "ideal_pf_trajectory_top1_agreement": float(
                sum(ideal_vs_pf_logits["top1_agreement"]) / MAX_HORIZON
            ),
            "immutable_prefix_source_state_unchanged": True,
        },
        "paths": paths,
        "timing": timing,
        "timing_scope": {
            "input_prefill_separate_and_not_credited": True,
            "single_trajectory_cumulative_horizons": True,
            "ideal_state_preparation_excluded": True,
            "quality_forwards_excluded": True,
            "fixed_horizon_ignores_eos": True,
            "analytical_bytes_not_measured_hbm": True,
        },
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
        "completed_at": e4.utc_now(),
    }
    assert_public_payload(payload)
    del (
        endpoints,
        split_reference,
        split_cache,
        pf_teacher,
        common_tokens,
        continuation_64,
        source_snapshot,
        source_layers,
        prefix_cache,
        prefix_ids,
        span_ids,
    )
    gc.collect()
    torch.cuda.empty_cache()
    return payload


def _require_vector(value: Any, *, length: int, boolean: bool, label: str) -> None:
    if not isinstance(value, list) or len(value) != length:
        raise RuntimeError(f"{label} vector length differs")
    if boolean:
        if any(not isinstance(item, bool) for item in value):
            raise RuntimeError(f"{label} must be Boolean")
    elif any(isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(float(item)) for item in value):
        raise RuntimeError(f"{label} must be finite numeric")


def _require_finite_tree(value: Any, *, label: str) -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            _require_finite_tree(child, label=f"{label}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _require_finite_tree(child, label=f"{label}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise RuntimeError(f"{label} contains a non-finite value")


def validate_timing_record(record: Mapping[str, Any], *, path_id: str) -> None:
    if record.get("path_id") != path_id:
        raise RuntimeError("E11 timing path identity differs")
    task = record.get("task_completion_cuda_ms_by_horizon")
    continuation = record.get("continuation_cuda_ms_by_horizon")
    expected = [str(value) for value in HORIZONS]
    if not isinstance(task, Mapping) or set(task) != set(expected):
        raise RuntimeError("E11 task horizon timing grid differs")
    if not isinstance(continuation, Mapping) or set(continuation) != set(expected):
        raise RuntimeError("E11 continuation timing grid differs")
    phases = record.get("phase_cuda_ms")
    if not isinstance(phases, Mapping) or not phases:
        raise RuntimeError("E11 phase timing is missing")
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) < 0.0
        for value in phases.values()
    ):
        raise RuntimeError("E11 phase timing is invalid")
    replay_names = {
        "pf": ("prefix_cache_clone", "parallel_model_forward"),
        "tx_b1": (
            "rope_coefficients",
            "position_map_and_value_copy",
            "prefix_cache_clone",
            "cache_concat",
            "boundary_model_forward",
        ),
        "ideal_b1": ("oracle_boundary_model_forward",),
    }[path_id]
    continuation_names = tuple(
        continuation_phase_name(previous, horizon)
        for previous, horizon in zip((0, *HORIZONS[:-1]), HORIZONS, strict=True)
    )
    if set(phases) != set(replay_names) | set(continuation_names):
        raise RuntimeError("E11 timing phase grid differs")
    replay_expected = sum(float(phases[name]) for name in replay_names)
    if not math.isclose(
        float(record.get("replay_completion_cuda_ms")),
        replay_expected,
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise RuntimeError("E11 replay timing does not equal its phase sum")
    values = [float(task[key]) for key in expected]
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise RuntimeError("E11 task timing is invalid")
    if any(right < left for left, right in zip(values, values[1:])):
        raise RuntimeError("E11 cumulative task timing is not monotone")
    cumulative = replay_expected
    for key, phase_name in zip(expected, continuation_names, strict=True):
        cumulative += float(phases[phase_name])
        if not math.isclose(float(task[key]), cumulative, rel_tol=0.0, abs_tol=1e-9):
            raise RuntimeError("E11 task timing does not equal cumulative phases")
        if not math.isclose(
            float(continuation[key]),
            cumulative - replay_expected,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise RuntimeError("E11 continuation timing differs from phase sum")
    cuda_total = float(record.get("cuda_end_to_end_ms_h256"))
    host_total = float(record.get("task_completion_host_wall_ms_h256"))
    host_minus = float(record.get("host_minus_cuda_ms_h256"))
    if not math.isclose(cuda_total, values[-1], rel_tol=0.0, abs_tol=1e-9):
        raise RuntimeError("E11 CUDA total differs from H=256 task timing")
    if not math.isclose(
        host_minus,
        max(0.0, host_total - cuda_total),
        rel_tol=0.0,
        abs_tol=1e-6,
    ):
        raise RuntimeError("E11 host-minus-CUDA timing differs")
    if bool(record.get("ideal_state_preparation_excluded")) != (path_id == "ideal_b1"):
        raise RuntimeError("E11 ideal timing scope differs")


def _validate_persisted_path_set(paths: Any) -> None:
    if not isinstance(paths, Mapping):
        raise RuntimeError("existing E11 paths must be an object")
    observed = tuple(paths)
    if len(observed) != len(PATH_IDS) or set(observed) != set(PATH_IDS):
        raise RuntimeError("existing E11 path grid differs")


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
        "source_start": SOURCE_START,
        "horizons": list(HORIZONS),
        "run_fingerprint": run_fingerprint,
        "protocol_sha256": PROTOCOL_SHA256,
        "shard": {"index": shard_index, "count": NUM_SHARDS},
        "oracle_address": True,
        "path_order": list(PATH_IDS),
        "timing_order": entry["timing_order"],
        "token_hashes": entry["token_hashes"],
        "e4_case": entry.get("e4_case"),
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise RuntimeError(f"existing E11 case identity differs: {key}")
    gates = payload.get("correctness_gates", {})
    for gate in (
        "e4_pf_tx_continuation_exact",
        "pf_tx_first64_greedy_hashes_exact_e4",
        "ideal_split_endpoint_exact",
        "immutable_prefix_source_state_unchanged",
    ):
        if gates.get(gate) is not True:
            raise RuntimeError(f"existing E11 correctness gate failed: {gate}")
    if (
        gates.get("ideal_split_endpoint_logit_max_abs") != 0.0
        or gates.get("ideal_split_endpoint_cache_max_abs") != 0.0
    ):
        raise RuntimeError("existing E11 Ideal-B1 endpoint error differs")
    paths = payload.get("paths")
    _validate_persisted_path_set(paths)
    for path_id in PATH_IDS:
        aligned = paths[path_id]["pf_trajectory_alignment"]
        for field in ("kl_pf_to_candidate_nats", "js_nats", "total_variation"):
            _require_vector(aligned.get(field), length=MAX_HORIZON, boolean=False, label=f"{path_id}.{field}")
        _require_vector(aligned.get("top1_agreement"), length=MAX_HORIZON, boolean=True, label=f"{path_id}.top1")
        _require_vector(paths[path_id]["greedy_256"]["candidate_vs_pf"].get("token_agreement"), length=MAX_HORIZON, boolean=True, label=f"{path_id}.greedy")
    timing = payload.get("timing")
    if not isinstance(timing, Mapping) or set(timing) != {"input_prefill", *PATH_IDS}:
        raise RuntimeError("existing E11 timing grid differs")
    for path_id in PATH_IDS:
        validate_timing_record(timing[path_id], path_id=path_id)
    _require_finite_tree(payload, label="case")
    assert_public_payload(payload)


def finalize_if_complete(
    output_root: Path, manifest: Mapping[str, Any], *, require_complete: bool
) -> dict[str, Any] | None:
    evidence = []
    for entry in manifest["plan"]:
        shard = int(entry["global_index"]) % NUM_SHARDS
        path = case_artifact_path(output_root, entry, shard_index=shard)
        if not path.is_file():
            if require_complete:
                raise RuntimeError(f"missing E11 case {entry['case_id']}")
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        validate_existing_case(
            payload,
            entry,
            run_fingerprint=str(manifest["run_fingerprint"]),
            shard_index=shard,
        )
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
        "all_correctness_gates_passed": True,
        "case_evidence": evidence,
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
        "completed_at": e4.utc_now(),
    }
    path = output_root / "completion.json"
    if not path.exists():
        e4.atomic_create_json(path, completion)
        return completion
    existing = json.loads(path.read_text(encoding="utf-8"))
    if {key: value for key, value in existing.items() if key != "completed_at"} != {
        key: value for key, value in completion.items() if key != "completed_at"
    }:
        raise RuntimeError("existing E11 completion differs")
    return existing


def warmup(
    *,
    model: Any,
    rebuilt: Mapping[str, Sequence[int]],
    device: torch.device,
    logit_kwargs: Mapping[str, int],
) -> None:
    prefix_ids = torch.tensor([rebuilt["target_prefix"]], device=device, dtype=torch.long)
    span_ids = torch.tensor([rebuilt["A"]], device=device, dtype=torch.long)
    prefix_cache = model(
        input_ids=prefix_ids, use_cache=True, **dict(logit_kwargs)
    ).past_key_values
    source_layers = e1._extract_prefix_layers(prefix_cache)  # pylint: disable=protected-access
    for _ in range(WARMUPS):
        for path_id in PATH_IDS:
            ideal_cache = (
                _ideal_working_cache(model, prefix_cache, span_ids, logit_kwargs)
                if path_id == "ideal_b1"
                else None
            )
            result = make_timed_horizon_operation(
                path_id,
                model=model,
                prefix_cache=prefix_cache,
                source_layers=source_layers,
                span_ids=span_ids,
                logit_kwargs=logit_kwargs,
                ideal_cache=ideal_cache,
            )(lambda _name: None)
            del result, ideal_cache
            torch.cuda.synchronize(device)
    del prefix_cache, source_layers, prefix_ids, span_ids
    gc.collect()
    torch.cuda.empty_cache()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--finalize-only", action="store_true")
    parser.add_argument("--config", type=Path, default=Path("configs/models/smollm2-1.7b-base.yaml"))
    parser.add_argument("--model-root", type=Path, default=Path("artifacts/models/smollm2-1.7b-base"))
    parser.add_argument("--dataset-root", type=Path, default=Path("artifacts/datasets/wikitext"))
    parser.add_argument("--sample-manifest", type=Path, default=E4_SAMPLE_MANIFEST)
    parser.add_argument("--dataset-log", type=Path, default=Path("results/environment/remote/e4_wikitext_dataset_manifest.json"))
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--shard-index", type=int, choices=(0, 1))
    parser.add_argument("--num-shards", type=int, default=NUM_SHARDS)
    parser.add_argument(
        "--physical-gpu-index",
        type=int,
        choices=(REPORTABLE_PHYSICAL_GPU_INDEX,),
    )
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    for field in ("config", "model_root", "dataset_root", "sample_manifest", "dataset_log", "output_root"):
        setattr(args, field, resolve_project_path(getattr(args, field)))
    if args.prepare_only and args.finalize_only:
        raise ValueError("--prepare-only and --finalize-only are mutually exclusive")
    if args.num_shards != NUM_SHARDS:
        raise ValueError("reportable E11 requires exactly two shards")

    sample_manifest = e4.load_verified_sample_manifest(args.sample_manifest)
    e4.verify_dataset_log(args.dataset_log)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config["model_revision"] != MODEL_REVISION:
        raise RuntimeError("E11 model revision differs")
    if config["torch_dtype"] != "bfloat16" or config["attention_implementation"] != "eager":
        raise RuntimeError("E11 is frozen to BF16 eager attention")
    plan = primary_case_plan(sample_manifest, bind_e4_cases=True)
    provenance = provenance_hashes(args.config, args.dataset_log)
    fingerprint = build_fingerprint_payload(plan, provenance)

    if args.prepare_only:
        manifest, path = ensure_prepared_manifest(args.output_root, fingerprint)
        print(json.dumps({"action": "prepared", "path": str(path), "planned_cases": len(plan), "run_fingerprint": manifest["run_fingerprint"]}))
        return

    manifest, manifest_path = require_prepared_manifest(args.output_root, fingerprint)
    if args.finalize_only:
        completion = finalize_if_complete(args.output_root, manifest, require_complete=True)
        print(json.dumps({"action": "finalized", "complete_cases": completion["complete_cases"]}))
        return

    if sys.version_info[:2] != EXPECTED_PYTHON:
        raise RuntimeError(
            f"E11 requires CPython {EXPECTED_PYTHON[0]}.{EXPECTED_PYTHON[1]}"
        )
    if transformers.__version__ != EXPECTED_TRANSFORMERS_VERSION:
        raise RuntimeError(f"E11 requires transformers {EXPECTED_TRANSFORMERS_VERSION}, got {transformers.__version__}")
    if torch.__version__ != EXPECTED_TORCH_VERSION or torch.version.cuda != EXPECTED_CUDA_RUNTIME:
        raise RuntimeError(
            f"E11 requires torch {EXPECTED_TORCH_VERSION}/CUDA {EXPECTED_CUDA_RUNTIME}; "
            f"got {torch.__version__}/{torch.version.cuda}"
        )
    if args.shard_index is None or args.physical_gpu_index is None:
        raise ValueError("E11 GPU execution requires shard and physical GPU indices")
    if args.physical_gpu_index != REPORTABLE_PHYSICAL_GPU_INDEX:
        raise RuntimeError(
            "reportable E11 v1.4 is frozen to physical GPU "
            f"{REPORTABLE_PHYSICAL_GPU_INDEX}"
        )
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.physical_gpu_index):
        raise RuntimeError("run E11 through the GPU guard with the declared physical GPU")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("GPU guard must expose exactly one CUDA device")
    device = torch.device("cuda:0")
    guard = e4.latest_guard_preflight(args.physical_gpu_index)
    cublas = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if cublas != EXPECTED_CUBLAS_WORKSPACE_CONFIG:
        raise RuntimeError(
            "E11 requires CUBLAS_WORKSPACE_CONFIG="
            f"{EXPECTED_CUBLAS_WORKSPACE_CONFIG}; got {cublas!r}"
        )
    gpu_name = torch.cuda.get_device_name(device)
    if "RTX PRO 6000" not in gpu_name:
        raise RuntimeError(f"E11 requires an RTX PRO 6000, got {gpu_name}")

    model_path = args.model_root / MODEL_REVISION
    e4.verify_tokenizer_files(model_path, sample_manifest)
    e4.verify_model_files(model_path, PROJECT_ROOT / "results/environment/remote/model_manifest_smollm2_1.7b.json")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    token_stream = e4.rebuild_token_stream(args.dataset_root, tokenizer, sample_manifest)
    e4.verify_all_manifest_token_hashes(token_stream, sample_manifest)

    torch.manual_seed(ORDER_SEED + args.shard_index)
    torch.cuda.set_device(device)
    torch.cuda.manual_seed_all(ORDER_SEED + args.shard_index)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    ).to(device).eval()
    if rotary_family(model) != "llama" or int(model.config.max_position_embeddings) != 8192:
        raise RuntimeError("E11 expected native Llama RoPE within 8192 positions")
    architecture = (
        int(model.config.num_hidden_layers),
        int(model.config.num_key_value_heads),
        int(model.config.hidden_size) // int(model.config.num_attention_heads),
    )
    if architecture != (EXPECTED_LAYERS, EXPECTED_KV_HEADS, EXPECTED_HEAD_DIM):
        raise RuntimeError(f"E11 architecture differs: {architecture}")
    if str(model.config._attn_implementation) != "eager":
        raise RuntimeError("E11 loaded model did not retain eager attention")
    dimensions = e1._model_dimensions(model)  # pylint: disable=protected-access
    logit_name, logit_kwargs = e1._last_logit_kwarg(model)  # pylint: disable=protected-access

    selected = shard_plan(plan, shard_index=args.shard_index, num_shards=args.num_shards)
    shard_path = args.output_root / "shards" / f"shard-{args.shard_index:03d}-of-002.json"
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
            "visible_gpu": gpu_name,
            "physical_gpu_index": args.physical_gpu_index,
            "cublas_workspace_config": cublas,
            "deterministic_algorithms": True,
            "last_logit_forward_kwarg": logit_name,
            "manifest_sha256": canonicalized_sha256_file(manifest_path),
            "guard_preflight": guard,
        },
        "started_at": e4.utc_now(),
    }
    if shard_path.exists() and not args.resume:
        raise FileExistsError(f"E11 shard already exists: {shard_path}")
    if shard_path.exists():
        prior = json.loads(shard_path.read_text(encoding="utf-8"))
        if prior.get("run_fingerprint") != manifest["run_fingerprint"]:
            raise RuntimeError("E11 shard resume fingerprint differs")
        state["resumed_from_sha256"] = canonicalized_sha256_file(shard_path)
    e4.atomic_replace_json(shard_path, state)

    pending = []
    for entry in selected:
        path = case_artifact_path(args.output_root, entry, shard_index=args.shard_index)
        if path.exists():
            if not args.resume:
                raise FileExistsError(f"E11 case exists: {path}")
            payload = json.loads(path.read_text(encoding="utf-8"))
            validate_existing_case(payload, entry, run_fingerprint=manifest["run_fingerprint"], shard_index=args.shard_index)
            state["resume_skipped_cases"].append({"case_id": entry["case_id"], "sha256": canonicalized_sha256_file(path)})
        else:
            pending.append(entry)

    failures = []
    with torch.inference_mode():
        if pending:
            rebuilt = e4.reconstruct_regime_tokens(token_stream, sample_manifest["warmup"], PRIMARY_REGIME)
            warmup(model=model, rebuilt=rebuilt, device=device, logit_kwargs=logit_kwargs)
            state["warmup"] = {"sample_id": sample_manifest["warmup"]["sample_id"], "paths": list(PATH_IDS), "invocations_per_path": WARMUPS, "complete": True}
            e4.atomic_replace_json(shard_path, state)
        for entry in pending:
            path = case_artifact_path(args.output_root, entry, shard_index=args.shard_index)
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
                state["completed_cases"].append({"case_id": entry["case_id"], "sha256": canonicalized_sha256_file(path)})
                e4.atomic_replace_json(shard_path, state)
                print(json.dumps({"action": "complete", "case_id": entry["case_id"]}))
            except Exception as exc:  # pragma: no cover - guarded remote execution
                failure = {"case_id": entry["case_id"], "type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
                failures.append(failure)
                state["failures"].append(failure)
                e4.atomic_replace_json(shard_path, state)
                break

    state["status"] = "failed" if failures else "complete"
    state["completed_at"] = e4.utc_now()
    e4.atomic_replace_json(shard_path, state)
    if failures:
        raise RuntimeError(f"E11 shard failed: {failures[0]['message']}")
    finalize_if_complete(args.output_root, manifest, require_complete=False)
    print(json.dumps({"action": "shard_complete", "shard": args.shard_index}))


if __name__ == "__main__":
    main()
