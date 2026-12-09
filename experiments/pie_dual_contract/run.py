#!/usr/bin/env python3
"""Run the sequentially frozen A11 PIE dual-contract experiment.

The author checkout is imported read-only.  Public case artifacts contain only
hashes, lengths, booleans, and numeric measurements; no source code, labels,
decoded predictions, or generated token IDs are written.
"""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import gc
import gzip
import hashlib
import importlib.util
import json
import math
import os
import pickle
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn.functional as F


PROTOCOL_ID = "a11-pie-dual-contract-v1.1"
MANIFEST_SCHEMA = "a11-pie-dual-contract-manifest-v2"
CASE_SCHEMA = "a11-pie-dual-contract-case-v2"
CONTROL_SCHEMA = "a11-pie-dual-contract-controls-v2"
COMPLETION_SCHEMA = "a11-pie-dual-contract-completion-v2"
INVOCATION_SCHEMA = "a11-pie-invocation-v2"
FAILURE_SCHEMA = "a11-pie-failure-v2"
STAGE2_GATE_SCHEMA = "a11-pie-stage2-gate-v2"
ANALYSIS_SCHEMA = "a11-pie-dual-contract-analysis-v2"
MODEL_REVISION = "c919139c3a9b4070729c8b2cca4847ab29ca8d94"
PIE_COMMIT = "b1cd08eb494c51905c6f34797458adf7f78289c6"
DATASET_SHA256 = "0296d2ef679a913646e41d0563552a725ae2bdfc7e5b798d814c48f767c2efd6"
HORIZON = 64
HORIZONS = (1, 4, 16, 64)
EXPECTED_TRANSFORMERS_VERSION = "4.39.1"
EXPECTED_PHYSICAL_GPU = int(os.environ.get("KV_RELOCATION_PHYSICAL_GPU", "1"))
V1_MANIFEST_SHA256 = "f65e9fe2f4b6a31288782b9e2c43a70ad99071462253791e3fbca151ce9400d7"
V1_CONTROLS_SHA256 = "e3a8a521e0286d03d47d691d76e7e92871b1454c8f5f8826ae49d72beff34fd9"
EXPECTED_EXCLUDED_RECEIPTS = [
    {
        "bytes": 165176,
        "content_loaded": False,
        "opaque_id": "released_kernel_reference_current_ids_v1.json",
        "sha256": "0a125c8e193dd525ec52a073c0f12cdb7c313450d63ca7ade6acded469bac59e",
    }
]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = PROJECT_ROOT / "experiments/pie_dual_contract/PROTOCOL.md"
SOURCE_DIR = PROJECT_ROOT / "experiments/pie_dual_contract"
V11_MANIFEST_RELATIVE = Path("results/a11/pie_dual_contract_v1_1/manifest.json")
V11_RAW_RELATIVE = Path("results/a11/pie_dual_contract_v1_1/raw")
V11_ANALYSIS_RELATIVE = Path("results/a11/pie_dual_contract_v1_1/analysis")


@dataclass(frozen=True)
class Endpoint:
    logits: torch.Tensor
    cache: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    update_event: torch.cuda.Event | None = None
    endpoint_event: torch.cuda.Event | None = None


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def token_sha256(token_ids: Sequence[int]) -> str:
    digest = hashlib.sha256()
    for token_id in token_ids:
        digest.update(int(token_id).to_bytes(4, "little", signed=False))
    return digest.hexdigest()


def continuation_forwards_for_completion(horizon: int) -> int:
    if isinstance(horizon, bool) or horizon < 1:
        raise ValueError("completion horizon must be positive")
    return horizon - 1


def text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as handle:
            temporary = handle.name
            handle.write(canonical_bytes(payload))
            handle.write(b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def atomic_json_create_new(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as handle:
            temporary = handle.name
            handle.write(canonical_bytes(payload))
            handle.write(b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return payload


def validate_manifest(path: Path) -> dict[str, Any]:
    manifest = load_json(path)
    fingerprint = manifest.get("run_fingerprint")
    without = dict(manifest)
    without.pop("run_fingerprint", None)
    if (
        manifest.get("schema_version") != MANIFEST_SCHEMA
        or manifest.get("protocol_id") != PROTOCOL_ID
        or fingerprint != canonical_sha256(without)
    ):
        raise RuntimeError("invalid A11 manifest identity")
    protocol = manifest.get("protocol")
    if not isinstance(protocol, Mapping) or protocol.get("sha256") != canonicalized_sha256_file(
        PROTOCOL_PATH
    ):
        raise RuntimeError("A11 protocol changed after manifest preparation")
    source_hashes = manifest.get("source_hashes")
    if not isinstance(source_hashes, Mapping):
        raise RuntimeError("A11 source hashes missing")
    for name, expected in source_hashes.items():
        source = SOURCE_DIR / str(name)
        if not source.is_file() or expected != canonicalized_sha256_file(source):
            raise RuntimeError(f"A11 source changed after manifest preparation: {name}")
    firewall = manifest.get("outcome_firewall")
    old_stop = (
        firewall.get("v1_0_control_stop") if isinstance(firewall, Mapping) else None
    )
    if (
        not isinstance(firewall, Mapping)
        or firewall.get("formal_model_forward_before_manifest") is not False
        or firewall.get("v1_1_model_forward_before_manifest") is not False
        or firewall.get("v1_0_control_forward_before_manifest") is not True
        or firewall.get("preexisting_e9_payload_loaded") is not False
        or firewall.get("excluded_result_receipts") != EXPECTED_EXCLUDED_RECEIPTS
        or not isinstance(old_stop, Mapping)
        or old_stop.get("manifest_sha256") != V1_MANIFEST_SHA256
        or old_stop.get("controls_sha256") != V1_CONTROLS_SHA256
    ):
        raise RuntimeError("A11 outcome firewall is not intact")
    execution = manifest.get("execution")
    if (
        not isinstance(execution, Mapping)
        or execution.get("timing_horizons") != list(HORIZONS)
        or execution.get("stage2_paths") != ["pf", "pie_released", "pie_b1"]
        or execution.get("stage3_paths") != ["pf", "suffix30"]
        or execution.get("timing_reference") != "one_chunk_target_prefix_pf"
        or execution.get("quality_anchors")
        != {
            "pie_released": "recipient_gold_author_boundary",
            "pie_b1": "recipient_gold_standard_boundary",
            "suffix30": "recipient_gold_suffix30_schedule",
        }
        or execution.get("manifest_relative_path") != str(V11_MANIFEST_RELATIVE)
        or execution.get("raw_output_relative_path") != str(V11_RAW_RELATIVE)
        or execution.get("analysis_output_relative_path") != str(V11_ANALYSIS_RELATIVE)
    ):
        raise RuntimeError("A11 frozen path or timing grid mismatch")
    return manifest


def validate_runtime(manifest: Mapping[str, Any]) -> dict[str, Any]:
    import fuzzywuzzy
    import huggingface_hub
    import numpy
    import tokenizers
    import transformers

    if transformers.__version__ != EXPECTED_TRANSFORMERS_VERSION:
        raise RuntimeError(
            f"A11 requires transformers {EXPECTED_TRANSFORMERS_VERSION}, got "
            f"{transformers.__version__}"
        )
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError(
            "A11 must see exactly one logical CUDA device via CUDA_VISIBLE_DEVICES=1"
        )
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible != str(EXPECTED_PHYSICAL_GPU):
        raise RuntimeError("A11 is authorized only with CUDA_VISIBLE_DEVICES=1")
    props = torch.cuda.get_device_properties(0)
    runtime = {
        "python": sys.version,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_build": torch.version.cuda,
        "tokenizers": tokenizers.__version__,
        "huggingface_hub": huggingface_hub.__version__,
        "numpy": numpy.__version__,
        "fuzzywuzzy": fuzzywuzzy.__version__,
        "levenshtein_available": importlib.util.find_spec("Levenshtein") is not None,
        "visible_devices": visible,
        "logical_device": 0,
        "physical_device": EXPECTED_PHYSICAL_GPU,
        "gpu_name": props.name,
        "gpu_total_memory": props.total_memory,
    }
    expected = manifest.get("execution", {}).get("expected_runtime")
    if not isinstance(expected, Mapping):
        raise RuntimeError("A11 expected runtime is missing from the manifest")
    comparable = {key: runtime.get(key) for key in expected}
    if comparable != dict(expected):
        raise RuntimeError(
            f"A11 runtime differs from the frozen manifest: {comparable} != {expected}"
        )
    return runtime


def gpu_process_snapshot(*, allow_current_process: bool) -> dict[str, Any]:
    query = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    gpu_rows = (
        subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,memory.used,utilization.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        .stdout.strip()
        .splitlines()
    )
    if len(gpu_rows) <= EXPECTED_PHYSICAL_GPU:
        raise RuntimeError("physical GPU 1 is missing")
    target = [piece.strip() for piece in gpu_rows[EXPECTED_PHYSICAL_GPU].split(",")]
    if int(target[0]) != EXPECTED_PHYSICAL_GPU:
        raise RuntimeError("unexpected nvidia-smi GPU ordering")
    target_uuid = target[1]
    target_processes = []
    if query:
        for row in query.splitlines():
            pieces = [piece.strip() for piece in row.split(",")]
            if pieces and pieces[0] == target_uuid:
                target_processes.append(row)
    external = []
    for row in target_processes:
        pieces = [piece.strip() for piece in row.split(",")]
        pid = int(pieces[1]) if len(pieces) > 1 else -1
        if not (allow_current_process and pid == os.getpid()):
            external.append(row)
    return {
        "checked_at_utc": utc_now(),
        "target_gpu_row": gpu_rows[EXPECTED_PHYSICAL_GPU],
        "compute_process_query_sha256": hashlib.sha256(query.encode()).hexdigest(),
        "target_compute_processes": len(target_processes),
        "external_target_compute_processes": external,
    }


def gpu_preflight() -> dict[str, Any]:
    snapshot = gpu_process_snapshot(allow_current_process=False)
    conflicting = snapshot["external_target_compute_processes"]
    if conflicting:
        raise RuntimeError(
            "physical GPU 1 has pre-existing compute processes: "
            + "; ".join(conflicting)
        )
    snapshot["preexisting_target_compute_processes"] = 0
    return snapshot


def gpu_postflight() -> dict[str, Any]:
    snapshot = gpu_process_snapshot(allow_current_process=True)
    if snapshot["external_target_compute_processes"]:
        raise RuntimeError(
            "physical GPU 1 acquired an external compute process during A11"
        )
    return snapshot


def import_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_author_modules(pie_repo: Path):
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=pie_repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if head != PIE_COMMIT:
        raise RuntimeError("PIE checkout revision mismatch")
    if subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=pie_repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout:
        raise RuntimeError("PIE checkout must be clean")
    sys.path.insert(0, str(pie_repo))
    model_module = import_file(
        "a11_author_model", pie_repo / "my_modeling_llama_recomputedynamic.py"
    )
    archive_module = import_file(
        "a11_author_archive", pie_repo / "archive_data/utils.py"
    )
    line_module = import_file("a11_author_line", pie_repo / "model/utils.py")
    metric_module = import_file(
        "a11_author_metrics", pie_repo / "evaluation/metrics.py"
    )
    return model_module, archive_module, line_module, metric_module


def validate_external_sources(
    pie_repo: Path, snapshot: Path, manifest: Mapping[str, Any]
) -> None:
    sources = manifest.get("sources")
    if not isinstance(sources, Mapping):
        raise RuntimeError("A11 external source identities are missing")
    pie_identity = sources.get("pie")
    if (
        not isinstance(pie_identity, Mapping)
        or pie_identity.get("commit") != PIE_COMMIT
    ):
        raise RuntimeError("A11 PIE identity mismatch")
    pie_files = pie_identity.get("files")
    if not isinstance(pie_files, Mapping):
        raise RuntimeError("A11 PIE source hashes are missing")
    for relative, expected in pie_files.items():
        path = pie_repo / str(relative)
        if not path.is_file() or canonicalized_sha256_file(path) != expected:
            raise RuntimeError(f"A11 PIE source hash mismatch: {relative}")

    model_identity = sources.get("model")
    if (
        not isinstance(model_identity, Mapping)
        or model_identity.get("revision") != MODEL_REVISION
        or snapshot.name != MODEL_REVISION
    ):
        raise RuntimeError("A11 model revision mismatch")
    model_files = model_identity.get("files")
    if not isinstance(model_files, Mapping):
        raise RuntimeError("A11 model file hashes are missing")
    for name, descriptor in model_files.items():
        if not isinstance(descriptor, Mapping):
            raise RuntimeError(f"invalid A11 model descriptor: {name}")
        path = snapshot / str(name)
        if (
            not path.is_file()
            or path.stat().st_size != int(descriptor["bytes"])
            or canonicalized_sha256_file(path) != descriptor["sha256"]
        ):
            raise RuntimeError(f"A11 model/tokenizer file mismatch: {name}")


def cache_length(cache: Sequence[Sequence[torch.Tensor]]) -> int:
    lengths = {int(layer[0].shape[-2]) for layer in cache}
    lengths.update(int(layer[1].shape[-2]) for layer in cache)
    if len(lengths) != 1:
        raise RuntimeError(f"inconsistent cache lengths: {lengths}")
    return lengths.pop()


def clone_cache(
    cache: Sequence[Sequence[torch.Tensor]],
) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    return tuple((layer[0].clone(), layer[1].clone()) for layer in cache)


def endpoints_exact(left: Endpoint, right: Endpoint) -> bool:
    return bool(
        torch.equal(left.logits, right.logits)
        and len(left.cache) == len(right.cache)
        and all(
            torch.equal(left_k, right_k) and torch.equal(left_v, right_v)
            for (left_k, left_v), (right_k, right_v) in zip(
                left.cache, right.cache, strict=True
            )
        )
    )


def prefix_cache_view(
    cache: Sequence[Sequence[torch.Tensor]], length: int
) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    if isinstance(length, bool) or not isinstance(length, int) or length < 0:
        raise ValueError("invalid cache slice length")
    if length > cache_length(cache):
        raise ValueError("cache slice exceeds source length")
    return tuple(
        (
            layer[0][..., :length, :],
            layer[1][..., :length, :],
        )
        for layer in cache
    )


def endpoint_pf(
    model, input_ids: torch.Tensor, old_cache, delete_start: int
) -> Endpoint:
    prefix = prefix_cache_view(old_cache, delete_start)
    output = model(input_ids[:, delete_start:], past_key_values=prefix, use_cache=True)
    if cache_length(output.past_key_values) != int(input_ids.shape[-1]):
        raise RuntimeError("PF endpoint cache length mismatch")
    return Endpoint(output.logits[:, -1, :], output.past_key_values)


def endpoint_pf_split(
    model, input_ids: torch.Tensor, old_cache, delete_start: int
) -> Endpoint:
    prefix = prefix_cache_view(old_cache, delete_start)
    body = model(input_ids[:, delete_start:-1], past_key_values=prefix, use_cache=True)
    output = model(
        input_ids[:, -1:], past_key_values=body.past_key_values, use_cache=True
    )
    if cache_length(output.past_key_values) != int(input_ids.shape[-1]):
        raise RuntimeError("PF-split endpoint cache length mismatch")
    return Endpoint(output.logits[:, -1, :], output.past_key_values)


def suffix30_token_count(input_ids: torch.Tensor, delete_end: int) -> int:
    unchanged_suffix = int(input_ids.shape[-1]) - delete_end
    if unchanged_suffix < 1:
        raise RuntimeError("suffix30 requires a non-empty unchanged suffix")
    return max(1, math.ceil(0.30 * unchanged_suffix))


def endpoint_pf_suffix_schedule(
    model,
    input_ids: torch.Tensor,
    old_cache,
    delete_start: int,
    suffix_tokens: int,
) -> Endpoint:
    """Recipient-gold endpoint with the same final chunk as suffix repair."""

    target_length = int(input_ids.shape[-1])
    split = target_length - suffix_tokens
    if not delete_start < split < target_length:
        raise RuntimeError("invalid PF suffix-schedule split")
    prefix = prefix_cache_view(old_cache, delete_start)
    body = model(
        input_ids[:, delete_start:split], past_key_values=prefix, use_cache=True
    )
    output = model(
        input_ids[:, split:], past_key_values=body.past_key_values, use_cache=True
    )
    if cache_length(output.past_key_values) != target_length:
        raise RuntimeError("PF suffix-schedule endpoint cache length mismatch")
    return Endpoint(output.logits[:, -1, :], output.past_key_values)


def pie_update(
    model,
    input_ids: torch.Tensor,
    old_cache,
    delete_start: int,
    delete_end: int,
) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    inserted = input_ids[:, delete_start:delete_end]
    attention_mask = torch.ones(
        (1, delete_end), device=input_ids.device, dtype=torch.long
    )
    output = model(
        inserted,
        attention_mask=attention_mask,
        past_key_values=old_cache,
        delete_start=delete_start,
        delete_end=delete_end,
        use_cache=True,
    )
    if cache_length(output.past_key_values) != int(input_ids.shape[-1]):
        raise RuntimeError("PIE update cache length mismatch")
    return output.past_key_values


def endpoint_from_recompute_positions(
    model,
    token_ids: torch.Tensor,
    full_cache,
    positions: torch.Tensor,
) -> Endpoint:
    attention_mask = torch.ones(
        (1, cache_length(full_cache)), device=token_ids.device, dtype=torch.long
    )
    output = model(
        token_ids,
        attention_mask=attention_mask,
        past_key_values=full_cache,
        recompute_list=positions,
        use_cache=True,
    )
    if cache_length(output.past_key_values) != cache_length(full_cache):
        raise RuntimeError("position refresh changed cache length")
    return Endpoint(output.logits[:, -1, :], output.past_key_values)


def endpoint_pie_released(
    model,
    input_ids: torch.Tensor,
    old_cache,
    delete_start: int,
    delete_end: int,
) -> Endpoint:
    updated = pie_update(model, input_ids, old_cache, delete_start, delete_end)
    position = torch.tensor(
        [int(input_ids.shape[-1]) - 1], device=input_ids.device, dtype=torch.long
    )
    return endpoint_from_recompute_positions(
        model, input_ids[:, -1:], updated, position
    )


def endpoint_pie_b1(
    model,
    input_ids: torch.Tensor,
    old_cache,
    delete_start: int,
    delete_end: int,
) -> Endpoint:
    """Build a standard causal endpoint from the released PIE-mapped cache."""

    updated = pie_update(model, input_ids, old_cache, delete_start, delete_end)
    prefix = prefix_cache_view(updated, int(input_ids.shape[-1]) - 1)
    output = model(input_ids[:, -1:], past_key_values=prefix, use_cache=True)
    if cache_length(output.past_key_values) != int(input_ids.shape[-1]):
        raise RuntimeError("PIE-B1 endpoint cache length mismatch")
    return Endpoint(output.logits[:, -1, :], output.past_key_values)


def endpoint_suffix30(
    model,
    input_ids: torch.Tensor,
    old_cache,
    delete_start: int,
    delete_end: int,
) -> tuple[Endpoint, int]:
    updated = pie_update(model, input_ids, old_cache, delete_start, delete_end)
    k = suffix30_token_count(input_ids, delete_end)
    start = int(input_ids.shape[-1]) - k
    if start < delete_end:
        raise RuntimeError("suffix30 would enter the inserted region")
    prefix = prefix_cache_view(updated, start)
    output = model(input_ids[:, start:], past_key_values=prefix, use_cache=True)
    if cache_length(output.past_key_values) != int(input_ids.shape[-1]):
        raise RuntimeError("suffix30 endpoint cache length mismatch")
    return Endpoint(output.logits[:, -1, :], output.past_key_values), k


def distribution_metrics(
    p_logits: torch.Tensor, q_logits: torch.Tensor
) -> dict[str, Any]:
    p_log = F.log_softmax(p_logits.float(), dim=-1)
    q_log = F.log_softmax(q_logits.float(), dim=-1)
    p = p_log.exp()
    q = q_log.exp()
    m = 0.5 * (p + q)
    log_m = torch.log(m.clamp_min(torch.finfo(m.dtype).tiny))
    kl = torch.sum(p * (p_log - q_log), dim=-1)
    js = 0.5 * (
        torch.sum(p * (p_log - log_m), dim=-1) + torch.sum(q * (q_log - log_m), dim=-1)
    )
    tv = 0.5 * torch.sum(torch.abs(p - q), dim=-1)
    return {
        "kl_reference_to_candidate": float(kl.item()),
        "js": float(js.item()),
        "total_variation": float(tv.item()),
        "top1_agreement": bool(
            torch.argmax(p_logits, dim=-1).item()
            == torch.argmax(q_logits, dim=-1).item()
        ),
    }


def valid_distribution_payload(payload: Any) -> bool:
    return bool(
        isinstance(payload, Mapping)
        and isinstance(payload.get("top1_agreement"), bool)
        and all(
            math.isfinite(float(payload.get(name, float("nan"))))
            for name in ("kl_reference_to_candidate", "js", "total_variation")
        )
    )


def valid_control_row(row: Mapping[str, Any], target_length: int) -> bool:
    repeatability = row.get("same_schedule_repeatability")
    expected_repeatability = {
        "pf_one_chunk_exact",
        "pf_split_exact",
        "pf_author_boundary_exact",
        "pf_suffix30_schedule_exact",
    }
    endpoint_lengths = row.get("endpoint_cache_lengths")
    layers = row.get("layers")
    diagnostics = (
        "pf_schedule",
        "recipient_gold_author_boundary_schedule",
        "pie_released_vs_standard_boundary",
        "recipient_gold_author_vs_pie_released",
        "recipient_gold_standard_vs_pie_b1",
    )
    return bool(
        row.get("passed") is True
        and row.get("input_cache_unmodified") is True
        and row.get("finite_endpoint_logits") is True
        and isinstance(repeatability, Mapping)
        and set(repeatability) == expected_repeatability
        and all(value is True for value in repeatability.values())
        and isinstance(endpoint_lengths, Mapping)
        and endpoint_lengths
        and set(int(value) for value in endpoint_lengths.values()) == {target_length}
        and isinstance(layers, list)
        and layers
        and all(
            layer.get("prefix_k_exact") is True
            and layer.get("prefix_v_exact") is True
            and layer.get("suffix_k_exact") is True
            and layer.get("suffix_v_exact") is True
            and float(layer.get("suffix_k_max_abs", float("nan"))) == 0.0
            for layer in layers
        )
        and all(valid_distribution_payload(row.get(name)) for name in diagnostics)
    )


def advance(model, token_id: int, cache) -> Endpoint:
    token = torch.tensor([[token_id]], device="cuda", dtype=torch.long)
    output = model(token, past_key_values=cache, use_cache=True)
    return Endpoint(output.logits[:, -1, :], output.past_key_values)


def greedy_tokens(model, endpoint: Endpoint, horizon: int = HORIZON) -> list[int]:
    logits = endpoint.logits
    cache = endpoint.cache
    tokens: list[int] = []
    for step in range(horizon):
        token_id = int(torch.argmax(logits, dim=-1).item())
        tokens.append(token_id)
        if step + 1 < horizon:
            next_endpoint = advance(model, token_id, cache)
            logits, cache = next_endpoint.logits, next_endpoint.cache
    return tokens


def timed_greedy_tokens(
    model, endpoint: Endpoint, horizon: int = HORIZON
) -> tuple[list[int], dict[int, torch.cuda.Event]]:
    """Generate greedily and mark time-to-token H before any Hth advance."""

    logits = endpoint.logits
    cache = endpoint.cache
    tokens: list[int] = []
    events = {h: torch.cuda.Event(enable_timing=True) for h in HORIZONS}
    recorded_advance_counts: dict[int, int] = {}
    for step in range(horizon):
        token_id = int(torch.argmax(logits, dim=-1).item())
        tokens.append(token_id)
        completed = step + 1
        if completed in events:
            events[completed].record()
            recorded_advance_counts[completed] = step
        if completed < horizon:
            next_endpoint = advance(model, token_id, cache)
            logits, cache = next_endpoint.logits, next_endpoint.cache
    if set(recorded_advance_counts) != set(HORIZONS) or any(
        recorded_advance_counts[h] != continuation_forwards_for_completion(h)
        for h in HORIZONS
    ):
        raise RuntimeError("invalid A11 timing horizon configuration")
    return tokens, events


def aligned_metrics(
    model, reference: Endpoint, candidate: Endpoint
) -> tuple[dict[str, Any], list[int]]:
    reference_logits = reference.logits
    candidate_logits = candidate.logits
    reference_cache = clone_cache(reference.cache)
    candidate_cache = clone_cache(candidate.cache)
    steps: list[dict[str, Any]] = []
    reference_tokens: list[int] = []
    for step in range(HORIZON):
        metrics = distribution_metrics(reference_logits, candidate_logits)
        metrics["step"] = step + 1
        steps.append(metrics)
        token_id = int(torch.argmax(reference_logits, dim=-1).item())
        reference_tokens.append(token_id)
        if step + 1 < HORIZON:
            reference_next = advance(model, token_id, reference_cache)
            candidate_next = advance(model, token_id, candidate_cache)
            reference_logits, reference_cache = (
                reference_next.logits,
                reference_next.cache,
            )
            candidate_logits, candidate_cache = (
                candidate_next.logits,
                candidate_next.cache,
            )
    return (
        {
            "steps": steps,
            "reference_trajectory_sha256": token_sha256(reference_tokens),
        },
        reference_tokens,
    )


def quality_anchor(
    path: str,
    *,
    model,
    input_ids: torch.Tensor,
    old_cache,
    delete_start: int,
    delete_end: int,
    one_chunk_pf: Endpoint,
) -> tuple[str, Endpoint]:
    if path == "pie_released":
        final_position = torch.tensor(
            [int(input_ids.shape[-1]) - 1],
            device=input_ids.device,
            dtype=torch.long,
        )
        return (
            "recipient_gold_author_boundary",
            endpoint_from_recompute_positions(
                model,
                input_ids[:, -1:],
                clone_cache(one_chunk_pf.cache),
                final_position,
            ),
        )
    if path == "pie_b1":
        return (
            "recipient_gold_standard_boundary",
            endpoint_pf_split(model, input_ids, old_cache, delete_start),
        )
    if path == "suffix30":
        k = suffix30_token_count(input_ids, delete_end)
        return (
            "recipient_gold_suffix30_schedule",
            endpoint_pf_suffix_schedule(model, input_ids, old_cache, delete_start, k),
        )
    raise ValueError(f"no A11 quality anchor for path: {path}")


def closed_loop_summary(
    reference_tokens: Sequence[int], candidate_tokens: Sequence[int]
) -> dict[str, Any]:
    if len(reference_tokens) != HORIZON or len(candidate_tokens) != HORIZON:
        raise RuntimeError("closed-loop token count mismatch")
    equal = [
        left == right
        for left, right in zip(reference_tokens, candidate_tokens, strict=True)
    ]
    first_mismatch = next(
        (index + 1 for index, same in enumerate(equal) if not same), None
    )
    return {
        "token_agreement": sum(equal) / HORIZON,
        "first_mismatch": first_mismatch,
        "em": {str(h): all(equal[:h]) for h in HORIZONS},
        "equal_by_step": equal,
        "reference_tokens_sha256": token_sha256(reference_tokens),
        "candidate_tokens_sha256": token_sha256(candidate_tokens),
    }


def original_line_metrics(
    token_ids: Sequence[int],
    label: str,
    tokenizer,
    get_first_line: Callable,
    fuzz_module,
) -> dict[str, Any]:
    decoded = tokenizer.decode(list(token_ids))
    prediction = get_first_line(decoded, language="python")
    if not isinstance(prediction, str):
        prediction = ""
    return {
        "em": prediction.split() == label.split(),
        "edit_similarity": float(fuzz_module.ratio(prediction, label)),
        "prediction_sha256": text_sha256(prediction),
        "prediction_utf8_bytes": len(prediction.encode("utf-8")),
    }


def reconstruct_case(
    *,
    descriptor: Mapping[str, Any],
    raw_data: Sequence[Mapping[str, Any]],
    construct_trainable_data: Callable,
    tokenizer,
) -> tuple[torch.Tensor, str]:
    index = int(descriptor["dataset_index"])
    constructed = construct_trainable_data(
        [raw_data[index]], language="python", with_context=True
    )[0]
    prompt = constructed["data"]
    label = constructed["label"]
    ids = tokenizer.encode(prompt, add_special_tokens=True)
    old_ids = (
        ids[: int(descriptor["delete_start"])] + ids[int(descriptor["delete_end"]) :]
    )
    checks = {
        "prompt_token_sha256": token_sha256(ids),
        "old_prompt_token_sha256": token_sha256(old_ids),
        "prompt_text_sha256": text_sha256(prompt),
        "label_text_sha256": text_sha256(label),
        "prompt_length": len(ids),
        "old_prompt_length": len(old_ids),
        "delete_start": int(constructed["delete_start"]),
        "delete_end": int(constructed["delete_end"]),
    }
    for key, actual in checks.items():
        if descriptor.get(key) != actual:
            raise RuntimeError(f"case {index} reconstruction mismatch: {key}")
    return torch.tensor([ids], device="cuda", dtype=torch.long), label


def old_cache_for_case(model, input_ids: torch.Tensor, start: int, end: int):
    old_ids = torch.cat((input_ids[:, :start], input_ids[:, end:]), dim=-1)
    output = model(old_ids, use_cache=True)
    if cache_length(output.past_key_values) != int(old_ids.shape[-1]):
        raise RuntimeError("old cache length mismatch")
    return output.past_key_values


def control_metrics(
    model,
    model_module,
    input_ids: torch.Tensor,
    old_cache,
    start: int,
    end: int,
) -> dict[str, Any]:
    old_copy = clone_cache(old_cache)
    updated = pie_update(model, input_ids, old_cache, start, end)
    delta = end - start
    layers = []
    for layer_index, ((old_k, old_v), (new_k, new_v)) in enumerate(
        zip(old_cache, updated, strict=True)
    ):
        attention = model.model.layers[layer_index].self_attn
        cos, sin = attention.rotary_emb(new_v, seq_len=int(input_ids.shape[-1]))
        positions = torch.full(
            (1, int(input_ids.shape[-1]) - end),
            delta,
            device=input_ids.device,
            dtype=torch.long,
        )
        expected_suffix_k = model_module.apply_rotary_pos_emb_single(
            old_k[..., start:, :], cos, sin, positions
        )
        layers.append(
            {
                "layer": layer_index,
                "prefix_k_exact": bool(
                    torch.equal(new_k[..., :start, :], old_k[..., :start, :])
                ),
                "prefix_v_exact": bool(
                    torch.equal(new_v[..., :start, :], old_v[..., :start, :])
                ),
                "suffix_v_exact": bool(
                    torch.equal(new_v[..., end:, :], old_v[..., start:, :])
                ),
                "suffix_k_exact": bool(
                    torch.equal(new_k[..., end:, :], expected_suffix_k)
                ),
                "suffix_k_max_abs": float(
                    torch.max(torch.abs(new_k[..., end:, :] - expected_suffix_k)).item()
                ),
            }
        )
    inputs_unmodified = all(
        torch.equal(before_k, after_k) and torch.equal(before_v, after_v)
        for (before_k, before_v), (after_k, after_v) in zip(
            old_copy, old_cache, strict=True
        )
    )
    pf = endpoint_pf(model, input_ids, old_cache, start)
    pf_repeat = endpoint_pf(model, input_ids, old_cache, start)
    split = endpoint_pf_split(model, input_ids, old_cache, start)
    split_repeat = endpoint_pf_split(model, input_ids, old_cache, start)
    schedule = distribution_metrics(pf.logits, split.logits)
    final_position = torch.tensor(
        [int(input_ids.shape[-1]) - 1], device=input_ids.device, dtype=torch.long
    )
    pf_author_boundary = endpoint_from_recompute_positions(
        model,
        input_ids[:, -1:],
        clone_cache(pf.cache),
        final_position,
    )
    pf_author_boundary_repeat = endpoint_from_recompute_positions(
        model,
        input_ids[:, -1:],
        clone_cache(pf_repeat.cache),
        final_position,
    )
    suffix_k = suffix30_token_count(input_ids, end)
    pf_suffix30 = endpoint_pf_suffix_schedule(
        model, input_ids, old_cache, start, suffix_k
    )
    pf_suffix30_repeat = endpoint_pf_suffix_schedule(
        model, input_ids, old_cache, start, suffix_k
    )
    same_schedule_repeatability = {
        "pf_one_chunk_exact": endpoints_exact(pf, pf_repeat),
        "pf_split_exact": endpoints_exact(split, split_repeat),
        "pf_author_boundary_exact": endpoints_exact(
            pf_author_boundary, pf_author_boundary_repeat
        ),
        "pf_suffix30_schedule_exact": endpoints_exact(pf_suffix30, pf_suffix30_repeat),
    }
    gold_author_schedule = distribution_metrics(pf.logits, pf_author_boundary.logits)
    pie_released = endpoint_from_recompute_positions(
        model,
        input_ids[:, -1:],
        clone_cache(updated),
        final_position,
    )
    pie_prefix = prefix_cache_view(updated, int(input_ids.shape[-1]) - 1)
    pie_standard_output = model(
        input_ids[:, -1:], past_key_values=pie_prefix, use_cache=True
    )
    pie_standard = Endpoint(
        pie_standard_output.logits[:, -1, :], pie_standard_output.past_key_values
    )
    pie_boundary_schedule = distribution_metrics(
        pie_standard.logits, pie_released.logits
    )
    gold_author_vs_pie_released = distribution_metrics(
        pf_author_boundary.logits, pie_released.logits
    )
    gold_standard_vs_pie_b1 = distribution_metrics(split.logits, pie_standard.logits)
    endpoint_lengths = {
        "pf": cache_length(pf.cache),
        "pf_split": cache_length(split.cache),
        "pf_author_boundary": cache_length(pf_author_boundary.cache),
        "pf_author_boundary_repeat": cache_length(pf_author_boundary_repeat.cache),
        "pf_suffix30_schedule": cache_length(pf_suffix30.cache),
        "pf_suffix30_schedule_repeat": cache_length(pf_suffix30_repeat.cache),
        "pie_released": cache_length(pie_released.cache),
        "pie_b1": cache_length(pie_standard.cache),
    }
    finite_endpoints = all(
        bool(torch.isfinite(endpoint.logits).all().item())
        for endpoint in (
            pf,
            pf_repeat,
            split,
            split_repeat,
            pf_author_boundary,
            pf_author_boundary_repeat,
            pf_suffix30,
            pf_suffix30_repeat,
            pie_released,
            pie_standard,
        )
    )
    return {
        "layers": layers,
        "input_cache_unmodified": inputs_unmodified,
        "same_schedule_repeatability": same_schedule_repeatability,
        "pf_schedule": schedule,
        "recipient_gold_author_boundary_schedule": gold_author_schedule,
        "pie_released_vs_standard_boundary": pie_boundary_schedule,
        "recipient_gold_author_vs_pie_released": gold_author_vs_pie_released,
        "recipient_gold_standard_vs_pie_b1": gold_standard_vs_pie_b1,
        "endpoint_cache_lengths": endpoint_lengths,
        "finite_endpoint_logits": finite_endpoints,
        "passed": bool(
            inputs_unmodified
            and set(endpoint_lengths.values()) == {int(input_ids.shape[-1])}
            and finite_endpoints
            and all(same_schedule_repeatability.values())
            and all(
                row["prefix_k_exact"]
                and row["prefix_v_exact"]
                and row["suffix_v_exact"]
                and row["suffix_k_exact"]
                for row in layers
            )
        ),
    }


def build_endpoint(
    path: str,
    model,
    input_ids: torch.Tensor,
    old_cache,
    start: int,
    end: int,
) -> tuple[Endpoint, dict[str, Any]]:
    if path == "pf":
        return endpoint_pf(model, input_ids, old_cache, start), {}
    if path == "pie_released":
        return endpoint_pie_released(model, input_ids, old_cache, start, end), {}
    if path == "pie_b1":
        return endpoint_pie_b1(model, input_ids, old_cache, start, end), {}
    if path == "suffix30":
        endpoint, k = endpoint_suffix30(model, input_ids, old_cache, start, end)
        return endpoint, {"forwarded_suffix_tokens": k}
    raise ValueError(f"unknown A11 path: {path}")


def timed_path(
    path: str,
    model,
    input_ids: torch.Tensor,
    old_cache,
    start: int,
    end: int,
) -> dict[str, Any]:
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    baseline_allocated = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start_event = torch.cuda.Event(enable_timing=True)
    update_event = torch.cuda.Event(enable_timing=True)
    endpoint_event = torch.cuda.Event(enable_timing=True)
    host_start = time.perf_counter_ns()
    start_event.record()
    metadata: dict[str, Any] = {}
    if path == "pf":
        endpoint = endpoint_pf(model, input_ids, old_cache, start)
        update_event.record()
        endpoint_event.record()
    elif path in {"pie_released", "pie_b1"}:
        updated = pie_update(model, input_ids, old_cache, start, end)
        update_event.record()
        if path == "pie_released":
            position = torch.tensor(
                [int(input_ids.shape[-1]) - 1], device="cuda", dtype=torch.long
            )
            endpoint = endpoint_from_recompute_positions(
                model, input_ids[:, -1:], updated, position
            )
        else:
            prefix = prefix_cache_view(updated, int(input_ids.shape[-1]) - 1)
            output = model(input_ids[:, -1:], past_key_values=prefix, use_cache=True)
            endpoint = Endpoint(output.logits[:, -1, :], output.past_key_values)
        endpoint_event.record()
    elif path == "suffix30":
        updated = pie_update(model, input_ids, old_cache, start, end)
        update_event.record()
        k = suffix30_token_count(input_ids, end)
        suffix_start = int(input_ids.shape[-1]) - k
        prefix = prefix_cache_view(updated, suffix_start)
        output = model(
            input_ids[:, suffix_start:], past_key_values=prefix, use_cache=True
        )
        endpoint = Endpoint(output.logits[:, -1, :], output.past_key_values)
        metadata["forwarded_suffix_tokens"] = k
        endpoint_event.record()
    else:
        raise ValueError(f"unknown path: {path}")
    generated, task_events = timed_greedy_tokens(model, endpoint)
    task_events[HORIZON].synchronize()
    host_end = time.perf_counter_ns()
    peak_allocated = torch.cuda.max_memory_allocated()
    timing = {
        "path": path,
        "update_cuda_ms": float(start_event.elapsed_time(update_event)),
        "endpoint_cuda_ms": float(start_event.elapsed_time(endpoint_event)),
        "host_task_ms": (host_end - host_start) / 1_000_000.0,
        "peak_incremental_allocated_bytes": max(0, peak_allocated - baseline_allocated),
        "generated_sha256": token_sha256(generated),
        **metadata,
    }
    for horizon_mark, event in task_events.items():
        timing[f"task_h{horizon_mark}_cuda_ms"] = float(start_event.elapsed_time(event))
        timing[f"generated_h{horizon_mark}_sha256"] = token_sha256(
            generated[:horizon_mark]
        )
    return timing


def warm_up(
    paths: Sequence[str],
    repeats: int,
    model,
    input_ids: torch.Tensor,
    old_cache,
    start: int,
    end: int,
) -> None:
    for path in paths:
        for _ in range(repeats):
            endpoint, _ = build_endpoint(path, model, input_ids, old_cache, start, end)
            greedy_tokens(model, endpoint)
    torch.cuda.synchronize()


def case_quality(
    *,
    paths: Sequence[str],
    model,
    input_ids: torch.Tensor,
    label: str,
    old_cache,
    start: int,
    end: int,
    tokenizer,
    get_first_line: Callable,
    fuzz_module,
) -> dict[str, Any]:
    endpoints: dict[str, Endpoint] = {}
    path_metadata: dict[str, Any] = {}
    for path in paths:
        endpoint, metadata = build_endpoint(
            path, model, input_ids, old_cache, start, end
        )
        endpoints[path] = endpoint
        path_metadata[path] = metadata
    one_chunk_pf_tokens = greedy_tokens(
        model,
        Endpoint(endpoints["pf"].logits.clone(), clone_cache(endpoints["pf"].cache)),
    )
    path_results: dict[str, Any] = {}
    for path in paths:
        candidate_tokens = one_chunk_pf_tokens
        anchor_name = None
        aligned = None
        anchor_tokens = None
        anchor = None
        if path != "pf":
            candidate_tokens = greedy_tokens(
                model,
                Endpoint(
                    endpoints[path].logits.clone(), clone_cache(endpoints[path].cache)
                ),
            )
            anchor_name, anchor = quality_anchor(
                path,
                model=model,
                input_ids=input_ids,
                old_cache=old_cache,
                delete_start=start,
                delete_end=end,
                one_chunk_pf=endpoints["pf"],
            )
            aligned, anchor_tokens = aligned_metrics(model, anchor, endpoints[path])
        row: dict[str, Any] = {
            "original_line": original_line_metrics(
                candidate_tokens, label, tokenizer, get_first_line, fuzz_module
            ),
            "generated_tokens_sha256": token_sha256(candidate_tokens),
            "generated_prefix_sha256": {
                str(h): token_sha256(candidate_tokens[:h]) for h in HORIZONS
            },
            **path_metadata[path],
        }
        if path != "pf":
            if anchor is None or anchor_name is None or anchor_tokens is None:
                raise RuntimeError("missing A11 schedule-matched quality anchor")
            row["quality_anchor"] = {
                "name": anchor_name,
                "generated_tokens_sha256": token_sha256(anchor_tokens),
            }
            row["aligned"] = aligned
            row["closed_loop"] = closed_loop_summary(anchor_tokens, candidate_tokens)
            row["anchor_vs_one_chunk_pf"] = {
                "immediate": distribution_metrics(
                    endpoints["pf"].logits, anchor.logits
                ),
                "closed_loop": closed_loop_summary(one_chunk_pf_tokens, anchor_tokens),
            }
        path_results[path] = row
    return {"paths": path_results, "label_sha256": text_sha256(label)}


def case_output_path(
    output_root: Path, descriptor: Mapping[str, Any], stage: str
) -> Path:
    return (
        output_root
        / stage
        / "cases"
        / f"case-{int(descriptor['dataset_index']):05d}.json"
    )


def run_controls(
    *,
    manifest: Mapping[str, Any],
    manifest_path: Path,
    output_root: Path,
    model,
    model_module,
    raw_data,
    construct_trainable_data,
    tokenizer,
    invocation_receipt: Mapping[str, str],
) -> None:
    rows = []
    for descriptor in manifest["selection"]["control_cases"]:
        input_ids, _ = reconstruct_case(
            descriptor=descriptor,
            raw_data=raw_data,
            construct_trainable_data=construct_trainable_data,
            tokenizer=tokenizer,
        )
        start = int(descriptor["delete_start"])
        end = int(descriptor["delete_end"])
        old_cache = old_cache_for_case(model, input_ids, start, end)
        metrics = control_metrics(model, model_module, input_ids, old_cache, start, end)
        rows.append(
            {
                "dataset_index": int(descriptor["dataset_index"]),
                "case_fingerprint": canonical_sha256(descriptor),
                **metrics,
            }
        )
        del input_ids, old_cache
        gc.collect()
        torch.cuda.empty_cache()
    payload = {
        "schema_version": CONTROL_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "manifest_sha256": canonicalized_sha256_file(manifest_path),
        "run_fingerprint": manifest["run_fingerprint"],
        "invocation_receipt": dict(invocation_receipt),
        "created_at_utc": utc_now(),
        "cases": rows,
        "gpu_postflight": gpu_postflight(),
        "passed": all(
            valid_control_row(row, int(descriptor["prompt_length"]))
            for row, descriptor in zip(
                rows, manifest["selection"]["control_cases"], strict=True
            )
        ),
    }
    atomic_json_create_new(output_root / "controls.json", payload)
    if not payload["passed"]:
        raise RuntimeError("A11 controls failed; formal execution is forbidden")


def validate_invocation_reference(
    output_root: Path,
    reference: Mapping[str, Any],
    expected_stage: str,
    manifest_path: Path,
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    relative = Path(str(reference.get("relative_path", "")))
    if relative.is_absolute() or ".." in relative.parts:
        raise RuntimeError("invalid A11 invocation receipt path")
    path = (output_root / relative).resolve()
    if output_root.resolve() not in path.parents or not path.is_file():
        raise RuntimeError("missing A11 invocation receipt")
    if canonicalized_sha256_file(path) != reference.get("sha256"):
        raise RuntimeError("A11 invocation receipt hash mismatch")
    payload = load_json(path)
    expected_runtime = manifest.get("execution", {}).get("expected_runtime")
    observed_runtime = payload.get("runtime")
    runtime_matches = isinstance(expected_runtime, Mapping) and isinstance(
        observed_runtime, Mapping
    )
    if runtime_matches:
        runtime_matches = all(
            observed_runtime.get(key) == value
            for key, value in expected_runtime.items()
        )
    if (
        payload.get("schema_version") != INVOCATION_SCHEMA
        or payload.get("protocol_id") != PROTOCOL_ID
        or payload.get("stage") != expected_stage
        or payload.get("manifest_sha256") != canonicalized_sha256_file(manifest_path)
        or payload.get("run_fingerprint") != manifest["run_fingerprint"]
        or payload.get("gpu_preflight", {}).get("external_target_compute_processes")
        != []
        or not runtime_matches
    ):
        raise RuntimeError("invalid A11 invocation receipt")
    ordinal_range = payload.get("ordinal_range")
    if not isinstance(ordinal_range, list) or len(ordinal_range) != 2:
        raise RuntimeError("invalid A11 invocation ordinal range")
    return payload


def validate_control_receipt(output_root: Path, manifest_path: Path, manifest) -> str:
    path = output_root / "controls.json"
    receipt = load_json(path)
    expected_cases = [
        {
            "dataset_index": int(descriptor["dataset_index"]),
            "case_fingerprint": canonical_sha256(descriptor),
        }
        for descriptor in manifest["selection"]["control_cases"]
    ]
    observed_cases = [
        {
            "dataset_index": int(row.get("dataset_index", -1)),
            "case_fingerprint": row.get("case_fingerprint"),
        }
        for row in receipt.get("cases", [])
    ]
    if (
        receipt.get("schema_version") != CONTROL_SCHEMA
        or receipt.get("passed") is not True
        or receipt.get("manifest_sha256") != canonicalized_sha256_file(manifest_path)
        or receipt.get("run_fingerprint") != manifest["run_fingerprint"]
        or len(receipt.get("cases", [])) != len(manifest["selection"]["control_cases"])
        or observed_cases != expected_cases
        or not all(
            valid_control_row(row, int(descriptor["prompt_length"]))
            for row, descriptor in zip(
                receipt.get("cases", []),
                manifest["selection"]["control_cases"],
                strict=True,
            )
        )
        or receipt.get("gpu_postflight", {}).get("external_target_compute_processes")
        != []
    ):
        raise RuntimeError("valid passing A11 controls are required")
    validate_invocation_reference(
        output_root,
        receipt.get("invocation_receipt", {}),
        "controls",
        manifest_path,
        manifest,
    )
    return canonicalized_sha256_file(path)


def stage_evidence(
    output_root: Path,
    stage: str,
    manifest_path: Path,
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    formal = manifest["selection"]["formal_cases"]
    case_receipts = []
    for descriptor in formal:
        path = case_output_path(output_root, descriptor, stage)
        if not path.is_file():
            raise RuntimeError(f"missing A11 {stage} case evidence: {path}")
        case_receipts.append(
            {
                "formal_ordinal": int(descriptor["formal_ordinal"]),
                "dataset_index": int(descriptor["dataset_index"]),
                "sha256": canonicalized_sha256_file(path),
            }
        )
    completion_path = output_root / stage / f"completion-000-{len(formal):03d}.json"
    completion = load_json(completion_path)
    case_digest = canonical_sha256(case_receipts)
    controls_sha = canonicalized_sha256_file(output_root / "controls.json")
    if (
        completion.get("schema_version") != COMPLETION_SCHEMA
        or completion.get("protocol_id") != PROTOCOL_ID
        or completion.get("stage") != stage
        or completion.get("manifest_sha256") != canonicalized_sha256_file(manifest_path)
        or completion.get("run_fingerprint") != manifest["run_fingerprint"]
        or completion.get("range") != [0, len(formal)]
        or completion.get("expected_cases") != len(formal)
        or completion.get("completed_cases") != len(formal)
        or completion.get("complete") is not True
        or completion.get("ordered_case_files_sha256") != case_digest
        or completion.get("case_receipts") != case_receipts
        or completion.get("control_receipt_sha256") != controls_sha
        or completion.get("gpu_postflight", {}).get("external_target_compute_processes")
        != []
    ):
        raise RuntimeError(f"invalid A11 {stage} completion evidence")
    invocation = validate_invocation_reference(
        output_root,
        completion.get("invocation_receipt", {}),
        stage,
        manifest_path,
        manifest,
    )
    invocation_range = invocation["ordinal_range"]
    normalized_invocation_range = [
        int(invocation_range[0]),
        len(formal) if invocation_range[1] is None else int(invocation_range[1]),
    ]
    if normalized_invocation_range != completion["range"]:
        raise RuntimeError("A11 completion/invocation range mismatch")
    return {
        "control_receipt_sha256": controls_sha,
        "completion_receipt_sha256": canonicalized_sha256_file(completion_path),
        "ordered_case_files_sha256": case_digest,
        "case_count": len(formal),
    }


def validate_stage2_gate(
    path: Path, output_root: Path, manifest_path: Path, manifest
) -> str:
    gate = load_json(path)
    checks = gate.get("checks")
    expected_evidence = stage_evidence(output_root, "stage2", manifest_path, manifest)
    analysis_path = path.parent / "analysis-stage2.json"
    analysis = load_json(analysis_path)
    if (
        gate.get("schema_version") != STAGE2_GATE_SCHEMA
        or gate.get("released_contract_pass") is not True
        or gate.get("manifest_sha256") != canonicalized_sha256_file(manifest_path)
        or gate.get("run_fingerprint") != manifest["run_fingerprint"]
        or not isinstance(checks, Mapping)
        or not checks
        or not all(value is True for value in checks.values())
        or gate.get("stage2_evidence") != expected_evidence
        or gate.get("analyzer_sha256") != manifest["source_hashes"].get("analyze.py")
        or gate.get("stage2_analysis_sha256") != canonicalized_sha256_file(analysis_path)
        or analysis.get("schema_version") != ANALYSIS_SCHEMA
        or analysis.get("manifest_sha256") != canonicalized_sha256_file(manifest_path)
        or analysis.get("run_fingerprint") != manifest["run_fingerprint"]
        or analysis.get("stage2_evidence") != expected_evidence
        or analysis.get("stage2", {}).get("released_contract", {}).get("pass")
        is not True
    ):
        raise RuntimeError("suffix30 requires a valid passing Stage 2 gate receipt")
    return canonicalized_sha256_file(path)


def run_formal_stage(
    *,
    stage: str,
    paths: Sequence[str],
    manifest: Mapping[str, Any],
    manifest_path: Path,
    output_root: Path,
    model,
    raw_data,
    construct_trainable_data,
    tokenizer,
    get_first_line,
    fuzz_module,
    start_ordinal: int,
    end_ordinal: int | None,
    gate_receipt_sha256: str | None,
    invocation_receipt: Mapping[str, str],
) -> None:
    formal = manifest["selection"]["formal_cases"]
    stop = len(formal) if end_ordinal is None else min(len(formal), end_ordinal)
    if not (0 <= start_ordinal <= stop <= len(formal)):
        raise ValueError("invalid formal ordinal range")

    warm_descriptor = manifest["selection"]["warmup_case"]
    warm_ids, _ = reconstruct_case(
        descriptor=warm_descriptor,
        raw_data=raw_data,
        construct_trainable_data=construct_trainable_data,
        tokenizer=tokenizer,
    )
    warm_start = int(warm_descriptor["delete_start"])
    warm_end = int(warm_descriptor["delete_end"])
    warm_cache = old_cache_for_case(model, warm_ids, warm_start, warm_end)
    warm_up(
        paths,
        int(manifest["execution"]["warmup_invocations_per_path"]),
        model,
        warm_ids,
        warm_cache,
        warm_start,
        warm_end,
    )
    del warm_ids, warm_cache
    gc.collect()
    torch.cuda.empty_cache()

    for descriptor in formal[start_ordinal:stop]:
        destination = case_output_path(output_root, descriptor, stage)
        if destination.exists():
            existing = load_json(destination)
            if (
                existing.get("schema_version") != CASE_SCHEMA
                or existing.get("run_fingerprint") != manifest["run_fingerprint"]
                or existing.get("case_fingerprint") != canonical_sha256(descriptor)
                or existing.get("stage") != stage
            ):
                raise RuntimeError(f"invalid existing case artifact: {destination}")
            continue
        input_ids, label = reconstruct_case(
            descriptor=descriptor,
            raw_data=raw_data,
            construct_trainable_data=construct_trainable_data,
            tokenizer=tokenizer,
        )
        start = int(descriptor["delete_start"])
        end = int(descriptor["delete_end"])
        prefill_start = torch.cuda.Event(enable_timing=True)
        prefill_end = torch.cuda.Event(enable_timing=True)
        prefill_start.record()
        old_cache = old_cache_for_case(model, input_ids, start, end)
        prefill_end.record()
        prefill_end.synchronize()
        prefill_ms = float(prefill_start.elapsed_time(prefill_end))

        timing_rows = []
        order_key = (
            "timing_orders_stage2" if stage == "stage2" else "timing_orders_suffix30"
        )
        orders = descriptor[order_key]
        for repeat, order in enumerate(orders):
            for path in order:
                timing = timed_path(path, model, input_ids, old_cache, start, end)
                timing["repeat"] = repeat
                timing["order"] = order
                timing_rows.append(timing)

        quality_paths = list(paths)
        quality = case_quality(
            paths=quality_paths,
            model=model,
            input_ids=input_ids,
            label=label,
            old_cache=old_cache,
            start=start,
            end=end,
            tokenizer=tokenizer,
            get_first_line=get_first_line,
            fuzz_module=fuzz_module,
        )
        for timing in timing_rows:
            path = str(timing["path"])
            quality_row = quality["paths"][path]
            if timing["generated_sha256"] != quality_row["generated_tokens_sha256"]:
                raise RuntimeError(f"timed/quality H64 token hash mismatch: {path}")
            for horizon_mark in HORIZONS:
                if (
                    timing[f"generated_h{horizon_mark}_sha256"]
                    != quality_row["generated_prefix_sha256"][str(horizon_mark)]
                ):
                    raise RuntimeError(
                        f"timed/quality H{horizon_mark} token hash mismatch: {path}"
                    )
        payload = {
            "schema_version": CASE_SCHEMA,
            "protocol_id": PROTOCOL_ID,
            "stage": stage,
            "manifest_sha256": canonicalized_sha256_file(manifest_path),
            "run_fingerprint": manifest["run_fingerprint"],
            "case_fingerprint": canonical_sha256(descriptor),
            "dataset_index": int(descriptor["dataset_index"]),
            "formal_ordinal": int(descriptor["formal_ordinal"]),
            "prompt_length": int(descriptor["prompt_length"]),
            "inserted_length": int(descriptor["inserted_length"]),
            "unchanged_suffix_length": int(descriptor["unchanged_suffix_length"]),
            "old_prefill_cuda_ms": prefill_ms,
            "timing": timing_rows,
            "quality": quality,
            "gate_receipt_sha256": gate_receipt_sha256,
            "invocation_receipt": dict(invocation_receipt),
            "gpu_post_case": gpu_postflight(),
            "created_at_utc": utc_now(),
        }
        atomic_json(destination, payload)
        del input_ids, old_cache, quality
        gc.collect()
        torch.cuda.empty_cache()

    expected = formal[start_ordinal:stop]
    completed = [
        case_output_path(output_root, descriptor, stage).is_file()
        for descriptor in expected
    ]
    case_receipts = [
        {
            "formal_ordinal": int(descriptor["formal_ordinal"]),
            "dataset_index": int(descriptor["dataset_index"]),
            "sha256": canonicalized_sha256_file(case_output_path(output_root, descriptor, stage)),
        }
        for descriptor, is_complete in zip(expected, completed, strict=True)
        if is_complete
    ]
    receipt = {
        "schema_version": COMPLETION_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "stage": stage,
        "manifest_sha256": canonicalized_sha256_file(manifest_path),
        "run_fingerprint": manifest["run_fingerprint"],
        "range": [start_ordinal, stop],
        "expected_cases": len(expected),
        "completed_cases": sum(completed),
        "complete": all(completed),
        "ordered_case_files_sha256": canonical_sha256(case_receipts),
        "case_receipts": case_receipts,
        "control_receipt_sha256": canonicalized_sha256_file(output_root / "controls.json"),
        "gate_receipt_sha256": gate_receipt_sha256,
        "invocation_receipt": dict(invocation_receipt),
        "gpu_postflight": gpu_postflight(),
        "created_at_utc": utc_now(),
    }
    atomic_json(
        output_root / stage / f"completion-{start_ordinal:03d}-{stop:03d}.json", receipt
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", choices=("controls", "stage2", "suffix30"), required=True
    )
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--pie-repo", required=True, type=Path)
    parser.add_argument("--model-snapshot", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--stage2-gate", type=Path)
    parser.add_argument("--start-ordinal", type=int, default=0)
    parser.add_argument("--end-ordinal", type=int)
    return parser.parse_args()


def write_invocation_receipt(
    *,
    output_root: Path,
    stage: str,
    manifest_path: Path,
    manifest: Mapping[str, Any],
    runtime: Mapping[str, Any],
    preflight: Mapping[str, Any],
    start_ordinal: int,
    end_ordinal: int | None,
) -> dict[str, str]:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    name = f"invocation-{stage}-{stamp}-pid{os.getpid()}.json"
    relative = Path("invocations") / name
    path = output_root / relative
    payload = {
        "schema_version": INVOCATION_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "manifest_sha256": canonicalized_sha256_file(manifest_path),
        "run_fingerprint": manifest["run_fingerprint"],
        "stage": stage,
        "ordinal_range": [start_ordinal, end_ordinal],
        "runtime": dict(runtime),
        "gpu_preflight": dict(preflight),
        "created_at_utc": utc_now(),
    }
    atomic_json(path, payload)
    return {"relative_path": str(relative), "sha256": canonicalized_sha256_file(path)}


def write_failure_receipt(
    *,
    output_root: Path,
    stage: str,
    invocation_receipt: Mapping[str, str],
    error: BaseException,
) -> None:
    name = Path(invocation_receipt["relative_path"]).stem
    payload: dict[str, Any] = {
        "schema_version": FAILURE_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "stage": stage,
        "invocation_receipt": dict(invocation_receipt),
        "error_type": type(error).__name__,
        "error_message": str(error),
        "created_at_utc": utc_now(),
    }
    try:
        payload["gpu_snapshot"] = gpu_process_snapshot(allow_current_process=True)
    except Exception as snapshot_error:  # pragma: no cover - failure reporting path
        payload["gpu_snapshot_error"] = str(snapshot_error)
    atomic_json(output_root / "failures" / f"failure-{name}.json", payload)


def main() -> None:
    args = parse_args()
    manifest_path = args.manifest.resolve()
    output_root = args.output_root.resolve()
    if manifest_path != (PROJECT_ROOT / V11_MANIFEST_RELATIVE).resolve():
        raise RuntimeError("A11 v1.1 manifest path is not the frozen isolated path")
    if output_root != (PROJECT_ROOT / V11_RAW_RELATIVE).resolve():
        raise RuntimeError("A11 v1.1 raw output path is not the frozen isolated path")
    if args.stage == "controls" and output_root.exists():
        raise RuntimeError("refusing to overwrite an existing A11 v1.1 control root")
    manifest = validate_manifest(manifest_path)
    preflight = gpu_preflight()
    runtime = validate_runtime(manifest)
    dataset = args.dataset.resolve()
    if not dataset.is_file() or canonicalized_sha256_file(dataset) != DATASET_SHA256:
        raise RuntimeError("A11 dataset hash mismatch")
    pie_repo = args.pie_repo.resolve()
    snapshot = args.model_snapshot.resolve()
    validate_external_sources(pie_repo, snapshot, manifest)
    invocation_receipt = write_invocation_receipt(
        output_root=output_root,
        stage=args.stage,
        manifest_path=manifest_path,
        manifest=manifest,
        runtime=runtime,
        preflight=preflight,
        start_ordinal=args.start_ordinal,
        end_ordinal=args.end_ordinal,
    )
    try:
        model_module, archive_module, line_module, metric_module = load_author_modules(
            pie_repo
        )
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        with gzip.open(dataset, "rb") as handle:
            raw_data = pickle.load(handle)  # noqa: S301 - hash-pinned author dataset
        model = (
            model_module.LlamaForCausalLM.from_pretrained(
                snapshot,
                torch_dtype=torch.bfloat16,
                local_files_only=True,
            )
            .cuda()
            .eval()
        )
        torch.set_grad_enabled(False)
        gpu_postflight()

        if args.stage == "controls":
            run_controls(
                manifest=manifest,
                manifest_path=manifest_path,
                output_root=output_root,
                model=model,
                model_module=model_module,
                raw_data=raw_data,
                construct_trainable_data=archive_module.construct_trainable_data,
                tokenizer=tokenizer,
                invocation_receipt=invocation_receipt,
            )
            return

        validate_control_receipt(output_root, manifest_path, manifest)
        gate_receipt_sha256 = None
        paths = ("pf", "pie_released", "pie_b1")
        if args.stage == "suffix30":
            if args.stage2_gate is None:
                raise RuntimeError("--stage2-gate is required for suffix30")
            gate_receipt_sha256 = validate_stage2_gate(
                args.stage2_gate.resolve(), output_root, manifest_path, manifest
            )
            paths = ("pf", "suffix30")
        run_formal_stage(
            stage=args.stage,
            paths=paths,
            manifest=manifest,
            manifest_path=manifest_path,
            output_root=output_root,
            model=model,
            raw_data=raw_data,
            construct_trainable_data=archive_module.construct_trainable_data,
            tokenizer=tokenizer,
            get_first_line=line_module.get_first_line_not_comment,
            fuzz_module=metric_module.fuzz,
            start_ordinal=args.start_ordinal,
            end_ordinal=args.end_ordinal,
            gate_receipt_sha256=gate_receipt_sha256,
            invocation_receipt=invocation_receipt,
        )
    except BaseException as error:
        write_failure_receipt(
            output_root=output_root,
            stage=args.stage,
            invocation_receipt=invocation_receipt,
            error=error,
        )
        raise


if __name__ == "__main__":
    main()
