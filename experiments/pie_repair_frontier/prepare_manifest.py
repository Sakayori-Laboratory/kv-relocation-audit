#!/usr/bin/env python3
"""Prepare the CPU-only, pre-forward A12 execution manifest.

The released PIE data is a trusted-by-provenance pickle.  This script never
loads a model and refuses to import the authors' inference entry point.  It
uses only their prompt-construction helper and the pinned tokenizer.
"""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import gzip
import hashlib
import importlib.util
import json
import os
import pickle
import statistics
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


PROTOCOL_ID = "a12-pie-repair-frontier-v1.0"
SCHEMA_VERSION = "a12-pie-repair-frontier-manifest-v1"
PIE_COMMIT = "b1cd08eb494c51905c6f34797458adf7f78289c6"
MODEL_REVISION = "c919139c3a9b4070729c8b2cca4847ab29ca8d94"
DATASET_BYTES = 247_648_148
DATASET_SHA256 = "0296d2ef679a913646e41d0563552a725ae2bdfc7e5b798d814c48f767c2efd6"
CONTEXT_LIMIT = 16_384
HORIZON = 64
HORIZONS = (1, 4, 16, 64)
WARMUP_CASES = 1
CONTROL_CASES = 12
FORMAL_CASES = 180
TIMING_REPEATS = 3
BOOTSTRAP_RESAMPLES = 10_000
ANALYSIS_SEED = 20_260_723
SELECTION_NAMESPACE = "a12-pie-repair-frontier-v1"
A11_MANIFEST_SHA256 = "3ed2ddde6752c6cad20dea16b5b73c748e14ba22a8bed83490830151b112e636"
A11_FINAL_ANALYSIS_SHA256 = "b0f1a037527aaa0bc2837abd5ac3812740832554d8b5a63c2dc937a9cc21bc29"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = PROJECT_ROOT / "experiments/pie_repair_frontier/PROTOCOL.md"
A11_MANIFEST_RELATIVE = Path("results/a11/pie_dual_contract_v1_1/manifest.json")
A11_FINAL_ANALYSIS_RELATIVE = Path(
    "results/a11/pie_dual_contract_v1_1/analysis/analysis-final.json"
)
A12_MANIFEST_RELATIVE = Path("results/a12/pie_repair_frontier_v1/manifest.json")
A12_RAW_RELATIVE = Path("results/a12/pie_repair_frontier_v1/raw")
A12_ANALYSIS_RELATIVE = Path("results/a12/pie_repair_frontier_v1/analysis")

EXPECTED_PIE_FILES: dict[str, str] = {
    "my_modeling_llama_recomputedynamic.py": (
        "a46244c09e6bebc30801691c4621d2daaef39a8d9e302283050a5608d143746a"
    ),
    "archive_data/utils.py": (
        "18c11c8a7b02018092c13d0eda9891191b6f4b147c178fa7191e99ea03771fe4"
    ),
    "model/utils.py": (
        "87d4148e986eea4368a01529300f0862c178d3f3593dca325d030cb357a9b092"
    ),
    "evaluation/metrics.py": (
        "ce5289f8b6ac71e335ca1e5aa535bc5613301c5bb38b5dbce893f83f45d99fa9"
    ),
    "LICENSE": "5af03f6dedc1bb07176c1a1fee5e8daee01ab625669bbe4d1a40c1ba59a5c68a",
}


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
        value = int(token_id)
        if value < 0 or value >= 2**32:
            raise ValueError(f"token id out of uint32 range: {value}")
        digest.update(value.to_bytes(4, "little", signed=False))
    return digest.hexdigest()


def text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def atomic_json_create_new(path: Path, payload: Any) -> None:
    """Atomically create a JSON file while refusing an existing target."""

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


def load_json_object(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return payload


def validate_a11_provenance(
    manifest_path: Path, final_analysis_path: Path
) -> tuple[set[int], dict[str, Any]]:
    """Verify the parent and return only its frozen dataset indices.

    The final analysis is deliberately treated as an opaque receipt: its bytes
    are hashed, never parsed.  The A11 manifest is parsed only for identity and
    sample exclusion, not for outcomes.
    """

    if canonicalized_sha256_file(manifest_path) != A11_MANIFEST_SHA256:
        raise RuntimeError("A11 manifest hash mismatch")
    if canonicalized_sha256_file(final_analysis_path) != A11_FINAL_ANALYSIS_SHA256:
        raise RuntimeError("A11 final-analysis hash mismatch")
    manifest = load_json_object(manifest_path)
    if manifest.get("protocol_id") != "a11-pie-dual-contract-v1.1":
        raise RuntimeError("unexpected A11 parent protocol")
    selection = manifest.get("selection")
    if not isinstance(selection, Mapping):
        raise RuntimeError("A11 selection is missing")
    cases: list[Mapping[str, Any]] = []
    for key in ("control_cases", "formal_cases"):
        value = selection.get(key)
        if not isinstance(value, list):
            raise RuntimeError(f"A11 {key} is missing")
        cases.extend(value)
    warmup = selection.get("warmup_case")
    if not isinstance(warmup, Mapping):
        raise RuntimeError("A11 warmup case is missing")
    cases.append(warmup)
    excluded = {int(case["dataset_index"]) for case in cases}
    if len(excluded) != CONTROL_CASES + FORMAL_CASES + WARMUP_CASES:
        raise RuntimeError("A11 case identities are not unique")
    return excluded, {
        "a11_manifest_sha256": A11_MANIFEST_SHA256,
        "a11_final_analysis_sha256": A11_FINAL_ANALYSIS_SHA256,
        "a11_case_payloads_loaded": False,
        "excluded_a11_dataset_indices": len(excluded),
        "excluded_a11_dataset_indices_sha256": canonical_sha256(sorted(excluded)),
    }


def import_prompt_builder(pie_repo: Path):
    source = pie_repo / "archive_data/utils.py"
    spec = importlib.util.spec_from_file_location("a11_pie_archive_utils", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.construct_trainable_data


def validate_pie_checkout(pie_repo: Path) -> dict[str, Any]:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=pie_repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if head != PIE_COMMIT:
        raise RuntimeError(f"PIE commit mismatch: {head}")
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=pie_repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    if status:
        raise RuntimeError(
            "PIE checkout is dirty; the author tree must remain read-only"
        )
    hashes: dict[str, str] = {}
    for relative, expected in EXPECTED_PIE_FILES.items():
        path = pie_repo / relative
        actual = canonicalized_sha256_file(path)
        if actual != expected:
            raise RuntimeError(f"PIE source hash mismatch: {relative}")
        hashes[relative] = actual
    return {"commit": head, "files": hashes}


def validate_dataset(path: Path) -> None:
    if path.stat().st_size != DATASET_BYTES:
        raise RuntimeError(f"dataset byte count mismatch: {path.stat().st_size}")
    actual = canonicalized_sha256_file(path)
    if actual != DATASET_SHA256:
        raise RuntimeError(f"dataset SHA-256 mismatch: {actual}")


def snapshot_identity(snapshot: Path) -> dict[str, Any]:
    if snapshot.name != MODEL_REVISION:
        raise RuntimeError(
            f"model snapshot directory must be the pinned revision {MODEL_REVISION}"
        )
    required = (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "pytorch_model.bin",
    )
    files: dict[str, dict[str, Any]] = {}
    for name in required:
        path = snapshot / name
        if not path.is_file():
            raise RuntimeError(f"missing model file: {path}")
        files[name] = {"bytes": path.stat().st_size, "sha256": canonicalized_sha256_file(path)}
    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    if int(config.get("max_position_embeddings", -1)) != CONTEXT_LIMIT:
        raise RuntimeError("unexpected DeepSeek context limit")
    return {
        "id": "deepseek-ai/deepseek-coder-1.3b-base",
        "revision": MODEL_REVISION,
        "files": files,
        "config_sha256": files["config.json"]["sha256"],
    }


def percentile_summary(values: Sequence[int]) -> dict[str, float | int]:
    ordered = sorted(int(value) for value in values)
    if not ordered:
        raise ValueError("empty summary")

    def nearest(fraction: float) -> int:
        return ordered[round(fraction * (len(ordered) - 1))]

    return {
        "min": ordered[0],
        "p25": nearest(0.25),
        "median": statistics.median(ordered),
        "p75": nearest(0.75),
        "max": ordered[-1],
    }


def build_case(
    *,
    dataset_index: int,
    item: Mapping[str, Any],
    constructed: Mapping[str, Any],
    tokenizer,
) -> dict[str, Any] | None:
    prompt = constructed.get("data")
    label = constructed.get("label")
    if not isinstance(prompt, str) or not isinstance(label, str):
        raise RuntimeError(f"case {dataset_index} has invalid prompt or label")
    token_ids = tokenizer.encode(prompt, add_special_tokens=True)
    if not isinstance(token_ids, list) or not token_ids:
        raise RuntimeError(f"case {dataset_index} tokenization failed")
    delete_start = constructed.get("delete_start")
    delete_end = constructed.get("delete_end")
    if isinstance(delete_start, bool) or not isinstance(delete_start, int):
        return None
    if isinstance(delete_end, bool) or not isinstance(delete_end, int):
        return None
    prompt_length = len(token_ids)
    inserted_length = delete_end - delete_start
    old_length = prompt_length - inserted_length
    suffix_length = prompt_length - delete_end
    eligible = (
        1 <= delete_start < delete_end <= prompt_length - 2
        and prompt_length + HORIZON <= CONTEXT_LIMIT
        and old_length >= 2
        and suffix_length >= 2
    )
    if not eligible:
        return None
    prompt_hash = token_sha256(token_ids)
    old_token_ids = token_ids[:delete_start] + token_ids[delete_end:]
    score = hashlib.sha256(
        (
            f"{SELECTION_NAMESPACE}|{DATASET_SHA256}|{dataset_index}|{prompt_hash}"
        ).encode("utf-8")
    ).hexdigest()
    repo_name = item.get("repo_name")
    file_path = item.get("file_path")
    return {
        "dataset_index": dataset_index,
        "selection_score": score,
        "prompt_token_sha256": prompt_hash,
        "old_prompt_token_sha256": token_sha256(old_token_ids),
        "prompt_text_sha256": text_sha256(prompt),
        "label_text_sha256": text_sha256(label),
        "repo_name_sha256": text_sha256(repo_name)
        if isinstance(repo_name, str)
        else None,
        "file_path_sha256": text_sha256(file_path)
        if isinstance(file_path, str)
        else None,
        "prompt_length": prompt_length,
        "old_prompt_length": old_length,
        "delete_start": delete_start,
        "delete_end": delete_end,
        "inserted_length": inserted_length,
        "unchanged_suffix_length": suffix_length,
    }


def timing_orders(formal_ordinal: int, paths: Sequence[str]) -> list[list[str]]:
    if len(paths) < 2 or len(set(paths)) != len(paths):
        raise ValueError("timing paths must be distinct")
    return [
        list(paths[(formal_ordinal + repeat) % len(paths) :])
        + list(paths[: (formal_ordinal + repeat) % len(paths)])
        for repeat in range(TIMING_REPEATS)
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--pie-repo", required=True, type=Path)
    parser.add_argument("--model-snapshot", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--a11-manifest", required=True, type=Path)
    parser.add_argument("--a11-final-analysis", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = args.dataset.resolve()
    pie_repo = args.pie_repo.resolve()
    snapshot = args.model_snapshot.resolve()
    manifest_path = args.manifest.resolve()
    a11_manifest_path = args.a11_manifest.resolve()
    a11_final_analysis_path = args.a11_final_analysis.resolve()
    if manifest_path != (PROJECT_ROOT / A12_MANIFEST_RELATIVE).resolve():
        raise RuntimeError("A12 manifest must use its isolated frozen path")
    if a11_manifest_path != (PROJECT_ROOT / A11_MANIFEST_RELATIVE).resolve():
        raise RuntimeError("unexpected A11 manifest path")
    if a11_final_analysis_path != (
        PROJECT_ROOT / A11_FINAL_ANALYSIS_RELATIVE
    ).resolve():
        raise RuntimeError("unexpected A11 final-analysis path")
    if manifest_path.exists():
        raise RuntimeError("refusing to overwrite an existing A12 manifest")
    excluded_a11, a11_provenance = validate_a11_provenance(
        a11_manifest_path, a11_final_analysis_path
    )

    validate_dataset(dataset)
    pie_identity = validate_pie_checkout(pie_repo)
    model_identity = snapshot_identity(snapshot)
    protocol_sha = canonicalized_sha256_file(PROTOCOL_PATH)

    try:
        import fuzzywuzzy
        import huggingface_hub
        import numpy
        import tokenizers
        import torch
        from transformers import AutoTokenizer
        import transformers
    except ImportError as exc:  # pragma: no cover - environment preflight
        raise RuntimeError(
            "transformers is required for CPU manifest preparation"
        ) from exc
    if transformers.__version__ != "4.39.1":
        raise RuntimeError(
            "manifest preparation requires transformers 4.39.1, got "
            f"{transformers.__version__}"
        )
    if importlib.util.find_spec("Levenshtein") is not None:
        raise RuntimeError(
            "A12 freezes fuzzywuzzy's pure-Python difflib backend; "
            "Levenshtein must be absent"
        )
    expected_runtime = {
        "python": sys.version,
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "transformers": transformers.__version__,
        "tokenizers": tokenizers.__version__,
        "huggingface_hub": huggingface_hub.__version__,
        "numpy": numpy.__version__,
        "fuzzywuzzy": fuzzywuzzy.__version__,
        "levenshtein_available": False,
        "visible_devices": "1",
        "logical_device": 0,
        "physical_device": 1,
        "gpu_name": "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
    }

    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    construct_trainable_data = import_prompt_builder(pie_repo)
    with gzip.open(dataset, "rb") as handle:
        raw_data = pickle.load(handle)  # noqa: S301 - hash-pinned author dataset
    if not isinstance(raw_data, list) or len(raw_data) != 18_000:
        raise RuntimeError("unexpected PIE dataset shape")

    eligible: list[dict[str, Any]] = []
    for start in range(0, len(raw_data), 256):
        raw_batch = raw_data[start : start + 256]
        constructed_batch = construct_trainable_data(
            raw_batch, language="python", with_context=True
        )
        if len(constructed_batch) != len(raw_batch):
            raise RuntimeError("PIE prompt builder changed the case count")
        for offset, (raw_item, constructed) in enumerate(
            zip(raw_batch, constructed_batch, strict=True)
        ):
            if not isinstance(raw_item, Mapping) or not isinstance(
                constructed, Mapping
            ):
                raise RuntimeError("unexpected PIE case type")
            case = build_case(
                dataset_index=start + offset,
                item=raw_item,
                constructed=constructed,
                tokenizer=tokenizer,
            )
            if case is not None and case["dataset_index"] not in excluded_a11:
                eligible.append(case)

    required = WARMUP_CASES + CONTROL_CASES + FORMAL_CASES
    if len(eligible) < required:
        raise RuntimeError(f"only {len(eligible)} eligible cases")
    eligible.sort(key=lambda case: (case["selection_score"], case["dataset_index"]))
    selected = eligible[:required]
    controls = selected[:CONTROL_CASES]
    formal = selected[CONTROL_CASES : CONTROL_CASES + FORMAL_CASES]
    warmup = selected[-1]
    for ordinal, case in enumerate(formal):
        case["formal_ordinal"] = ordinal
        case["timing_orders_frontier"] = timing_orders(
            ordinal,
            ("pf", "suffix10", "suffix30", "suffix50", "suffix70", "suffix90"),
        )

    script_names = (
        "PROTOCOL.md",
        "prepare_manifest.py",
        "run.py",
        "analyze.py",
        "requirements.txt",
        "bootstrap_remote_env.sh",
    )
    script_hashes: dict[str, str] = {}
    for name in script_names:
        path = PROJECT_ROOT / "experiments/pie_repair_frontier" / name
        if not path.is_file():
            raise RuntimeError(f"A12 source missing before freeze: {path}")
        script_hashes[name] = canonicalized_sha256_file(path)

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "protocol_id": PROTOCOL_ID,
        "created_at_utc": utc_now(),
        "outcome_firewall": {
            "formal_model_forward_before_manifest": False,
            **a11_provenance,
        },
        "protocol": {
            "path": str(PROTOCOL_PATH.relative_to(PROJECT_ROOT)),
            "sha256": protocol_sha,
        },
        "sources": {
            "pie": pie_identity,
            "dataset": {
                "google_drive_id": "12xeoHpcnOvV-i-Ein6Umcrm17f0-MPqU",
                "bytes": DATASET_BYTES,
                "sha256": DATASET_SHA256,
                "raw_cases": len(raw_data),
                "redistributed": False,
            },
            "model": model_identity,
            "transformers_version_for_preparation": transformers.__version__,
            "tokenizer_class": tokenizer.__class__.__name__,
        },
        "execution": {
            "physical_gpu": int(os.environ.get("KV_RELOCATION_PHYSICAL_GPU", "1")),
            "dtype": "bfloat16",
            "batch_size": 1,
            "attention_implementation": "author eager implementation",
            "expected_runtime": expected_runtime,
            "horizon": HORIZON,
            "timing_horizons": list(HORIZONS),
            "warmup_invocations_per_path": 10,
            "timing_repeats": TIMING_REPEATS,
            "frontier_paths": [
                "pf",
                "suffix10",
                "suffix30",
                "suffix50",
                "suffix70",
                "suffix90",
            ],
            "timing_reference": "one_chunk_target_prefix_pf",
            "quality_anchors": {
                "suffix10": "recipient_gold_suffix10_schedule",
                "suffix30": "recipient_gold_suffix30_schedule",
                "suffix50": "recipient_gold_suffix50_schedule",
                "suffix70": "recipient_gold_suffix70_schedule",
                "suffix90": "recipient_gold_suffix90_schedule",
            },
            "manifest_relative_path": str(A12_MANIFEST_RELATIVE),
            "raw_output_relative_path": str(A12_RAW_RELATIVE),
            "analysis_output_relative_path": str(A12_ANALYSIS_RELATIVE),
            "analysis_seed": ANALYSIS_SEED,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        },
        "selection": {
            "namespace": SELECTION_NAMESPACE,
            "excluded_a11_cases": len(excluded_a11),
            "excluded_a11_dataset_indices_sha256": canonical_sha256(
                sorted(excluded_a11)
            ),
            "eligible_cases": len(eligible),
            "eligible_prompt_lengths": percentile_summary(
                [case["prompt_length"] for case in eligible]
            ),
            "eligible_inserted_lengths": percentile_summary(
                [case["inserted_length"] for case in eligible]
            ),
            "eligible_suffix_lengths": percentile_summary(
                [case["unchanged_suffix_length"] for case in eligible]
            ),
            "warmup_case": warmup,
            "control_cases": controls,
            "formal_cases": formal,
        },
        "source_hashes": script_hashes,
    }
    payload["run_fingerprint"] = canonical_sha256(payload)
    atomic_json_create_new(manifest_path, payload)
    print(
        json.dumps(
            {
                "manifest": str(manifest_path),
                "manifest_sha256": canonicalized_sha256_file(manifest_path),
                "run_fingerprint": payload["run_fingerprint"],
                "eligible_cases": len(eligible),
                "formal_cases": len(formal),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
