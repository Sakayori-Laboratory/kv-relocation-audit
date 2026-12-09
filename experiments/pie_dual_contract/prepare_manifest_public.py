#!/usr/bin/env python3
"""Rebuild a portable A11 selection manifest.

This entry point intentionally does not reproduce the canonical execution
authorization manifest.  The latter records a sequential stopping/amendment
history that is irrelevant to a fresh public reconstruction and is enforced
by the frozen runner.  Instead, this script verifies the released inputs,
replays the deterministic case selection, checks it against the public
evidence summary, and writes a self-contained selection manifest.  It performs
no model forward and fails closed on every pinned input mismatch.
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import pickle
import platform
import re
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Mapping, Sequence


SOURCE_DIR = Path(__file__).resolve().parent
CANONICAL_PREPARER = SOURCE_DIR / "prepare_manifest.py"
DEFAULT_PROTOCOL_SUMMARY = SOURCE_DIR / "PUBLIC_PROTOCOL_SUMMARY.json"
DEFAULT_EVIDENCE_SUMMARY = SOURCE_DIR / "PUBLIC_EVIDENCE_SUMMARY.json"
PUBLIC_SCHEMA = "a11-public-selection-manifest-v1"
HEX_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def load_module(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import local module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_json_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"cannot read JSON object: {path}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return payload


def require_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or HEX_SHA256.fullmatch(value) is None:
        raise RuntimeError(f"invalid SHA-256 in {label}")
    return value


def privacy_summary_is_public(payload: Mapping[str, Any]) -> bool:
    privacy = payload.get("privacy")
    return isinstance(privacy, Mapping) and all(
        privacy.get(key) is False
        for key in (
            "contains_decoded_text",
            "contains_host",
            "contains_persistent_gpu_uuid",
            "contains_token_id_arrays",
        )
    )


def validate_public_summaries(
    protocol_summary: Mapping[str, Any],
    evidence_summary: Mapping[str, Any],
    canonical: ModuleType,
) -> dict[str, Any]:
    """Validate only public A11 identity claims."""

    if (
        protocol_summary.get("protocol_id") != canonical.PROTOCOL_ID
        or evidence_summary.get("protocol_id") != canonical.PROTOCOL_ID
    ):
        raise RuntimeError("public A11 protocol identity mismatch")
    if not privacy_summary_is_public(protocol_summary) or not privacy_summary_is_public(
        evidence_summary
    ):
        raise RuntimeError("public A11 summary violates the privacy contract")

    frozen = evidence_summary.get("frozen_sources")
    selection = evidence_summary.get("case_selection")
    if not isinstance(frozen, Mapping) or not isinstance(selection, Mapping):
        raise RuntimeError("public A11 evidence summary is incomplete")
    if (
        frozen.get("dataset_sha256") != canonical.DATASET_SHA256
        or frozen.get("model_revision") != canonical.MODEL_REVISION
    ):
        raise RuntimeError("public A11 frozen-source identity mismatch")
    expected_counts = {
        "warmup_cases": canonical.WARMUP_CASES,
        "control_cases": canonical.CONTROL_CASES,
        "formal_cases": canonical.FORMAL_CASES,
    }
    if any(selection.get(key) != value for key, value in expected_counts.items()):
        raise RuntimeError("public A11 selection counts mismatch")
    expected_total = sum(expected_counts.values())
    if selection.get("excluded_dataset_indices") != expected_total:
        raise RuntimeError("public A11 selected-index count mismatch")
    selected_digest = require_sha256(
        selection.get("excluded_dataset_indices_sha256"),
        "A11 selected indices",
    )
    canonical_manifest = evidence_summary.get("canonical_manifest")
    if not isinstance(canonical_manifest, Mapping):
        raise RuntimeError("public A11 canonical-manifest receipt is missing")
    require_sha256(canonical_manifest.get("sha256"), "A11 canonical manifest")
    return {
        "selected_cases": expected_total,
        "selected_indices_sha256": selected_digest,
    }


def select_eligible_cases(
    *,
    raw_data: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    construct_trainable_data: Any,
    canonical: ModuleType,
) -> list[dict[str, Any]]:
    """Replay the canonical pure prompt selection without any model forward."""

    eligible: list[dict[str, Any]] = []
    for start in range(0, len(raw_data), 256):
        raw_batch = raw_data[start : start + 256]
        constructed_batch = construct_trainable_data(
            raw_batch, language="python", with_context=True
        )
        if not isinstance(constructed_batch, Sequence) or len(constructed_batch) != len(
            raw_batch
        ):
            raise RuntimeError("PIE prompt builder changed the case count")
        for offset, (raw_item, constructed) in enumerate(
            zip(raw_batch, constructed_batch, strict=True)
        ):
            if not isinstance(raw_item, Mapping) or not isinstance(
                constructed, Mapping
            ):
                raise RuntimeError("unexpected PIE case type")
            case = canonical.build_case(
                dataset_index=start + offset,
                item=raw_item,
                constructed=constructed,
                tokenizer=tokenizer,
            )
            if case is not None:
                eligible.append(case)
    eligible.sort(key=lambda case: (case["selection_score"], case["dataset_index"]))
    return eligible


def finalize_selection(
    eligible: Sequence[Mapping[str, Any]], canonical: ModuleType
) -> dict[str, Any]:
    required = canonical.WARMUP_CASES + canonical.CONTROL_CASES + canonical.FORMAL_CASES
    if len(eligible) < required:
        raise RuntimeError(f"only {len(eligible)} eligible A11 cases")
    selected = [dict(case) for case in eligible[:required]]
    controls = selected[: canonical.CONTROL_CASES]
    formal = selected[
        canonical.CONTROL_CASES : canonical.CONTROL_CASES + canonical.FORMAL_CASES
    ]
    warmup = selected[-1]
    for ordinal, case in enumerate(formal):
        case["formal_ordinal"] = ordinal
        case["timing_orders_stage2"] = canonical.timing_orders(
            ordinal, ("pf", "pie_released", "pie_b1")
        )
        case["timing_orders_suffix30"] = canonical.timing_orders(
            ordinal, ("pf", "suffix30")
        )
    return {
        "warmup_case": warmup,
        "control_cases": controls,
        "formal_cases": formal,
    }


def selected_indices(selection: Mapping[str, Any]) -> list[int]:
    rows: list[Mapping[str, Any]] = []
    warmup = selection.get("warmup_case")
    controls = selection.get("control_cases")
    formal = selection.get("formal_cases")
    if not isinstance(warmup, Mapping) or not isinstance(controls, list) or not isinstance(
        formal, list
    ):
        raise RuntimeError("invalid reconstructed A11 selection")
    rows.extend(controls)
    rows.extend(formal)
    rows.append(warmup)
    indices = [int(row["dataset_index"]) for row in rows]
    if len(indices) != len(set(indices)):
        raise RuntimeError("reconstructed A11 case identities are not unique")
    return sorted(indices)


def verify_selection_against_public_evidence(
    selection: Mapping[str, Any], public_identity: Mapping[str, Any], canonical: ModuleType
) -> str:
    indices = selected_indices(selection)
    if len(indices) != int(public_identity["selected_cases"]):
        raise RuntimeError("reconstructed A11 case count differs from public evidence")
    digest = canonical.canonical_sha256(indices)
    if digest != public_identity["selected_indices_sha256"]:
        raise RuntimeError("reconstructed A11 selected-index digest mismatch")
    return digest


def public_source_paths() -> dict[str, Path]:
    return {
        "prepare_manifest_public.py": Path(__file__).resolve(),
        "prepare_manifest.py": CANONICAL_PREPARER,
        "run.py": SOURCE_DIR / "run.py",
        "run_public.py": SOURCE_DIR / "run_public.py",
        "analyze.py": SOURCE_DIR / "analyze.py",
        "analyze_public.py": SOURCE_DIR / "analyze_public.py",
        "PUBLIC_PROTOCOL_SUMMARY.json": DEFAULT_PROTOCOL_SUMMARY,
        "PUBLIC_EVIDENCE_SUMMARY.json": DEFAULT_EVIDENCE_SUMMARY,
        "requirements.txt": SOURCE_DIR / "requirements.txt",
    }


def validate_public_manifest(path: Path) -> dict[str, Any]:
    """Validate a fresh public manifest without historical result files."""

    canonical = load_module(CANONICAL_PREPARER, "a11_canonical_public_validator")
    payload = load_json_object(path)
    without = dict(payload)
    fingerprint = without.pop("run_fingerprint", None)
    if (
        payload.get("schema_version") != PUBLIC_SCHEMA
        or payload.get("protocol_id") != canonical.PROTOCOL_ID
        or payload.get("model_forward_performed") is not False
        or fingerprint != canonical.canonical_sha256(without)
    ):
        raise RuntimeError("invalid A11 public manifest identity")
    execution = payload.get("execution")
    required_runtime = {
        "python",
        "torch",
        "cuda_build",
        "transformers",
        "tokenizers",
        "huggingface_hub",
        "numpy",
        "fuzzywuzzy",
        "levenshtein_available",
        "visible_devices",
        "logical_device",
        "physical_device",
        "gpu_name",
    }
    if (
        not isinstance(execution, Mapping)
        or execution.get("timing_horizons") != list(canonical.HORIZONS)
        or execution.get("stage2_paths") != ["pf", "pie_released", "pie_b1"]
        or execution.get("stage3_paths") != ["pf", "suffix30"]
        or execution.get("timing_reference") != "one_chunk_target_prefix_pf"
        or not isinstance(execution.get("expected_runtime"), Mapping)
    ):
        raise RuntimeError("invalid A11 public execution grid")
    expected_runtime = execution["expected_runtime"]
    physical_gpu = execution.get("physical_gpu")
    if (
        set(expected_runtime) != required_runtime
        or isinstance(physical_gpu, bool)
        or not isinstance(physical_gpu, int)
        or physical_gpu < 0
        or execution.get("logical_device") != 0
        or expected_runtime.get("physical_device") != physical_gpu
        or expected_runtime.get("logical_device") != 0
        or expected_runtime.get("visible_devices") != str(physical_gpu)
        or expected_runtime.get("gpu_name") != execution.get("gpu_name")
        or expected_runtime.get("levenshtein_available") is not False
    ):
        raise RuntimeError("invalid A11 public runtime binding")
    sources = payload.get("sources")
    dataset_identity = sources.get("dataset") if isinstance(sources, Mapping) else None
    model_identity = sources.get("model") if isinstance(sources, Mapping) else None
    pie_identity = sources.get("pie") if isinstance(sources, Mapping) else None
    if (
        not isinstance(sources, Mapping)
        or not isinstance(dataset_identity, Mapping)
        or not isinstance(model_identity, Mapping)
        or not isinstance(pie_identity, Mapping)
        or dataset_identity.get("sha256") != canonical.DATASET_SHA256
        or model_identity.get("revision") != canonical.MODEL_REVISION
        or pie_identity.get("commit") != canonical.PIE_COMMIT
    ):
        raise RuntimeError("invalid A11 public input identity")
    selection = payload.get("selection")
    if not isinstance(selection, Mapping):
        raise RuntimeError("A11 public selection is missing")
    if (
        len(selection.get("control_cases", [])) != canonical.CONTROL_CASES
        or len(selection.get("formal_cases", [])) != canonical.FORMAL_CASES
    ):
        raise RuntimeError("A11 public selection count mismatch")
    digest = canonical.canonical_sha256(selected_indices(selection))
    if digest != selection.get("selected_dataset_indices_sha256"):
        raise RuntimeError("A11 public selected-index digest mismatch")
    source_hashes = payload.get("source_hashes")
    paths = public_source_paths()
    if not isinstance(source_hashes, Mapping) or set(source_hashes) != set(paths):
        raise RuntimeError("A11 public source inventory mismatch")
    for label, source in paths.items():
        if not source.is_file() or source_hashes.get(label) != canonical.sha256_file(source):
            raise RuntimeError(f"A11 public source changed: {label}")
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Verify released PIE inputs and rebuild the deterministic A11 public "
            "selection manifest. This CPU-only step performs no model forward and "
            "does not replace the canonical execution-authorization manifest."
        )
    )
    parser.add_argument("--dataset", required=True, type=Path, help="Hash-pinned PIE .gz file")
    parser.add_argument("--pie-repo", required=True, type=Path, help="PIE checkout at the pinned commit")
    parser.add_argument("--model-snapshot", required=True, type=Path, help="Pinned local model snapshot")
    parser.add_argument("--manifest", required=True, type=Path, help="Fresh output JSON; must not exist")
    parser.add_argument(
        "--public-protocol-summary", type=Path, default=DEFAULT_PROTOCOL_SUMMARY
    )
    parser.add_argument(
        "--public-evidence-summary", type=Path, default=DEFAULT_EVIDENCE_SUMMARY
    )
    parser.add_argument("--physical-gpu", required=True, type=int)
    parser.add_argument("--logical-device", type=int, default=0)
    parser.add_argument("--gpu-name", required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.physical_gpu < 0 or args.logical_device != 0 or not args.gpu_name.strip():
        raise RuntimeError(
            "physical GPU must be non-negative and the single visible logical device must be 0"
        )
    manifest_path = args.manifest.resolve()
    if manifest_path.exists():
        raise RuntimeError("refusing to overwrite an existing public manifest")

    canonical = load_module(CANONICAL_PREPARER, "a11_canonical_preparer_public")
    protocol_path = args.public_protocol_summary.resolve()
    evidence_path = args.public_evidence_summary.resolve()
    protocol_summary = load_json_object(protocol_path)
    evidence_summary = load_json_object(evidence_path)
    public_identity = validate_public_summaries(
        protocol_summary, evidence_summary, canonical
    )

    dataset = args.dataset.resolve()
    pie_repo = args.pie_repo.resolve()
    snapshot = args.model_snapshot.resolve()
    canonical.validate_dataset(dataset)
    pie_identity = canonical.validate_pie_checkout(pie_repo)
    model_identity = canonical.snapshot_identity(snapshot)

    try:
        import fuzzywuzzy
        import huggingface_hub
        import numpy
        import tokenizers
        import torch
        import transformers
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover - environment preflight
        raise RuntimeError("the pinned A11 manifest environment is incomplete") from exc
    if transformers.__version__ != "4.39.1":
        raise RuntimeError(
            f"manifest preparation requires transformers 4.39.1, got {transformers.__version__}"
        )
    if importlib.util.find_spec("Levenshtein") is not None:
        raise RuntimeError("Levenshtein must be absent for the frozen fuzzywuzzy backend")

    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    construct_trainable_data = canonical.import_prompt_builder(pie_repo)
    with gzip.open(dataset, "rb") as handle:
        raw_data = pickle.load(handle)  # noqa: S301 - loaded only after SHA validation
    if not isinstance(raw_data, list) or len(raw_data) != 18_000:
        raise RuntimeError("unexpected PIE dataset shape")

    eligible = select_eligible_cases(
        raw_data=raw_data,
        tokenizer=tokenizer,
        construct_trainable_data=construct_trainable_data,
        canonical=canonical,
    )
    selection = finalize_selection(eligible, canonical)
    selected_digest = verify_selection_against_public_evidence(
        selection, public_identity, canonical
    )

    source_files = public_source_paths()
    source_files["PUBLIC_PROTOCOL_SUMMARY.json"] = protocol_path
    source_files["PUBLIC_EVIDENCE_SUMMARY.json"] = evidence_path
    for label, path in source_files.items():
        if not path.is_file():
            raise RuntimeError(f"missing public source: {label}")

    payload: dict[str, Any] = {
        "schema_version": PUBLIC_SCHEMA,
        "protocol_id": canonical.PROTOCOL_ID,
        "created_at_utc": canonical.utc_now(),
        "manifest_purpose": (
            "public input verification and deterministic selection reconstruction; "
            "not a canonical execution-authorization manifest"
        ),
        "model_forward_performed": False,
        "public_receipts": {
            "protocol_summary_sha256": canonical.sha256_file(protocol_path),
            "evidence_summary_sha256": canonical.sha256_file(evidence_path),
            "canonical_manifest_sha256": evidence_summary["canonical_manifest"]["sha256"],
        },
        "sources": {
            "pie": pie_identity,
            "dataset": {
                "bytes": dataset.stat().st_size,
                "sha256": canonical.sha256_file(dataset),
                "raw_cases": len(raw_data),
            },
            "model": model_identity,
            "tokenizer_class": tokenizer.__class__.__name__,
        },
        "preparation_runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "tokenizers": tokenizers.__version__,
            "huggingface_hub": huggingface_hub.__version__,
            "fuzzywuzzy": fuzzywuzzy.__version__,
        },
        "execution": {
            "physical_gpu": args.physical_gpu,
            "logical_device": args.logical_device,
            "gpu_name": args.gpu_name.strip(),
            "dtype": "bfloat16",
            "batch_size": 1,
            "horizon": canonical.HORIZON,
            "timing_horizons": list(canonical.HORIZONS),
            "warmup_invocations_per_path": 10,
            "timing_repeats": canonical.TIMING_REPEATS,
            "stage2_paths": ["pf", "pie_released", "pie_b1"],
            "stage3_paths": ["pf", "suffix30"],
            "timing_reference": "one_chunk_target_prefix_pf",
            "quality_anchors": {
                "pie_released": "recipient_gold_author_boundary",
                "pie_b1": "recipient_gold_standard_boundary",
                "suffix30": "recipient_gold_suffix30_schedule",
            },
            "analysis_seed": canonical.ANALYSIS_SEED,
            "bootstrap_resamples": canonical.BOOTSTRAP_RESAMPLES,
            "expected_runtime": {
                "python": sys.version,
                "torch": torch.__version__,
                "cuda_build": torch.version.cuda,
                "transformers": transformers.__version__,
                "tokenizers": tokenizers.__version__,
                "huggingface_hub": huggingface_hub.__version__,
                "numpy": numpy.__version__,
                "fuzzywuzzy": fuzzywuzzy.__version__,
                "levenshtein_available": False,
                "visible_devices": str(args.physical_gpu),
                "logical_device": args.logical_device,
                "physical_device": args.physical_gpu,
                "gpu_name": args.gpu_name.strip(),
            },
        },
        "selection": {
            "namespace": canonical.SELECTION_NAMESPACE,
            "eligible_cases": len(eligible),
            "eligible_prompt_lengths": canonical.percentile_summary(
                [case["prompt_length"] for case in eligible]
            ),
            "eligible_inserted_lengths": canonical.percentile_summary(
                [case["inserted_length"] for case in eligible]
            ),
            "eligible_suffix_lengths": canonical.percentile_summary(
                [case["unchanged_suffix_length"] for case in eligible]
            ),
            "selected_dataset_indices_sha256": selected_digest,
            **selection,
        },
        "source_hashes": {
            label: canonical.sha256_file(path) for label, path in source_files.items()
        },
    }
    payload["run_fingerprint"] = canonical.canonical_sha256(payload)
    canonical.atomic_json_create_new(manifest_path, payload)
    print(
        json.dumps(
            {
                "manifest": manifest_path.name,
                "manifest_sha256": canonical.sha256_file(manifest_path),
                "run_fingerprint": payload["run_fingerprint"],
                "eligible_cases": len(eligible),
                "formal_cases": len(selection["formal_cases"]),
                "selected_dataset_indices_sha256": selected_digest,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
