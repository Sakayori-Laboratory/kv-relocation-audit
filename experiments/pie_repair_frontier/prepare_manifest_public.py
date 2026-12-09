#!/usr/bin/env python3
"""Rebuild a portable A12 selection manifest.

The canonical A12 preparer excludes A11 cases by reading a frozen A11 result
manifest.  This public entry point removes that historical dependency: it
reconstructs the A11 exclusion set directly from the hash-pinned released data,
verifies the set against A11's public evidence digest, and then performs the
deterministic A12 selection.  No model forward is executed.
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
PROJECT_EXPERIMENTS = SOURCE_DIR.parent
A12_CANONICAL_PREPARER = SOURCE_DIR / "prepare_manifest.py"
A11_CANONICAL_PREPARER = PROJECT_EXPERIMENTS / "pie_dual_contract/prepare_manifest.py"
A11_PUBLIC_PREPARER = (
    PROJECT_EXPERIMENTS / "pie_dual_contract/prepare_manifest_public.py"
)
DEFAULT_A12_PROTOCOL_SUMMARY = SOURCE_DIR / "PUBLIC_PROTOCOL_SUMMARY.json"
DEFAULT_A11_PROTOCOL_SUMMARY = (
    PROJECT_EXPERIMENTS / "pie_dual_contract/PUBLIC_PROTOCOL_SUMMARY.json"
)
DEFAULT_A11_EVIDENCE_SUMMARY = (
    PROJECT_EXPERIMENTS / "pie_dual_contract/PUBLIC_EVIDENCE_SUMMARY.json"
)
PUBLIC_SCHEMA = "a12-public-selection-manifest-v1"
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


def validate_a12_public_summary(
    summary: Mapping[str, Any], canonical: ModuleType
) -> dict[str, str]:
    if summary.get("protocol_id") != canonical.PROTOCOL_ID:
        raise RuntimeError("public A12 protocol identity mismatch")
    privacy = summary.get("privacy")
    if not isinstance(privacy, Mapping) or any(
        privacy.get(key) is not False
        for key in (
            "contains_decoded_text",
            "contains_host",
            "contains_persistent_gpu_uuid",
            "contains_token_id_arrays",
        )
    ):
        raise RuntimeError("public A12 summary violates the privacy contract")
    frozen = summary.get("frozen_manifest")
    final = summary.get("final_analysis")
    frontier = summary.get("frontier_rows")
    if not all(isinstance(value, Mapping) for value in (frozen, final, frontier)):
        raise RuntimeError("public A12 evidence receipts are incomplete")
    return {
        "canonical_manifest_sha256": require_sha256(
            frozen.get("sha256"), "A12 canonical manifest"
        ),
        "final_analysis_sha256": require_sha256(
            final.get("sha256"), "A12 final analysis"
        ),
        "frontier_rows_sha256": require_sha256(
            frontier.get("sha256"), "A12 frontier rows"
        ),
        "completion_receipt_sha256": require_sha256(
            summary.get("completion_receipt_sha256"), "A12 completion receipt"
        ),
    }


def select_a12_eligible_cases(
    *,
    raw_data: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    construct_trainable_data: Any,
    excluded_a11: set[int],
    canonical: ModuleType,
) -> list[dict[str, Any]]:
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
            dataset_index = start + offset
            if dataset_index in excluded_a11:
                continue
            if not isinstance(raw_item, Mapping) or not isinstance(
                constructed, Mapping
            ):
                raise RuntimeError("unexpected PIE case type")
            case = canonical.build_case(
                dataset_index=dataset_index,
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
        raise RuntimeError(f"only {len(eligible)} eligible A12 cases")
    selected = [dict(case) for case in eligible[:required]]
    controls = selected[: canonical.CONTROL_CASES]
    formal = selected[
        canonical.CONTROL_CASES : canonical.CONTROL_CASES + canonical.FORMAL_CASES
    ]
    warmup = selected[-1]
    paths = ("pf", "suffix10", "suffix30", "suffix50", "suffix70", "suffix90")
    for ordinal, case in enumerate(formal):
        case["formal_ordinal"] = ordinal
        case["timing_orders_frontier"] = canonical.timing_orders(ordinal, paths)
    return {
        "warmup_case": warmup,
        "control_cases": controls,
        "formal_cases": formal,
    }


def public_source_paths() -> dict[str, Path]:
    return {
        "prepare_manifest_public.py": Path(__file__).resolve(),
        "prepare_manifest.py": A12_CANONICAL_PREPARER,
        "run.py": SOURCE_DIR / "run.py",
        "run_public.py": SOURCE_DIR / "run_public.py",
        "analyze.py": SOURCE_DIR / "analyze.py",
        "analyze_public.py": SOURCE_DIR / "analyze_public.py",
        "PUBLIC_PROTOCOL_SUMMARY.json": DEFAULT_A12_PROTOCOL_SUMMARY,
        "requirements.txt": SOURCE_DIR / "requirements.txt",
        "a11/prepare_manifest_public.py": A11_PUBLIC_PREPARER,
        "a11/PUBLIC_PROTOCOL_SUMMARY.json": DEFAULT_A11_PROTOCOL_SUMMARY,
        "a11/PUBLIC_EVIDENCE_SUMMARY.json": DEFAULT_A11_EVIDENCE_SUMMARY,
    }


def selection_indices(selection: Mapping[str, Any]) -> list[int]:
    warmup = selection.get("warmup_case")
    controls = selection.get("control_cases")
    formal = selection.get("formal_cases")
    if not isinstance(warmup, Mapping) or not isinstance(controls, list) or not isinstance(
        formal, list
    ):
        raise RuntimeError("invalid reconstructed A12 selection")
    indices = [
        int(row["dataset_index"]) for row in [*controls, *formal, warmup]
    ]
    if len(indices) != len(set(indices)):
        raise RuntimeError("reconstructed A12 case identities are not unique")
    return sorted(indices)


def validate_public_manifest(path: Path) -> dict[str, Any]:
    """Validate a fresh public manifest without A11 result artifacts."""

    canonical = load_module(A12_CANONICAL_PREPARER, "a12_canonical_public_validator")
    payload = load_json_object(path)
    without = dict(payload)
    fingerprint = without.pop("run_fingerprint", None)
    if (
        payload.get("schema_version") != PUBLIC_SCHEMA
        or payload.get("protocol_id") != canonical.PROTOCOL_ID
        or payload.get("model_forward_performed") is not False
        or fingerprint != canonical.canonical_sha256(without)
    ):
        raise RuntimeError("invalid A12 public manifest identity")
    execution = payload.get("execution")
    expected_paths = ["pf", "suffix10", "suffix30", "suffix50", "suffix70", "suffix90"]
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
        or execution.get("frontier_paths") != expected_paths
        or execution.get("timing_reference") != "one_chunk_target_prefix_pf"
        or not isinstance(execution.get("expected_runtime"), Mapping)
    ):
        raise RuntimeError("invalid A12 public execution grid")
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
        raise RuntimeError("invalid A12 public runtime binding")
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
        raise RuntimeError("invalid A12 public input identity")
    selection = payload.get("selection")
    if not isinstance(selection, Mapping):
        raise RuntimeError("A12 public selection is missing")
    if (
        len(selection.get("control_cases", [])) != canonical.CONTROL_CASES
        or len(selection.get("formal_cases", [])) != canonical.FORMAL_CASES
        or selection.get("excluded_a11_cases") != 193
    ):
        raise RuntimeError("A12 public selection count mismatch")
    digest = canonical.canonical_sha256(selection_indices(selection))
    if digest != selection.get("selected_dataset_indices_sha256"):
        raise RuntimeError("A12 public selected-index digest mismatch")
    source_hashes = payload.get("source_hashes")
    paths = public_source_paths()
    if not isinstance(source_hashes, Mapping) or set(source_hashes) != set(paths):
        raise RuntimeError("A12 public source inventory mismatch")
    for label, source in paths.items():
        if not source.is_file() or source_hashes.get(label) != canonical.sha256_file(source):
            raise RuntimeError(f"A12 public source changed: {label}")
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Verify released PIE inputs, reconstruct the public A11 exclusion set, "
            "and rebuild the held-out A12 public selection manifest. This CPU-only "
            "step performs no model forward and does not consume A11 result files."
        )
    )
    parser.add_argument("--dataset", required=True, type=Path, help="Hash-pinned PIE .gz file")
    parser.add_argument("--pie-repo", required=True, type=Path, help="PIE checkout at the pinned commit")
    parser.add_argument("--model-snapshot", required=True, type=Path, help="Pinned local model snapshot")
    parser.add_argument("--manifest", required=True, type=Path, help="Fresh output JSON; must not exist")
    parser.add_argument(
        "--public-protocol-summary", type=Path, default=DEFAULT_A12_PROTOCOL_SUMMARY
    )
    parser.add_argument(
        "--a11-public-protocol-summary",
        type=Path,
        default=DEFAULT_A11_PROTOCOL_SUMMARY,
    )
    parser.add_argument(
        "--a11-public-evidence-summary",
        type=Path,
        default=DEFAULT_A11_EVIDENCE_SUMMARY,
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

    a12 = load_module(A12_CANONICAL_PREPARER, "a12_canonical_preparer_public")
    a11 = load_module(A11_CANONICAL_PREPARER, "a11_canonical_preparer_for_a12_public")
    a11_public = load_module(
        A11_PUBLIC_PREPARER, "a11_public_preparer_for_a12_public"
    )
    a12_summary_path = args.public_protocol_summary.resolve()
    a11_protocol_path = args.a11_public_protocol_summary.resolve()
    a11_evidence_path = args.a11_public_evidence_summary.resolve()
    a12_summary = load_json_object(a12_summary_path)
    a11_protocol = load_json_object(a11_protocol_path)
    a11_evidence = load_json_object(a11_evidence_path)
    a12_receipts = validate_a12_public_summary(a12_summary, a12)
    a11_identity = a11_public.validate_public_summaries(
        a11_protocol, a11_evidence, a11
    )

    dataset = args.dataset.resolve()
    pie_repo = args.pie_repo.resolve()
    snapshot = args.model_snapshot.resolve()
    a12.validate_dataset(dataset)
    pie_identity = a12.validate_pie_checkout(pie_repo)
    model_identity = a12.snapshot_identity(snapshot)

    try:
        import fuzzywuzzy
        import huggingface_hub
        import numpy
        import tokenizers
        import torch
        import transformers
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover - environment preflight
        raise RuntimeError("the pinned A12 manifest environment is incomplete") from exc
    if transformers.__version__ != "4.39.1":
        raise RuntimeError(
            f"manifest preparation requires transformers 4.39.1, got {transformers.__version__}"
        )
    if importlib.util.find_spec("Levenshtein") is not None:
        raise RuntimeError("Levenshtein must be absent for the frozen fuzzywuzzy backend")

    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    construct_trainable_data = a12.import_prompt_builder(pie_repo)
    with gzip.open(dataset, "rb") as handle:
        raw_data = pickle.load(handle)  # noqa: S301 - loaded only after SHA validation
    if not isinstance(raw_data, list) or len(raw_data) != 18_000:
        raise RuntimeError("unexpected PIE dataset shape")

    a11_eligible = a11_public.select_eligible_cases(
        raw_data=raw_data,
        tokenizer=tokenizer,
        construct_trainable_data=construct_trainable_data,
        canonical=a11,
    )
    a11_selection = a11_public.finalize_selection(a11_eligible, a11)
    a11_digest = a11_public.verify_selection_against_public_evidence(
        a11_selection, a11_identity, a11
    )
    excluded_a11 = set(a11_public.selected_indices(a11_selection))

    eligible = select_a12_eligible_cases(
        raw_data=raw_data,
        tokenizer=tokenizer,
        construct_trainable_data=construct_trainable_data,
        excluded_a11=excluded_a11,
        canonical=a12,
    )
    selection = finalize_selection(eligible, a12)
    a12_selected = selection_indices(selection)
    if excluded_a11.intersection(a12_selected):
        raise RuntimeError("A12 reconstruction leaked an excluded A11 case")
    a12_digest = a12.canonical_sha256(a12_selected)

    source_files = public_source_paths()
    source_files["PUBLIC_PROTOCOL_SUMMARY.json"] = a12_summary_path
    source_files["a11/PUBLIC_PROTOCOL_SUMMARY.json"] = a11_protocol_path
    source_files["a11/PUBLIC_EVIDENCE_SUMMARY.json"] = a11_evidence_path
    for label, path in source_files.items():
        if not path.is_file():
            raise RuntimeError(f"missing public source: {label}")

    payload: dict[str, Any] = {
        "schema_version": PUBLIC_SCHEMA,
        "protocol_id": a12.PROTOCOL_ID,
        "created_at_utc": a12.utc_now(),
        "manifest_purpose": (
            "public input verification and deterministic held-out selection "
            "reconstruction; not a canonical execution-authorization manifest"
        ),
        "model_forward_performed": False,
        "public_receipts": {
            "a12_protocol_summary_sha256": a12.sha256_file(a12_summary_path),
            "a11_protocol_summary_sha256": a12.sha256_file(a11_protocol_path),
            "a11_evidence_summary_sha256": a12.sha256_file(a11_evidence_path),
            **a12_receipts,
        },
        "sources": {
            "pie": pie_identity,
            "dataset": {
                "bytes": dataset.stat().st_size,
                "sha256": a12.sha256_file(dataset),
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
            "horizon": a12.HORIZON,
            "timing_horizons": list(a12.HORIZONS),
            "warmup_invocations_per_path": 10,
            "timing_repeats": a12.TIMING_REPEATS,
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
            "analysis_seed": a12.ANALYSIS_SEED,
            "bootstrap_resamples": a12.BOOTSTRAP_RESAMPLES,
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
            "namespace": a12.SELECTION_NAMESPACE,
            "excluded_a11_cases": len(excluded_a11),
            "excluded_a11_dataset_indices_sha256": a11_digest,
            "eligible_cases": len(eligible),
            "eligible_prompt_lengths": a12.percentile_summary(
                [case["prompt_length"] for case in eligible]
            ),
            "eligible_inserted_lengths": a12.percentile_summary(
                [case["inserted_length"] for case in eligible]
            ),
            "eligible_suffix_lengths": a12.percentile_summary(
                [case["unchanged_suffix_length"] for case in eligible]
            ),
            "selected_dataset_indices_sha256": a12_digest,
            **selection,
        },
        "source_hashes": {
            label: a12.sha256_file(path) for label, path in source_files.items()
        },
    }
    payload["run_fingerprint"] = a12.canonical_sha256(payload)
    a12.atomic_json_create_new(manifest_path, payload)
    print(
        json.dumps(
            {
                "manifest": manifest_path.name,
                "manifest_sha256": a12.sha256_file(manifest_path),
                "run_fingerprint": payload["run_fingerprint"],
                "eligible_cases": len(eligible),
                "formal_cases": len(selection["formal_cases"]),
                "excluded_a11_dataset_indices_sha256": a11_digest,
                "selected_dataset_indices_sha256": a12_digest,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
