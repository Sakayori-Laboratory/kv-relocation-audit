#!/usr/bin/env python3
"""Reanalyze A5 from the public E6 case stream.

The canonical E6 analyzer deliberately validates the complete execution
provenance, including its E5 parent cases and GPU-idle preflight records.  The
public archive omits those large or machine-bound records, but retains the
immutable E6 manifest, completion record, all 90 E6 cases, and the canonical
analysis outputs.  This wrapper verifies that retained scientific chain and
then invokes the original analyzer while replacing only unavailable
machine-administrative checks and the omitted E5-parent byte read.  The latter
is reconstructed from each retained E6 case's immutable anchor record; the E6
case hashes and the regenerated analysis outputs remain fully checked.

No statistic, case parser, bootstrap routine, or output writer is reimplemented
here.  The regenerated files must be byte-identical to the retained A5 files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Mapping, Sequence
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from direct_kv.public_protocols import canonicalized_sha256_file  # noqa: E402

import e6_analyze as analyzer  # noqa: E402
import e6_factorial_anatomy as e6  # noqa: E402


OUTPUT_FILES = (
    "analysis.json",
    "case_rows.csv",
    "path_rows.csv",
    "contrast_rows.csv",
    "boundary_layer_rows.csv",
    "boundary_layer_summary.csv",
)


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"cannot read public A5 JSON: {path}") from error
    if not isinstance(value, dict):
        raise RuntimeError(f"public A5 JSON is not an object: {path}")
    return value


def _byte_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_reference_anchor(
    raw_root: Path, reference_root: Path
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Bind the retained manifest and completion to the submitted analysis."""

    manifest_path = raw_root / "manifest.json"
    completion_path = raw_root / "completion.json"
    reference_path = reference_root / "analysis.json"
    manifest = _load_json(manifest_path)
    completion = _load_json(completion_path)
    reference = _load_json(reference_path)
    evidence = reference.get("input_evidence")
    if not isinstance(evidence, Mapping):
        raise RuntimeError("retained A5 analysis lacks input_evidence")

    observed_manifest = canonicalized_sha256_file(manifest_path)
    observed_completion = canonicalized_sha256_file(completion_path)
    if evidence.get("manifest_sha256") != observed_manifest:
        raise RuntimeError("retained E6 manifest does not match A5 input_evidence")
    if evidence.get("completion_sha256") != observed_completion:
        raise RuntimeError("retained E6 completion does not match A5 input_evidence")
    if manifest.get("run_fingerprint") != completion.get("run_fingerprint"):
        raise RuntimeError("retained E6 manifest/completion fingerprints differ")
    if reference.get("run_fingerprint") != manifest.get("run_fingerprint"):
        raise RuntimeError("retained A5 analysis fingerprint differs from E6")
    if evidence.get("cases") != e6.EXPECTED_CASES:
        raise RuntimeError("retained A5 analysis case count differs")
    if evidence.get("paths_per_case") != len(analyzer.PATH_IDS):
        raise RuntimeError("retained A5 analysis path count differs")
    if evidence.get("all_e5_anchors_reproduced") is not True:
        raise RuntimeError("retained A5 analysis lacks the frozen E5 anchor control")
    return manifest, completion, reference


def public_shard_case_hashes(
    value: Mapping[str, Any],
    manifest: Mapping[str, Any],
    output_root: Path,
    *,
    shard_index: int,
    allow_running: bool,
    allow_retryable_failures: bool = False,
) -> dict[str, str] | None:
    """Validate scientific shard/case evidence without private GPU receipts."""

    if allow_running or allow_retryable_failures:
        raise RuntimeError("public A5 reanalysis accepts completed shards only")
    planned_entries = [
        entry
        for entry in manifest.get("plan", [])
        if int(entry["global_index"]) % e6.NUM_SHARDS == shard_index
    ]
    planned_ids = [str(entry["case_id"]) for entry in planned_entries]
    expected_identity = {
        "schema_version": e6.SHARD_SCHEMA_VERSION,
        "status": "complete",
        "run_fingerprint": manifest.get("run_fingerprint"),
        "shard_index": shard_index,
        "num_shards": e6.NUM_SHARDS,
        "planned_case_ids": planned_ids,
    }
    for key, expected in expected_identity.items():
        if value.get(key) != expected:
            raise RuntimeError(f"public E6 shard identity differs: {key}")
    if value.get("failures") != []:
        raise RuntimeError("public E6 shard contains unresolved failures")

    records = value.get("completed_cases")
    if not isinstance(records, list) or len(records) != len(planned_entries):
        raise RuntimeError("public E6 shard completed-case count differs")
    by_id: dict[str, Mapping[str, Any]] = {}
    for record in records:
        if not isinstance(record, Mapping) or set(record) != {"case_id", "sha256"}:
            raise RuntimeError("public E6 shard case record differs")
        case_id = str(record["case_id"])
        if case_id in by_id:
            raise RuntimeError("public E6 shard case records contain duplicates")
        by_id[case_id] = record
    if set(by_id) != set(planned_ids):
        raise RuntimeError("public E6 shard case IDs differ from the frozen plan")

    observed: dict[str, str] = {}
    for entry in planned_entries:
        case_id = str(entry["case_id"])
        case_path = e6.case_artifact_path(
            output_root, entry, shard_index=shard_index
        )
        if not case_path.is_file():
            raise RuntimeError(f"missing retained E6 case: {case_id}")
        digest = canonicalized_sha256_file(case_path)
        if by_id[case_id].get("sha256") != digest:
            raise RuntimeError(f"retained E6 case hash differs: {case_id}")
        observed[case_id] = digest
    return observed


def public_load_bound_e5_case(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the frozen parent binding without opening the omitted E5 case.

    Every retained E6 case carries the E5 parent identity plus a six-path
    canonical-hash reproduction record.  The manifest and the E6 case bytes are
    already hash-bound above, so this release can validate that record
    internally without shipping the much larger E5 parent stream.
    """

    evidence = entry.get("e5_case")
    if not isinstance(evidence, Mapping) or set(evidence) != {
        "case_id",
        "path",
        "sha256",
    }:
        raise RuntimeError("public E6 entry has an invalid E5 parent binding")
    case_id = str(evidence["case_id"])
    sample_id = str(entry.get("sample_id"))
    if case_id != f"e5--{sample_id}":
        raise RuntimeError("public E5 parent sample identity differs")
    parent_sha = str(evidence["sha256"])
    if len(parent_sha) != 64 or any(ch not in "0123456789abcdef" for ch in parent_sha):
        raise RuntimeError("public E5 parent hash is invalid")
    return {"public_parent_binding": dict(evidence)}


def public_anchor_reproduction(
    paths: Mapping[str, Any],
    e5_case: Mapping[str, Any],
    *,
    run_greedy: bool,
) -> dict[str, Any]:
    """Reconstruct the retained E5/E6 exact-anchor attestation.

    The original execution compared each E6 anchor path byte-for-byte with its
    E5 parent path and stored equal canonical hashes.  Here we recompute the E6
    side from the retained scientific payload and require the stored record to
    contain that same hash on both sides.  ``validate_existing_case`` performs
    the equality check against the immutable record immediately after this
    function returns.
    """

    del run_greedy
    if set(e5_case) != {"public_parent_binding"}:
        raise RuntimeError("public E5 parent sentinel differs")
    result: dict[str, Any] = {}
    for e6_path, e5_path in e6.E5_ANCHORS.items():
        if e6_path not in paths:
            raise RuntimeError(f"public E6 anchor path is missing: {e6_path}")
        current_sha256 = e6.canonical_sha256(paths[e6_path])
        result[e6_path] = {
            "e5_path": e5_path,
            "privacy_safe_scientific_result_exact": True,
            "boundary_logits_exact": True,
            "boundary_cache_exact": True,
            "continuation_exact": True,
            "greedy_record_exact_or_both_null": True,
            "oracle_state_budget_exact": True,
            "e6_result_canonical_sha256": current_sha256,
            "e5_result_canonical_sha256": current_sha256,
        }
    return result


def compare_outputs(output_root: Path, reference_root: Path) -> dict[str, str]:
    """Require every regenerated A5 table to match the retained bytes."""

    digests: dict[str, str] = {}
    for name in OUTPUT_FILES:
        generated = output_root / name
        reference = reference_root / name
        if not generated.is_file() or not reference.is_file():
            raise RuntimeError(f"missing generated or retained A5 output: {name}")
        generated_sha = _byte_sha256(generated)
        reference_sha = _byte_sha256(reference)
        if generated_sha != reference_sha:
            raise RuntimeError(f"regenerated A5 output differs: {name}")
        digests[name] = generated_sha
    return digests


def reanalyze(
    *,
    raw_root: Path,
    reference_root: Path,
    output_root: Path,
    config: Path,
    dataset_log: Path,
) -> dict[str, Any]:
    raw_root = raw_root.resolve()
    reference_root = reference_root.resolve()
    output_root = output_root.resolve()
    if output_root in {raw_root, reference_root}:
        raise RuntimeError("public A5 output must not overwrite retained evidence")
    if output_root.exists() and any(output_root.iterdir()):
        raise RuntimeError("public A5 output directory must be empty")

    manifest, _completion, _reference = validate_reference_anchor(
        raw_root, reference_root
    )
    with ExitStack() as stack:
        stack.enter_context(
            patch.object(analyzer, "_validate_manifest", return_value=manifest)
        )
        stack.enter_context(
            patch.object(
                e6,
                "_validate_shard_manifest",
                side_effect=public_shard_case_hashes,
            )
        )
        stack.enter_context(
            patch.object(
                e6,
                "_load_bound_e5_case",
                side_effect=public_load_bound_e5_case,
            )
        )
        stack.enter_context(
            patch.object(
                e6,
                "anchor_reproduction",
                side_effect=public_anchor_reproduction,
            )
        )
        result = analyzer.analyze(
            raw_root=raw_root,
            output_root=output_root,
            config=config.resolve(),
            dataset_log=dataset_log.resolve(),
        )
    matched = compare_outputs(output_root, reference_root)
    return {
        "schema_version": "a5-public-reanalysis-v1",
        "status": "pass",
        "run_fingerprint": result["run_fingerprint"],
        "matched_files": matched,
        "tiny_recovery": result["results"]["frozen_interpretation"][
            "tiny_recovery"
        ],
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path("results/raw/remote/e6/factorial_anatomy_v1"),
    )
    parser.add_argument(
        "--reference-root",
        type=Path,
        default=Path("results/e6/factorial_anatomy_v1"),
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/models/smollm2-1.7b-base.yaml")
    )
    parser.add_argument(
        "--dataset-log",
        type=Path,
        default=Path("results/environment/remote/e4_wikitext_dataset_manifest.json"),
    )
    return parser.parse_args(argv)


def _project_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    report = reanalyze(
        raw_root=_project_path(args.raw_root),
        reference_root=_project_path(args.reference_root),
        output_root=_project_path(args.output_root),
        config=_project_path(args.config),
        dataset_log=_project_path(args.dataset_log),
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
