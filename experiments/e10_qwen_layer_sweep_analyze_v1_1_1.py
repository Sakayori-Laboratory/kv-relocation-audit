#!/usr/bin/env python3
"""Apply the E10 v1.1.1 serialization-order analysis amendment."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import e10_qwen_layer_sweep as e10
import e10_qwen_layer_sweep_analyze as frozen
import e5b_qwen_analyze as parent_analysis


AMENDMENT_SCHEMA_VERSION = "e10-analysis-amendment-v1.1.1"
FROZEN_ANALYZER_SHA256 = (
    "5073270052cead2cf931eb9b49c04e6c764d4085da5ab7c98c145ef4e4a8bbe2"
)
AMENDMENT_PATH = Path(__file__).with_name("E10_ANALYSIS_AMENDMENT_V1_1_1.md")


def load_run_order_independent(
    raw_root: Path, variant: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Repeat the frozen loader while treating JSON objects as unordered."""

    raw_root = frozen._resolve(raw_root)  # pylint: disable=protected-access
    manifest_path = raw_root / "manifest.json"
    completion_path = raw_root / "completion.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    contract_args = e10.parse_args(["--variant", variant, "--prepare-only"])
    spec = e10.qwen.MODEL_SPECS[variant]
    e10.resolve_args(contract_args, spec)
    _sample_manifest, reconstructed_plan, expected_payload = e10.execution_contract(
        contract_args, spec
    )
    e10.validate_manifest(manifest, expected_payload)
    if manifest.get("plan") != reconstructed_plan:
        raise RuntimeError(f"{variant} E10 manifest plan changed")
    if (
        completion.get("schema_version") != e10.COMPLETION_SCHEMA_VERSION
        or completion.get("status") != "complete"
        or completion.get("variant") != variant
        or completion.get("run_fingerprint") != manifest.get("run_fingerprint")
        or completion.get("complete_cases") != 90
        or completion.get("paths") != list(e10.PATH_IDS)
        or completion.get("correctness_gates")
        != {
            "all_case_gates_passed": True,
            "all_layers_covered_once": True,
            "parent_rerun_gates_passed": True,
            "memory_ceiling_all_passed": True,
        }
    ):
        raise RuntimeError(f"{variant} E10 completion contract changed")
    plan = manifest.get("plan")
    if not isinstance(plan, list) or len(plan) != 90:
        raise RuntimeError(f"{variant} E10 plan must contain 90 cases")
    if Counter(int(value["content_seed"]) for value in plan) != Counter(
        {11: 30, 23: 30, 47: 30}
    ):
        raise RuntimeError(f"{variant} E10 strata changed")
    evidence_rows = completion.get("case_evidence")
    if not isinstance(evidence_rows, list) or len(evidence_rows) != 90:
        raise RuntimeError(f"{variant} E10 completion evidence is incomplete")
    evidence = {value["case_id"]: value for value in evidence_rows}
    if len(evidence) != 90:
        raise RuntimeError(f"{variant} E10 completion evidence contains duplicates")

    rows: list[dict[str, Any]] = []
    for expected_index, entry in enumerate(plan):
        if int(entry["global_index"]) != expected_index:
            raise RuntimeError(f"{variant} E10 plan order changed")
        item = evidence.get(entry["case_id"])
        if item is None:
            raise RuntimeError(f"{variant} lacks evidence for {entry['case_id']}")
        case_path = frozen._resolve(Path(item["path"]))  # pylint: disable=protected-access
        if parent_analysis.sha256_file(case_path) != item["sha256"]:
            raise RuntimeError(f"{variant} E10 case hash changed")
        case = json.loads(case_path.read_text(encoding="utf-8"))
        e10.validate_case(case, entry, manifest)
        e10._validate_persisted_path_set(case.get("paths"))  # pylint: disable=protected-access
        for path_id in e10.PATH_IDS:
            row = frozen._case_metrics(case, path_id)  # pylint: disable=protected-access
            if path_id in e10.BLOCK_PATHS:
                frozen._validate_block_budget(  # pylint: disable=protected-access
                    path_id, row["oracle_budget"]
                )
                kv_heads = e10.qwen.MODEL_SPECS[variant].kv_heads
                layers = len(row["oracle_budget"]["selected_layer_indices"])
                expected_elements = 2 * layers * kv_heads * 128 * 511
                if row["oracle_budget"]["logical_restored_elements"] != expected_elements:
                    raise RuntimeError(f"{variant} {path_id} cell count changed")
                if row["oracle_budget"]["logical_restored_bytes"] != 2 * expected_elements:
                    raise RuntimeError(f"{variant} {path_id} BF16 bytes changed")
            rows.append(row)
    if len(rows) != 90 * len(e10.PATH_IDS):
        raise RuntimeError(f"{variant} E10 row count changed")
    return rows, manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--qwen1p5b-raw-root",
        type=Path,
        default=frozen.RAW_ROOTS["qwen2p5_1p5b_base"],
    )
    parser.add_argument(
        "--qwen7b-raw-root",
        type=Path,
        default=frozen.RAW_ROOTS["qwen2p5_7b_instruct"],
    )
    parser.add_argument(
        "--qwen1p5b-output",
        type=Path,
        default=Path("results/e10/qwen1p5b_layer_sweep_v1_1_1"),
    )
    parser.add_argument(
        "--qwen7b-output",
        type=Path,
        default=Path("results/e10/qwen7b_layer_sweep_v1_1_1"),
    )
    parser.add_argument(
        "--combined-output",
        type=Path,
        default=Path("results/e10/qwen_layer_sweep_v1_1_1"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    observed_frozen_hash = parent_analysis.sha256_file(Path(frozen.__file__))
    if observed_frozen_hash != FROZEN_ANALYZER_SHA256:
        raise RuntimeError("the frozen E10 analyzer changed")
    frozen.load_run = load_run_order_independent
    combined = frozen.analyze_pair(
        {
            "qwen2p5_1p5b_base": args.qwen1p5b_raw_root,
            "qwen2p5_7b_instruct": args.qwen7b_raw_root,
        },
        {
            "qwen2p5_1p5b_base": args.qwen1p5b_output,
            "qwen2p5_7b_instruct": args.qwen7b_output,
        },
        args.combined_output,
    )
    receipt = {
        "schema_version": AMENDMENT_SCHEMA_VERSION,
        "frozen_analyzer_sha256": observed_frozen_hash,
        "amended_loader_sha256": parent_analysis.sha256_file(Path(__file__)),
        "amendment_sha256": parent_analysis.sha256_file(AMENDMENT_PATH),
        "protocol_sha256": e10.PROTOCOL_SHA256,
        "raw_completion_sha256": {
            variant: parent_analysis.sha256_file(
                frozen._resolve(root) / "completion.json"  # pylint: disable=protected-access
            )
            for variant, root in {
                "qwen2p5_1p5b_base": args.qwen1p5b_raw_root,
                "qwen2p5_7b_instruct": args.qwen7b_raw_root,
            }.items()
        },
        "scientific_analysis_changed": False,
        "serialization_order_only": True,
    }
    parent_analysis.atomic_write_json(
        frozen._resolve(args.combined_output)  # pylint: disable=protected-access
        / "analysis_amendment_receipt.json",
        receipt,
    )
    print(json.dumps(combined["interpretation_labels"], sort_keys=True))


if __name__ == "__main__":
    main()
