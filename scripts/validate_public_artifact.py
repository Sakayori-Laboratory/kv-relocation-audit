#!/usr/bin/env python3
"""Validate the released evidence chains using only the standard library."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Iterable


CLAIM_LEDGER = "results/claims_evidence.csv"
GPU_UUID_RE = re.compile(rb"GPU-[0-9A-Fa-f-]{20,}")
EXPECTED_BASE_RAW_FILES = 589
EXPECTED_PHYSICAL_RAW_FILES = 1_109
AUDIT_PAGES = (
    ("A1", "A1_correctness_changed_prefix"),
    ("A2", "A2_kernel_shape"),
    ("A3", "A3_task_viability"),
    ("A4", "A4_marginal_anatomy"),
    ("A5", "A5_factorial_composition"),
    ("A6", "A6_fixed_query_interaction"),
    ("A7", "A7_reachable_suffix"),
    ("A8", "A8_shifted_depth"),
    ("A9", "A9_continuation_horizon"),
    ("A10", "A10_matched_sdpa"),
    ("A11", "A11_pie_dual_contract"),
    ("A12", "A12_pie_repair_frontier"),
)
A10_PUBLIC_ELIGIBILITY = (
    "results/optimized_backend_robustness/sdpa_eligibility_v1/public_summary.json"
)
A10_PUBLIC_ELIGIBILITY_SHA256 = (
    "7f2ed21ca7f77cbec9b7e4f0a6ddaeed5ba3807c773a425b7e83034f88463a89"
)
A10_SOURCE_ELIGIBILITY_SHA256 = (
    "488a3764be339c8a68e58f06a8a5a7f1e42b9829ab3abc916b54f95e2feceec9"
)
A10_PUBLIC_CASE_ROWS = (
    "results/optimized_backend_robustness/sdpa_formal_v1/public_case_rows.jsonl"
)
A10_PUBLIC_CASE_ROWS_SHA256 = (
    "b3a99537800f19d3eba71fb039c55d28184033aea2ce29233f014b508a9f0b05"
)
A10_PUBLIC_REANALYSIS = (
    "results/optimized_backend_robustness/sdpa_formal_v1/analysis/"
    "public_reanalysis.json"
)
A10_PUBLIC_REANALYSIS_SHA256 = (
    "e5dc9ef685ac78befe910016bd4135757a374aa0512954a0530658f744f91c3d"
)
A11_PUBLIC_PROTOCOL = (
    "experiments/pie_dual_contract/PUBLIC_PROTOCOL_SUMMARY_RELEASE.json"
)
A11_PUBLIC_PROTOCOL_SHA256 = (
    "6c21b8a0402217bdb41fa57dda0b57682e0a45f756cb318bf109b70030058846"
)
A11_PUBLIC_EVIDENCE = "experiments/pie_dual_contract/PUBLIC_EVIDENCE_SUMMARY.json"
A11_PUBLIC_EVIDENCE_SHA256 = (
    "006b742e618f8571185718ed76c152dfa4d5e4f020e94ad313cdae5b2bf86575"
)
A11_FINAL_ANALYSIS = "results/a11/pie_dual_contract_v1_1/analysis/analysis-final.json"
A11_FINAL_ANALYSIS_SHA256 = (
    "b0f1a037527aaa0bc2837abd5ac3812740832554d8b5a63c2dc937a9cc21bc29"
)
A12_PUBLIC_PROTOCOL = "experiments/pie_repair_frontier/PUBLIC_PROTOCOL_SUMMARY.json"
A12_PUBLIC_PROTOCOL_SHA256 = (
    "2bbb45f6decd7cb0b51d7a97c5c17500367f1687755e27a91b7aa83a3c70c85e"
)
A12_MANIFEST = "results/a12/pie_repair_frontier_v1/manifest.json"
A12_MANIFEST_SHA256 = (
    "1aa046d09cfd1b62d4f9cdcf165c6491098993af871de1d5939627f63b924c6b"
)
A12_FINAL_ANALYSIS = "results/a12/pie_repair_frontier_v1/analysis/analysis-final.json"
A12_FINAL_ANALYSIS_SHA256 = (
    "14a29bbe83c32c7fce59afece36ff7fe5037d8f550eb407110aafb35af390348"
)
A12_FRONTIER_ROWS = "results/a12/pie_repair_frontier_v1/analysis/frontier-rows.csv"
A12_FRONTIER_ROWS_SHA256 = (
    "62a814966165990d46734edb31d48abafe277b9c7f07e9a427b1dfef039dd95b"
)
E5_RAW_ROOT = "results/raw/remote/e5/causal_patching_v1"
E6_RAW_ROOT = "results/raw/remote/e6/factorial_anatomy_v1"
E8_RAW_ROOT = "results/raw/remote/e8/reachable_tail_v1"
E11_RAW_ROOT = "results/raw/remote/e11/continuation_horizon_v1_4"
COMPACT_RECEIPT_SUITES = (
    (
        "e7_fixed_query",
        "results/raw/remote/e7/fixed_query_attention_v1",
    ),
    (
        "e10_qwen_1p5b",
        "results/raw/remote/e10/qwen1p5b_layer_sweep_v1_1",
    ),
    (
        "e10_qwen_7b",
        "results/raw/remote/e10/qwen7b_layer_sweep_v1_1",
    ),
)
E5_RUN_FINGERPRINT = (
    "60a1c48d849e9404dafd29296a4c6966bf46989d9b3e8b8788a268b7fe8f249b"
)
E5_CASE_SET_SHA256 = (
    "5b2f2335f653e34795988d3adde8265e30450f3832b5e5b092396fcfa62b4fd0"
)
E8_RUN_FINGERPRINT = (
    "942087debc260ac27d2770a64bca0296657753df74a44444acd140741552a4a9"
)
E8_PROTOCOL_SHA256 = (
    "5fcafb5f22f0b94252e53e1c5664e9f4b10d4be06bba64524ae885a9641c54ed"
)
E7_CANONICAL_MANIFEST_SHA256 = (
    "21ad839487df3e8c1219d6861827c4986f0f3b7362ec09cf9eede9f22e259d2b"
)
RAW_SUITES = (
    (
        "qwen_1p5b",
        "results/raw/remote/e5b/qwen_replication_v1",
        94,
        90,
        "case_evidence",
    ),
    (
        "qwen_7b_instruct",
        "results/raw/remote/e4c_e5c/qwen7b_replication_v1",
        94,
        90,
        "case_evidence",
    ),
    (
        "code_diff",
        "results/raw/remote/e4e/code_diff_replay_v1",
        34,
        30,
        "case_artifacts",
    ),
    (
        "e6_factorial",
        E6_RAW_ROOT,
        94,
        90,
        "case_evidence",
    ),
    (
        "e8_reachable_tail",
        "results/raw/remote/e8/reachable_tail_v1",
        94,
        90,
        "case_evidence",
    ),
    (
        "e11_horizon",
        E11_RAW_ROOT,
        94,
        90,
        "case_evidence",
    ),
)
SUITE_IDENTITIES = {
    "qwen_1p5b": (
        "afd90f2c5b07ca3c113a2a6a9c320ad4aaac2817680d5722c309464cd3b2af89",
        "62cce47ac8e1f23d97f3033771bc4de5bc930818a3ab7883964cd584e11eb7f7",
        "paths",
        12,
    ),
    "qwen_7b_instruct": (
        "4a0d2941a9e0d70fa5cd2c2029cd8bd4ae2c6de493639fb0778d1e4dba65f2b9",
        "62cce47ac8e1f23d97f3033771bc4de5bc930818a3ab7883964cd584e11eb7f7",
        "paths",
        12,
    ),
    "code_diff": (
        "6d226a25cfc6d0ef6ac5140f7d8638bf5c595ddebbad2995f72df0698c034113",
        "097d871b728d1c47148284f68976377452d57ae93604423da4227ca4d167f8f7",
        "continuation",
        64,
    ),
    "e6_factorial": (
        "f4cfbf7a82a3a84ea6da78407c02471d5bd5cebb6d79eccefd53a347041bf9c0",
        "49921ed0c9d9fa3c4160c60db2216dbf222fc6b12210db6eea495e404fe4a8d5",
        "paths",
        13,
    ),
    "e7_fixed_query": (
        "d3e1917155e83fa2b6ada1b568c5801590097b72ee162dc6ab07b7e7866da7f6",
        "5e72a3eac5c5cb6821c20b038ec26e42015cac17bf569d4e7fe4498a32378e37",
        "anchors",
        2,
    ),
    "e8_reachable_tail": (
        E8_RUN_FINGERPRINT,
        E8_PROTOCOL_SHA256,
        "paths",
        5,
    ),
    "e10_qwen_1p5b": (
        "cf66dc45c280be5fdcf1e6881edde3d0cc0236a6f50156e14959db620a1f2c1e",
        "c15a71a49a70ee6a4980c8894765736eeb19c73b15e79a23e45ca5c6eb86b1be",
        "paths",
        8,
    ),
    "e10_qwen_7b": (
        "786dd2097b4102486b6163b0f604a1e0e6a8330124c798e83d4e415e94c8c2a1",
        "c15a71a49a70ee6a4980c8894765736eeb19c73b15e79a23e45ca5c6eb86b1be",
        "paths",
        8,
    ),
    "e11_horizon": (
        "107c2cc5bfcac20bce2bcc8d4e4ffb5322218cd478ae50c085c23dcd80d48415",
        "a793a13a8501ac4de311967f6ca0d69a0fb9b4f27b0a2b813d07a11cd55f80f5",
        "paths",
        3,
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iter_files(root: Path) -> Iterable[Path]:
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(
            part in {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
            for part in path.relative_to(root).parts
        ):
            continue
        if path.suffix in {".pyc", ".pyo"}:
            continue
        yield path


def load_json(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise AssertionError(f"expected JSON object: {path}")
    return payload


def validate_audit_navigation(root: Path) -> dict[str, object]:
    """Require one public index and exactly twelve consecutive audit pages."""

    audit_root = root / "audits"
    index_path = audit_root / "README.md"
    repository_readme = root / "README.md"
    if not index_path.is_file() or not repository_readme.is_file():
        raise AssertionError("public audit index or repository README is missing")

    expected_paths = {
        f"audits/{directory}/README.md" for _audit_id, directory in AUDIT_PAGES
    }
    discovered_paths = {
        path.relative_to(root).as_posix() for path in audit_root.glob("A*/README.md")
    }
    if discovered_paths != expected_paths:
        missing = sorted(expected_paths - discovered_paths)
        unexpected = sorted(discovered_paths - expected_paths)
        raise AssertionError(
            f"public audit pages differ: missing={missing}, unexpected={unexpected}"
        )

    index_text = index_path.read_text(encoding="utf-8")
    readme_text = repository_readme.read_text(encoding="utf-8")
    for audit_id, directory in AUDIT_PAGES:
        index_link = f"[{audit_id}]({directory}/README.md)"
        readme_link = f"[{audit_id}](audits/{directory}/README.md)"
        page_path = audit_root / directory / "README.md"
        page_text = page_path.read_text(encoding="utf-8")
        if index_text.count(index_link) != 1:
            raise AssertionError(f"audit index must link {audit_id} exactly once")
        if readme_text.count(readme_link) != 1:
            raise AssertionError(f"repository README must link {audit_id} exactly once")
        if not page_text.startswith(f"# Audit {audit_id}:"):
            raise AssertionError(f"audit page heading differs: {audit_id}")
        if "## Compatibility paths" not in page_text:
            raise AssertionError(f"audit page lacks compatibility boundary: {audit_id}")

    return {
        "index_files": 1,
        "pages": len(AUDIT_PAGES),
        "ids": [audit_id for audit_id, _directory in AUDIT_PAGES],
    }


def safe_relative_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise AssertionError(f"unsafe relative path: {value}")
    return path


def validate_claim_sources(root: Path) -> int:
    ledger_path = root / CLAIM_LEDGER
    with ledger_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected_ids = [f"C{index:03d}" for index in range(1, 31)]
    if [row["claim_id"] for row in rows] != expected_ids:
        raise AssertionError("claim ledger must contain exactly C001--C030")
    for row in rows:
        paths = row["source_artifacts"].split(";")
        hashes = row["source_sha256s"].split(";")
        if len(paths) != len(hashes):
            raise AssertionError(f"source/hash arity differs for {row['claim_id']}")
        for relative, expected in zip(paths, hashes, strict=True):
            path = root / relative
            if not path.is_file():
                raise AssertionError(f"missing claim source: {relative}")
            if sha256_file(path) != expected:
                raise AssertionError(f"claim-source hash mismatch: {relative}")
    return len(rows)


def validate_a10_public_eligibility(root: Path) -> dict[str, object]:
    """Validate the privacy-safe, hash-bound A10 dispatch summary."""

    path = root / A10_PUBLIC_ELIGIBILITY
    if not path.is_file() or sha256_file(path) != A10_PUBLIC_ELIGIBILITY_SHA256:
        raise AssertionError("A10 public eligibility summary is missing or changed")
    payload = load_json(path)
    if set(payload) != {
        "candidate",
        "decision",
        "dispatch",
        "privacy",
        "runtime",
        "schema_version",
        "source_receipt_sha256",
        "status",
    }:
        raise AssertionError("A10 public eligibility summary schema differs")
    if (
        payload.get("schema_version") != "sdpa-public-eligibility-summary-v1"
        or payload.get("status") != "complete"
        or payload.get("source_receipt_sha256") != A10_SOURCE_ELIGIBILITY_SHA256
    ):
        raise AssertionError("A10 public eligibility identity differs")

    privacy = payload.get("privacy")
    if privacy != {
        "contains_decoded_text": False,
        "contains_host": False,
        "contains_persistent_gpu_uuid": False,
        "contains_token_id_arrays": False,
    }:
        raise AssertionError("A10 public eligibility privacy contract differs")
    serialized = json.dumps(payload, sort_keys=True).encode("utf-8")
    if GPU_UUID_RE.search(serialized) or b'"host"' in serialized or b'"uuid"' in serialized:
        raise AssertionError("A10 public eligibility contains a private machine field")

    candidate = payload.get("candidate")
    if not isinstance(candidate, dict) or (
        candidate.get("attention_implementation") != "sdpa"
        or candidate.get("model_id") != "HuggingFaceTB/SmolLM2-1.7B"
        or candidate.get("batch_size") != 1
        or candidate.get("dtype") != "torch.bfloat16"
        or candidate.get("torch_compile") is not False
        or candidate.get("cuda_graph_capture") is not False
    ):
        raise AssertionError("A10 public eligibility candidate contract differs")
    decision = payload.get("decision")
    required_passes = (
        "endpoint_and_cache_controls_passed",
        "formal_timing_permitted",
        "pf_fused_non_math_dispatch_passed",
        "runtime_and_backend_controls_passed",
        "shape_and_mask_controls_passed",
    )
    if not isinstance(decision, dict) or not all(
        decision.get(key) is True for key in required_passes
    ) or decision.get("backend_fallback_permitted") is not False:
        raise AssertionError("A10 public eligibility decision differs")

    dispatch = payload.get("dispatch")
    if not isinstance(dispatch, dict) or set(dispatch) != {
        "decode_one",
        "pf_replay",
        "tx_boundary",
    }:
        raise AssertionError("A10 public eligibility dispatch schema differs")
    expected_operators = {
        "pf_replay": "aten::_scaled_dot_product_efficient_attention",
        "tx_boundary": "aten::_scaled_dot_product_flash_attention",
        "decode_one": "aten::_scaled_dot_product_flash_attention",
    }
    for label, operator in expected_operators.items():
        record = dispatch.get(label)
        if (
            not isinstance(record, dict)
            or record.get("fused_non_math_operator_pass") is not True
            or record.get("has_math_operator") is not False
            or record.get("fused_operator_keys") != [operator]
        ):
            raise AssertionError(f"A10 public eligibility dispatch differs: {label}")
    pf = dispatch["pf_replay"]
    if (
        pf.get("query_length") != 512
        or pf.get("key_value_length") != 2560
        or pf.get("mask_shape") != [1, 1, 512, 2560]
    ):
        raise AssertionError("A10 PF dispatch shape differs")
    return {
        "status": "pass",
        "source_receipt_sha256": A10_SOURCE_ELIGIBILITY_SHA256,
        "pf_operator": expected_operators["pf_replay"],
    }


def validate_a10_public_reanalysis(root: Path) -> dict[str, object]:
    """Validate A10's public per-case projection and compact reanalysis."""

    rows_path = root / A10_PUBLIC_CASE_ROWS
    analysis_path = root / A10_PUBLIC_REANALYSIS
    if (
        not rows_path.is_file()
        or sha256_file(rows_path) != A10_PUBLIC_CASE_ROWS_SHA256
    ):
        raise AssertionError("A10 public case projection is missing or changed")
    if (
        not analysis_path.is_file()
        or sha256_file(analysis_path) != A10_PUBLIC_REANALYSIS_SHA256
    ):
        raise AssertionError("A10 compact reanalysis is missing or changed")

    rows = [
        json.loads(line)
        for line in rows_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rows) != 90:
        raise AssertionError("A10 public projection must contain exactly 90 rows")
    forbidden = {
        "case_id",
        "completed_at",
        "physical_gpu",
        "physical_gpu_index",
        "physical_gpu_uuid",
        "runtime",
        "sample_id",
        "token_hashes",
    }
    if any(set(row) & forbidden for row in rows):
        raise AssertionError("A10 public projection contains machine provenance")
    serialized = rows_path.read_bytes()
    if GPU_UUID_RE.search(serialized) or b'"cuda_visible_devices"' in serialized:
        raise AssertionError("A10 public projection contains a private device field")

    analysis = load_json(analysis_path)
    retained_check = analysis.get("retained_analysis_check", {})
    if (
        analysis.get("schema_version") != "sdpa-public-reanalysis-v1"
        or analysis.get("status") != "complete"
        or analysis.get("joint_contract_passed") is not False
        or retained_check.get("matches_retained_analysis") is not True
        or retained_check.get("mismatches") != []
    ):
        raise AssertionError("A10 compact reanalysis decision or binding differs")
    return {
        "status": "pass",
        "case_rows": len(rows),
        "matches_retained_analysis": True,
        "joint_contract_passed": False,
    }


def validate_a11_public_evidence(root: Path) -> dict[str, object]:
    """Validate the privacy-safe A11 protocol and receipt-hash bridge."""

    summary_path = root / A11_PUBLIC_PROTOCOL
    evidence_path = root / A11_PUBLIC_EVIDENCE
    analysis_path = root / A11_FINAL_ANALYSIS
    if (
        not summary_path.is_file()
        or sha256_file(summary_path) != A11_PUBLIC_PROTOCOL_SHA256
    ):
        raise AssertionError("A11 public protocol summary is missing or changed")
    if (
        not evidence_path.is_file()
        or sha256_file(evidence_path) != A11_PUBLIC_EVIDENCE_SHA256
    ):
        raise AssertionError("A11 public evidence summary is missing or changed")
    if (
        not analysis_path.is_file()
        or sha256_file(analysis_path) != A11_FINAL_ANALYSIS_SHA256
    ):
        raise AssertionError("A11 final analysis is missing or changed")
    summary = load_json(summary_path)
    public_evidence = load_json(evidence_path)
    analysis = load_json(analysis_path)
    if (
        summary.get("schema_version") != "a11-public-protocol-summary-v2"
        or summary.get("protocol_id") != "a11-pie-dual-contract-v1.1"
        or summary.get("public_evidence_summary") != A11_PUBLIC_EVIDENCE
        or summary.get("privacy")
        != {
            "contains_decoded_text": False,
            "contains_host": False,
            "contains_persistent_gpu_uuid": False,
            "contains_token_id_arrays": False,
        }
    ):
        raise AssertionError("A11 public protocol identity differs")
    selection = public_evidence.get("case_selection")
    schedule = public_evidence.get("schedule_amendment")
    firewall = public_evidence.get("outcome_firewall")
    if (
        public_evidence.get("schema_version")
        != "a11-public-evidence-summary-v1"
        or public_evidence.get("protocol_id") != summary.get("protocol_id")
        or public_evidence.get("run_fingerprint")
        != "ecc87d665aa85472186a8cd350a4a43cc2422dff14e17ce9d07a6603ed661247"
        or selection
        != {
            "control_cases": 12,
            "excluded_dataset_indices": 193,
            "excluded_dataset_indices_sha256": (
                "08134840c4e7ab1707cf58428713ca026d513542af6344b408162bbf670ff2a9"
            ),
            "formal_cases": 180,
            "warmup_cases": 1,
        }
        or not isinstance(schedule, dict)
        or schedule.get("formal_forward_before_freeze") is not False
        or schedule.get("pf_quality_is_schedule_matched") is not True
        or schedule.get("one_chunk_pf_retained_for_timing") is not True
        or not isinstance(firewall, dict)
        or firewall.get("v1_0_formal_cases") != 0
        or firewall.get("formal_model_forward_before_v1_1_manifest") is not False
    ):
        raise AssertionError("A11 public selection or schedule bridge differs")
    if (
        analysis.get("schema_version") != "a11-pie-dual-contract-analysis-v2"
        or analysis.get("protocol_id") != summary.get("protocol_id")
        or analysis.get("formal_cases") != 180
        or analysis.get("final", {}).get("positive_operating_point_present")
        is not False
    ):
        raise AssertionError("A11 final analysis identity differs")
    evidence = public_evidence.get("evidence_chain", {})
    if evidence != {
        "control_receipt_sha256": analysis.get("stage2_evidence", {}).get(
            "control_receipt_sha256"
        ),
        "stage2_completion_receipt_sha256": analysis.get("stage2_evidence", {}).get(
            "completion_receipt_sha256"
        ),
        "suffix30_completion_receipt_sha256": analysis.get(
            "suffix30_evidence", {}
        ).get("completion_receipt_sha256"),
    }:
        raise AssertionError("A11 receipt-hash bridge differs")
    if (
        analysis.get("stage2", {}).get("released_contract", {}).get("pass")
        is not True
        or any(
            analysis.get("final", {}).get("paths", {}).get(path, {}).get("joint_pass")
            is not False
            for path in ("pie_b1", "pie_released", "suffix30")
        )
    ):
        raise AssertionError("A11 contract decision differs")
    return {
        "status": "pass",
        "formal_cases": 180,
        "released_contract_pass": True,
        "positive_operating_point_present": False,
    }


def validate_a12_public_evidence(root: Path) -> dict[str, object]:
    """Validate the privacy-safe A12 manifest, analysis, and frontier table."""

    paths = (
        (A12_PUBLIC_PROTOCOL, A12_PUBLIC_PROTOCOL_SHA256),
        (A12_MANIFEST, A12_MANIFEST_SHA256),
        (A12_FINAL_ANALYSIS, A12_FINAL_ANALYSIS_SHA256),
        (A12_FRONTIER_ROWS, A12_FRONTIER_ROWS_SHA256),
    )
    for relative, expected in paths:
        path = root / relative
        if not path.is_file() or sha256_file(path) != expected:
            raise AssertionError(f"A12 public evidence is missing or changed: {relative}")

    summary = load_json(root / A12_PUBLIC_PROTOCOL)
    manifest = load_json(root / A12_MANIFEST)
    analysis = load_json(root / A12_FINAL_ANALYSIS)
    selection = manifest.get("selection")
    firewall = manifest.get("outcome_firewall")
    a11_selection = load_json(root / A11_PUBLIC_EVIDENCE).get("case_selection", {})
    if (
        summary.get("schema_version") != "a12-public-protocol-summary-v1"
        or summary.get("protocol_id") != "a12-pie-repair-frontier-v1.0"
        or summary.get("privacy")
        != {
            "contains_decoded_text": False,
            "contains_host": False,
            "contains_persistent_gpu_uuid": False,
            "contains_token_id_arrays": False,
        }
        or summary.get("frozen_manifest", {}).get("sha256")
        != A12_MANIFEST_SHA256
        or summary.get("final_analysis", {}).get("sha256")
        != A12_FINAL_ANALYSIS_SHA256
        or summary.get("frontier_rows", {}).get("sha256")
        != A12_FRONTIER_ROWS_SHA256
    ):
        raise AssertionError("A12 public protocol identity differs")
    if (
        manifest.get("schema_version") != "a12-pie-repair-frontier-manifest-v1"
        or manifest.get("protocol_id") != "a12-pie-repair-frontier-v1.0"
        or not isinstance(selection, dict)
        or len(selection.get("formal_cases", [])) != 180
        or selection.get("excluded_a11_cases") != 193
        or selection.get("excluded_a11_dataset_indices_sha256")
        != a11_selection.get("excluded_dataset_indices_sha256")
        or not isinstance(firewall, dict)
        or firewall.get("formal_model_forward_before_manifest") is not False
        or firewall.get("a11_case_payloads_loaded") is not False
    ):
        raise AssertionError("A12 manifest identity or outcome firewall differs")
    frontier = analysis.get("frontier")
    if (
        analysis.get("schema_version") != "a12-pie-repair-frontier-analysis-v1"
        or analysis.get("protocol_id") != manifest.get("protocol_id")
        or analysis.get("run_fingerprint") != manifest.get("run_fingerprint")
        or analysis.get("manifest_sha256") != A12_MANIFEST_SHA256
        or analysis.get("formal_cases") != 180
        or not isinstance(frontier, dict)
        or frontier.get("tested_joint_operating_point_present") is not False
    ):
        raise AssertionError("A12 final analysis identity or decision differs")
    paths_payload = frontier.get("paths")
    expected_paths = {"suffix10", "suffix30", "suffix50", "suffix70", "suffix90"}
    if not isinstance(paths_payload, dict) or set(paths_payload) != expected_paths:
        raise AssertionError("A12 frontier path family differs")
    for name, record in paths_payload.items():
        if not isinstance(record, dict) or record.get("joint_pass") is not False:
            raise AssertionError(f"A12 joint decision differs: {name}")
    if any(paths_payload[name].get("speed_pass") is not True for name in expected_paths - {"suffix90"}):
        raise AssertionError("A12 10%--70% speed decisions differ")
    suffix90 = paths_payload["suffix90"]
    h64 = suffix90.get("by_horizon", {}).get("64", {})
    if (
        suffix90.get("speed_pass") is not False
        or suffix90.get("quality_pass") is not False
        or h64.get("greedy_em", {}).get("mean") != 0.65
    ):
        raise AssertionError("A12 suffix90 boundary differs")
    return {
        "status": "pass",
        "formal_cases": 180,
        "held_out_from_a11": True,
        "joint_operating_point_present": False,
    }


def validate_base_raw_index(root: Path) -> int:
    index_path = root / "results/raw/INDEX.csv"
    with index_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != [
            "source_id",
            "path",
            "sha256",
            "bytes",
            "classification",
            "role",
        ]:
            raise AssertionError("base raw index schema differs")
        rows = list(reader)
    if len(rows) != EXPECTED_BASE_RAW_FILES:
        raise AssertionError(
            f"base raw index has {len(rows)} rows, expected {EXPECTED_BASE_RAW_FILES}"
        )
    paths = [row["path"] for row in rows]
    source_ids = [row["source_id"] for row in rows]
    if len(paths) != len(set(paths)) or len(source_ids) != len(set(source_ids)):
        raise AssertionError("base raw index contains duplicate identities")
    if paths != sorted(paths):
        raise AssertionError("base raw index paths must be sorted")
    if Counter(row["classification"] for row in rows) != Counter(
        {"canonical": 585, "supporting": 4}
    ):
        raise AssertionError("base raw classification counts differ")
    for row in rows:
        relative = safe_relative_path(row["path"])
        path = root / relative
        if not path.is_file():
            raise AssertionError(f"indexed base raw source missing: {row['path']}")
        if path.stat().st_size != int(row["bytes"]):
            raise AssertionError(f"indexed base raw size mismatch: {row['path']}")
        if sha256_file(path) != row["sha256"]:
            raise AssertionError(f"indexed base raw SHA-256 mismatch: {row['path']}")
    return len(rows)


def validate_case_chain(
    root: Path,
    *,
    label: str,
    suite_relative: str,
    expected_files: int,
    expected_cases: int,
    completion_key: str,
) -> dict[str, int]:
    suite = root / suite_relative
    observed_files = list(iter_files(suite))
    if len(observed_files) != expected_files:
        raise AssertionError(
            f"{label} has {len(observed_files)} files, expected {expected_files}"
        )
    completion = load_json(suite / "completion.json")
    manifest = load_json(suite / "manifest.json")
    expected_run, expected_protocol, payload_key, payload_size = SUITE_IDENTITIES[
        label
    ]
    plan = manifest.get("plan")
    if not isinstance(plan, list) or len(plan) != expected_cases:
        raise AssertionError(f"{label} manifest plan differs")
    plan_ids: list[str] = []
    for expected_index, item in enumerate(plan):
        if not isinstance(item, dict) or item.get("global_index") != expected_index:
            raise AssertionError(f"{label} manifest global-index order differs")
        case_id = str(item.get("case_id", ""))
        if not case_id or case_id in plan_ids:
            raise AssertionError(f"{label} manifest case identities differ")
        plan_ids.append(case_id)
    if manifest.get("run_fingerprint") != expected_run:
        raise AssertionError(f"{label} manifest run fingerprint differs")
    manifest_protocol = manifest.get("protocol_sha256")
    if manifest_protocol is not None and manifest_protocol != expected_protocol:
        raise AssertionError(f"{label} manifest protocol differs")
    if completion.get("status") != "complete":
        raise AssertionError(f"{label} completion status differs")
    if completion.get("run_fingerprint") != expected_run:
        raise AssertionError(f"{label} completion run fingerprint differs")
    evidence = completion.get(completion_key)
    if not isinstance(evidence, list) or len(evidence) != expected_cases:
        raise AssertionError(f"{label} completion case evidence differs")
    by_id: dict[str, dict[str, str]] = {}
    evidence_paths: set[str] = set()
    for raw_record in evidence:
        if not isinstance(raw_record, dict):
            raise AssertionError(f"{label} completion case record is not an object")
        case_id = str(raw_record.get("case_id", ""))
        relative = str(raw_record.get("path", ""))
        expected_sha = str(raw_record.get("sha256", ""))
        if not case_id or case_id in by_id or not expected_sha:
            raise AssertionError(f"{label} completion case identity differs")
        path = root / safe_relative_path(relative)
        if suite not in path.parents or not path.is_file():
            raise AssertionError(f"{label} case path is missing or out of suite: {relative}")
        if sha256_file(path) != expected_sha:
            raise AssertionError(f"{label} completion case SHA-256 differs: {relative}")
        by_id[case_id] = {
            "path": relative,
            "sha256": expected_sha,
        }
        evidence_paths.add(relative)
    if list(by_id) != plan_ids:
        raise AssertionError(f"{label} completion order differs from manifest plan")
    physical_cases = {
        path.relative_to(root).as_posix()
        for path in suite.glob("shard_*_of_*/cases/*.json")
    }
    if physical_cases != evidence_paths:
        raise AssertionError(f"{label} physical case set differs from completion")
    for plan_item in plan:
        assert isinstance(plan_item, dict)
        case_id = str(plan_item["case_id"])
        case = load_json(root / by_id[case_id]["path"])
        expected_index = int(plan_item["global_index"])
        checks = {
            "case_id": case.get("case_id") == case_id,
            "global_index": case.get("global_index") == expected_index,
            "run_fingerprint": case.get("run_fingerprint") == expected_run,
            "protocol_sha256": case.get("protocol_sha256") == expected_protocol,
            "shard": case.get("shard")
            == {"count": 2, "index": expected_index % 2},
            "status": case.get("status") == "complete",
            "no_decoded_text": case.get("contains_decoded_text") is False,
            "no_token_ids": case.get("contains_token_id_arrays") is False,
        }
        if label == "code_diff":
            continuation = case.get(payload_key)
            checks["no_source_text"] = case.get("contains_source_code_text") is False
            checks["horizon"] = (
                isinstance(continuation, dict)
                and continuation.get("horizon") == payload_size
            )
        else:
            payload = case.get(payload_key)
            checks["payload_size"] = (
                isinstance(payload, dict) and len(payload) == payload_size
            )
            if label == "e8_reachable_tail":
                endpoint = case.get("endpoint_gates")
                checks["endpoint_gates"] = endpoint == {
                    "k1_exact_frozen_e4_tx_b1": True,
                    "k512_logits_and_cache_exact_pf": True,
                }
                checks["immutable_inputs"] = (
                    case.get("immutable_prefix_source_state_unchanged") is True
                )
                checks["reachable_suffix"] = (
                    case.get("reachable_tail_recomputation") is True
                )
            elif label == "e11_horizon":
                checks["horizons"] = case.get("horizons") == [1, 4, 16, 64, 256]
        if not all(checks.values()):
            failed = sorted(key for key, passed in checks.items() if not passed)
            raise AssertionError(f"{label} case contract differs: {case_id}: {failed}")

    shard_records: dict[str, str] = {}
    shard_paths = sorted((suite / "shards").glob("shard-*-of-*.json"))
    if len(shard_paths) != 2:
        raise AssertionError(f"{label} must contain exactly two shard receipts")
    for shard_path in shard_paths:
        shard = load_json(shard_path)
        failures = shard.get("failures")
        if shard.get("status") != "complete" or (
            failures != [] and not (label.startswith("e10_") and failures is None)
        ):
            raise AssertionError(f"{label} shard is incomplete: {shard_path.name}")
        completed = shard.get("completed_cases")
        if not isinstance(completed, list):
            raise AssertionError(f"{label} shard case evidence differs")
        shard_index = int(shard.get("shard_index", -1))
        expected_ids = [
            case_id
            for index, case_id in enumerate(plan_ids)
            if index % 2 == shard_index
        ]
        if shard.get("planned_case_ids") != expected_ids:
            raise AssertionError(f"{label} shard plan differs: {shard_path.name}")
        if [record.get("case_id") for record in completed] != expected_ids:
            raise AssertionError(f"{label} shard completion order differs")
        if shard.get("resume_skipped_cases") != []:
            raise AssertionError(f"{label} shard unexpectedly resumed cases")
        for record in completed:
            if not isinstance(record, dict):
                raise AssertionError(f"{label} shard case record is not an object")
            case_id = str(record.get("case_id", ""))
            digest = str(record.get("sha256", ""))
            if case_id in shard_records or case_id not in by_id:
                raise AssertionError(f"{label} shard case identity differs: {case_id}")
            if digest != by_id[case_id]["sha256"]:
                raise AssertionError(f"{label} shard/completion SHA differs: {case_id}")
            shard_records[case_id] = digest
    if set(shard_records) != set(by_id):
        raise AssertionError(f"{label} shard/completion case sets differ")
    return {"files": len(observed_files), "cases": len(by_id)}


def validate_append_only_raw_suites(root: Path) -> dict[str, dict[str, int]]:
    results: dict[str, dict[str, int]] = {}
    for label, suite, files, cases, completion_key in RAW_SUITES:
        results[label] = validate_case_chain(
            root,
            label=label,
            suite_relative=suite,
            expected_files=files,
            expected_cases=cases,
            completion_key=completion_key,
        )
    for label, suite in COMPACT_RECEIPT_SUITES:
        results[label] = validate_compact_case_hash_chain(
            root,
            label=label,
            suite_relative=suite,
        )
    return results


def validate_compact_case_hash_chain(
    root: Path,
    *,
    label: str,
    suite_relative: str,
) -> dict[str, int]:
    """Validate a 90-case receipt chain without shipping case payloads."""

    suite = root / suite_relative
    physical = list(iter_files(suite))
    if len(physical) != 4:
        raise AssertionError(
            f"compact {label} support has {len(physical)} files, expected 4"
        )
    if list(suite.glob("shard_*_of_*/cases/*.json")):
        raise AssertionError(
            f"compact artifact unexpectedly contains {label} case payloads"
        )

    expected_run, expected_protocol, _, _ = SUITE_IDENTITIES[label]
    manifest = load_json(suite / "manifest.json")
    completion = load_json(suite / "completion.json")
    if label == "e7_fixed_query":
        manifest_evidence = completion.get("manifest_evidence")
        if (
            manifest.get("reviewer_sanitized") is not True
            or manifest.get("canonical_source_sha256")
            != E7_CANONICAL_MANIFEST_SHA256
            or any(
                "repository" in str(key).lower()
                and "commit" in str(key).lower()
                for key in manifest
            )
            or "provenance_sha256" in manifest
            or not isinstance(manifest_evidence, dict)
            or manifest_evidence.get("sha256") != sha256_file(suite / "manifest.json")
            or manifest_evidence.get("canonical_source_sha256")
            != E7_CANONICAL_MANIFEST_SHA256
        ):
            raise AssertionError("E7 public manifest sanitization differs")
    plan = manifest.get("plan")
    if (
        manifest.get("run_fingerprint") != expected_run
        or manifest.get("protocol_sha256") != expected_protocol
        or manifest.get("num_shards") != 2
        or not isinstance(plan, list)
        or len(plan) != 90
    ):
        raise AssertionError(f"{label} prepared manifest contract differs")

    plan_ids: list[str] = []
    plan_indices: dict[str, int] = {}
    for expected_index, item in enumerate(plan):
        if not isinstance(item, dict) or item.get("global_index") != expected_index:
            raise AssertionError(f"{label} manifest global-index order differs")
        case_id = str(item.get("case_id", ""))
        if not case_id or case_id in plan_indices:
            raise AssertionError(f"{label} manifest case identities differ")
        plan_ids.append(case_id)
        plan_indices[case_id] = expected_index

    evidence = completion.get("case_evidence")
    if (
        completion.get("status") != "complete"
        or completion.get("complete_cases") != 90
        or completion.get("run_fingerprint") != expected_run
        or not isinstance(evidence, list)
        or len(evidence) != 90
    ):
        raise AssertionError(f"{label} completion contract differs")

    completion_hashes: dict[str, str] = {}
    evidence_paths: set[str] = set()
    for expected_index, record in enumerate(evidence):
        if not isinstance(record, dict) or set(record) != {
            "case_id",
            "path",
            "sha256",
        }:
            raise AssertionError(f"{label} completion record schema differs")
        case_id = str(record["case_id"])
        relative = str(record["path"])
        digest = str(record["sha256"])
        if case_id != plan_ids[expected_index] or not re.fullmatch(
            r"[0-9a-f]{64}", digest
        ):
            raise AssertionError(f"{label} completion identity or SHA differs")
        shard_index = expected_index % 2
        expected_path = (
            f"{suite_relative}/shard_{shard_index:03d}_of_002/cases/"
            f"{case_id}.json"
        )
        if relative != expected_path or relative in evidence_paths:
            raise AssertionError(f"{label} completion case path differs: {relative}")
        safe_relative_path(relative)
        evidence_paths.add(relative)
        completion_hashes[case_id] = digest

    shard_records: dict[str, str] = {}
    observed_shard_indices: set[int] = set()
    shard_paths = sorted((suite / "shards").glob("shard-*-of-*.json"))
    if len(shard_paths) != 2:
        raise AssertionError(f"{label} must retain exactly two shard receipts")
    for shard_path in shard_paths:
        shard = load_json(shard_path)
        shard_index = int(shard.get("shard_index", -1))
        if (
            shard.get("status") != "complete"
            or shard.get("run_fingerprint") != expected_run
            or shard.get("num_shards") != 2
            or shard_index not in {0, 1}
            or shard_index in observed_shard_indices
        ):
            raise AssertionError(f"{label} shard identity differs: {shard_path.name}")
        observed_shard_indices.add(shard_index)
        expected_ids = [
            case_id
            for case_id in plan_ids
            if plan_indices[case_id] % 2 == shard_index
        ]
        if shard.get("planned_case_ids") != expected_ids:
            raise AssertionError(f"{label} shard plan differs: {shard_path.name}")
        if shard.get("resume_skipped_cases") != []:
            raise AssertionError(f"{label} shard unexpectedly resumed cases")
        completed = shard.get("completed_cases")
        if not isinstance(completed, list) or [
            record.get("case_id") if isinstance(record, dict) else None
            for record in completed
        ] != expected_ids:
            raise AssertionError(f"{label} shard completion order differs")
        for record in completed:
            assert isinstance(record, dict)
            if set(record) != {"case_id", "sha256"}:
                raise AssertionError(f"{label} shard record schema differs")
            case_id = str(record["case_id"])
            digest = str(record["sha256"])
            if case_id in shard_records:
                raise AssertionError(f"{label} shard coverage overlaps: {case_id}")
            if completion_hashes.get(case_id) != digest:
                raise AssertionError(
                    f"{label} shard/completion SHA differs: {case_id}"
                )
            shard_records[case_id] = digest

    if observed_shard_indices != {0, 1} or set(shard_records) != set(plan_ids):
        raise AssertionError(f"{label} shard receipts do not cover the 90-case plan")
    return {
        "files": len(physical),
        "cases": len(plan_ids),
        "indexed_case_payloads": len(completion_hashes),
    }


def validate_e5_hash_chain(root: Path) -> int:
    suite = root / E5_RAW_ROOT
    physical = list(iter_files(suite))
    if len(physical) != 4:
        raise AssertionError(f"compact E5 support has {len(physical)} files, expected 4")
    if list(suite.glob("shard_*_of_*/cases/*.json")):
        raise AssertionError("compact artifact unexpectedly contains E5 case payloads")
    completion = load_json(suite / "completion.json")
    manifest = load_json(suite / "manifest.json")
    plan = manifest.get("plan")
    if (
        manifest.get("run_fingerprint") != E5_RUN_FINGERPRINT
        or not isinstance(plan, list)
        or len(plan) != 90
    ):
        raise AssertionError("E5 prepared manifest contract differs")
    plan_ids: list[str] = []
    for expected_index, item in enumerate(plan):
        if not isinstance(item, dict) or item.get("global_index") != expected_index:
            raise AssertionError("E5 manifest global-index order differs")
        case_id = str(item.get("case_id", ""))
        if not case_id or case_id in plan_ids:
            raise AssertionError("E5 manifest case identities differ")
        plan_ids.append(case_id)
    evidence = completion.get("case_evidence")
    if (
        completion.get("status") != "complete"
        or completion.get("complete_cases") != 90
        or completion.get("run_fingerprint") != E5_RUN_FINGERPRINT
        or not isinstance(evidence, list)
        or len(evidence) != 90
    ):
        raise AssertionError("E5 completion contract differs")
    by_id: dict[str, str] = {}
    paths: set[str] = set()
    records_by_index: list[dict[str, str]] = []
    for global_index, record in enumerate(evidence):
        if not isinstance(record, dict):
            raise AssertionError("E5 completion case record is not an object")
        if set(record) != {"case_id", "path", "sha256"}:
            raise AssertionError("E5 completion case record schema differs")
        case_id = str(record.get("case_id", ""))
        relative = str(record.get("path", ""))
        digest = str(record.get("sha256", ""))
        safe_relative_path(relative)
        if not case_id or case_id in by_id or not digest or relative in paths:
            raise AssertionError("E5 completion case identity differs")
        expected_path = (
            f"{E5_RAW_ROOT}/shard_{global_index % 2:03d}_of_002/"
            f"cases/{case_id}.json"
        )
        if case_id != plan_ids[global_index] or relative != expected_path:
            raise AssertionError("E5 completion order/path differs from manifest")
        by_id[case_id] = digest
        paths.add(relative)
        records_by_index.append(
            {"case_id": case_id, "path": relative, "sha256": digest}
        )
    shard_records: dict[str, str] = {}
    for shard_path in sorted((suite / "shards").glob("shard-*-of-*.json")):
        shard = load_json(shard_path)
        if shard.get("status") != "complete" or shard.get("failures") != []:
            raise AssertionError(f"E5 shard is incomplete: {shard_path.name}")
        completed = shard.get("completed_cases")
        if not isinstance(completed, list):
            raise AssertionError("E5 shard case evidence differs")
        for record in completed:
            if not isinstance(record, dict):
                raise AssertionError("E5 shard case record is not an object")
            case_id = str(record.get("case_id", ""))
            digest = str(record.get("sha256", ""))
            if case_id in shard_records or by_id.get(case_id) != digest:
                raise AssertionError(f"E5 shard/completion SHA differs: {case_id}")
            shard_records[case_id] = digest
    if set(shard_records) != set(by_id):
        raise AssertionError("E5 shard/completion case sets differ")
    pairs = sorted((record["path"], record["sha256"]) for record in records_by_index)
    case_set_payload = json.dumps(
        pairs, ensure_ascii=True, separators=(",", ":")
    ).encode("utf-8")
    if hashlib.sha256(case_set_payload).hexdigest() != E5_CASE_SET_SHA256:
        raise AssertionError("E5 indexed case-set digest differs")

    for suite_relative in (
        E6_RAW_ROOT,
        "results/raw/remote/e7/fixed_query_attention_v1",
    ):
        child_suite = root / suite_relative
        child_manifest = load_json(child_suite / "manifest.json")
        child_plan = child_manifest.get("plan")
        if not isinstance(child_plan, list) or len(child_plan) != 90:
            raise AssertionError(f"E5 child plan differs: {suite_relative}")
        child_cases: dict[int, dict[str, object]] = {}
        for child_path in child_suite.glob("shard_*_of_*/cases/*.json"):
            child = load_json(child_path)
            child_cases[int(child.get("global_index", -1))] = child
        compact_child = suite_relative == "results/raw/remote/e7/fixed_query_attention_v1"
        expected_child_indices = set() if compact_child else set(range(90))
        if set(child_cases) != expected_child_indices:
            raise AssertionError(f"E5 child case indices differ: {suite_relative}")
        for index, record in enumerate(records_by_index):
            if child_plan[index].get("e5_case") != record:
                raise AssertionError(f"E5 child manifest link differs: {suite_relative}")
            if not compact_child and child_cases[index].get("e5_case") != record:
                raise AssertionError(f"E5 child case link differs: {suite_relative}")
    return len(by_id)


def bool_vector(case: dict[str, object], path_id: str) -> list[bool]:
    try:
        paths = case["paths"]
        assert isinstance(paths, dict)
        path = paths[path_id]
        assert isinstance(path, dict)
        continuation = path["continuation"]
        assert isinstance(continuation, dict)
        candidate = continuation["candidate"]
        assert isinstance(candidate, dict)
        values = candidate["corpus_top1_correct"]
    except (AssertionError, KeyError, TypeError) as exc:
        raise AssertionError(f"missing E6 correctness vector: {path_id}") from exc
    if (
        not isinstance(values, list)
        or len(values) != 64
        or any(type(value) is not bool for value in values)
    ):
        raise AssertionError(f"invalid E6 correctness vector: {path_id}")
    return values


def validate_c021_anchor_reproduction(root: Path) -> dict[str, float]:
    mappings = {
        "tx_raw": "tx_raw",
        "tokens_all__layers_all__component_both": "pf_split_gold",
        "tokens_tail05__layers_all__component_both": "token_tail_q05",
    }
    vectors = {path_id: [] for path_id in mappings}
    indices: set[int] = set()
    paths = sorted((root / E6_RAW_ROOT).glob("shard_*_of_*/cases/*.json"))
    if len(paths) != 90:
        raise AssertionError("C021 reproduction requires exactly 90 E6 cases")
    for path in paths:
        case = load_json(path)
        index = int(case.get("global_index", -1))
        if index in indices:
            raise AssertionError("duplicate E6 global index")
        indices.add(index)
        anchors = case.get("e5_anchor_reproduction")
        if not isinstance(anchors, dict):
            raise AssertionError("missing E6 exact E5 anchors")
        for path_id, e5_path in mappings.items():
            anchor = anchors.get(path_id)
            if not isinstance(anchor, dict) or anchor.get("e5_path") != e5_path:
                raise AssertionError(f"E6/E5 anchor mapping differs: {path_id}")
            exact_flags = [
                value
                for key, value in anchor.items()
                if key.endswith("_exact") or key.endswith("_exact_or_both_null")
            ]
            if not exact_flags or not all(value is True for value in exact_flags):
                raise AssertionError(f"E6/E5 anchor is not exact: {path_id}")
            if anchor.get("e5_result_canonical_sha256") != anchor.get(
                "e6_result_canonical_sha256"
            ):
                raise AssertionError(f"E6/E5 canonical SHA differs: {path_id}")
            vectors[path_id].append(bool_vector(case, path_id))
    if indices != set(range(90)):
        raise AssertionError("E6 global indices must be exactly 0..89")

    def count(path_id: str, start: int, stop: int) -> tuple[int, int]:
        values = [
            value
            for vector in vectors[path_id]
            for value in vector[start:stop]
        ]
        return sum(values), len(values)

    early_counts = {path_id: count(path_id, 0, 4) for path_id in mappings}
    late_counts = {path_id: count(path_id, 16, 64) for path_id in mappings}
    if early_counts != {
        "tx_raw": (214, 360),
        "tokens_all__layers_all__component_both": (360, 360),
        "tokens_tail05__layers_all__component_both": (353, 360),
    }:
        raise AssertionError("C021 early exact counts differ")
    if late_counts != {
        "tx_raw": (3212, 4320),
        "tokens_all__layers_all__component_both": (4316, 4320),
        "tokens_tail05__layers_all__component_both": (3880, 4320),
    }:
        raise AssertionError("C021 late exact counts differ")

    early_fraction = Fraction(353 - 214, 360 - 214)
    late_fraction = Fraction(3880 - 3212, 4316 - 3212)
    if early_fraction != Fraction(139, 146) or late_fraction != Fraction(167, 276):
        raise AssertionError("C021 exact recovery fractions differ")
    early = float(early_fraction)
    late = float(late_fraction)
    analysis = load_json(root / "results/secondary/e5_horizon_v1/analysis.json")
    answer = analysis.get("answer")
    if not isinstance(answer, dict):
        raise AssertionError("C021 horizon answer is missing")
    expected_early = float(answer["tail_q05_early_1_4_recovery_pct"]) / 100.0
    expected_late = float(answer["tail_q05_late_17_64_recovery_pct"]) / 100.0
    if abs(early - expected_early) > 1e-12 or abs(late - expected_late) > 1e-12:
        raise AssertionError("C021 headline differs from exact E6 reproduction anchors")
    return {"early_recovery_pct": 100.0 * early, "late_recovery_pct": 100.0 * late}


def validate_c022_e8_decision(root: Path) -> dict[str, object]:
    """Validate the complete E8 chain and the frozen joint-gate decision."""

    suite = root / E8_RAW_ROOT
    manifest_path = suite / "manifest.json"
    completion_path = suite / "completion.json"
    analysis_path = root / "results/e8/reachable_tail_v1/analysis.json"
    rows_path = root / "results/e8/reachable_tail_v1/path_rows.csv"
    manifest = load_json(manifest_path)
    completion = load_json(completion_path)
    analysis = load_json(analysis_path)
    if (
        manifest.get("status") != "prepared_before_any_e8_model_forward"
        or manifest.get("no_e8_model_outcomes_before_prepare") is not True
        or manifest.get("run_fingerprint") != E8_RUN_FINGERPRINT
        or manifest.get("protocol_sha256") != E8_PROTOCOL_SHA256
        or [path.get("k") for path in manifest.get("paths", [])]
        != [1, 27, 78, 155, 512]
    ):
        raise AssertionError("E8 frozen manifest contract differs")
    if (
        completion.get("status") != "complete"
        or completion.get("complete_cases") != 90
        or completion.get("greedy_cases") != 30
        or completion.get("run_fingerprint") != E8_RUN_FINGERPRINT
        or completion.get("all_k1_exact_frozen_e4_tx_b1") is not True
        or completion.get("all_k512_logits_and_cache_exact_pf") is not True
    ):
        raise AssertionError("E8 completion or endpoint gates differ")
    sources = analysis.get("sources", {})
    if (
        analysis.get("schema_version") != "e8-reachable-tail-analysis-v1"
        or analysis.get("status") != "complete"
        or analysis.get("run_fingerprint") != E8_RUN_FINGERPRINT
        or analysis.get("protocol_sha256") != E8_PROTOCOL_SHA256
        or sources.get("manifest", {}).get("sha256") != sha256_file(manifest_path)
        or sources.get("completion", {}).get("sha256")
        != sha256_file(completion_path)
    ):
        raise AssertionError("E8 analysis provenance differs")
    decision = analysis.get("results", {}).get("decision", {})
    statistics = analysis.get("results", {}).get("path_statistics", [])
    by_k = {int(row.get("k", -1)): row for row in statistics}
    expected_gates = {
        1: (False, True, False),
        27: (False, True, False),
        78: (False, True, False),
        155: (False, False, False),
        512: (False, False, False),
    }
    if (
        decision.get("verdict") != "NO-GO"
        or decision.get("reachable_quality_speed_interval_present") is not False
        or decision.get("surviving_non_pf_paths") != []
        or set(by_k) != set(expected_gates)
    ):
        raise AssertionError("E8 frozen decision differs")
    for k_value, expected in expected_gates.items():
        row = by_k[k_value]
        observed = (
            row.get("quality_gate_pass"),
            row.get("speed_gate_pass"),
            row.get("joint_gate_pass"),
        )
        if observed != expected:
            raise AssertionError(f"E8 gate tuple differs at k={k_value}")

    with rows_path.open(encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    if [int(row["k"]) for row in csv_rows] != [1, 27, 78, 155, 512]:
        raise AssertionError("E8 path table order differs")
    for csv_row, json_row in zip(csv_rows, statistics, strict=True):
        if csv_row["path_id"] != json_row["path_id"]:
            raise AssertionError("E8 path table identity differs")
        for key in (
            "pf_relative_accuracy_loss_pp",
            "greedy_pf_relative_em64",
            "loss_simultaneous_ci95_low",
            "loss_simultaneous_ci95_high",
        ):
            if abs(float(csv_row[key]) - float(json_row[key])) > 1e-12:
                raise AssertionError(f"E8 path table value differs: {key}")
    if (
        abs(float(by_k[155]["pf_relative_accuracy_loss_pp"]) - 3.6631944444444446)
        > 1e-12
        or abs(float(by_k[155]["greedy_pf_relative_em64"]) - 11 / 30) > 1e-12
    ):
        raise AssertionError("E8 k=155 headline differs")

    for shard_path in sorted((suite / "shards").glob("shard-*-of-*.json")):
        shard = load_json(shard_path)
        runtime = shard.get("runtime", {})
        guard = runtime.get("guard_preflight", {})
        if runtime.get("host") != "<HOST>" or "<GPU-UUID>" not in str(
            guard.get("content", "")
        ):
            raise AssertionError(f"E8 public shard is not sanitized: {shard_path.name}")
    return {
        "verdict": "NO-GO",
        "cases": 90,
        "greedy_cases": 30,
        "joint_gate_paths": 0,
        "k155_loss_pp": float(by_k[155]["pf_relative_accuracy_loss_pp"]),
        "k155_pf_relative_em64": float(by_k[155]["greedy_pf_relative_em64"]),
    }


def validate_c024_c025_e11(root: Path) -> dict[str, object]:
    """Validate the E11 horizon characterization and analytical ceiling."""

    suite = root / E11_RAW_ROOT
    manifest = load_json(suite / "manifest.json")
    completion = load_json(suite / "completion.json")
    analysis_path = root / "results/e11/continuation_horizon_v1_4_1/analysis.json"
    horizon_path = root / "results/e11/continuation_horizon_v1_4_1/horizon_rows.csv"
    fallback_path = root / "results/e11/continuation_horizon_v1_4_1/fallback_rows.csv"
    ceiling_path = root / "results/e11/continuation_horizon_v1_4_1/ceiling_rows.csv"
    analysis = load_json(analysis_path)
    if (
        sha256_file(suite / "manifest.json")
        != "2fce74f44f36e3d0107f786cbfdc75b43fedd008cb8a5d800b4416e159bc7c05"
        or sha256_file(suite / "completion.json")
        != "6ec056fc0fa119ed7d7e28033410899a0cf6a746f3c9757c9bc4a57d13c8482e"
        or sha256_file(analysis_path)
        != "367d4bb53b470b8175f35fbb22a7c3d51f012054d36071930e641d49a0015cbc"
        or sha256_file(horizon_path)
        != "995365c1e4edd1b77246410720db67f8fbdf0b0dd291e1a8a0b95edd57f0ddfd"
        or sha256_file(fallback_path)
        != "366a3d9de527f1e7eab8acae61f334dfcbb0d73f44b888bb929dbd8bee79bf82"
        or sha256_file(ceiling_path)
        != "61faf1d41424761bd5f7f2dd1d9e6d36759e96ce7bd13026a29dd32b4145a25f"
    ):
        raise AssertionError("E11 canonical evidence hash differs")
    decision = analysis.get("results", {}).get("decision", {})
    if (
        manifest.get("status") != "prepared_before_any_e11_model_forward"
        or manifest.get("horizons") != [1, 4, 16, 64, 256]
        or completion.get("status") != "complete"
        or completion.get("complete_cases") != 90
        or completion.get("all_correctness_gates_passed") is not True
        or analysis.get("status") != "complete"
        or decision.get("verdict") != "CHARACTERIZATION"
        or decision.get("raw_tx_reopens_e4_decision") is not False
        or decision.get("raw_tx_joint_pass_horizons_le_64") != []
    ):
        raise AssertionError("E11 characterization contract differs")

    with horizon_path.open(encoding="utf-8", newline="") as handle:
        horizon_rows = list(csv.DictReader(handle))
    raw = {
        int(row["horizon"]): row
        for row in horizon_rows
        if row["path_id"] == "tx_b1"
    }
    expected_speed = {1: "True", 4: "True", 16: "False", 64: "False", 256: "False"}
    if set(raw) != set(expected_speed):
        raise AssertionError("E11 horizon row set differs")
    for horizon, expected in expected_speed.items():
        row = raw[horizon]
        if row["speed_gate_pass"] != expected:
            raise AssertionError(f"E11 speed gate differs at H={horizon}")
        if horizon >= 16:
            if not (
                float(row["task_ratio_simultaneous_ci95_low"]) <= 1.0
                <= float(row["task_ratio_simultaneous_ci95_high"])
            ):
                raise AssertionError(f"E11 simultaneous ratio CI differs at H={horizon}")
            if abs(float(row["greedy_em_h"])) > 1e-12:
                raise AssertionError(f"E11 greedy EM differs at H={horizon}")

    with fallback_path.open(encoding="utf-8", newline="") as handle:
        fallback_rows = list(csv.DictReader(handle))
    fallback = {
        int(row["horizon"]): float(row["post_task_full_pf_fallback_headroom"])
        for row in fallback_rows
        if row["path_id"] == "tx_b1"
    }
    expected_fallback = {
        1: 0.10738341679517205,
        4: 0.04322835881518283,
        16: 0.010431988737298115,
        64: 0.0030951975488862082,
        256: 0.002324899156617155,
    }
    if fallback != expected_fallback:
        raise AssertionError("E11 ratio-of-means fallback headroom differs")

    with ceiling_path.open(encoding="utf-8", newline="") as handle:
        ceiling_rows = list(csv.DictReader(handle))
    absolute = {
        int(row["horizon"]): float(row["pf_over_ceiling_ratio"])
        for row in ceiling_rows
        if row["ceiling_id"] == "absolute_zero_replay"
    }
    if (
        abs(absolute[64] - 1.0386524438538212) > 1e-12
        or abs(absolute[256] - 1.0095058579680887) > 1e-12
    ):
        raise AssertionError("E11 absolute-zero-replay ceiling differs")

    for shard_path in sorted((suite / "shards").glob("shard-*-of-*.json")):
        shard = load_json(shard_path)
        runtime = shard.get("runtime", {})
        guard = runtime.get("guard_preflight", {})
        if runtime.get("host") != "<HOST>" or "<GPU-UUID>" not in str(
            guard.get("content", "")
        ):
            raise AssertionError(f"E11 public shard is not sanitized: {shard_path.name}")
    return {
        "verdict": "CHARACTERIZATION",
        "cases": 90,
        "speed_gate_pass_horizons": [1, 4],
        "joint_pass_horizons_le_64": [],
        "absolute_zero_replay_h64": absolute[64],
        "absolute_zero_replay_h256": absolute[256],
    }


def validate_compact_boundary(root: Path) -> None:
    omitted = root / E5_RAW_ROOT
    required = (
        omitted / "manifest.json",
        omitted / "completion.json",
        omitted / "shards/shard-000-of-002.json",
        omitted / "shards/shard-001-of-002.json",
        root / "results/e5/causal_patching_v1/analysis.json",
        root / "results/raw/remote/e6/factorial_anatomy_v1/completion.json",
        root / "results/raw/remote/e7/fixed_query_attention_v1/completion.json",
        root / "results/raw/remote/e8/reachable_tail_v1/completion.json",
        root / "results/e8/reachable_tail_v1/analysis.json",
        root / "results/raw/remote/e10/qwen1p5b_layer_sweep_v1_1/manifest.json",
        root / "results/raw/remote/e10/qwen1p5b_layer_sweep_v1_1/completion.json",
        root / "results/raw/remote/e10/qwen7b_layer_sweep_v1_1/manifest.json",
        root / "results/raw/remote/e10/qwen7b_layer_sweep_v1_1/completion.json",
        root / "results/raw/remote/e11/continuation_horizon_v1_4/completion.json",
        root / "results/e11/continuation_horizon_v1_4_1/analysis.json",
    )
    missing = [path.relative_to(root).as_posix() for path in required if not path.is_file()]
    if missing:
        raise AssertionError(f"compact-boundary support files missing: {missing}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    claim_count = validate_claim_sources(root)
    a10_eligibility = validate_a10_public_eligibility(root)
    a10_reanalysis = validate_a10_public_reanalysis(root)
    a11_evidence = validate_a11_public_evidence(root)
    a12_evidence = validate_a12_public_evidence(root)
    audit_navigation = validate_audit_navigation(root)
    base_raw_count = validate_base_raw_index(root)
    suites = validate_append_only_raw_suites(root)
    e5_indexed_cases = validate_e5_hash_chain(root)
    c021 = validate_c021_anchor_reproduction(root)
    c022 = validate_c022_e8_decision(root)
    c024_c025 = validate_c024_c025_e11(root)
    validate_compact_boundary(root)
    raw_files = len(list(iter_files(root / "results/raw"))) - 1
    if raw_files != EXPECTED_PHYSICAL_RAW_FILES:
        raise AssertionError(
            f"artifact has {raw_files} physical raw files, "
            f"expected {EXPECTED_PHYSICAL_RAW_FILES}"
        )
    print(
        json.dumps(
            {
                "status": "pass",
                "claims": claim_count,
                "a10_public_eligibility": a10_eligibility,
                "a10_public_reanalysis": a10_reanalysis,
                "a11_public_evidence": a11_evidence,
                "a12_public_evidence": a12_evidence,
                "audit_navigation": audit_navigation,
                "base_raw_files": base_raw_count,
                "physical_raw_files": raw_files,
                "append_only_suites": suites,
                "a4_indexed_cases": e5_indexed_cases,
                "c021_exact_anchor_reproduction": c021,
                "c022_a7_reachable_suffix": c022,
                "c024_c025_a9_horizon": c024_c025,
                "compact_omission": (
                    "large A4/A6/A8 tensors and machine-bound A10--A12 raw "
                    "runtime files/protocols; public summaries and hash chains retained"
                ),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
