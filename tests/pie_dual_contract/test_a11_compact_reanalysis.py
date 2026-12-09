from __future__ import annotations

import copy
import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "experiments/pie_dual_contract/verify_compact_results.py"
ROWS = ROOT / "results/a11/pie_dual_contract_v1_1/analysis/public-case-rows.jsonl"
ANALYSIS = ROOT / "results/a11/pie_dual_contract_v1_1/analysis/analysis-final.json"


def load_module():
    spec = importlib.util.spec_from_file_location("a11_compact_reanalysis", SOURCE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_compact_rows_reproduce_published_a11_results() -> None:
    module = load_module()
    rows = module.load_rows(ROWS)
    computed = module.reanalyze(rows)
    assert len(rows) == 540
    assert computed["formal_cases"] == 180
    assert module.verify(computed, module.load_json(ANALYSIS)) == []
    assert computed["released_contract"]["pass"] is True
    assert computed["positive_operating_point_present"] is False


def test_compact_rows_omit_machine_and_internal_fields() -> None:
    module = load_module()
    rows = module.load_rows(ROWS)
    allowed = {
        "schema_version",
        "case_ordinal",
        "path",
        "released_line",
        "update_timing",
        "horizons",
    }
    assert all(set(row) == allowed for row in rows)
    forbidden = (
        "gpu",
        "host",
        "created_at",
        "invocation",
        "manifest_sha",
        "protocol",
        "branch",
        "worktree",
    )
    assert not any(
        marker in key.lower()
        for row in rows
        for key in row
        for marker in forbidden
    )


def test_compact_verifier_detects_tampering() -> None:
    module = load_module()
    rows = module.load_rows(ROWS)
    tampered = copy.deepcopy(rows)
    tampered[0]["horizons"]["64"]["top1_loss"] += 0.125
    computed = module.reanalyze(tampered)
    mismatches = module.verify(computed, module.load_json(ANALYSIS))
    assert any("top1_loss" in mismatch for mismatch in mismatches)
