from __future__ import annotations

import copy
import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "experiments/pie_repair_frontier/verify_compact_results.py"
CASE_ROWS = ROOT / "results/a12/pie_repair_frontier_v1/analysis/case-rows.csv"
FRONTIER_ROWS = ROOT / "results/a12/pie_repair_frontier_v1/analysis/frontier-rows.csv"
ANALYSIS = ROOT / "results/a12/pie_repair_frontier_v1/analysis/analysis-final.json"


def load_module():
    spec = importlib.util.spec_from_file_location("a12_compact_reanalysis", SOURCE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_compact_tables_reproduce_published_a12_frontier() -> None:
    module = load_module()
    case_rows = module._load_csv(CASE_ROWS)
    computed = module.recompute_case_means(case_rows)
    mismatches, gates = module.verify(
        computed, module._load_csv(FRONTIER_ROWS), module._load_json(ANALYSIS)
    )
    assert computed["formal_cases"] == 180
    assert mismatches == []
    assert not any(result["joint_pass"] for result in gates.values())


def test_compact_frontier_verifier_detects_tampering() -> None:
    module = load_module()
    case_rows = module._load_csv(CASE_ROWS)
    tampered = copy.deepcopy(case_rows)
    tampered[0]["suffix10_loss_h64"] = "1.0"
    computed = module.recompute_case_means(tampered)
    mismatches, _ = module.verify(
        computed, module._load_csv(FRONTIER_ROWS), module._load_json(ANALYSIS)
    )
    assert any("suffix10.loss_h64_pp" in mismatch for mismatch in mismatches)
