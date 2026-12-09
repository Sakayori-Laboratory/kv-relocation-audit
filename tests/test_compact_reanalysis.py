"""Public regression tests for A4/A6/A8 compact reanalysis."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _run(script: str, output: Path, *arguments: str) -> dict:
    completed = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / script),
            *arguments,
            "--output",
            str(output),
        ],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(output.read_text(encoding="utf-8"))


def test_a4_compact_reanalysis_matches_submitted_statistics(tmp_path: Path) -> None:
    payload = _run("reanalyze_a4_compact.py", tmp_path / "a4.json")
    assert payload["status"] == "pass"
    assert payload["verified_against_submitted_analysis"] is True
    assert payload["counts"] == {"case_path_rows": 2430, "cases": 90, "paths": 27}
    tail = payload["headline_recovery"]["token_tail_q05"]
    assert tail["recovery"] == pytest.approx(0.6773220747889023)
    assert tail["simultaneous_ci95_low"] == pytest.approx(0.594881830727023)
    assert tail["simultaneous_ci95_high"] == pytest.approx(0.7597623188507815)
    assert payload["frozen_interpretation"]["dominant_component"] == "raw_K_gold_V"


def test_a6_compact_reanalysis_matches_submitted_statistics(tmp_path: Path) -> None:
    payload = _run("reanalyze_a6_compact.py", tmp_path / "a6.json")
    assert payload["status"] == "pass"
    assert payload["verified_against_submitted_analysis"] is True
    assert payload["counts"]["gold_anchor_cases_with_D_V_greater_than_D_K"] == 89
    assert payload["counts"]["layer_rows_verified"] == 192
    assert payload["headline"]["gold_anchor_geometric_mean_D_V_over_D_K"] == pytest.approx(
        1.8619223591644114
    )
    assert payload["headline"]["gold_anchor_normalized_attention_JS_mean"] == pytest.approx(
        0.03840891538796162
    )
    assert payload["frozen_decisions"] == {
        "conditional_v_larger_than_k_ci_excludes_zero": True,
        "near_gold_attention_operational_descriptor_allowed": False,
        "neither_gate_is_task_quality_or_distribution_equivalence": True,
        "primary_anchor": "gold",
        "raw_anchor_is_secondary_sensitivity": True,
    }


def test_a8_compact_reanalysis_matches_submitted_statistics(tmp_path: Path) -> None:
    payload = _run("reanalyze_a8_compact.py", tmp_path / "a8.json")
    assert payload["status"] == "pass"
    assert payload["verified_against_submitted_analyses"] is True
    assert payload["counts"]["joint_max_t_conditions"] == 12
    qwen1p5b = payload["headline"]["qwen2p5_1p5b_base"]
    qwen7b = payload["headline"]["qwen2p5_7b_instruct"]
    assert qwen1p5b["layers_14_18_recovery"] == pytest.approx(1.0115384615384633)
    assert qwen7b["layers_14_18_recovery"] == pytest.approx(0.9415204678362575)
    assert payload["frozen_interpretation"]["qwen2p5_1p5b_base"]["label"] == (
        "confirmed_shifted_block_meets_frozen_recovery_rule"
    )


def test_compact_reanalysis_rejects_tampered_aggregate(tmp_path: Path) -> None:
    source = PROJECT_ROOT / "results/e7/fixed_query_attention_v1/analysis.json"
    analysis = json.loads(source.read_text(encoding="utf-8"))
    analysis["statistics"]["anchor_summaries"]["gold"]["D_V"]["mean"] += 0.001
    tampered = tmp_path / "tampered_analysis.json"
    tampered.write_text(json.dumps(analysis), encoding="utf-8")
    completed = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts/reanalyze_a6_compact.py"),
            "--analysis",
            str(tampered),
        ],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode != 0
    assert "A6.gold.D_V.mean differs" in completed.stderr
