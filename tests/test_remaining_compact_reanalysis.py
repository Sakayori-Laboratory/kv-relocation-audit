"""Regression tests for A1/A2/A3 public compact reanalysis."""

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


def test_a1_compact_reanalysis_verifies_controls_counterexample_and_curves(
    tmp_path: Path,
) -> None:
    payload = _run("reanalyze_a1_compact.py", tmp_path / "a1.json")
    assert payload["status"] == "pass"
    assert payload["verified_against_submitted_evidence"] is True
    assert payload["submitted_quality_cases"] == 171
    assert [row["submitted_rows_verified"] for row in payload["paper_layer_curves"]] == [
        56,
        48,
    ]
    assert payload["counterexample"]["last_layer_mapped_key_relative_l2"] == pytest.approx(
        0.7349470548857973
    )
    assert payload["paper_layer_curves"][0]["layer_0"]["V"] == 0.0
    assert payload["paper_layer_curves"][1]["layer_0"]["V"] == 0.0


def test_a2_compact_reanalysis_rebuilds_all_timing_rows(tmp_path: Path) -> None:
    payload = _run("reanalyze_a2_compact.py", tmp_path / "a2.json")
    assert payload["status"] == "pass"
    assert payload["verified_against_raw_measurement_summaries"] is True
    assert payload["counts"] == {
        "latency_rows_verified": 285,
        "phase_rows_verified": 764,
        "prefix_prefill_rows_verified": 14,
        "process_summary_rows_verified": 55,
        "raw_sources": 12,
    }
    headline = payload["headline"]
    assert headline["qwen_n8192_l512_execution_pf_over_tx_b1"] == pytest.approx(
        1.6539827905398807
    )
    assert headline["smollm2_n2048_l512_cache_inclusive_pf_over_tx_b1"] == pytest.approx(
        1.3376135734286165
    )
    shape = headline["qwen_n8192_pf_execution_median_across_process_ms"]
    assert shape["320"] < shape["319"]
    assert shape["320"] < shape["321"]


def test_a3_compact_reanalysis_recovers_the_submitted_four_cell_table(
    tmp_path: Path,
) -> None:
    payload = _run("reanalyze_a3_compact.py", tmp_path / "a3.json")
    assert payload["status"] == "pass"
    assert payload["verified_against_submitted_analyses"] is True
    assert payload["all_cells_exceed_one_point_margin"] is True
    losses = [row["pf_minus_candidate_loss_pp"] for row in payload["cells"]]
    assert losses == pytest.approx(
        [28.784722222222214, 4.531249999999998, 6.006944444444451, 7.447916666666665]
    )
    assert [row["greedy_em64"] for row in payload["cells"]] == [
        [0, 90],
        [2, 90],
        [1, 90],
        [0, 30],
    ]
    assert payload["cells"][0]["replay_pf_over_candidate"] == pytest.approx(
        1.345766912473285
    )
    assert payload["cells"][0]["task_pf_over_candidate"] == pytest.approx(
        1.0143578629560863
    )


def test_a3_compact_reanalysis_rejects_tampered_submitted_aggregate(
    tmp_path: Path,
) -> None:
    source = PROJECT_ROOT / "results/e4e/code_diff_replay_v1/analysis.json"
    payload = json.loads(source.read_text(encoding="utf-8"))
    payload["metric_summaries"]["tx_accuracy"]["point"] += 0.01
    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps(payload), encoding="utf-8")
    completed = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts/reanalyze_a3_compact.py"),
            "--code-diff-analysis",
            str(tampered),
        ],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode != 0
    assert "A3.code_diff.tx differs" in completed.stderr
