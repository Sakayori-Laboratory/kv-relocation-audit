from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = PROJECT_ROOT / "experiments" / "optimized_backend_robustness"
ROWS_PATH = (
    PROJECT_ROOT
    / "results"
    / "optimized_backend_robustness"
    / "sdpa_formal_v1"
    / "public_case_rows.jsonl"
)
REFERENCE_PATH = ROWS_PATH.parent / "analysis" / "analysis.json"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


projection = _load_module(
    "project_public_cases", EXPERIMENT_DIR / "project_public_cases.py"
)
reanalysis = _load_module(
    "reanalyze_public_cases", EXPERIMENT_DIR / "reanalyze_public_cases.py"
)


def test_compact_rows_reproduce_retained_a10_statistics() -> None:
    rows = reanalysis.load_rows(ROWS_PATH)
    result = reanalysis.summarize(rows)
    retained = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))
    comparison = reanalysis.compare_retained(result, retained)

    assert comparison["matches_retained_analysis"] is True
    assert comparison["mismatches"] == []
    assert result["joint_contract_passed"] is False
    assert result["replay_pf_over_tx_ratio_of_means"]["ratio_of_means"] == pytest.approx(
        0.8426726984398998
    )
    assert result["task_pf_over_tx_ratio_of_means"]["ratio_of_means"] == pytest.approx(
        0.9733156632936932
    )
    assert result["metric_summaries"]["pf_accuracy"]["mean"] == pytest.approx(
        0.9991319444444444
    )
    assert result["metric_summaries"]["tx_accuracy"]["mean"] == pytest.approx(
        0.7109375
    )


def test_compact_rows_exclude_machine_and_identity_fields() -> None:
    forbidden_keys = {
        "case_id",
        "completed_at",
        "host",
        "physical_gpu",
        "physical_gpu_index",
        "physical_gpu_uuid",
        "runtime",
        "sample_id",
        "token_hashes",
    }
    text = ROWS_PATH.read_text(encoding="utf-8")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    assert len(rows) == 90
    assert all(not (set(row) & forbidden_keys) for row in rows)
    assert "GPU-" not in text
    assert '"host"' not in text
    assert "cuda_visible_devices" not in text


def test_row_digest_detects_tampering(tmp_path: Path) -> None:
    row = json.loads(ROWS_PATH.read_text(encoding="utf-8").splitlines()[0])
    row["pf_accuracy"] = 0.0
    tampered = tmp_path / "tampered.jsonl"
    tampered.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="failed its row digest"):
        reanalysis.load_rows(tampered)


def test_projector_rejects_incomplete_source_case() -> None:
    with pytest.raises(RuntimeError, match="incomplete"):
        projection.project_case(
            {
                "schema_version": "sdpa-formal-case-v1",
                "status": "failed",
            },
            case_index=0,
        )
