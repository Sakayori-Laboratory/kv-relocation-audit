from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import reanalyze_a5_public as public  # noqa: E402


RAW_ROOT = PROJECT_ROOT / "results/raw/remote/e6/factorial_anatomy_v1"
REFERENCE_ROOT = PROJECT_ROOT / "results/e6/factorial_anatomy_v1"
CONFIG = PROJECT_ROOT / "configs/models/smollm2-1.7b-base.yaml"
DATASET_LOG = (
    PROJECT_ROOT / "results/environment/remote/e4_wikitext_dataset_manifest.json"
)


def test_public_a5_reanalysis_is_byte_identical(tmp_path: Path) -> None:
    output = tmp_path / "a5"
    report = public.reanalyze(
        raw_root=RAW_ROOT,
        reference_root=REFERENCE_ROOT,
        output_root=output,
        config=CONFIG,
        dataset_log=DATASET_LOG,
    )
    assert report["status"] == "pass"
    assert set(report["matched_files"]) == set(public.OUTPUT_FILES)
    assert report["tiny_recovery"] == pytest.approx(0.37997587454764786)


def test_public_a5_reanalysis_rejects_manifest_drift(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    shutil.copyfile(RAW_ROOT / "manifest.json", raw / "manifest.json")
    shutil.copyfile(RAW_ROOT / "completion.json", raw / "completion.json")
    manifest = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
    manifest["status"] = "tampered"
    (raw / "manifest.json").write_text(
        json.dumps(manifest, sort_keys=True) + "\n", encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="manifest does not match"):
        public.validate_reference_anchor(raw, REFERENCE_ROOT)


def test_public_a5_reanalysis_requires_empty_distinct_output(
    tmp_path: Path,
) -> None:
    output = tmp_path / "occupied"
    output.mkdir()
    (output / "existing.txt").write_text("occupied\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="must be empty"):
        public.reanalyze(
            raw_root=RAW_ROOT,
            reference_root=REFERENCE_ROOT,
            output_root=output,
            config=CONFIG,
            dataset_log=DATASET_LOG,
        )
