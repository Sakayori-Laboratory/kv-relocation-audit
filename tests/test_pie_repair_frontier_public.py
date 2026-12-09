from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "experiments/pie_repair_frontier"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def public_payload(public, canonical) -> dict:
    controls = [{"dataset_index": 1000 + index} for index in range(12)]
    formal = [
        {"dataset_index": 1012 + index, "formal_ordinal": index}
        for index in range(180)
    ]
    warmup = {"dataset_index": 1192}
    selected = list(range(1000, 1193))
    runtime = {
        "python": "3.x",
        "torch": "test",
        "cuda_build": "test",
        "transformers": "4.39.1",
        "tokenizers": "test",
        "huggingface_hub": "test",
        "numpy": "test",
        "fuzzywuzzy": "test",
        "levenshtein_available": False,
        "visible_devices": "4",
        "logical_device": 0,
        "physical_device": 4,
        "gpu_name": "test-gpu",
    }
    payload = {
        "schema_version": public.PUBLIC_SCHEMA,
        "protocol_id": canonical.PROTOCOL_ID,
        "model_forward_performed": False,
        "sources": {
            "dataset": {"sha256": canonical.DATASET_SHA256},
            "model": {"revision": canonical.MODEL_REVISION},
            "pie": {"commit": canonical.PIE_COMMIT},
        },
        "execution": {
            "physical_gpu": 4,
            "logical_device": 0,
            "gpu_name": "test-gpu",
            "timing_horizons": list(canonical.HORIZONS),
            "frontier_paths": [
                "pf",
                "suffix10",
                "suffix30",
                "suffix50",
                "suffix70",
                "suffix90",
            ],
            "timing_reference": "one_chunk_target_prefix_pf",
            "expected_runtime": runtime,
        },
        "selection": {
            "excluded_a11_cases": 193,
            "excluded_a11_dataset_indices_sha256": "1" * 64,
            "selected_dataset_indices_sha256": canonical.canonical_sha256(selected),
            "control_cases": controls,
            "formal_cases": formal,
            "warmup_case": warmup,
        },
        "source_hashes": {
            label: canonical.sha256_file(path)
            for label, path in public.public_source_paths().items()
        },
    }
    payload["run_fingerprint"] = canonical.canonical_sha256(payload)
    return payload


def test_public_entry_help_is_cpu_only() -> None:
    for name in (
        "prepare_manifest_public.py",
        "run_public.py",
        "analyze_public.py",
    ):
        completed = subprocess.run(
            [sys.executable, str(SOURCE / name), "--help"],
            check=False,
            capture_output=True,
            text=True,
        )
        assert completed.returncode == 0, completed.stderr
        assert "usage:" in completed.stdout


def test_public_manifest_is_accepted_without_a11_results(tmp_path: Path) -> None:
    public = load_module("a12_public_test", SOURCE / "prepare_manifest_public.py")
    canonical = load_module("a12_canonical_public_test", SOURCE / "prepare_manifest.py")
    adapter = load_module("a12_run_adapter_test", SOURCE / "run_public.py")
    runner = load_module("a12_canonical_run_adapter_test", SOURCE / "run.py")
    analysis_adapter = load_module(
        "a12_analysis_adapter_test", SOURCE / "analyze_public.py"
    )
    analyzer = load_module("a12_canonical_analysis_adapter_test", SOURCE / "analyze.py")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(public_payload(public, canonical)), encoding="utf-8"
    )
    validated = public.validate_public_manifest(manifest_path)
    assert validated["selection"]["excluded_a11_cases"] == 193

    args = argparse.Namespace(manifest=manifest_path, output_root=tmp_path / "raw")
    adapter.configure_canonical_runner(runner, public, args)
    assert runner.EXPECTED_PHYSICAL_GPU == 4
    assert runner.A12_MANIFEST_RELATIVE == manifest_path.resolve()
    assert runner.A12_RAW_RELATIVE == (tmp_path / "raw").resolve()
    analysis_args = argparse.Namespace(
        manifest=manifest_path,
        raw_root=tmp_path / "raw",
        output_dir=tmp_path / "analysis",
    )
    analysis_adapter.configure_canonical_analyzer(
        analyzer, public, analysis_args
    )
    assert analyzer.validate_manifest(manifest_path)["schema_version"] == public.PUBLIC_SCHEMA
    assert analyzer.A12_ANALYSIS_RELATIVE == (tmp_path / "analysis").resolve()


def test_adapter_source_tamper_is_rejected(tmp_path: Path) -> None:
    public = load_module("a12_public_tamper", SOURCE / "prepare_manifest_public.py")
    canonical = load_module("a12_canonical_public_tamper", SOURCE / "prepare_manifest.py")
    payload = public_payload(public, canonical)
    payload["source_hashes"]["analyze_public.py"] = "0" * 64
    payload["run_fingerprint"] = canonical.canonical_sha256(
        {key: value for key, value in payload.items() if key != "run_fingerprint"}
    )
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(RuntimeError, match="analyze_public.py"):
        public.validate_public_manifest(path)


def test_a12_selection_digest_is_deterministic() -> None:
    public = load_module("a12_public_overlap", SOURCE / "prepare_manifest_public.py")
    canonical = load_module("a12_canonical_public_overlap", SOURCE / "prepare_manifest.py")
    eligible = [{"dataset_index": index, "selection_score": f"{index:064x}"} for index in range(193)]
    selection = public.finalize_selection(eligible, canonical)
    assert public.selection_indices(selection) == list(range(193))
