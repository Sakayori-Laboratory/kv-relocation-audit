from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "experiments/pie_dual_contract"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def public_payload(public, canonical) -> dict:
    controls = [{"dataset_index": index} for index in range(12)]
    formal = [{"dataset_index": index, "formal_ordinal": index - 12} for index in range(12, 192)]
    warmup = {"dataset_index": 192}
    selection = {
        "warmup_case": warmup,
        "control_cases": controls,
        "formal_cases": formal,
    }
    digest = canonical.canonical_sha256(list(range(193)))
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
        "visible_devices": "3",
        "logical_device": 0,
        "physical_device": 3,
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
            "physical_gpu": 3,
            "logical_device": 0,
            "gpu_name": "test-gpu",
            "timing_horizons": list(canonical.HORIZONS),
            "stage2_paths": ["pf", "pie_released", "pie_b1"],
            "stage3_paths": ["pf", "suffix30"],
            "timing_reference": "one_chunk_target_prefix_pf",
            "expected_runtime": runtime,
        },
        "selection": {
            "selected_dataset_indices_sha256": digest,
            **selection,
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


def test_public_manifest_is_accepted_and_adapter_parameterizes_gpu(tmp_path: Path) -> None:
    public = load_module("a11_public_test", SOURCE / "prepare_manifest_public.py")
    canonical = load_module("a11_canonical_public_test", SOURCE / "prepare_manifest.py")
    adapter = load_module("a11_run_adapter_test", SOURCE / "run_public.py")
    runner = load_module("a11_canonical_run_adapter_test", SOURCE / "run.py")
    analysis_adapter = load_module(
        "a11_analysis_adapter_test", SOURCE / "analyze_public.py"
    )
    analyzer = load_module("a11_canonical_analysis_adapter_test", SOURCE / "analyze.py")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(public_payload(public, canonical)), encoding="utf-8"
    )
    validated = public.validate_public_manifest(manifest_path)
    assert validated["execution"]["physical_gpu"] == 3

    args = argparse.Namespace(manifest=manifest_path, output_root=tmp_path / "raw")
    adapter.configure_canonical_runner(runner, public, args)
    assert runner.EXPECTED_PHYSICAL_GPU == 3
    assert runner.V11_MANIFEST_RELATIVE == manifest_path.resolve()
    assert runner.V11_RAW_RELATIVE == (tmp_path / "raw").resolve()
    assert runner.validate_manifest(manifest_path)["schema_version"] == public.PUBLIC_SCHEMA
    analysis_args = argparse.Namespace(
        manifest=manifest_path,
        raw_root=tmp_path / "raw",
        output_dir=tmp_path / "analysis",
    )
    analysis_adapter.configure_canonical_analyzer(
        analyzer, public, analysis_args
    )
    assert analyzer.validate_manifest(manifest_path)["schema_version"] == public.PUBLIC_SCHEMA
    assert analyzer.V11_ANALYSIS_RELATIVE == (tmp_path / "analysis").resolve()
    assert (
        analyzer.canonicalized_sha256_file(SOURCE / "analyze.py")
        == validated["source_hashes"]["analyze.py"]
    )


def test_adapter_source_tamper_is_rejected(tmp_path: Path) -> None:
    public = load_module("a11_public_tamper", SOURCE / "prepare_manifest_public.py")
    canonical = load_module("a11_canonical_public_tamper", SOURCE / "prepare_manifest.py")
    payload = public_payload(public, canonical)
    payload["source_hashes"]["run_public.py"] = "0" * 64
    payload["run_fingerprint"] = canonical.canonical_sha256(
        {key: value for key, value in payload.items() if key != "run_fingerprint"}
    )
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(RuntimeError, match="run_public.py"):
        public.validate_public_manifest(path)


def test_public_selection_digest_fails_closed() -> None:
    public = load_module("a11_public_digest", SOURCE / "prepare_manifest_public.py")
    canonical = load_module("a11_canonical_public_digest", SOURCE / "prepare_manifest.py")
    selection = {
        "control_cases": [{"dataset_index": index} for index in range(12)],
        "formal_cases": [{"dataset_index": index} for index in range(12, 192)],
        "warmup_case": {"dataset_index": 192},
    }
    with pytest.raises(RuntimeError, match="digest mismatch"):
        public.verify_selection_against_public_evidence(
            selection,
            {"selected_cases": 193, "selected_indices_sha256": "0" * 64},
            canonical,
        )
