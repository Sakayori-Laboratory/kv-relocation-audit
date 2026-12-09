#!/usr/bin/env python3
"""Portable A12 execution adapter for a fresh public manifest.

The adapter delegates all experimental computation to ``run.py``.  It changes
only manifest/path authorization and the physical-GPU constant, thereby
removing the dependency on an A11 result manifest without copying the runner.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Sequence


SOURCE_DIR = Path(__file__).resolve().parent


def load_module(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import local module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fresh-run A12 through the canonical implementation using a public manifest."
    )
    parser.add_argument("--stage", choices=("controls", "frontier"), required=True)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--pie-repo", required=True, type=Path)
    parser.add_argument("--model-snapshot", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--start-ordinal", type=int, default=0)
    parser.add_argument("--end-ordinal", type=int)
    return parser.parse_args(argv)


def configure_canonical_runner(
    runner: ModuleType,
    public: ModuleType,
    args: argparse.Namespace,
) -> dict:
    manifest_path = args.manifest.resolve()
    output_root = args.output_root.resolve()
    manifest = public.validate_public_manifest(manifest_path)
    execution = manifest["execution"]
    runner.EXPECTED_PHYSICAL_GPU = int(execution["physical_gpu"])
    runner.PROJECT_ROOT = Path("/")
    runner.A12_MANIFEST_RELATIVE = manifest_path
    runner.A12_RAW_RELATIVE = output_root
    runner.validate_manifest = public.validate_public_manifest
    runner.parse_args = lambda: args
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    public = load_module(
        SOURCE_DIR / "prepare_manifest_public.py", "a12_public_manifest_for_run"
    )
    runner = load_module(SOURCE_DIR / "run.py", "a12_canonical_run_for_public")
    configure_canonical_runner(runner, public, args)
    runner.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
