#!/usr/bin/env python3
"""Portable A11 execution adapter for a fresh public manifest.

All model, cache, timing, and evidence-writing logic remains in ``run.py``.
This adapter replaces only the canonical history/path authorization checks with
the public-manifest validator and parameterizes the physical GPU.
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
        description="Fresh-run A11 through the canonical implementation using a public manifest."
    )
    parser.add_argument(
        "--stage", choices=("controls", "stage2", "suffix30"), required=True
    )
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--pie-repo", required=True, type=Path)
    parser.add_argument("--model-snapshot", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--stage2-gate", type=Path)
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
    runner.V11_MANIFEST_RELATIVE = manifest_path
    runner.V11_RAW_RELATIVE = output_root
    runner.validate_manifest = public.validate_public_manifest
    runner.parse_args = lambda: args
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    public = load_module(
        SOURCE_DIR / "prepare_manifest_public.py", "a11_public_manifest_for_run"
    )
    runner = load_module(SOURCE_DIR / "run.py", "a11_canonical_run_for_public")
    configure_canonical_runner(runner, public, args)
    runner.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
