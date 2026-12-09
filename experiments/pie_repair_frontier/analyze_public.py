#!/usr/bin/env python3
"""Portable A12 analysis adapter for user-generated evidence."""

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
        description="Analyze a fresh A12 public run with the canonical analyzer."
    )
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args(argv)


def configure_canonical_analyzer(
    analyzer: ModuleType,
    public: ModuleType,
    args: argparse.Namespace,
) -> dict:
    manifest_path = args.manifest.resolve()
    raw_root = args.raw_root.resolve()
    output = args.output_dir.resolve()
    manifest = public.validate_public_manifest(manifest_path)
    analyzer.PROJECT_ROOT = Path("/")
    analyzer.A12_MANIFEST_RELATIVE = manifest_path
    analyzer.A12_RAW_RELATIVE = raw_root
    analyzer.A12_ANALYSIS_RELATIVE = output
    analyzer.validate_manifest = public.validate_public_manifest
    analyzer.parse_args = lambda: args
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    public = load_module(
        SOURCE_DIR / "prepare_manifest_public.py",
        "a12_public_manifest_for_analysis",
    )
    analyzer = load_module(
        SOURCE_DIR / "analyze.py", "a12_canonical_analysis_for_public"
    )
    configure_canonical_analyzer(analyzer, public, args)
    analyzer.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
