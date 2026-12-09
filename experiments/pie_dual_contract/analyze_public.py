#!/usr/bin/env python3
"""Portable A11 analysis adapter for user-generated evidence."""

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
        description="Analyze a fresh A11 public run with the canonical analyzer."
    )
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--stage", choices=("stage2", "final"), required=True)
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
    analyzer.V11_MANIFEST_RELATIVE = manifest_path
    analyzer.V11_RAW_RELATIVE = raw_root
    analyzer.V11_ANALYSIS_RELATIVE = output
    analyzer.validate_manifest = public.validate_public_manifest
    # A fresh manifest lists the digests of the files in this release, so the
    # Stage 2 gate must identify the analyzer by the same digest.
    analyzer.canonicalized_sha256_file = analyzer.sha256_file
    analyzer.parse_args = lambda: args
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    public = load_module(
        SOURCE_DIR / "prepare_manifest_public.py",
        "a11_public_manifest_for_analysis",
    )
    analyzer = load_module(
        SOURCE_DIR / "analyze.py", "a11_canonical_analysis_for_public"
    )
    configure_canonical_analyzer(analyzer, public, args)
    analyzer.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
