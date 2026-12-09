#!/usr/bin/env python3
"""Materialize the pinned model set from its official upstream snapshots."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from huggingface_hub import snapshot_download


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REGISTRY = ROOT / "configs" / "model_assets.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(
            os.environ.get("KV_AUDIT_MODEL_ROOT", ROOT / "artifacts" / "models")
        ),
    )
    parser.add_argument(
        "--source",
        choices=("official",),
        default="official",
        help="Use the pinned official upstream repositories.",
    )
    parser.add_argument(
        "--model",
        action="append",
        dest="models",
        help="Model key to materialize; repeat as needed. Default: all.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    registry = json.loads(args.registry.read_text(encoding="utf-8"))
    selected = set(args.models or [item["key"] for item in registry["models"]])
    unknown = selected - {item["key"] for item in registry["models"]}
    if unknown:
        raise SystemExit(f"Unknown model keys: {sorted(unknown)}")

    args.output_root.mkdir(parents=True, exist_ok=True)
    for model in registry["models"]:
        if model["key"] not in selected:
            continue
        revision_dir = args.output_root / model["local_slug"] / model["source_revision"]
        revision_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=model["source_repo_id"],
            revision=model["source_revision"],
            local_dir=revision_dir,
        )

        config_path = revision_dir / "config.json"
        if not config_path.is_file():
            raise RuntimeError(f"Missing model config after materialization: {config_path}")
        if "weight_file" in model:
            weight_path = revision_dir / model["weight_file"]
            observed = sha256(weight_path)
            if observed != model["weight_sha256"]:
                raise RuntimeError(
                    f"SHA-256 mismatch for {weight_path}: "
                    f"{observed} != {model['weight_sha256']}"
                )
        print(f"{model['key']}: {revision_dir}")


if __name__ == "__main__":
    main()
