#!/usr/bin/env python3
"""Download a pinned model configuration and emit a byte-level manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/models/qwen2.5-1.5b-base.yaml",
        type=Path,
    )
    parser.add_argument(
        "--output-root",
        default="artifacts/models",
        type=Path,
    )
    parser.add_argument(
        "--manifest",
        default="results/environment/remote/model_manifest.json",
        type=Path,
    )
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    revision = str(config["model_revision"])
    local_slug = str(config.get("local_slug", "qwen2.5-1.5b-base"))
    if not local_slug or local_slug in {".", ".."} or "/" in local_slug:
        raise ValueError("config local_slug must be one non-empty path component")
    local_dir = args.output_root / local_slug / revision
    local_dir.mkdir(parents=True, exist_ok=True)

    resolved = snapshot_download(
        repo_id=str(config["model_id"]),
        revision=revision,
        local_dir=local_dir,
    )
    resolved_path = Path(resolved).resolve()
    files = []
    for path in sorted(local_dir.rglob("*")):
        if path.is_file() and ".cache" not in path.parts:
            files.append(
                {
                    "path": str(path.relative_to(local_dir)),
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256(path),
                }
            )

    payload = {
        "model_id": config["model_id"],
        "model_revision": revision,
        "tokenizer_id": config["tokenizer_id"],
        "tokenizer_revision": config["tokenizer_revision"],
        "license": config["license"],
        "resolved_local_path": str(resolved_path),
        "files": files,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"resolved": str(resolved_path), "files": len(files)}))


if __name__ == "__main__":
    main()
