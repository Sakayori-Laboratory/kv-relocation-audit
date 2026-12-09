"""Tests for repository and extracted-artifact portability inventories."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def load_checker():
    path = ROOT / "scripts" / "check_portability.py"
    spec = importlib.util.spec_from_file_location("check_portability", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stage_portable_tree(root: Path) -> list[str]:
    files = {
        "README.md": "review artifact\n",
        "REPRODUCE.md": "reproduction guide\n",
        "pyproject.toml": "[build-system]\n",
        "configs/model_assets.json": "{}\n",
        "configs/data_assets.json": "{}\n",
        "scripts/check_portability.py": "# staged checker\n",
    }
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return sorted(files)


def write_manifest(root: Path, files: list[str]) -> None:
    with (root / "PUBLIC_ARTIFACT_MANIFEST.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=("path", "bytes", "sha256"))
        writer.writeheader()
        for relative in files:
            writer.writerow(
                {
                    "path": relative,
                    "bytes": (root / relative).stat().st_size,
                    "sha256": "0" * 64,
                }
            )


def test_manifest_inventory_works_without_git_and_ignores_caches(
    tmp_path: Path,
) -> None:
    checker = load_checker()
    files = stage_portable_tree(tmp_path)
    write_manifest(tmp_path, files)
    cache_payloads = (
        tmp_path / "scripts" / "__pycache__" / "unsafe.pyc",
        tmp_path / ".pytest_cache" / "v" / "cache" / "lastfailed",
    )
    for path in cache_payloads:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"ghp_" + b"x" * 40 + b" /" + b"root/private")

    source, observed, errors = checker.check_root(tmp_path)

    assert source == "manifest"
    assert "PUBLIC_ARTIFACT_MANIFEST.csv" in observed
    assert all("__pycache__" not in path for path in observed)
    assert all(".pytest_cache" not in path for path in observed)
    assert errors == []


def test_safe_scan_works_without_git_or_manifest_and_ignores_caches(
    tmp_path: Path,
) -> None:
    checker = load_checker()
    stage_portable_tree(tmp_path)
    cache = tmp_path / "src" / "__pycache__" / "unsafe.pyc"
    cache.parent.mkdir(parents=True)
    cache.write_bytes(b"hf_" + b"x" * 40)
    pytest_cache = tmp_path / ".pytest_cache" / "README.md"
    pytest_cache.parent.mkdir(parents=True)
    pytest_cache.write_text("/" + "root/private\n", encoding="utf-8")

    source, observed, errors = checker.check_root(tmp_path)

    assert source == "scan"
    assert all("__pycache__" not in path for path in observed)
    assert all(".pytest_cache" not in path for path in observed)
    assert errors == []


def test_manifest_rejects_parent_traversal(tmp_path: Path) -> None:
    checker = load_checker()
    stage_portable_tree(tmp_path)
    with (tmp_path / "PUBLIC_ARTIFACT_MANIFEST.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=("path", "bytes", "sha256"))
        writer.writeheader()
        writer.writerow(
            {"path": "../outside.txt", "bytes": 0, "sha256": "0" * 64}
        )

    with pytest.raises(checker.InventoryError, match="unsafe manifest path"):
        checker.public_manifest_files(tmp_path)


def test_manifest_inventory_scans_listed_files_for_credentials(
    tmp_path: Path,
) -> None:
    checker = load_checker()
    files = stage_portable_tree(tmp_path)
    secret = tmp_path / "scripts" / "runner.py"
    secret.write_bytes(b"token = 'ghp_" + b"x" * 40 + b"'\n")
    files.append("scripts/runner.py")
    write_manifest(tmp_path, files)

    source, _, errors = checker.check_root(tmp_path)

    assert source == "manifest"
    assert errors == ["possible credential in file: scripts/runner.py"]
