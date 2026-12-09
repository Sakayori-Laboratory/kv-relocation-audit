#!/usr/bin/env python3
"""Fail on common portability and secret-handling mistakes."""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
from pathlib import Path, PurePosixPath


DEFAULT_ROOT = Path(__file__).resolve().parents[1]
MAX_GIT_BLOB = 95 * 1024 * 1024
REPOSITORY_REQUIRED = (
    "README.md",
    "REPRODUCE.md",
    "pyproject.toml",
    "configs/model_assets.json",
    "configs/data_assets.json",
    "paper/main.tex",
    "paper/supplement.tex",
)
PORTABLE_REQUIRED = (
    "README.md",
    "REPRODUCE.md",
    "pyproject.toml",
    "configs/model_assets.json",
    "configs/data_assets.json",
    "scripts/check_portability.py",
)
PUBLIC_MANIFEST = "PUBLIC_ARTIFACT_MANIFEST.csv"
IGNORED_DIRECTORY_NAMES = frozenset({".git", "__pycache__", ".pytest_cache"})
PORTABLE_CODE_PREFIXES = ("src/", "scripts/", "configs/")
# Build the home-directory patterns without embedding them contiguously, so
# this scanner does not trip the artifact exporter's own privacy scan.
_USER_ROOTS = (b"/" + b"Users", b"/" + b"home")
MACHINE_PATHS = tuple(
    re.compile(root + rb"/[A-Za-z0-9._-]+/") for root in _USER_ROOTS
) + (re.compile(b"/" + b"root/"),)
SECRET_PATTERNS = (
    re.compile(rb"-----BEGIN (?:OPENSSH|RSA|EC) PRIVATE KEY-----"),
    re.compile(rb"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(rb"ghp_[A-Za-z0-9]{20,}"),
    re.compile(rb"hf_[A-Za-z0-9]{20,}"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    return parser.parse_args()


class InventoryError(ValueError):
    """Raised when an on-disk portability inventory is malformed."""


def git_tracked_files(root: Path) -> list[str] | None:
    """Return tracked files only when ``root`` is itself the Git top level."""

    try:
        top_level = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=root,
            check=False,
            capture_output=True,
        )
    except FileNotFoundError:
        return None
    if top_level.returncode != 0:
        return None
    try:
        observed_root = Path(top_level.stdout.decode().strip()).resolve()
    except UnicodeDecodeError:
        return None
    if observed_root != root.resolve():
        # A user may extract the archive below some unrelated repository.
        # In that case Git paths are relative to the parent checkout, not root.
        return None

    result = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=root,
        check=True,
        capture_output=True,
    )
    return sorted(item.decode() for item in result.stdout.split(b"\0") if item)


def _validate_manifest_path(raw: str) -> str:
    """Validate and normalize one POSIX path from the public manifest."""

    if not raw or "\\" in raw:
        raise InventoryError(f"invalid manifest path: {raw!r}")
    parts = raw.split("/")
    path = PurePosixPath(raw)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in parts):
        raise InventoryError(f"unsafe manifest path: {raw!r}")
    return path.as_posix()


def public_manifest_files(root: Path) -> list[str]:
    """Load the deterministic file inventory shipped in the review ZIP."""

    manifest = root / PUBLIC_MANIFEST
    try:
        handle = manifest.open("r", encoding="utf-8", newline="")
    except OSError as exc:
        raise InventoryError(f"cannot read {PUBLIC_MANIFEST}: {exc}") from exc

    with handle:
        reader = csv.DictReader(handle)
        required_columns = {"path", "bytes", "sha256"}
        if reader.fieldnames is None or not required_columns.issubset(
            reader.fieldnames
        ):
            raise InventoryError(
                f"{PUBLIC_MANIFEST} must contain path, bytes, and sha256 columns"
            )
        files: list[str] = []
        seen: set[str] = set()
        for row_number, row in enumerate(reader, start=2):
            relative = _validate_manifest_path(row.get("path", ""))
            if relative in seen:
                raise InventoryError(
                    f"duplicate path in {PUBLIC_MANIFEST} row {row_number}: "
                    f"{relative}"
                )
            seen.add(relative)
            path = root / Path(*PurePosixPath(relative).parts)
            if not path.is_file():
                raise InventoryError(
                    f"manifest-listed file is missing: {relative}"
                )
            files.append(relative)

    # The manifest deliberately cannot hash itself, but it is still scanned.
    files.append(PUBLIC_MANIFEST)
    return sorted(files)


def _is_ignored(relative: Path) -> bool:
    return any(part in IGNORED_DIRECTORY_NAMES for part in relative.parts)


def safely_scanned_files(root: Path) -> list[str]:
    """Inventory a Git-free tree when no public manifest is available."""

    files: list[str] = []
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if _is_ignored(relative):
            continue
        if path.is_file() or path.is_symlink():
            files.append(relative.as_posix())
    return sorted(files)


def discover_files(root: Path) -> tuple[str, list[str]]:
    """Choose a repository, public-manifest, or safe-scan inventory."""

    tracked = git_tracked_files(root)
    if tracked is not None:
        return "git", tracked
    if (root / PUBLIC_MANIFEST).is_file():
        return "manifest", public_manifest_files(root)
    return "scan", safely_scanned_files(root)


def check_root(root: Path) -> tuple[str, list[str], list[str]]:
    """Return inventory source, inspected files, and portability errors."""

    inventory_source, files = discover_files(root)
    errors: list[str] = []
    tracked = set(files)
    required_files = (
        REPOSITORY_REQUIRED if inventory_source == "git" else PORTABLE_REQUIRED
    )

    for required in required_files:
        if required not in tracked:
            errors.append(f"required file is missing: {required}")

    for relative in files:
        path = root / relative
        if path.is_symlink() or not path.is_file():
            continue
        size = path.stat().st_size
        if size > MAX_GIT_BLOB:
            errors.append(f"file exceeds 95 MiB: {relative} ({size} bytes)")
            continue
        content = path.read_bytes()
        for pattern in SECRET_PATTERNS:
            if pattern.search(content):
                errors.append(f"possible credential in file: {relative}")
        if relative.startswith(PORTABLE_CODE_PREFIXES) and relative != (
            "scripts/check_portability.py"
        ):
            for pattern in MACHINE_PATHS:
                if pattern.search(content):
                    errors.append(
                        "machine-specific path in executable/config file: "
                        f"{relative}"
                    )

    return inventory_source, files, errors


def main() -> None:
    root = parse_args().root.resolve()
    try:
        inventory_source, files, errors = check_root(root)
    except (InventoryError, OSError, subprocess.SubprocessError) as exc:
        raise SystemExit(f"ERROR: {exc}") from exc

    if errors:
        raise SystemExit("\n".join(f"ERROR: {item}" for item in errors))
    print(
        f"Portability check passed for {len(files)} files "
        f"({inventory_source} inventory)."
    )


if __name__ == "__main__":
    main()
