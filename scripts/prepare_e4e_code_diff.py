#!/usr/bin/env python3
"""Build the frozen, hash-only E4e code-diff replay manifest.

This program inspects only pinned public Git history and tokenizer outputs.  It
never instantiates a language model or executes a model forward.  Public
artifacts contain repository/blob identities, offsets, counts, and hashes, but
never source text or token-ID arrays.
"""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = PROJECT_ROOT / "experiments/E4E_PROTOCOL.md"
PROTOCOL_VERSION = "e4e-code-diff-replay-v1"
PROTOCOL_SHA256 = "097d871b728d1c47148284f68976377452d57ae93604423da4227ca4d167f8f7"
SCHEMA_VERSION = "e4e-code-diff-samples-v1"
DEFAULT_OUTPUT = Path("results/e4e/code_diff_replay_v1/sample_manifest.json")
MODEL_ID = "HuggingFaceTB/SmolLM2-1.7B"
MODEL_REVISION = "effd688a12921b4cc83e3312b6feb579f70f9c71"
EXPECTED_PYTHON = (3, 12, 3)
EXPECTED_TORCH_VERSION = "2.12.1+cu130"
EXPECTED_CUDA_BUILD = "13.0"
EXPECTED_TRANSFORMERS_VERSION = "5.14.1"
EXPECTED_TOKENIZERS_VERSION = "0.22.2"
EXPECTED_GIT_VERSION = "git version 2.43.0"
HISTORY_LIMIT = 500
N_TOKENS = 2048
L_TOKENS = 512
B_TOKENS = 64
MIN_SOURCE_PREFIX = 128
MIN_CHANGED_TOKENS = 8
MAX_CASES_PER_PATH = 3
CASES_PER_REPOSITORY = 10
EXPECTED_ELIGIBLE_POOL_COUNTS = {"flask": 23, "requests": 18, "httpx": 88}
EXPECTED_SELECTED_IDENTITY_SHA256 = (
    "0e1684df882fe9abc544d66f34f19ec743306410cf18165b4e9b915ca15c126c"
)
SELECTION_DOMAIN = b"e4e-code-diff-replay-v1\0"
SOURCE_HEADER = "# ORIGINAL FILE WINDOW\n"
TARGET_HEADER = "\n# REVISED EXCERPT\n"
HUNK_HEADER_RE = re.compile(
    r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@",
    flags=re.MULTILINE,
)
GIT_INHERITED_OVERRIDE_NAMES = (
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_CEILING_DIRECTORIES",
    "GIT_COMMON_DIR",
    "GIT_CONFIG_COUNT",
    "GIT_CONFIG_PARAMETERS",
    "GIT_DIR",
    "GIT_DISCOVERY_ACROSS_FILESYSTEM",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_WORK_TREE",
)
GIT_INHERITED_OVERRIDE_PREFIXES = ("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")
ALLOWED_CANDIDATE_REJECTION_REASONS = frozenset(
    {
        "copied-span-mismatch",
        "copied-span-not-unique-in-prefix",
        "first-divergent-token-does-not-overlap-new-hunk",
        "first-hunk-text-prefix-mismatch",
        "full-file-offset-id-mismatch",
        "hunk-lines-outside-file",
        "insufficient-new-continuation-tokens",
        "insufficient-old-post-boundary-tokens",
        "insufficient-pre-edit-tokens",
        "insufficient-source-prefix-inside-window",
        "invalid-full-file-offset-mapping",
        "new-hunk-overlap-below-eight",
        "no-hunk",
        "no-token-level-divergence",
        "non-regular-or-symlink",
        "non-utf8",
        "non-utf8-diff",
        "old-file-shorter-than-window",
        "prefix-length-mismatch",
        "pure-deletion",
        "source-span-outside-old-window",
        "source-span-placement-mismatch",
        "special-token-present",
    }
)


class CandidateReject(ValueError):
    """Closed, privacy-safe reason for excluding one public-history candidate."""

    def __init__(self, reason: str) -> None:
        if reason not in ALLOWED_CANDIDATE_REJECTION_REASONS:
            raise RuntimeError("unknown E4e candidate-rejection reason")
        self.reason = reason
        super().__init__(reason)


def candidate_rejection_counter_key(error: BaseException) -> str:
    """Return only a closed reason code; abort without echoing unknown details."""

    if not isinstance(error, CandidateReject):
        raise RuntimeError("unexpected non-whitelisted candidate exception") from None
    return f"reject_{error.reason}"


@dataclass(frozen=True)
class RepositorySpec:
    stratum: str
    remote: str
    pin: str
    allowed_root: str
    license_name: str
    license_path: str
    license_bytes: int
    license_sha256: str


REPOSITORIES: tuple[RepositorySpec, ...] = (
    RepositorySpec(
        stratum="flask",
        remote="https://github.com/pallets/flask.git",
        pin="36e4a824f340fdee7ed50937ba8e7f6bc7d17f81",
        allowed_root="src/flask",
        license_name="BSD-3-Clause",
        license_path="LICENSE.txt",
        license_bytes=1475,
        license_sha256="489a8e1108509ed98a37bb983e11e0f7e1d31f0bd8f99a79c8448e7ff37d07ea",
    ),
    RepositorySpec(
        stratum="requests",
        remote="https://github.com/psf/requests.git",
        pin="f361ead047be5cb873174218582f7d8b9fcd9f49",
        allowed_root="src/requests",
        license_name="Apache-2.0",
        license_path="LICENSE",
        license_bytes=10142,
        license_sha256="09e8a9bcec8067104652c168685ab0931e7868f9c8284b66f5ae6edae5f1130b",
    ),
    RepositorySpec(
        stratum="httpx",
        remote="https://github.com/encode/httpx.git",
        pin="b5addb64f0161ff6bfe94c124ef76f6a1fba5254",
        allowed_root="httpx",
        license_name="BSD-3-Clause",
        license_path="LICENSE.md",
        license_bytes=1508,
        license_sha256="4ec59d544f12b5f539a3a716fd321ac58ccd8030b465221f2c880200cdf28d8d",
    ),
)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return sha256_bytes(canonical_bytes(value))


def token_hash(values: Sequence[int]) -> str:
    return canonical_sha256([int(value) for value in values])


def pinned_runtime_evidence() -> dict[str, Any]:
    """Require the exact no-forward construction/runtime environment."""

    import tokenizers  # pylint: disable=import-outside-toplevel
    import torch  # pylint: disable=import-outside-toplevel
    import transformers  # pylint: disable=import-outside-toplevel

    observed_python = tuple(sys.version_info[:3])
    python_full = sys.version.replace("\n", " ")
    observed = {
        "python": list(observed_python),
        "python_full_sha256": sha256_bytes(python_full.encode("utf-8")),
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "transformers": transformers.__version__,
        "tokenizers": tokenizers.__version__,
    }
    expected = {
        "python": list(EXPECTED_PYTHON),
        "torch": EXPECTED_TORCH_VERSION,
        "cuda_build": EXPECTED_CUDA_BUILD,
        "transformers": EXPECTED_TRANSFORMERS_VERSION,
        "tokenizers": EXPECTED_TOKENIZERS_VERSION,
    }
    for name, value in expected.items():
        if observed[name] != value:
            raise RuntimeError(
                f"E4e pinned runtime mismatch for {name}: "
                f"expected {value!r}, got {observed[name]!r}"
            )
    return observed


def repository_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError as error:
        raise ValueError(
            f"artifact must remain below repository root: {path}"
        ) from error


def json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(
            payload,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def atomic_create_bytes(path: Path, data: bytes) -> None:
    """Create an immutable artifact atomically and refuse replacement."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_name = handle.name
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary_name, path)
        Path(temporary_name).unlink()
        temporary_name = None
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)


def _controlled_git_env() -> dict[str, str]:
    environment = dict(os.environ)
    for name in GIT_INHERITED_OVERRIDE_NAMES:
        environment.pop(name, None)
    for name in tuple(environment):
        if name.startswith(GIT_INHERITED_OVERRIDE_PREFIXES):
            environment.pop(name, None)
    environment.update(
        {
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_ATTR_NOSYSTEM": "1",
            "GIT_NO_REPLACE_OBJECTS": "1",
            "LC_ALL": "C",
            "LANG": "C",
        }
    )
    return environment


def _git(repo: Path, args: Sequence[str], *, text: bool = False) -> bytes | str:
    command = [
        "git",
        "-c",
        "core.attributesFile=/dev/null",
        "-c",
        "diff.interHunkContext=0",
        "-C",
        str(repo),
        *args,
    ]
    completed = subprocess.run(
        command,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=text,
        env=_controlled_git_env(),
    )
    return completed.stdout


def _normalized_remote(value: str) -> str:
    return value.removesuffix("/").removesuffix(".git")


def require_exact_history(commits: Sequence[str], *, stratum: str) -> None:
    if len(commits) != HISTORY_LIMIT:
        raise RuntimeError(
            f"{stratum}: frozen history must contain exactly {HISTORY_LIMIT} "
            f"commits, got {len(commits)}"
        )


def require_valid_repository_pins() -> None:
    """Reject malformed or duplicated repository revisions before any scan."""

    pins = [spec.pin for spec in REPOSITORIES]
    if any(re.fullmatch(r"[0-9a-f]{40}", pin) is None for pin in pins):
        raise RuntimeError("every frozen repository pin must be exactly 40 hex digits")
    if len(set(pins)) != len(pins):
        raise RuntimeError("frozen repository pins must be unique")


def require_expected_feasibility(
    pool_counts: Mapping[str, int], selected_identity_sha256: str
) -> None:
    if dict(pool_counts) != EXPECTED_ELIGIBLE_POOL_COUNTS:
        raise RuntimeError(
            "final E4e eligible pools differ from the pre-freeze feasibility scan"
        )
    if selected_identity_sha256 != EXPECTED_SELECTED_IDENTITY_SHA256:
        raise RuntimeError(
            "final E4e selected identities differ from the pre-freeze feasibility scan"
        )


def git_environment_evidence(repo: Path) -> dict[str, Any]:
    version = str(_git(repo, ["--version"], text=True)).strip()
    if version != EXPECTED_GIT_VERSION:
        raise RuntimeError(
            f"frozen Git version mismatch: expected {EXPECTED_GIT_VERSION!r}, "
            f"got {version!r}"
        )
    config_keys = (
        "diff.external",
        "diff.algorithm",
        "diff.indentHeuristic",
        "diff.interHunkContext",
        "core.attributesFile",
        "core.autocrlf",
    )
    config: dict[str, str] = {}
    for key in config_keys:
        completed = subprocess.run(
            [
                "git",
                "-c",
                "core.attributesFile=/dev/null",
                "-C",
                str(repo),
                "config",
                "--local",
                "--get",
                key,
            ],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=_controlled_git_env(),
        )
        if completed.returncode not in (0, 1):
            raise RuntimeError(f"failed to inspect Git config {key}")
        value = completed.stdout.strip() if completed.returncode == 0 else "<unset>"
        if key == "core.autocrlf":
            if value not in {"<unset>", "false"}:
                raise RuntimeError("core.autocrlf must be unset or false")
        elif value != "<unset>":
            raise RuntimeError(f"frozen Git config requires {key} to be unset")
        config[key] = value
    return {
        "version": version,
        "process_environment": {
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_ATTR_NOSYSTEM": "1",
            "GIT_NO_REPLACE_OBJECTS": "1",
            "LC_ALL": "C",
            "LANG": "C",
        },
        "removed_inherited_overrides": [
            *GIT_INHERITED_OVERRIDE_NAMES,
            *[f"{prefix}*" for prefix in GIT_INHERITED_OVERRIDE_PREFIXES],
        ],
        "command_line_config": {
            "core.attributesFile": "/dev/null",
            "diff.interHunkContext": "0",
        },
        "config": config,
        "diff_controls": [
            "--no-renames",
            "--no-ext-diff",
            "--no-textconv",
            "--diff-algorithm=myers",
            "--indent-heuristic",
            "-U0",
        ],
    }


def require_isolated_checkout(repo: Path, pin: str) -> dict[str, Any]:
    """Require a pinned, clean checkout with no history or attribute overlays."""

    head = str(_git(repo, ["rev-parse", "HEAD"], text=True)).strip()
    if head != pin:
        raise RuntimeError("frozen checkout HEAD must equal the pinned commit")
    status = str(
        _git(
            repo,
            ["status", "--porcelain=v1", "--untracked-files=all"],
            text=True,
        )
    )
    if status:
        raise RuntimeError("frozen checkout must have no tracked or untracked changes")
    info_attributes = Path(
        str(
            _git(
                repo,
                [
                    "rev-parse",
                    "--path-format=absolute",
                    "--git-path",
                    "info/attributes",
                ],
                text=True,
            )
        ).strip()
    )
    if info_attributes.exists():
        raise RuntimeError("frozen checkout must not contain .git/info/attributes")
    grafts_path = Path(
        str(
            _git(
                repo,
                ["rev-parse", "--path-format=absolute", "--git-path", "info/grafts"],
                text=True,
            )
        ).strip()
    )
    shallow_path = Path(
        str(
            _git(
                repo,
                ["rev-parse", "--path-format=absolute", "--git-path", "shallow"],
                text=True,
            )
        ).strip()
    )
    replace_refs = str(
        _git(repo, ["for-each-ref", "--format=%(refname)", "refs/replace"], text=True)
    ).splitlines()
    if grafts_path.exists() or shallow_path.exists() or replace_refs:
        raise RuntimeError("frozen checkout must not contain history overlays")
    return {
        "head": head,
        "head_equals_pin": True,
        "porcelain_status_empty_including_untracked": True,
        "info_attributes_absent": True,
        "grafts_absent": True,
        "shallow_boundary_absent": True,
        "replace_refs_absent": True,
    }


def verify_repository(repo: Path, spec: RepositorySpec) -> dict[str, Any]:
    if not (repo / ".git").exists():
        raise RuntimeError(f"not a non-bare Git checkout: {repo}")
    remote = str(_git(repo, ["remote", "get-url", "origin"], text=True)).strip()
    if _normalized_remote(remote) != _normalized_remote(spec.remote):
        raise RuntimeError(f"{spec.stratum}: origin is not the frozen official remote")
    resolved = str(
        _git(repo, ["rev-parse", "--verify", f"{spec.pin}^{{commit}}"], text=True)
    ).strip()
    if resolved != spec.pin:
        raise RuntimeError(f"{spec.stratum}: frozen pin does not resolve exactly")
    checkout = require_isolated_checkout(repo, spec.pin)
    git_environment = git_environment_evidence(repo)
    license_bytes = _git(repo, ["show", f"{spec.pin}:{spec.license_path}"])
    assert isinstance(license_bytes, bytes)
    if (
        len(license_bytes) != spec.license_bytes
        or sha256_bytes(license_bytes) != spec.license_sha256
    ):
        raise RuntimeError(f"{spec.stratum}: frozen license evidence mismatch")
    commits = str(
        _git(
            repo,
            [
                "rev-list",
                "--first-parent",
                "--no-merges",
                f"--max-count={HISTORY_LIMIT}",
                spec.pin,
            ],
            text=True,
        )
    ).splitlines()
    require_exact_history(commits, stratum=spec.stratum)
    if commits[0] != spec.pin:
        raise RuntimeError(f"{spec.stratum}: frozen history traversal failed")
    return {
        "stratum": spec.stratum,
        "official_remote": spec.remote,
        "observed_origin": remote,
        "pin": spec.pin,
        "resolved_pin": resolved,
        "checkout": checkout,
        "allowed_root": f"{spec.allowed_root}/**/*.py",
        "history_limit": HISTORY_LIMIT,
        "traversed_commits": len(commits),
        "history_order_sha256": canonical_sha256(commits),
        "git_environment": git_environment,
        "license": {
            "spdx": spec.license_name,
            "path": spec.license_path,
            "bytes": len(license_bytes),
            "sha256": sha256_bytes(license_bytes),
        },
    }


def _name_status_paths(
    repo: Path, parent: str, child: str, allowed_root: str
) -> list[tuple[str, str]]:
    raw = _git(
        repo,
        [
            "diff",
            "--name-status",
            "-z",
            "--no-renames",
            "--no-ext-diff",
            "--no-textconv",
            "--diff-algorithm=myers",
            "--indent-heuristic",
            parent,
            child,
            "--",
            allowed_root,
        ],
    )
    assert isinstance(raw, bytes)
    fields = raw.split(b"\0")
    if fields and fields[-1] == b"":
        fields.pop()
    if len(fields) % 2:
        raise RuntimeError("unexpected NUL-delimited git name-status output")
    output = []
    for status, encoded_path in zip(fields[0::2], fields[1::2], strict=True):
        output.append(
            (
                status.decode("ascii", errors="strict"),
                encoded_path.decode("utf-8", errors="strict"),
            )
        )
    return output


def _modified_paths(
    repo: Path, parent: str, child: str, allowed_root: str
) -> list[str]:
    """Compatibility helper returning only frozen-status ``M`` paths."""

    return [
        path
        for status, path in _name_status_paths(repo, parent, child, allowed_root)
        if status == "M"
    ]


def _allowed_python_path(path: str, allowed_root: str) -> bool:
    pure = PurePosixPath(path)
    root = PurePosixPath(allowed_root)
    return (
        pure.suffix == ".py"
        and ".." not in pure.parts
        and len(pure.parts) > len(root.parts)
        and pure.parts[: len(root.parts)] == root.parts
    )


def _blob(repo: Path, commit: str, path: str) -> tuple[str, bytes, str]:
    blob_oid = str(_git(repo, ["rev-parse", f"{commit}:{path}"], text=True)).strip()
    mode_type = (
        str(_git(repo, ["ls-tree", commit, "--", path], text=True))
        .strip()
        .split(maxsplit=2)
    )
    if len(mode_type) != 3:
        raise RuntimeError(f"missing tracked path {commit}:{path}")
    mode, object_type = mode_type[0], mode_type[1]
    if object_type != "blob" or mode not in {"100644", "100755"}:
        raise CandidateReject("non-regular-or-symlink")
    value = _git(repo, ["show", f"{commit}:{path}"])
    assert isinstance(value, bytes)
    return blob_oid, value, mode


def _first_hunk(repo: Path, parent: str, child: str, path: str) -> dict[str, int]:
    raw = _git(
        repo,
        [
            "diff",
            "-U0",
            "--no-renames",
            "--no-ext-diff",
            "--no-textconv",
            "--diff-algorithm=myers",
            "--indent-heuristic",
            parent,
            child,
            "--",
            path,
        ],
    )
    assert isinstance(raw, bytes)
    try:
        decoded = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as error:
        raise CandidateReject("non-utf8-diff") from error
    match = HUNK_HEADER_RE.search(decoded)
    if match is None:
        raise CandidateReject("no-hunk")
    old_start = int(match.group(1))
    old_count = int(match.group(2) or 1)
    new_start = int(match.group(3))
    new_count = int(match.group(4) or 1)
    return {
        "old_start_line": old_start,
        "old_line_count": old_count,
        "new_start_line": new_start,
        "new_line_count": new_count,
        "hunk_ordinal": 1,
    }


def _line_offsets(text: str) -> list[int]:
    offsets = [0]
    cursor = 0
    for line in text.splitlines(keepends=True):
        cursor += len(line)
        offsets.append(cursor)
    if cursor < len(text):
        offsets.append(len(text))
    return offsets


def _partition(text: str, start: int, count: int) -> tuple[str, str, str, int, int]:
    offsets = _line_offsets(text)
    line_count = len(offsets) - 1
    start_index = start if count == 0 else start - 1
    if not 0 <= start_index <= line_count or start_index + count > line_count:
        raise CandidateReject("hunk-lines-outside-file")
    begin = offsets[start_index]
    end = offsets[start_index + count]
    return text[:begin], text[begin:end], text[end:], begin, end


def _encode(tokenizer: Any, text: str) -> list[int]:
    values = tokenizer.encode(text, add_special_tokens=False)
    if hasattr(values, "tolist"):
        values = values.tolist()
    return [int(value) for value in values]


def _encode_with_offsets(
    tokenizer: Any, text: str
) -> tuple[list[int], list[tuple[int, int]]]:
    if getattr(tokenizer, "is_fast", False) is not True:
        raise RuntimeError("E4e requires the pinned fast tokenizer offset mapping")
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_attention_mask=False,
        return_offsets_mapping=True,
    )
    values = [int(value) for value in encoded["input_ids"]]
    offsets = [tuple(int(part) for part in pair) for pair in encoded["offset_mapping"]]
    if values != _encode(tokenizer, text) or len(values) != len(offsets):
        raise CandidateReject("full-file-offset-id-mismatch")
    previous_start = 0
    previous_end = 0
    for start, end in offsets:
        if (
            start < previous_start
            or end < previous_end
            or not 0 <= start < end <= len(text)
        ):
            raise CandidateReject("invalid-full-file-offset-mapping")
        previous_start, previous_end = start, end
    return values, offsets


def _longest_common_token_prefix(
    old_ids: Sequence[int], new_ids: Sequence[int]
) -> int:
    limit = min(len(old_ids), len(new_ids))
    index = 0
    while index < limit and old_ids[index] == new_ids[index]:
        index += 1
    if index == limit:
        raise CandidateReject("no-token-level-divergence")
    return index


def _overlaps(interval: tuple[int, int], begin: int, end: int) -> bool:
    start, stop = interval
    return stop > begin and start < end


def _count_occurrences(haystack: Sequence[int], needle: Sequence[int]) -> int:
    if not needle or len(needle) > len(haystack):
        return 0
    first = needle[0]
    return sum(
        1
        for index in range(len(haystack) - len(needle) + 1)
        if haystack[index] == first
        and list(haystack[index : index + len(needle)]) == list(needle)
    )


def selection_score(
    *, repo: str, child: str, parent: str, path: str, hunk_ordinal: int
) -> str:
    payload = (
        SELECTION_DOMAIN
        + repo.encode("utf-8")
        + b"\0"
        + child.encode("ascii")
        + b"\0"
        + parent.encode("ascii")
        + b"\0"
        + path.encode("utf-8")
        + b"\0"
        + str(hunk_ordinal).encode("ascii")
    )
    return sha256_bytes(payload)


def build_candidate(
    *,
    tokenizer: Any,
    spec: RepositorySpec,
    child: str,
    parent: str,
    path: str,
    child_timestamp: int,
    old_blob_oid: str,
    old_bytes: bytes,
    old_mode: str,
    new_blob_oid: str,
    new_bytes: bytes,
    new_mode: str,
    hunk: Mapping[str, int],
) -> dict[str, Any]:
    try:
        old_text = old_bytes.decode("utf-8", errors="strict")
        new_text = new_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError as error:
        raise CandidateReject("non-utf8") from error
    old_prefix, _, _, old_char, old_hunk_end = _partition(
        old_text, int(hunk["old_start_line"]), int(hunk["old_line_count"])
    )
    new_prefix, new_hunk, _, new_char, new_hunk_end = _partition(
        new_text, int(hunk["new_start_line"]), int(hunk["new_line_count"])
    )
    if int(hunk["new_line_count"]) == 0 or not new_hunk:
        raise CandidateReject("pure-deletion")
    if old_prefix != new_prefix:
        raise CandidateReject("first-hunk-text-prefix-mismatch")

    old_ids, old_offsets = _encode_with_offsets(tokenizer, old_text)
    new_ids, new_offsets = _encode_with_offsets(tokenizer, new_text)
    edit_token = _longest_common_token_prefix(old_ids, new_ids)
    if edit_token < L_TOKENS:
        raise CandidateReject("insufficient-pre-edit-tokens")
    if len(old_ids) - edit_token < B_TOKENS:
        raise CandidateReject("insufficient-old-post-boundary-tokens")
    if len(new_ids) - edit_token < B_TOKENS:
        raise CandidateReject("insufficient-new-continuation-tokens")
    a_old = old_ids[edit_token - L_TOKENS : edit_token]
    a_new = new_ids[edit_token - L_TOKENS : edit_token]
    if a_old != a_new:
        raise CandidateReject("copied-span-mismatch")
    continuation = new_ids[edit_token : edit_token + B_TOKENS]
    continuation_offsets = new_offsets[edit_token : edit_token + B_TOKENS]
    if not continuation_offsets or not _overlaps(
        continuation_offsets[0], new_char, new_hunk_end
    ):
        raise CandidateReject("first-divergent-token-does-not-overlap-new-hunk")
    changed_coverage = sum(
        _overlaps(interval, new_char, new_hunk_end)
        for interval in continuation_offsets
    )
    if changed_coverage < MIN_CHANGED_TOKENS:
        raise CandidateReject("new-hunk-overlap-below-eight")
    old_hunk_ids = [
        value
        for value, interval in zip(old_ids, old_offsets, strict=True)
        if _overlaps(interval, old_char, old_hunk_end)
    ]
    new_hunk_ids = [
        value
        for value, interval in zip(new_ids, new_offsets, strict=True)
        if _overlaps(interval, new_char, new_hunk_end)
    ]

    source_header = _encode(tokenizer, SOURCE_HEADER)
    target_header = _encode(tokenizer, TARGET_HEADER)
    window_tokens = N_TOKENS - len(source_header) - len(target_header)
    if window_tokens <= 0 or len(old_ids) < window_tokens:
        raise CandidateReject("old-file-shorter-than-window")
    w0 = min(max(edit_token - 1024, 0), len(old_ids) - window_tokens)
    old_window = old_ids[w0 : w0 + window_tokens]
    prefix = source_header + old_window + target_header
    source_start = len(source_header) + (edit_token - L_TOKENS - w0)
    if len(prefix) != N_TOKENS:
        raise CandidateReject("prefix-length-mismatch")
    if source_start - len(source_header) < MIN_SOURCE_PREFIX:
        raise CandidateReject("insufficient-source-prefix-inside-window")
    if source_start < len(source_header) or source_start + L_TOKENS > (
        len(source_header) + len(old_window)
    ):
        raise CandidateReject("source-span-outside-old-window")
    if prefix[source_start : source_start + L_TOKENS] != a_old:
        raise CandidateReject("source-span-placement-mismatch")
    occurrence_count = _count_occurrences(prefix, a_old)
    if occurrence_count != 1:
        raise CandidateReject("copied-span-not-unique-in-prefix")
    special_ids = {int(value) for value in getattr(tokenizer, "all_special_ids", [])}
    if (
        special_ids.intersection(prefix)
        or special_ids.intersection(a_old)
        or special_ids.intersection(continuation)
    ):
        raise CandidateReject("special-token-present")

    identity = {
        "repo": spec.stratum,
        "child": child,
        "parent": parent,
        "path": path,
        "hunk_ordinal": int(hunk["hunk_ordinal"]),
    }
    score = selection_score(**identity)
    old_byte_offset = len(old_text[:old_char].encode("utf-8"))
    old_end_byte_offset = len(old_text[:old_hunk_end].encode("utf-8"))
    new_byte_offset = len(new_text[:new_char].encode("utf-8"))
    new_end_byte_offset = len(new_text[:new_hunk_end].encode("utf-8"))
    record: dict[str, Any] = {
        "identity": identity,
        "selection_score": score,
        "commit_timestamp_unix": child_timestamp,
        "path": path,
        "blobs": {
            "before": {
                "oid": old_blob_oid,
                "mode": old_mode,
                "bytes": len(old_bytes),
                "sha256": sha256_bytes(old_bytes),
            },
            "after": {
                "oid": new_blob_oid,
                "mode": new_mode,
                "bytes": len(new_bytes),
                "sha256": sha256_bytes(new_bytes),
            },
        },
        "hunk": {
            **{key: int(value) for key, value in hunk.items()},
            "old_edit_start_char": old_char,
            "old_edit_end_char": old_hunk_end,
            "new_edit_start_char": new_char,
            "new_edit_end_char": new_hunk_end,
            "old_edit_start_utf8_byte": old_byte_offset,
            "old_edit_end_utf8_byte": old_end_byte_offset,
            "new_edit_start_utf8_byte": new_byte_offset,
            "new_edit_end_utf8_byte": new_end_byte_offset,
        },
        "token_geometry": {
            "old_token_count": len(old_ids),
            "new_token_count": len(new_ids),
            "old_edit_start_token": edit_token,
            "new_edit_start_token": edit_token,
            "old_window_start_token": w0,
            "old_window_tokens": window_tokens,
            "source_start": source_start,
            "target_start": N_TOKENS,
            "n": N_TOKENS,
            "l": L_TOKENS,
            "b": B_TOKENS,
            "new_hunk_overlap_token_count": len(new_hunk_ids),
            "new_hunk_overlap_tokens_in_first_b": changed_coverage,
            "maximum_model_input_position_id": N_TOKENS
            + L_TOKENS
            + B_TOKENS
            - 2,
            "maximum_predicted_position_id": N_TOKENS
            + L_TOKENS
            + B_TOKENS
            - 1,
        },
        "token_hashes": {
            "source_header": token_hash(source_header),
            "target_header": token_hash(target_header),
            "old_window": token_hash(old_window),
            "A": token_hash(a_old),
            "B": token_hash(continuation),
            "prefix": token_hash(prefix),
            "old_full_file": token_hash(old_ids),
            "new_full_file": token_hash(new_ids),
            "old_hunk": token_hash(old_hunk_ids),
            "new_hunk": token_hash(new_hunk_ids),
            "old_full_file_offsets": canonical_sha256(old_offsets),
            "new_full_file_offsets": canonical_sha256(new_offsets),
        },
        "checks": {
            "full_file_fast_offset_mappings_valid": True,
            "edit_boundary_is_first_token_divergence": True,
            "first_divergent_token_overlaps_new_hunk": True,
            "copied_span_equal": True,
            "copied_span_unique_in_prefix": True,
            "copied_span_occurrences_in_prefix": occurrence_count,
            "source_span_wholly_inside_old_window": True,
            "source_prefix_tokens_inside_window": source_start - len(source_header),
            "at_least_eight_B_tokens_overlap_new_hunk": True,
            "no_special_tokens": True,
        },
    }
    record["candidate_record_sha256"] = canonical_sha256(record)
    return record


def inspect_repository(
    repo: Path,
    spec: RepositorySpec,
    tokenizer: Any,
    *,
    verified_evidence: Mapping[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    evidence = (
        dict(verified_evidence)
        if verified_evidence is not None
        else verify_repository(repo, spec)
    )
    commits = str(
        _git(
            repo,
            [
                "rev-list",
                "--first-parent",
                "--no-merges",
                f"--max-count={HISTORY_LIMIT}",
                spec.pin,
            ],
            text=True,
        )
    ).splitlines()
    require_exact_history(commits, stratum=spec.stratum)
    counters: Counter[str] = Counter()
    eligible: list[dict[str, Any]] = []
    for child in commits:
        counters["commits_traversed"] += 1
        try:
            parent = str(_git(repo, ["rev-parse", f"{child}^"], text=True)).strip()
        except subprocess.CalledProcessError:
            counters["commits_without_parent"] += 1
            continue
        child_timestamp = int(
            str(_git(repo, ["show", "-s", "--format=%ct", child], text=True)).strip()
        )
        status_paths = _name_status_paths(repo, parent, child, spec.allowed_root)
        counters["all_status_paths_under_root"] += len(status_paths)
        for status, path in status_paths:
            counters[f"status_{status}"] += 1
            if status != "M":
                counters[f"reject_status_{status}"] += 1
                continue
            counters["modified_status_paths_under_root"] += 1
            counters["modified_files_inspected"] += 1
            if not _allowed_python_path(path, spec.allowed_root):
                counters["reject_not_production_python_path"] += 1
                continue
            counters["production_python_paths"] += 1
            try:
                old_oid, old_bytes, old_mode = _blob(repo, parent, path)
                new_oid, new_bytes, new_mode = _blob(repo, child, path)
            except ValueError as error:
                counters[candidate_rejection_counter_key(error)] += 1
                continue
            try:
                hunk = _first_hunk(repo, parent, child, path)
                candidate = build_candidate(
                    tokenizer=tokenizer,
                    spec=spec,
                    child=child,
                    parent=parent,
                    path=path,
                    child_timestamp=child_timestamp,
                    old_blob_oid=old_oid,
                    old_bytes=old_bytes,
                    old_mode=old_mode,
                    new_blob_oid=new_oid,
                    new_bytes=new_bytes,
                    new_mode=new_mode,
                    hunk=hunk,
                )
            except ValueError as error:
                counters[candidate_rejection_counter_key(error)] += 1
                continue
            counters["fully_eligible_candidates"] += 1
            eligible.append(candidate)
    eligible.sort(
        key=lambda record: (
            record["selection_score"],
            tuple(record["identity"].values()),
        )
    )
    pool_records = [
        {
            **record["identity"],
            "selection_score": record["selection_score"],
            "candidate_record_sha256": record["candidate_record_sha256"],
        }
        for record in eligible
    ]
    pool = {
        "fully_eligible_count": len(eligible),
        "ordered_candidate_digests": pool_records,
        "canonical_sha256": canonical_sha256(pool_records),
    }
    return (
        eligible,
        dict(sorted(counters.items())),
        {**evidence, "candidate_pool": pool},
    )


def select_candidates(
    pools: Mapping[str, Sequence[dict[str, Any]]],
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    global_a: set[str] = set()
    global_b: set[str] = set()
    for spec in REPOSITORIES:
        commit_counts: Counter[str] = Counter()
        path_counts: Counter[str] = Counter()
        repo_selected: list[dict[str, Any]] = []
        for candidate in pools[spec.stratum]:
            identity = candidate["identity"]
            a_hash = candidate["token_hashes"]["A"]
            b_hash = candidate["token_hashes"]["B"]
            if commit_counts[identity["child"]] >= 1:
                continue
            if path_counts[identity["path"]] >= MAX_CASES_PER_PATH:
                continue
            if a_hash in global_a or b_hash in global_b:
                continue
            chosen = dict(candidate)
            chosen["repository_rank"] = len(repo_selected)
            chosen["global_index"] = len(selected)
            chosen["case_id"] = (
                f"{spec.stratum}-{len(repo_selected):02d}-{candidate['selection_score'][:12]}"
            )
            chosen["selection_checks"] = {
                "one_case_per_commit": True,
                "at_most_three_cases_per_path": True,
                "A_hash_globally_unique": True,
                "B_hash_globally_unique": True,
            }
            repo_selected.append(chosen)
            selected.append(chosen)
            commit_counts[identity["child"]] += 1
            path_counts[identity["path"]] += 1
            global_a.add(a_hash)
            global_b.add(b_hash)
            if len(repo_selected) == CASES_PER_REPOSITORY:
                break
        if len(repo_selected) != CASES_PER_REPOSITORY:
            raise RuntimeError(
                f"{spec.stratum} yielded {len(repo_selected)} cases, not ten; abort E4e"
            )
    if len(selected) != 30:
        raise AssertionError("E4e selection must contain exactly thirty cases")
    return selected


def tokenizer_evidence(tokenizer: Any, model_path: Path) -> dict[str, Any]:
    file_names = (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "merges.txt",
        "vocab.json",
    )
    files = []
    for name in file_names:
        path = model_path / name
        if path.is_file():
            files.append(
                {
                    "path": name,
                    "bytes": path.stat().st_size,
                    "sha256": canonicalized_sha256_file(path),
                }
            )
    if not files:
        raise RuntimeError("no tokenizer files found under frozen model path")
    return {
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "class": type(tokenizer).__name__,
        "is_fast": getattr(tokenizer, "is_fast", False) is True,
        "add_special_tokens": False,
        "boundary_mapping": "full-file fast-tokenizer character offsets",
        "all_special_id_count": len(tokenizer.all_special_ids),
        "all_special_ids_sha256": token_hash(
            sorted(int(value) for value in tokenizer.all_special_ids)
        ),
        "source_header_token_count": len(_encode(tokenizer, SOURCE_HEADER)),
        "target_header_token_count": len(_encode(tokenizer, TARGET_HEADER)),
        "source_header_utf8_sha256": sha256_bytes(SOURCE_HEADER.encode("utf-8")),
        "target_header_utf8_sha256": sha256_bytes(TARGET_HEADER.encode("utf-8")),
        "files": files,
    }


def verify_frozen_tokenizer_checkpoint(
    model_path: Path,
    model_manifest_path: Path = PROJECT_ROOT
    / "results/environment/remote/model_manifest_smollm2_1.7b.json",
) -> None:
    """Bind tokenizer construction to the existing full-checkpoint evidence."""

    payload = json.loads(model_manifest_path.read_text(encoding="utf-8"))
    if (
        payload.get("model_id") != MODEL_ID
        or payload.get("tokenizer_id") != MODEL_ID
        or payload.get("model_revision") != MODEL_REVISION
        or payload.get("tokenizer_revision") != MODEL_REVISION
    ):
        raise RuntimeError("SmolLM2 checkpoint evidence names the wrong tokenizer")
    by_name = {record["path"]: record for record in payload.get("files", [])}
    required = {
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "merges.txt",
        "vocab.json",
    }
    if not required.issubset(by_name):
        raise RuntimeError("SmolLM2 checkpoint evidence lacks tokenizer files")
    for name in sorted(required):
        path = model_path / name
        evidence = by_name[name]
        if (
            not path.is_file()
            or path.stat().st_size != int(evidence["size_bytes"])
            or canonicalized_sha256_file(path) != evidence["sha256"]
        ):
            raise RuntimeError(f"frozen SmolLM2 tokenizer file mismatch: {name}")


def build_manifest(
    *,
    tokenizer: Any,
    model_path: Path,
    repository_roots: Mapping[str, Path],
    builder_sha256: str,
) -> dict[str, Any]:
    if canonicalized_sha256_file(PROTOCOL_PATH) != PROTOCOL_SHA256:
        raise RuntimeError("E4e protocol file differs from its frozen hash")
    if builder_sha256 != canonicalized_sha256_file(Path(__file__)):
        raise RuntimeError("declared E4e builder hash differs from executing builder")
    verify_frozen_tokenizer_checkpoint(model_path)
    runtime = pinned_runtime_evidence()
    require_valid_repository_pins()
    verified_repositories: dict[str, dict[str, Any]] = {}
    for spec in REPOSITORIES:
        if spec.stratum not in repository_roots:
            raise KeyError(f"missing checkout for {spec.stratum}")
        verified_repositories[spec.stratum] = verify_repository(
            repository_roots[spec.stratum], spec
        )
    pools: dict[str, list[dict[str, Any]]] = {}
    repository_records = []
    filter_log = {}
    for spec in REPOSITORIES:
        pool, counts, evidence = inspect_repository(
            repository_roots[spec.stratum],
            spec,
            tokenizer,
            verified_evidence=verified_repositories[spec.stratum],
        )
        pools[spec.stratum] = pool
        filter_log[spec.stratum] = counts
        repository_records.append(evidence)
    selected = select_candidates(pools)
    observed_pool_counts = {name: len(pool) for name, pool in pools.items()}
    selected_identity_sha256 = canonical_sha256(
        [record["identity"] for record in selected]
    )
    require_expected_feasibility(observed_pool_counts, selected_identity_sha256)
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "frozen_before_e4e_model_forward",
        "protocol": {
            "path": repository_relative(PROTOCOL_PATH),
            "version": PROTOCOL_VERSION,
            "sha256": PROTOCOL_SHA256,
        },
        "builder": {
            "path": "scripts/prepare_e4e_code_diff.py",
            "sha256": builder_sha256,
            "python": sys.version.replace("\n", " "),
            "runtime": runtime,
            "model_forward_executed": False,
        },
        "model": {
            "id": MODEL_ID,
            "revision": MODEL_REVISION,
            "dtype": "bfloat16",
            "attention_implementation": "eager",
        },
        "tokenizer": tokenizer_evidence(tokenizer, model_path),
        "geometry": {
            "n": N_TOKENS,
            "l": L_TOKENS,
            "b": B_TOKENS,
            "maximum_model_input_position_id": 2622,
            "maximum_predicted_position_id": 2623,
        },
        "repositories": repository_records,
        "filter_count_log": filter_log,
        "selection": {
            "score_domain": "e4e-code-diff-replay-v1\\0",
            "sort": "selection_score ascending, then displayed identity tuple",
            "cases_per_repository": CASES_PER_REPOSITORY,
            "maximum_cases_per_commit": 1,
            "maximum_cases_per_path": MAX_CASES_PER_PATH,
            "global_A_hashes_unique": True,
            "global_B_hashes_unique": True,
            "pre_freeze_eligible_pool_counts": EXPECTED_ELIGIBLE_POOL_COUNTS,
            "selected_identity_sha256": selected_identity_sha256,
        },
        "samples": selected,
        "assertions": {
            "sample_count_30": len(selected) == 30,
            "repository_counts_10_each": dict(
                Counter(record["identity"]["repo"] for record in selected)
            ),
            "A_hashes_unique": len({record["token_hashes"]["A"] for record in selected})
            == 30,
            "B_hashes_unique": len({record["token_hashes"]["B"] for record in selected})
            == 30,
            "contains_decoded_text": False,
            "contains_token_id_arrays": False,
        },
        "privacy": {
            "contains_source_code_text": False,
            "contains_decoded_prompt": False,
            "contains_token_id_arrays": False,
            "contains_commit_message_or_author_identity": False,
        },
    }
    payload["canonical_payload_sha256_without_this_field"] = canonical_sha256(payload)
    return payload


def reconstruct_selected_sample(
    *,
    tokenizer: Any,
    repo: Path,
    spec: RepositorySpec,
    sample: Mapping[str, Any],
) -> dict[str, tuple[int, ...]]:
    """Rebuild one selected case and verify every byte/token/hash declaration."""

    identity = sample.get("identity")
    if not isinstance(identity, Mapping) or identity.get("repo") != spec.stratum:
        raise RuntimeError("sample repository identity differs from frozen stratum")
    child = str(identity["child"])
    parent = str(identity["parent"])
    path = str(identity["path"])
    observed_parent = str(_git(repo, ["rev-parse", f"{child}^"], text=True)).strip()
    if observed_parent != parent:
        raise RuntimeError("sample parent is not the child's first parent")
    old_oid, old_bytes, old_mode = _blob(repo, parent, path)
    new_oid, new_bytes, new_mode = _blob(repo, child, path)
    hunk = _first_hunk(repo, parent, child, path)
    timestamp = int(
        str(_git(repo, ["show", "-s", "--format=%ct", child], text=True)).strip()
    )
    rebuilt_candidate = build_candidate(
        tokenizer=tokenizer,
        spec=spec,
        child=child,
        parent=parent,
        path=path,
        child_timestamp=timestamp,
        old_blob_oid=old_oid,
        old_bytes=old_bytes,
        old_mode=old_mode,
        new_blob_oid=new_oid,
        new_bytes=new_bytes,
        new_mode=new_mode,
        hunk=hunk,
    )
    for key, value in rebuilt_candidate.items():
        if sample.get(key) != value:
            raise RuntimeError(f"sample reconstruction mismatch for {key}")

    old_text = old_bytes.decode("utf-8", errors="strict")
    new_text = new_bytes.decode("utf-8", errors="strict")
    old_ids, _ = _encode_with_offsets(tokenizer, old_text)
    new_ids, _ = _encode_with_offsets(tokenizer, new_text)
    edit_token = _longest_common_token_prefix(old_ids, new_ids)
    geometry = sample["token_geometry"]
    if (
        geometry["old_edit_start_token"] != edit_token
        or geometry["new_edit_start_token"] != edit_token
    ):
        raise RuntimeError("rebuilt token-divergence boundary differs")
    w0 = int(geometry["old_window_start_token"])
    window_tokens = int(geometry["old_window_tokens"])
    source_header = _encode(tokenizer, SOURCE_HEADER)
    target_header = _encode(tokenizer, TARGET_HEADER)
    old_window = old_ids[w0 : w0 + window_tokens]
    prefix = source_header + old_window + target_header
    span = old_ids[edit_token - L_TOKENS : edit_token]
    continuation = new_ids[edit_token : edit_token + B_TOKENS]
    values = {
        "prefix": tuple(prefix),
        "A": tuple(span),
        "B": tuple(continuation),
        "old_window": tuple(old_window),
        "source_header": tuple(source_header),
        "target_header": tuple(target_header),
    }
    expected_hash_names = {
        "prefix": "prefix",
        "A": "A",
        "B": "B",
        "old_window": "old_window",
        "source_header": "source_header",
        "target_header": "target_header",
    }
    for name, hash_name in expected_hash_names.items():
        if token_hash(values[name]) != sample["token_hashes"][hash_name]:
            raise RuntimeError(f"rebuilt {name} token hash mismatch")
    source_start = int(geometry["source_start"])
    if values["prefix"][source_start : source_start + L_TOKENS] != values["A"]:
        raise RuntimeError("rebuilt source span is not at the declared address")
    if len(values["prefix"]) != N_TOKENS or len(values["A"]) != L_TOKENS:
        raise RuntimeError("rebuilt prefix/span length differs from frozen geometry")
    if len(values["B"]) != B_TOKENS:
        raise RuntimeError("rebuilt continuation length differs from frozen geometry")
    return values


def _resolve(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def require_exact_output_path(path: Path) -> Path:
    expected = (PROJECT_ROOT / DEFAULT_OUTPUT).resolve()
    if path.resolve() != expected:
        raise RuntimeError("E4e sample manifest must use the frozen output path")
    return expected


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-root", type=Path, default=Path("artifacts/models/smollm2-1.7b-base")
    )
    parser.add_argument("--flask-root", type=Path, required=True)
    parser.add_argument("--requests-root", type=Path, required=True)
    parser.add_argument("--httpx-root", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_root = _resolve(args.model_root)
    model_path = model_root / MODEL_REVISION
    output = require_exact_output_path(_resolve(args.output))
    if output.exists():
        raise FileExistsError(f"refusing to replace frozen E4e manifest: {output}")
    from transformers import AutoTokenizer  # pylint: disable=import-outside-toplevel

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    manifest = build_manifest(
        tokenizer=tokenizer,
        model_path=model_path,
        repository_roots={
            "flask": _resolve(args.flask_root),
            "requests": _resolve(args.requests_root),
            "httpx": _resolve(args.httpx_root),
        },
        builder_sha256=canonicalized_sha256_file(Path(__file__)),
    )
    atomic_create_bytes(output, json_bytes(manifest))
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "samples": len(manifest["samples"]),
                "output": repository_relative(output),
                "file_sha256": canonicalized_sha256_file(output),
                "canonical_sha256": manifest[
                    "canonical_payload_sha256_without_this_field"
                ],
                "model_forward_executed": False,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
