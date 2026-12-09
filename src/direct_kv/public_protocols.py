"""Public-to-canonical protocol identity bridge for public artifacts.

Canonical execution manifests retain the SHA-256 identity of the protocol
bytes used for the original frozen run.  A compact public artifact may
replace machine- or repository-administration-bearing protocol text with a
public scientific summary.  This module verifies the public bytes while
returning the immutable canonical identity needed to interpret old evidence.

The bridge does not claim that a public summary is byte-equivalent to the
canonical protocol, and it never requires canonical protocol bytes to be
present in a public archive.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BINDINGS_PATH = (
    PROJECT_ROOT / "experiments" / "public" / "PROTOCOL_BINDINGS.json"
)
DEFAULT_SOURCE_CROSSWALK_PATH = PROJECT_ROOT / "SOURCE_CROSSWALK.csv"
SCHEMA_VERSION = "public-protocol-bindings-v1"
SHA256_LENGTH = 64


class ProtocolBindingError(RuntimeError):
    """Raised when protocol-binding metadata or public bytes are invalid."""


@dataclass(frozen=True)
class ProtocolIdentity:
    """Repository-relative path and immutable SHA-256 identity."""

    path: str
    sha256: str


@dataclass(frozen=True)
class ProtocolBinding:
    """One public document bound to canonical evidence."""

    binding_id: str
    audit_id: str
    canonical: ProtocolIdentity
    public: ProtocolIdentity


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ProtocolBindingError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _load_json_object(path: Path) -> Mapping[str, Any]:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_pairs,
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ProtocolBindingError(f"cannot read protocol bindings: {path}") from error
    if not isinstance(value, Mapping):
        raise ProtocolBindingError("protocol bindings must be a JSON object")
    return value


def _require_exact_keys(
    value: Mapping[str, Any], expected: set[str], *, name: str
) -> None:
    observed = set(value)
    if observed != expected:
        raise ProtocolBindingError(
            f"{name} keys differ: expected {sorted(expected)}, got {sorted(observed)}"
        )


def _require_sha256(value: Any, *, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != SHA256_LENGTH
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ProtocolBindingError(f"{name} is not a lowercase SHA-256 digest")
    return value


def _require_relative_path(value: Any, *, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ProtocolBindingError(f"{name} must be a nonempty path string")
    if "\\" in value:
        raise ProtocolBindingError(f"{name} must use POSIX separators")
    parsed = PurePosixPath(value)
    if parsed.is_absolute() or ".." in parsed.parts or "." in parsed.parts:
        raise ProtocolBindingError(f"{name} must be a normalized relative path")
    if parsed.as_posix() != value:
        raise ProtocolBindingError(f"{name} is not normalized")
    return value


def _parse_identity(value: Any, *, name: str) -> ProtocolIdentity:
    if not isinstance(value, Mapping):
        raise ProtocolBindingError(f"{name} must be a JSON object")
    _require_exact_keys(value, {"path", "sha256"}, name=name)
    return ProtocolIdentity(
        path=_require_relative_path(value["path"], name=f"{name}.path"),
        sha256=_require_sha256(value["sha256"], name=f"{name}.sha256"),
    )


def load_protocol_bindings(
    bindings_path: Path | None = None,
) -> dict[str, ProtocolBinding]:
    """Load and structurally validate the public protocol-binding registry."""

    path = DEFAULT_BINDINGS_PATH if bindings_path is None else Path(bindings_path)
    payload = _load_json_object(path)
    _require_exact_keys(payload, {"schema_version", "bindings"}, name="registry")
    if payload["schema_version"] != SCHEMA_VERSION:
        raise ProtocolBindingError("unsupported protocol-binding schema version")
    raw_bindings = payload["bindings"]
    if not isinstance(raw_bindings, Mapping) or not raw_bindings:
        raise ProtocolBindingError("registry.bindings must be a nonempty JSON object")

    result: dict[str, ProtocolBinding] = {}
    for binding_id, raw in raw_bindings.items():
        if not isinstance(binding_id, str) or not binding_id:
            raise ProtocolBindingError("binding IDs must be nonempty strings")
        if not isinstance(raw, Mapping):
            raise ProtocolBindingError(f"binding {binding_id!r} must be an object")
        _require_exact_keys(
            raw, {"audit_id", "canonical", "public"}, name=f"binding {binding_id}"
        )
        audit_id = raw["audit_id"]
        if not isinstance(audit_id, str) or not audit_id:
            raise ProtocolBindingError(f"binding {binding_id}.audit_id is invalid")
        result[binding_id] = ProtocolBinding(
            binding_id=binding_id,
            audit_id=audit_id,
            canonical=_parse_identity(
                raw["canonical"], name=f"binding {binding_id}.canonical"
            ),
            public=_parse_identity(raw["public"], name=f"binding {binding_id}.public"),
        )
    return result


def _binding(binding_id: str, *, bindings_path: Path | None = None) -> ProtocolBinding:
    bindings = load_protocol_bindings(bindings_path)
    try:
        return bindings[binding_id]
    except KeyError as error:
        raise ProtocolBindingError(f"unknown protocol binding: {binding_id}") from error


def validate_public_bytes(
    binding_id: str,
    public_bytes: bytes,
    *,
    bindings_path: Path | None = None,
) -> ProtocolBinding:
    """Validate supplied public bytes and return their complete binding."""

    if not isinstance(public_bytes, bytes):
        raise TypeError("public_bytes must be bytes")
    binding = _binding(binding_id, bindings_path=bindings_path)
    observed = hashlib.sha256(public_bytes).hexdigest()
    if observed != binding.public.sha256:
        raise ProtocolBindingError(
            f"public protocol hash mismatch for {binding_id}: "
            f"expected {binding.public.sha256}, got {observed}"
        )
    return binding


def validate_public_protocol_file(
    binding_id: str,
    *,
    project_root: Path | None = None,
    bindings_path: Path | None = None,
) -> ProtocolBinding:
    """Read and validate the public protocol file for one binding."""

    root = PROJECT_ROOT if project_root is None else Path(project_root).resolve()
    binding = _binding(binding_id, bindings_path=bindings_path)
    candidate = (root / binding.public.path).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as error:  # defense in depth after metadata validation
        raise ProtocolBindingError(
            "public protocol path escapes project root"
        ) from error
    try:
        public_bytes = candidate.read_bytes()
    except OSError as error:
        raise ProtocolBindingError(
            f"public protocol file is unavailable: {binding.public.path}"
        ) from error
    return validate_public_bytes(binding_id, public_bytes, bindings_path=bindings_path)


def canonical_protocol_identity(
    binding_id: str,
    *,
    validate_public: bool = True,
    project_root: Path | None = None,
    bindings_path: Path | None = None,
) -> ProtocolIdentity:
    """Return the canonical identity, optionally after public-byte validation."""

    if validate_public:
        binding = validate_public_protocol_file(
            binding_id,
            project_root=project_root,
            bindings_path=bindings_path,
        )
    else:
        binding = _binding(binding_id, bindings_path=bindings_path)
    return binding.canonical


def canonicalized_sha256_file(
    path: Path,
    *,
    project_root: Path | None = None,
    bindings_path: Path | None = None,
) -> str:
    """Hash an ordinary file or resolve a public protocol surrogate.

    This release places the validated public protocol bytes at both
    the public path and, for legacy runners, the historical canonical path.
    Returning the canonical digest for either location lets immutable result
    manifests retain their original protocol identity without pretending that
    the public summary is byte-identical to the private execution record.  All
    non-protocol files use their ordinary byte digest.
    """

    root = PROJECT_ROOT if project_root is None else Path(project_root).resolve()
    candidate = Path(path).resolve()
    try:
        relative = candidate.relative_to(root).as_posix()
    except ValueError:
        relative = ""

    for binding in load_protocol_bindings(bindings_path).values():
        if relative not in {binding.canonical.path, binding.public.path}:
            continue
        public_path = (root / binding.public.path).resolve()
        try:
            public_bytes = public_path.read_bytes()
            candidate_bytes = candidate.read_bytes()
        except OSError as error:
            raise ProtocolBindingError(
                f"protocol surrogate is unavailable for {relative}"
            ) from error
        validate_public_bytes(
            binding.binding_id,
            public_bytes,
            bindings_path=bindings_path,
        )
        observed = hashlib.sha256(candidate_bytes).hexdigest()
        # In the complete author repository the canonical protocol bytes are
        # present and should retain their ordinary frozen identity.  In this
        # release that path contains the validated public surrogate,
        # handled by the branch below.
        if relative == binding.canonical.path and observed == binding.canonical.sha256:
            return binding.canonical.sha256
        if (
            candidate_bytes != public_bytes
            and binding.canonical.path != binding.public.path
        ):
            raise ProtocolBindingError(
                f"canonical-path surrogate differs from public bytes: {relative}"
            )
        if (
            binding.canonical.path == binding.public.path
            and observed != binding.canonical.sha256
        ):
            raise ProtocolBindingError(
                f"canonical public protocol hash differs: {relative}"
            )
        return binding.canonical.sha256

    # The public builder records every mechanically adapted exported file
    # in a package-local crosswalk. Historical receipts bind the canonical
    # bytes, while fresh public execution uses dependency-closed files with
    # location-neutral, protocol-identity, device, or output adaptations.
    # Verify the shipped bytes before returning the canonical identity.
    crosswalk_path = root / DEFAULT_SOURCE_CROSSWALK_PATH.name
    if relative and crosswalk_path.is_file():
        try:
            with crosswalk_path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
        except (OSError, UnicodeError, csv.Error) as error:
            raise ProtocolBindingError("cannot read public source crosswalk") from error
        matches = [row for row in rows if row.get("path") == relative]
        if len(matches) > 1:
            raise ProtocolBindingError(
                f"duplicate public source-crosswalk path: {relative}"
            )
        if matches:
            row = matches[0]
            canonical = _require_sha256(
                row.get("canonical_sha256"), name=f"crosswalk {relative}.canonical"
            )
            public = _require_sha256(
                row.get("release_sha256"), name=f"crosswalk {relative}.public"
            )
            observed = hashlib.sha256(candidate.read_bytes()).hexdigest()
            if observed != public:
                raise ProtocolBindingError(
                    f"public source hash mismatch for {relative}: "
                    f"expected {public}, got {observed}"
                )
            return canonical

    digest = hashlib.sha256()
    try:
        with candidate.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as error:
        raise ProtocolBindingError(f"cannot hash file: {candidate}") from error
    return digest.hexdigest()
