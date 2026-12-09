from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from direct_kv.public_protocols import (
    ProtocolBindingError,
    canonicalized_sha256_file,
    canonical_protocol_identity,
    load_protocol_bindings,
    validate_public_bytes,
    validate_public_protocol_file,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_BINDINGS = {
    "a3_natural_text",
    "a3_code_diff",
    "a3_qwen",
    "a4_marginal_anatomy",
    "a5_factorial_composition",
    "a6_fixed_query_interaction",
    "a7_reachable_suffix",
    "a8_qwen_depth",
    "a8_qwen_depth_analysis_amendment_v1_1_1",
    "a8_qwen_depth_analysis_amendment_v1_1_2",
    "a8_qwen_depth_execution_amendment_v1_1",
    "a9_continuation_horizon",
    "a9_continuation_horizon_amendment_v1_1",
    "a9_continuation_horizon_amendment_v1_2",
    "a9_continuation_horizon_amendment_v1_3",
    "a9_continuation_horizon_amendment_v1_4",
    "a10_sdpa_eligibility",
    "a10_sdpa_formal",
    "a11_pie_dual_contract",
    "a12_pie_repair_frontier",
}


def test_registry_covers_all_reported_protocol_families() -> None:
    bindings = load_protocol_bindings()
    assert set(bindings) == EXPECTED_BINDINGS
    assert {binding.audit_id for binding in bindings.values()} == {
        "A3",
        "A3/A4",
        "A4",
        "A5",
        "A6",
        "A7",
        "A8",
        "A9",
        "A10",
        "A11",
        "A12",
    }


def test_every_public_protocol_matches_its_bound_digest() -> None:
    for binding_id, expected in load_protocol_bindings().items():
        observed = validate_public_protocol_file(binding_id)
        assert observed == expected
        public_path = PROJECT_ROOT / observed.public.path
        assert hashlib.sha256(public_path.read_bytes()).hexdigest() == (
            observed.public.sha256
        )


def test_canonical_identities_match_when_canonical_paths_are_available() -> None:
    for binding in load_protocol_bindings().values():
        canonical_path = PROJECT_ROOT / binding.canonical.path
        assert canonical_path.is_file()
        observed = hashlib.sha256(canonical_path.read_bytes()).hexdigest()
        if observed == binding.canonical.sha256:
            continue
        public_path = PROJECT_ROOT / binding.public.path
        assert canonical_path.read_bytes() == public_path.read_bytes()
        assert canonicalized_sha256_file(canonical_path) == binding.canonical.sha256


def test_canonical_identity_does_not_require_canonical_bytes() -> None:
    identity = canonical_protocol_identity("a3_code_diff")
    assert identity.path == "experiments/E4E_PROTOCOL.md"
    assert identity.sha256 == (
        "097d871b728d1c47148284f68976377452d57ae93604423da4227ca4d167f8f7"
    )


def test_tampered_public_bytes_are_rejected() -> None:
    binding = load_protocol_bindings()["a4_marginal_anatomy"]
    original = (PROJECT_ROOT / binding.public.path).read_bytes()
    with pytest.raises(ProtocolBindingError, match="public protocol hash mismatch"):
        validate_public_bytes("a4_marginal_anatomy", original + b"tampered")


def test_registry_rejects_path_traversal(tmp_path: Path) -> None:
    payload = {
        "schema_version": "public-protocol-bindings-v1",
        "bindings": {
            "bad": {
                "audit_id": "A0",
                "canonical": {"path": "../private.md", "sha256": "0" * 64},
                "public": {"path": "public.md", "sha256": "1" * 64},
            }
        },
    }
    registry = tmp_path / "bindings.json"
    registry.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ProtocolBindingError, match="normalized relative path"):
        load_protocol_bindings(registry)


def test_unknown_binding_is_rejected() -> None:
    with pytest.raises(ProtocolBindingError, match="unknown protocol binding"):
        canonical_protocol_identity("not-a-real-audit", validate_public=False)


def test_canonicalized_hash_accepts_a_public_surrogate(tmp_path: Path) -> None:
    public_relative = Path("experiments/public/protocol.md")
    canonical_relative = Path("experiments/private_protocol.md")
    public_bytes = b"public scientific contract\n"
    for relative in (public_relative, canonical_relative):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(public_bytes)
    registry = tmp_path / "bindings.json"
    registry.write_text(
        json.dumps(
            {
                "schema_version": "public-protocol-bindings-v1",
                "bindings": {
                    "test": {
                        "audit_id": "A0",
                        "canonical": {
                            "path": canonical_relative.as_posix(),
                            "sha256": "a" * 64,
                        },
                        "public": {
                            "path": public_relative.as_posix(),
                            "sha256": hashlib.sha256(public_bytes).hexdigest(),
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    assert (
        canonicalized_sha256_file(
            tmp_path / canonical_relative,
            project_root=tmp_path,
            bindings_path=registry,
        )
        == "a" * 64
    )


def test_canonicalized_hash_falls_back_for_an_ordinary_file(tmp_path: Path) -> None:
    ordinary = tmp_path / "ordinary.txt"
    ordinary.write_bytes(b"ordinary\n")
    registry = tmp_path / "bindings.json"
    registry.write_text(
        json.dumps(
            {
                "schema_version": "public-protocol-bindings-v1",
                "bindings": {
                    "test": {
                        "audit_id": "A0",
                        "canonical": {
                            "path": "canonical.md",
                            "sha256": "a" * 64,
                        },
                        "public": {
                            "path": "public.md",
                            "sha256": "b" * 64,
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    assert (
        canonicalized_sha256_file(
            ordinary,
            project_root=tmp_path,
            bindings_path=registry,
        )
        == hashlib.sha256(ordinary.read_bytes()).hexdigest()
    )


def test_canonicalized_hash_accepts_a_crosswalk_bound_source(tmp_path: Path) -> None:
    source = tmp_path / "experiments/run.py"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"release-adapted source\n")
    canonical = "c" * 64
    public = hashlib.sha256(source.read_bytes()).hexdigest()
    with (tmp_path / "SOURCE_CROSSWALK.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("path", "canonical_sha256", "release_sha256", "changes"),
        )
        writer.writeheader()
        writer.writerow(
            {
                "path": "experiments/run.py",
                "canonical_sha256": canonical,
                "release_sha256": public,
                "changes": "public adaptation",
            }
        )
    registry = tmp_path / "bindings.json"
    registry.write_text(
        json.dumps({"schema_version": "public-protocol-bindings-v1", "bindings": {}}),
        encoding="utf-8",
    )
    with pytest.raises(ProtocolBindingError, match="must be a nonempty JSON object"):
        canonicalized_sha256_file(
            source, project_root=tmp_path, bindings_path=registry
        )

    # Use the real nonempty registry while keeping the custom project root;
    # no protocol path matches this synthetic source.
    assert (
        canonicalized_sha256_file(source, project_root=tmp_path)
        == canonical
    )

    source.write_bytes(b"tampered\n")
    with pytest.raises(ProtocolBindingError, match="public source hash mismatch"):
        canonicalized_sha256_file(source, project_root=tmp_path)
