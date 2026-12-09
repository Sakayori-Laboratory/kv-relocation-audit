from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


PROJECT_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import build_qwen_checkpoint_manifests as checkpoints  # noqa: E402


def _write_safetensor(path: Path) -> bytes:
    payload = bytes(range(12))
    header = json.dumps(
        {
            "weight": {
                "dtype": "BF16",
                "shape": [2, 3],
                "data_offsets": [0, len(payload)],
            }
        },
        separators=(",", ":"),
    ).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header)) + header + payload)
    return payload


def test_safetensors_header_inspection_never_needs_tensor_library(
    tmp_path: Path,
) -> None:
    shard = tmp_path / "model.safetensors"
    payload = _write_safetensor(shard)
    summary = checkpoints.parse_safetensors_header(shard)
    assert summary["tensor_count"] == 1
    assert summary["data_region_bytes"] == len(payload)
    assert summary["tensors"]["weight"] == {
        "dtype": "BF16",
        "shape": [2, 3],
        "parameters": 6,
        "bytes": 12,
    }


def test_safetensors_header_rejects_extent_mismatch(tmp_path: Path) -> None:
    shard = tmp_path / "broken.safetensors"
    header = json.dumps(
        {
            "weight": {
                "dtype": "BF16",
                "shape": [2, 3],
                "data_offsets": [0, 10],
            }
        },
        separators=(",", ":"),
    ).encode("utf-8")
    shard.write_bytes(struct.pack("<Q", len(header)) + header + b"0" * 10)
    with pytest.raises(RuntimeError, match="tensor byte extent mismatch"):
        checkpoints.parse_safetensors_header(shard)


def test_official_metadata_is_resolved_and_lfs_oid_is_recorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    oid = "a" * 64
    spec = {
        "model_id": "owner/model",
        "revision": "b" * 40,
        "files": {
            "config.json": {"bytes": 7, "sha256": "c" * 64},
            "model.safetensors": {
                "bytes": 12,
                "sha256": oid,
                "official_lfs_oid_sha256": oid,
            },
        },
    }
    siblings = [
        SimpleNamespace(rfilename="config.json", size=7, lfs=None),
        SimpleNamespace(
            rfilename="model.safetensors",
            size=12,
            lfs=SimpleNamespace(size=12, sha256=oid),
        ),
    ]

    class FakeApi:
        def model_info(self, repo_id: str, revision: str, files_metadata: bool):
            assert (repo_id, revision, files_metadata) == (
                "owner/model",
                "b" * 40,
                True,
            )
            return SimpleNamespace(sha="b" * 40, siblings=siblings)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=FakeApi))
    evidence = checkpoints.fetch_official_revision_evidence(spec)
    assert evidence["resolved_revision"] == "b" * 40
    assert evidence["weight_lfs_objects"] == [
        {
            "path": "model.safetensors",
            "bytes": 12,
            "lfs_oid_sha256": oid,
        }
    ]


def test_local_weight_hash_must_equal_independently_supplied_lfs_oid(
    tmp_path: Path,
) -> None:
    (tmp_path / "config.json").write_bytes(b"config\n")
    weight = tmp_path / "model.safetensors"
    weight.write_bytes(b"weight bytes")
    local_weight_sha = hashlib.sha256(weight.read_bytes()).hexdigest()
    config_sha = hashlib.sha256((tmp_path / "config.json").read_bytes()).hexdigest()
    spec = {
        "files": {
            "config.json": {"bytes": 7, "sha256": config_sha},
            "model.safetensors": {
                "bytes": 12,
                "sha256": local_weight_sha,
                "official_lfs_oid_sha256": local_weight_sha,
            },
        }
    }
    official = {
        "weight_lfs_objects": [
            {
                "path": "model.safetensors",
                "bytes": 12,
                "lfs_oid_sha256": "d" * 64,
            }
        ]
    }
    with pytest.raises(RuntimeError, match="official LFS OID"):
        checkpoints.verify_exact_files(tmp_path, spec, official)


def test_frozen_checkpoint_specs_bind_exact_weight_totals() -> None:
    one = checkpoints.CHECKPOINT_SPECS["e5b_1p5b"]
    seven = checkpoints.CHECKPOINT_SPECS["e4c_e5c_7b"]
    one_weights = sum(
        item["bytes"]
        for path, item in one["files"].items()
        if path.endswith(".safetensors")
    )
    seven_weights = sum(
        item["bytes"]
        for path, item in seven["files"].items()
        if path.endswith(".safetensors")
    )
    assert one_weights == 3_087_467_144
    assert seven_weights == 15_231_271_888
    assert seven["files"]["config.json"]["sha256"] == (
        "7463bb0ea78315365e6c6b74de4e73bbcc8359dfb0c5a737584e077d42c0b03c"
    )
