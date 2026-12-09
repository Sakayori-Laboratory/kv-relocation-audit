#!/usr/bin/env python3
"""Build immutable, full-file evidence for the two frozen Qwen checkpoints.

The verifier hashes every repository file, parses safetensors headers without
loading tensors, checks the exact parameter count/dtype inventory, and validates
the core architecture fields.  It never instantiates a model or executes a
model forward.
"""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import json
import math
import struct
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from prepare_qwen_replication_wikitext import (  # noqa: E402
    PROTOCOL_SHA256,
    PROTOCOL_VERSION,
    atomic_create_bytes,
    canonical_sha256,
    json_file_bytes,
    repository_relative,
    sha256_file,
    verify_canonical_payload,
)


SCHEMA_VERSION = "qwen-replication-checkpoint-evidence-v1"
PROTOCOL_PATH = PROJECT_ROOT / "experiments/E5B_E4C_E5C_PROTOCOL.md"

DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


def _file(size: int, sha256: str, *, weight: bool = False) -> dict[str, Any]:
    record: dict[str, Any] = {"bytes": size, "sha256": sha256}
    if weight:
        record["official_lfs_oid_sha256"] = sha256
    return record


CHECKPOINT_SPECS: dict[str, dict[str, Any]] = {
    "e5b_1p5b": {
        "model_id": "Qwen/Qwen2.5-1.5B",
        "revision": "8faed761d45a263340a0528343f099c05c9a4323",
        "local_slug": "qwen2.5-1.5b-base",
        "license": "Apache-2.0",
        "parameter_count": 1_543_714_304,
        "config": {
            "architectures": ["Qwen2ForCausalLM"],
            "hidden_size": 1_536,
            "intermediate_size": 8_960,
            "num_hidden_layers": 28,
            "num_attention_heads": 12,
            "num_key_value_heads": 2,
            "max_position_embeddings": 131_072,
            "vocab_size": 151_936,
            "tie_word_embeddings": True,
            "rope_theta": 1_000_000.0,
            "sliding_window": 131_072,
            "use_sliding_window": False,
            "torch_dtype": "bfloat16",
        },
        "files": {
            ".gitattributes": _file(
                1_519,
                "11ad7efa24975ee4b0c3c3a38ed18737f0658a5f75a0a96787b576a78a023361",
            ),
            "LICENSE": _file(
                11_343,
                "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e",
            ),
            "README.md": _file(
                3_850,
                "84cc3bdbfd781149913126b70981cf1e341176fe4bc9d878601a83f18b035ddf",
            ),
            "config.json": _file(
                684,
                "0e8c8aa86468aba09c9d32157ff4bc2301c7e6c50e4398960425b2ea71e66f77",
            ),
            "generation_config.json": _file(
                138,
                "8c970692323e3ea0e9b8b0a4dca79388d31226e41f83c9fd6014804280ebf6e8",
            ),
            "merges.txt": _file(
                1_671_839,
                "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
            ),
            "model.safetensors": _file(
                3_087_467_144,
                "a961db72e75d52b18e6b0c9d379e51a26973b233385e0e127fdda7d648aec796",
                weight=True,
            ),
            "tokenizer.json": _file(
                7_031_645,
                "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
            ),
            "tokenizer_config.json": _file(
                7_228,
                "c91efca15ceff6e9ee9424db58a6f59cd41294e550a86cbd07e3c1fb500b34f9",
            ),
            "vocab.json": _file(
                2_776_833,
                "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
            ),
        },
    },
    "e4c_e5c_7b": {
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "revision": "a09a35458c702b33eeacc393d103063234e8bc28",
        "local_slug": "qwen2.5-7b-instruct",
        "license": "Apache-2.0",
        "parameter_count": 7_615_616_512,
        "config": {
            "architectures": ["Qwen2ForCausalLM"],
            "hidden_size": 3_584,
            "intermediate_size": 18_944,
            "num_hidden_layers": 28,
            "num_attention_heads": 28,
            "num_key_value_heads": 4,
            "max_position_embeddings": 32_768,
            "vocab_size": 152_064,
            "tie_word_embeddings": False,
            "rope_theta": 1_000_000.0,
            "sliding_window": 131_072,
            "use_sliding_window": False,
            "torch_dtype": "bfloat16",
        },
        "files": {
            ".gitattributes": _file(
                1_519,
                "11ad7efa24975ee4b0c3c3a38ed18737f0658a5f75a0a96787b576a78a023361",
            ),
            "LICENSE": _file(
                11_343,
                "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e",
            ),
            "README.md": _file(
                6_240,
                "f366f33bbf6bcadbb7d87f0a21a7b65584a56b8d58b0743c77c88bee625b93a6",
            ),
            "config.json": _file(
                663,
                "7463bb0ea78315365e6c6b74de4e73bbcc8359dfb0c5a737584e077d42c0b03c",
            ),
            "generation_config.json": _file(
                243,
                "3a8f9087e486054c8a4a08dae2e5a3ba62e23da212b5b8c08bc42cb983c3459f",
            ),
            "merges.txt": _file(
                1_671_839,
                "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
            ),
            "model-00001-of-00004.safetensors": _file(
                3_945_441_440,
                "a1333e6293854747c481288ea83b348226af178dd565c49b6f9495ba1966aba7",
                weight=True,
            ),
            "model-00002-of-00004.safetensors": _file(
                3_864_726_352,
                "f5d25a2772cb825164a2a2c0fb6d51a87e282abf21e4dd75bc5cfb3cd0ea6185",
                weight=True,
            ),
            "model-00003-of-00004.safetensors": _file(
                3_864_726_424,
                "8efdec4c1bc12317ae1a38dc42b595ce777738a64deea3fcb8a0a91381bcdfd5",
                weight=True,
            ),
            "model-00004-of-00004.safetensors": _file(
                3_556_377_672,
                "1a72d403cdf0c1ec3cb7f289f17b394a01e64394c2e9b3c0f94dbce3faf879bd",
                weight=True,
            ),
            "model.safetensors.index.json": _file(
                27_752,
                "624bf7c47cd12468fdc16e38a47cf4f19e0415b859a223ba3c027eed2f0e1028",
            ),
            "tokenizer.json": _file(
                7_031_645,
                "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
            ),
            "tokenizer_config.json": _file(
                7_305,
                "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
            ),
            "vocab.json": _file(
                2_776_833,
                "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
            ),
        },
    },
}


def _protocol_record() -> dict[str, str]:
    return {
        "path": "experiments/E5B_E4C_E5C_PROTOCOL.md",
        "version": PROTOCOL_VERSION,
        "sha256": PROTOCOL_SHA256,
    }


def _with_canonical_hash(payload: dict[str, Any]) -> dict[str, Any]:
    result = dict(payload)
    result["canonical_payload_sha256_without_this_field"] = canonical_sha256(result)
    return result


def _regular_repository_files(model_path: Path) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for path in sorted(model_path.rglob("*")):
        relative = path.relative_to(model_path)
        if ".cache" in relative.parts:
            continue
        if path.is_symlink():
            raise RuntimeError(f"checkpoint contains an unresolved symlink: {relative}")
        if path.is_file():
            files[relative.as_posix()] = path
    return files


def fetch_official_revision_evidence(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve the pinned revision and retrieve authoritative LFS OIDs."""

    try:
        from huggingface_hub import HfApi
    except ImportError as error:  # pragma: no cover - environment gate
        raise RuntimeError(
            "huggingface_hub is required for official LFS verification"
        ) from error
    info = HfApi().model_info(
        str(spec["model_id"]),
        revision=str(spec["revision"]),
        files_metadata=True,
    )
    if info.sha != spec["revision"]:
        raise RuntimeError(
            f"Hugging Face resolved a different revision: {info.sha} != {spec['revision']}"
        )
    siblings = {sibling.rfilename: sibling for sibling in info.siblings}
    if set(siblings) != set(spec["files"]):
        missing = sorted(set(spec["files"]) - set(siblings))
        extra = sorted(set(siblings) - set(spec["files"]))
        raise RuntimeError(
            f"official revision file set mismatch; missing={missing}, extra={extra}"
        )
    files: list[dict[str, Any]] = []
    weights: list[dict[str, Any]] = []
    for relative, expected_file in spec["files"].items():
        sibling = siblings[relative]
        if sibling.size != expected_file["bytes"]:
            raise RuntimeError(f"official byte-size mismatch for {relative}")
        record: dict[str, Any] = {"path": relative, "bytes": sibling.size}
        if relative.endswith(".safetensors"):
            if sibling.lfs is None:
                raise RuntimeError(f"official weight lacks LFS metadata: {relative}")
            oid = sibling.lfs.sha256
            if oid != expected_file.get("official_lfs_oid_sha256"):
                raise RuntimeError(f"unexpected official LFS OID for {relative}: {oid}")
            if sibling.lfs.size != sibling.size:
                raise RuntimeError(f"official LFS size mismatch for {relative}")
            weight = {
                "path": relative,
                "bytes": sibling.lfs.size,
                "lfs_oid_sha256": oid,
            }
            weights.append(weight)
            record["lfs_oid_sha256"] = oid
        files.append(record)
    return {
        "api": "huggingface_hub.HfApi.model_info",
        "repo_id": spec["model_id"],
        "requested_revision": spec["revision"],
        "resolved_revision": info.sha,
        "files_metadata": True,
        "files": files,
        "weight_lfs_objects": weights,
    }


def verify_exact_files(
    model_path: Path,
    spec: Mapping[str, Any],
    official_evidence: Mapping[str, Any],
) -> list[dict[str, Any]]:
    observed = _regular_repository_files(model_path)
    expected = spec["files"]
    if set(observed) != set(expected):
        missing = sorted(set(expected) - set(observed))
        extra = sorted(set(observed) - set(expected))
        raise RuntimeError(
            f"checkpoint file set mismatch; missing={missing}, extra={extra}"
        )
    official_weights = {
        item["path"]: item for item in official_evidence["weight_lfs_objects"]
    }
    evidence: list[dict[str, Any]] = []
    for relative, expected_file in expected.items():
        path = observed[relative]
        observed_bytes = path.stat().st_size
        if observed_bytes != expected_file["bytes"]:
            raise RuntimeError(f"checkpoint byte-size mismatch for {relative}")
        observed_sha256 = canonicalized_sha256_file(path)
        if observed_sha256 != expected_file["sha256"]:
            raise RuntimeError(f"checkpoint SHA-256 mismatch for {relative}")
        record = {
            "path": relative,
            "bytes": observed_bytes,
            "sha256": observed_sha256,
        }
        if "official_lfs_oid_sha256" in expected_file:
            official = official_weights.get(relative)
            if official is None:
                raise RuntimeError(f"missing official LFS evidence for {relative}")
            if observed_sha256 != official["lfs_oid_sha256"]:
                raise RuntimeError(
                    f"weight hash does not match official LFS OID: {relative}"
                )
            record["official_lfs_oid_sha256"] = official["lfs_oid_sha256"]
            record["official_lfs_metadata_source"] = (
                "huggingface_hub.HfApi.model_info(files_metadata=True)"
            )
        evidence.append(record)
    return evidence


def parse_safetensors_header(path: Path) -> dict[str, Any]:
    """Inspect one shard without mapping or reading its tensor data payload."""

    file_bytes = path.stat().st_size
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise RuntimeError(f"truncated safetensors prefix: {path}")
        (header_bytes,) = struct.unpack("<Q", prefix)
        if not 2 <= header_bytes <= 100 * 1024 * 1024:
            raise RuntimeError(f"invalid safetensors header length: {path}")
        raw_header = handle.read(header_bytes)
    try:
        header = json.loads(raw_header)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"invalid safetensors JSON header: {path}") from error
    if not isinstance(header, dict):
        raise RuntimeError(f"safetensors header is not an object: {path}")
    data_region_bytes = file_bytes - 8 - header_bytes
    tensors: dict[str, dict[str, Any]] = {}
    intervals: list[tuple[int, int, str]] = []
    for name, descriptor in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(name, str) or not isinstance(descriptor, dict):
            raise RuntimeError(f"invalid tensor descriptor in {path}")
        dtype = descriptor.get("dtype")
        shape = descriptor.get("shape")
        offsets = descriptor.get("data_offsets")
        if dtype not in DTYPE_BYTES:
            raise RuntimeError(f"unsupported dtype {dtype!r} in {path}")
        if not isinstance(shape, list) or any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0
            for value in shape
        ):
            raise RuntimeError(f"invalid shape for {name} in {path}")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(not isinstance(value, int) for value in offsets)
        ):
            raise RuntimeError(f"invalid offsets for {name} in {path}")
        start, end = offsets
        parameter_count = math.prod(shape)
        expected_bytes = parameter_count * DTYPE_BYTES[dtype]
        if start < 0 or end < start or end - start != expected_bytes:
            raise RuntimeError(f"tensor byte extent mismatch for {name} in {path}")
        if end > data_region_bytes:
            raise RuntimeError(f"tensor exceeds shard payload for {name} in {path}")
        intervals.append((start, end, name))
        tensors[name] = {
            "dtype": dtype,
            "shape": shape,
            "parameters": parameter_count,
            "bytes": expected_bytes,
        }
    for left, right in zip(sorted(intervals), sorted(intervals)[1:]):
        if left[1] > right[0]:
            raise RuntimeError(
                f"overlapping tensors {left[2]} and {right[2]} in {path}"
            )
    return {
        "path": path.name,
        "header_bytes": header_bytes,
        "data_region_bytes": data_region_bytes,
        "tensor_count": len(tensors),
        "tensors": tensors,
    }


def inspect_safetensors(model_path: Path, spec: Mapping[str, Any]) -> dict[str, Any]:
    shard_names = [
        relative for relative in spec["files"] if relative.endswith(".safetensors")
    ]
    shard_summaries: list[dict[str, Any]] = []
    tensors: dict[str, tuple[str, Mapping[str, Any]]] = {}
    dtype_parameters: Counter[str] = Counter()
    dtype_bytes: Counter[str] = Counter()
    for shard_name in shard_names:
        summary = parse_safetensors_header(model_path / shard_name)
        for tensor_name, descriptor in summary.pop("tensors").items():
            if tensor_name in tensors:
                raise RuntimeError(
                    f"duplicate tensor name across shards: {tensor_name}"
                )
            tensors[tensor_name] = (shard_name, descriptor)
            dtype = str(descriptor["dtype"])
            dtype_parameters[dtype] += int(descriptor["parameters"])
            dtype_bytes[dtype] += int(descriptor["bytes"])
        shard_summaries.append(summary)

    index_path = model_path / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or set(weight_map) != set(tensors):
            raise RuntimeError("safetensors index tensor-name set mismatch")
        for tensor_name, shard_name in weight_map.items():
            if tensors[tensor_name][0] != shard_name:
                raise RuntimeError(
                    f"safetensors index shard mismatch for {tensor_name}"
                )

    parameters = sum(dtype_parameters.values())
    if parameters != spec["parameter_count"]:
        raise RuntimeError(
            f"stored parameter count mismatch: {parameters} != {spec['parameter_count']}"
        )
    if set(dtype_parameters) != {"BF16"}:
        raise RuntimeError(
            f"frozen checkpoint is not all BF16: {dict(dtype_parameters)}"
        )
    return {
        "inspection_method": "JSON header only; no tensor payload mapped or loaded",
        "shards": shard_summaries,
        "shard_count": len(shard_summaries),
        "tensor_count": len(tensors),
        "parameter_count": parameters,
        "parameters_by_dtype": dict(sorted(dtype_parameters.items())),
        "tensor_bytes_by_dtype": dict(sorted(dtype_bytes.items())),
        "all_stored_tensors_bf16": True,
        "index_validated": index_path.is_file(),
    }


def verify_config(model_path: Path, spec: Mapping[str, Any]) -> dict[str, Any]:
    config = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise RuntimeError("config.json is not an object")
    expected = spec["config"]
    mismatches = {
        key: {"expected": value, "observed": config.get(key, "<missing>")}
        for key, value in expected.items()
        if config.get(key) != value
    }
    if mismatches:
        raise RuntimeError(f"core checkpoint config mismatch: {mismatches}")
    hidden = int(config["hidden_size"])
    heads = int(config["num_attention_heads"])
    if hidden % heads:
        raise RuntimeError("hidden size is not divisible by Q-head count")
    return {
        "validated_fields": dict(expected),
        "derived_head_dim": hidden // heads,
        "rope_scaling_present": "rope_scaling" in config,
    }


def build_checkpoint_manifest(model_path: Path, role: str) -> dict[str, Any]:
    if role not in CHECKPOINT_SPECS:
        raise ValueError(f"unknown checkpoint role: {role}")
    spec = CHECKPOINT_SPECS[role]
    if (
        model_path.name != spec["revision"]
        or model_path.parent.name != spec["local_slug"]
    ):
        raise RuntimeError("checkpoint path does not end in the frozen slug/revision")
    if canonicalized_sha256_file(PROTOCOL_PATH) != PROTOCOL_SHA256:
        raise RuntimeError("frozen replication protocol hash mismatch")
    official_evidence = fetch_official_revision_evidence(spec)
    files = verify_exact_files(model_path, spec, official_evidence)
    config = verify_config(model_path, spec)
    safetensors = inspect_safetensors(model_path, spec)
    return _with_canonical_hash(
        {
            "schema_version": SCHEMA_VERSION,
            "status": "verified",
            "protocol": _protocol_record(),
            "model": {
                "role": role,
                "id": spec["model_id"],
                "revision": spec["revision"],
                "local_slug": spec["local_slug"],
                "license": spec["license"],
            },
            "builder": {
                "path": "scripts/build_qwen_checkpoint_manifests.py",
                "sha256": canonicalized_sha256_file(Path(__file__)),
                "python": sys.version.replace("\n", " "),
            },
            "files": files,
            "official_revision_evidence": official_evidence,
            "config": config,
            "safetensors": safetensors,
            "checkpoint_path_disclosed": False,
            "checkpoint_path_binding": {
                "required_suffix": f"{spec['local_slug']}/{spec['revision']}"
            },
            "model_instantiated": False,
            "tensor_payload_loaded": False,
            "model_forward_executed": False,
        }
    )


def validate_checkpoint_manifest(
    payload: Mapping[str, Any], model_path: Path, role: str
) -> None:
    """Recompute checkpoint evidence and require exact canonical equality."""

    verify_canonical_payload(payload, name=f"{role} checkpoint manifest")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError("unexpected checkpoint manifest schema")
    rebuilt = build_checkpoint_manifest(model_path, role)
    if payload != rebuilt:
        raise RuntimeError(
            "published checkpoint manifest differs from fresh verification"
        )


def _default_output(role: str) -> Path:
    suffix = "qwen2.5_1.5b_replication" if role == "e5b_1p5b" else "qwen2.5_7b_instruct"
    return PROJECT_ROOT / "results/environment/remote" / f"model_manifest_{suffix}.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-root", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--role", choices=["all", *CHECKPOINT_SPECS], default="all")
    parser.add_argument("--verify-only", action="store_true")
    return parser.parse_args()


def _resolve(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def main() -> None:
    args = parse_args()
    model_root = _resolve(args.model_root)
    roles: Sequence[str] = list(CHECKPOINT_SPECS) if args.role == "all" else [args.role]
    summaries: list[dict[str, Any]] = []
    for role in roles:
        spec = CHECKPOINT_SPECS[role]
        model_path = model_root / spec["local_slug"] / spec["revision"]
        output = _default_output(role)
        repository_relative(output)
        if args.verify_only:
            payload = json.loads(output.read_text(encoding="utf-8"))
            validate_checkpoint_manifest(payload, model_path, role)
        else:
            if output.exists():
                raise FileExistsError(
                    f"refusing to overwrite immutable artifact: {output}"
                )
            payload = build_checkpoint_manifest(model_path, role)
            atomic_create_bytes(output, json_file_bytes(payload))
            validate_checkpoint_manifest(payload, model_path, role)
        summaries.append(
            {
                "role": role,
                "output": repository_relative(output),
                "file_sha256": canonicalized_sha256_file(output),
                "parameter_count": payload["safetensors"]["parameter_count"],
                "model_forward_executed": False,
            }
        )
    print(json.dumps({"status": "verified", "checkpoints": summaries}, sort_keys=True))


if __name__ == "__main__":
    main()
