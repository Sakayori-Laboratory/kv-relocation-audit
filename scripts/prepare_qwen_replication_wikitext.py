#!/usr/bin/env python3
"""Prepare the frozen Qwen-native WikiText-2 replication cohort.

This builder performs tokenizer and data I/O only.  It independently encodes
the pinned corpus with both frozen Qwen tokenizers, requires elementwise token
identity, and publishes three hash-bound artifacts without decoded text or
token-ID arrays.  It never loads a causal language model or executes a model
forward.
"""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = PROJECT_ROOT / "experiments/E5B_E4C_E5C_PROTOCOL.md"
PROTOCOL_VERSION = "qwen-kv-relocation-replication-v1.0"
PROTOCOL_SHA256 = "62cce47ac8e1f23d97f3033771bc4de5bc930818a3ab7883964cd584e11eb7f7"
E4_BUILDER_PATH = PROJECT_ROOT / "scripts/prepare_e4_wikitext.py"

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import prepare_e4_wikitext as e4_data  # noqa: E402


IDENTITY_SCHEMA = "qwen-replication-tokenizer-identity-v1"
SAMPLE_SCHEMA = "qwen-replication-wikitext2-samples-v1"
DATASET_LOG_SCHEMA = "qwen-replication-wikitext2-dataset-log-v1"

DATASET_REPO_ID = "Salesforce/wikitext"
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
DATA_FILE = "wikitext-2-raw-v1/test-00000-of-00001.parquet"
README_FILE = "README.md"
DATA_BYTES = 732_610
DATA_SHA256 = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
README_SHA256 = "d5aabf145d341366745ac703b5844c442c143943b6c77929481395c822b1c28c"
JOINED_UTF8_SHA256 = "aca2f46735043bcfd0a44eca981d04627b9cdf74c4c9a04bf0856d04066f58fc"
EXPECTED_ROWS = 4_358
EXPECTED_PYARROW_VERSION = "25.0.0"

EXPECTED_TOKEN_STREAM_LENGTH = 298_939
EXPECTED_TOKEN_STREAM_SHA256 = (
    "48dc20cda25a41d7702f68078a11d736f32954178d7f078ac9901bdaa5f89296"
)

REGIME_NAME = "primary_n2048_l512"
N_TOKENS = 2_048
L_TOKENS = 512
B_TOKENS = 64
REGIME_SALT = 0
CONTENT_SEEDS = (11, 23, 47)
EXAMPLES_PER_SEED = 30

CORE_TOKENIZER_SHA256 = {
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
}

TOKENIZER_SPECS: tuple[dict[str, Any], ...] = (
    {
        "model_role": "e5b_1p5b",
        "model_id": "Qwen/Qwen2.5-1.5B",
        "revision": "8faed761d45a263340a0528343f099c05c9a4323",
        "local_slug": "qwen2.5-1.5b-base",
        "files": {
            **CORE_TOKENIZER_SHA256,
            "tokenizer_config.json": (
                "c91efca15ceff6e9ee9424db58a6f59cd41294e550a86cbd07e3c1fb500b34f9"
            ),
        },
        "file_bytes": {
            "tokenizer.json": 7_031_645,
            "tokenizer_config.json": 7_228,
            "vocab.json": 2_776_833,
            "merges.txt": 1_671_839,
        },
    },
    {
        "model_role": "e4c_e5c_7b",
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "revision": "a09a35458c702b33eeacc393d103063234e8bc28",
        "local_slug": "qwen2.5-7b-instruct",
        "files": {
            **CORE_TOKENIZER_SHA256,
            "tokenizer_config.json": (
                "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583"
            ),
        },
        "file_bytes": {
            "tokenizer.json": 7_031_645,
            "tokenizer_config.json": 7_305,
            "vocab.json": 2_776_833,
            "merges.txt": 1_671_839,
        },
    },
)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return sha256_bytes(canonical_bytes(value))


def token_hash(token_ids: Sequence[int]) -> str:
    return canonical_sha256([int(token_id) for token_id in token_ids])


def json_file_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def repository_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError as error:
        raise ValueError(
            f"artifact path must remain inside repository: {path}"
        ) from error


def atomic_create_bytes(path: Path, content: bytes) -> None:
    """Publish one immutable file atomically and refuse every overwrite."""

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
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary_name, path)
        Path(temporary_name).unlink()
        temporary_name = None
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)


def _protocol_record() -> dict[str, str]:
    return {
        "path": "experiments/E5B_E4C_E5C_PROTOCOL.md",
        "version": PROTOCOL_VERSION,
        "sha256": PROTOCOL_SHA256,
    }


def _with_canonical_hash(payload: dict[str, Any]) -> dict[str, Any]:
    if "canonical_payload_sha256_without_this_field" in payload:
        raise ValueError("payload already contains its canonical hash field")
    result = dict(payload)
    result["canonical_payload_sha256_without_this_field"] = canonical_sha256(result)
    return result


def verify_canonical_payload(payload: Mapping[str, Any], *, name: str) -> str:
    claimed = payload.get("canonical_payload_sha256_without_this_field")
    if not isinstance(claimed, str) or len(claimed) != 64:
        raise RuntimeError(f"{name} lacks a canonical SHA-256")
    unhashed = dict(payload)
    unhashed.pop("canonical_payload_sha256_without_this_field", None)
    observed = canonical_sha256(unhashed)
    if observed != claimed:
        raise RuntimeError(f"{name} canonical SHA-256 mismatch")
    return claimed


def _validate_token_array(values: Sequence[Any], *, name: str) -> list[int]:
    normalized: list[int] = []
    for index, value in enumerate(values):
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise TypeError(f"{name}[{index}] is not a non-negative integer token ID")
        normalized.append(int(value))
    return normalized


def require_identical_token_streams(
    streams: Mapping[str, Sequence[Any]],
) -> tuple[list[int], dict[str, Any]]:
    """Require elementwise equality, not merely matching length or digest."""

    if len(streams) != 2:
        raise ValueError("the frozen contract requires exactly two tokenizer streams")
    normalized = {
        label: _validate_token_array(values, name=label)
        for label, values in streams.items()
    }
    labels = list(normalized)
    left = normalized[labels[0]]
    right = normalized[labels[1]]
    if len(left) != len(right):
        raise RuntimeError(
            f"tokenizer stream lengths differ: {labels[0]}={len(left)}, "
            f"{labels[1]}={len(right)}"
        )
    mismatch = next(
        (index for index, (a, b) in enumerate(zip(left, right, strict=True)) if a != b),
        None,
    )
    if mismatch is not None:
        raise RuntimeError(f"tokenizer streams first differ at index {mismatch}")
    stream_hash = token_hash(left)
    if (
        len(left) != EXPECTED_TOKEN_STREAM_LENGTH
        or stream_hash != EXPECTED_TOKEN_STREAM_SHA256
    ):
        raise RuntimeError(
            "elementwise-identical tokenizers violate the frozen T/hash contract: "
            f"T={len(left)}, sha256={stream_hash}"
        )
    return left, {
        "labels_in_comparison_order": labels,
        "elementwise_equal": True,
        "compared_elements": len(left),
        "first_mismatch_index": None,
        "token_stream_length_T": len(left),
        "token_stream_sha256": stream_hash,
    }


def verify_tokenizer_files(
    model_path: Path, spec: Mapping[str, Any]
) -> list[dict[str, Any]]:
    evidence: list[dict[str, Any]] = []
    for relative_path, expected_sha256 in spec["files"].items():
        path = model_path / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"missing tokenizer file: {path}")
        observed_bytes = path.stat().st_size
        expected_bytes = int(spec["file_bytes"][relative_path])
        if observed_bytes != expected_bytes:
            raise RuntimeError(
                f"tokenizer byte-size mismatch for {spec['model_role']}/{relative_path}: "
                f"{observed_bytes} != {expected_bytes}"
            )
        observed_sha256 = canonicalized_sha256_file(path)
        if observed_sha256 != expected_sha256:
            raise RuntimeError(
                f"tokenizer SHA-256 mismatch for {spec['model_role']}/{relative_path}"
            )
        evidence.append(
            {
                "path": relative_path,
                "bytes": observed_bytes,
                "sha256": observed_sha256,
            }
        )
    return evidence


def build_identity_payload(
    *,
    tokenizer_evidence: Sequence[Mapping[str, Any]],
    comparison: Mapping[str, Any],
    dataset_summary: Mapping[str, Any],
    builder_sha256: str,
    e4_builder_sha256: str,
) -> dict[str, Any]:
    if len(tokenizer_evidence) != 2:
        raise ValueError("identity evidence requires exactly two tokenizers")
    return _with_canonical_hash(
        {
            "schema_version": IDENTITY_SCHEMA,
            "status": "verified",
            "protocol": _protocol_record(),
            "builder": {
                "path": "scripts/prepare_qwen_replication_wikitext.py",
                "sha256": builder_sha256,
                "e4_sampling_dependency_path": "scripts/prepare_e4_wikitext.py",
                "e4_sampling_dependency_sha256": e4_builder_sha256,
            },
            "dataset": dict(dataset_summary),
            "tokenizers": [dict(item) for item in tokenizer_evidence],
            "comparison": dict(comparison),
            "core_files_byte_identical": True,
            "tokenizer_config_files_byte_identical": False,
            "add_special_tokens": False,
            "tokenizer_only_execution": True,
            "model_forward_executed": False,
            "contains_decoded_text": False,
            "contains_token_id_arrays": False,
        }
    )


def _sample_id(selected: Mapping[str, int]) -> str:
    return (
        f"qwen25-wt2-s{int(selected['content_seed'])}-"
        f"r{int(selected['seed_rank']):02d}-g{int(selected['global_index']):03d}"
    )


def build_sample_manifest(
    token_stream: Sequence[int],
    *,
    dataset_evidence: Mapping[str, Any],
    tokenizer_identity_reference: Mapping[str, Any],
    builder_sha256: str,
    e4_builder_sha256: str,
) -> dict[str, Any]:
    stream = _validate_token_array(token_stream, name="token_stream")
    if (
        len(stream) != EXPECTED_TOKEN_STREAM_LENGTH
        or token_hash(stream) != EXPECTED_TOKEN_STREAM_SHA256
    ):
        raise RuntimeError("sample builder received a non-frozen Qwen token stream")

    selected, warmup_start, grid_size = e4_data.select_starts(len(stream))
    e4_data.assert_primary_windows_disjoint(selected)
    samples: list[dict[str, Any]] = []
    for selected_sample in selected:
        global_index = int(selected_sample["global_index"])
        regime = e4_data.build_regime_record(
            stream,
            sample_start=int(selected_sample["start"]),
            global_index=global_index,
            n_value=N_TOKENS,
            span_length=L_TOKENS,
            regime_salt=REGIME_SALT,
        )
        samples.append(
            {
                "sample_id": _sample_id(selected_sample),
                **{key: int(value) for key, value in selected_sample.items()},
                "regimes": {REGIME_NAME: regime},
            }
        )

    warmup_regime = e4_data.build_regime_record(
        stream,
        sample_start=warmup_start,
        global_index=90,
        n_value=N_TOKENS,
        span_length=L_TOKENS,
        regime_salt=REGIME_SALT,
    )
    seed_counts = Counter(int(sample["content_seed"]) for sample in samples)
    assertions = {
        "sample_count_90": len(samples) == 90,
        "seed_counts_30_each": seed_counts == Counter({11: 30, 23: 30, 47: 30}),
        "selected_starts_unique": len({sample["start"] for sample in samples}) == 90,
        "primary_windows_pairwise_disjoint": True,
        "all_bridges_locally_disjoint": all(
            sample["regimes"][REGIME_NAME]["bridge"][
                "source_indices_disjoint_from_local_C_A_B"
            ]
            for sample in samples
        ),
        "all_prefix_lengths_exact": True,
        "maximum_consumed_position_id_exactly_2623": all(
            sample["regimes"][REGIME_NAME]["maximum_consumed_position_id_with_B"]
            == 2_623
            for sample in samples
        ),
        "sample_ids_unique": len({sample["sample_id"] for sample in samples}) == 90,
    }
    if not all(assertions.values()):
        raise AssertionError(f"Qwen sample manifest assertions failed: {assertions}")

    return _with_canonical_hash(
        {
            "schema_version": SAMPLE_SCHEMA,
            "protocol": _protocol_record(),
            "dataset": dict(dataset_evidence),
            "tokenizer_identity": dict(tokenizer_identity_reference),
            "builder": {
                "path": "scripts/prepare_qwen_replication_wikitext.py",
                "sha256": builder_sha256,
                "e4_sampling_dependency_path": "scripts/prepare_e4_wikitext.py",
                "e4_sampling_dependency_sha256": e4_builder_sha256,
                "python": sys.version.replace("\n", " "),
            },
            "privacy_and_license": {
                "contains_decoded_text": False,
                "contains_parquet_rows": False,
                "contains_token_id_arrays": False,
                "contains_only_offsets_metadata_and_hashes": True,
                "license_metadata_discrepancy": (
                    "pinned YAML tags cc-by-sa-3.0 plus gfdl; README prose says "
                    "CC BY-SA 4.0"
                ),
            },
            "sampling": {
                "token_stream_length_T": len(stream),
                "candidate_grid_first": 128,
                "candidate_grid_stride": 704,
                "candidate_grid_size": grid_size,
                "content_seeds_in_order": list(CONTENT_SEEDS),
                "examples_per_seed": EXAMPLES_PER_SEED,
                "selected_examples": len(samples),
                "global_without_replacement": True,
                "primary_C_A_B_windows_pairwise_disjoint": True,
                "warmup_start": warmup_start,
                "warmup_global_index": 90,
            },
            "regime_definitions": {
                REGIME_NAME: {"n": N_TOKENS, "l": L_TOKENS, "b": B_TOKENS, "salt": 0}
            },
            "token_hash_algorithm": (
                "SHA-256 over UTF-8 canonical JSON integer list with sorted keys "
                "and separators comma/colon"
            ),
            "token_stream_sha256": token_hash(stream),
            "samples": samples,
            "warmup": {
                "sample_id": "qwen25-wt2-warmup-g090",
                "global_index": 90,
                "start": warmup_start,
                "regimes": {REGIME_NAME: warmup_regime},
            },
            "assertions": assertions,
        }
    )


def validate_sample_manifest(payload: Mapping[str, Any]) -> None:
    verify_canonical_payload(payload, name="Qwen sample manifest")
    if payload.get("schema_version") != SAMPLE_SCHEMA:
        raise RuntimeError("unexpected Qwen sample-manifest schema")
    if payload.get("protocol") != _protocol_record():
        raise RuntimeError("Qwen sample manifest references a different protocol")
    if payload.get("token_stream_sha256") != EXPECTED_TOKEN_STREAM_SHA256:
        raise RuntimeError("Qwen sample manifest names a different token stream")
    samples = payload.get("samples")
    if not isinstance(samples, list) or len(samples) != 90:
        raise RuntimeError("Qwen sample manifest must contain exactly 90 samples")
    ids: set[str] = set()
    counts: Counter[int] = Counter()
    for global_index, sample in enumerate(samples):
        if not isinstance(sample, dict):
            raise RuntimeError("Qwen sample entry is not an object")
        if sample.get("global_index") != global_index:
            raise RuntimeError("Qwen sample global indices are not canonical")
        sample_id = sample.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id.startswith("qwen25-wt2-"):
            raise RuntimeError("Qwen sample ID violates the frozen prefix")
        if sample_id in ids:
            raise RuntimeError("duplicate Qwen sample ID")
        ids.add(sample_id)
        seed = sample.get("content_seed")
        if seed not in CONTENT_SEEDS:
            raise RuntimeError("Qwen sample has an unknown content seed")
        counts[int(seed)] += 1
        regimes = sample.get("regimes")
        if not isinstance(regimes, dict) or set(regimes) != {REGIME_NAME}:
            raise RuntimeError(
                "Qwen sample must contain only the frozen primary regime"
            )
        regime = regimes[REGIME_NAME]
        exact = {
            "n": N_TOKENS,
            "l": L_TOKENS,
            "b": B_TOKENS,
            "source_span_start_in_prefix": 128,
            "target_span_start": N_TOKENS,
            "maximum_consumed_position_id_with_B": 2_623,
        }
        if any(regime.get(key) != value for key, value in exact.items()):
            raise RuntimeError(f"{sample_id} violates frozen regime coordinates")
        token_hashes = regime.get("token_hashes")
        if not isinstance(token_hashes, dict) or set(token_hashes) != {
            "C",
            "A",
            "B",
            "bridge",
            "target_prefix",
        }:
            raise RuntimeError(f"{sample_id} has incomplete token hashes")
        if any(
            not isinstance(value, str) or len(value) != 64
            for value in token_hashes.values()
        ):
            raise RuntimeError(f"{sample_id} contains an invalid token hash")
    if counts != Counter({11: 30, 23: 30, 47: 30}):
        raise RuntimeError(f"Qwen sample strata differ from 30/30/30: {counts}")
    warmup = payload.get("warmup")
    if (
        not isinstance(warmup, dict)
        or warmup.get("sample_id") != "qwen25-wt2-warmup-g090"
    ):
        raise RuntimeError("Qwen sample manifest lacks the frozen warmup")


def load_verified_sample_manifest(
    sample_manifest_path: Path,
    dataset_log_path: Path,
    tokenizer_identity_path: Path,
) -> dict[str, Any]:
    """Load the three artifacts and verify their complete hash-reference chain."""

    identity = json.loads(tokenizer_identity_path.read_text(encoding="utf-8"))
    sample = json.loads(sample_manifest_path.read_text(encoding="utf-8"))
    dataset_log = json.loads(dataset_log_path.read_text(encoding="utf-8"))
    verify_canonical_payload(identity, name="Qwen tokenizer identity")
    validate_sample_manifest(sample)
    verify_canonical_payload(dataset_log, name="Qwen dataset log")
    if identity.get("schema_version") != IDENTITY_SCHEMA:
        raise RuntimeError("unexpected tokenizer-identity schema")
    if dataset_log.get("schema_version") != DATASET_LOG_SCHEMA:
        raise RuntimeError("unexpected Qwen dataset-log schema")
    expected_identity = {
        "path": repository_relative(tokenizer_identity_path),
        "file_sha256": canonicalized_sha256_file(tokenizer_identity_path),
        "canonical_payload_sha256": identity[
            "canonical_payload_sha256_without_this_field"
        ],
    }
    expected_sample = {
        "path": repository_relative(sample_manifest_path),
        "file_sha256": canonicalized_sha256_file(sample_manifest_path),
        "canonical_payload_sha256": sample[
            "canonical_payload_sha256_without_this_field"
        ],
    }
    if dataset_log.get("tokenizer_identity") != expected_identity:
        raise RuntimeError("Qwen dataset log tokenizer-identity reference mismatch")
    if dataset_log.get("sample_manifest") != expected_sample:
        raise RuntimeError("Qwen dataset log sample-manifest reference mismatch")
    if sample.get("tokenizer_identity") != expected_identity:
        raise RuntimeError("Qwen sample manifest tokenizer-identity reference mismatch")
    if dataset_log.get("model_forward_executed") is not False:
        raise RuntimeError("Qwen dataset log does not attest tokenizer-only execution")
    return sample


def _dataset_and_raw_stream(dataset_root: Path) -> tuple[dict[str, Any], str]:
    try:
        import pyarrow
        import pyarrow.parquet as parquet
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as error:  # pragma: no cover - remote environment gate
        raise RuntimeError(
            "prepare Qwen replication data with requirements/data.txt and experiment.txt"
        ) from error
    if pyarrow.__version__ != EXPECTED_PYARROW_VERSION:
        raise RuntimeError(
            f"expected pyarrow {EXPECTED_PYARROW_VERSION}, got {pyarrow.__version__}"
        )
    info = HfApi().dataset_info(
        DATASET_REPO_ID, revision=DATASET_REVISION, files_metadata=True
    )
    if info.sha != DATASET_REVISION:
        raise RuntimeError(f"dataset revision mismatch: {info.sha}")
    data_path = Path(
        hf_hub_download(
            repo_id=DATASET_REPO_ID,
            filename=DATA_FILE,
            repo_type="dataset",
            revision=DATASET_REVISION,
            local_dir=dataset_root,
        )
    )
    readme_path = Path(
        hf_hub_download(
            repo_id=DATASET_REPO_ID,
            filename=README_FILE,
            repo_type="dataset",
            revision=DATASET_REVISION,
            local_dir=dataset_root,
        )
    )
    if data_path.stat().st_size != DATA_BYTES or canonicalized_sha256_file(data_path) != DATA_SHA256:
        raise RuntimeError("pinned WikiText-2 parquet verification failed")
    if canonicalized_sha256_file(readme_path) != README_SHA256:
        raise RuntimeError("pinned WikiText-2 README verification failed")
    rows = parquet.read_table(data_path, columns=["text"]).column("text").to_pylist()
    if len(rows) != EXPECTED_ROWS or any(not isinstance(row, str) for row in rows):
        raise RuntimeError("pinned WikiText-2 row count/type mismatch")
    raw_stream = "\n".join(rows)
    joined_hash = sha256_bytes(raw_stream.encode("utf-8"))
    if joined_hash != JOINED_UTF8_SHA256:
        raise RuntimeError("joined WikiText-2 UTF-8 hash mismatch")
    evidence = {
        "repo_id": DATASET_REPO_ID,
        "revision": DATASET_REVISION,
        "configuration": "wikitext-2-raw-v1",
        "split": "test",
        "file": DATA_FILE,
        "bytes": DATA_BYTES,
        "sha256": DATA_SHA256,
        "rows": EXPECTED_ROWS,
        "row_join": "newline between stored parquet rows",
        "joined_utf8_sha256": joined_hash,
        "readme_file": README_FILE,
        "readme_sha256": README_SHA256,
        "hf_last_modified": str(info.last_modified),
        "card_license_tags": ["cc-by-sa-3.0", "gfdl"],
        "readme_license_prose": "CC BY-SA 4.0",
        "raw_parquet_committed_to_repository": False,
        "pyarrow_version": pyarrow.__version__,
    }
    return evidence, raw_stream


def _encode_tokenizers(
    model_root: Path, raw_stream: str
) -> tuple[list[dict[str, Any]], dict[str, list[int]]]:
    try:
        from transformers import AutoTokenizer
    except ImportError as error:  # pragma: no cover - remote environment gate
        raise RuntimeError(
            "transformers is required for tokenizer-only preparation"
        ) from error

    evidence: list[dict[str, Any]] = []
    streams: dict[str, list[int]] = {}
    for spec in TOKENIZER_SPECS:
        model_path = model_root / str(spec["local_slug"]) / str(spec["revision"])
        files = verify_tokenizer_files(model_path, spec)
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        values = tokenizer.encode(raw_stream, add_special_tokens=False)
        if hasattr(values, "tolist"):
            values = values.tolist()
        normalized = _validate_token_array(values, name=str(spec["model_role"]))
        label = str(spec["model_role"])
        streams[label] = normalized
        evidence.append(
            {
                "model_role": label,
                "id": spec["model_id"],
                "revision": spec["revision"],
                "class": type(tokenizer).__name__,
                "add_special_tokens": False,
                "files": files,
                "token_stream_length_T": len(normalized),
                "token_stream_sha256": token_hash(normalized),
            }
        )
    return evidence, streams


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-root", type=Path, default=Path("artifacts/models"))
    parser.add_argument(
        "--dataset-root", type=Path, default=Path("artifacts/datasets/wikitext")
    )
    parser.add_argument(
        "--tokenizer-identity",
        type=Path,
        default=Path(
            "results/environment/remote/qwen_replication_tokenizer_identity.json"
        ),
    )
    parser.add_argument(
        "--sample-manifest",
        type=Path,
        default=Path(
            "results/e5b/qwen_replication_v1/qwen_wikitext2_replay_sample_manifest.json"
        ),
    )
    parser.add_argument(
        "--dataset-log",
        type=Path,
        default=Path(
            "results/environment/remote/qwen_replication_wikitext_dataset_manifest.json"
        ),
    )
    return parser.parse_args()


def _resolve(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def main() -> None:
    args = parse_args()
    model_root = _resolve(args.model_root)
    dataset_root = _resolve(args.dataset_root)
    identity_path = _resolve(args.tokenizer_identity)
    sample_path = _resolve(args.sample_manifest)
    dataset_log_path = _resolve(args.dataset_log)
    for path in (identity_path, sample_path, dataset_log_path):
        repository_relative(path)
        if path.exists():
            raise FileExistsError(f"refusing to overwrite immutable artifact: {path}")
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError(
            f"formal Qwen cohort selection requires CPython 3.12, got {sys.version}"
        )
    if canonicalized_sha256_file(PROTOCOL_PATH) != PROTOCOL_SHA256:
        raise RuntimeError("frozen Qwen replication protocol hash mismatch")

    dataset_evidence, raw_stream = _dataset_and_raw_stream(dataset_root)
    tokenizer_evidence, streams = _encode_tokenizers(model_root, raw_stream)
    token_stream, comparison = require_identical_token_streams(streams)
    builder_sha256 = canonicalized_sha256_file(Path(__file__))
    e4_builder_sha256 = canonicalized_sha256_file(E4_BUILDER_PATH)

    identity = build_identity_payload(
        tokenizer_evidence=tokenizer_evidence,
        comparison=comparison,
        dataset_summary=dataset_evidence,
        builder_sha256=builder_sha256,
        e4_builder_sha256=e4_builder_sha256,
    )
    identity_content = json_file_bytes(identity)
    identity_reference = {
        "path": repository_relative(identity_path),
        "file_sha256": sha256_bytes(identity_content),
        "canonical_payload_sha256": identity[
            "canonical_payload_sha256_without_this_field"
        ],
    }
    sample = build_sample_manifest(
        token_stream,
        dataset_evidence=dataset_evidence,
        tokenizer_identity_reference=identity_reference,
        builder_sha256=builder_sha256,
        e4_builder_sha256=e4_builder_sha256,
    )
    sample_content = json_file_bytes(sample)
    sample_reference = {
        "path": repository_relative(sample_path),
        "file_sha256": sha256_bytes(sample_content),
        "canonical_payload_sha256": sample[
            "canonical_payload_sha256_without_this_field"
        ],
    }
    dataset_log = _with_canonical_hash(
        {
            "schema_version": DATASET_LOG_SCHEMA,
            "status": "verified",
            "protocol": _protocol_record(),
            "builder": {
                "path": "scripts/prepare_qwen_replication_wikitext.py",
                "sha256": builder_sha256,
                "e4_sampling_dependency_path": "scripts/prepare_e4_wikitext.py",
                "e4_sampling_dependency_sha256": e4_builder_sha256,
            },
            "dataset": dataset_evidence,
            "tokenizer_identity": identity_reference,
            "sample_manifest": sample_reference,
            "tokenizer_only_execution": True,
            "model_forward_executed": False,
            "contains_decoded_text": False,
            "contains_token_id_arrays": False,
        }
    )
    dataset_log_content = json_file_bytes(dataset_log)

    atomic_create_bytes(identity_path, identity_content)
    atomic_create_bytes(sample_path, sample_content)
    atomic_create_bytes(dataset_log_path, dataset_log_content)
    load_verified_sample_manifest(sample_path, dataset_log_path, identity_path)
    print(
        json.dumps(
            {
                "status": "verified",
                "model_forward_executed": False,
                "T": len(token_stream),
                "token_stream_sha256": token_hash(token_stream),
                "samples": len(sample["samples"]),
                "tokenizer_identity": identity_reference,
                "sample_manifest": sample_reference,
                "dataset_log": {
                    "path": repository_relative(dataset_log_path),
                    "file_sha256": sha256_bytes(dataset_log_content),
                    "canonical_payload_sha256": dataset_log[
                        "canonical_payload_sha256_without_this_field"
                    ],
                },
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
