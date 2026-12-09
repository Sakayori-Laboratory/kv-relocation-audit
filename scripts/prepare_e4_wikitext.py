#!/usr/bin/env python3
"""Download, verify, and hash-only sample WikiText-2 for frozen E4.

This script performs no model forward and emits no decoded dataset text or
token-ID arrays.  It implements the exact selection and cyclic-bridge formulas
in ``experiments/E4_PROTOCOL.md`` and writes an immutable offset/hash manifest.
"""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import hashlib
import json
import os
import random
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = PROJECT_ROOT / "experiments/E4_PROTOCOL.md"
PROTOCOL_SHA256 = "f880b82e8dc28d56287986f9337e629223a014b1ec207c8093da306d51bbbb7c"
REPO_ID = "Salesforce/wikitext"
REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
DATA_FILE = "wikitext-2-raw-v1/test-00000-of-00001.parquet"
README_FILE = "README.md"
DATA_BYTES = 732_610
DATA_SHA256 = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
EXPECTED_ROWS = 4_358
CONTENT_SEEDS = (11, 23, 47)
EXAMPLES_PER_SEED = 30
CONTEXT_TOKENS = 128
PRIMARY_L = 512
LOW_L = 32
B_TOKENS = 64
GRID_STRIDE = CONTEXT_TOKENS + PRIMARY_L + B_TOKENS
REGIMES = {
    "primary_n2048_l512": {"n": 2048, "l": 512, "salt": 0},
    "low_copy_n2048_l32": {"n": 2048, "l": 32, "salt": 7919},
    "long_negative_n7616_l512": {"n": 7616, "l": 512, "salt": 15401},
}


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
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def repository_relative(path: Path) -> str:
    """Return a stable repository-relative POSIX path or reject the output."""

    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError as error:
        raise ValueError(f"artifact path must remain inside repository: {path}") from error


def write_json_atomic(path: Path, value: Any) -> None:
    """Atomically publish a complete JSON artifact from the same filesystem."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_name = handle.name
            json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
        temporary_name = None
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)


def token_hash(token_ids: Sequence[int]) -> str:
    return canonical_sha256([int(token_id) for token_id in token_ids])


def candidate_grid(token_stream_length: int) -> list[int]:
    if token_stream_length < CONTEXT_TOKENS + PRIMARY_L + B_TOKENS:
        raise ValueError("token stream is too short for one primary sample")
    output = []
    k = 0
    while True:
        start = CONTEXT_TOKENS + GRID_STRIDE * k
        if start + PRIMARY_L + B_TOKENS > token_stream_length:
            break
        output.append(start)
        k += 1
    return output


def select_starts(token_stream_length: int) -> tuple[list[dict[str, int]], int, int]:
    grid = candidate_grid(token_stream_length)
    required = len(CONTENT_SEEDS) * EXAMPLES_PER_SEED + 1
    if len(grid) < required:
        raise ValueError(f"grid has {len(grid)} starts but {required} are required")
    available = list(grid)
    selected: list[dict[str, int]] = []
    global_index = 0
    for content_seed in CONTENT_SEEDS:
        candidates = list(available)
        random.Random(content_seed).shuffle(candidates)
        chosen = candidates[:EXAMPLES_PER_SEED]
        chosen_set = set(chosen)
        available = [start for start in available if start not in chosen_set]
        for seed_rank, start in enumerate(chosen):
            selected.append(
                {
                    "global_index": global_index,
                    "content_seed": content_seed,
                    "seed_rank": seed_rank,
                    "start": start,
                }
            )
            global_index += 1
    warmup_start = min(available)
    return selected, warmup_start, len(grid)


def circular_indices(start: int, length: int, modulus: int) -> list[int]:
    if modulus <= 0 or not 0 <= start < modulus or length < 0:
        raise ValueError("invalid circular interval")
    return [(start + offset) % modulus for offset in range(length)]


def choose_bridge_indices(
    *,
    token_stream_length: int,
    sample_start: int,
    global_index: int,
    n_value: int,
    span_length: int,
    regime_salt: int,
) -> tuple[list[int], dict[str, Any]]:
    bridge_length = n_value - CONTEXT_TOKENS - span_length - B_TOKENS
    if bridge_length < 0:
        raise ValueError("negative bridge length")
    local_indices = set(
        range(
            sample_start - CONTEXT_TOKENS,
            sample_start + span_length + B_TOKENS,
        )
    )
    initial_start = (
        sample_start
        + token_stream_length // 2
        + 104_729 * global_index
        + regime_salt
    ) % token_stream_length
    for attempt in range(token_stream_length):
        accepted_start = (initial_start + attempt) % token_stream_length
        indices = circular_indices(
            accepted_start, bridge_length, token_stream_length
        )
        if local_indices.isdisjoint(indices):
            return indices, {
                "length": bridge_length,
                "initial_cyclic_start": initial_start,
                "accepted_cyclic_start": accepted_start,
                "attempts_before_accept": attempt,
                "wraps_stream_end": bool(
                    accepted_start + bridge_length > token_stream_length
                ),
                "source_indices_disjoint_from_local_C_A_B": True,
            }
    raise RuntimeError("no disjoint cyclic bridge exists")


def build_regime_record(
    token_stream: Sequence[int],
    *,
    sample_start: int,
    global_index: int,
    n_value: int,
    span_length: int,
    regime_salt: int,
) -> dict[str, Any]:
    stream_length = len(token_stream)
    c_start = sample_start - CONTEXT_TOKENS
    c_end = sample_start
    a_start = sample_start
    a_end = sample_start + span_length
    b_start = a_end
    b_end = b_start + B_TOKENS
    if c_start < 0 or b_end > stream_length:
        raise IndexError("sample interval is outside token stream")
    context = tuple(int(value) for value in token_stream[c_start:c_end])
    span = tuple(int(value) for value in token_stream[a_start:a_end])
    continuation = tuple(int(value) for value in token_stream[b_start:b_end])
    bridge_indices, bridge_metadata = choose_bridge_indices(
        token_stream_length=stream_length,
        sample_start=sample_start,
        global_index=global_index,
        n_value=n_value,
        span_length=span_length,
        regime_salt=regime_salt,
    )
    bridge = tuple(int(token_stream[index]) for index in bridge_indices)
    prefix = context + span + continuation + bridge
    if len(context) != CONTEXT_TOKENS or len(span) != span_length:
        raise AssertionError("C/A length invariant failed")
    if len(continuation) != B_TOKENS or len(prefix) != n_value:
        raise AssertionError("B/prefix length invariant failed")
    return {
        "n": n_value,
        "l": span_length,
        "b": B_TOKENS,
        "copy_ratio": span_length / (span_length + B_TOKENS),
        "source_span_start_in_prefix": CONTEXT_TOKENS,
        "target_span_start": n_value,
        "stream_intervals": {
            "C": [c_start, c_end],
            "A": [a_start, a_end],
            "B": [b_start, b_end],
        },
        "bridge": bridge_metadata,
        "token_hashes": {
            "C": token_hash(context),
            "A": token_hash(span),
            "B": token_hash(continuation),
            "bridge": token_hash(bridge),
            "target_prefix": token_hash(prefix),
        },
        "maximum_consumed_position_id_with_B": n_value
        + span_length
        + B_TOKENS
        - 1,
    }


def assert_primary_windows_disjoint(samples: Sequence[dict[str, Any]]) -> None:
    intervals = sorted(
        (
            int(sample["start"]) - CONTEXT_TOKENS,
            int(sample["start"]) + PRIMARY_L + B_TOKENS,
            int(sample["global_index"]),
        )
        for sample in samples
    )
    for left, right in zip(intervals, intervals[1:], strict=False):
        if left[1] > right[0]:
            raise AssertionError(
                f"primary windows overlap: global {left[2]} and {right[2]}"
            )


def build_sample_manifest(
    token_stream: Sequence[int],
    *,
    dataset_evidence: dict[str, Any],
    tokenizer_evidence: dict[str, Any],
    builder_sha256: str,
) -> dict[str, Any]:
    selected, warmup_start, grid_size = select_starts(len(token_stream))
    assert_primary_windows_disjoint(selected)
    samples = []
    for selected_sample in selected:
        global_index = int(selected_sample["global_index"])
        sample_start = int(selected_sample["start"])
        sample_id = (
            f"wt2-s{selected_sample['content_seed']}-"
            f"r{selected_sample['seed_rank']:02d}-g{global_index:03d}"
        )
        regimes = {
            name: build_regime_record(
                token_stream,
                sample_start=sample_start,
                global_index=global_index,
                n_value=int(specification["n"]),
                span_length=int(specification["l"]),
                regime_salt=int(specification["salt"]),
            )
            for name, specification in REGIMES.items()
            if name != "long_negative_n7616_l512" or global_index < 10
        }
        samples.append(
            {
                "sample_id": sample_id,
                **selected_sample,
                "regimes": regimes,
            }
        )

    warmup_regimes = {
        name: build_regime_record(
            token_stream,
            sample_start=warmup_start,
            global_index=90,
            n_value=int(specification["n"]),
            span_length=int(specification["l"]),
            regime_salt=int(specification["salt"]),
        )
        for name, specification in REGIMES.items()
    }
    payload: dict[str, Any] = {
        "schema_version": "e4-wikitext2-replay-samples-v1",
        "protocol": {
            "path": "experiments/E4_PROTOCOL.md",
            "sha256": PROTOCOL_SHA256,
            "version": "e4-wikitext2-replay-lm-v1.0",
        },
        "dataset": dataset_evidence,
        "tokenizer": tokenizer_evidence,
        "builder": {
            "path": "scripts/prepare_e4_wikitext.py",
            "sha256": builder_sha256,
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
            "token_stream_length_T": len(token_stream),
            "candidate_grid_first": CONTEXT_TOKENS,
            "candidate_grid_stride": GRID_STRIDE,
            "candidate_grid_size": grid_size,
            "content_seeds_in_order": list(CONTENT_SEEDS),
            "examples_per_seed": EXAMPLES_PER_SEED,
            "selected_examples": len(samples),
            "global_without_replacement": True,
            "primary_C_A_B_windows_pairwise_disjoint": True,
            "warmup_start": warmup_start,
            "warmup_global_index": 90,
        },
        "regime_definitions": REGIMES,
        "token_hash_algorithm": (
            "SHA-256 over UTF-8 canonical JSON integer list with sorted keys and "
            "separators comma/colon"
        ),
        "token_stream_sha256": token_hash(token_stream),
        "samples": samples,
        "warmup": {
            "sample_id": "wt2-warmup-g090",
            "global_index": 90,
            "start": warmup_start,
            "regimes": warmup_regimes,
        },
        "assertions": {
            "sample_count_90": len(samples) == 90,
            "seed_counts_30_each": {
                str(seed): sum(sample["content_seed"] == seed for sample in samples)
                == EXAMPLES_PER_SEED
                for seed in CONTENT_SEEDS
            },
            "selected_starts_unique": len({sample["start"] for sample in samples})
            == len(samples),
            "primary_windows_pairwise_disjoint": True,
            "all_bridges_locally_disjoint": all(
                regime["bridge"]["source_indices_disjoint_from_local_C_A_B"]
                for sample in samples
                for regime in sample["regimes"].values()
            ),
            "all_prefix_lengths_exact": True,
            "maximum_position_id_at_most_8191": max(
                regime["maximum_consumed_position_id_with_B"]
                for sample in samples
                for regime in sample["regimes"].values()
            )
            <= 8191,
        },
    }
    if not all(payload["assertions"]["seed_counts_30_each"].values()) or not all(
        value
        for key, value in payload["assertions"].items()
        if key != "seed_counts_30_each"
    ):
        raise AssertionError("sample manifest assertions failed")
    payload["canonical_payload_sha256_without_this_field"] = canonical_sha256(payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-root",
        type=Path,
        default=Path("artifacts/models/smollm2-1.7b-base"),
    )
    parser.add_argument(
        "--model-revision",
        default="effd688a12921b4cc83e3312b6feb579f70f9c71",
    )
    parser.add_argument(
        "--dataset-root", type=Path, default=Path("artifacts/datasets/wikitext")
    )
    parser.add_argument(
        "--sample-manifest",
        type=Path,
        default=Path("results/e4/wikitext2_replay_sample_manifest.json"),
    )
    parser.add_argument(
        "--dataset-log",
        type=Path,
        default=Path("results/environment/remote/e4_wikitext_dataset_manifest.json"),
    )
    args = parser.parse_args()
    if args.sample_manifest.exists() or args.dataset_log.exists():
        raise FileExistsError("refusing to overwrite an E4 data/manifest artifact")
    if canonicalized_sha256_file(PROTOCOL_PATH) != PROTOCOL_SHA256:
        raise RuntimeError("frozen E4 protocol hash mismatch")

    try:
        import pyarrow
        import pyarrow.parquet as parquet
        from huggingface_hub import HfApi, hf_hub_download
        from transformers import AutoTokenizer
    except ImportError as error:
        raise RuntimeError(
            "prepare E4 data with requirements/data.txt in the locked environment"
        ) from error
    if pyarrow.__version__ != "25.0.0":
        raise RuntimeError(f"expected pyarrow 25.0.0, got {pyarrow.__version__}")

    info = HfApi().dataset_info(REPO_ID, revision=REVISION, files_metadata=True)
    if info.sha != REVISION:
        raise RuntimeError(f"dataset revision mismatch: {info.sha}")
    data_path = Path(
        hf_hub_download(
            repo_id=REPO_ID,
            filename=DATA_FILE,
            repo_type="dataset",
            revision=REVISION,
            local_dir=args.dataset_root,
        )
    )
    readme_path = Path(
        hf_hub_download(
            repo_id=REPO_ID,
            filename=README_FILE,
            repo_type="dataset",
            revision=REVISION,
            local_dir=args.dataset_root,
        )
    )
    observed_size = data_path.stat().st_size
    observed_sha256 = canonicalized_sha256_file(data_path)
    if observed_size != DATA_BYTES or observed_sha256 != DATA_SHA256:
        raise RuntimeError(
            f"pinned parquet mismatch: size={observed_size}, sha256={observed_sha256}"
        )

    table = parquet.read_table(data_path, columns=["text"])
    rows = table.column("text").to_pylist()
    if len(rows) != EXPECTED_ROWS or any(not isinstance(row, str) for row in rows):
        raise RuntimeError("pinned parquet row count/type mismatch")
    raw_stream = "\n".join(rows)
    model_path = args.model_root / args.model_revision
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    token_stream = tokenizer.encode(raw_stream, add_special_tokens=False)
    if hasattr(token_stream, "tolist"):
        token_stream = token_stream.tolist()
    token_stream = [int(token_id) for token_id in token_stream]
    builder_sha256 = canonicalized_sha256_file(Path(__file__))
    dataset_evidence = {
        "repo_id": REPO_ID,
        "revision": REVISION,
        "configuration": "wikitext-2-raw-v1",
        "split": "test",
        "file": DATA_FILE,
        "bytes": observed_size,
        "sha256": observed_sha256,
        "rows": len(rows),
        "row_join": "newline between stored parquet rows",
        "joined_utf8_sha256": hashlib.sha256(raw_stream.encode("utf-8")).hexdigest(),
        "readme_file": README_FILE,
        "readme_sha256": canonicalized_sha256_file(readme_path),
        "hf_last_modified": str(info.last_modified),
        "card_license_tags": ["cc-by-sa-3.0", "gfdl"],
        "readme_license_prose": "CC BY-SA 4.0",
        "raw_parquet_committed_to_repository": False,
        "pyarrow_version": pyarrow.__version__,
    }
    tokenizer_files = [
        model_path / name
        for name in (
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
            "special_tokens_map.json",
        )
        if (model_path / name).exists()
    ]
    tokenizer_evidence = {
        "id": "HuggingFaceTB/SmolLM2-1.7B",
        "revision": args.model_revision,
        "class": type(tokenizer).__name__,
        "add_special_tokens": False,
        "files": [
            {
                "path": path.name,
                "bytes": path.stat().st_size,
                "sha256": canonicalized_sha256_file(path),
            }
            for path in tokenizer_files
        ],
    }
    sample_manifest = build_sample_manifest(
        token_stream,
        dataset_evidence=dataset_evidence,
        tokenizer_evidence=tokenizer_evidence,
        builder_sha256=builder_sha256,
    )
    sample_manifest_repo_path = repository_relative(args.sample_manifest)
    repository_relative(args.dataset_log)
    write_json_atomic(args.sample_manifest, sample_manifest)
    dataset_log = {
        "schema_version": "e4-wikitext2-dataset-download-v1",
        "status": "verified",
        "protocol_sha256": PROTOCOL_SHA256,
        "builder_sha256": builder_sha256,
        "dataset": dataset_evidence,
        "tokenizer": tokenizer_evidence,
        "sample_manifest": {
            "path": sample_manifest_repo_path,
            "file_sha256": canonicalized_sha256_file(args.sample_manifest),
            "canonical_payload_sha256": sample_manifest[
                "canonical_payload_sha256_without_this_field"
            ],
        },
        "model_forward_executed": False,
    }
    write_json_atomic(args.dataset_log, dataset_log)
    print(
        json.dumps(
            {
                "status": "verified",
                "T": len(token_stream),
                "grid_size": sample_manifest["sampling"]["candidate_grid_size"],
                "samples": len(sample_manifest["samples"]),
                "sample_manifest": str(args.sample_manifest),
                "sample_manifest_sha256": canonicalized_sha256_file(args.sample_manifest),
                "canonical_payload_sha256": sample_manifest[
                    "canonical_payload_sha256_without_this_field"
                ],
            }
        )
    )


if __name__ == "__main__":
    main()
