#!/usr/bin/env python3
"""Frozen E4 WikiText-2 replay task for SmolLM2 PF versus raw TX-B1.

The public-data sample manifest is immutable and contains only reproducible
offsets and token hashes.  This runner rebuilds every token sequence from the
pinned parquet/tokenizer, verifies every declared hash before loading the
model, and writes one append-only case artifact per sample/regime.  Input
prefill is timed separately.  Recorded PF/TX-B1 order is fixed globally before
sharding, so two guarded GPU processes cannot change the paired experiment.

Raw case artifacts deliberately contain no corpus, prediction, or gold token-ID
arrays.  Boolean correctness arrays, per-token NLL/distribution metrics, and
sequence hashes retain all preregistered analyses without republishing text.
"""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import tempfile
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import transformers
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

import e1_oracle_benchmark as e1  # noqa: E402
from direct_kv.hf_qwen import (  # noqa: E402
    cache_sequence_length,
    clone_dynamic_cache,
    remap_post_rope_keys,
)
from direct_kv.hf_rope import native_rotary_cos_sin, rotary_family  # noqa: E402
from e2_transplant_quality import sha256_file  # noqa: E402


SCHEMA_VERSION = "e4-wikitext2-replay-case-v1"
RUN_SCHEMA_VERSION = "e4-wikitext2-replay-run-v1"
SHARD_SCHEMA_VERSION = "e4-wikitext2-replay-shard-v1"
METHODS = ("pf", "tx_b1")
REGIME_ORDER = (
    "primary_n2048_l512",
    "low_copy_n2048_l32",
    "long_negative_n7616_l512",
)
REGIME_SALTS = {
    "primary_n2048_l512": 0,
    "low_copy_n2048_l32": 7919,
    "long_negative_n7616_l512": 15401,
}
CONTINUATION_TOKENS = 64
DEFAULT_WARMUPS = 10
FROZEN_ORDER_SEED = 20260720
EXPECTED_TRANSFORMERS_VERSION = "5.14.1"
EXPECTED_PYARROW_VERSION = "25.0.0"

PROTOCOL_SHA256 = "f880b82e8dc28d56287986f9337e629223a014b1ec207c8093da306d51bbbb7c"
SAMPLE_MANIFEST_SHA256 = "a5c268fe349d038f70821bef051cc1a2114e06f2f8bcf74250014917ecd220e8"
SAMPLE_CANONICAL_SHA256 = "bfa6efe6b7a458439ee33103eee96be4c503eef85cc83765d83cff3de4dff93b"
DATASET_LOG_SHA256 = "b0f60b1132215968813ae0c88ab397674f7b11764c6b770bc4bb7be1bbc52ce4"
DATASET_SHA256 = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
DATASET_BYTES = 732_610
DATASET_ROWS = 4_358
DATA_FILE = "wikitext-2-raw-v1/test-00000-of-00001.parquet"
MODEL_REVISION = "effd688a12921b4cc83e3312b6feb579f70f9c71"
FROZEN_SOURCE_SHA256 = {
    "protocol": PROTOCOL_SHA256,
    "model_config": "eb3b4a2c15466a2cd5851799531689c8af4a7b1bbdce98d4cf98e939fc2c32fe",
    "generic_rope_helper": "89422a67247c0ed50dc492f62184a678c409edf9a196ee6c19a033ad28e3026c",
    "second_model_e2_driver": "0a3301138f74e11aa4e036969b7c08a4bb9026602bb0ba777d8b38404cfca8be",
    "matched_e1_driver": "c79b0658f3f3ac86de5920cb9a3c89960e58f01eb69688edcf8c64723332c1f3",
    "e4_analyzer": "3b0ac0c86ea4315157ca6f6f0deecc75fa211c1eab851fba79832b800067e3bf",
    "e4_analyzer_tests": "eba44eb8071ebd87cb2b04dd207efb831146f9a0a6ce3b8c3f111d8bb4ae7922",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def token_hash(token_ids: Sequence[int]) -> str:
    return canonical_sha256([int(token_id) for token_id in token_ids])


def resolve_project_path(path: Path) -> Path:
    """Resolve CLI paths consistently against the repository root."""

    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def atomic_replace_json(path: Path, payload: Any) -> None:
    """Durably replace a mutable progress artifact without partial JSON."""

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
            json.dump(
                payload,
                handle,
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
        temporary_name = None
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)


def atomic_create_json(path: Path, payload: Any) -> None:
    """Publish an immutable JSON artifact atomically and never overwrite it."""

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
            json.dump(
                payload,
                handle,
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary_name, path)
        Path(temporary_name).unlink()
        temporary_name = None
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)


def load_verified_sample_manifest(path: Path) -> dict[str, Any]:
    if canonicalized_sha256_file(path) != SAMPLE_MANIFEST_SHA256:
        raise RuntimeError("frozen E4 sample-manifest file hash mismatch")
    payload = json.loads(path.read_text(encoding="utf-8"))
    claimed = payload.get("canonical_payload_sha256_without_this_field")
    canonical_payload = dict(payload)
    canonical_payload.pop("canonical_payload_sha256_without_this_field", None)
    if canonical_sha256(canonical_payload) != claimed or claimed != SAMPLE_CANONICAL_SHA256:
        raise RuntimeError("frozen E4 sample-manifest canonical hash mismatch")
    if payload.get("protocol", {}).get("sha256") != PROTOCOL_SHA256:
        raise RuntimeError("sample manifest references the wrong protocol")
    if len(payload.get("samples", [])) != 90:
        raise RuntimeError("sample manifest must contain exactly 90 selected examples")
    return payload


def verify_dataset_log(path: Path) -> dict[str, Any]:
    if canonicalized_sha256_file(path) != DATASET_LOG_SHA256:
        raise RuntimeError("frozen E4 dataset-log hash mismatch")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "verified" or payload.get("model_forward_executed") is not False:
        raise RuntimeError("dataset log is not the verified no-forward artifact")
    declared = payload.get("sample_manifest", {})
    if declared.get("file_sha256") != SAMPLE_MANIFEST_SHA256:
        raise RuntimeError("dataset log references a different sample manifest")
    return payload


def verify_tokenizer_files(model_path: Path, manifest: dict[str, Any]) -> None:
    for evidence in manifest["tokenizer"]["files"]:
        path = model_path / str(evidence["path"])
        if not path.is_file():
            raise FileNotFoundError(f"missing frozen tokenizer file: {path}")
        if path.stat().st_size != int(evidence["bytes"]):
            raise RuntimeError(f"tokenizer byte-size mismatch: {path}")
        if canonicalized_sha256_file(path) != evidence["sha256"]:
            raise RuntimeError(f"tokenizer SHA-256 mismatch: {path}")


def verify_model_files(model_path: Path, model_manifest_path: Path) -> None:
    """Bind the loaded local checkpoint to the already recorded revision files."""

    payload = json.loads(model_manifest_path.read_text(encoding="utf-8"))
    if payload.get("model_revision") != MODEL_REVISION:
        raise RuntimeError("local model manifest names the wrong revision")
    for evidence in payload.get("files", []):
        path = model_path / str(evidence["path"])
        if not path.is_file():
            raise FileNotFoundError(f"missing frozen model file: {path}")
        if path.stat().st_size != int(evidence["size_bytes"]):
            raise RuntimeError(f"model byte-size mismatch: {path}")
        if canonicalized_sha256_file(path) != evidence["sha256"]:
            raise RuntimeError(f"model SHA-256 mismatch: {path}")


def rebuild_token_stream(
    dataset_root: Path,
    tokenizer: Any,
    manifest: dict[str, Any],
) -> list[int]:
    try:
        import pyarrow  # pylint: disable=import-outside-toplevel
        import pyarrow.parquet as parquet  # pylint: disable=import-outside-toplevel
    except ImportError as error:  # pragma: no cover - explicit remote dependency gate
        raise RuntimeError("E4 requires requirements/data.txt") from error
    if pyarrow.__version__ != EXPECTED_PYARROW_VERSION:
        raise RuntimeError(
            f"expected pyarrow {EXPECTED_PYARROW_VERSION}, got {pyarrow.__version__}"
        )
    data_path = dataset_root / DATA_FILE
    if data_path.stat().st_size != DATASET_BYTES or canonicalized_sha256_file(data_path) != DATASET_SHA256:
        raise RuntimeError("pinned WikiText-2 parquet verification failed")
    rows = parquet.read_table(data_path, columns=["text"]).column("text").to_pylist()
    if len(rows) != DATASET_ROWS or any(not isinstance(row, str) for row in rows):
        raise RuntimeError("pinned WikiText-2 row count/type mismatch")
    raw_stream = "\n".join(rows)
    if hashlib.sha256(raw_stream.encode("utf-8")).hexdigest() != manifest["dataset"][
        "joined_utf8_sha256"
    ]:
        raise RuntimeError("joined WikiText-2 UTF-8 hash mismatch")
    token_ids = tokenizer.encode(raw_stream, add_special_tokens=False)
    if hasattr(token_ids, "tolist"):
        token_ids = token_ids.tolist()
    token_stream = [int(token_id) for token_id in token_ids]
    if len(token_stream) != int(manifest["sampling"]["token_stream_length_T"]):
        raise RuntimeError("rebuilt WikiText-2 token-stream length mismatch")
    if token_hash(token_stream) != manifest["token_stream_sha256"]:
        raise RuntimeError("rebuilt WikiText-2 token-stream hash mismatch")
    return token_stream


def reconstruct_regime_tokens(
    token_stream: Sequence[int],
    sample: dict[str, Any],
    regime: str,
) -> dict[str, tuple[int, ...]]:
    """Rebuild C/A/B/bridge/prefix and verify every frozen per-sample hash."""

    if regime not in sample.get("regimes", {}):
        raise KeyError(f"sample {sample.get('sample_id')} lacks regime {regime}")
    record = sample["regimes"][regime]
    intervals = record["stream_intervals"]

    def interval(name: str) -> tuple[int, ...]:
        start, end = (int(value) for value in intervals[name])
        if not 0 <= start <= end <= len(token_stream):
            raise IndexError(f"{name} interval lies outside rebuilt token stream")
        return tuple(int(value) for value in token_stream[start:end])

    context = interval("C")
    span = interval("A")
    continuation = interval("B")
    bridge_metadata = record["bridge"]
    bridge_start = int(bridge_metadata["accepted_cyclic_start"])
    bridge_length = int(bridge_metadata["length"])
    bridge_indices = [
        (bridge_start + offset) % len(token_stream) for offset in range(bridge_length)
    ]
    local_indices = set(range(*map(int, intervals["C"])))
    local_indices.update(range(*map(int, intervals["A"])))
    local_indices.update(range(*map(int, intervals["B"])))
    if not local_indices.isdisjoint(bridge_indices):
        raise RuntimeError("manifest bridge is not disjoint from local C/A/B")
    bridge = tuple(int(token_stream[index]) for index in bridge_indices)
    prefix = context + span + continuation + bridge
    rebuilt = {
        "C": context,
        "A": span,
        "B": continuation,
        "bridge": bridge,
        "target_prefix": prefix,
    }
    expected_lengths = {
        "C": 128,
        "A": int(record["l"]),
        "B": CONTINUATION_TOKENS,
        "bridge": bridge_length,
        "target_prefix": int(record["n"]),
    }
    for name, values in rebuilt.items():
        if len(values) != expected_lengths[name]:
            raise RuntimeError(f"rebuilt {name} length mismatch")
        if token_hash(values) != record["token_hashes"][name]:
            raise RuntimeError(
                f"sample {sample.get('sample_id')} {regime} {name} hash mismatch"
            )
    if tuple(prefix[128 : 128 + len(span)]) != span:
        raise RuntimeError("source span is absent at frozen prefix position 128")
    if int(record["source_span_start_in_prefix"]) != 128:
        raise RuntimeError("source span start differs from frozen protocol")
    if int(record["target_span_start"]) != len(prefix):
        raise RuntimeError("target span start differs from prefix length")
    return rebuilt


def verify_all_manifest_token_hashes(
    token_stream: Sequence[int], manifest: dict[str, Any]
) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for sample in manifest["samples"]:
        for regime in sample["regimes"]:
            reconstruct_regime_tokens(token_stream, sample, regime)
            counts[regime] += 1
    for regime in REGIME_ORDER:
        reconstruct_regime_tokens(token_stream, manifest["warmup"], regime)
    expected = {
        "primary_n2048_l512": 90,
        "low_copy_n2048_l32": 90,
        "long_negative_n7616_l512": 10,
    }
    if dict(counts) != expected:
        raise RuntimeError(f"unexpected E4 regime counts: {dict(counts)}")
    return dict(counts)


def frozen_case_plan(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Assign recorded method orders before any shard filtering."""

    plan: list[dict[str, Any]] = []
    for regime in REGIME_ORDER:
        rng = random.Random(FROZEN_ORDER_SEED + REGIME_SALTS[regime])
        for sample in manifest["samples"]:
            if regime not in sample["regimes"]:
                continue
            order = list(METHODS)
            rng.shuffle(order)
            plan.append(
                {
                    "case_id": f"{regime}--{sample['sample_id']}",
                    "sample_id": sample["sample_id"],
                    "global_index": int(sample["global_index"]),
                    "content_seed": int(sample["content_seed"]),
                    "regime": regime,
                    "method_order": order,
                }
            )
    if len(plan) != 190 or len({entry["case_id"] for entry in plan}) != 190:
        raise RuntimeError("frozen E4 plan must contain 190 unique cases")
    return plan


def shard_case_plan(
    plan: Sequence[dict[str, Any]], *, shard_index: int, num_shards: int
) -> list[dict[str, Any]]:
    if num_shards <= 0 or not 0 <= shard_index < num_shards:
        raise ValueError("invalid shard index/count")
    return [
        dict(entry)
        for entry in plan
        if int(entry["global_index"]) % num_shards == shard_index
    ]


def shard_directory(output_root: Path, *, shard_index: int, num_shards: int) -> Path:
    return output_root / f"shard_{shard_index:03d}_of_{num_shards:03d}"


def case_artifact_path(
    output_root: Path,
    plan_entry: dict[str, Any],
    *,
    shard_index: int,
    num_shards: int,
) -> Path:
    """Use analyzer-compatible ``shard_*/cases/*.json`` append-only paths."""

    return (
        shard_directory(
            output_root, shard_index=shard_index, num_shards=num_shards
        )
        / "cases"
        / f"{plan_entry['case_id']}.json"
    )


def generic_cache_ops() -> dict[str, Any]:
    return {
        "cache_sequence_length": cache_sequence_length,
        "clone_dynamic_cache": clone_dynamic_cache,
        "qwen2_rotary_cos_sin": native_rotary_cos_sin,
        "remap_post_rope_keys": remap_post_rope_keys,
    }


def _validate_output_cache_length(expected: int) -> Callable[[Any], None]:
    def validate(result: Any) -> None:
        cache, generated = result
        if cache_sequence_length(cache) != expected:
            raise AssertionError("timed task returned an unexpected cache length")
        if generated.shape != (1, CONTINUATION_TOKENS):
            raise AssertionError("timed task did not generate exactly 64 tokens")

    return validate


def _replay_output(
    method: str,
    *,
    model: Any,
    prefix_cache: Any,
    source_layers: Sequence[tuple[torch.Tensor, torch.Tensor]],
    source_start: int,
    n_value: int,
    span_ids: torch.Tensor,
    logit_kwargs: dict[str, int],
    finish_phase: Callable[[str], None],
) -> Any:
    if method == "pf":
        cache = clone_dynamic_cache(prefix_cache)
        finish_phase("prefix_cache_clone")
        output = model(
            input_ids=span_ids,
            past_key_values=cache,
            use_cache=True,
            **logit_kwargs,
        )
        finish_phase("parallel_model_forward")
        return output
    if method == "tx_b1":
        mapped = e1._map_source_segment(  # pylint: disable=protected-access
            model=model,
            source_layers=source_layers,
            source_start=source_start,
            target_start=n_value,
            length=int(span_ids.shape[1]) - 1,
            qwen2_rotary_cos_sin=native_rotary_cos_sin,
            remap_post_rope_keys=remap_post_rope_keys,
            finish_phase=finish_phase,
        )
        cache = clone_dynamic_cache(prefix_cache)
        finish_phase("prefix_cache_clone")
        cache = e1._append_cache_in_place(  # pylint: disable=protected-access
            cache, mapped
        )
        finish_phase("cache_concat")
        output = model(
            input_ids=span_ids[:, -1:],
            past_key_values=cache,
            use_cache=True,
            **logit_kwargs,
        )
        finish_phase("boundary_model_forward")
        return output
    raise ValueError(f"unknown replay method {method!r}")


def make_timed_task_operation(
    method: str,
    *,
    model: Any,
    prefix_cache: Any,
    source_layers: Sequence[tuple[torch.Tensor, torch.Tensor]],
    source_start: int,
    n_value: int,
    span_ids: torch.Tensor,
    logit_kwargs: dict[str, int],
) -> Callable[[Callable[[str], None]], Any]:
    """Return replay plus fixed-64 greedy completion for task timing."""

    def operation(finish_phase: Callable[[str], None]) -> Any:
        output = _replay_output(
            method,
            model=model,
            prefix_cache=prefix_cache,
            source_layers=source_layers,
            source_start=source_start,
            n_value=n_value,
            span_ids=span_ids,
            logit_kwargs=logit_kwargs,
            finish_phase=finish_phase,
        )
        cache = output.past_key_values
        logits = output.logits[:, -1, :]
        generated = []
        for step in range(CONTINUATION_TOKENS):
            next_token = torch.argmax(logits, dim=-1)
            generated.append(next_token)
            if step + 1 == CONTINUATION_TOKENS:
                break
            output = model(
                input_ids=next_token.reshape(1, 1),
                past_key_values=cache,
                use_cache=True,
                **logit_kwargs,
            )
            cache = output.past_key_values
            logits = output.logits[:, -1, :]
        finish_phase("greedy_continuation_64")
        return cache, torch.stack(generated, dim=1)

    return operation


def greedy_continuation_64(
    model: Any,
    initial_output: Any,
    *,
    logit_kwargs: dict[str, int],
) -> list[int]:
    cache = clone_dynamic_cache(initial_output.past_key_values)
    logits = initial_output.logits[:, -1, :]
    generated = []
    for step in range(CONTINUATION_TOKENS):
        next_token = torch.argmax(logits, dim=-1)
        generated.append(next_token)
        if step + 1 == CONTINUATION_TOKENS:
            break
        output = model(
            input_ids=next_token.reshape(1, 1),
            past_key_values=cache,
            use_cache=True,
            **logit_kwargs,
        )
        cache = output.past_key_values
        logits = output.logits[:, -1, :]
    return [int(value) for value in torch.stack(generated, dim=1)[0].cpu().tolist()]


def corpus_distribution_metrics(
    pf_logits: torch.Tensor,
    tx_logits: torch.Tensor,
    gold_ids: torch.Tensor,
) -> dict[str, Any]:
    """Return token-level corpus and PF-vs-TX metrics without token IDs."""

    if pf_logits.shape != tx_logits.shape or pf_logits.ndim != 3:
        raise ValueError("PF/TX continuation logits must align [1,64,vocabulary]")
    if pf_logits.shape[:2] != (1, CONTINUATION_TOKENS):
        raise ValueError("continuation logits must cover exactly 64 predictions")
    if gold_ids.shape != (1, CONTINUATION_TOKENS):
        raise ValueError("gold continuation must have shape [1,64]")
    pf_values = pf_logits.detach().float()[0]
    tx_values = tx_logits.detach().float()[0]
    gold = gold_ids[0]
    if not torch.isfinite(pf_values).all() or not torch.isfinite(tx_values).all():
        raise AssertionError("non-finite continuation logits")
    pf_logp = torch.log_softmax(pf_values, dim=-1)
    tx_logp = torch.log_softmax(tx_values, dim=-1)
    pf_prob = torch.exp(pf_logp)
    tx_prob = torch.exp(tx_logp)
    pf_nll = -pf_logp.gather(1, gold.unsqueeze(1)).squeeze(1)
    tx_nll = -tx_logp.gather(1, gold.unsqueeze(1)).squeeze(1)
    pf_correct = torch.argmax(pf_values, dim=-1).eq(gold)
    tx_correct = torch.argmax(tx_values, dim=-1).eq(gold)
    kl = torch.sum(pf_prob * (pf_logp - tx_logp), dim=-1).clamp_min(0.0)
    log_mixture = torch.logaddexp(pf_logp, tx_logp) - math.log(2.0)
    js = (0.5 * (
        torch.sum(pf_prob * (pf_logp - log_mixture), dim=-1)
        + torch.sum(tx_prob * (tx_logp - log_mixture), dim=-1)
    )).clamp(min=0.0, max=math.log(2.0))
    tv = (0.5 * torch.sum(torch.abs(pf_prob - tx_prob), dim=-1)).clamp(
        min=0.0, max=1.0
    )
    top1_agreement = torch.argmax(pf_values, dim=-1).eq(
        torch.argmax(tx_values, dim=-1)
    )

    def floats(values: torch.Tensor) -> list[float]:
        return [float(value) for value in values.cpu().tolist()]

    def booleans(values: torch.Tensor) -> list[bool]:
        return [bool(value) for value in values.cpu().tolist()]

    return {
        "pf": {
            "corpus_top1_correct": booleans(pf_correct),
            "corpus_nll_nats": floats(pf_nll),
        },
        "tx_b1": {
            "corpus_top1_correct": booleans(tx_correct),
            "corpus_nll_nats": floats(tx_nll),
        },
        "pf_vs_tx_b1": {
            "kl_pf_to_tx_nats": floats(kl),
            "js_nats": floats(js),
            "total_variation": floats(tv),
            "top1_agreement": booleans(top1_agreement),
        },
    }


def sequence_comparison(candidate: Sequence[int], gold: Sequence[int]) -> dict[str, Any]:
    if len(candidate) != CONTINUATION_TOKENS or len(gold) != CONTINUATION_TOKENS:
        raise ValueError("sequence comparison requires two 64-token sequences")
    agreements = [left == right for left, right in zip(candidate, gold, strict=True)]
    first_mismatch = next(
        (index for index, agreement in enumerate(agreements) if not agreement), None
    )
    return {
        "exact_match": bool(all(agreements)),
        "token_agreement": agreements,
        "token_agreement_rate": float(sum(agreements) / len(agreements)),
        "first_mismatch": first_mismatch,
    }


def build_continuation_quality(
    model: Any,
    pf_output: Any,
    tx_output: Any,
    continuation_ids: torch.Tensor,
    *,
    logit_kwargs: dict[str, int],
) -> dict[str, Any]:
    teacher_input = continuation_ids[:, :-1]
    pf_teacher = model(
        input_ids=teacher_input,
        past_key_values=clone_dynamic_cache(pf_output.past_key_values),
        use_cache=True,
    )
    tx_teacher = model(
        input_ids=teacher_input,
        past_key_values=clone_dynamic_cache(tx_output.past_key_values),
        use_cache=True,
    )
    pf_logits = torch.cat((pf_output.logits[:, -1:, :], pf_teacher.logits), dim=1)
    tx_logits = torch.cat((tx_output.logits[:, -1:, :], tx_teacher.logits), dim=1)
    metrics = corpus_distribution_metrics(pf_logits, tx_logits, continuation_ids)
    pf_greedy = greedy_continuation_64(
        model, pf_output, logit_kwargs=logit_kwargs
    )
    tx_greedy = greedy_continuation_64(
        model, tx_output, logit_kwargs=logit_kwargs
    )
    corpus = [int(value) for value in continuation_ids[0].cpu().tolist()]
    metrics["horizon"] = CONTINUATION_TOKENS
    metrics["pf"].update(
        {
            "greedy_sha256": token_hash(pf_greedy),
            "greedy_vs_corpus": sequence_comparison(pf_greedy, corpus),
        }
    )
    metrics["tx_b1"].update(
        {
            "greedy_sha256": token_hash(tx_greedy),
            "greedy_vs_corpus": sequence_comparison(tx_greedy, corpus),
        }
    )
    paired_greedy = sequence_comparison(tx_greedy, pf_greedy)
    metrics["pf_vs_tx_b1"].update(
        {
            "greedy_exact_match": paired_greedy["exact_match"],
            "greedy_token_agreement": paired_greedy["token_agreement"],
            "greedy_token_agreement_rate": paired_greedy["token_agreement_rate"],
            "greedy_first_mismatch": paired_greedy["first_mismatch"],
        }
    )
    return metrics


def summarize_timed_task_sample(
    sample: dict[str, Any],
    *,
    method: str,
    method_order_index: int,
    n_value: int,
    span_length: int,
    dimensions: Any,
) -> dict[str, Any]:
    continuation_ms = float(sample["phase_cuda_ms"]["greedy_continuation_64"])
    replay_ms = float(sample["cuda_end_to_end_ms"] - continuation_ms)
    if replay_ms < 0:
        raise AssertionError("negative replay phase duration")
    accounting = e1.workload_accounting(
        method, n=n_value, span_length=span_length, dimensions=dimensions
    )
    return {
        "method_order_index": method_order_index,
        "phase_cuda_ms": sample["phase_cuda_ms"],
        "replay_completion_cuda_ms": replay_ms,
        "task_completion_cuda_ms": float(sample["cuda_end_to_end_ms"]),
        "task_completion_host_wall_ms": float(sample["host_wall_ms"]),
        "host_minus_cuda_ms": float(sample["host_minus_cuda_ms"]),
        "greedy_continuation_64_cuda_ms": continuation_ms,
        "continuation_inter_token_latency_cuda_ms": continuation_ms / 63.0,
        "peak_incremental_allocated_bytes": int(
            sample["peak_incremental_allocated_bytes"]
        ),
        "peak_incremental_reserved_bytes": int(
            sample["peak_incremental_reserved_bytes"]
        ),
        "effective_expanded_tokens_per_second": float(
            (span_length + CONTINUATION_TOKENS)
            * 1000.0
            / sample["cuda_end_to_end_ms"]
        ),
        "replay_workload_accounting": accounting,
    }


def capture_nvidia_snapshot() -> dict[str, Any]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,uuid,name,memory.used,utilization.gpu,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    completed = subprocess.run(
        command, check=False, capture_output=True, text=True, timeout=15
    )
    return {
        "command": command,
        "returncode": completed.returncode,
        "stdout": completed.stdout.strip(),
        "stderr": completed.stderr.strip(),
    }


def latest_guard_preflight(physical_gpu_index: int) -> dict[str, Any]:
    root = PROJECT_ROOT / "results/environment/remote/preflight"
    candidates = sorted(
        root.glob(f"*_gpu{physical_gpu_index}.txt"),
        key=lambda path: path.stat().st_mtime_ns,
    )
    if not candidates:
        raise RuntimeError(f"no GPU-guard preflight exists for GPU {physical_gpu_index}")
    path = candidates[-1]
    content = path.read_text(encoding="utf-8")
    if f"selected_physical_gpu={physical_gpu_index}" not in content:
        raise RuntimeError("GPU-guard preflight identifies the wrong physical GPU")
    if "preexisting_compute_process_count=0" not in content:
        raise RuntimeError("GPU-guard preflight did not observe an idle GPU")
    return {
        "path": str(path.relative_to(PROJECT_ROOT)),
        "sha256": canonicalized_sha256_file(path),
        "content": content,
    }


def provenance_hashes(config_path: Path) -> dict[str, str]:
    paths = {
        "runner": Path(__file__),
        "protocol": PROJECT_ROOT / "experiments/E4_PROTOCOL.md",
        "sample_manifest": PROJECT_ROOT
        / "results/e4/wikitext2_replay_sample_manifest.json",
        "dataset_log": PROJECT_ROOT
        / "results/environment/remote/e4_wikitext_dataset_manifest.json",
        "model_config": config_path,
        "e1_timing_dependency": PROJECT_ROOT / "experiments/e1_oracle_benchmark.py",
        "generic_rope_helper": PROJECT_ROOT / "src/direct_kv/hf_rope.py",
        "cache_helper": PROJECT_ROOT / "src/direct_kv/hf_qwen.py",
        "second_model_e2_driver": PROJECT_ROOT
        / "experiments/e2_second_model_replication.py",
        "matched_e1_driver": PROJECT_ROOT
        / "experiments/e1_second_model_matched_benchmark.py",
        "e4_analyzer": PROJECT_ROOT / "experiments/e4_analyze.py",
        "e4_analyzer_tests": PROJECT_ROOT / "tests/test_e4_analyze.py",
        "model_manifest": PROJECT_ROOT
        / "results/environment/remote/model_manifest_smollm2_1.7b.json",
        "e0_second_model": PROJECT_ROOT
        / "results/raw/remote/e0/smollm2_e0_correctness_v2.json",
        "e2_second_model_manifest": PROJECT_ROOT
        / "results/raw/remote/e2/second_model_smollm2_v1/manifest.json",
        "e2_second_model_summary": PROJECT_ROOT
        / "results/raw/remote/e2/second_model_smollm2_v1/summary.json",
        "e1_second_model_seed11": PROJECT_ROOT
        / "results/raw/remote/e1/smollm2_matched_seed11.json",
        "e1_second_model_seed23": PROJECT_ROOT
        / "results/raw/remote/e1/smollm2_matched_seed23.json",
        "e1_second_model_seed47": PROJECT_ROOT
        / "results/raw/remote/e1/smollm2_matched_seed47.json",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing frozen provenance: " + ", ".join(missing))
    observed = {name: canonicalized_sha256_file(path) for name, path in paths.items()}
    verify_frozen_source_hashes(observed)
    return observed


def verify_frozen_source_hashes(observed: dict[str, str]) -> None:
    """Reject any drift in sources named by the no-results protocol freeze."""

    for name, expected in FROZEN_SOURCE_SHA256.items():
        actual = observed.get(name)
        if actual != expected:
            raise RuntimeError(
                f"frozen E4 source hash mismatch for {name}: "
                f"expected {expected}, got {actual}"
            )


def build_run_fingerprint_payload(
    *,
    plan: Sequence[dict[str, Any]],
    provenance: dict[str, str],
    num_shards: int,
    warmups: int,
) -> dict[str, Any]:
    return {
        "schema_version": RUN_SCHEMA_VERSION,
        "model_id": "HuggingFaceTB/SmolLM2-1.7B",
        "model_revision": MODEL_REVISION,
        "dtype": "torch.bfloat16",
        "attention_implementation": "eager",
        "methods": list(METHODS),
        "method_semantics": {
            "pf": "clone target-prefix cache; parallel-forward all L replay tokens",
            "tx_b1": (
                "map/copy source KV for L-1 with native default Llama RoPE; "
                "forward copied boundary token once"
            ),
        },
        "continuation_tokens": CONTINUATION_TOKENS,
        "input_prefill_timed_separately": True,
        "recorded_task_timing_includes_fixed_64_greedy_completion": True,
        "quality_recomputation_excluded_from_timing": True,
        "warmups_per_method_per_regime_per_gpu": warmups,
        "num_shards": num_shards,
        "shard_assignment": "sample_global_index modulo num_shards",
        "recorded_order_seed": FROZEN_ORDER_SEED,
        "plan": list(plan),
        "provenance_sha256": provenance,
    }


def ensure_run_manifest(
    output_root: Path,
    fingerprint_payload: dict[str, Any],
) -> tuple[str, Path]:
    fingerprint = canonical_sha256(fingerprint_payload)
    path = output_root / "manifest.json"
    payload = {
        **fingerprint_payload,
        "run_fingerprint": fingerprint,
        "created_at": utc_now(),
        "planned_cases": len(fingerprint_payload["plan"]),
        "contains_corpus_or_token_id_arrays": False,
    }
    if not path.exists():
        try:
            atomic_create_json(path, payload)
        except FileExistsError:  # another shard won the publication race
            pass
    existing = json.loads(path.read_text(encoding="utf-8"))
    if existing.get("run_fingerprint") != fingerprint:
        raise RuntimeError("E4 output-root resume fingerprint mismatch")
    return fingerprint, path


def find_sample(manifest: dict[str, Any], sample_id: str) -> dict[str, Any]:
    matches = [sample for sample in manifest["samples"] if sample["sample_id"] == sample_id]
    if len(matches) != 1:
        raise RuntimeError(f"manifest sample lookup is not unique: {sample_id}")
    return matches[0]


def validate_existing_case_identity(
    payload: dict[str, Any],
    *,
    plan_entry: dict[str, Any],
    sample_manifest: dict[str, Any],
    run_fingerprint: str,
    shard_index: int,
    num_shards: int,
) -> None:
    """Validate the exact immutable case identity before any resume skip."""

    sample = find_sample(sample_manifest, plan_entry["sample_id"])
    regime = plan_entry["regime"]
    record = sample["regimes"][regime]
    exact = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "case_id": plan_entry["case_id"],
        "sample_id": sample["sample_id"],
        "content_seed": int(sample["content_seed"]),
        "global_index": int(sample["global_index"]),
        "regime": regime,
        "n": int(record["n"]),
        "l": int(record["l"]),
        "b": CONTINUATION_TOKENS,
        "sample_manifest_sha256": SAMPLE_MANIFEST_SHA256,
        "protocol_sha256": PROTOCOL_SHA256,
        "run_fingerprint": run_fingerprint,
        "shard": {"index": shard_index, "count": num_shards},
        "oracle_address": True,
        "method_order": plan_entry["method_order"],
        "token_hashes": record["token_hashes"],
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
    }
    for name, expected in exact.items():
        if payload.get(name) != expected:
            raise RuntimeError(
                f"existing case identity mismatch for {plan_entry['case_id']}.{name}"
            )
    if not math.isclose(
        float(payload.get("copy_ratio", -1.0)),
        float(record["copy_ratio"]),
        rel_tol=0.0,
        abs_tol=1e-15,
    ):
        raise RuntimeError(
            f"existing case identity mismatch for {plan_entry['case_id']}.copy_ratio"
        )
    if not isinstance(payload.get("continuation"), dict) or not isinstance(
        payload.get("timing"), dict
    ):
        raise RuntimeError("existing complete case lacks continuation/timing evidence")


def load_and_validate_existing_case(
    path: Path,
    *,
    plan_entry: dict[str, Any],
    sample_manifest: dict[str, Any],
    run_fingerprint: str,
    shard_index: int,
    num_shards: int,
) -> tuple[dict[str, Any], str]:
    """Read, hash, validate, and re-hash an append-only resume artifact."""

    before = canonicalized_sha256_file(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"existing case is not readable complete JSON: {path}") from error
    after = canonicalized_sha256_file(path)
    if before != after:
        raise RuntimeError(f"existing case changed while being validated: {path}")
    if not isinstance(payload, dict):
        raise RuntimeError(f"existing case payload is not a JSON object: {path}")
    validate_existing_case_identity(
        payload,
        plan_entry=plan_entry,
        sample_manifest=sample_manifest,
        run_fingerprint=run_fingerprint,
        shard_index=shard_index,
        num_shards=num_shards,
    )
    return payload, before


def untimed_prefix_cache(model: Any, prefix_ids: torch.Tensor, logit_kwargs: dict[str, int]) -> Any:
    output = model(input_ids=prefix_ids, use_cache=True, **logit_kwargs)
    if cache_sequence_length(output.past_key_values) != int(prefix_ids.shape[1]):
        raise AssertionError("warmup prefix cache length mismatch")
    return output.past_key_values


def warmup_regime(
    model: Any,
    reconstructed: dict[str, tuple[int, ...]],
    *,
    device: torch.device,
    n_value: int,
    span_length: int,
    warmups: int,
    logit_kwargs: dict[str, int],
) -> None:
    prefix_ids = torch.tensor(
        [reconstructed["target_prefix"]], device=device, dtype=torch.long
    )
    span_ids = torch.tensor([reconstructed["A"]], device=device, dtype=torch.long)
    prefix_cache = untimed_prefix_cache(model, prefix_ids, logit_kwargs)
    source_layers = e1._extract_prefix_layers(prefix_cache)  # pylint: disable=protected-access
    for _ in range(warmups):
        for method in METHODS:
            operation = make_timed_task_operation(
                method,
                model=model,
                prefix_cache=prefix_cache,
                source_layers=source_layers,
                source_start=128,
                n_value=n_value,
                span_ids=span_ids,
                logit_kwargs=logit_kwargs,
            )
            result = operation(lambda _name: None)
            del result
            torch.cuda.synchronize(device)
    del source_layers, prefix_cache, prefix_ids, span_ids
    gc.collect()
    torch.cuda.empty_cache()


def run_one_case(
    model: Any,
    sample_manifest: dict[str, Any],
    token_stream: Sequence[int],
    plan_entry: dict[str, Any],
    *,
    run_fingerprint: str,
    shard_index: int,
    num_shards: int,
    device: torch.device,
    dimensions: Any,
    logit_kwargs: dict[str, int],
) -> dict[str, Any]:
    sample = find_sample(sample_manifest, plan_entry["sample_id"])
    regime = plan_entry["regime"]
    rebuilt = reconstruct_regime_tokens(token_stream, sample, regime)
    record = sample["regimes"][regime]
    n_value = int(record["n"])
    span_length = int(record["l"])
    prefix_ids = torch.tensor(
        [rebuilt["target_prefix"]], device=device, dtype=torch.long
    )
    span_ids = torch.tensor([rebuilt["A"]], device=device, dtype=torch.long)
    continuation_ids = torch.tensor([rebuilt["B"]], device=device, dtype=torch.long)

    prefix_timed = e1._measure_prefix_prefill(  # pylint: disable=protected-access
        model=model,
        prefix_ids=prefix_ids,
        device=device,
        cache_length=cache_sequence_length,
        logit_kwargs=logit_kwargs,
    )
    prefix_cache = prefix_timed.result
    prefix_timed.result = None
    if prefix_cache is None:
        raise RuntimeError("input prefill did not retain its cache")
    source_layers = e1._extract_prefix_layers(prefix_cache)  # pylint: disable=protected-access
    timing: dict[str, Any] = {
        "input_prefill": prefix_timed.sample,
    }
    for order_index, method in enumerate(plan_entry["method_order"]):
        operation = make_timed_task_operation(
            method,
            model=model,
            prefix_cache=prefix_cache,
            source_layers=source_layers,
            source_start=128,
            n_value=n_value,
            span_ids=span_ids,
            logit_kwargs=logit_kwargs,
        )
        timed = e1._timed_cuda_run(  # pylint: disable=protected-access
            operation,
            device=device,
            validator=_validate_output_cache_length(
                n_value + span_length + CONTINUATION_TOKENS - 1
            ),
            retain_result=False,
        )
        timing[method] = summarize_timed_task_sample(
            timed.sample,
            method=method,
            method_order_index=order_index,
            n_value=n_value,
            span_length=span_length,
            dimensions=dimensions,
        )
        del timed

    no_phase = lambda _name: None
    pf_output = _replay_output(
        "pf",
        model=model,
        prefix_cache=prefix_cache,
        source_layers=source_layers,
        source_start=128,
        n_value=n_value,
        span_ids=span_ids,
        logit_kwargs=logit_kwargs,
        finish_phase=no_phase,
    )
    tx_output = _replay_output(
        "tx_b1",
        model=model,
        prefix_cache=prefix_cache,
        source_layers=source_layers,
        source_start=128,
        n_value=n_value,
        span_ids=span_ids,
        logit_kwargs=logit_kwargs,
        finish_phase=no_phase,
    )
    continuation = build_continuation_quality(
        model,
        pf_output,
        tx_output,
        continuation_ids,
        logit_kwargs=logit_kwargs,
    )
    payload = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "case_id": plan_entry["case_id"],
        "sample_id": sample["sample_id"],
        "content_seed": int(sample["content_seed"]),
        "global_index": int(sample["global_index"]),
        "regime": regime,
        "n": n_value,
        "l": span_length,
        "b": CONTINUATION_TOKENS,
        "copy_ratio": float(record["copy_ratio"]),
        "sample_manifest_sha256": SAMPLE_MANIFEST_SHA256,
        "protocol_sha256": PROTOCOL_SHA256,
        "run_fingerprint": run_fingerprint,
        "shard": {"index": shard_index, "count": num_shards},
        "oracle_address": True,
        "method_order": plan_entry["method_order"],
        "token_hashes": record["token_hashes"],
        "continuation": continuation,
        "timing": timing,
        "timing_scope": {
            "input_prefill_separate_and_not_credited_to_replay": True,
            "task_completion_includes_replay_and_fixed_64_greedy_tokens": True,
            "quality_recomputation_excluded_from_timing": True,
            "fixed_horizon_ignores_eos": True,
            "byte_counts_are_analytical_minimum_not_measured_hbm": True,
        },
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
        "completed_at": utc_now(),
    }
    del (
        pf_output,
        tx_output,
        source_layers,
        prefix_cache,
        prefix_ids,
        span_ids,
        continuation_ids,
    )
    gc.collect()
    torch.cuda.empty_cache()
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=Path("configs/models/smollm2-1.7b-base.yaml")
    )
    parser.add_argument(
        "--model-root", type=Path, default=Path("artifacts/models/smollm2-1.7b-base")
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
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("results/raw/remote/e4/wikitext2_replay_v1"),
    )
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--num-shards", type=int, default=2)
    parser.add_argument("--physical-gpu-index", type=int, choices=(0, 1), required=True)
    parser.add_argument("--warmups", type=int, default=DEFAULT_WARMUPS)
    parser.add_argument("--allow-short-run", action="store_true")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for path_field in (
        "config",
        "model_root",
        "dataset_root",
        "sample_manifest",
        "dataset_log",
        "output_root",
    ):
        setattr(args, path_field, resolve_project_path(getattr(args, path_field)))
    if transformers.__version__ != EXPECTED_TRANSFORMERS_VERSION:
        raise RuntimeError(
            f"E4 requires transformers {EXPECTED_TRANSFORMERS_VERSION}, "
            f"got {transformers.__version__}"
        )
    if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("invalid shard index/count")
    if args.warmups <= 0:
        raise ValueError("warmups must be positive")
    if not args.allow_short_run and (args.num_shards != 2 or args.warmups != 10):
        raise ValueError("reportable E4 requires exactly two shards and ten warmups")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.physical_gpu_index):
        raise RuntimeError("run E4 through GPU guard with the declared physical GPU")
    device = torch.device("cuda:0")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("GPU guard must expose exactly one CUDA device")

    sample_manifest = load_verified_sample_manifest(args.sample_manifest)
    verify_dataset_log(args.dataset_log)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config["model_revision"] != MODEL_REVISION:
        raise RuntimeError("E4 model revision differs from frozen protocol")
    if config["torch_dtype"] != "bfloat16" or config["attention_implementation"] != "eager":
        raise RuntimeError("E4 is frozen to BF16 eager attention")
    provenance = provenance_hashes(args.config)
    model_path = args.model_root / MODEL_REVISION
    verify_tokenizer_files(model_path, sample_manifest)
    verify_model_files(
        model_path,
        PROJECT_ROOT / "results/environment/remote/model_manifest_smollm2_1.7b.json",
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    token_stream = rebuild_token_stream(args.dataset_root, tokenizer, sample_manifest)
    verified_counts = verify_all_manifest_token_hashes(token_stream, sample_manifest)
    plan = frozen_case_plan(sample_manifest)
    shard_plan = shard_case_plan(
        plan, shard_index=args.shard_index, num_shards=args.num_shards
    )
    if not shard_plan:
        raise RuntimeError("selected E4 shard is empty")
    fingerprint_payload = build_run_fingerprint_payload(
        plan=plan,
        provenance=provenance,
        num_shards=args.num_shards,
        warmups=args.warmups,
    )
    run_fingerprint, run_manifest_path = ensure_run_manifest(
        args.output_root, fingerprint_payload
    )

    torch.manual_seed(FROZEN_ORDER_SEED + args.shard_index)
    torch.cuda.set_device(device)
    torch.cuda.manual_seed_all(FROZEN_ORDER_SEED + args.shard_index)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    ).to(device).eval()
    if rotary_family(model) != "llama":
        raise RuntimeError("E4 expected the model-native default Llama RoPE family")
    if int(model.config.max_position_embeddings) != 8192:
        raise RuntimeError("E4 expected max_position_embeddings=8192")
    if str(model.config._attn_implementation) != "eager":
        raise RuntimeError("loaded model did not retain eager attention")
    dimensions = e1._model_dimensions(model)  # pylint: disable=protected-access
    logit_kwarg_name, logit_kwargs = e1._last_logit_kwarg(  # pylint: disable=protected-access
        model
    )
    guard_preflight = latest_guard_preflight(args.physical_gpu_index)

    shard_manifest_path = (
        args.output_root
        / "shards"
        / f"shard-{args.shard_index:03d}-of-{args.num_shards:03d}.json"
    )
    shard_state: dict[str, Any] = {
        "schema_version": SHARD_SCHEMA_VERSION,
        "status": "running",
        "run_fingerprint": run_fingerprint,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "started_at": utc_now(),
        "planned_case_ids": [entry["case_id"] for entry in shard_plan],
        "verified_manifest_regime_counts": verified_counts,
        "runtime": {
            "host": platform.node(),
            "python": sys.version.replace("\n", " "),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda_runtime": torch.version.cuda,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "visible_gpu": torch.cuda.get_device_name(device),
            "physical_gpu_index": args.physical_gpu_index,
            "last_logit_forward_kwarg": logit_kwarg_name,
            "entry_nvidia_smi": capture_nvidia_snapshot(),
            "guard_preflight": guard_preflight,
        },
        "run_manifest": {
            "path": str(run_manifest_path.relative_to(PROJECT_ROOT)),
            "sha256": canonicalized_sha256_file(run_manifest_path),
        },
        "warmup": {},
        "completed_cases": [],
        "resume_skipped_cases": [],
        "failures": [],
    }
    if shard_manifest_path.exists():
        existing = json.loads(shard_manifest_path.read_text(encoding="utf-8"))
        if existing.get("run_fingerprint") != run_fingerprint:
            raise RuntimeError("shard resume fingerprint mismatch")
        if not args.resume:
            raise FileExistsError(f"shard artifact already exists: {shard_manifest_path}")
        shard_state["resumed_from_sha256"] = canonicalized_sha256_file(shard_manifest_path)
    atomic_replace_json(shard_manifest_path, shard_state)

    failures = []
    with torch.inference_mode():
        for regime in REGIME_ORDER:
            regime_plan = [entry for entry in shard_plan if entry["regime"] == regime]
            pending = []
            for entry in regime_plan:
                case_path = case_artifact_path(
                    args.output_root,
                    entry,
                    shard_index=args.shard_index,
                    num_shards=args.num_shards,
                )
                if case_path.exists():
                    if args.resume:
                        _existing, existing_sha256 = load_and_validate_existing_case(
                            case_path,
                            plan_entry=entry,
                            sample_manifest=sample_manifest,
                            run_fingerprint=run_fingerprint,
                            shard_index=args.shard_index,
                            num_shards=args.num_shards,
                        )
                        shard_state["resume_skipped_cases"].append(
                            {
                                "case_id": entry["case_id"],
                                "path": str(case_path.relative_to(PROJECT_ROOT)),
                                "sha256": existing_sha256,
                            }
                        )
                        continue
                    raise FileExistsError(f"case artifact already exists: {case_path}")
                pending.append(entry)
            if not pending:
                continue

            warmup_rebuilt = reconstruct_regime_tokens(
                token_stream, sample_manifest["warmup"], regime
            )
            specification = sample_manifest["warmup"]["regimes"][regime]
            warmup_regime(
                model,
                warmup_rebuilt,
                device=device,
                n_value=int(specification["n"]),
                span_length=int(specification["l"]),
                warmups=args.warmups,
                logit_kwargs=logit_kwargs,
            )
            shard_state["warmup"][regime] = {
                "sample_id": sample_manifest["warmup"]["sample_id"],
                "invocations_per_method": args.warmups,
                "methods": list(METHODS),
                "complete": True,
            }
            atomic_replace_json(shard_manifest_path, shard_state)

            for entry in pending:
                case_path = case_artifact_path(
                    args.output_root,
                    entry,
                    shard_index=args.shard_index,
                    num_shards=args.num_shards,
                )
                try:
                    payload = run_one_case(
                        model,
                        sample_manifest,
                        token_stream,
                        entry,
                        run_fingerprint=run_fingerprint,
                        shard_index=args.shard_index,
                        num_shards=args.num_shards,
                        device=device,
                        dimensions=dimensions,
                        logit_kwargs=logit_kwargs,
                    )
                    atomic_create_json(case_path, payload)
                    evidence = {
                        "case_id": entry["case_id"],
                        "path": str(case_path.relative_to(PROJECT_ROOT)),
                        "sha256": canonicalized_sha256_file(case_path),
                    }
                    shard_state["completed_cases"].append(evidence)
                    atomic_replace_json(shard_manifest_path, shard_state)
                    print(
                        json.dumps(
                            {
                                "action": "complete",
                                "case_id": entry["case_id"],
                                "shard": args.shard_index,
                                "pf_accuracy": sum(payload["continuation"]["pf"]["corpus_top1_correct"]) / 64,
                                "tx_accuracy": sum(payload["continuation"]["tx_b1"]["corpus_top1_correct"]) / 64,
                                "pf_replay_ms": payload["timing"]["pf"]["replay_completion_cuda_ms"],
                                "tx_replay_ms": payload["timing"]["tx_b1"]["replay_completion_cuda_ms"],
                            }
                        ),
                        flush=True,
                    )
                except Exception as error:  # pragma: no cover - remote evidence path
                    failure = {
                        "schema_version": SCHEMA_VERSION,
                        "status": "failed",
                        "run_fingerprint": run_fingerprint,
                        "case_id": entry["case_id"],
                        "shard_index": args.shard_index,
                        "error_type": type(error).__name__,
                        "error": str(error),
                        "traceback": traceback.format_exc(),
                        "failed_at": utc_now(),
                    }
                    failure_path = (
                        shard_directory(
                            args.output_root,
                            shard_index=args.shard_index,
                            num_shards=args.num_shards,
                        )
                        / "failures"
                        / f"{entry['sample_id']}.{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}.json"
                    )
                    atomic_create_json(failure_path, failure)
                    evidence = {
                        "case_id": entry["case_id"],
                        "path": str(failure_path.relative_to(PROJECT_ROOT)),
                        "sha256": canonicalized_sha256_file(failure_path),
                    }
                    failures.append(evidence)
                    shard_state["failures"].append(evidence)
                    atomic_replace_json(shard_manifest_path, shard_state)
                    print(json.dumps({"action": "failed", **evidence}), flush=True)

    shard_state["status"] = "failed" if failures else "complete"
    shard_state["completed_at"] = utc_now()
    shard_state["final_nvidia_smi"] = capture_nvidia_snapshot()
    atomic_replace_json(shard_manifest_path, shard_state)
    print(
        json.dumps(
            {
                "status": shard_state["status"],
                "shard": args.shard_index,
                "completed": len(shard_state["completed_cases"]),
                "resume_skipped": len(shard_state["resume_skipped_cases"]),
                "failures": len(failures),
                "shard_manifest": str(shard_manifest_path),
            }
        ),
        flush=True,
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
