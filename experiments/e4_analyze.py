#!/usr/bin/env python3
"""Analyze the frozen WikiText-2 E4 replay experiment.

This script is deliberately independent of the GPU runner.  It consumes only
complete atomic case JSON files and the immutable sample manifest, recomputes
all continuation-level aggregate metrics from per-token vectors, and refuses
partial, duplicated, misaligned, or off-plan result sets.

The bootstrap unit is one complete 64-token example.  Within each regime,
examples are resampled independently inside the frozen content-seed strata.
No continuation token is ever treated as an independent observation.
"""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import csv
import hashlib
import json
import math
import os
import random
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_SCHEMA_VERSION = "e4-analysis-v1"
CASE_SCHEMA_VERSION = "e4-wikitext2-replay-case-v1"
RUN_SCHEMA_VERSION = "e4-wikitext2-replay-run-v1"
SHARD_SCHEMA_VERSION = "e4-wikitext2-replay-shard-v1"
SAMPLE_SCHEMA_VERSION = "e4-wikitext2-replay-samples-v1"
PROTOCOL_VERSION = "e4-wikitext2-replay-lm-v1.0"

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20_260_720
BOOTSTRAP_CONFIDENCE = 0.95
CONTINUATION_TOKENS = 64
TASK_LOSS_LIMIT = 0.01
IMMEDIATE_TOP1_GATE = 0.99
GREEDY_EM64_GATE = 0.95

PRIMARY_REGIME = "primary_n2048_l512"
LOW_COPY_REGIME = "low_copy_n2048_l32"
LONG_REGIME = "long_negative_n7616_l512"
REGIME_SPECS: dict[str, dict[str, int]] = {
    PRIMARY_REGIME: {"n": 2048, "l": 512, "b": 64, "expected_cases": 90},
    LOW_COPY_REGIME: {"n": 2048, "l": 32, "b": 64, "expected_cases": 90},
    LONG_REGIME: {"n": 7616, "l": 512, "b": 64, "expected_cases": 10},
}
REGIME_SALTS = {
    PRIMARY_REGIME: 0,
    LOW_COPY_REGIME: 7_919,
    LONG_REGIME: 15_401,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def repository_relative_or_input_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def canonical_payload_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError("refusing to write an empty CSV")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({field for row in rows for field in row})
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _require_int(value: Any, *, name: str, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RuntimeError(f"{name} must be an integer")
    if minimum is not None and value < minimum:
        raise RuntimeError(f"{name} must be at least {minimum}")
    return value


def _require_float(
    value: Any,
    *,
    name: str,
    minimum: float | None = None,
    maximum: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise RuntimeError(f"{name} must be finite")
    if strictly_positive and result <= 0.0:
        raise RuntimeError(f"{name} must be positive")
    if minimum is not None and result < minimum:
        raise RuntimeError(f"{name} must be at least {minimum}")
    if maximum is not None and result > maximum:
        raise RuntimeError(f"{name} must be at most {maximum}")
    return result


def _numeric_vector(
    value: Any,
    *,
    name: str,
    length: int = CONTINUATION_TOKENS,
    minimum: float | None = None,
    maximum: float | None = None,
) -> list[float]:
    if not isinstance(value, list) or len(value) != length:
        raise RuntimeError(f"{name} must contain exactly {length} values")
    return [
        _require_float(
            item,
            name=f"{name}[{index}]",
            minimum=minimum,
            maximum=maximum,
        )
        for index, item in enumerate(value)
    ]


def _boolean_vector(
    value: Any,
    *,
    name: str,
    length: int = CONTINUATION_TOKENS,
) -> list[bool]:
    if not isinstance(value, list) or len(value) != length:
        raise RuntimeError(f"{name} must contain exactly {length} booleans")
    if any(not isinstance(item, bool) for item in value):
        raise RuntimeError(f"{name} must contain booleans only")
    return list(value)


def _require_sha256(value: Any, *, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise RuntimeError(f"{name} must be a lowercase SHA-256 hex digest")
    return value


def _greedy_comparison(
    value: Any,
    *,
    name: str,
) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise RuntimeError(f"{name} must be a mapping")
    agreements = _boolean_vector(
        value.get("token_agreement"),
        name=f"{name}.token_agreement",
    )
    computed_exact = bool(all(agreements))
    computed_agreement = float(sum(agreements) / CONTINUATION_TOKENS)
    computed_first_mismatch = next(
        (index for index, agrees in enumerate(agreements) if not agrees), None
    )
    exact = value.get("exact_match")
    if not isinstance(exact, bool):
        raise RuntimeError(f"{name}.exact_match must be boolean")
    agreement = _require_float(
        value.get("token_agreement_rate"),
        name=f"{name}.token_agreement_rate",
        minimum=0.0,
        maximum=1.0,
    )
    first_mismatch = value.get("first_mismatch")
    if first_mismatch is not None:
        first_mismatch = _require_int(
            first_mismatch,
            name=f"{name}.first_mismatch",
            minimum=0,
        )
        if first_mismatch >= CONTINUATION_TOKENS:
            raise RuntimeError(f"{name}.first_mismatch is outside the 64-token horizon")
    if (
        exact != computed_exact
        or not math.isclose(agreement, computed_agreement, rel_tol=0.0, abs_tol=1e-15)
        or first_mismatch != computed_first_mismatch
    ):
        raise RuntimeError(
            f"{name} summary disagrees with its 64-position agreement vector"
        )
    return {
        "exact_match": computed_exact,
        "token_agreement_rate": computed_agreement,
        "first_mismatch": computed_first_mismatch,
    }


def _safe_perplexity(nll_nats: float, *, name: str) -> float:
    try:
        value = math.exp(nll_nats)
    except OverflowError as exc:
        raise RuntimeError(
            f"{name} is too large to serialize as finite perplexity"
        ) from exc
    if not math.isfinite(value):
        raise RuntimeError(f"{name} produced non-finite perplexity")
    return value


def load_sample_manifest(
    path: Path,
) -> tuple[dict[str, Any], dict[tuple[str, str], dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != SAMPLE_SCHEMA_VERSION:
        raise RuntimeError("E4 sample manifest has an unexpected schema version")
    recorded_digest = payload.get("canonical_payload_sha256_without_this_field")
    without_digest = dict(payload)
    without_digest.pop("canonical_payload_sha256_without_this_field", None)
    actual_digest = canonical_payload_sha256(without_digest)
    if recorded_digest != actual_digest:
        raise RuntimeError(
            "E4 sample manifest canonical payload hash mismatch: "
            f"expected {recorded_digest}, got {actual_digest}"
        )
    if payload.get("protocol", {}).get("version") != PROTOCOL_VERSION:
        raise RuntimeError("sample manifest does not name the frozen E4 protocol")

    samples = payload.get("samples")
    if not isinstance(samples, list) or len(samples) != 90:
        raise RuntimeError("sample manifest must contain exactly 90 evaluation samples")
    expected: dict[tuple[str, str], dict[str, Any]] = {}
    seen_ids: set[str] = set()
    observed_seed_counts: Counter[int] = Counter()
    for expected_index, sample in enumerate(samples):
        sample_id = sample.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id or sample_id in seen_ids:
            raise RuntimeError(
                "sample manifest contains an invalid or duplicate sample_id"
            )
        seen_ids.add(sample_id)
        global_index = _require_int(
            sample.get("global_index"), name=f"{sample_id}.global_index"
        )
        if global_index != expected_index:
            raise RuntimeError(
                "sample manifest global indices must be the exact ordered range 0..89"
            )
        content_seed = _require_int(
            sample.get("content_seed"), name=f"{sample_id}.content_seed"
        )
        observed_seed_counts[content_seed] += 1
        regimes = sample.get("regimes")
        if not isinstance(regimes, dict):
            raise RuntimeError(f"{sample_id}.regimes must be a mapping")
        case_regimes = [PRIMARY_REGIME, LOW_COPY_REGIME]
        if global_index < REGIME_SPECS[LONG_REGIME]["expected_cases"]:
            case_regimes.append(LONG_REGIME)
        for regime in case_regimes:
            if regime not in regimes:
                raise RuntimeError(f"sample {sample_id} lacks frozen regime {regime}")
            spec = REGIME_SPECS[regime]
            manifest_regime = regimes[regime]
            if (
                int(manifest_regime.get("n", -1)) != spec["n"]
                or int(manifest_regime.get("l", -1)) != spec["l"]
                or int(manifest_regime.get("b", -1)) != spec["b"]
            ):
                raise RuntimeError(
                    f"sample {sample_id} disagrees with frozen {regime} dimensions"
                )
            expected[(regime, sample_id)] = {
                "regime": regime,
                "sample_id": sample_id,
                "content_seed": content_seed,
                "global_index": global_index,
                "n": spec["n"],
                "l": spec["l"],
                "b": spec["b"],
                "copy_ratio": float(manifest_regime["copy_ratio"]),
                "token_hashes": dict(manifest_regime["token_hashes"]),
            }

    if observed_seed_counts != Counter({11: 30, 23: 30, 47: 30}):
        raise RuntimeError(
            f"sample manifest seed counts are not 30/30/30: {observed_seed_counts}"
        )
    expected_counts = Counter(regime for regime, _ in expected)
    if expected_counts != Counter(
        {PRIMARY_REGIME: 90, LOW_COPY_REGIME: 90, LONG_REGIME: 10}
    ):
        raise RuntimeError(
            f"sample manifest produces the wrong E4 plan: {expected_counts}"
        )
    return payload, expected


def _method_timing(
    payload: Mapping[str, Any], *, case_id: str, method: str
) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise RuntimeError(f"{case_id}.timing.{method} must be a mapping")
    result: dict[str, Any] = {
        "task_completion_cuda_ms": _require_float(
            payload.get("task_completion_cuda_ms"),
            name=f"{case_id}.timing.{method}.task_completion_cuda_ms",
            strictly_positive=True,
        ),
        "replay_completion_cuda_ms": _require_float(
            payload.get("replay_completion_cuda_ms"),
            name=f"{case_id}.timing.{method}.replay_completion_cuda_ms",
            strictly_positive=True,
        ),
        "task_completion_host_wall_ms": _require_float(
            payload.get("task_completion_host_wall_ms"),
            name=f"{case_id}.timing.{method}.task_completion_host_wall_ms",
            strictly_positive=True,
        ),
        "peak_incremental_allocated_bytes": _require_int(
            payload.get("peak_incremental_allocated_bytes"),
            name=f"{case_id}.timing.{method}.peak_incremental_allocated_bytes",
            minimum=0,
        ),
        "method_order_index": _require_int(
            payload.get("method_order_index"),
            name=f"{case_id}.timing.{method}.method_order_index",
            minimum=0,
        ),
    }
    phases = payload.get("phase_cuda_ms", {})
    if not isinstance(phases, Mapping):
        raise RuntimeError(f"{case_id}.timing.{method}.phase_cuda_ms must be a mapping")
    result["phase_cuda_ms"] = {
        str(name): _require_float(
            value,
            name=f"{case_id}.timing.{method}.phase_cuda_ms.{name}",
            minimum=0.0,
        )
        for name, value in phases.items()
    }
    accounting = payload.get("replay_workload_accounting")
    if not isinstance(accounting, Mapping):
        raise RuntimeError(
            f"{case_id}.timing.{method}.replay_workload_accounting must be a mapping"
        )
    result["replay_workload_accounting"] = dict(accounting)
    return result


def _input_prefill_timing(value: Any, *, case_id: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise RuntimeError(f"{case_id}.timing.input_prefill must be a mapping")
    return {
        "cuda_end_to_end_ms": _require_float(
            value.get("cuda_end_to_end_ms"),
            name=f"{case_id}.timing.input_prefill.cuda_end_to_end_ms",
            strictly_positive=True,
        ),
        "host_wall_ms": _require_float(
            value.get("host_wall_ms"),
            name=f"{case_id}.timing.input_prefill.host_wall_ms",
            strictly_positive=True,
        ),
        "peak_incremental_allocated_bytes": _require_int(
            value.get("peak_incremental_allocated_bytes"),
            name=f"{case_id}.timing.input_prefill.peak_incremental_allocated_bytes",
            minimum=0,
        ),
    }


def flatten_case(
    payload: Mapping[str, Any],
    *,
    expected: Mapping[str, Any],
    path: Path,
    sample_manifest_sha256: str,
    protocol_sha256: str,
) -> dict[str, Any]:
    case_id = payload.get("case_id")
    if not isinstance(case_id, str) or not case_id:
        raise RuntimeError(f"case at {path} has no valid case_id")
    if payload.get("schema_version") != CASE_SCHEMA_VERSION:
        raise RuntimeError(f"{case_id} has an unexpected case schema version")
    if payload.get("status") != "complete":
        raise RuntimeError(f"{case_id} is not complete")
    expected_case_id = f"{expected['regime']}--{expected['sample_id']}"
    if case_id != expected_case_id:
        raise RuntimeError(
            f"case_id disagrees with frozen regime/sample identity: expected {expected_case_id}, got {case_id}"
        )
    if payload.get("oracle_address") is not True:
        raise RuntimeError(f"{case_id} must use the frozen oracle address")
    if payload.get("contains_decoded_text") is not False:
        raise RuntimeError(f"{case_id} unexpectedly contains or claims decoded text")
    if payload.get("contains_token_id_arrays") is not False:
        raise RuntimeError(f"{case_id} unexpectedly contains or claims token-ID arrays")
    for field in ("sample_id", "content_seed", "global_index", "n", "l", "b"):
        if payload.get(field) != expected[field]:
            raise RuntimeError(
                f"{case_id}.{field} disagrees with the frozen sample plan: "
                f"expected {expected[field]!r}, got {payload.get(field)!r}"
            )
    copy_ratio = _require_float(
        payload.get("copy_ratio"),
        name=f"{case_id}.copy_ratio",
        minimum=0.0,
        maximum=1.0,
    )
    if not math.isclose(
        copy_ratio, float(expected["copy_ratio"]), rel_tol=0.0, abs_tol=1e-15
    ):
        raise RuntimeError(
            f"{case_id}.copy_ratio disagrees with the frozen sample plan"
        )
    token_hashes = payload.get("token_hashes")
    if token_hashes != expected["token_hashes"]:
        raise RuntimeError(
            f"{case_id}.token_hashes disagree with the frozen sample manifest"
        )
    if payload.get("sample_manifest_sha256") != sample_manifest_sha256:
        raise RuntimeError(f"{case_id} does not bind the exact sample manifest file")
    if payload.get("protocol_sha256") != protocol_sha256:
        raise RuntimeError(f"{case_id} does not bind the exact frozen protocol file")
    run_fingerprint = payload.get("run_fingerprint")
    if not isinstance(run_fingerprint, str) or not run_fingerprint:
        raise RuntimeError(f"{case_id} has no run_fingerprint")

    continuation = payload.get("continuation")
    if not isinstance(continuation, Mapping):
        raise RuntimeError(f"{case_id}.continuation must be a mapping")
    if continuation.get("horizon") != CONTINUATION_TOKENS:
        raise RuntimeError(f"{case_id} must contain a 64-token continuation")
    prohibited_token_fields = {"gold_token_ids", "top1_token_ids", "greedy_token_ids"}
    if prohibited_token_fields.intersection(continuation):
        raise RuntimeError(f"{case_id} contains prohibited raw token-ID fields")
    method_vectors: dict[str, dict[str, Any]] = {}
    for method in ("pf", "tx_b1"):
        method_payload = continuation.get(method)
        if not isinstance(method_payload, Mapping):
            raise RuntimeError(f"{case_id}.continuation.{method} must be a mapping")
        if prohibited_token_fields.intersection(method_payload):
            raise RuntimeError(
                f"{case_id}.{method} contains prohibited raw token-ID fields"
            )
        method_vectors[method] = {
            "top1_correct": _boolean_vector(
                method_payload.get("corpus_top1_correct"),
                name=f"{case_id}.{method}.corpus_top1_correct",
            ),
            "nll": _numeric_vector(
                method_payload.get("corpus_nll_nats"),
                name=f"{case_id}.{method}.corpus_nll_nats",
                minimum=0.0,
            ),
            "greedy_sha256": _require_sha256(
                method_payload.get("greedy_sha256"),
                name=f"{case_id}.{method}.greedy_sha256",
            ),
            "greedy_vs_corpus": _greedy_comparison(
                method_payload.get("greedy_vs_corpus"),
                name=f"{case_id}.{method}.greedy_vs_corpus",
            ),
        }
    paired = continuation.get("pf_vs_tx_b1")
    if not isinstance(paired, Mapping):
        raise RuntimeError(f"{case_id}.continuation.pf_vs_tx_b1 must be a mapping")
    kl = _numeric_vector(
        paired.get("kl_pf_to_tx_nats"),
        name=f"{case_id}.kl_pf_to_tx_nats",
        minimum=0.0,
    )
    js = _numeric_vector(
        paired.get("js_nats"),
        name=f"{case_id}.js_nats",
        minimum=0.0,
        maximum=math.log(2.0) + 1e-12,
    )
    tv = _numeric_vector(
        paired.get("total_variation"),
        name=f"{case_id}.total_variation",
        minimum=0.0,
        maximum=1.0,
    )
    top1_agreement = _boolean_vector(
        paired.get("top1_agreement"),
        name=f"{case_id}.top1_agreement",
    )
    greedy_vs_each_other = _greedy_comparison(
        {
            "exact_match": paired.get("greedy_exact_match"),
            "token_agreement": paired.get("greedy_token_agreement"),
            "token_agreement_rate": paired.get("greedy_token_agreement_rate"),
            "first_mismatch": paired.get("greedy_first_mismatch"),
        },
        name=f"{case_id}.pf_vs_tx_b1.greedy",
    )

    timing = payload.get("timing")
    if not isinstance(timing, Mapping):
        raise RuntimeError(f"{case_id}.timing must be a mapping")
    pf_timing = _method_timing(timing.get("pf", {}), case_id=case_id, method="pf")
    tx_timing = _method_timing(timing.get("tx_b1", {}), case_id=case_id, method="tx_b1")
    input_prefill_timing = _input_prefill_timing(
        timing.get("input_prefill"), case_id=case_id
    )
    method_order_indices = {
        "pf": pf_timing["method_order_index"],
        "tx_b1": tx_timing["method_order_index"],
    }
    if sorted(method_order_indices.values()) != [0, 1]:
        raise RuntimeError(
            f"{case_id} method_order_index values must be exactly 0 and 1"
        )
    method_order = sorted(method_order_indices, key=method_order_indices.get)
    if payload.get("method_order") != method_order:
        raise RuntimeError(
            f"{case_id} top-level method order disagrees with timing indices"
        )
    shard = payload.get("shard")
    if not isinstance(shard, Mapping):
        raise RuntimeError(f"{case_id}.shard must be an index/count mapping")
    shard_index = _require_int(
        shard.get("index"), name=f"{case_id}.shard.index", minimum=0
    )
    shard_count = _require_int(
        shard.get("count"), name=f"{case_id}.shard.count", minimum=1
    )
    if (
        shard_index >= shard_count
        or int(expected["global_index"]) % shard_count != shard_index
    ):
        raise RuntimeError(
            f"{case_id}.shard disagrees with global-index modulo assignment"
        )
    timing_scope = payload.get("timing_scope")
    required_timing_scope = {
        "input_prefill_separate_and_not_credited_to_replay",
        "task_completion_includes_replay_and_fixed_64_greedy_tokens",
        "quality_recomputation_excluded_from_timing",
        "fixed_horizon_ignores_eos",
        "byte_counts_are_analytical_minimum_not_measured_hbm",
    }
    if not isinstance(timing_scope, Mapping) or any(
        timing_scope.get(field) is not True for field in required_timing_scope
    ):
        raise RuntimeError(f"{case_id}.timing_scope lacks a required frozen true flag")

    if greedy_vs_each_other["exact_match"] != (
        method_vectors["pf"]["greedy_sha256"]
        == method_vectors["tx_b1"]["greedy_sha256"]
    ):
        raise RuntimeError(f"{case_id} greedy hashes disagree with exact-match status")

    pf_top1_correct = method_vectors["pf"]["top1_correct"]
    tx_top1_correct = method_vectors["tx_b1"]["top1_correct"]
    pf_nll = method_vectors["pf"]["nll"]
    tx_nll = method_vectors["tx_b1"]["nll"]
    pf_greedy_corpus = method_vectors["pf"]["greedy_vs_corpus"]
    tx_greedy_corpus = method_vectors["tx_b1"]["greedy_vs_corpus"]
    pf_accuracy = float(np.mean(pf_top1_correct))
    tx_accuracy = float(np.mean(tx_top1_correct))
    for token_index, (pf_correct, tx_correct, agrees) in enumerate(
        zip(pf_top1_correct, tx_top1_correct, top1_agreement)
    ):
        if pf_correct and tx_correct and not agrees:
            raise RuntimeError(
                f"{case_id} token {token_index}: two gold-correct top1 predictions must agree"
            )
        if pf_correct != tx_correct and agrees:
            raise RuntimeError(
                f"{case_id} token {token_index}: unequal gold correctness cannot have top1 agreement"
            )
    pf_nll_mean = float(np.mean(pf_nll))
    tx_nll_mean = float(np.mean(tx_nll))

    row: dict[str, Any] = {
        "case_id": case_id,
        "sample_id": expected["sample_id"],
        "content_seed": expected["content_seed"],
        "global_index": expected["global_index"],
        "regime": payload.get("regime"),
        "n": expected["n"],
        "l": expected["l"],
        "b": expected["b"],
        "continuation_tokens": CONTINUATION_TOKENS,
        "copy_ratio": copy_ratio,
        "pf_corpus_top1_accuracy": pf_accuracy,
        "tx_b1_corpus_top1_accuracy": tx_accuracy,
        "tx_minus_pf_corpus_top1_accuracy": float(tx_accuracy - pf_accuracy),
        "pf_corpus_nll_nats": pf_nll_mean,
        "tx_b1_corpus_nll_nats": tx_nll_mean,
        "tx_minus_pf_corpus_nll_nats": float(tx_nll_mean - pf_nll_mean),
        "pf_corpus_perplexity": _safe_perplexity(pf_nll_mean, name=f"{case_id}.pf_nll"),
        "tx_b1_corpus_perplexity": _safe_perplexity(
            tx_nll_mean, name=f"{case_id}.tx_nll"
        ),
        "pf_to_tx_kl_nats": float(np.mean(kl)),
        "pf_tx_js_nats": float(np.mean(js)),
        "pf_tx_total_variation": float(np.mean(tv)),
        "pf_tx_top1_agreement": float(np.mean(top1_agreement)),
        "immediate_top1_agreement": float(top1_agreement[0]),
        "pf_tx_greedy_token_agreement": greedy_vs_each_other["token_agreement_rate"],
        "pf_tx_greedy_em64": float(greedy_vs_each_other["exact_match"]),
        "pf_corpus_greedy_token_agreement": pf_greedy_corpus["token_agreement_rate"],
        "tx_b1_corpus_greedy_token_agreement": tx_greedy_corpus["token_agreement_rate"],
        "pf_corpus_greedy_em64": float(pf_greedy_corpus["exact_match"]),
        "tx_b1_corpus_greedy_em64": float(tx_greedy_corpus["exact_match"]),
        "pf_greedy_sha256": method_vectors["pf"]["greedy_sha256"],
        "tx_b1_greedy_sha256": method_vectors["tx_b1"]["greedy_sha256"],
        "pf_tx_greedy_first_mismatch": greedy_vs_each_other["first_mismatch"],
        "pf_corpus_greedy_first_mismatch": pf_greedy_corpus["first_mismatch"],
        "tx_b1_corpus_greedy_first_mismatch": tx_greedy_corpus["first_mismatch"],
        "input_prefill_cuda_ms": input_prefill_timing["cuda_end_to_end_ms"],
        "input_prefill_host_wall_ms": input_prefill_timing["host_wall_ms"],
        "input_prefill_peak_incremental_allocated_bytes": input_prefill_timing[
            "peak_incremental_allocated_bytes"
        ],
        "pf_replay_completion_cuda_ms": pf_timing["replay_completion_cuda_ms"],
        "tx_b1_replay_completion_cuda_ms": tx_timing["replay_completion_cuda_ms"],
        "pf_minus_tx_b1_replay_cuda_ms": float(
            pf_timing["replay_completion_cuda_ms"]
            - tx_timing["replay_completion_cuda_ms"]
        ),
        "pf_task_completion_cuda_ms": pf_timing["task_completion_cuda_ms"],
        "tx_b1_task_completion_cuda_ms": tx_timing["task_completion_cuda_ms"],
        "pf_minus_tx_b1_cuda_ms": float(
            pf_timing["task_completion_cuda_ms"] - tx_timing["task_completion_cuda_ms"]
        ),
        "pf_over_tx_b1_cuda_speedup": float(
            pf_timing["task_completion_cuda_ms"] / tx_timing["task_completion_cuda_ms"]
        ),
        "pf_task_completion_host_wall_ms": pf_timing["task_completion_host_wall_ms"],
        "tx_b1_task_completion_host_wall_ms": tx_timing["task_completion_host_wall_ms"],
        "pf_minus_tx_b1_host_wall_ms": float(
            pf_timing["task_completion_host_wall_ms"]
            - tx_timing["task_completion_host_wall_ms"]
        ),
        "pf_peak_incremental_allocated_bytes": pf_timing[
            "peak_incremental_allocated_bytes"
        ],
        "tx_b1_peak_incremental_allocated_bytes": tx_timing[
            "peak_incremental_allocated_bytes"
        ],
        "tx_minus_pf_peak_incremental_allocated_bytes": int(
            tx_timing["peak_incremental_allocated_bytes"]
            - pf_timing["peak_incremental_allocated_bytes"]
        ),
        "method_order": ">".join(method_order),
        "shard": json.dumps(shard, sort_keys=True),
        "source_case_artifact": repository_relative_or_input_path(path),
        "source_case_sha256": canonicalized_sha256_file(path),
        "run_fingerprint": run_fingerprint,
    }
    for method, values in (("pf", pf_timing), ("tx_b1", tx_timing)):
        accounting = values["replay_workload_accounting"]
        for accounting_name, accounting_value in accounting.items():
            if (
                not isinstance(accounting_value, bool)
                and isinstance(accounting_value, (int, float))
                and math.isfinite(float(accounting_value))
            ):
                row[f"{method}_workload_{accounting_name}"] = accounting_value
        for phase_name, phase_value in values["phase_cuda_ms"].items():
            row[f"{method}_phase_{phase_name}_cuda_ms"] = phase_value
    return row


def bootstrap_indices(
    strata: Sequence[int],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> np.ndarray:
    if resamples <= 0:
        raise ValueError("bootstrap resamples must be positive")
    if not strata:
        raise ValueError("bootstrap strata cannot be empty")
    labels = np.asarray(strata)
    generator = np.random.default_rng(seed)
    output = np.empty((resamples, labels.size), dtype=np.int64)
    cursor = 0
    for label in sorted(set(labels.tolist())):
        positions = np.flatnonzero(labels == label)
        draws = generator.integers(0, positions.size, size=(resamples, positions.size))
        output[:, cursor : cursor + positions.size] = positions[draws]
        cursor += positions.size
    if cursor != labels.size:
        raise AssertionError("bootstrap plan did not cover every example")
    return output


def _quantile_interval(estimates: np.ndarray) -> tuple[float, float]:
    alpha = (1.0 - BOOTSTRAP_CONFIDENCE) / 2.0
    lower, upper = np.quantile(estimates, [alpha, 1.0 - alpha], method="linear")
    return float(lower), float(upper)


def bootstrap_mean_summary(
    values: Sequence[float], indices: np.ndarray
) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if (
        array.ndim != 1
        or array.size != indices.shape[1]
        or not np.isfinite(array).all()
    ):
        raise ValueError("bootstrap metric vector is invalid")
    sampled = array[indices]
    estimates = sampled.mean(axis=1)
    median_estimates = np.median(sampled, axis=1)
    p95_estimates = np.quantile(sampled, 0.95, axis=1, method="linear")
    lower, upper = _quantile_interval(estimates)
    median_lower, median_upper = _quantile_interval(median_estimates)
    p95_lower, p95_upper = _quantile_interval(p95_estimates)
    return {
        "n_examples": int(array.size),
        "mean": float(array.mean()),
        "median_across_examples": float(np.median(array)),
        "p95_across_examples": float(np.quantile(array, 0.95, method="linear")),
        "min_example": float(array.min()),
        "max_example": float(array.max()),
        "bootstrap_mean_ci95_low": lower,
        "bootstrap_mean_ci95_high": upper,
        "bootstrap_median_ci95_low": median_lower,
        "bootstrap_median_ci95_high": median_upper,
        "bootstrap_p95_ci95_low": p95_lower,
        "bootstrap_p95_ci95_high": p95_upper,
        "bootstrap_resamples": int(indices.shape[0]),
        "bootstrap_unit": "complete 64-token example cluster",
        "bootstrap_stratification": "content_seed",
    }


def bootstrap_ratio_summary(
    numerator: Sequence[float],
    denominator: Sequence[float],
    indices: np.ndarray,
) -> dict[str, Any]:
    first = np.asarray(numerator, dtype=np.float64)
    second = np.asarray(denominator, dtype=np.float64)
    if (
        first.ndim != 1
        or second.shape != first.shape
        or first.size != indices.shape[1]
        or not np.isfinite(first).all()
        or not np.isfinite(second).all()
        or np.any(second <= 0.0)
    ):
        raise ValueError("bootstrap ratio inputs are invalid")
    estimates = first[indices].mean(axis=1) / second[indices].mean(axis=1)
    lower, upper = _quantile_interval(estimates)
    return {
        "ratio_of_means": float(first.mean() / second.mean()),
        "bootstrap_ratio_of_means_ci95_low": lower,
        "bootstrap_ratio_of_means_ci95_high": upper,
        "bootstrap_resamples": int(indices.shape[0]),
        "bootstrap_unit": "complete 64-token example cluster",
        "bootstrap_stratification": "content_seed",
    }


GROUP_MEAN_METRICS = (
    "pf_corpus_top1_accuracy",
    "tx_b1_corpus_top1_accuracy",
    "tx_minus_pf_corpus_top1_accuracy",
    "pf_corpus_nll_nats",
    "tx_b1_corpus_nll_nats",
    "tx_minus_pf_corpus_nll_nats",
    "pf_to_tx_kl_nats",
    "pf_tx_js_nats",
    "pf_tx_total_variation",
    "pf_tx_top1_agreement",
    "immediate_top1_agreement",
    "pf_tx_greedy_token_agreement",
    "pf_corpus_greedy_token_agreement",
    "tx_b1_corpus_greedy_token_agreement",
    "pf_tx_greedy_em64",
    "pf_corpus_greedy_em64",
    "tx_b1_corpus_greedy_em64",
    "input_prefill_cuda_ms",
    "input_prefill_host_wall_ms",
    "input_prefill_peak_incremental_allocated_bytes",
    "pf_replay_completion_cuda_ms",
    "tx_b1_replay_completion_cuda_ms",
    "pf_minus_tx_b1_replay_cuda_ms",
    "pf_task_completion_cuda_ms",
    "tx_b1_task_completion_cuda_ms",
    "pf_minus_tx_b1_cuda_ms",
    "pf_task_completion_host_wall_ms",
    "tx_b1_task_completion_host_wall_ms",
    "pf_minus_tx_b1_host_wall_ms",
    "pf_peak_incremental_allocated_bytes",
    "tx_b1_peak_incremental_allocated_bytes",
    "tx_minus_pf_peak_incremental_allocated_bytes",
)


def build_group(regime: str, rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    spec = REGIME_SPECS[regime]
    if len(rows) != spec["expected_cases"]:
        raise RuntimeError(
            f"{regime} has {len(rows)} rows, expected {spec['expected_cases']}"
        )
    ordered = sorted(rows, key=lambda row: int(row["global_index"]))
    strata = [int(row["content_seed"]) for row in ordered]
    expected_seed_counts = Counter({11: 30, 23: 30, 47: 30})
    if regime == LONG_REGIME:
        expected_seed_counts = Counter({11: 10})
    if Counter(strata) != expected_seed_counts:
        raise RuntimeError(f"{regime} content-seed strata do not match the frozen plan")
    indices = bootstrap_indices(strata)
    dynamic_metrics = sorted(
        field
        for field in set.intersection(*(set(row) for row in ordered))
        if field.startswith(
            ("pf_phase_", "tx_b1_phase_", "pf_workload_", "tx_b1_workload_")
        )
        and all(
            not isinstance(row[field], bool)
            and isinstance(row[field], (int, float))
            and math.isfinite(float(row[field]))
            for row in ordered
        )
    )
    group_metrics = (*GROUP_MEAN_METRICS, *dynamic_metrics)
    summaries = {
        metric: bootstrap_mean_summary(
            [float(row[metric]) for row in ordered],
            indices,
        )
        for metric in group_metrics
    }
    pf_nll = summaries["pf_corpus_nll_nats"]
    tx_nll = summaries["tx_b1_corpus_nll_nats"]
    perplexity = {
        "pf": {
            "corpus_perplexity": _safe_perplexity(
                pf_nll["mean"], name=f"{regime}.pf_nll"
            ),
            "bootstrap_ci95_low": _safe_perplexity(
                pf_nll["bootstrap_mean_ci95_low"], name=f"{regime}.pf_nll_ci_low"
            ),
            "bootstrap_ci95_high": _safe_perplexity(
                pf_nll["bootstrap_mean_ci95_high"], name=f"{regime}.pf_nll_ci_high"
            ),
        },
        "tx_b1": {
            "corpus_perplexity": _safe_perplexity(
                tx_nll["mean"], name=f"{regime}.tx_nll"
            ),
            "bootstrap_ci95_low": _safe_perplexity(
                tx_nll["bootstrap_mean_ci95_low"], name=f"{regime}.tx_nll_ci_low"
            ),
            "bootstrap_ci95_high": _safe_perplexity(
                tx_nll["bootstrap_mean_ci95_high"], name=f"{regime}.tx_nll_ci_high"
            ),
        },
    }
    speed = bootstrap_ratio_summary(
        [float(row["pf_task_completion_cuda_ms"]) for row in ordered],
        [float(row["tx_b1_task_completion_cuda_ms"]) for row in ordered],
        indices,
    )
    group: dict[str, Any] = {
        "regime": regime,
        "n": spec["n"],
        "l": spec["l"],
        "b": spec["b"],
        "copy_ratio": float(spec["l"] / (spec["l"] + spec["b"])),
        "n_examples": len(ordered),
        "n_continuation_tokens": len(ordered) * CONTINUATION_TOKENS,
        "content_seed_counts": {
            str(key): value for key, value in sorted(Counter(strata).items())
        },
        "metric_summaries": summaries,
        "corpus_perplexity": perplexity,
        "pf_over_tx_b1_cuda_speedup": speed,
    }
    if regime == PRIMARY_REGIME:
        delta = summaries["tx_minus_pf_corpus_top1_accuracy"]
        latency_gain = summaries["pf_minus_tx_b1_cuda_ms"]
        task_gate = {
            "point_pf_minus_tx_accuracy_loss": float(-delta["mean"]),
            "maximum_allowed_absolute_accuracy_loss": TASK_LOSS_LIMIT,
            "tx_minus_pf_bootstrap_ci95_low": delta["bootstrap_mean_ci95_low"],
            "required_tx_minus_pf_ci95_low": -TASK_LOSS_LIMIT,
            "point_loss_at_most_one_percentage_point": bool(
                -delta["mean"] <= TASK_LOSS_LIMIT
            ),
            "lower_ci_at_least_minus_one_percentage_point": bool(
                delta["bootstrap_mean_ci95_low"] >= -TASK_LOSS_LIMIT
            ),
        }
        task_gate["passed"] = bool(
            task_gate["point_loss_at_most_one_percentage_point"]
            and task_gate["lower_ci_at_least_minus_one_percentage_point"]
        )
        components = {
            "positive_mean_cuda_latency_gain": bool(latency_gain["mean"] > 0.0),
            "positive_lower_ci_cuda_latency_gain": bool(
                latency_gain["bootstrap_mean_ci95_low"] > 0.0
            ),
            "immediate_top1_rate_at_least_0_99": bool(
                summaries["immediate_top1_agreement"]["mean"] >= IMMEDIATE_TOP1_GATE
            ),
            "greedy_em64_rate_at_least_0_95": bool(
                summaries["pf_tx_greedy_em64"]["mean"] >= GREEDY_EM64_GATE
            ),
            "task_accuracy_gate": bool(task_gate["passed"]),
        }
        group["task_accuracy_gate"] = task_gate
        group["primary_metric_interpretability"] = {
            "pf_corpus_top1_accuracy": summaries["pf_corpus_top1_accuracy"]["mean"],
            "pf_corpus_top1_accuracy_exactly_zero": bool(
                summaries["pf_corpus_top1_accuracy"]["mean"] == 0.0
            ),
            "top1_remains_preregistered_primary_even_if_low": True,
            "nll_is_auxiliary_and_does_not_replace_top1": True,
        }
        group["secondary_e4_observed_components"] = {
            "components": components,
            "all_observed_components_passed": bool(all(components.values())),
            "is_preregistered_e4_primary_decision": False,
            "is_cross_stage_full_positive_region_decision": False,
            "scope": (
                "Secondary within-E4 diagnostics for the primary SmolLM2/WikiText-2 "
                "oracle TX-B1 workload. They do not replace the existing E1/E2 "
                "evidence required for the cross-stage full frozen positive region."
            ),
        }
    return group


def flatten_group(group: Mapping[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {
        "regime": group["regime"],
        "n": group["n"],
        "l": group["l"],
        "b": group["b"],
        "copy_ratio": group["copy_ratio"],
        "n_examples": group["n_examples"],
        "n_continuation_tokens": group["n_continuation_tokens"],
        "content_seed_counts": json.dumps(group["content_seed_counts"], sort_keys=True),
    }
    for metric, summary in group["metric_summaries"].items():
        for statistic, value in summary.items():
            if statistic not in {"bootstrap_unit", "bootstrap_stratification"}:
                row[f"{metric}_{statistic}"] = value
    for method, summary in group["corpus_perplexity"].items():
        for statistic, value in summary.items():
            row[f"{method}_{statistic}"] = value
    for statistic, value in group["pf_over_tx_b1_cuda_speedup"].items():
        if statistic not in {"bootstrap_unit", "bootstrap_stratification"}:
            row[f"cuda_speedup_{statistic}"] = value
    if "task_accuracy_gate" in group:
        gate = group["task_accuracy_gate"]
        row.update({f"task_gate_{key}": value for key, value in gate.items()})
        observed = group["secondary_e4_observed_components"]
        row["secondary_e4_all_observed_components_passed"] = observed[
            "all_observed_components_passed"
        ]
        for key, value in observed["components"].items():
            row[f"secondary_e4_component_{key}"] = value
    return row


def validate_execution_manifests(
    raw_root: Path,
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Validate the immutable run plan and both append-only shard summaries."""

    run_manifest_path = raw_root / "manifest.json"
    if not run_manifest_path.is_file():
        raise RuntimeError(f"E4 run manifest is missing: {run_manifest_path}")
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    if run_manifest.get("schema_version") != RUN_SCHEMA_VERSION:
        raise RuntimeError("E4 run manifest has an unexpected schema")
    if int(run_manifest.get("planned_cases", -1)) != 190:
        raise RuntimeError("E4 run manifest does not declare exactly 190 cases")
    if run_manifest.get("contains_corpus_or_token_id_arrays") is not False:
        raise RuntimeError("E4 run manifest does not preserve the no-token-ID contract")
    run_fingerprint = run_manifest.get("run_fingerprint")
    if not isinstance(run_fingerprint, str) or not run_fingerprint:
        raise RuntimeError("E4 run manifest has no run fingerprint")
    fingerprint_payload = dict(run_manifest)
    for field in (
        "run_fingerprint",
        "created_at",
        "planned_cases",
        "contains_corpus_or_token_id_arrays",
    ):
        fingerprint_payload.pop(field, None)
    if canonical_payload_sha256(fingerprint_payload) != run_fingerprint:
        raise RuntimeError(
            "E4 run fingerprint does not match its canonical frozen payload"
        )

    row_by_case_id = {str(row["case_id"]): row for row in rows}
    if len(row_by_case_id) != 190:
        raise RuntimeError("E4 flattened rows do not contain 190 unique case IDs")
    plan = run_manifest.get("plan")
    if not isinstance(plan, list) or len(plan) != 190:
        raise RuntimeError("E4 run manifest plan must contain exactly 190 entries")
    plan_by_id: dict[str, Mapping[str, Any]] = {}
    for entry in plan:
        if not isinstance(entry, Mapping):
            raise RuntimeError("E4 run plan entries must be mappings")
        case_id = entry.get("case_id")
        if not isinstance(case_id, str) or case_id in plan_by_id:
            raise RuntimeError("E4 run plan contains an invalid or duplicate case ID")
        plan_by_id[case_id] = entry
        row = row_by_case_id.get(case_id)
        if row is None:
            raise RuntimeError(f"E4 run plan case has no accepted artifact: {case_id}")
        for field in ("sample_id", "content_seed", "global_index", "regime"):
            if entry.get(field) != row[field]:
                raise RuntimeError(
                    f"E4 run plan {case_id}.{field} disagrees with case evidence"
                )
        if entry.get("method_order") != str(row["method_order"]).split(">"):
            raise RuntimeError(
                f"E4 run plan {case_id} method order disagrees with case evidence"
            )
    if set(plan_by_id) != set(row_by_case_id):
        raise RuntimeError("E4 run plan and accepted case-ID sets differ")

    num_shards = _require_int(
        run_manifest.get("num_shards"), name="run_manifest.num_shards", minimum=1
    )
    if num_shards != 2:
        raise RuntimeError("reportable frozen E4 requires exactly two shards")
    if int(run_manifest.get("warmups_per_method_per_regime_per_gpu", -1)) != 10:
        raise RuntimeError(
            "reportable frozen E4 requires ten warmups per method/regime/GPU"
        )

    shard_hashes: dict[str, str] = {}
    accepted_evidence_ids: set[str] = set()
    accepted_planned_ids: set[str] = set()
    run_manifest_sha256 = canonicalized_sha256_file(run_manifest_path)
    for shard_index in range(num_shards):
        shard_path = (
            raw_root / "shards" / f"shard-{shard_index:03d}-of-{num_shards:03d}.json"
        )
        if not shard_path.is_file():
            raise RuntimeError(f"E4 shard manifest is missing: {shard_path}")
        shard = json.loads(shard_path.read_text(encoding="utf-8"))
        if shard.get("schema_version") != SHARD_SCHEMA_VERSION:
            raise RuntimeError(f"E4 shard {shard_index} has an unexpected schema")
        if shard.get("status") != "complete":
            raise RuntimeError(f"E4 shard {shard_index} is not complete")
        if shard.get("run_fingerprint") != run_fingerprint:
            raise RuntimeError(
                f"E4 shard {shard_index} has a different run fingerprint"
            )
        if (
            int(shard.get("shard_index", -1)) != shard_index
            or int(shard.get("num_shards", -1)) != num_shards
        ):
            raise RuntimeError(f"E4 shard {shard_index} identity/count mismatch")
        if shard.get("failures") != []:
            raise RuntimeError(f"E4 shard {shard_index} records one or more failures")
        run_reference = shard.get("run_manifest")
        if (
            not isinstance(run_reference, Mapping)
            or run_reference.get("sha256") != run_manifest_sha256
        ):
            raise RuntimeError(
                f"E4 shard {shard_index} does not bind the exact run manifest"
            )

        planned_ids = shard.get("planned_case_ids")
        if not isinstance(planned_ids, list) or len(planned_ids) != 95:
            raise RuntimeError(f"E4 shard {shard_index} must plan exactly 95 cases")
        if len(set(planned_ids)) != len(planned_ids):
            raise RuntimeError(f"E4 shard {shard_index} has duplicate planned case IDs")
        expected_shard_ids = {
            case_id
            for case_id, row in row_by_case_id.items()
            if int(row["global_index"]) % num_shards == shard_index
        }
        if set(planned_ids) != expected_shard_ids:
            raise RuntimeError(
                f"E4 shard {shard_index} plan differs from modulo assignment"
            )
        if accepted_planned_ids.intersection(planned_ids):
            raise RuntimeError("E4 shard plans overlap")
        accepted_planned_ids.update(planned_ids)

        evidence_entries = list(shard.get("completed_cases", [])) + list(
            shard.get("resume_skipped_cases", [])
        )
        evidence_ids: set[str] = set()
        for evidence in evidence_entries:
            if not isinstance(evidence, Mapping):
                raise RuntimeError(
                    f"E4 shard {shard_index} has a malformed case evidence row"
                )
            case_id = evidence.get("case_id")
            if not isinstance(case_id, str) or case_id in evidence_ids:
                raise RuntimeError(
                    f"E4 shard {shard_index} has duplicate/invalid evidence IDs"
                )
            evidence_ids.add(case_id)
            row = row_by_case_id.get(case_id)
            if row is None or evidence.get("sha256") != row["source_case_sha256"]:
                raise RuntimeError(
                    f"E4 shard {shard_index} case SHA mismatch for {case_id}"
                )
        if evidence_ids != expected_shard_ids:
            raise RuntimeError(
                f"E4 shard {shard_index} evidence is incomplete or off-plan"
            )
        if accepted_evidence_ids.intersection(evidence_ids):
            raise RuntimeError("E4 shard evidence overlaps")
        accepted_evidence_ids.update(evidence_ids)
        shard_hashes[f"shard_{shard_index}"] = canonicalized_sha256_file(shard_path)

    if accepted_planned_ids != set(row_by_case_id) or accepted_evidence_ids != set(
        row_by_case_id
    ):
        raise RuntimeError("E4 shard union does not cover the exact 190-case plan")
    return {
        "run_manifest": repository_relative_or_input_path(run_manifest_path),
        "run_manifest_sha256": run_manifest_sha256,
        "run_fingerprint": run_fingerprint,
        "num_shards": num_shards,
        "shard_manifest_sha256": shard_hashes,
    }


def analyze(
    *,
    raw_root: Path,
    sample_manifest_path: Path,
    protocol_path: Path,
    output_root: Path,
) -> dict[str, Any]:
    sample_manifest, expected = load_sample_manifest(sample_manifest_path)
    sample_manifest_sha256 = canonicalized_sha256_file(sample_manifest_path)
    protocol_sha256 = canonicalized_sha256_file(protocol_path)
    if sample_manifest["protocol"].get("sha256") != protocol_sha256:
        raise RuntimeError(
            "sample manifest protocol SHA-256 does not match the protocol file"
        )

    # Support both accepted layouts: ``shard_*/cases/<case>.json`` and
    # ``cases/<regime>/<case>.json``. The exact 190-key plan below remains
    # authoritative, so layout flexibility cannot admit an off-plan case.
    case_paths = sorted(raw_root.rglob("cases/**/*.json"))
    if len(case_paths) != sum(spec["expected_cases"] for spec in REGIME_SPECS.values()):
        raise RuntimeError(
            f"expected exactly 190 atomic E4 case files, found {len(case_paths)} under {raw_root}"
        )
    rows: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    seen_case_ids: set[str] = set()
    for path in case_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        regime = payload.get("regime")
        sample_id = payload.get("sample_id")
        key = (regime, sample_id)
        if key not in expected:
            raise RuntimeError(f"off-plan E4 case at {path}: {key}")
        if key in seen_keys:
            raise RuntimeError(f"duplicate E4 regime/sample case: {key}")
        seen_keys.add(key)
        case_id = payload.get("case_id")
        if case_id in seen_case_ids:
            raise RuntimeError(f"duplicate E4 case_id: {case_id}")
        seen_case_ids.add(case_id)
        rows.append(
            flatten_case(
                payload,
                expected=expected[key],
                path=path,
                sample_manifest_sha256=sample_manifest_sha256,
                protocol_sha256=protocol_sha256,
            )
        )
    missing = sorted(set(expected) - seen_keys)
    if missing:
        raise RuntimeError(
            f"E4 case plan is incomplete; first missing keys: {missing[:5]}"
        )

    rows.sort(
        key=lambda row: (list(REGIME_SPECS).index(row["regime"]), row["global_index"])
    )
    for regime, salt in REGIME_SALTS.items():
        generator = random.Random(BOOTSTRAP_SEED + salt)
        regime_rows = sorted(
            (row for row in rows if row["regime"] == regime),
            key=lambda row: int(row["global_index"]),
        )
        for row in regime_rows:
            expected_order = ["pf", "tx_b1"]
            generator.shuffle(expected_order)
            if row["method_order"] != ">".join(expected_order):
                raise RuntimeError(
                    f"{row['case_id']} method order does not match the frozen regime RNG schedule"
                )
    execution_evidence = validate_execution_manifests(raw_root, rows)
    groups = [
        build_group(regime, [row for row in rows if row["regime"] == regime])
        for regime in REGIME_SPECS
    ]
    primary = next(group for group in groups if group["regime"] == PRIMARY_REGIME)
    run_fingerprints = sorted({str(row["run_fingerprint"]) for row in rows})
    if len(run_fingerprints) != 1:
        raise RuntimeError("E4 cases mix more than one run fingerprint")
    if run_fingerprints[0] != execution_evidence["run_fingerprint"]:
        raise RuntimeError(
            "E4 case fingerprint differs from the validated run manifest"
        )
    analysis: dict[str, Any] = {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "status": "complete",
        "counts": {
            "atomic_case_files": len(rows),
            "primary_cases": REGIME_SPECS[PRIMARY_REGIME]["expected_cases"],
            "low_copy_cases": REGIME_SPECS[LOW_COPY_REGIME]["expected_cases"],
            "long_context_control_cases": REGIME_SPECS[LONG_REGIME]["expected_cases"],
            "primary_continuation_tokens_per_method": 90 * CONTINUATION_TOKENS,
        },
        "statistics_contract": {
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "confidence_interval": BOOTSTRAP_CONFIDENCE,
            "independent_unit": "one complete 64-token example cluster",
            "stratification": "independent resampling within content_seed",
            "primary_strata": {"11": 30, "23": 30, "47": 30},
            "token_independence_claimed": False,
            "perplexity_definition": "exp(corpus mean gold-token NLL in natural-log nats)",
            "latency_primary_metric": "paired per-example task-completion CUDA milliseconds; input prefill excluded",
        },
        "group_statistics": groups,
        "primary_decision": {
            "preregistered_e4_task_accuracy_gate": primary["task_accuracy_gate"],
            "secondary_e4_observed_components": primary[
                "secondary_e4_observed_components"
            ],
            "e4_task_accuracy_outcome": (
                "PASS_E4_TASK_ACCURACY_COMPONENT"
                if primary["task_accuracy_gate"]["passed"]
                else "NO_GO_FOR_RAW_TX_B1_PRIMARY_WORKLOAD"
            ),
            "controls_cannot_rescue_primary_failure": True,
            "cross_stage_full_frozen_positive_region": {
                "status": "NOT_DETERMINED_BY_E4_ANALYZER_ALONE",
                "required_external_evidence": [
                    "existing matched E1 latency gain with positive lower confidence bound",
                    "existing E1/E2 immediate top-1 agreement at least 0.99",
                    "existing E2 64-token TX-vs-PF greedy exact-match rate at least 0.95",
                ],
                "required_e4_component": "preregistered_e4_task_accuracy_gate",
                "warning": (
                    "The secondary E4 latency/immediate/greedy observations above "
                    "must not silently substitute for the registered E1/E2 evidence."
                ),
            },
        },
        "source_evidence": {
            "raw_root": repository_relative_or_input_path(raw_root),
            "sample_manifest": repository_relative_or_input_path(sample_manifest_path),
            "sample_manifest_sha256": sample_manifest_sha256,
            "sample_manifest_canonical_payload_sha256": sample_manifest[
                "canonical_payload_sha256_without_this_field"
            ],
            "protocol": repository_relative_or_input_path(protocol_path),
            "protocol_sha256": protocol_sha256,
            "run_fingerprints": run_fingerprints,
            "execution_manifests": execution_evidence,
            "case_sha256": {
                str(row["case_id"]): str(row["source_case_sha256"]) for row in rows
            },
        },
        "interpretation_limits": [
            "All task metrics are continuation-only; input prefill is excluded and TTFT is not improved.",
            "Oracle addresses isolate execution and do not establish selector accuracy or cost.",
            "A gate pass is model/workload-specific and is not a lossless or distribution-preserving guarantee.",
            "A gate failure or wide CI is retained as a valid negative/inconclusive E4 result; no samples are added post hoc.",
        ],
    }
    atomic_write_json(output_root / "analysis.json", analysis)
    atomic_write_csv(output_root / "case_rows.csv", rows)
    atomic_write_csv(
        output_root / "group_rows.csv", [flatten_group(group) for group in groups]
    )
    return analysis


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=PROJECT_ROOT
        / "results"
        / "raw"
        / "remote"
        / "e4"
        / "wikitext2_replay_v1",
    )
    parser.add_argument(
        "--sample-manifest",
        type=Path,
        default=PROJECT_ROOT
        / "results"
        / "e4"
        / "wikitext2_replay_sample_manifest.json",
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "E4_PROTOCOL.md",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "results" / "e4" / "analysis_v1",
    )
    args = parser.parse_args()
    analysis = analyze(
        raw_root=args.raw_root,
        sample_manifest_path=args.sample_manifest,
        protocol_path=args.protocol,
        output_root=args.output_root,
    )
    print(
        json.dumps(
            {
                "status": analysis["status"],
                "schema_version": analysis["schema_version"],
                "outcome": analysis["primary_decision"]["e4_task_accuracy_outcome"],
                "analysis_sha256": canonicalized_sha256_file(args.output_root / "analysis.json"),
                "case_rows_sha256": canonicalized_sha256_file(args.output_root / "case_rows.csv"),
                "group_rows_sha256": canonicalized_sha256_file(args.output_root / "group_rows.csv"),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
