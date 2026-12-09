#!/usr/bin/env python3
"""Project canonical A10 case records to a public scientific table.

The formal case records contain machine-local runtime provenance that is useful
for the immutable author-side receipt chain but unnecessary for user-side
statistical reanalysis.  This exporter retains only the per-case scientific
quantities used by the paper: continuation quality, paired timing, memory, and
phase measurements.  It deliberately omits host names, device UUIDs, physical
device ordinals, timestamps, decoded text, token arrays, and source hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


SCHEMA_VERSION = "sdpa-public-case-v1"
HORIZON = 64
METHODS = ("pf", "tx_b1")
TIMING_REPEATS = 3
EXPECTED_PHASES = {
    "pf": {
        "prefix_cache_clone",
        "parallel_model_forward",
        "greedy_continuation_64",
    },
    "tx_b1": {
        "rope_coefficients",
        "position_map_and_value_copy",
        "prefix_cache_clone",
        "cache_concat",
        "boundary_model_forward",
        "greedy_continuation_64",
    },
}


def canonical_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _number(
    value: Any,
    *,
    name: str,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise RuntimeError(f"{name} must be finite")
    if minimum is not None and result < minimum:
        raise RuntimeError(f"{name} is below {minimum}")
    if maximum is not None and result > maximum:
        raise RuntimeError(f"{name} is above {maximum}")
    return result


def _numeric_vector(
    value: Any,
    *,
    name: str,
    minimum: float | None = None,
    maximum: float | None = None,
) -> list[float]:
    if not isinstance(value, list) or len(value) != HORIZON:
        raise RuntimeError(f"{name} must contain {HORIZON} values")
    return [
        _number(item, name=f"{name}[{index}]", minimum=minimum, maximum=maximum)
        for index, item in enumerate(value)
    ]


def _boolean_vector(value: Any, *, name: str) -> list[bool]:
    if (
        not isinstance(value, list)
        or len(value) != HORIZON
        or any(not isinstance(item, bool) for item in value)
    ):
        raise RuntimeError(f"{name} must contain {HORIZON} booleans")
    return list(value)


def _mean(values: Sequence[float | bool]) -> float:
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise RuntimeError(f"{path}:{line_number} is not a JSON object")
            rows.append(value)
    return rows


def project_case(record: Mapping[str, Any], *, case_index: int) -> dict[str, Any]:
    """Return the public scientific projection of one formal A10 record."""

    if record.get("schema_version") != "sdpa-formal-case-v1":
        raise RuntimeError(f"case {case_index} has the wrong source schema")
    if record.get("status") != "complete":
        raise RuntimeError(f"case {case_index} is incomplete")
    if record.get("contains_decoded_text") is not False:
        raise RuntimeError(f"case {case_index} unexpectedly contains decoded text")
    if record.get("contains_token_id_arrays") is not False:
        raise RuntimeError(f"case {case_index} unexpectedly contains token arrays")
    if record.get("h") != HORIZON:
        raise RuntimeError(f"case {case_index} has the wrong continuation horizon")
    if record.get("endpoint_controls", {}).get("all_passed") is not True:
        raise RuntimeError(f"case {case_index} failed endpoint controls")
    if record.get("timing_hash_controls", {}).get("all_passed") is not True:
        raise RuntimeError(f"case {case_index} failed timing hash controls")

    continuation = record.get("continuation")
    if not isinstance(continuation, Mapping) or continuation.get("horizon") != HORIZON:
        raise RuntimeError(f"case {case_index} has malformed continuation evidence")
    pf = continuation.get("pf", {})
    tx = continuation.get("tx_b1", {})
    paired = continuation.get("pf_vs_tx_b1", {})
    pf_correct = _boolean_vector(
        pf.get("corpus_top1_correct"), name=f"case {case_index}.pf_correct"
    )
    tx_correct = _boolean_vector(
        tx.get("corpus_top1_correct"), name=f"case {case_index}.tx_correct"
    )
    pf_nll = _numeric_vector(
        pf.get("corpus_nll_nats"),
        name=f"case {case_index}.pf_nll",
        minimum=0.0,
    )
    tx_nll = _numeric_vector(
        tx.get("corpus_nll_nats"),
        name=f"case {case_index}.tx_nll",
        minimum=0.0,
    )
    top1 = _boolean_vector(
        paired.get("top1_agreement"), name=f"case {case_index}.top1_agreement"
    )
    greedy = _boolean_vector(
        paired.get("greedy_token_agreement"),
        name=f"case {case_index}.greedy_token_agreement",
    )
    kl = _numeric_vector(
        paired.get("kl_pf_to_tx_nats"),
        name=f"case {case_index}.kl",
        minimum=0.0,
    )
    js = _numeric_vector(
        paired.get("js_nats"),
        name=f"case {case_index}.js",
        minimum=0.0,
        maximum=math.log(2.0) + 1e-6,
    )
    tv = _numeric_vector(
        paired.get("total_variation"),
        name=f"case {case_index}.tv",
        minimum=0.0,
        maximum=1.0,
    )
    greedy_exact = bool(all(greedy))
    if paired.get("greedy_exact_match") is not greedy_exact:
        raise RuntimeError(f"case {case_index} greedy EM disagrees with its vector")
    if not math.isclose(
        _number(
            paired.get("greedy_token_agreement_rate"),
            name=f"case {case_index}.greedy_rate",
            minimum=0.0,
            maximum=1.0,
        ),
        _mean(greedy),
        rel_tol=0.0,
        abs_tol=1e-15,
    ):
        raise RuntimeError(f"case {case_index} greedy rate disagrees with its vector")

    row: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "case_index": case_index,
        "content_seed": int(record["content_seed"]),
        "endpoint_controls_passed": True,
        "timing_hash_controls_passed": True,
        "pf_accuracy": _mean(pf_correct),
        "tx_accuracy": _mean(tx_correct),
        "pf_nll": _mean(pf_nll),
        "tx_nll": _mean(tx_nll),
        "kl_pf_to_tx": _mean(kl),
        "js": _mean(js),
        "tv": _mean(tv),
        "top1_agreement": _mean(top1),
        "immediate_top1_agreement": float(top1[0]),
        "greedy_token_agreement": _mean(greedy),
        "greedy_em64": float(greedy_exact),
    }
    row["tx_minus_pf_accuracy"] = row["tx_accuracy"] - row["pf_accuracy"]

    timing_repeats = record.get("timing_repeats")
    if not isinstance(timing_repeats, list) or len(timing_repeats) != 6:
        raise RuntimeError(f"case {case_index} must contain six timing records")
    by_method: dict[str, list[Mapping[str, Any]]] = {method: [] for method in METHODS}
    for timing in timing_repeats:
        if not isinstance(timing, Mapping) or timing.get("method") not in METHODS:
            raise RuntimeError(f"case {case_index} has a malformed timing record")
        by_method[str(timing["method"])].append(timing)

    for method, method_rows in by_method.items():
        if len(method_rows) != TIMING_REPEATS:
            raise RuntimeError(f"case {case_index}/{method} repeat count mismatch")
        repeat_indices = sorted(int(item["repeat_index"]) for item in method_rows)
        if repeat_indices != list(range(TIMING_REPEATS)):
            raise RuntimeError(f"case {case_index}/{method} repeat indices mismatch")
        for item in method_rows:
            phases = item.get("phase_cuda_ms")
            if not isinstance(phases, Mapping) or set(phases) != EXPECTED_PHASES[method]:
                raise RuntimeError(f"case {case_index}/{method} phase set mismatch")
            phase_total = sum(
                _number(
                    value,
                    name=f"case {case_index}/{method}/{phase}",
                    minimum=0.0,
                )
                for phase, value in phases.items()
            )
            task_ms = _number(
                item.get("task_completion_cuda_ms"),
                name=f"case {case_index}/{method}.task_ms",
                minimum=0.0,
            )
            replay_ms = _number(
                item.get("replay_completion_cuda_ms"),
                name=f"case {case_index}/{method}.replay_ms",
                minimum=0.0,
            )
            if not math.isclose(phase_total, task_ms, rel_tol=0.0, abs_tol=0.05):
                raise RuntimeError(f"case {case_index}/{method} phase sum mismatch")
            if not math.isclose(
                task_ms - float(phases["greedy_continuation_64"]),
                replay_ms,
                rel_tol=0.0,
                abs_tol=1e-6,
            ):
                raise RuntimeError(f"case {case_index}/{method} replay sum mismatch")

        scalar_fields = (
            "replay_completion_cuda_ms",
            "task_completion_cuda_ms",
            "task_completion_host_wall_ms",
            "peak_incremental_allocated_bytes",
            "peak_incremental_reserved_bytes",
        )
        for field in scalar_fields:
            values = [
                _number(item.get(field), name=f"case {case_index}/{method}.{field}")
                for item in method_rows
            ]
            row[f"{method}_{field}"] = _mean(values)
            row[f"{method}_{field}_repeat_std"] = float(
                np.std(np.asarray(values, dtype=np.float64), ddof=1)
            )
        for phase in sorted(EXPECTED_PHASES[method]):
            row[f"{method}_phase_{phase}_cuda_ms"] = _mean(
                [float(item["phase_cuda_ms"][phase]) for item in method_rows]
            )

    row["pf_over_tx_replay_casewise_ratio"] = (
        row["pf_replay_completion_cuda_ms"]
        / row["tx_b1_replay_completion_cuda_ms"]
    )
    row["pf_over_tx_task_casewise_ratio"] = (
        row["pf_task_completion_cuda_ms"] / row["tx_b1_task_completion_cuda_ms"]
    )
    row["pf_minus_tx_replay_cuda_ms"] = (
        row["pf_replay_completion_cuda_ms"]
        - row["tx_b1_replay_completion_cuda_ms"]
    )
    row["pf_minus_tx_task_cuda_ms"] = (
        row["pf_task_completion_cuda_ms"] - row["tx_b1_task_completion_cuda_ms"]
    )
    row["pf_over_tx_task_host_casewise_ratio"] = (
        row["pf_task_completion_host_wall_ms"]
        / row["tx_b1_task_completion_host_wall_ms"]
    )
    row["pf_minus_tx_task_host_ms"] = (
        row["pf_task_completion_host_wall_ms"]
        - row["tx_b1_task_completion_host_wall_ms"]
    )
    for memory_name in (
        "peak_incremental_allocated_bytes",
        "peak_incremental_reserved_bytes",
    ):
        row[f"pf_minus_tx_{memory_name}"] = (
            row[f"pf_{memory_name}"] - row[f"tx_b1_{memory_name}"]
        )
    row["canonical_payload_sha256_without_this_field"] = canonical_sha256(row)
    return row


def project_jsonl(source: Path, output: Path) -> list[dict[str, Any]]:
    records = _load_jsonl(source)
    if len(records) != 90:
        raise RuntimeError("A10 public projection requires exactly 90 cases")
    rows = [project_case(record, case_index=index) for index, record in enumerate(records)]
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")))
            handle.write("\n")
    return rows


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Canonical A10 cases.jsonl to project (not distributed).",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    rows = project_jsonl(args.source, args.output)
    print(json.dumps({"case_count": len(rows), "output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
