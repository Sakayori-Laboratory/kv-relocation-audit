#!/usr/bin/env python3
"""CPU-only secondary audit and visualization of the frozen E6 factorial grid.

This append-only analysis performs no model forward pass. It reconstructs the
12 E6 oracle factorial cells plus the raw control directly from the immutable
case JSONs, reconciles them with the frozen aggregate rows, and reports a
post-hoc accuracy-scale difference-in-differences (DiD) anatomy. The DiDs are
descriptive paired contrasts with unadjusted percentile intervals; they do not
replace E6's predeclared multiplicative composition diagnostic.

Oracle state fraction means logical overwritten BF16 tensor payload. It is not
recomputation, FLOPs, HBM traffic, latency, or a deployable repair budget.
"""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import csv
import datetime as dt
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
import numpy as np


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_ROOT = Path("results/raw/remote/e6/factorial_anatomy_v1")
DEFAULT_AGGREGATE_ROOT = Path("results/e6/factorial_anatomy_v1")
DEFAULT_OUTPUT = Path("results/secondary/e6_factorial_v1")

SCHEMA_VERSION = "e6-factorial-secondary-analysis-v1"
MANIFEST_SCHEMA_VERSION = "e6-factorial-secondary-manifest-v1"
CASE_SCHEMA_VERSION = "e6-factorial-anatomy-case-v1"
RAW_MANIFEST_SCHEMA_VERSION = "e6-factorial-anatomy-run-v1"
RAW_COMPLETION_SCHEMA_VERSION = "e6-factorial-anatomy-completion-v1"

E6_PROTOCOL_SHA256 = "49921ed0c9d9fa3c4160c60db2216dbf222fc6b12210db6eea495e404fe4a8d5"
E6_ANALYZER_SHA256 = "5ce221be82cf0b1df22897567ca4d2c790a42d5cea4cdae1dd23d466154053e3"
E6_RAW_MANIFEST_SHA256 = (
    "0ae91a1d029f4eaf5763c41d94c9113c11801ceb0a7c37588b6d67842dcbe9f7"
)
E6_RAW_COMPLETION_SHA256 = (
    "4e7faf41b1c8c09f7635d9e15be133b2b5d15890b8f566fc4388a9a5d017a740"
)
E6_CASE_SET_SHA256 = "e4b88513bb76910e453430afa8199dab4ec7168868a0632450689e8e976a6465"
E6_AGGREGATE_ANALYSIS_SHA256 = (
    "b22a6ce83ac572bc685ce24d4b523d16c11f7c3b217948a48d39b068548b2c34"
)
E6_AGGREGATE_PATH_ROWS_SHA256 = (
    "59d324fabc61ce3b11a5367a1abcbe6f9d1614d407e05bb81adcc1d2785afb60"
)
E6_AGGREGATE_CONTRAST_ROWS_SHA256 = (
    "8bc7e705384ba79e0c1b15328e91189c0ddd0d6cd5c57ae6da91c4193f737537"
)
E6_RUN_FINGERPRINT = "f4cfbf7a82a3a84ea6da78407c02471d5bd5cebb6d79eccefd53a347041bf9c0"

EXPECTED_CASES = 90
CONTENT_SEEDS = (11, 23, 47)
CASES_PER_SEED = 30
GREEDY_CASES = 30
GREEDY_CASES_PER_SEED = 10
HORIZON = 64
MAPPED_TOKENS = 511
TOTAL_LAYERS = 24
KV_HEADS = 32
HEAD_DIM = 64
COMPONENTS = 2
BYTES_PER_BF16 = 2
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20_260_726
CONFIDENCE = 0.95
DENOMINATOR_FLOOR = 1e-12
SOURCE_TOLERANCE = 1e-12

RAW_PATH = "tx_raw"
GOLD_PATH = "tokens_all__layers_all__component_both"
TINY_PATH = "tokens_tail05__layers_mid08_11__component_value"
TAIL_MARGINAL_PATH = "tokens_tail05__layers_all__component_both"
LAYER_MARGINAL_PATH = "tokens_all__layers_mid08_11__component_both"
VALUE_MARGINAL_PATH = "tokens_all__layers_all__component_value"

PATH_IDS = (
    RAW_PATH,
    GOLD_PATH,
    VALUE_MARGINAL_PATH,
    LAYER_MARGINAL_PATH,
    "tokens_all__layers_mid08_11__component_value",
    TAIL_MARGINAL_PATH,
    "tokens_tail05__layers_all__component_value",
    "tokens_tail05__layers_mid08_11__component_both",
    TINY_PATH,
    "tokens_tail15__layers_all__component_both",
    "tokens_tail15__layers_all__component_value",
    "tokens_tail15__layers_mid08_11__component_both",
    "tokens_tail15__layers_mid08_11__component_value",
)
FACTORIAL_PATHS = PATH_IDS[1:]
SELECTED_MARGINAL_PATHS = frozenset(
    (TAIL_MARGINAL_PATH, LAYER_MARGINAL_PATH, VALUE_MARGINAL_PATH)
)
TOKEN_LEVELS = ("all", "tail15", "tail05")
LAYER_LEVELS = ("all", "mid08_11")
COMPONENT_LEVELS = ("both", "value")
TOKEN_EXPANSIONS = (
    ("tail05", "tail15"),
    ("tail15", "all"),
    ("tail05", "all"),
)

TOKEN_COUNTS = {"all": 511, "tail15": 77, "tail05": 26}
LAYER_COUNTS = {"all": 24, "mid08_11": 4}
COMPONENT_COUNTS = {"both": 2, "value": 1}

INK = "#202428"
BLUE_DARK = "#173F5F"
BLUE = "#2F6B9A"
BLUE_MID = "#82B1CE"
BLUE_LIGHT = "#DCE9F2"
BLUE_OPEN = "#F5F8FA"
ORANGE = "#D57A24"
GRAY = "#69737C"
GRID = "#D9DEE2"
WHITE = "#FFFFFF"
PDF_TIMESTAMP = dt.datetime(2026, 7, 21, 12, 0, 0, tzinfo=dt.timezone.utc)


@dataclass(frozen=True)
class FrozenE6:
    """Validated E6 case-level inputs in canonical manifest order."""

    cases: tuple[dict[str, Any], ...]
    case_accuracy: np.ndarray
    state_elements: np.ndarray
    state_bytes: np.ndarray
    state_fraction: np.ndarray
    greedy_pf_split_em: np.ndarray
    greedy_corpus_em: np.ndarray
    greedy_denominator: np.ndarray
    source_bindings: dict[str, Any]


def resolve(path: Path, project_root: Path = PROJECT_ROOT) -> Path:
    """Resolve a repository-relative path without changing the working directory."""

    return path if path.is_absolute() else project_root / path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"{path} must contain a JSON object")
    return payload


def _case_set_sha256(paths: Sequence[Path], project_root: Path) -> str:
    """Bind the physical raw case set by sorted repo path and file SHA-256."""

    rows = [
        (path.relative_to(project_root).as_posix(), canonicalized_sha256_file(path))
        for path in sorted(paths)
    ]
    encoded = json.dumps(rows, ensure_ascii=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _require_bool_vector(value: Any, *, label: str) -> np.ndarray:
    if not isinstance(value, list) or len(value) != HORIZON:
        raise RuntimeError(f"{label} must be a {HORIZON}-element list")
    if any(type(item) is not bool for item in value):
        raise RuntimeError(f"{label} must contain only JSON booleans")
    return np.asarray(value, dtype=np.float64)


def _factorial_path(token: str, layer: str, component: str) -> str:
    path = f"tokens_{token}__layers_{layer}__component_{component}"
    if path not in FACTORIAL_PATHS:
        raise ValueError(f"unknown factorial cell: {path}")
    return path


def _scope_from_path(path_id: str) -> tuple[str, str, str]:
    if path_id == RAW_PATH:
        return "none", "all", "both"
    fields = path_id.split("__")
    if len(fields) != 3:
        raise RuntimeError(f"invalid E6 path ID: {path_id}")
    token = fields[0].removeprefix("tokens_")
    layer = fields[1].removeprefix("layers_")
    component = fields[2].removeprefix("component_")
    if (
        token not in TOKEN_COUNTS
        or layer not in LAYER_COUNTS
        or component not in COMPONENT_COUNTS
    ):
        raise RuntimeError(f"invalid E6 factorial scope: {path_id}")
    return token, layer, component


def _expected_budget(path_id: str) -> tuple[int, int, float]:
    total = COMPONENTS * TOTAL_LAYERS * KV_HEADS * HEAD_DIM * MAPPED_TOKENS
    if path_id == RAW_PATH:
        elements = 0
    else:
        token, layer, component = _scope_from_path(path_id)
        elements = (
            TOKEN_COUNTS[token]
            * LAYER_COUNTS[layer]
            * COMPONENT_COUNTS[component]
            * KV_HEADS
            * HEAD_DIM
        )
    return elements, BYTES_PER_BF16 * elements, elements / total


def _require_source_hashes(
    *, project_root: Path, raw_root: Path, aggregate_root: Path
) -> None:
    expected = (
        (project_root / "experiments/E6_PROTOCOL.md", E6_PROTOCOL_SHA256),
        (project_root / "experiments/e6_analyze.py", E6_ANALYZER_SHA256),
        (raw_root / "manifest.json", E6_RAW_MANIFEST_SHA256),
        (raw_root / "completion.json", E6_RAW_COMPLETION_SHA256),
        (aggregate_root / "analysis.json", E6_AGGREGATE_ANALYSIS_SHA256),
        (aggregate_root / "path_rows.csv", E6_AGGREGATE_PATH_ROWS_SHA256),
        (aggregate_root / "contrast_rows.csv", E6_AGGREGATE_CONTRAST_ROWS_SHA256),
    )
    for path, expected_hash in expected:
        if not path.is_file() or canonicalized_sha256_file(path) != expected_hash:
            raise RuntimeError(f"frozen E6 source differs: {path}")


def load_frozen_e6(
    raw_root: Path,
    aggregate_root: Path,
    *,
    project_root: Path = PROJECT_ROOT,
    verify_frozen: bool = True,
) -> FrozenE6:
    """Load and strictly validate all 90 E6 cases and both aggregate anchors."""

    raw_root = resolve(raw_root, project_root)
    aggregate_root = resolve(aggregate_root, project_root)
    if verify_frozen:
        _require_source_hashes(
            project_root=project_root,
            raw_root=raw_root,
            aggregate_root=aggregate_root,
        )

    manifest = _load_json(raw_root / "manifest.json")
    completion = _load_json(raw_root / "completion.json")
    if manifest.get("schema_version") != RAW_MANIFEST_SCHEMA_VERSION:
        raise RuntimeError("E6 raw manifest schema differs")
    if completion.get("schema_version") != RAW_COMPLETION_SCHEMA_VERSION:
        raise RuntimeError("E6 completion schema differs")
    if manifest.get("protocol_sha256") != E6_PROTOCOL_SHA256:
        raise RuntimeError("E6 manifest protocol binding differs")
    if (
        manifest.get("run_fingerprint") != E6_RUN_FINGERPRINT
        or completion.get("run_fingerprint") != E6_RUN_FINGERPRINT
    ):
        raise RuntimeError("E6 run fingerprint differs")
    if completion.get("status") != "complete":
        raise RuntimeError("E6 completion is not complete")
    if (
        int(completion.get("complete_cases", -1)) != EXPECTED_CASES
        or int(completion.get("paths_per_case", -1)) != len(PATH_IDS)
        or int(completion.get("greedy_cases", -1)) != GREEDY_CASES
    ):
        raise RuntimeError("E6 completion counts differ")

    plan = manifest.get("plan")
    evidence = completion.get("case_evidence")
    physical_paths = sorted(raw_root.glob("shard_*_of_*/cases/*.json"))
    if not isinstance(plan, list) or len(plan) != EXPECTED_CASES:
        raise RuntimeError("E6 manifest must contain 90 planned cases")
    if not isinstance(evidence, list) or len(evidence) != EXPECTED_CASES:
        raise RuntimeError("E6 completion must contain 90 case-evidence records")
    if len(physical_paths) != EXPECTED_CASES:
        raise RuntimeError(f"expected 90 E6 cases, found {len(physical_paths)}")
    if (
        verify_frozen
        and _case_set_sha256(physical_paths, project_root) != E6_CASE_SET_SHA256
    ):
        raise RuntimeError("frozen E6 physical case-set digest differs")

    evidence_by_case = {str(item.get("case_id")): item for item in evidence}
    if len(evidence_by_case) != EXPECTED_CASES:
        raise RuntimeError("E6 case-evidence IDs must be unique")
    plan_ids = [str(item.get("case_id")) for item in plan]
    if len(set(plan_ids)) != EXPECTED_CASES or set(plan_ids) != set(evidence_by_case):
        raise RuntimeError("E6 plan and completion case IDs differ")
    if [int(item.get("global_index", -1)) for item in plan] != list(
        range(EXPECTED_CASES)
    ):
        raise RuntimeError("E6 plan global indices must be exactly 0..89")
    if Counter(int(item.get("content_seed", -1)) for item in plan) != Counter(
        {seed: CASES_PER_SEED for seed in CONTENT_SEEDS}
    ):
        raise RuntimeError("E6 plan seed strata differ")

    case_accuracy = np.empty((EXPECTED_CASES, len(PATH_IDS)), dtype=np.float64)
    state_elements = np.empty(len(PATH_IDS), dtype=np.int64)
    state_bytes = np.empty(len(PATH_IDS), dtype=np.int64)
    state_fraction = np.empty(len(PATH_IDS), dtype=np.float64)
    greedy_pf_split_em = np.zeros(len(PATH_IDS), dtype=np.int64)
    greedy_corpus_em = np.zeros(len(PATH_IDS), dtype=np.int64)
    greedy_denominator = np.zeros(len(PATH_IDS), dtype=np.int64)
    cases: list[dict[str, Any]] = []
    greedy_seed_counts: Counter[int] = Counter()
    greedy_sample_ids: list[str] = []

    for row_index, plan_row in enumerate(plan):
        case_id = str(plan_row["case_id"])
        item = evidence_by_case[case_id]
        source_path = project_root / str(item.get("path", ""))
        if not source_path.is_file() or source_path not in physical_paths:
            raise RuntimeError(f"E6 evidence path differs for {case_id}")
        actual_sha = canonicalized_sha256_file(source_path)
        if actual_sha != str(item.get("sha256", "")):
            raise RuntimeError(f"E6 physical case SHA-256 differs for {case_id}")
        case = _load_json(source_path)
        checks = {
            "case_id": case.get("case_id") == case_id,
            "schema": case.get("schema_version") == CASE_SCHEMA_VERSION,
            "status": case.get("status") == "complete",
            "protocol": case.get("protocol_sha256") == E6_PROTOCOL_SHA256,
            "run": case.get("run_fingerprint") == E6_RUN_FINGERPRINT,
            "global_index": int(case.get("global_index", -1)) == row_index,
            "content_seed": int(case.get("content_seed", -1))
            == int(plan_row["content_seed"]),
            "sample_id": case.get("sample_id") == plan_row.get("sample_id"),
            "regime": case.get("regime") == "primary_n2048_l512",
            "n": int(case.get("n", -1)) == 2048,
            "l": int(case.get("l", -1)) == 512,
            "b": int(case.get("b", -1)) == HORIZON,
            "oracle": case.get("oracle_address") is True,
            "no_decoded_text": case.get("contains_decoded_text") is False,
            "no_token_ids": case.get("contains_token_id_arrays") is False,
            "greedy_flag": bool(case.get("run_greedy_64"))
            == bool(plan_row.get("run_greedy_64")),
        }
        if not all(checks.values()):
            failed = sorted(name for name, passed in checks.items() if not passed)
            raise RuntimeError(f"E6 case contract failure {case_id}: {failed}")
        if tuple(case.get("path_order", ())) != PATH_IDS:
            raise RuntimeError(f"E6 path order differs in {case_id}")
        path_payloads = case.get("paths")
        if not isinstance(path_payloads, dict) or set(path_payloads) != set(PATH_IDS):
            raise RuntimeError(f"E6 path set differs in {case_id}")

        for path_index, path_id in enumerate(PATH_IDS):
            payload = path_payloads[path_id]
            try:
                correctness = payload["continuation"]["candidate"][
                    "corpus_top1_correct"
                ]
                budget = payload["oracle_state_budget"]
            except (KeyError, TypeError) as exc:
                raise RuntimeError(f"missing E6 evidence {case_id}:{path_id}") from exc
            vector = _require_bool_vector(correctness, label=f"{case_id}:{path_id}")
            case_accuracy[row_index, path_index] = float(vector.mean())
            expected_elements, expected_bytes, expected_fraction = _expected_budget(
                path_id
            )
            actual_budget = (
                int(budget.get("logical_restored_elements", -1)),
                int(budget.get("logical_restored_bytes", -1)),
                float(budget.get("restored_element_fraction", np.nan)),
            )
            if (
                actual_budget[:2] != (expected_elements, expected_bytes)
                or not np.isclose(
                    actual_budget[2], expected_fraction, atol=0.0, rtol=1e-15
                )
                or int(budget.get("logical_total_segment_elements", -1))
                != COMPONENTS * TOTAL_LAYERS * KV_HEADS * HEAD_DIM * MAPPED_TOKENS
                or int(budget.get("logical_total_segment_bytes", -1))
                != BYTES_PER_BF16
                * COMPONENTS
                * TOTAL_LAYERS
                * KV_HEADS
                * HEAD_DIM
                * MAPPED_TOKENS
            ):
                raise RuntimeError(f"E6 state budget differs in {case_id}:{path_id}")
            if row_index == 0:
                state_elements[path_index] = expected_elements
                state_bytes[path_index] = expected_bytes
                state_fraction[path_index] = expected_fraction

            greedy = payload.get("greedy_64")
            if bool(case["run_greedy_64"]):
                if not isinstance(greedy, dict):
                    raise RuntimeError(f"missing E6 greedy record {case_id}:{path_id}")
                greedy_pf_split_em[path_index] += int(
                    bool(greedy["candidate_vs_gold"]["exact_match"])
                )
                greedy_corpus_em[path_index] += int(
                    bool(greedy["candidate_vs_corpus"]["exact_match"])
                )
                greedy_denominator[path_index] += 1
            elif greedy is not None:
                raise RuntimeError(f"unexpected E6 greedy record {case_id}:{path_id}")

        if bool(case["run_greedy_64"]):
            seed = int(case["content_seed"])
            greedy_seed_counts[seed] += 1
            greedy_sample_ids.append(str(case["sample_id"]))
        cases.append(
            {
                "case_id": case_id,
                "global_index": row_index,
                "content_seed": int(case["content_seed"]),
                "sample_id": str(case["sample_id"]),
                "run_greedy_64": bool(case["run_greedy_64"]),
                "source_path": source_path.relative_to(project_root).as_posix(),
                "source_sha256": actual_sha,
            }
        )

    if greedy_seed_counts != Counter(
        {seed: GREEDY_CASES_PER_SEED for seed in CONTENT_SEEDS}
    ):
        raise RuntimeError("E6 greedy subset seed strata differ")
    if greedy_sample_ids != list(manifest["greedy_subset"]["sample_ids"]):
        raise RuntimeError("E6 greedy subset identities differ")
    if not np.all(greedy_denominator == GREEDY_CASES):
        raise RuntimeError("E6 greedy denominators differ")

    source_bindings = {
        "protocol": {
            "path": "experiments/E6_PROTOCOL.md",
            "sha256": E6_PROTOCOL_SHA256,
        },
        "frozen_analyzer": {
            "path": "experiments/e6_analyze.py",
            "sha256": E6_ANALYZER_SHA256,
        },
        "raw": {
            "root": raw_root.relative_to(project_root).as_posix(),
            "manifest_sha256": E6_RAW_MANIFEST_SHA256,
            "completion_sha256": E6_RAW_COMPLETION_SHA256,
            "physical_case_set_sha256": E6_CASE_SET_SHA256,
            "case_set_digest_definition": (
                "SHA-256 of canonical JSON list of sorted "
                "(repo-relative path, physical file SHA-256) pairs"
            ),
            "case_count": EXPECTED_CASES,
            "run_fingerprint": E6_RUN_FINGERPRINT,
        },
        "aggregate": {
            "root": aggregate_root.relative_to(project_root).as_posix(),
            "analysis_sha256": E6_AGGREGATE_ANALYSIS_SHA256,
            "path_rows_sha256": E6_AGGREGATE_PATH_ROWS_SHA256,
            "contrast_rows_sha256": E6_AGGREGATE_CONTRAST_ROWS_SHA256,
        },
    }
    return FrozenE6(
        cases=tuple(cases),
        case_accuracy=case_accuracy,
        state_elements=state_elements,
        state_bytes=state_bytes,
        state_fraction=state_fraction,
        greedy_pf_split_em=greedy_pf_split_em,
        greedy_corpus_em=greedy_corpus_em,
        greedy_denominator=greedy_denominator,
        source_bindings=source_bindings,
    )


def stratified_bootstrap_indices(
    strata: Sequence[int], *, resamples: int, seed: int
) -> np.ndarray:
    """Return paired case-bootstrap indices with frozen seed sizes preserved."""

    labels = np.asarray(strata, dtype=np.int64)
    if labels.ndim != 1 or labels.size == 0 or resamples <= 0:
        raise ValueError("bootstrap needs cases and a positive replicate count")
    groups = [np.flatnonzero(labels == seed_value) for seed_value in CONTENT_SEEDS]
    if any(group.size == 0 for group in groups):
        raise ValueError("every E6 seed stratum must be represented")
    rng = np.random.default_rng(seed)
    blocks = [
        group[rng.integers(0, group.size, size=(resamples, group.size))]
        for group in groups
    ]
    return np.concatenate(blocks, axis=1)


def _ci95(values: np.ndarray) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("CI input must be a finite vector")
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


def max_t_simultaneous_intervals(
    point: np.ndarray, bootstrap: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Reproduce E6's max-T familywise simultaneous interval construction."""

    point = np.asarray(point, dtype=np.float64)
    bootstrap = np.asarray(bootstrap, dtype=np.float64)
    if bootstrap.ndim != 2 or bootstrap.shape[1] != point.size:
        raise ValueError("max-T input shape differs")
    if not np.isfinite(point).all() or not np.isfinite(bootstrap).all():
        raise ValueError("max-T inputs must be finite")
    standard_error = np.std(bootstrap, axis=0, ddof=1)
    active = standard_error > 0
    if active.any():
        standardized = np.abs(
            (bootstrap[:, active] - point[None, active]) / standard_error[None, active]
        )
        critical = float(np.quantile(np.max(standardized, axis=1), CONFIDENCE))
    else:
        critical = 0.0
    low = point - critical * standard_error
    high = point + critical * standard_error
    low[~active] = point[~active]
    high[~active] = point[~active]
    return low, high, critical


def _bootstrap_means(matrix: np.ndarray, indices: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    return matrix[indices].mean(axis=1)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _validate_aggregate_rows(
    *,
    aggregate_root: Path,
    cell_rows: Sequence[Mapping[str, Any]],
    composition: Mapping[str, Any],
    compare_bootstrap_intervals: bool,
) -> dict[str, Any]:
    frozen_rows = {
        row["path_id"]: row for row in _read_csv(aggregate_root / "path_rows.csv")
    }
    if set(frozen_rows) != set(PATH_IDS):
        raise RuntimeError("frozen E6 path_rows path set differs")
    max_abs = 0.0
    comparisons = 0
    for row in cell_rows:
        frozen = frozen_rows[str(row["path_id"])]
        numeric: tuple[tuple[str, str], ...] = (
            ("accuracy", "accuracy"),
            ("normalized_recovery", "recovery"),
            ("logical_state_fraction", "oracle_state_fraction"),
        )
        if compare_bootstrap_intervals:
            numeric += (
                ("accuracy_ci95_low", "accuracy_ci95_low"),
                ("accuracy_ci95_high", "accuracy_ci95_high"),
                ("recovery_ci95_low", "recovery_ci95_low"),
                ("recovery_ci95_high", "recovery_ci95_high"),
            )
            if str(row["path_id"]) != RAW_PATH:
                numeric += (
                    ("max_t_recovery_ci95_low", "max_t_recovery_ci95_low"),
                    ("max_t_recovery_ci95_high", "max_t_recovery_ci95_high"),
                )
        for local_key, frozen_key in numeric:
            difference = abs(float(row[local_key]) - float(frozen[frozen_key]))
            max_abs = max(max_abs, difference)
            comparisons += 1
            if difference > SOURCE_TOLERANCE:
                raise RuntimeError(
                    f"secondary reconstruction differs from path_rows: "
                    f"{row['path_id']}:{local_key}"
                )
        integers = (
            ("greedy_denominator", "greedy_em_denominator"),
            ("greedy_pf_split_em_numerator", "greedy_vs_pf_split_gold_em_numerator"),
            ("greedy_corpus_em_numerator", "greedy_vs_corpus_em_numerator"),
        )
        for local_key, frozen_key in integers:
            comparisons += 1
            if int(row[local_key]) != int(frozen[frozen_key]):
                raise RuntimeError(
                    f"secondary EM reconstruction differs: {row['path_id']}:{local_key}"
                )
        if str(row["path_id"]) == RAW_PATH and (
            row["max_t_recovery_ci95_low"] is not None
            or row["max_t_recovery_ci95_high"] is not None
            or frozen["max_t_recovery_ci95_low"] != ""
            or frozen["max_t_recovery_ci95_high"] != ""
        ):
            raise RuntimeError(
                "raw control must not receive an oracle-family max-T interval"
            )

    contrasts = {
        row["contrast_id"]: row
        for row in _read_csv(aggregate_root / "contrast_rows.csv")
    }
    frozen_product = contrasts.get("tiny_recovery_minus_product_of_marginal_recoveries")
    if frozen_product is None:
        raise RuntimeError("frozen E6 product contrast is missing")
    product_fields: tuple[tuple[str, str], ...] = (("residual_recovery", "point"),)
    if compare_bootstrap_intervals:
        product_fields += (
            ("residual_ci95_low", "ci95_low"),
            ("residual_ci95_high", "ci95_high"),
        )
    for local_key, frozen_key in product_fields:
        difference = abs(
            float(composition[local_key]) - float(frozen_product[frozen_key])
        )
        max_abs = max(max_abs, difference)
        comparisons += 1
        if difference > SOURCE_TOLERANCE:
            raise RuntimeError(f"secondary product diagnostic differs: {local_key}")
    return {
        "status": (
            "points and frozen intervals exact within absolute tolerance"
            if compare_bootstrap_intervals
            else "points exact; frozen interval comparison skipped for nonformal bootstrap"
        ),
        "absolute_tolerance": SOURCE_TOLERANCE,
        "numeric_comparisons": comparisons,
        "maximum_absolute_difference": max_abs,
        "integer_em_comparisons_exact": True,
        "frozen_bootstrap_intervals_reconciled": compare_bootstrap_intervals,
        "max_t_recovery_intervals_reconciled": compare_bootstrap_intervals,
    }


def build_cell_rows(
    data: FrozenE6,
    *,
    bootstrap_indices: np.ndarray,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, float]:
    """Recompute all cell summaries and percentile intervals from raw cases."""

    points = data.case_accuracy.mean(axis=0)
    boot = _bootstrap_means(data.case_accuracy, bootstrap_indices)
    path_index = {path: index for index, path in enumerate(PATH_IDS)}
    raw_index = path_index[RAW_PATH]
    gold_index = path_index[GOLD_PATH]
    denominator = points[gold_index] - points[raw_index]
    boot_denominator = boot[:, gold_index] - boot[:, raw_index]
    if denominator <= DENOMINATOR_FLOOR or np.any(
        boot_denominator <= DENOMINATOR_FLOOR
    ):
        raise RuntimeError("E6 raw-to-gold recovery denominator is non-positive")
    recoveries = (points - points[raw_index]) / denominator
    recovery_boot = (boot - boot[:, raw_index, None]) / boot_denominator[:, None]
    oracle_indices = np.asarray(
        [path_index[path] for path in FACTORIAL_PATHS], dtype=np.int64
    )
    max_t_low, max_t_high, max_t_critical = max_t_simultaneous_intervals(
        recoveries[oracle_indices], recovery_boot[:, oracle_indices]
    )
    oracle_position = {
        path_index[path]: position for position, path in enumerate(FACTORIAL_PATHS)
    }

    rows: list[dict[str, Any]] = []
    for index, path_id in enumerate(PATH_IDS):
        token, layer, component = _scope_from_path(path_id)
        accuracy_low, accuracy_high = _ci95(boot[:, index])
        recovery_low, recovery_high = _ci95(recovery_boot[:, index])
        rows.append(
            {
                "path_id": path_id,
                "is_raw_control": path_id == RAW_PATH,
                "is_full_gold": path_id == GOLD_PATH,
                "is_selected_marginal": path_id in SELECTED_MARGINAL_PATHS,
                "is_tiny_intersection": path_id == TINY_PATH,
                "token_scope": token,
                "layer_scope": layer,
                "component_scope": component,
                "accuracy": float(points[index]),
                "accuracy_ci95_low": accuracy_low,
                "accuracy_ci95_high": accuracy_high,
                "normalized_recovery": float(recoveries[index]),
                "recovery_ci95_low": recovery_low,
                "recovery_ci95_high": recovery_high,
                "max_t_recovery_ci95_low": (
                    None
                    if path_id == RAW_PATH
                    else float(max_t_low[oracle_position[index]])
                ),
                "max_t_recovery_ci95_high": (
                    None
                    if path_id == RAW_PATH
                    else float(max_t_high[oracle_position[index]])
                ),
                "logical_state_fraction": float(data.state_fraction[index]),
                "logical_state_elements": int(data.state_elements[index]),
                "logical_state_bytes_bf16": int(data.state_bytes[index]),
                "greedy_pf_split_em_numerator": int(data.greedy_pf_split_em[index]),
                "greedy_corpus_em_numerator": int(data.greedy_corpus_em[index]),
                "greedy_denominator": int(data.greedy_denominator[index]),
                "scope_note": (
                    "post-hoc display of frozen E6; logical state is not cost"
                ),
            }
        )
    return rows, points, boot, max_t_critical


def build_composition_diagnostic(
    points: np.ndarray, boot: np.ndarray
) -> dict[str, Any]:
    path_index = {path: index for index, path in enumerate(PATH_IDS)}
    raw = path_index[RAW_PATH]
    gold = path_index[GOLD_PATH]
    denominator = points[gold] - points[raw]
    boot_denominator = boot[:, gold] - boot[:, raw]
    recovery = (points - points[raw]) / denominator
    recovery_boot = (boot - boot[:, raw, None]) / boot_denominator[:, None]
    tiny = path_index[TINY_PATH]
    marginals = tuple(
        path_index[path]
        for path in (TAIL_MARGINAL_PATH, LAYER_MARGINAL_PATH, VALUE_MARGINAL_PATH)
    )
    product = float(np.prod(recovery[list(marginals)]))
    product_boot = np.prod(recovery_boot[:, list(marginals)], axis=1)
    residual = float(recovery[tiny] - product)
    residual_boot = recovery_boot[:, tiny] - product_boot
    low, high = _ci95(residual_boot)
    return {
        "scale": "normalized raw-to-gold recovery",
        "tiny_path": TINY_PATH,
        "marginal_paths": [
            TAIL_MARGINAL_PATH,
            LAYER_MARGINAL_PATH,
            VALUE_MARGINAL_PATH,
        ],
        "marginal_recoveries": [float(recovery[index]) for index in marginals],
        "product_of_marginal_recoveries": product,
        "tiny_recovery": float(recovery[tiny]),
        "residual_recovery": residual,
        "residual_ci95_low": low,
        "residual_ci95_high": high,
        "interpretation": (
            "predeclared E6 composition diagnostic; not an independence theorem, "
            "factorization model, repair cost, or deployable policy"
        ),
    }


def _interaction_summary(
    *,
    interaction_id: str,
    order: int,
    axes: str,
    point: float,
    bootstrap: np.ndarray,
    formula: str,
    token_from: str = "",
    token_to: str = "",
    fixed_token_scope: str = "",
    fixed_layer_scope: str = "",
    fixed_component_scope: str = "",
    bootstrap_seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    low, high = _ci95(100.0 * bootstrap)
    return {
        "interaction_id": interaction_id,
        "order": order,
        "axes": axes,
        "token_scope_from": token_from,
        "token_scope_to": token_to,
        "fixed_token_scope": fixed_token_scope,
        "fixed_layer_scope": fixed_layer_scope,
        "fixed_component_scope": fixed_component_scope,
        "orientation": (
            "expand token scope; expand layers mid08_11 to all; add K to V-only, "
            "using only the axes named by this row"
        ),
        "formula": formula,
        "estimate_accuracy_pp": 100.0 * float(point),
        "ci95_low_pp": low,
        "ci95_high_pp": high,
        "bootstrap_resamples": int(bootstrap.size),
        "bootstrap_seed": bootstrap_seed,
        "interval": "paired seed-stratified case-bootstrap percentile 95% CI",
        "multiplicity_adjusted": False,
        "scope_note": (
            "post-hoc descriptive interaction; axes were selected after E5 on "
            "the same cases; no confirmatory or factorization claim"
        ),
    }


def build_interaction_rows(
    points: np.ndarray, boot: np.ndarray, *, bootstrap_seed: int = BOOTSTRAP_SEED
) -> list[dict[str, Any]]:
    """Build every face DiD and token-contrast three-way DiD on accuracy scale."""

    path_index = {path: index for index, path in enumerate(PATH_IDS)}

    def point_cell(token: str, layer: str, component: str) -> float:
        return float(points[path_index[_factorial_path(token, layer, component)]])

    def boot_cell(token: str, layer: str, component: str) -> np.ndarray:
        return boot[:, path_index[_factorial_path(token, layer, component)]]

    def token_layer(
        token_from: str, token_to: str, component: str
    ) -> tuple[float, np.ndarray]:
        point = (
            point_cell(token_to, "all", component)
            - point_cell(token_to, "mid08_11", component)
            - point_cell(token_from, "all", component)
            + point_cell(token_from, "mid08_11", component)
        )
        values = (
            boot_cell(token_to, "all", component)
            - boot_cell(token_to, "mid08_11", component)
            - boot_cell(token_from, "all", component)
            + boot_cell(token_from, "mid08_11", component)
        )
        return point, values

    def token_key(
        token_from: str, token_to: str, layer: str
    ) -> tuple[float, np.ndarray]:
        point = (
            point_cell(token_to, layer, "both")
            - point_cell(token_to, layer, "value")
            - point_cell(token_from, layer, "both")
            + point_cell(token_from, layer, "value")
        )
        values = (
            boot_cell(token_to, layer, "both")
            - boot_cell(token_to, layer, "value")
            - boot_cell(token_from, layer, "both")
            + boot_cell(token_from, layer, "value")
        )
        return point, values

    def layer_key(token: str) -> tuple[float, np.ndarray]:
        point = (
            point_cell(token, "all", "both")
            - point_cell(token, "all", "value")
            - point_cell(token, "mid08_11", "both")
            + point_cell(token, "mid08_11", "value")
        )
        values = (
            boot_cell(token, "all", "both")
            - boot_cell(token, "all", "value")
            - boot_cell(token, "mid08_11", "both")
            + boot_cell(token, "mid08_11", "value")
        )
        return point, values

    rows: list[dict[str, Any]] = []
    for token_from, token_to in TOKEN_EXPANSIONS:
        for component in COMPONENT_LEVELS:
            point, values = token_layer(token_from, token_to, component)
            rows.append(
                _interaction_summary(
                    interaction_id=(
                        f"token_{token_from}_to_{token_to}_x_layer_mid_to_all_at_"
                        f"component_{component}"
                    ),
                    order=2,
                    axes="token_x_layer",
                    point=point,
                    bootstrap=values,
                    formula="[A(t1,all,c)-A(t1,mid,c)]-[A(t0,all,c)-A(t0,mid,c)]",
                    token_from=token_from,
                    token_to=token_to,
                    fixed_component_scope=component,
                    bootstrap_seed=bootstrap_seed,
                )
            )
        for layer in LAYER_LEVELS:
            point, values = token_key(token_from, token_to, layer)
            rows.append(
                _interaction_summary(
                    interaction_id=(
                        f"token_{token_from}_to_{token_to}_x_add_k_at_layers_{layer}"
                    ),
                    order=2,
                    axes="token_x_component",
                    point=point,
                    bootstrap=values,
                    formula="[A(t1,l,both)-A(t1,l,V)]-[A(t0,l,both)-A(t0,l,V)]",
                    token_from=token_from,
                    token_to=token_to,
                    fixed_layer_scope=layer,
                    bootstrap_seed=bootstrap_seed,
                )
            )

    layer_key_values: dict[str, tuple[float, np.ndarray]] = {}
    for token in ("tail05", "tail15", "all"):
        point, values = layer_key(token)
        layer_key_values[token] = point, values
        rows.append(
            _interaction_summary(
                interaction_id=f"layer_mid_to_all_x_add_k_at_tokens_{token}",
                order=2,
                axes="layer_x_component",
                point=point,
                bootstrap=values,
                formula="[A(t,all,both)-A(t,all,V)]-[A(t,mid,both)-A(t,mid,V)]",
                fixed_token_scope=token,
                bootstrap_seed=bootstrap_seed,
            )
        )

    for token_from, token_to in TOKEN_EXPANSIONS:
        point_from, boot_from = layer_key_values[token_from]
        point_to, boot_to = layer_key_values[token_to]
        rows.append(
            _interaction_summary(
                interaction_id=(
                    f"token_{token_from}_to_{token_to}_x_layer_mid_to_all_x_add_k"
                ),
                order=3,
                axes="token_x_layer_x_component",
                point=point_to - point_from,
                bootstrap=boot_to - boot_from,
                formula="I_layer_x_component(t1)-I_layer_x_component(t0)",
                token_from=token_from,
                token_to=token_to,
                bootstrap_seed=bootstrap_seed,
            )
        )
    if len(rows) != 18:
        raise AssertionError("E6 factorial interaction table must contain 18 rows")
    return rows


CELL_FIELDS = (
    "path_id",
    "is_raw_control",
    "is_full_gold",
    "is_selected_marginal",
    "is_tiny_intersection",
    "token_scope",
    "layer_scope",
    "component_scope",
    "accuracy",
    "accuracy_ci95_low",
    "accuracy_ci95_high",
    "normalized_recovery",
    "recovery_ci95_low",
    "recovery_ci95_high",
    "max_t_recovery_ci95_low",
    "max_t_recovery_ci95_high",
    "logical_state_fraction",
    "logical_state_elements",
    "logical_state_bytes_bf16",
    "greedy_pf_split_em_numerator",
    "greedy_corpus_em_numerator",
    "greedy_denominator",
    "scope_note",
)

INTERACTION_FIELDS = (
    "interaction_id",
    "order",
    "axes",
    "token_scope_from",
    "token_scope_to",
    "fixed_token_scope",
    "fixed_layer_scope",
    "fixed_component_scope",
    "orientation",
    "formula",
    "estimate_accuracy_pp",
    "ci95_low_pp",
    "ci95_high_pp",
    "bootstrap_resamples",
    "bootstrap_seed",
    "interval",
    "multiplicity_adjusted",
    "scope_note",
)


def _write_csv(
    path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.2,
            "axes.titlesize": 8.4,
            "axes.labelsize": 7.5,
            "xtick.labelsize": 7.1,
            "ytick.labelsize": 7.1,
            "text.color": INK,
            "axes.edgecolor": INK,
            "axes.facecolor": WHITE,
            "figure.facecolor": WHITE,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _state_label(value: float) -> str:
    return f"{100.0 * value:.3g}%"


def build_heatmap(
    cell_rows: Sequence[Mapping[str, Any]],
    composition: Mapping[str, Any],
    *,
    png_path: Path,
    pdf_path: Path,
) -> None:
    """Render a deterministic 3x2, two-facet shared-color heatmap."""

    configure_matplotlib()
    row_by_path = {str(row["path_id"]): row for row in cell_rows}
    if set(row_by_path) != set(PATH_IDS):
        raise RuntimeError("heatmap input path set differs")
    cmap = LinearSegmentedColormap.from_list(
        "e6_recovery_blue",
        (BLUE_OPEN, BLUE_LIGHT, BLUE_MID, BLUE, BLUE_DARK),
        N=256,
    )
    norm = Normalize(vmin=0.0, vmax=100.0, clip=True)
    figure = plt.figure(figsize=(7.05, 3.28), constrained_layout=False)
    grid = figure.add_gridspec(
        1,
        3,
        width_ratios=(1.0, 1.0, 1.15),
        left=0.105,
        right=0.985,
        bottom=0.245,
        top=0.785,
        wspace=0.24,
    )
    axes = [figure.add_subplot(grid[0, 0]), figure.add_subplot(grid[0, 1])]
    callout = figure.add_subplot(grid[0, 2])
    token_labels = ("All 511", "Tail 15% (77)", "Tail 5% (26)")
    layer_labels = ("All 24", "Middle 8-11")
    facet_specs = (
        ("both", "(a) Recipient K+V restored"),
        ("value", "(b) Recipient V restored (K raw)"),
    )
    image = None
    for facet_index, ((component, title), axis) in enumerate(zip(facet_specs, axes)):
        matrix = np.asarray(
            [
                [
                    100.0
                    * float(
                        row_by_path[_factorial_path(token, layer, component)][
                            "normalized_recovery"
                        ]
                    )
                    for layer in LAYER_LEVELS
                ]
                for token in TOKEN_LEVELS
            ]
        )
        image = axis.imshow(matrix, cmap=cmap, norm=norm, aspect="equal")
        for row_index, token in enumerate(TOKEN_LEVELS):
            for column_index, layer in enumerate(LAYER_LEVELS):
                path_id = _factorial_path(token, layer, component)
                row = row_by_path[path_id]
                recovery_pct = 100.0 * float(row["normalized_recovery"])
                text_color = WHITE if recovery_pct >= 63.0 else INK
                axis.text(
                    column_index,
                    row_index - 0.08,
                    f"R {recovery_pct:.1f}%",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=8.0,
                    fontweight="bold",
                )
                axis.text(
                    column_index,
                    row_index + 0.20,
                    f"state {_state_label(float(row['logical_state_fraction']))}",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=5.4,
                )
                if path_id in SELECTED_MARGINAL_PATHS:
                    axis.add_patch(
                        Rectangle(
                            (column_index - 0.47, row_index - 0.47),
                            0.94,
                            0.94,
                            fill=False,
                            edgecolor=ORANGE,
                            linewidth=2.0,
                            zorder=5,
                        )
                    )
                if path_id == TINY_PATH:
                    axis.add_patch(
                        Rectangle(
                            (column_index - 0.495, row_index - 0.495),
                            0.99,
                            0.99,
                            fill=False,
                            edgecolor=INK,
                            linewidth=1.8,
                            linestyle=(0, (3, 2)),
                            zorder=6,
                        )
                    )
        axis.set_title(title, pad=5.0, loc="center")
        axis.set_xticks(range(2), layer_labels)
        axis.set_yticks(range(3), token_labels if facet_index == 0 else ())
        axis.set_xlabel("Layer scope")
        if facet_index == 0:
            axis.set_ylabel("Token scope")
        axis.tick_params(length=0, pad=3)
        axis.set_xticks(np.arange(-0.5, 2, 1), minor=True)
        axis.set_yticks(np.arange(-0.5, 3, 1), minor=True)
        axis.grid(which="minor", color=WHITE, linewidth=1.2)
        axis.tick_params(which="minor", bottom=False, left=False)
        for spine in axis.spines.values():
            spine.set_visible(False)

    callout.axis("off")
    marginals = [100.0 * float(value) for value in composition["marginal_recoveries"]]
    callout.text(
        0.0,
        0.98,
        "(c) Composition diagnostic",
        ha="left",
        va="top",
        fontsize=8.2,
        fontweight="bold",
    )
    callout.text(
        0.0,
        0.80,
        (
            f"{marginals[0]:.1f}% × {marginals[1]:.1f}% × "
            f"{marginals[2]:.1f}%\n"
            f"= {100.0 * float(composition['product_of_marginal_recoveries']):.1f}%"
        ),
        ha="left",
        va="top",
        fontsize=8.4,
        linespacing=1.35,
    )
    callout.text(
        0.0,
        0.53,
        (
            f"Observed tiny cell  "
            f"{100.0 * float(composition['tiny_recovery']):.1f}%\n"
            f"Residual  {100.0 * float(composition['residual_recovery']):+.1f} pp\n"
            f"95% CI  [{100.0 * float(composition['residual_ci95_low']):+.1f}, "
            f"{100.0 * float(composition['residual_ci95_high']):+.1f}]\n"
            "PF-split EM64  0/30"
        ),
        ha="left",
        va="top",
        fontsize=7.5,
        linespacing=1.45,
    )
    callout.text(
        0.0,
        0.20,
        "Diagnostic only - not an independence\nor factorization model.",
        ha="left",
        va="top",
        fontsize=6.6,
        color=GRAY,
        linespacing=1.25,
    )
    callout.add_line(Line2D((0.00, 0.12), (0.075, 0.075), color=ORANGE, linewidth=2.0))
    callout.text(0.15, 0.075, "Selected marginal", va="center", fontsize=6.5)
    callout.add_line(
        Line2D(
            (0.00, 0.12),
            (0.005, 0.005),
            color=INK,
            linewidth=1.8,
            linestyle=(0, (3, 2)),
        )
    )
    callout.text(0.15, 0.005, "Tiny intersection", va="center", fontsize=6.5)

    figure.suptitle(
        "E6 oracle factorial recovery across token, layer, and component scopes",
        x=0.105,
        y=0.975,
        ha="left",
        fontsize=10.5,
        fontweight="bold",
    )
    figure.text(
        0.105,
        0.905,
        (
            "SmolLM2/WikiText-2, n=90. Fill and large text: normalized recovery R; "
            "small text: logical overwritten state (not cost)."
        ),
        ha="left",
        va="top",
        fontsize=7.0,
        color=GRAY,
    )
    figure.text(
        0.105,
        0.858,
        "Anchors: raw A=71.13% (R=0); full recipient-prefix gold A=99.91% (R=100%).",
        ha="left",
        va="top",
        fontsize=6.8,
        color=GRAY,
    )
    if image is None:
        raise AssertionError("heatmap image was not created")
    color_axis = figure.add_axes((0.105, 0.135, 0.46, 0.024))
    colorbar = figure.colorbar(image, cax=color_axis, orientation="horizontal")
    colorbar.set_label("Normalized recovery R (%)", labelpad=2.0)
    colorbar.set_ticks((0, 25, 50, 75, 100))
    colorbar.outline.set_linewidth(0.6)
    colorbar.ax.tick_params(length=2.0, width=0.6, pad=1.5)
    figure.text(
        0.105,
        0.012,
        (
            "Oracle hybrids; state% is logical tensor payload - not FLOPs, traffic, "
            "latency, or deployable repair cost."
        ),
        ha="left",
        va="bottom",
        fontsize=6.25,
        color=GRAY,
    )

    png_metadata = {"Software": "scripts/analyze_e6_factorial_secondary.py"}
    pdf_metadata = {
        "Title": "E6 Oracle Factorial Recovery Heatmap",
        "Author": "Zhiheng Zhang, Zhaofeng Wei, Mujie Xu, Zhixin Zhang, Kunjun Wu",
        "Subject": "Post-hoc visualization of the frozen E6 factorial grid",
        "Keywords": "KV relocation, factorial anatomy, negative result",
        "Creator": "scripts/analyze_e6_factorial_secondary.py",
        "CreationDate": PDF_TIMESTAMP,
        "ModDate": PDF_TIMESTAMP,
    }
    figure.savefig(
        png_path,
        format="png",
        dpi=300,
        metadata=png_metadata,
        facecolor=WHITE,
    )
    figure.savefig(
        pdf_path,
        format="pdf",
        dpi=300,
        metadata=pdf_metadata,
        facecolor=WHITE,
    )
    plt.close(figure)


def build_compact_heatmap(
    cell_rows: Sequence[Mapping[str, Any]],
    composition: Mapping[str, Any],
    *,
    png_path: Path,
    pdf_path: Path,
) -> None:
    """Render a column-scale 3:1 companion panel for the paper main text."""

    configure_matplotlib()
    row_by_path = {str(row["path_id"]): row for row in cell_rows}
    if set(row_by_path) != set(PATH_IDS):
        raise RuntimeError("compact heatmap input path set differs")
    cmap = LinearSegmentedColormap.from_list(
        "e6_recovery_blue_compact",
        (BLUE_OPEN, BLUE_LIGHT, BLUE_MID, BLUE, BLUE_DARK),
        N=256,
    )
    norm = Normalize(vmin=0.0, vmax=100.0, clip=True)
    figure = plt.figure(figsize=(3.35, 1.12), constrained_layout=False)
    grid = figure.add_gridspec(
        1,
        3,
        width_ratios=(1.0, 1.0, 1.28),
        left=0.115,
        right=0.995,
        bottom=0.235,
        top=0.79,
        wspace=0.16,
    )
    axes = [figure.add_subplot(grid[0, 0]), figure.add_subplot(grid[0, 1])]
    callout = figure.add_subplot(grid[0, 2])
    facet_specs = (("both", "K+V"), ("value", "V only (K raw)"))
    token_labels = ("All", "Tail 15", "Tail 5")
    layer_labels = ("All L", "Mid L")
    image = None
    for facet_index, ((component, title), axis) in enumerate(zip(facet_specs, axes)):
        matrix = np.asarray(
            [
                [
                    100.0
                    * float(
                        row_by_path[_factorial_path(token, layer, component)][
                            "normalized_recovery"
                        ]
                    )
                    for layer in LAYER_LEVELS
                ]
                for token in TOKEN_LEVELS
            ]
        )
        image = axis.imshow(matrix, cmap=cmap, norm=norm, aspect="auto")
        for row_index, token in enumerate(TOKEN_LEVELS):
            for column_index, layer in enumerate(LAYER_LEVELS):
                path_id = _factorial_path(token, layer, component)
                row = row_by_path[path_id]
                recovery_pct = 100.0 * float(row["normalized_recovery"])
                text_color = WHITE if recovery_pct >= 63.0 else INK
                axis.text(
                    column_index,
                    row_index - 0.10,
                    f"R {recovery_pct:.1f}",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=4.65,
                    fontweight="bold",
                )
                axis.text(
                    column_index,
                    row_index + 0.22,
                    f"s {_state_label(float(row['logical_state_fraction']))}",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=3.45,
                )
                if path_id in SELECTED_MARGINAL_PATHS:
                    axis.add_patch(
                        Rectangle(
                            (column_index - 0.48, row_index - 0.47),
                            0.96,
                            0.94,
                            fill=False,
                            edgecolor=ORANGE,
                            linewidth=1.15,
                            zorder=5,
                        )
                    )
                if path_id == TINY_PATH:
                    axis.add_patch(
                        Rectangle(
                            (column_index - 0.495, row_index - 0.495),
                            0.99,
                            0.99,
                            fill=False,
                            edgecolor=INK,
                            linewidth=1.0,
                            linestyle=(0, (3, 2)),
                            zorder=6,
                        )
                    )
        axis.set_title(title, pad=1.4, fontsize=5.3, fontweight="bold")
        axis.set_xticks(range(2), layer_labels, fontsize=4.25)
        axis.set_yticks(
            range(3), token_labels if facet_index == 0 else (), fontsize=4.25
        )
        axis.tick_params(length=0, pad=1.2)
        axis.set_xticks(np.arange(-0.5, 2, 1), minor=True)
        axis.set_yticks(np.arange(-0.5, 3, 1), minor=True)
        axis.grid(which="minor", color=WHITE, linewidth=0.65)
        axis.tick_params(which="minor", bottom=False, left=False)
        for spine in axis.spines.values():
            spine.set_visible(False)

    callout.axis("off")
    marginals = [100.0 * float(value) for value in composition["marginal_recoveries"]]
    callout.text(
        0.0,
        0.99,
        "Product diagnostic",
        ha="left",
        va="top",
        fontsize=5.25,
        fontweight="bold",
    )
    callout.text(
        0.0,
        0.78,
        (
            f"{marginals[0]:.1f} x {marginals[1]:.1f} x {marginals[2]:.1f}"
            f" = {100.0 * float(composition['product_of_marginal_recoveries']):.1f}%"
        ),
        ha="left",
        va="top",
        fontsize=4.25,
    )
    callout.text(
        0.0,
        0.56,
        (
            f"Tiny  {100.0 * float(composition['tiny_recovery']):.1f}%\n"
            f"Residual  {100.0 * float(composition['residual_recovery']):+.1f} pp\n"
            f"CI  [{100.0 * float(composition['residual_ci95_low']):+.1f}, "
            f"{100.0 * float(composition['residual_ci95_high']):+.1f}]\n"
            "EM64  0/30"
        ),
        ha="left",
        va="top",
        fontsize=4.15,
        linespacing=1.28,
    )
    callout.add_line(Line2D((0.00, 0.13), (0.105, 0.105), color=ORANGE, linewidth=1.15))
    callout.text(0.16, 0.105, "marginal", va="center", fontsize=3.75)
    callout.add_line(
        Line2D(
            (0.52, 0.65),
            (0.105, 0.105),
            color=INK,
            linewidth=1.0,
            linestyle=(0, (3, 2)),
        )
    )
    callout.text(0.68, 0.105, "tiny", va="center", fontsize=3.75)

    figure.text(
        0.115,
        0.965,
        "Raw A=71.13% (R=0)  |  Gold A=99.91% (R=100)",
        ha="left",
        va="top",
        fontsize=4.4,
        color=GRAY,
    )
    if image is None:
        raise AssertionError("compact heatmap image was not created")
    color_axis = figure.add_axes((0.115, 0.075, 0.49, 0.018))
    colorbar = figure.colorbar(image, cax=color_axis, orientation="horizontal")
    colorbar.set_ticks((0, 50, 100))
    colorbar.ax.tick_params(length=1.3, width=0.45, pad=0.6, labelsize=3.8)
    colorbar.outline.set_linewidth(0.45)
    figure.text(
        0.622,
        0.083,
        "R (%)",
        ha="left",
        va="center",
        fontsize=4.0,
        color=INK,
    )

    png_metadata = {"Software": "scripts/analyze_e6_factorial_secondary.py"}
    pdf_metadata = {
        "Title": "Compact E6 Oracle Factorial Recovery Heatmap",
        "Author": "Zhiheng Zhang, Zhaofeng Wei, Mujie Xu, Zhixin Zhang, Kunjun Wu",
        "Subject": "Compact post-hoc visualization of the frozen E6 factorial grid",
        "Keywords": "KV relocation, factorial anatomy, negative result",
        "Creator": "scripts/analyze_e6_factorial_secondary.py",
        "CreationDate": PDF_TIMESTAMP,
        "ModDate": PDF_TIMESTAMP,
    }
    figure.savefig(
        png_path,
        format="png",
        dpi=300,
        metadata=png_metadata,
        facecolor=WHITE,
    )
    figure.savefig(
        pdf_path,
        format="pdf",
        dpi=300,
        metadata=pdf_metadata,
        facecolor=WHITE,
    )
    plt.close(figure)


def build_figure_contract(analysis: Mapping[str, Any]) -> str:
    source = analysis["sources"]
    composition = analysis["composition_diagnostic"]
    return f"""# E6 factorial heatmap contract

- **Analytical question:** how do the three post-E5-selected oracle axes vary
  across the complete frozen E6 3x2x2 grid, and what happens at their declared
  smallest intersection?
- **Supported takeaway:** the three strong one-axis marginal recoveries do not
  compose into the smallest tested intersection. The predeclared product
  diagnostic is `{100.0 * composition['product_of_marginal_recoveries']:.1f}%`,
  while the tiny-cell recovery is `{100.0 * composition['tiny_recovery']:.1f}%`
  (residual `{100.0 * composition['residual_recovery']:.1f}` recovery points).
- **Family and variant:** two-facet 3x2 heatmap. Rows are all/tail-15/tail-5
  token scopes; columns are all/middle layer scopes; facets are K+V and V-only.
- **Scale:** both panels share a linear 0--100% normalized-recovery color scale.
  Raw and full-gold anchors are common to all cells, so recovery is an affine
  transformation of accuracy within this frozen audit.
- **Cell text:** large text is normalized recovery `R`; small text is logical
  overwritten-state fraction. The latter is not a measured or modeled cost.
- **Non-color encoding:** solid orange outlines mark the three selected
  marginals; a dashed charcoal outline marks the frozen tiny intersection.
- **Callout:** reports only the predeclared multiplicative diagnostic, its
  percentile interval, and tiny-cell PF-split EM64. It is not an independence
  theorem or mechanistic factorization model.
- **Inference boundary:** the 18 accuracy-scale DiDs in
  `factorial_interactions.csv` are post-hoc descriptive contrasts with paired,
  seed-stratified percentile intervals and no multiplicity correction. They are
  not the figure's confirmatory claim.
- **Cell-table intervals:** `factorial_cells.csv` preserves the pointwise
  percentile recovery intervals and adds explicit `max_t_recovery_ci95_low`
  and `max_t_recovery_ci95_high` columns for the frozen 12-cell oracle family.
  Those simultaneous intervals are independently reconstructed from the frozen
  bootstrap and reconciled against the original E6 `path_rows.csv`; the raw
  control is outside that family and therefore has blank max-T fields.
- **Population:** the same 90 SmolLM2/WikiText-2 E6 cases, 30 per content-seed
  stratum; greedy EM uses the frozen 30-case subset.
- **State boundary:** all cells are oracle hybrid cache states and may be
  unreachable by an ordinary selective forward. Logical state fraction is not
  recomputation percentage, FLOPs, HBM traffic, latency, or speedup.
- **Output:** a full vector PDF/300-dpi PNG for supplement use, a compact 3:1
  vector PDF/PNG designed for 0.43--0.46 `\\textwidth` in the main paper, and
  complete machine-readable cell/interaction CSVs. The compact version removes
  the title/subtitle/footer and delegates those qualifications to its caption;
  it retains both 3x2 grids, common anchors, cell values, and product callout.

## Frozen source bindings

- E6 protocol: `{source['protocol']['sha256']}`
- Raw manifest: `{source['raw']['manifest_sha256']}`
- Raw completion: `{source['raw']['completion_sha256']}`
- Physical 90-case set: `{source['raw']['physical_case_set_sha256']}`
- Aggregate analysis: `{source['aggregate']['analysis_sha256']}`
- Aggregate path rows: `{source['aggregate']['path_rows_sha256']}`
- Aggregate contrast rows: `{source['aggregate']['contrast_rows_sha256']}`

## Caption-ready text

**Frozen E6 factorial oracle audit.** Fill and large text show unclipped
normalized raw-to-gold recovery; small text shows the logical fraction of
overwritten K/V state. Both facets share the same 0--100% scale. Solid outlines
mark the three post-E5-selected marginals and the dashed outline marks their
frozen tiny intersection. The right callout is the predeclared multiplicative
composition diagnostic, not an independence or factorization model. All states
are oracle hybrids; logical state fraction is not recomputation, memory traffic,
latency, or a deployable repair cost.
"""


def build_readme(analysis: Mapping[str, Any]) -> str:
    composition = analysis["composition_diagnostic"]
    validation = analysis["data_validation"]
    interval_clause = (
        "state budgets, pointwise and max-T simultaneous intervals, and "
        "predeclared product residual"
        if validation["frozen_bootstrap_intervals_reconciled"]
        else "state budgets and predeclared product-residual point estimate"
    )
    return f"""# E6 factorial secondary analysis

## Scope

This is an append-only, CPU-only, post-hoc secondary analysis of the already
frozen E6 case artifacts. It executed **zero model forwards**, used no GPU, and
did not modify the canonical E6 protocol, raw evidence, or aggregate results.

The 12 factorial cells are oracle hybrid cache states, not executable repairs.
Logical overwritten-state fraction is not recomputation, FLOPs, HBM traffic,
latency, or a deployable speedup budget.

## Reconciled result

All 90 physical case hashes match the frozen completion evidence. The complete
case-by-path matrix, both greedy EM references, {interval_clause} reconcile with the frozen E6
aggregates within absolute tolerance `{analysis['data_validation']['absolute_tolerance']}`;
the maximum observed numerical difference is
`{analysis['data_validation']['maximum_absolute_difference']}`.

The frozen tiny tail-5/middle/V-only cell overwrites
`{100.0 * analysis['tiny_cell']['logical_state_fraction']:.6f}%` of logical
state, recovers `{100.0 * composition['tiny_recovery']:.2f}%` of the raw-to-gold
accuracy gap, and obtains PF-split EM64 `0/30`. Its recovery is
`{100.0 * composition['residual_recovery']:.2f}` points relative to the
predeclared multiplicative marginal diagnostic (95% CI
`[{100.0 * composition['residual_ci95_low']:.2f},
{100.0 * composition['residual_ci95_high']:.2f}]`).

## Post-hoc DiDs

`factorial_interactions.csv` contains all 15 conditional two-factor faces and
three token-contrast three-way differences-in-differences on the original
accuracy scale. Positive values mean a positive departure from additive
accuracy differences under the row's explicit expansion orientation.

These interactions were not predeclared, receive unadjusted paired
seed-stratified percentile intervals, and are descriptive only. The token factor
has three levels, so there is no unique global token interaction without an
explicit contrast. Accuracy ceiling compression may affect contrasts involving
the full-gold cell. E6's frozen product residual remains the primary composition
diagnostic.

## Files

- `analysis.json`: sources, validation record, anchors, cell summaries,
  composition diagnostic, interaction contract, and scope.
- `factorial_cells.csv`: all 12 factorial cells plus the raw control, including
  accuracy, pointwise recovery intervals, frozen 12-cell max-T simultaneous
  recovery intervals, logical state, and both EM64 references. Raw is outside
  the oracle family and has blank max-T fields.
- `factorial_interactions.csv`: 18 post-hoc accuracy-scale DiD rows with paired
  percentile intervals.
- `factorial_heatmap.pdf` and `factorial_heatmap.png`: shared-color two-facet
  full-size supplement figure.
- `factorial_heatmap_compact.pdf` and `factorial_heatmap_compact.png`: 3:1
  column-scale companion designed for side-by-side main-paper placement.
- `figure_contract.md`: visual and claim contract with caption-ready wording.
- `manifest.json`: frozen source hashes, generator hash, and output hashes.

## Reproduce

From the repository root:

```bash
python3 scripts/analyze_e6_factorial_secondary.py
pytest -q tests/test_e6_factorial_secondary.py
```
"""


def build_analysis(
    *,
    project_root: Path = PROJECT_ROOT,
    raw_root: Path = DEFAULT_RAW_ROOT,
    aggregate_root: Path = DEFAULT_AGGREGATE_ROOT,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    verify_frozen: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    raw_root = resolve(raw_root, project_root)
    aggregate_root = resolve(aggregate_root, project_root)
    data = load_frozen_e6(
        raw_root,
        aggregate_root,
        project_root=project_root,
        verify_frozen=verify_frozen,
    )
    indices = stratified_bootstrap_indices(
        [int(row["content_seed"]) for row in data.cases],
        resamples=bootstrap_resamples,
        seed=bootstrap_seed,
    )
    cell_rows, points, boot, max_t_recovery_critical = build_cell_rows(
        data, bootstrap_indices=indices
    )
    composition = build_composition_diagnostic(points, boot)
    interaction_rows = build_interaction_rows(
        points, boot, bootstrap_seed=bootstrap_seed
    )
    formal_bootstrap = (
        bootstrap_resamples == BOOTSTRAP_RESAMPLES and bootstrap_seed == BOOTSTRAP_SEED
    )
    validation = _validate_aggregate_rows(
        aggregate_root=aggregate_root,
        cell_rows=cell_rows,
        composition=composition,
        compare_bootstrap_intervals=formal_bootstrap,
    )
    rows_by_path = {str(row["path_id"]): row for row in cell_rows}
    raw_row = rows_by_path[RAW_PATH]
    gold_row = rows_by_path[GOLD_PATH]
    tiny_row = rows_by_path[TINY_PATH]
    analysis = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "analysis_date": "2026-07-21",
        "scope": {
            "analysis_class": "post-hoc exploratory descriptive secondary analysis",
            "append_only": True,
            "new_model_forwards": 0,
            "new_gpu_work": False,
            "canonical_e6_files_modified": False,
            "deployable_repair_evaluation": False,
            "latency_or_recomputation_claim": False,
            "selection_adjusted_inference": False,
            "factorization_or_independence_claim": False,
        },
        "sources": data.source_bindings,
        "data_validation": validation,
        "statistics_contract": {
            "independent_unit": "complete case",
            "pairing": "all 13 paths remain paired within each complete case",
            "case_count": EXPECTED_CASES,
            "strata": {str(seed): CASES_PER_SEED for seed in CONTENT_SEEDS},
            "bootstrap_resamples": bootstrap_resamples,
            "bootstrap_seed": bootstrap_seed,
            "interval": "paired seed-stratified case-bootstrap percentile 95% CI",
            "max_t_recovery_interval": (
                "12-cell oracle-family max-T simultaneous 95% CI, reproduced "
                "from the same paired seed-stratified bootstrap"
            ),
            "max_t_recovery_family": list(FACTORIAL_PATHS),
            "max_t_recovery_critical": max_t_recovery_critical,
            "normalized_recovery": "(A_path - A_raw) / (A_gold - A_raw), unclipped",
            "interaction_scale": "absolute top-1 accuracy percentage points",
            "interaction_multiple_testing": (
                "none; all DiD intervals are post-hoc descriptive and unadjusted"
            ),
            "token_factor_note": (
                "three levels; every reported interaction specifies its token contrast"
            ),
            "axis_selection_note": (
                "axes were selected after E5 on the same 90 cases; not selection-adjusted"
            ),
        },
        "anchors": {
            "raw_path": RAW_PATH,
            "raw_accuracy": raw_row["accuracy"],
            "gold_path": GOLD_PATH,
            "gold_accuracy": gold_row["accuracy"],
            "raw_to_gold_gap_accuracy_pp": 100.0
            * (float(gold_row["accuracy"]) - float(raw_row["accuracy"])),
        },
        "tiny_cell": tiny_row,
        "composition_diagnostic": composition,
        "factorial_cells": cell_rows,
        "posthoc_accuracy_scale_interactions": interaction_rows,
        "figure": {
            "png": "factorial_heatmap.png",
            "pdf": "factorial_heatmap.pdf",
            "compact_png": "factorial_heatmap_compact.png",
            "compact_pdf": "factorial_heatmap_compact.pdf",
            "contract": "figure_contract.md",
            "fill": "normalized recovery R on one shared linear 0--100% scale",
            "cell_secondary_text": "logical state fraction; explicitly not cost",
            "compact_target": "0.43--0.46 textwidth; approximately 3:1 aspect ratio",
        },
        "machine_readable_tables": {
            "cells": "factorial_cells.csv",
            "interactions": "factorial_interactions.csv",
        },
    }
    return analysis, cell_rows, interaction_rows


def run(
    *,
    project_root: Path = PROJECT_ROOT,
    raw_root: Path = DEFAULT_RAW_ROOT,
    aggregate_root: Path = DEFAULT_AGGREGATE_ROOT,
    output: Path = DEFAULT_OUTPUT,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    verify_frozen: bool = True,
) -> dict[str, Any]:
    output = resolve(output, project_root)
    output.mkdir(parents=True, exist_ok=True)
    analysis, cell_rows, interaction_rows = build_analysis(
        project_root=project_root,
        raw_root=raw_root,
        aggregate_root=aggregate_root,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=bootstrap_seed,
        verify_frozen=verify_frozen,
    )
    analysis_path = output / "analysis.json"
    cells_path = output / "factorial_cells.csv"
    interactions_path = output / "factorial_interactions.csv"
    png_path = output / "factorial_heatmap.png"
    pdf_path = output / "factorial_heatmap.pdf"
    compact_png_path = output / "factorial_heatmap_compact.png"
    compact_pdf_path = output / "factorial_heatmap_compact.pdf"
    contract_path = output / "figure_contract.md"
    readme_path = output / "README.md"

    _write_json(analysis_path, analysis)
    _write_csv(cells_path, cell_rows, CELL_FIELDS)
    _write_csv(interactions_path, interaction_rows, INTERACTION_FIELDS)
    build_heatmap(
        cell_rows,
        analysis["composition_diagnostic"],
        png_path=png_path,
        pdf_path=pdf_path,
    )
    build_compact_heatmap(
        cell_rows,
        analysis["composition_diagnostic"],
        png_path=compact_png_path,
        pdf_path=compact_pdf_path,
    )
    contract_path.write_text(build_figure_contract(analysis), encoding="utf-8")
    readme_path.write_text(build_readme(analysis), encoding="utf-8")

    artifacts = (
        analysis_path,
        cells_path,
        interactions_path,
        png_path,
        pdf_path,
        compact_png_path,
        compact_pdf_path,
        contract_path,
        readme_path,
    )
    script_path = Path(__file__).resolve()
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "status": "complete",
        "scope": (
            "append-only post-hoc CPU-only secondary analysis; zero model forwards; "
            "canonical E6 inputs remain immutable"
        ),
        "generator": {
            "path": script_path.relative_to(project_root).as_posix(),
            "sha256": canonicalized_sha256_file(script_path),
            "numpy_version": np.__version__,
            "matplotlib_version": matplotlib.__version__,
        },
        "source_bindings": analysis["sources"],
        "statistics_contract": analysis["statistics_contract"],
        "artifacts": {
            path.name: {"sha256": canonicalized_sha256_file(path), "bytes": path.stat().st_size}
            for path in artifacts
        },
        "paper_copy_contract": {
            "destination": "paper/figures",
            "copies_are_byte_identical": True,
            "main_tex_modified_by_this_analysis": False,
        },
        "manifest_self_hash": "intentionally omitted to avoid a circular digest",
    }
    _write_json(output / "manifest.json", manifest)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--aggregate-root", type=Path, default=DEFAULT_AGGREGATE_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = run(
        raw_root=args.raw_root,
        aggregate_root=args.aggregate_root,
        output=args.output,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
