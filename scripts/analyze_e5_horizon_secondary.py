#!/usr/bin/env python3
"""Post-hoc horizon analysis of the frozen SmolLM2 E5 case artifacts.

This script performs no model forward pass.  It reads the already-frozen E5
teacher-forced correctness arrays and asks a descriptive question: is the
accuracy recovered by oracle tail-state patches concentrated near the start of
the 64-token continuation?  The 30-case E4e code-diff audit is shown only as a
workload-context panel; it has no tail intervention and cannot establish that
the E5 anatomy transfers to code editing.

The analysis is exploratory and post-hoc.  Block summaries receive paired,
stratified case-bootstrap intervals.  The 64 per-step estimates are curves, not
64 hypothesis tests.  Oracle cache patches are causal probes, not executable
repairs, recomputation budgets, or latency measurements.
"""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import csv
import datetime as dt
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
import numpy as np


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_E5_ROOT = Path("results/raw/remote/e5/causal_patching_v1")
DEFAULT_E4E_ROOT = Path("results/raw/remote/e4e/code_diff_replay_v1")
DEFAULT_OUTPUT = Path("results/secondary/e5_horizon_v1")

SCHEMA_VERSION = "e5-horizon-secondary-analysis-v1"
MANIFEST_SCHEMA_VERSION = "e5-horizon-secondary-manifest-v1"
CASE_SCHEMA_VERSION = "e5-failure-anatomy-case-v1"
E4E_CASE_SCHEMA_VERSION = "e4e-code-diff-replay-case-v1"
E5_PROTOCOL_SHA256 = "7132dc95374e4f7d61d5038058b6ecc501f3f4e5afdacd8c7ef3c65d2ef335a4"
E5_RUN_FINGERPRINT = "60a1c48d849e9404dafd29296a4c6966bf46989d9b3e8b8788a268b7fe8f249b"
E5_MANIFEST_SHA256 = "09c7c5fca56d6d4f0c85acb0880e646f4a27bee9ede3e6c338db96b22aa61206"
E5_COMPLETION_SHA256 = "613efdea76c311e485ac27235131893e4529593ed81c907da26b7ce927fc1ff9"
E5_CASE_SET_SHA256 = "5b2f2335f653e34795988d3adde8265e30450f3832b5e5b092396fcfa62b4fd0"
E5_AGGREGATE_ANALYSIS_SHA256 = (
    "5dd9e5111cd17dbd305021f49e4b7d199f40ffa4b93ce96d1a1b3a3a8eac0583"
)
E4E_PROTOCOL_SHA256 = "097d871b728d1c47148284f68976377452d57ae93604423da4227ca4d167f8f7"
E4E_RUN_FINGERPRINT = "6d226a25cfc6d0ef6ac5140f7d8638bf5c595ddebbad2995f72df0698c034113"
E4E_MANIFEST_SHA256 = "022d5d134c001a7a490f29df7bcf83da6dab8b3b48f9366bd4d5e808f9001d7a"
E4E_COMPLETION_SHA256 = "4e9a81b64c45dbf675828be1700fc5e7bedd6662456cd2a12441f0093d3faeaa"
E4E_CASE_SET_SHA256 = "c19a39d179e24e720cef7f2526078aa245c370a419a1efaa3109e89854c84404"
E4E_AGGREGATE_ANALYSIS_SHA256 = (
    "f4fedd99669a0b6e340b3d22a3deb012b04050b34aa2066a5969d2378dfead82"
)

E5_EXPECTED_CASES = 90
E5_CONTENT_SEEDS = (11, 23, 47)
E5_CASES_PER_SEED = 30
E4E_EXPECTED_CASES = 30
E4E_REPOSITORIES = ("flask", "httpx", "requests")
E4E_CASES_PER_REPOSITORY = 10
HORIZON = 64
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20_260_720
DENOMINATOR_FLOOR = 1e-12

GOLD_PATH = "pf_split_gold"
RAW_PATH = "tx_raw"
TAIL_PATHS = ("token_tail_q05", "token_tail_q15", "token_tail_q30")
E5_PATHS = (GOLD_PATH, RAW_PATH, *TAIL_PATHS)
WINDOWS = (
    ("step_1", 0, 1),
    ("steps_1_4", 0, 4),
    ("steps_1_16", 0, 16),
    ("steps_17_64", 16, 64),
)
NONOVERLAPPING_WINDOWS = (
    ("steps_1_8", 0, 8),
    ("steps_9_16", 8, 16),
    ("steps_17_32", 16, 32),
    ("steps_33_48", 32, 48),
    ("steps_49_64", 48, 64),
)

INK = "#202428"
BLUE = "#2F6B9A"
BLUE_LIGHT = "#77A7C8"
ORANGE = "#D57A24"
PURPLE = "#76528E"
GRAY = "#737C85"
GRAY_LIGHT = "#B8BEC4"
GRID = "#E4E7EA"
WHITE = "#FFFFFF"
PDF_TIMESTAMP = dt.datetime(2026, 7, 20, 12, 0, 0, tzinfo=dt.timezone.utc)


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


def _case_set_sha256(paths: Sequence[Path], project_root: Path) -> str:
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


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"{path} must contain a JSON object")
    return payload


def load_e5_cases(
    e5_root: Path, *, project_root: Path = PROJECT_ROOT, verify_frozen: bool = True
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Load and strictly validate the 90 frozen E5 primary-cell case files."""

    manifest_path = e5_root / "manifest.json"
    completion_path = e5_root / "completion.json"
    paths = sorted(e5_root.glob("shard_*_of_*/cases/*.json"))
    if len(paths) != E5_EXPECTED_CASES:
        raise RuntimeError(f"expected {E5_EXPECTED_CASES} E5 cases, found {len(paths)}")
    if verify_frozen:
        expected_files = (
            (manifest_path, E5_MANIFEST_SHA256),
            (completion_path, E5_COMPLETION_SHA256),
            (
                project_root / "results/e5/causal_patching_v1/analysis.json",
                E5_AGGREGATE_ANALYSIS_SHA256,
            ),
        )
        for path, expected in expected_files:
            if canonicalized_sha256_file(path) != expected:
                raise RuntimeError(f"frozen E5 source differs: {path}")
        if _case_set_sha256(paths, project_root) != E5_CASE_SET_SHA256:
            raise RuntimeError("frozen E5 case-set digest differs")

    cases: list[dict[str, Any]] = []
    matrices = {path: [] for path in E5_PATHS}
    seen_ids: set[str] = set()
    seen_indices: set[int] = set()
    for path in paths:
        case = _load_json(path)
        case_id = str(case.get("case_id", ""))
        if not case_id or case_id in seen_ids:
            raise RuntimeError("E5 case IDs must be non-empty and unique")
        seen_ids.add(case_id)
        global_index = int(case.get("global_index", -1))
        if global_index in seen_indices:
            raise RuntimeError("E5 global indices must be unique")
        seen_indices.add(global_index)
        checks = {
            "schema_version": case.get("schema_version") == CASE_SCHEMA_VERSION,
            "status": case.get("status") == "complete",
            "protocol": case.get("protocol_sha256") == E5_PROTOCOL_SHA256,
            "run": case.get("run_fingerprint") == E5_RUN_FINGERPRINT,
            "regime": case.get("regime") == "primary_n2048_l512",
            "horizon": int(case.get("b", -1)) == HORIZON,
            "oracle": case.get("oracle_address") is True,
            "no_decoded_text": case.get("contains_decoded_text") is False,
            "no_token_ids": case.get("contains_token_id_arrays") is False,
        }
        if not all(checks.values()):
            failed = sorted(name for name, passed in checks.items() if not passed)
            raise RuntimeError(f"E5 case contract failure {case_id}: {failed}")
        content_seed = int(case.get("content_seed", -1))
        if content_seed not in E5_CONTENT_SEEDS:
            raise RuntimeError(f"unexpected E5 content seed in {case_id}")
        path_payloads = case.get("paths")
        if not isinstance(path_payloads, dict):
            raise RuntimeError(f"missing E5 paths in {case_id}")
        for path_id in E5_PATHS:
            try:
                vector = path_payloads[path_id]["continuation"]["candidate"][
                    "corpus_top1_correct"
                ]
            except (KeyError, TypeError) as exc:
                raise RuntimeError(f"missing {path_id} correctness in {case_id}") from exc
            matrices[path_id].append(
                _require_bool_vector(vector, label=f"{case_id}:{path_id}")
            )
        cases.append(
            {
                "case_id": case_id,
                "content_seed": content_seed,
                "global_index": global_index,
                "source_path": path.relative_to(project_root).as_posix(),
                "source_sha256": canonicalized_sha256_file(path),
            }
        )

    cases.sort(key=lambda row: int(row["global_index"]))
    if seen_indices != set(range(E5_EXPECTED_CASES)):
        raise RuntimeError("E5 global indices must be exactly 0..89")
    if Counter(row["content_seed"] for row in cases) != Counter(
        {seed: E5_CASES_PER_SEED for seed in E5_CONTENT_SEEDS}
    ):
        raise RuntimeError("E5 seed strata do not contain 30 cases each")

    # The path vectors were appended in lexical file order; reorder them to the
    # canonical global-index case order before any paired computation.
    lexical_cases = sorted(cases, key=lambda row: str(row["source_path"]))
    lexical_index = {str(row["case_id"]): i for i, row in enumerate(lexical_cases)}
    order = [lexical_index[str(row["case_id"])] for row in cases]
    arrays = {
        path_id: np.stack(vectors, axis=0)[order]
        for path_id, vectors in matrices.items()
    }
    return cases, arrays


def load_e4e_cases(
    e4e_root: Path, *, project_root: Path = PROJECT_ROOT, verify_frozen: bool = True
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Load the E4e quality arrays used solely as workload context."""

    manifest_path = e4e_root / "manifest.json"
    completion_path = e4e_root / "completion.json"
    paths = sorted(e4e_root.glob("shard_*_of_*/cases/*.json"))
    if len(paths) != E4E_EXPECTED_CASES:
        raise RuntimeError(f"expected {E4E_EXPECTED_CASES} E4e cases, found {len(paths)}")
    if verify_frozen:
        for path, expected in (
            (manifest_path, E4E_MANIFEST_SHA256),
            (completion_path, E4E_COMPLETION_SHA256),
            (
                project_root / "results/e4e/code_diff_replay_v1/analysis.json",
                E4E_AGGREGATE_ANALYSIS_SHA256,
            ),
        ):
            if canonicalized_sha256_file(path) != expected:
                raise RuntimeError(f"frozen E4e source differs: {path}")
        if _case_set_sha256(paths, project_root) != E4E_CASE_SET_SHA256:
            raise RuntimeError("frozen E4e case-set digest differs")

    cases: list[dict[str, Any]] = []
    matrices: dict[str, list[np.ndarray]] = {
        "pf": [],
        "tx_b1": [],
        "pf_tx_top1_agreement": [],
    }
    seen_ids: set[str] = set()
    seen_indices: set[int] = set()
    for path in paths:
        case = _load_json(path)
        case_id = str(case.get("case_id", ""))
        global_index = int(case.get("global_index", -1))
        repository = str(case.get("repository", ""))
        if not case_id or case_id in seen_ids or global_index in seen_indices:
            raise RuntimeError("E4e case IDs and global indices must be unique")
        seen_ids.add(case_id)
        seen_indices.add(global_index)
        checks = {
            "schema": case.get("schema_version") == E4E_CASE_SCHEMA_VERSION,
            "status": case.get("status") == "complete",
            "protocol": case.get("protocol_sha256") == E4E_PROTOCOL_SHA256,
            "run": case.get("run_fingerprint") == E4E_RUN_FINGERPRINT,
            "quality_only": case.get("quality_only") is True,
            "timing": case.get("timing_reportable") is False,
            "horizon": int(case.get("continuation", {}).get("horizon", -1))
            == HORIZON,
            "repository": repository in E4E_REPOSITORIES,
        }
        if not all(checks.values()):
            failed = sorted(name for name, passed in checks.items() if not passed)
            raise RuntimeError(f"E4e case contract failure {case_id}: {failed}")
        continuation = case["continuation"]
        matrices["pf"].append(
            _require_bool_vector(
                continuation["pf"]["corpus_top1_correct"], label=f"{case_id}:pf"
            )
        )
        matrices["tx_b1"].append(
            _require_bool_vector(
                continuation["tx_b1"]["corpus_top1_correct"],
                label=f"{case_id}:tx_b1",
            )
        )
        matrices["pf_tx_top1_agreement"].append(
            _require_bool_vector(
                continuation["pf_vs_tx_b1"]["top1_agreement"],
                label=f"{case_id}:pf_tx_top1_agreement",
            )
        )
        cases.append(
            {
                "case_id": case_id,
                "global_index": global_index,
                "repository": repository,
                "source_path": path.relative_to(project_root).as_posix(),
                "source_sha256": canonicalized_sha256_file(path),
            }
        )

    cases.sort(key=lambda row: int(row["global_index"]))
    if seen_indices != set(range(E4E_EXPECTED_CASES)):
        raise RuntimeError("E4e global indices must be exactly 0..29")
    if Counter(row["repository"] for row in cases) != Counter(
        {repo: E4E_CASES_PER_REPOSITORY for repo in E4E_REPOSITORIES}
    ):
        raise RuntimeError("E4e repository strata do not contain ten cases each")
    lexical_cases = sorted(cases, key=lambda row: str(row["source_path"]))
    lexical_index = {str(row["case_id"]): i for i, row in enumerate(lexical_cases)}
    order = [lexical_index[str(row["case_id"])] for row in cases]
    arrays = {
        path_id: np.stack(vectors, axis=0)[order]
        for path_id, vectors in matrices.items()
    }
    return cases, arrays


def stratified_bootstrap_indices(
    strata: Sequence[Any], *, resamples: int, seed: int
) -> np.ndarray:
    """Return paired case-bootstrap indices with each stratum size preserved."""

    if resamples <= 0 or not strata:
        raise ValueError("bootstrap needs cases and a positive replicate count")
    labels = list(dict.fromkeys(strata))
    positions = [
        np.asarray([i for i, value in enumerate(strata) if value == label], dtype=np.int64)
        for label in labels
    ]
    if any(len(group) == 0 for group in positions):
        raise AssertionError("empty bootstrap stratum")
    rng = np.random.default_rng(seed)
    sampled = [
        group[rng.integers(0, len(group), size=(resamples, len(group)))]
        for group in positions
    ]
    return np.concatenate(sampled, axis=1)


def _ci95(values: np.ndarray) -> list[float]:
    if values.ndim != 1 or len(values) == 0 or not np.all(np.isfinite(values)):
        raise ValueError("confidence interval input must be finite and one-dimensional")
    low, high = np.quantile(values, [0.025, 0.975])
    return [float(low), float(high)]


def _window_case_means(matrix: np.ndarray, start: int, stop: int) -> np.ndarray:
    if matrix.ndim != 2 or matrix.shape[1] != HORIZON:
        raise ValueError("correctness matrix must have shape [cases, 64]")
    if not 0 <= start < stop <= HORIZON:
        raise ValueError("invalid continuation window")
    return matrix[:, start:stop].mean(axis=1)


def summarize_e5_window(
    arrays: Mapping[str, np.ndarray],
    *,
    start: int,
    stop: int,
    bootstrap_indices: np.ndarray,
) -> dict[str, Any]:
    """Summarize one continuation window with paired case-bootstrap intervals."""

    case_means = {
        path_id: _window_case_means(np.asarray(arrays[path_id]), start, stop)
        for path_id in E5_PATHS
    }
    point = {path_id: float(values.mean()) for path_id, values in case_means.items()}
    bootstrap = {
        path_id: values[bootstrap_indices].mean(axis=1)
        for path_id, values in case_means.items()
    }
    denominator_point = point[GOLD_PATH] - point[RAW_PATH]
    denominator_bootstrap = bootstrap[GOLD_PATH] - bootstrap[RAW_PATH]
    if denominator_point <= DENOMINATOR_FLOOR or np.any(
        denominator_bootstrap <= DENOMINATOR_FLOOR
    ):
        raise RuntimeError("normalized recovery denominator is non-positive")

    paths: dict[str, Any] = {}
    for path_id in E5_PATHS:
        accuracy_bootstrap = bootstrap[path_id]
        remaining_gap_bootstrap = bootstrap[GOLD_PATH] - accuracy_bootstrap
        gain_bootstrap = accuracy_bootstrap - bootstrap[RAW_PATH]
        recovery_bootstrap = gain_bootstrap / denominator_bootstrap
        paths[path_id] = {
            "accuracy": point[path_id],
            "accuracy_ci95": _ci95(accuracy_bootstrap),
            "gold_minus_path_gap_pp": 100.0 * (point[GOLD_PATH] - point[path_id]),
            "gold_minus_path_gap_pp_ci95": [
                100.0 * value for value in _ci95(remaining_gap_bootstrap)
            ],
            "path_minus_raw_gain_pp": 100.0 * (point[path_id] - point[RAW_PATH]),
            "path_minus_raw_gain_pp_ci95": [
                100.0 * value for value in _ci95(gain_bootstrap)
            ],
            "normalized_recovery": (
                point[path_id] - point[RAW_PATH]
            ) / denominator_point,
            "normalized_recovery_ci95": _ci95(recovery_bootstrap),
        }
    return {
        "continuation_steps_one_indexed_inclusive": [start + 1, stop],
        "tokens_per_case": stop - start,
        "gold_minus_raw_gap_pp": 100.0 * denominator_point,
        "gold_minus_raw_gap_pp_ci95": [
            100.0 * value for value in _ci95(denominator_bootstrap)
        ],
        "paths": paths,
    }


def _e5_window_recovery_bootstrap(
    arrays: Mapping[str, np.ndarray],
    path_id: str,
    start: int,
    stop: int,
    bootstrap_indices: np.ndarray,
) -> tuple[float, np.ndarray]:
    case_means = {
        key: _window_case_means(np.asarray(arrays[key]), start, stop)
        for key in (GOLD_PATH, RAW_PATH, path_id)
    }
    points = {key: float(value.mean()) for key, value in case_means.items()}
    point_denominator = points[GOLD_PATH] - points[RAW_PATH]
    point = (points[path_id] - points[RAW_PATH]) / point_denominator
    boots = {
        key: value[bootstrap_indices].mean(axis=1)
        for key, value in case_means.items()
    }
    denominator = boots[GOLD_PATH] - boots[RAW_PATH]
    if point_denominator <= DENOMINATOR_FLOOR or np.any(denominator <= DENOMINATOR_FLOOR):
        raise RuntimeError("normalized recovery denominator is non-positive")
    return point, (boots[path_id] - boots[RAW_PATH]) / denominator


def summarize_e4e_window(
    arrays: Mapping[str, np.ndarray],
    *,
    start: int,
    stop: int,
    bootstrap_indices: np.ndarray,
) -> dict[str, Any]:
    case_means = {
        key: _window_case_means(np.asarray(arrays[key]), start, stop)
        for key in ("pf", "tx_b1", "pf_tx_top1_agreement")
    }
    boots = {
        key: value[bootstrap_indices].mean(axis=1)
        for key, value in case_means.items()
    }
    gap_point = float(case_means["pf"].mean() - case_means["tx_b1"].mean())
    gap_boot = boots["pf"] - boots["tx_b1"]
    return {
        "continuation_steps_one_indexed_inclusive": [start + 1, stop],
        "tokens_per_case": stop - start,
        "pf_accuracy": float(case_means["pf"].mean()),
        "pf_accuracy_ci95": _ci95(boots["pf"]),
        "tx_b1_accuracy": float(case_means["tx_b1"].mean()),
        "tx_b1_accuracy_ci95": _ci95(boots["tx_b1"]),
        "pf_minus_tx_b1_gap_pp": 100.0 * gap_point,
        "pf_minus_tx_b1_gap_pp_ci95": [100.0 * value for value in _ci95(gap_boot)],
        "pf_tx_teacher_top1_agreement": float(
            case_means["pf_tx_top1_agreement"].mean()
        ),
        "pf_tx_teacher_top1_agreement_ci95": _ci95(
            boots["pf_tx_top1_agreement"]
        ),
        "interpretation": (
            "workload context only; E4e has no tail-patch intervention and cannot "
            "establish transfer of the E5 failure anatomy"
        ),
    }


def per_step_rows(
    e5_arrays: Mapping[str, np.ndarray], e4e_arrays: Mapping[str, np.ndarray]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for step in range(HORIZON):
        points = {path: float(e5_arrays[path][:, step].mean()) for path in E5_PATHS}
        denominator = points[GOLD_PATH] - points[RAW_PATH]
        for path_id in E5_PATHS:
            rows.append(
                {
                    "dataset": "e5_wikitext2_primary",
                    "step": step + 1,
                    "path": path_id,
                    "cases": E5_EXPECTED_CASES,
                    "accuracy": points[path_id],
                    "reference_accuracy": points[GOLD_PATH],
                    "raw_accuracy": points[RAW_PATH],
                    "reference_minus_path_gap_pp": 100.0
                    * (points[GOLD_PATH] - points[path_id]),
                    "path_minus_raw_gain_pp": 100.0
                    * (points[path_id] - points[RAW_PATH]),
                    "normalized_recovery": (
                        (points[path_id] - points[RAW_PATH]) / denominator
                        if denominator > DENOMINATOR_FLOOR
                        else ""
                    ),
                    "scope": "post-hoc descriptive; no per-step significance test",
                }
            )
        e4e_points = {
            key: float(e4e_arrays[key][:, step].mean())
            for key in ("pf", "tx_b1", "pf_tx_top1_agreement")
        }
        for path_id in ("pf", "tx_b1"):
            rows.append(
                {
                    "dataset": "e4e_code_diff_context_only",
                    "step": step + 1,
                    "path": path_id,
                    "cases": E4E_EXPECTED_CASES,
                    "accuracy": e4e_points[path_id],
                    "reference_accuracy": e4e_points["pf"],
                    "raw_accuracy": e4e_points["tx_b1"],
                    "reference_minus_path_gap_pp": 100.0
                    * (e4e_points["pf"] - e4e_points[path_id]),
                    "path_minus_raw_gain_pp": "",
                    "normalized_recovery": "",
                    "scope": "workload context only; no anatomy-transfer claim",
                }
            )
        rows.append(
            {
                "dataset": "e4e_code_diff_context_only",
                "step": step + 1,
                "path": "pf_tx_teacher_top1_agreement",
                "cases": E4E_EXPECTED_CASES,
                "accuracy": e4e_points["pf_tx_top1_agreement"],
                "reference_accuracy": "",
                "raw_accuracy": "",
                "reference_minus_path_gap_pp": "",
                "path_minus_raw_gain_pp": "",
                "normalized_recovery": "",
                "scope": "workload context only; no anatomy-transfer claim",
            }
        )
    return rows


def write_per_step_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fieldnames = (
        "dataset",
        "step",
        "path",
        "cases",
        "accuracy",
        "reference_accuracy",
        "raw_accuracy",
        "reference_minus_path_gap_pp",
        "path_minus_raw_gain_pp",
        "normalized_recovery",
        "scope",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def build_analysis(
    *,
    project_root: Path = PROJECT_ROOT,
    e5_root: Path = DEFAULT_E5_ROOT,
    e4e_root: Path = DEFAULT_E4E_ROOT,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    verify_frozen: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, np.ndarray], dict[str, np.ndarray]]:
    e5_root = resolve(e5_root, project_root)
    e4e_root = resolve(e4e_root, project_root)
    e5_cases, e5_arrays = load_e5_cases(
        e5_root, project_root=project_root, verify_frozen=verify_frozen
    )
    e4e_cases, e4e_arrays = load_e4e_cases(
        e4e_root, project_root=project_root, verify_frozen=verify_frozen
    )
    e5_indices = stratified_bootstrap_indices(
        [row["content_seed"] for row in e5_cases],
        resamples=bootstrap_resamples,
        seed=bootstrap_seed,
    )
    e4e_indices = stratified_bootstrap_indices(
        [row["repository"] for row in e4e_cases],
        resamples=bootstrap_resamples,
        seed=bootstrap_seed + 1,
    )

    block_summaries = {
        name: summarize_e5_window(
            e5_arrays,
            start=start,
            stop=stop,
            bootstrap_indices=e5_indices,
        )
        for name, start, stop in WINDOWS
    }
    nonoverlapping = {
        name: summarize_e5_window(
            e5_arrays,
            start=start,
            stop=stop,
            bootstrap_indices=e5_indices,
        )
        for name, start, stop in NONOVERLAPPING_WINDOWS
    }
    e4e_blocks = {
        name: summarize_e4e_window(
            e4e_arrays,
            start=start,
            stop=stop,
            bootstrap_indices=e4e_indices,
        )
        for name, start, stop in WINDOWS
    }

    horizon_changes: dict[str, Any] = {}
    for path_id in TAIL_PATHS:
        early4_point, early4_boot = _e5_window_recovery_bootstrap(
            e5_arrays, path_id, 0, 4, e5_indices
        )
        early16_point, early16_boot = _e5_window_recovery_bootstrap(
            e5_arrays, path_id, 0, 16, e5_indices
        )
        late_point, late_boot = _e5_window_recovery_bootstrap(
            e5_arrays, path_id, 16, 64, e5_indices
        )
        horizon_changes[path_id] = {
            "early_steps_1_4_recovery": early4_point,
            "early_steps_1_4_recovery_ci95": _ci95(early4_boot),
            "early_steps_1_16_recovery": early16_point,
            "early_steps_1_16_recovery_ci95": _ci95(early16_boot),
            "late_steps_17_64_recovery": late_point,
            "late_steps_17_64_recovery_ci95": _ci95(late_boot),
            "late_minus_early_1_4_recovery_pp": 100.0
            * (late_point - early4_point),
            "late_minus_early_1_4_recovery_pp_ci95": [
                100.0 * value for value in _ci95(late_boot - early4_boot)
            ],
            "late_minus_early_1_16_recovery_pp": 100.0
            * (late_point - early16_point),
            "late_minus_early_1_16_recovery_pp_ci95": [
                100.0 * value for value in _ci95(late_boot - early16_boot)
            ],
        }

    q05 = horizon_changes["token_tail_q05"]
    q15 = horizon_changes["token_tail_q15"]
    q30 = horizon_changes["token_tail_q30"]
    analysis: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "analysis_date": "2026-07-20",
        "scope": {
            "analysis_class": "post-hoc exploratory descriptive secondary analysis",
            "new_model_forwards": 0,
            "new_gpu_work": False,
            "causal_interaction_test": False,
            "deployable_repair_evaluation": False,
            "latency_or_recomputation_claim": False,
            "per_step_inference": (
                "none; all 64 stepwise values are descriptive curves and no "
                "uncorrected stepwise hypothesis tests are run"
            ),
            "e4e_context": (
                "PF/TX-B1 curves are workload context only; E4e contains no tail "
                "intervention, so E5 anatomy transfer is neither tested nor claimed"
            ),
        },
        "sources": {
            "e5": {
                "root": DEFAULT_E5_ROOT.as_posix(),
                "manifest_sha256": E5_MANIFEST_SHA256,
                "completion_sha256": E5_COMPLETION_SHA256,
                "case_set_sha256": E5_CASE_SET_SHA256,
                "aggregate_analysis_sha256": E5_AGGREGATE_ANALYSIS_SHA256,
                "protocol_sha256": E5_PROTOCOL_SHA256,
                "run_fingerprint": E5_RUN_FINGERPRINT,
                "case_count": len(e5_cases),
                "paths": list(E5_PATHS),
            },
            "e4e_context_only": {
                "root": DEFAULT_E4E_ROOT.as_posix(),
                "manifest_sha256": E4E_MANIFEST_SHA256,
                "completion_sha256": E4E_COMPLETION_SHA256,
                "case_set_sha256": E4E_CASE_SET_SHA256,
                "aggregate_analysis_sha256": E4E_AGGREGATE_ANALYSIS_SHA256,
                "protocol_sha256": E4E_PROTOCOL_SHA256,
                "run_fingerprint": E4E_RUN_FINGERPRINT,
                "case_count": len(e4e_cases),
            },
        },
        "statistics_contract": {
            "independent_unit": "complete case",
            "pairing": "all paths and all continuation steps remain in one case cluster",
            "e5_strata": {str(seed): E5_CASES_PER_SEED for seed in E5_CONTENT_SEEDS},
            "e4e_context_strata": {
                repository: E4E_CASES_PER_REPOSITORY
                for repository in E4E_REPOSITORIES
            },
            "bootstrap_resamples": bootstrap_resamples,
            "bootstrap_seed_e5": bootstrap_seed,
            "bootstrap_seed_e4e_context": bootstrap_seed + 1,
            "interval": "paired stratified case-bootstrap percentile 95% CI",
            "normalized_recovery": "(A_path - A_raw) / (A_gold - A_raw), unclipped",
            "normalized_recovery_denominator_floor": DENOMINATOR_FLOOR,
            "multiple_testing": (
                "none performed; per-step curves are descriptive, and block CIs are "
                "not simultaneous inferential claims"
            ),
        },
        "block_summaries": block_summaries,
        "nonoverlapping_horizon_blocks": nonoverlapping,
        "horizon_change_summaries": horizon_changes,
        "e4e_workload_context_blocks": e4e_blocks,
        "answer": {
            "question": (
                "Is tail-patch recovery mainly concentrated early in the E5 "
                "teacher-forced continuation, and does it decay with horizon?"
            ),
            "descriptive_answer": (
                "Yes for this frozen SmolLM2/WikiText-2 cell: recovery is largest "
                "near the boundary and is lower over steps 17-64, especially at the "
                "5.1% oracle tail budget. This pattern is post-hoc and does not "
                "separate workload recency from propagation dynamics."
            ),
            "tail_q05_early_1_4_recovery_pct": 100.0
            * q05["early_steps_1_4_recovery"],
            "tail_q05_late_17_64_recovery_pct": 100.0
            * q05["late_steps_17_64_recovery"],
            "tail_q05_late_minus_early_recovery_pp": q05[
                "late_minus_early_1_4_recovery_pp"
            ],
            "tail_q15_early_1_4_recovery_pct": 100.0
            * q15["early_steps_1_4_recovery"],
            "tail_q15_late_17_64_recovery_pct": 100.0
            * q15["late_steps_17_64_recovery"],
            "tail_q15_late_minus_early_recovery_pp": q15[
                "late_minus_early_1_4_recovery_pp"
            ],
            "tail_q30_early_1_4_recovery_pct": 100.0
            * q30["early_steps_1_4_recovery"],
            "tail_q30_late_17_64_recovery_pct": 100.0
            * q30["late_steps_17_64_recovery"],
            "tail_q30_late_minus_early_recovery_pp": q30[
                "late_minus_early_1_4_recovery_pp"
            ],
            "limits": [
                "post-hoc exploratory result, not a preregistered E5 endpoint",
                "does not test a tail-by-workload causal interaction",
                "does not show that any oracle patch is an executable repair",
                "does not translate overwritten-state fractions into FLOPs, traffic, or latency",
                "E4e PF/TX context does not establish anatomy transfer to code editing",
            ],
        },
        "machine_readable_curve": "per_step.csv",
        "figure": {"png": "figure.png", "pdf": "figure.pdf"},
    }
    return analysis, per_step_rows(e5_arrays, e4e_arrays), e5_arrays, e4e_arrays


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.2,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.8,
            "axes.facecolor": WHITE,
            "figure.facecolor": WHITE,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def build_figure(
    analysis: Mapping[str, Any],
    e5_arrays: Mapping[str, np.ndarray],
    e4e_arrays: Mapping[str, np.ndarray],
    *,
    png_path: Path,
    pdf_path: Path,
) -> None:
    """Render a deterministic three-panel descriptive horizon figure."""

    configure_matplotlib()
    figure = plt.figure(figsize=(7.2, 5.25), constrained_layout=False)
    grid = figure.add_gridspec(
        2,
        2,
        height_ratios=(1.1, 1.0),
        width_ratios=(1.18, 0.82),
        left=0.09,
        right=0.98,
        bottom=0.10,
        top=0.87,
        hspace=0.47,
        wspace=0.38,
    )
    accuracy_axis = figure.add_subplot(grid[0, :])
    recovery_axis = figure.add_subplot(grid[1, 0])
    context_axis = figure.add_subplot(grid[1, 1])
    steps = np.arange(1, HORIZON + 1)
    styles = {
        GOLD_PATH: ("PF-split gold", INK, "-", 1.5),
        RAW_PATH: ("Raw TX-B1", ORANGE, "--", 1.4),
        "token_tail_q05": ("Tail 5.1%", BLUE, "-", 1.35),
        "token_tail_q15": ("Tail 15.1%", PURPLE, "-.", 1.25),
        "token_tail_q30": ("Tail 30.1%", BLUE_LIGHT, ":", 1.5),
    }
    for path_id, (label, color, line_style, width) in styles.items():
        accuracy_axis.plot(
            steps,
            100.0 * e5_arrays[path_id].mean(axis=0),
            label=label,
            color=color,
            linestyle=line_style,
            linewidth=width,
        )
    accuracy_axis.axvline(16.5, color=GRAY_LIGHT, linewidth=0.8, linestyle=":")
    accuracy_axis.text(16.0, 51.5, "late window begins", ha="right", color=GRAY)
    accuracy_axis.set_title("A  E5 teacher-forced top-1 accuracy by continuation step", loc="left")
    accuracy_axis.set_xlabel("Continuation step")
    accuracy_axis.set_ylabel("Corpus top-1 accuracy (%)")
    accuracy_axis.set_xlim(1, HORIZON)
    accuracy_axis.set_ylim(48, 101.5)
    accuracy_axis.set_xticks([1, 8, 16, 32, 48, 64])
    accuracy_axis.grid(axis="y", color=GRID, linewidth=0.65)
    accuracy_axis.legend(ncol=5, loc="lower right", frameon=False, fontsize=7.1)

    block_names = [name for name, _, _ in NONOVERLAPPING_WINDOWS]
    block_labels = ["1–8", "9–16", "17–32", "33–48", "49–64"]
    x = np.arange(len(block_names))
    for path_id, label, color, marker in (
        ("token_tail_q05", "Tail 5.1%", BLUE, "o"),
        ("token_tail_q15", "Tail 15.1%", PURPLE, "s"),
        ("token_tail_q30", "Tail 30.1%", BLUE_LIGHT, "D"),
    ):
        summaries = [analysis["nonoverlapping_horizon_blocks"][name] for name in block_names]
        values = np.asarray(
            [summary["paths"][path_id]["normalized_recovery"] for summary in summaries]
        )
        intervals = [
            summary["paths"][path_id]["normalized_recovery_ci95"]
            for summary in summaries
        ]
        lower = values - np.asarray([interval[0] for interval in intervals])
        upper = np.asarray([interval[1] for interval in intervals]) - values
        recovery_axis.errorbar(
            x,
            100.0 * values,
            yerr=100.0 * np.vstack((lower, upper)),
            label=label,
            color=color,
            marker=marker,
            markersize=4.0,
            linewidth=1.2,
            capsize=2.0,
        )
    recovery_axis.set_title("B  E5 normalized recovery by non-overlapping horizon", loc="left")
    recovery_axis.set_xlabel("Continuation steps")
    recovery_axis.set_ylabel("Oracle recovery (%)")
    recovery_axis.set_xticks(x, block_labels)
    recovery_axis.set_ylim(35, 104)
    recovery_axis.grid(axis="y", color=GRID, linewidth=0.65)
    recovery_axis.legend(frameon=False, fontsize=7.2, loc="lower left")

    context_axis.plot(
        steps,
        100.0 * e4e_arrays["pf"].mean(axis=0),
        color=INK,
        linewidth=1.35,
        label="PF accuracy",
    )
    context_axis.plot(
        steps,
        100.0 * e4e_arrays["tx_b1"].mean(axis=0),
        color=ORANGE,
        linewidth=1.25,
        linestyle="--",
        label="TX-B1 accuracy",
    )
    context_axis.plot(
        steps,
        100.0 * e4e_arrays["pf_tx_top1_agreement"].mean(axis=0),
        color=GRAY,
        linewidth=1.1,
        linestyle=":",
        label="PF–TX agreement",
    )
    context_axis.set_title("C  E4e code-diff context only", loc="left")
    context_axis.set_xlabel("Continuation step")
    context_axis.set_ylabel("Rate (%)")
    context_axis.set_xlim(1, HORIZON)
    context_axis.set_ylim(0, 103)
    context_axis.set_xticks([1, 16, 32, 48, 64])
    context_axis.grid(axis="y", color=GRID, linewidth=0.65)
    context_axis.legend(frameon=False, fontsize=6.9, loc="lower right")

    figure.suptitle(
        "Tail-state recovery is strongest near the replay boundary",
        x=0.09,
        y=0.975,
        ha="left",
        fontsize=11.2,
        fontweight="bold",
    )
    figure.text(
        0.09,
        0.935,
        (
            "Post-hoc descriptive analysis; 95% intervals in B use 10,000 paired, "
            "seed-stratified case bootstraps. E4e is context only."
        ),
        ha="left",
        va="top",
        fontsize=7.5,
        color=GRAY,
    )
    png_metadata = {"Software": "scripts/analyze_e5_horizon_secondary.py"}
    pdf_metadata = {
        "Title": "Post-hoc E5 Horizon Analysis",
        "Author": "Zhiheng Zhang, Zhaofeng Wei, Mujie Xu, Zhixin Zhang, Kunjun Wu",
        "Subject": "Exploratory horizon profile of frozen E5 oracle tail patches",
        "Keywords": "KV relocation, negative result, post-hoc analysis",
        "Creator": "scripts/analyze_e5_horizon_secondary.py",
        "CreationDate": PDF_TIMESTAMP,
        "ModDate": PDF_TIMESTAMP,
    }
    figure.savefig(
        png_path,
        format="png",
        dpi=180,
        metadata=png_metadata,
        facecolor=WHITE,
    )
    figure.savefig(
        pdf_path,
        format="pdf",
        dpi=180,
        metadata=pdf_metadata,
        facecolor=WHITE,
    )
    plt.close(figure)


def build_readme(analysis: Mapping[str, Any]) -> str:
    answer = analysis["answer"]
    changes = analysis["horizon_change_summaries"]
    q05 = changes["token_tail_q05"]
    q15 = changes["token_tail_q15"]
    q30 = changes["token_tail_q30"]
    return f"""# E5 horizon secondary analysis

## Scope

This is a CPU-only, post-hoc, exploratory descriptive analysis of already-frozen
case artifacts. It executed **zero new model forwards** and did not modify E5 or
E4e raw evidence or their frozen aggregate analyses. The 64 per-step values are
curves, not 64 uncorrected significance tests.

Oracle tail-state patches are causal probes. They are not executable repairs,
recomputation plans, state-traffic measurements, or latency results. The E4e
code-diff panel is workload context only: E4e has no tail intervention, so this
artifact does not claim that the WikiText-2 anatomy transfers to code editing.

## Descriptive result

{answer['descriptive_answer']}

For the 5.1% oracle tail patch, normalized recovery is
`{100.0 * q05['early_steps_1_4_recovery']:.2f}%` over steps 1–4 and
`{100.0 * q05['late_steps_17_64_recovery']:.2f}%` over steps 17–64, a descriptive
change of `{q05['late_minus_early_1_4_recovery_pp']:.2f}` percentage points
(paired stratified-bootstrap 95% CI
`[{q05['late_minus_early_1_4_recovery_pp_ci95'][0]:.2f},
{q05['late_minus_early_1_4_recovery_pp_ci95'][1]:.2f}]`). The analogous
early-to-late changes are `{q15['late_minus_early_1_4_recovery_pp']:.2f}` points
at 15.1% and `{q30['late_minus_early_1_4_recovery_pp']:.2f}` points at 30.1%.

This supports an early-boundary concentration **within the frozen SmolLM2 /
WikiText-2 E5 cell**. It does not distinguish a natural-text recency confound
from error-propagation dynamics; a tail-by-workload intervention would be needed
for that causal interaction claim.

## Metrics

- Accuracy is mean corpus-token top-1 correctness across complete cases and the
  stated continuation window.
- Remaining gap is `A_gold - A_path`.
- Oracle recovery is `(A_path - A_raw) / (A_gold - A_raw)` and is not clipped.
- Block intervals use 10,000 paired, seed-stratified case-bootstrap replicates
  with fixed seed `{analysis['statistics_contract']['bootstrap_seed_e5']}`.
- The independent unit is one case; all paths and all 64 steps remain paired.

## Files

- `analysis.json`: machine-readable block summaries, paired intervals, scope,
  source bindings, and early/late changes.
- `per_step.csv`: deterministic per-step E5 accuracy/recovery and E4e context
  curves; no per-step p-values.
- `figure.png` and `figure.pdf`: three-panel static rendering.
- `manifest.json`: source and output SHA-256 bindings.

## Reproduce

From the repository root:

```bash
python3 scripts/analyze_e5_horizon_secondary.py
pytest -q tests/test_e5_horizon_secondary.py
```
"""


def run(
    *,
    project_root: Path = PROJECT_ROOT,
    e5_root: Path = DEFAULT_E5_ROOT,
    e4e_root: Path = DEFAULT_E4E_ROOT,
    output: Path = DEFAULT_OUTPUT,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    verify_frozen: bool = True,
) -> dict[str, Any]:
    output = resolve(output, project_root)
    output.mkdir(parents=True, exist_ok=True)
    analysis, rows, e5_arrays, e4e_arrays = build_analysis(
        project_root=project_root,
        e5_root=e5_root,
        e4e_root=e4e_root,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=bootstrap_seed,
        verify_frozen=verify_frozen,
    )
    analysis_path = output / "analysis.json"
    csv_path = output / "per_step.csv"
    png_path = output / "figure.png"
    pdf_path = output / "figure.pdf"
    readme_path = output / "README.md"
    _write_json(analysis_path, analysis)
    write_per_step_csv(csv_path, rows)
    build_figure(
        analysis,
        e5_arrays,
        e4e_arrays,
        png_path=png_path,
        pdf_path=pdf_path,
    )
    readme_path.write_text(build_readme(analysis), encoding="utf-8")

    artifacts = (analysis_path, csv_path, png_path, pdf_path, readme_path)
    script_path = Path(__file__).resolve()
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "status": "complete",
        "scope": "post-hoc exploratory CPU-only secondary analysis; zero new model forwards",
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
        "manifest_self_hash": "intentionally omitted to avoid a circular digest",
    }
    _write_json(output / "manifest.json", manifest)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e5-root", type=Path, default=DEFAULT_E5_ROOT)
    parser.add_argument("--e4e-root", type=Path, default=DEFAULT_E4E_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = run(e5_root=args.e5_root, e4e_root=args.e4e_root, output=args.output)
    print(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
