#!/usr/bin/env python3
"""Apply the E10 v1.1.2 Boolean-agreement analysis amendment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import e10_qwen_layer_sweep as e10
import e10_qwen_layer_sweep_analyze as frozen
import e10_qwen_layer_sweep_analyze_v1_1_1 as prior
import e5b_qwen_analyze as parent_analysis


AMENDMENT_SCHEMA_VERSION = "e10-analysis-amendment-v1.1.2"
PRIOR_WRAPPER_SHA256 = (
    "66ed3f5ceaee3b217042358f455e91b1b7fd660eb934cea5f15188e5b8d37067"
)
AMENDMENT_PATH = Path(__file__).with_name("E10_ANALYSIS_AMENDMENT_V1_1_2.md")
ORIGINAL_FINITE_FLOAT = frozen._finite_float  # pylint: disable=protected-access


def finite_float_with_boolean_agreement(value: Any, *, name: str) -> float:
    """Interpret serialized agreement indicators while preserving strictness."""

    if name == "agreement" and isinstance(value, bool):
        return float(value)
    return ORIGINAL_FINITE_FLOAT(value, name=name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--qwen1p5b-raw-root",
        type=Path,
        default=frozen.RAW_ROOTS["qwen2p5_1p5b_base"],
    )
    parser.add_argument(
        "--qwen7b-raw-root",
        type=Path,
        default=frozen.RAW_ROOTS["qwen2p5_7b_instruct"],
    )
    parser.add_argument(
        "--qwen1p5b-output",
        type=Path,
        default=Path("results/e10/qwen1p5b_layer_sweep_v1_1_2"),
    )
    parser.add_argument(
        "--qwen7b-output",
        type=Path,
        default=Path("results/e10/qwen7b_layer_sweep_v1_1_2"),
    )
    parser.add_argument(
        "--combined-output",
        type=Path,
        default=Path("results/e10/qwen_layer_sweep_v1_1_2"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if parent_analysis.sha256_file(Path(prior.__file__)) != PRIOR_WRAPPER_SHA256:
        raise RuntimeError("the v1.1.1 E10 analysis wrapper changed")
    frozen.load_run = prior.load_run_order_independent
    frozen._finite_float = finite_float_with_boolean_agreement  # pylint: disable=protected-access
    combined = frozen.analyze_pair(
        {
            "qwen2p5_1p5b_base": args.qwen1p5b_raw_root,
            "qwen2p5_7b_instruct": args.qwen7b_raw_root,
        },
        {
            "qwen2p5_1p5b_base": args.qwen1p5b_output,
            "qwen2p5_7b_instruct": args.qwen7b_output,
        },
        args.combined_output,
    )
    receipt = {
        "schema_version": AMENDMENT_SCHEMA_VERSION,
        "frozen_analyzer_sha256": prior.FROZEN_ANALYZER_SHA256,
        "v1_1_1_wrapper_sha256": PRIOR_WRAPPER_SHA256,
        "v1_1_2_wrapper_sha256": parent_analysis.sha256_file(Path(__file__)),
        "amendment_sha256": parent_analysis.sha256_file(AMENDMENT_PATH),
        "protocol_sha256": e10.PROTOCOL_SHA256,
        "scientific_analysis_changed": False,
        "boolean_agreement_coercion_only": True,
    }
    parent_analysis.atomic_write_json(
        frozen._resolve(args.combined_output)  # pylint: disable=protected-access
        / "analysis_amendment_receipt.json",
        receipt,
    )
    print(json.dumps(combined["interpretation_labels"], sort_keys=True))


if __name__ == "__main__":
    main()
