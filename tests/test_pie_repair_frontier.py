from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]


def load_module(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_frozen_frontier_grid_and_budget_rounding() -> None:
    runner = load_module("a12_runner", "experiments/pie_repair_frontier/run.py")
    assert runner.FRONTIER_PATHS == (
        "pf",
        "suffix10",
        "suffix30",
        "suffix50",
        "suffix70",
        "suffix90",
    )
    tokens = torch.zeros((1, 110), dtype=torch.long)
    assert runner.suffix_token_count(tokens, 10, 0.10) == 10
    assert runner.suffix_token_count(tokens, 10, 0.30) == 30
    assert runner.suffix_token_count(tokens, 10, 0.90) == 90
    short = torch.zeros((1, 14), dtype=torch.long)
    assert runner.suffix_token_count(short, 10, 0.30) == 2


def test_closed_loop_continuous_payload() -> None:
    runner = load_module("a12_runner_closed", "experiments/pie_repair_frontier/run.py")
    reference = list(range(64))
    candidate = reference.copy()
    candidate[4] = 999
    payload = runner.closed_loop_summary(reference, candidate)
    assert payload["token_agreement"] == 63 / 64
    assert payload["first_mismatch"] == 5
    assert payload["em"] == {"1": True, "4": True, "16": False, "64": False}


def test_manifest_balanced_orders_cover_each_path_once() -> None:
    prepare = load_module(
        "a12_prepare", "experiments/pie_repair_frontier/prepare_manifest.py"
    )
    paths = ("pf", "suffix10", "suffix30", "suffix50", "suffix70", "suffix90")
    orders = prepare.timing_orders(4, paths)
    assert len(orders) == 3
    assert all(sorted(order) == sorted(paths) for order in orders)
    assert len({tuple(order) for order in orders}) == 3


def test_analysis_grid_matches_protocol() -> None:
    analysis = load_module(
        "a12_analysis", "experiments/pie_repair_frontier/analyze.py"
    )
    assert analysis.FRONTIER_PATHS == (
        "pf",
        "suffix10",
        "suffix30",
        "suffix50",
        "suffix70",
        "suffix90",
    )
    assert analysis.HORIZONS == (1, 4, 16, 64)
