#!/usr/bin/env python3
"""Build the frozen E5 paper figures from the validated aggregate analysis.

Chart contract
--------------
Question: which token regions, layer blocks, and K/V components causally
concentrate the raw KV-relocation failure, and does teacher-forced recovery
translate to closed-loop continuation?

Takeaway: recovery is strongly suffix-, middle-layer-, and value-state
concentrated, but high teacher-forced recovery is not automatically closed-loop
exact match.  All points are oracle gold-state interventions, not executable
repair methods or latency measurements.

Surface: static, full-width research-paper figures (PNG for inspection, PDF for
LaTeX).  Blue marks the preregistered focal conditions, orange marks the
top-error comparator, and neutral tones retain the remaining controls.  Marker
shape and line style duplicate color distinctions.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ANALYSIS = Path("results/e5/causal_patching_v1/analysis.json")
DEFAULT_OUTPUT = Path("results/e5/causal_patching_v1/figures")
EXPECTED_ANALYSIS_SHA256 = (
    "5dd9e5111cd17dbd305021f49e4b7d199f40ffa4b93ce96d1a1b3a3a8eac0583"
)

INK = "#202428"
BLUE = "#2F6B9A"
BLUE_LIGHT = "#9BBBD1"
ORANGE = "#D57A24"
GRAY = "#737C85"
GRAY_LIGHT = "#B8BEC4"
GRID = "#E4E7EA"
WHITE = "#FFFFFF"
PDF_TIMESTAMP = dt.datetime(2026, 7, 19, 23, 22, 12, tzinfo=dt.timezone.utc)
PDF_METADATA = {
    "Title": "E5 Failure Anatomy of Raw KV Relocation",
    "Author": "Zhiheng Zhang, Zhaofeng Wei, Mujie Xu, Zhixin Zhang, Kunjun Wu",
    "Subject": "Frozen oracle causal intervention audit",
    "Keywords": "KV cache, causal intervention, negative result",
    "Creator": "scripts/build_e5_figures.py",
    "CreationDate": PDF_TIMESTAMP,
    "ModDate": PDF_TIMESTAMP,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_analysis(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    if sha256_file(path) != EXPECTED_ANALYSIS_SHA256:
        raise RuntimeError("E5 aggregate analysis differs from the frozen evidence")
    analysis = json.loads(path.read_text(encoding="utf-8"))
    if analysis.get("status") != "complete":
        raise RuntimeError("E5 analysis is not complete")
    if not analysis.get("correctness_gates", {}).get("all_gates_passed"):
        raise RuntimeError("E5 correctness gates did not all pass")
    rows = analysis.get("path_statistics", [])
    by_path = {str(row["path_id"]): row for row in rows}
    if len(rows) != 27 or len(by_path) != 27:
        raise RuntimeError("E5 analysis must contain exactly 27 unique paths")
    return analysis, by_path


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.2,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.5,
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


def recovery(row: dict[str, Any]) -> float:
    return 100.0 * float(row["normalized_recovery_R"]["point_estimate"])


def simultaneous_interval(row: dict[str, Any]) -> tuple[float, float]:
    interval = row["simultaneous_normalized_recovery_ci95"]
    return 100.0 * float(interval["low"]), 100.0 * float(interval["high"])


def plot_failure_map(by_path: dict[str, dict[str, Any]], output: Path) -> None:
    figure = plt.figure(figsize=(7.15, 6.25), constrained_layout=False)
    grid = figure.add_gridspec(
        2,
        2,
        height_ratios=(1.2, 1.0),
        width_ratios=(1.28, 0.92),
        hspace=0.46,
        wspace=0.48,
        left=0.09,
        right=0.97,
        top=0.84,
        bottom=0.09,
    )
    token_axis = figure.add_subplot(grid[0, :])
    layer_axis = figure.add_subplot(grid[1, 0])
    component_axis = figure.add_subplot(grid[1, 1])

    figure.suptitle(
        "Oracle causal recovery of raw KV-relocation error",
        x=0.09,
        y=0.988,
        ha="left",
        fontsize=11.5,
        fontweight="bold",
    )
    figure.text(
        0.09,
        0.947,
        "90 WikiText-2 cases, SmolLM2-1.7B; intervals are 95% max-T simultaneous CIs",
        ha="left",
        va="top",
        fontsize=8.0,
        color=GRAY,
    )

    token_styles = {
        "front": ("Front", GRAY, "^", "-."),
        "center": ("Center", GRAY_LIGHT, "x", "--"),
        "tail": ("Tail", BLUE, "o", "-"),
        "random": ("Random", INK, "s", ":"),
        "top_state_error_oracle": ("Top state error", ORANGE, "D", "--"),
    }
    budgets = (("q05", 5.088), ("q15", 15.068), ("q30", 30.137))
    for strategy, (label, color, marker, line_style) in token_styles.items():
        paths = [f"token_{strategy}_{suffix}" for suffix, _ in budgets]
        x_values = np.asarray([actual for _, actual in budgets], dtype=np.float64)
        y_values = np.asarray([recovery(by_path[path]) for path in paths])
        intervals = [simultaneous_interval(by_path[path]) for path in paths]
        lower = y_values - np.asarray([low for low, _ in intervals])
        upper = np.asarray([high for _, high in intervals]) - y_values
        token_axis.errorbar(
            x_values,
            y_values,
            yerr=np.vstack((lower, upper)),
            label=label,
            color=color,
            marker=marker,
            markersize=5.0,
            markerfacecolor=WHITE if strategy in {"front", "random"} else color,
            markeredgewidth=1.0,
            linewidth=1.45 if strategy in {"tail", "top_state_error_oracle"} else 1.0,
            linestyle=line_style,
            capsize=2.3,
            zorder=4 if strategy == "tail" else 3,
        )
    token_axis.axhline(100.0, color=INK, linewidth=0.8, linestyle=(0, (4, 3)))
    token_axis.axhline(50.0, color=GRAY_LIGHT, linewidth=0.8, linestyle=(0, (2, 3)))
    token_axis.set_title("a  Token-mask interventions", loc="left", fontweight="bold")
    token_axis.set_xlabel("Restored copied-span state cells (%)")
    token_axis.set_ylabel("Raw-to-gold accuracy-gap recovery (%)")
    token_axis.set_xlim(2.0, 33.0)
    token_axis.set_ylim(0.0, 120.0)
    token_axis.set_xticks([5.088, 15.068, 30.137], ["5.1", "15.1", "30.1"])
    token_axis.set_yticks([0, 25, 50, 75, 100])
    token_axis.grid(axis="y", color=GRID, linewidth=0.7)
    token_axis.spines[["top", "right"]].set_visible(False)
    token_axis.legend(
        loc="upper left",
        ncol=5,
        frameon=False,
        borderaxespad=0.0,
        columnspacing=1.15,
        handlelength=2.0,
    )

    layer_paths = [f"layers_{start:02d}_{start + 3:02d}" for start in range(0, 24, 4)]
    layer_labels = [
        path.removeprefix("layers_").replace("_", "–") for path in layer_paths
    ]
    y_positions = np.arange(len(layer_paths))
    points = np.asarray([recovery(by_path[path]) for path in layer_paths])
    bounds = [simultaneous_interval(by_path[path]) for path in layer_paths]
    xerr = np.vstack(
        (
            points - np.asarray([low for low, _ in bounds]),
            np.asarray([high for _, high in bounds]) - points,
        )
    )
    layer_colors = [GRAY, GRAY, BLUE, ORANGE, GRAY, GRAY_LIGHT]
    for position, point, error, color in zip(
        y_positions, points, xerr.T, layer_colors, strict=True
    ):
        layer_axis.errorbar(
            point,
            position,
            xerr=np.asarray(error).reshape(2, 1),
            color=color,
            marker="o",
            markerfacecolor=color,
            markersize=5.0,
            linewidth=1.2,
            capsize=2.4,
        )
    layer_axis.axvline(50.0, color=GRAY_LIGHT, linewidth=0.8, linestyle=(0, (2, 3)))
    layer_axis.set_title(
        "b  Four-layer blocks (16.7% each)", loc="left", fontweight="bold"
    )
    layer_axis.set_xlabel("Accuracy-gap recovery (%)")
    layer_axis.set_ylabel("Restored layers")
    layer_axis.set_yticks(y_positions, layer_labels)
    layer_axis.invert_yaxis()
    layer_axis.set_xlim(-5.0, 92.0)
    layer_axis.set_xticks([0, 25, 50, 75])
    layer_axis.grid(axis="x", color=GRID, linewidth=0.7)
    layer_axis.spines[["top", "right"]].set_visible(False)

    component_paths = ["gold_K_raw_V", "raw_K_gold_V"]
    component_labels = ["Gold K / raw V", "Raw K / gold V"]
    component_points = np.asarray([recovery(by_path[path]) for path in component_paths])
    component_bounds = [
        simultaneous_interval(by_path[path]) for path in component_paths
    ]
    component_error = np.vstack(
        (
            component_points - np.asarray([low for low, _ in component_bounds]),
            np.asarray([high for _, high in component_bounds]) - component_points,
        )
    )
    component_positions = np.arange(2)
    for position, point, error, color, marker in zip(
        component_positions,
        component_points,
        component_error.T,
        (GRAY, BLUE),
        ("s", "D"),
        strict=True,
    ):
        component_axis.errorbar(
            point,
            position,
            xerr=np.asarray(error).reshape(2, 1),
            color=color,
            marker=marker,
            markerfacecolor=WHITE if position == 0 else color,
            markersize=6.0,
            linewidth=1.4,
            capsize=2.5,
        )
        component_axis.text(
            min(point + 2.5, 102.0),
            position,
            f"{point:.1f}%",
            va="center",
            ha="left",
            fontsize=8,
            color=INK,
        )
    component_axis.axvline(100.0, color=INK, linewidth=0.8, linestyle=(0, (4, 3)))
    component_axis.set_title(
        "c  K/V components (50% each)", loc="left", fontweight="bold"
    )
    component_axis.set_xlabel("Accuracy-gap recovery (%)")
    component_axis.set_yticks(component_positions, component_labels)
    component_axis.invert_yaxis()
    component_axis.set_xlim(0.0, 108.0)
    component_axis.set_xticks([0, 25, 50, 75, 100])
    component_axis.grid(axis="x", color=GRID, linewidth=0.7)
    component_axis.spines[["top", "right"]].set_visible(False)

    output.mkdir(parents=True, exist_ok=True)
    figure.savefig(output / "e5_failure_map.png", dpi=240, bbox_inches="tight")
    figure.savefig(
        output / "e5_failure_map.pdf", bbox_inches="tight", metadata=PDF_METADATA
    )
    plt.close(figure)


def plot_teacher_vs_greedy(by_path: dict[str, dict[str, Any]], output: Path) -> None:
    figure, axis = plt.subplots(figsize=(3.45, 3.25))
    partial_paths = [
        path
        for path in by_path
        if path
        not in {
            "pf_chunk_e4",
            "pf_split_gold",
            "tx_raw",
        }
    ]
    axis_styles = {
        "boundary_control": ("Boundary control", "x", GRAY),
        "token": ("Token masks", "o", GRAY),
        "layer": ("Layer blocks", "s", ORANGE),
        "component": ("K/V components", "D", BLUE),
    }
    seen: set[str] = set()
    annotations = {
        "token_tail_q05": "Tail 5%",
        "token_tail_q15": "Tail 15%",
        "token_tail_q30": "Tail 30%",
        "layers_08_11": "Layers 8–11",
        "raw_K_gold_V": "Gold V",
    }
    for path in partial_paths:
        row = by_path[path]
        axis_name = str(row["axis"])
        label, marker, base_color = axis_styles[axis_name]
        color = base_color
        if path.startswith("token_tail_"):
            color = BLUE
        elif path.startswith("token_top_state_error_oracle_"):
            color = ORANGE
        x_value = recovery(row)
        greedy = 100.0 * float(row["greedy_64_vs_pf_split"]["exact_match_rate"])
        scatter_options: dict[str, Any] = {
            "s": 28,
            "marker": marker,
            "linewidths": 1.0,
            "label": label if label not in seen else None,
            "zorder": 4 if path in annotations else 3,
        }
        if marker == "x":
            scatter_options["color"] = color
        else:
            scatter_options["facecolors"] = (
                WHITE if axis_name == "token" and color == GRAY else color
            )
            scatter_options["edgecolors"] = color
        axis.scatter(x_value, greedy, **scatter_options)
        seen.add(label)
        if path in annotations:
            offsets = {
                "token_tail_q05": (3, 4),
                "token_tail_q15": (-36, 5),
                "token_tail_q30": (-39, -13),
                "layers_08_11": (-48, 5),
                "raw_K_gold_V": (-40, 5),
            }
            axis.annotate(
                annotations[path],
                (x_value, greedy),
                xytext=offsets[path],
                textcoords="offset points",
                fontsize=7.2,
                arrowprops={"arrowstyle": "-", "color": GRAY_LIGHT, "linewidth": 0.7},
            )
    axis.plot(
        [0, 100], [0, 100], color=GRAY_LIGHT, linewidth=0.8, linestyle=(0, (3, 3))
    )
    figure.suptitle(
        "Teacher-forced recovery vs. greedy exact match",
        x=0.19,
        y=0.985,
        ha="left",
        fontsize=9.4,
        fontweight="bold",
    )
    figure.text(
        0.19,
        0.905,
        "24 oracle interventions; greedy denominator = 30 cases",
        fontsize=7.2,
        color=GRAY,
        ha="left",
        va="bottom",
    )
    axis.set_xlabel("Teacher-forced accuracy-gap recovery (%)")
    axis.set_ylabel("Greedy-64 exact match (%)")
    axis.set_xlim(-3, 104)
    axis.set_ylim(-3, 104)
    axis.set_xticks([0, 25, 50, 75, 100])
    axis.set_yticks([0, 25, 50, 75, 100])
    axis.grid(color=GRID, linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="upper left", frameon=False, fontsize=7, handletextpad=0.4)
    figure.subplots_adjust(left=0.19, right=0.97, top=0.79, bottom=0.18)
    output.mkdir(parents=True, exist_ok=True)
    figure.savefig(output / "e5_teacher_vs_greedy.png", dpi=240, bbox_inches="tight")
    figure.savefig(
        output / "e5_teacher_vs_greedy.pdf", bbox_inches="tight", metadata=PDF_METADATA
    )
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", type=Path, default=DEFAULT_ANALYSIS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    analysis_path = resolve(args.analysis)
    output = resolve(args.output)
    analysis, by_path = load_analysis(analysis_path)
    configure_matplotlib()
    plot_failure_map(by_path, output)
    plot_teacher_vs_greedy(by_path, output)
    manifest = {
        "schema_version": "e5-figure-manifest-v1",
        "analysis_sha256": EXPECTED_ANALYSIS_SHA256,
        "protocol_sha256": analysis["source_evidence"]["protocol_sha256"],
        "figures": {
            name: sha256_file(output / name)
            for name in (
                "e5_failure_map.png",
                "e5_failure_map.pdf",
                "e5_teacher_vs_greedy.png",
                "e5_teacher_vs_greedy.pdf",
            )
        },
        "oracle_interventions_not_deployable_repairs": True,
        "contains_performance_claim": False,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
