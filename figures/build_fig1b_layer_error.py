#!/usr/bin/env python3
"""Render the measured layerwise K/V state-error panel.

The renderer consumes ``fig1_layer_error.csv``, the exact 104 plotted points
for the two reported checkpoints.  It validates the frozen grid and writes
SVG, PDF, and PNG outputs next to this script; it performs no re-analysis.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figure_style as st  # noqa: E402

OUT = Path(__file__).resolve().parent
SRC = OUT / "fig1_layer_error.csv"
PLOTTED = OUT / "fig1_layer_error_rendered.csv"

MODELS = {
    "HuggingFaceTB/SmolLM2-1.7B": "SmolLM2-1.7B",
    "Qwen/Qwen2.5-1.5B": "Qwen2.5-1.5B",
}
COMPONENT_STYLE = {
    "K": {
        "color": st.NAVY,
        "linestyle": "-",
        "marker": "o",
        "markerfacecolor": st.NAVY,
    },
    "V": {
        "color": st.BRICK,
        "linestyle": (0, (4.0, 2.0)),
        "marker": "s",
        "markerfacecolor": st.SURFACE,
    },
}


def load_layer_error() -> dict[tuple[str, str], np.ndarray]:
    """Load and validate the exact frozen points used by the panel."""
    display_to_model = {label: model_id for model_id, label in MODELS.items()}
    series: dict[tuple[str, str], list[tuple[float, float]]] = {}
    with SRC.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            model_label = row["model"]
            component = row["component"]
            if model_label not in display_to_model or component not in {"K", "V"}:
                raise ValueError(
                    f"unexpected layer-error identity: {model_label}/{component}"
                )
            key = (display_to_model[model_label], component)
            series.setdefault(key, []).append(
                (
                    float(row["normalized_layer_depth"]),
                    float(row["relative_l2_mean"]),
                )
            )

    frozen = {
        key: np.array(sorted(values), dtype=float).T
        for key, values in series.items()
    }
    expected = {
        (model_id, component)
        for model_id in MODELS
        for component in ("K", "V")
    }
    if set(frozen) != expected:
        missing = sorted(expected - set(frozen))
        extra = sorted(set(frozen) - expected)
        raise ValueError(f"unexpected series; missing={missing}, extra={extra}")
    expected_layers = {
        "HuggingFaceTB/SmolLM2-1.7B": 24,
        "Qwen/Qwen2.5-1.5B": 28,
    }
    unexpected_shapes = {
        key: values.shape
        for key, values in frozen.items()
        if values.shape != (2, expected_layers[key[0]])
    }
    if unexpected_shapes:
        raise ValueError(
            "unexpected measured layer count by checkpoint: "
            f"{unexpected_shapes}"
        )
    if sum(values.shape[1] for values in frozen.values()) != 104:
        raise ValueError("layer-error panel must contain exactly 104 points")
    return frozen

def export_plotted(
    series: dict[tuple[str, str], np.ndarray],
    path: Path = PLOTTED,
) -> None:
    """Write exactly the measured points rendered in the panel."""
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "model",
                "component",
                "normalized_layer_depth",
                "relative_l2_mean",
            ]
        )
        for (model_id, component), (depth, error) in sorted(series.items()):
            for depth_value, error_value in zip(depth, error):
                writer.writerow(
                    [
                        MODELS[model_id],
                        component,
                        f"{depth_value:.6f}",
                        f"{error_value:.9f}",
                    ]
                )


def draw_model(
    ax,
    series: dict[tuple[str, str], np.ndarray],
    model_id: str,
) -> None:
    """Draw one measured model profile on the common axes."""
    for component in ("K", "V"):
        depth, error = series[(model_id, component)]
        style = COMPONENT_STYLE[component]
        ax.plot(
            depth,
            error,
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=1.08,
            marker=style["marker"],
            markersize=2.85,
            markerfacecolor=style["markerfacecolor"],
            markeredgecolor=style["color"],
            markeredgewidth=0.65,
            solid_capstyle="round",
            clip_on=False,
            zorder=3,
        )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 0.72)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6])
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "0.25", "0.50", "0.75", "1"])
    st.tidy(ax)
    ax.text(
        0.018,
        0.955,
        MODELS[model_id],
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.7,
        color=st.INK_SOFT,
        fontweight="bold",
        zorder=5,
    )


def validate_axes(axes, series: dict[tuple[str, str], np.ndarray]) -> None:
    """Assert that the rendered geometry still contains the frozen points."""
    if len(axes) != 2:
        raise ValueError("Figure 1(b) must have two model panels")
    for ax, model_id in zip(axes, MODELS):
        if len(ax.lines) != 2:
            raise ValueError("each Figure 1(b) model panel must have K and V")
        for line, component in zip(ax.lines, ("K", "V")):
            depth, error = series[(model_id, component)]
            if not np.array_equal(np.asarray(line.get_xdata()), depth):
                raise ValueError(f"{model_id} {component} depth values changed")
            if not np.array_equal(np.asarray(line.get_ydata()), error):
                raise ValueError(f"{model_id} {component} error values changed")


def main() -> None:
    st.apply()
    series = load_layer_error()
    export_plotted(series)

    fig = plt.figure(figsize=(2.45, 2.28))
    grid = fig.add_gridspec(
        2,
        1,
        left=0.24,
        right=0.99,
        bottom=0.18,
        top=0.83,
        hspace=0.30,
    )
    axes = [
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[1, 0]),
    ]
    model_ids = tuple(MODELS)
    draw_model(axes[0], series, model_ids[0])
    draw_model(axes[1], series, model_ids[1])
    axes[0].tick_params(labelbottom=False)

    handles = [
        Line2D(
            [],
            [],
            color=COMPONENT_STYLE[component]["color"],
            linestyle=COMPONENT_STYLE[component]["linestyle"],
            linewidth=1.08,
            marker=COMPONENT_STYLE[component]["marker"],
            markersize=3.0,
            markerfacecolor=COMPONENT_STYLE[component]["markerfacecolor"],
            markeredgecolor=COMPONENT_STYLE[component]["color"],
            markeredgewidth=0.65,
            label=component,
        )
        for component in ("K", "V")
    ]
    fig.text(
        0.0,
        0.985,
        "(b)  Layerwise state error",
        ha="left",
        va="top",
        fontsize=8.0,
        color=st.INK,
        fontweight="bold",
    )
    fig.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(1.0, 0.995),
        ncol=2,
        handlelength=1.7,
        columnspacing=0.8,
        handletextpad=0.35,
        labelcolor=st.INK_SOFT,
    )
    fig.text(
        0.025,
        0.50,
        "Relative L2 error",
        ha="center",
        va="center",
        rotation=90,
        fontsize=7.6,
        color=st.INK,
    )
    fig.text(
        0.62,
        0.015,
        "Normalized layer depth",
        ha="center",
        va="bottom",
        fontsize=7.6,
        color=st.INK,
    )

    validate_axes(axes, series)
    st.save(fig, "fig1b_layer_error", OUT)
    print(f"wrote {OUT / 'fig1b_layer_error.svg'}")
    print(f"wrote {OUT / 'fig1b_layer_error.pdf'}")


if __name__ == "__main__":
    main()
