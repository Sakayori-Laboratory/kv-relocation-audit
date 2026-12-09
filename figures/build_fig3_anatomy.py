#!/usr/bin/env python3
"""Render the cross-model oracle-intervention anatomy panels.

The renderer consumes ``anatomy_cross_model.csv``, validates all 23 reported
estimates and simultaneous intervals, and writes the empirical figure plus a
numeric LaTeX table.  It performs no re-analysis.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.container import ErrorbarContainer
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figure_style as st  # noqa: E402

OUT = Path(__file__).resolve().parent
SRC = OUT / "anatomy_cross_model.csv"
SUPPLEMENT_TABLE = OUT / "fig3_anatomy_intervals.tex"

# Hue, marker shape, and fill redundantly identify the model/checkpoint.
SERIES = [
    (
        "SmolLM2-1.7B",
        dict(
            color=st.BRICK,
            marker="D",
            markersize=4.6,
            markerfacecolor=st.BRICK,
        ),
    ),
    (
        "Qwen2.5-1.5B",
        dict(
            color=st.NAVY,
            marker="o",
            markersize=4.8,
            markerfacecolor=st.NAVY,
        ),
    ),
    (
        "Qwen2.5-7B-Instruct",
        dict(
            color=st.TEAL,
            marker="s",
            markersize=4.6,
            markerfacecolor="#ffffff",
        ),
    ),
]

PANELS = [
    (
        "(a) Position",
        "Position",
        [
            ("Tail 5%", "tail 5%"),
            ("Tail 15%", "tail 15%"),
            ("Front 15%", "front 15%"),
            ("Error 15%", "largest-error 15%"),
        ],
    ),
    (
        "(b) Cache component",
        "Component",
        [
            ("Gold K", "gold K"),
            ("Gold V", "gold V"),
        ],
    ),
    (
        "(c) Depth",
        "Depth",
        [
            ("Initial mapped", "initial mapped"),
            ("A8 14-18", "A8 layers 14--18"),
        ],
    ),
]

MODEL_OFFSETS = (0.20, 0.0, -0.20)
RECOVERY_LIMITS = (-20.0, 110.0)
RECOVERY_TICKS = [-20, 0, 40, 80, 100]

TABLE_INTERVENTION_LABELS = {
    "Tail 5%": r"Tail 5\%",
    "Tail 15%": r"Tail 15\%",
    "Front 15%": r"Front 15\%",
    "Error 15%": r"Largest-error 15\%",
    "Initial mapped": r"Proportional block",
    "A8 14-18": r"Swept block (layers 14--18)",
    "Gold K": r"Gold K, raw V",
    "Gold V": r"Gold V, raw K",
}


def load() -> dict[tuple[str, str, str], tuple[float, float, float]]:
    rows: dict[tuple[str, str, str], tuple[float, float, float]] = {}
    with SRC.open() as fh:
        for r in csv.DictReader(fh):
            key = (r["model"], r["axis"], r["intervention"])
            if key in rows:
                raise ValueError(f"duplicate anatomy row: {key}")
            estimate = (
                float(r["recovery_pct"]),
                float(r["ci95_low"]),
                float(r["ci95_high"]),
            )
            if not estimate[1] <= estimate[0] <= estimate[2]:
                raise ValueError(f"interval does not contain estimate: {key}")
            rows[key] = estimate

    expected = {
        (model, axis, intervention)
        for model, _ in SERIES
        for _, axis, items in PANELS
        for intervention, _ in items
        if not (
            model == "SmolLM2-1.7B"
            and axis == "Depth"
            and intervention == "A8 14-18"
        )
    }
    if set(rows) != expected:
        missing = sorted(expected - set(rows))
        extra = sorted(set(rows) - expected)
        raise ValueError(f"anatomy grid mismatch; missing={missing}, extra={extra}")
    if len(rows) != 23:
        raise ValueError(f"expected 23 anatomy rows, found {len(rows)}")

    lows = [low for _, low, _ in rows.values()]
    highs = [high for _, _, high in rows.values()]
    if min(lows) < RECOVERY_LIMITS[0] or max(highs) > RECOVERY_LIMITS[1]:
        raise ValueError(
            "configured recovery limits would clip an interval: "
            f"data span [{min(lows):.1f}, {max(highs):.1f}]"
        )
    return rows


def write_supplement_table(
    rows: dict[tuple[str, str, str], tuple[float, float, float]],
) -> None:
    """Write exact estimates and intervals for the supplementary material."""

    def format_cell(item: tuple[float, float, float] | None) -> str:
        if item is None:
            return "---"
        estimate, low, high = item
        return (
            rf"\shortstack{{${estimate:.1f}$\\"
            rf"{{$[{low:.1f},{high:.1f}]$}}}}"
        )

    lines = [
        "% Generated from the included frozen anatomy table.",
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\renewcommand{\arraystretch}{0.94}",
        r"\begin{tabular}{@{}lccc@{}}",
        r"\toprule",
        (
            r"Intervention & \shortstack{SmolLM2\\1.7B} & "
            r"\shortstack{Qwen2.5\\1.5B} & "
            r"\shortstack{Qwen2.5\\7B-Instruct} \\"
        ),
        r"\midrule",
    ]

    for panel_index, (_, axis_name, items) in enumerate(PANELS):
        lines.append(
            rf"\multicolumn{{4}}{{@{{}}l}}{{\itshape {axis_name}}} \\"
        )
        for intervention, _ in items:
            cells = [
                format_cell(rows.get((model, axis_name, intervention)))
                for model, _ in SERIES
            ]
            lines.append(
                " & ".join(
                    [
                        TABLE_INTERVENTION_LABELS[intervention],
                        *cells,
                    ]
                )
                + r" \\"
            )
        if panel_index != len(PANELS) - 1:
            lines.append(r"\addlinespace")

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            (
                r"\caption{Point estimates and uncertainty for the anatomy figure "
                r"($n{=}90$ per measured cell). Each model cell reports "
                r"oracle recovery in percent, with the estimate above its "
                r"$[\mathrm{lower},\mathrm{upper}]$ interval. Bounds are the "
                r"frozen within-protocol max-$T$ simultaneous 95\% intervals "
                r"for the corresponding intervention; they are not pooled "
                r"across protocols. --- denotes the unmeasured SmolLM2 "
                r"swept-block cell.}"
            ),
            r"\label{tab:fig3-uncertainty}",
            r"\end{table}",
            "",
        ]
    )
    SUPPLEMENT_TABLE.write_text("\n".join(lines))


def style_axis(ax, items: list[tuple[str, str]]) -> list[float]:
    """Apply the common horizontal recovery scale to one forest panel."""
    row_positions = [
        float(index) for index in range(len(items) - 1, -1, -1)
    ]
    ax.set_xlim(*RECOVERY_LIMITS)
    ax.set_xticks(RECOVERY_TICKS)
    ax.set_ylim(-0.36, len(items) - 1 + 0.36)
    ax.set_yticks(
        row_positions,
        [label for _, label in items],
    )
    ax.tick_params(axis="x", pad=2.4)
    ax.tick_params(axis="y", length=0, pad=7.0)
    ax.grid(False)
    ax.grid(True, axis="x", color=st.GRID, linewidth=0.50, zorder=0)
    ax.set_axisbelow(True)

    zero_reference = ax.axvline(
        0.0,
        color=st.RULE,
        linewidth=0.82,
        zorder=1,
    )
    full_reference = ax.axvline(
        100.0,
        color=st.RULE,
        linewidth=0.72,
        linestyle=(0, (3.0, 2.0)),
        zorder=1,
    )
    zero_reference.set_gid("fig3-reference")
    full_reference.set_gid("fig3-reference")

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(st.RULE)
        spine.set_linewidth(0.55)
    return row_positions


def draw_panel(
    ax,
    title: str,
    axis_name: str,
    items: list[tuple[str, str]],
    rows: dict[tuple[str, str, str], tuple[float, float, float]],
    records: list[
        tuple[ErrorbarContainer, float, float, float, float]
    ],
) -> None:
    row_positions = style_axis(ax, items)
    for row_position, (intervention, _) in zip(row_positions, items):
        for series_index, (model, style) in enumerate(SERIES):
            item = rows.get((model, axis_name, intervention))
            if item is None:
                continue
            estimate, low, high = item
            y = row_position + MODEL_OFFSETS[series_index]
            container = ax.errorbar(
                estimate,
                y,
                xerr=[[estimate - low], [high - estimate]],
                fmt=style["marker"],
                markersize=style["markersize"],
                markerfacecolor=style["markerfacecolor"],
                markeredgecolor=style["color"],
                markeredgewidth=0.9,
                color=style["color"],
                ecolor=style["color"],
                elinewidth=0.82,
                capsize=1.8,
                capthick=0.82,
                linestyle="none",
                zorder=3,
            )
            container.lines[0].set_gid("fig3-point")
            for cap in container.lines[1]:
                cap.set_gid("fig3-ci-cap")
            for bar in container.lines[2]:
                bar.set_gid("fig3-ci-bar")
            records.append((container, estimate, low, high, y))

    st.panel_label(ax, title, x=0.0, y=1.085)


def validate_mosaic(axes: list) -> None:
    """Reject drift from the intended large-left, stacked-right mosaic."""
    position, component, depth = [ax.get_position() for ax in axes]
    tolerance = 1e-9
    checks = {
        "column widths": abs(position.width - component.width),
        "right widths": abs(component.width - depth.width),
        "right left edges": abs(component.x0 - depth.x0),
        "right right edges": abs(component.x1 - depth.x1),
        "outer top edges": abs(position.y1 - component.y1),
        "outer bottom edges": abs(position.y0 - depth.y0),
    }
    failures = {
        label: delta
        for label, delta in checks.items()
        if delta > tolerance
    }
    if failures:
        raise ValueError(f"Figure 3 mosaic alignment drift: {failures}")
    if depth.y1 >= component.y0:
        raise ValueError("Figure 3 right-hand forest panels overlap")


def validate_forest(
    fig,
    axes: list,
    records: list[
        tuple[ErrorbarContainer, float, float, float, float]
    ],
) -> None:
    """Validate the exact points, horizontal intervals, and clean grammar."""
    fig.canvas.draw()
    if len(records) != 23:
        raise ValueError(f"expected 23 forest records, found {len(records)}")
    for container, estimate, low, high, y in records:
        if not isinstance(container, ErrorbarContainer):
            raise ValueError("Figure 3 contains a non-errorbar data container")
        point = container.lines[0]
        if point.get_linestyle().lower() not in {"none", ""}:
            raise ValueError("Figure 3 model points must not be connected")
        xdata = list(point.get_xdata())
        ydata = list(point.get_ydata())
        if xdata != [estimate] or ydata != [y]:
            raise ValueError(
                "Figure 3 point differs from frozen data: "
                f"{xdata=}, {ydata=}, {estimate=}, {y=}"
            )
        bars = container.lines[2]
        if len(bars) != 1:
            raise ValueError("each Figure 3 point must have one interval bar")
        segments = bars[0].get_segments()
        if len(segments) != 1:
            raise ValueError("each Figure 3 interval must have one segment")
        segment = segments[0]
        segment_x = sorted(float(value) for value in segment[:, 0])
        segment_y = [float(value) for value in segment[:, 1]]
        if (
            any(abs(observed - expected) > 1e-10
                for observed, expected in zip(segment_x, [low, high]))
            or any(abs(observed - y) > 1e-10 for observed in segment_y)
        ):
            raise ValueError(
                "Figure 3 interval differs from frozen data: "
                f"{segment_x=}, {segment_y=}, {low=}, {high=}, {y=}"
            )
    for ax in axes:
        reference_lines = [
            line for line in ax.lines if line.get_gid() == "fig3-reference"
        ]
        if len(reference_lines) != 2:
            raise ValueError("each Figure 3 panel must have two reference lines")
        if any(text.get_gid() == "fig3-value-label" for text in ax.texts):
            raise ValueError("Figure 3 main panel must not contain value labels")


def main() -> None:
    st.apply()
    rows = load()
    write_supplement_table(rows)

    fig = plt.figure(figsize=(7.6, 3.16))
    grid = fig.add_gridspec(
        2,
        2,
        width_ratios=(1.0, 1.0),
        height_ratios=(1.0, 1.0),
        left=0.11,
        right=0.995,
        top=0.78,
        bottom=0.18,
        wspace=0.52,
        hspace=0.62,
    )
    axes = [
        fig.add_subplot(grid[:, 0]),
        fig.add_subplot(grid[0, 1]),
        fig.add_subplot(grid[1, 1]),
    ]
    records: list[
        tuple[ErrorbarContainer, float, float, float, float]
    ] = []
    for ax, (title, axis_name, items) in zip(axes, PANELS):
        draw_panel(
            ax,
            title,
            axis_name,
            items,
            rows,
            records,
        )
    axes[1].tick_params(axis="x", bottom=False, labelbottom=False)
    validate_mosaic(axes)

    handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker=style["marker"],
            markersize=style["markersize"],
            markerfacecolor=style["markerfacecolor"],
            markeredgecolor=style["color"],
            markeredgewidth=0.9,
            label=model,
        )
        for model, style in SERIES
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.985),
        labelcolor=st.INK_SOFT,
        handletextpad=0.35,
        columnspacing=1.8,
    )
    fig.text(
        0.5,
        0.035,
        "Raw-to-recomputation gap closed (%)",
        ha="center",
        va="bottom",
        fontsize=8.1,
        color=st.INK,
        fontweight="bold",
    )

    validate_forest(fig, axes, records)
    st.save(fig, "fig3_anatomy", OUT)
    print(f"wrote {OUT/'fig3_anatomy.pdf'}")
    print(f"wrote {SUPPLEMENT_TABLE}")


if __name__ == "__main__":
    main()
