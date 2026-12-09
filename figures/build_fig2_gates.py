#!/usr/bin/env python3
"""Render the continuation-horizon and recovery-budget panels.

The renderer consumes ``boundary_cashout.csv``, which contains the exact
reported horizon gates and matched oracle/reachable recovery rows.  It
validates and re-renders the frozen table without re-analysis.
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
SRC = OUT / "boundary_cashout.csv"

TIME_GATE = 1.0
EM_GATE = 95.0


def load() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Load the frozen rows and assert their measured/evaluated status."""
    horizon: list[dict[str, object]] = []
    recovery: list[dict[str, object]] = []
    with SRC.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["panel"] == "horizon":
                horizon.append(
                    {
                        "H": int(row["horizon"]),
                        "ratio": float(row["task_ratio"]),
                        "lo": float(row["task_ratio_sim_ci95_low"]),
                        "hi": float(row["task_ratio_sim_ci95_high"]),
                        "em": float(row["greedy_em_pct"]),
                        "em_n": int(row["greedy_em_numerator"]),
                        "em_d": int(row["greedy_em_denominator"]),
                        "speed": row["speed_gate_pass"] == "True",
                        "quality_available":
                            row["corpus_quality_target_available"] == "True",
                    }
                )
            elif row["panel"] == "recovery":
                recovery.append(
                    {
                        "label": row["item"],
                        "oracle_budget": float(row["oracle_budget_pct"]),
                        "reachable_budget": float(row["reachable_budget_pct"]),
                        "oracle": float(row["oracle_recovery_pct"]),
                        "reachable": float(row["reachable_recovery_pct"]),
                    }
                )

    horizon.sort(key=lambda item: int(item["H"]))
    recovery.sort(key=lambda item: float(item["oracle_budget"]))

    if [int(row["H"]) for row in horizon] != [1, 4, 16, 64, 256]:
        raise RuntimeError("expected frozen horizons H={1,4,16,64,256}")
    status = {
        int(row["H"]): (bool(row["speed"]), bool(row["quality_available"]))
        for row in horizon
    }
    expected_status = {
        1: (True, True),
        4: (True, True),
        16: (False, True),
        64: (False, True),
        256: (False, False),
    }
    if status != expected_status:
        raise RuntimeError(f"horizon evaluation-status contract changed: {status}")
    if [str(row["label"]) for row in recovery] != ["~5%", "~15%", "~30%"]:
        raise RuntimeError("expected the three frozen recovery budgets")

    return horizon, recovery


def draw_speed(ax, rows: list[dict[str, object]]) -> None:
    """Task-time ratio and simultaneous intervals on the shared horizon axis."""
    x = np.arange(len(rows))
    ratio = np.array([float(row["ratio"]) for row in rows])
    lo = np.array([float(row["lo"]) for row in rows])
    hi = np.array([float(row["hi"]) for row in rows])

    ax.axhspan(
        TIME_GATE,
        1.18,
        facecolor=st.NAVY,
        alpha=0.065,
        edgecolor="none",
        zorder=0,
    )
    ax.axhline(TIME_GATE, color=st.RULE, linewidth=0.65, zorder=1)
    ax.plot(x, ratio, color=st.NAVY, linewidth=1.05, zorder=3)
    ax.errorbar(
        x,
        ratio,
        yerr=[ratio - lo, hi - ratio],
        fmt="none",
        ecolor=st.NAVY,
        elinewidth=0.82,
        capsize=1.7,
        capthick=0.82,
        zorder=4,
    )

    for xi, row in zip(x, rows, strict=True):
        passed = bool(row["speed"])
        ax.plot(
            xi,
            float(row["ratio"]),
            marker="o",
            markersize=4.5,
            linestyle="none",
            markerfacecolor=st.NAVY if passed else st.SURFACE,
            markeredgecolor=st.NAVY,
            markeredgewidth=0.95,
            zorder=5,
        )
        ax.annotate(
            f"{float(row['ratio']):.3f}",
            (xi, float(row["hi"])),
            textcoords="offset points",
            xytext=(0, 3.2),
            ha="center",
            va="bottom",
            fontsize=5.9,
            color=st.INK_SOFT,
        )

    ax.text(
        2.05,
        1.151,
        "speed pass",
        ha="left",
        va="center",
        fontsize=5.7,
        color=st.NAVY,
    )
    ax.set_xlim(-0.42, len(rows) - 0.58)
    ax.set_ylim(0.985, 1.175)
    ax.set_yticks([1.00, 1.05, 1.10])
    ax.set_ylabel("PF / TX-B1\ntask time", labelpad=2.5)
    ax.set_xticks(x)
    ax.tick_params(axis="x", labelbottom=False)
    st.tidy(ax)


def draw_quality(ax, rows: list[dict[str, object]]) -> None:
    """Greedy EM_H for corpus-evaluated horizons; H=256 is explicitly N/A."""
    x = np.arange(len(rows))
    available = [
        (xi, row)
        for xi, row in zip(x, rows, strict=True)
        if bool(row["quality_available"])
    ]
    unavailable = [
        (xi, row)
        for xi, row in zip(x, rows, strict=True)
        if not bool(row["quality_available"])
    ]
    if len(unavailable) != 1 or int(unavailable[0][1]["H"]) != 256:
        raise RuntimeError("expected only H=256 to lack a corpus-quality target")

    x_available = np.array([xi for xi, _ in available])
    em_available = np.array([float(row["em"]) for _, row in available])

    ax.axhspan(
        EM_GATE,
        116,
        facecolor=st.BRICK,
        alpha=0.065,
        edgecolor="none",
        zorder=0,
    )
    ax.axhline(EM_GATE, color=st.RULE, linewidth=0.65, zorder=1)
    ax.plot(
        x_available,
        em_available,
        color=st.BRICK,
        linewidth=1.05,
        linestyle=(0, (3.2, 1.6)),
        zorder=3,
    )
    ax.plot(
        x_available,
        em_available,
        marker="s",
        markersize=4.2,
        linestyle="none",
        markerfacecolor=st.SURFACE,
        markeredgecolor=st.BRICK,
        markeredgewidth=1.0,
        zorder=4,
    )
    for xi, row in available:
        ax.annotate(
            f"{int(row['em_n'])}/{int(row['em_d'])}",
            (xi, float(row["em"])),
            textcoords="offset points",
            xytext=(0, 4.6),
            ha="center",
            va="bottom",
            fontsize=5.9,
            color=st.INK_SOFT,
        )

    x_na, _ = unavailable[0]
    ax.text(
        x_na,
        4.5,
        "N/A",
        ha="center",
        va="bottom",
        fontsize=5.9,
        fontweight="bold",
        color=st.MUTED,
    )
    ax.text(
        x_na,
        -8.5,
        "no target",
        ha="center",
        va="center",
        fontsize=5.1,
        color=st.MUTED,
    )
    ax.text(
        len(rows) - 0.62,
        103,
        "quality pass",
        ha="right",
        va="center",
        fontsize=5.7,
        color=st.BRICK,
    )

    ax.set_xlim(-0.42, len(rows) - 0.58)
    ax.set_ylim(-14, 116)
    ax.set_yticks([0, 50, 95])
    ax.set_ylabel("Greedy EM$_H$\nvs. PF (%)", labelpad=2.5)
    ax.set_xticks(x)
    ax.set_xticklabels([str(int(row["H"])) for row in rows])
    ax.set_xlabel("Continuation horizon $H$ (tokens)", labelpad=1.5)
    st.tidy(ax)


def draw_recovery(ax, rows: list[dict[str, object]]) -> None:
    """Discrete oracle/reachable pairs; no interpolation across budgets."""
    y = np.arange(len(rows))[::-1]

    for yi, row in zip(y, rows, strict=True):
        oracle = float(row["oracle"])
        reachable = float(row["reachable"])
        ax.plot(
            [reachable, oracle],
            [yi, yi],
            color=st.RULE,
            linewidth=0.9,
            solid_capstyle="round",
            zorder=2,
        )
        ax.plot(
            oracle,
            yi,
            marker="o",
            markersize=4.8,
            linestyle="none",
            markerfacecolor=st.NAVY,
            markeredgecolor=st.NAVY,
            zorder=3,
        )
        ax.plot(
            reachable,
            yi,
            marker="s",
            markersize=4.5,
            linestyle="none",
            markerfacecolor=st.SURFACE,
            markeredgecolor=st.BRICK,
            markeredgewidth=1.05,
            zorder=3,
        )
        ax.annotate(
            f"{reachable:.1f}",
            (reachable, yi),
            textcoords="offset points",
            xytext=(-5.0, 0),
            ha="right",
            va="center",
            fontsize=5.8,
            color=st.INK_SOFT,
        )
        ax.annotate(
            f"{oracle:.1f}",
            (oracle, yi),
            textcoords="offset points",
            xytext=(5.0, 0),
            ha="left",
            va="center",
            fontsize=5.8,
            color=st.INK_SOFT,
        )

    legend_handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markersize=4.5,
            markerfacecolor=st.NAVY,
            markeredgecolor=st.NAVY,
            label="Oracle",
        ),
        Line2D(
            [],
            [],
            linestyle="none",
            marker="s",
            markersize=4.3,
            markerfacecolor=st.SURFACE,
            markeredgecolor=st.BRICK,
            markeredgewidth=1.0,
            label="Reachable",
        ),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.56, 0.985),
        ncol=2,
        borderaxespad=0.0,
        handlelength=0.8,
        handletextpad=0.3,
        columnspacing=0.8,
        fontsize=5.7,
        frameon=False,
    )

    ax.set_yticks(y)
    ax.set_yticklabels([str(row["label"]) for row in rows])
    ax.set_ylim(-0.55, 3.0)
    ax.set_xlim(12, 110)
    ax.set_xticks([25, 50, 75, 100])
    ax.set_ylabel("Position budget", labelpad=2.5)
    ax.set_xlabel("Raw-to-PF accuracy gap closed (%)", labelpad=1.5)
    st.tidy(ax, xgrid=True)
    ax.grid(False, axis="y")


def main() -> None:
    st.apply()
    horizon, recovery = load()

    fig = plt.figure(figsize=(st.TEXT_WIDTH, 1.98))
    outer = fig.add_gridspec(
        1,
        2,
        width_ratios=[1.0, 0.92],
        wspace=0.30,
    )
    left = outer[0, 0].subgridspec(
        2,
        1,
        height_ratios=[1.0, 0.86],
        hspace=0.12,
    )

    ax_speed = fig.add_subplot(left[0, 0])
    draw_speed(ax_speed, horizon)
    st.panel_label(ax_speed, "(a)  Horizon gates", x=-0.145, y=1.10)

    ax_quality = fig.add_subplot(left[1, 0], sharex=ax_speed)
    draw_quality(ax_quality, horizon)

    ax_recovery = fig.add_subplot(outer[0, 1])
    draw_recovery(ax_recovery, recovery)
    st.panel_label(ax_recovery, "(b)  Recovery by budget", x=-0.175, y=1.05)

    st.save(fig, "fig2_gates", OUT)
    print(f"wrote {OUT / 'fig2_gates.pdf'}")


if __name__ == "__main__":
    main()
