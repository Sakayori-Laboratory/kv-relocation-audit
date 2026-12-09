"""Shared style for the public empirical figures.

The restrained palette is paired with marker, fill, and line-style changes so
the plots remain legible in grayscale.  The serif font stack and embedded
TrueType output match the two-column submission layout.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

# --- restrained categorical slots ----------------------------------------
NAVY = "#2F5D8C"     # reference path; Qwen-1.5B; keys
BRICK = "#A65345"    # candidate path; SmolLM2; values
TEAL = "#4F766F"     # Qwen-7B and occasional third series

# Backward-compatible semantic aliases used by the renderers.
BLUE = NAVY
ORANGE = BRICK
AQUA = TEAL

# --- chrome and ink --------------------------------------------------------
CHARCOAL = "#3F3F3F"
INK = "#252525"
INK_SOFT = "#4B4B48"
MUTED = "#8A8A82"
GRID = "#D8D6CF"
RULE = "#B9B6AD"
SURFACE = "#ffffff"

# Two-column layout dimensions used by the submitted figures.
TEXT_WIDTH = 7.0
COL_WIDTH = 3.3


def apply() -> None:
    """Install the shared empirical-figure rcParams."""
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 7.4,
            "axes.titlesize": 8.0,
            "axes.labelsize": 7.6,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 7.2,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": CHARCOAL,
            "axes.linewidth": 0.6,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.5,
            "grid.alpha": 1.0,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelcolor": INK_SOFT,
            "ytick.labelcolor": INK_SOFT,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.2,
            "ytick.major.size": 2.2,
            "lines.linewidth": 1.2,
            "lines.markersize": 4.4,
            "legend.frameon": False,
            "legend.handlelength": 1.5,
            "legend.handletextpad": 0.5,
            "legend.columnspacing": 1.1,
            "legend.borderpad": 0.2,
            "pdf.fonttype": 42,   # embed TrueType, never Type 3 (AAAI rejects Type 3)
            "ps.fonttype": 42,
            "svg.fonttype": "none",  # preserve editable text for Inkscape
            "svg.hashsalt": "public-empirical-figures",  # stable clip-path/marker IDs
        }
    )


def panel_label(ax, text: str, *, x: float = 0.0, y: float = 1.06, **kw) -> None:
    """Panel label in the top-left corner, above the axes."""
    ax.text(
        x, y, text,
        transform=ax.transAxes,
        ha="left", va="bottom",
        fontsize=8.0, color=INK, fontweight="bold",
        **kw,
    )


def tidy(ax, *, xgrid: bool = False) -> None:
    """Hairline y-grid only; keep the x-axis clean unless asked."""
    ax.grid(True, axis="y", color=GRID, linewidth=0.5)
    if xgrid:
        ax.grid(True, axis="x", color=GRID, linewidth=0.5)
    else:
        ax.grid(False, axis="x")
    ax.set_axisbelow(True)


def save(fig, stem: str, outdir) -> None:
    """Write editable SVG, vector PDF, and PNG visual-QA outputs."""
    from pathlib import Path

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "svg": {"Date": None},
        "pdf": {"CreationDate": None, "ModDate": None},
    }
    for ext in ("svg", "pdf", "png"):
        output = outdir / f"{stem}.{ext}"
        fig.savefig(
            output,
            bbox_inches="tight",
            pad_inches=0.012,
            metadata=metadata.get(ext),
        )
        if ext == "svg":
            payload = output.read_text(encoding="utf-8")
            normalized = "\n".join(
                line.rstrip() for line in payload.splitlines()
            ) + "\n"
            output.write_text(normalized, encoding="utf-8")
    plt.close(fig)
