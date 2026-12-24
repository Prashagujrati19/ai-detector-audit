"""Shared figure style: one palette, colour by writer group, facets by detector."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Colour follows the entity everywhere: the same group is the same colour in every figure.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
GROUP_COLOR = {"non_ell": BLUE, "ell": ORANGE, "ai": AQUA}
GROUP_LABEL = {"non_ell": "Not English learners", "ell": "English learners", "ai": "AI-written"}


def use_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 170, "savefig.bbox": "tight",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "font.family": "DejaVu Sans", "font.size": 9,
        "text.color": INK, "axes.labelcolor": MUTED, "axes.titlecolor": INK,
        "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": GRID, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "lines.linewidth": 2.0, "lines.markersize": 5.5,
        "legend.frameon": False, "legend.fontsize": 8.5,
    })


def facet_grid(n: int, ncols: int = 3, width: float = 9.6, row_height: float = 2.7, **kw):
    """A grid of small multiples; unused cells are hidden. Returns (fig, list of axes)."""
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, row_height * nrows), squeeze=False, **kw)
    flat = list(axes.ravel())
    for ax in flat[n:]:
        ax.set_visible(False)
    return fig, flat[:n]


def group_legend(fig, groups=("non_ell", "ell"), extra: list | None = None) -> None:
    """One legend row above the axes; `save` stacks the subtitle and title above it."""
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=GROUP_COLOR[g], marker="o", lw=2, label=GROUP_LABEL[g]) for g in groups]
    handles += extra or []
    y = 1.0 + 0.06 / fig.get_figheight()
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, y), ncols=len(handles), borderaxespad=0.0)


def percent_log_axis(ax, lo: float, hi: float, decades_only: bool = False) -> None:
    """Log x-axis labelled in plain percentages, with no minor-tick labels."""
    from matplotlib.ticker import NullFormatter

    candidates = (1e-4, 1e-3, 0.01, 0.1, 1.0) if decades_only else (1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 1.0)
    ticks = [t for t in candidates if lo <= t <= hi]
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ax.set_xticks(ticks, [f"{100 * t:g}%" for t in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())


def label_grid(axes: list, xlabel: str, ylabel: str, ncols: int = 3) -> None:
    """Axis labels for a facet grid whose last row may be incomplete: the x label and tick
    labels go on the lowest visible panel of each column, the y label on the first column."""
    for col in range(ncols):
        column = axes[col::ncols]
        if column:
            column[-1].set_xlabel(xlabel)
            column[-1].tick_params(labelbottom=True)
    for ax in axes[::ncols]:
        ax.set_ylabel(ylabel)


def save(fig, path: Path, title: str, subtitle: str = "") -> None:
    """Title, subtitle, then the legend row (if any), stacked above the axes, left aligned.
    Offsets are in inches so short and tall figures get the same spacing."""
    h = fig.get_figheight()
    base = (0.42 if fig.legends else 0.10) / h
    if subtitle:
        fig.text(0.0, 1.0 + base, subtitle, fontsize=9, color=MUTED, ha="left", va="bottom")
        base += 0.22 / h
    fig.text(0.0, 1.0 + base, title, fontsize=12, fontweight="bold", color=INK, ha="left", va="bottom")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
