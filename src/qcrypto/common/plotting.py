"""Shared figure style for every experiment (static PDF/PNG, light background).

Design rules (kept the same for all figures so the report reads as one system):

* categorical colours are assigned in a **fixed order** (:data:`SERIES`) and
  each method keeps its colour in every figure (:data:`METHOD_COLORS`);
  colours follow the entity, not its rank;
* thin 2-pt lines, small markers, a recessive grid, grey text and axes;
* direct labels at line ends plus a legend, so identity never relies on
  colour alone (four of the slots have low contrast on white);
* one y-axis per panel: no dual axes.

The palette is a colour-vision-deficiency-validated categorical order (blue,
orange, aqua, yellow, magenta, green, violet, red); adjacent slots stay
distinguishable for common colour-blindness types.

This module is infrastructure with no mathematical content, so PLAN.md rule 5's
"formula and reference" requirement does not apply to it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib as mpl

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = [
    "METHOD_COLORS",
    "METHOD_LABELS",
    "METHOD_MARKERS",
    "SERIES",
    "TEXT_PRIMARY",
    "TEXT_SECONDARY",
    "apply_style",
    "label_line_end",
]

SERIES = (
    "#257de0",  # 1 blue
    "#f47230",  # 2 orange
    "#00b894",  # 3 aqua
    "#f2a600",  # 4 yellow
    "#ee7fac",  # 5 magenta
    "#008a17",  # 6 green
    "#6a4ce2",  # 7 violet
    "#ec4647",  # 8 red
)
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"

#: One fixed colour per method across all figures.
METHOD_COLORS = {
    "trial_division": SERIES[0],
    "fermat": SERIES[1],
    "pollard_rho_floyd": SERIES[2],
    "pollard_rho_brent": SERIES[3],
    "gnfs": SERIES[4],
    "quadratic_sieve": SERIES[5],
    "shor": SERIES[6],
}

#: Secondary encoding: one marker shape per method, so identity never relies on colour alone.
METHOD_MARKERS = {
    "trial_division": "o",
    "fermat": "s",
    "pollard_rho_floyd": "^",
    "pollard_rho_brent": "D",
    "gnfs": "*",
    "quadratic_sieve": "v",
    "shor": "P",
}

METHOD_LABELS = {
    "trial_division": "Trial division",
    "fermat": "Fermat",
    "pollard_rho_floyd": "Pollard rho (Floyd)",
    "pollard_rho_brent": "Pollard rho (Brent)",
    "gnfs": "GNFS (theory)",
    "quadratic_sieve": "Quadratic sieve",
    "shor": "Shor",
}


def apply_style() -> None:
    """Set matplotlib defaults for report figures (non-interactive backend, recessive chrome)."""
    mpl.use("Agg")
    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#bdbdbd",
            "axes.linewidth": 0.8,
            "axes.labelcolor": TEXT_PRIMARY,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.labelsize": 10,
            "axes.grid": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.prop_cycle": mpl.cycler(color=SERIES),
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "lines.linewidth": 2.0,
            "lines.markersize": 5,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "legend.labelcolor": TEXT_PRIMARY,
            "font.size": 10,
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,  # embed TrueType so text stays editable/searchable
        }
    )


def label_line_end(ax: Axes, x: float, y: float, text: str, dy_points: float = 0.0) -> None:
    """Write a direct label just right of a line's last point, in text ink (not series colour)."""
    ax.annotate(
        text,
        (x, y),
        xytext=(5, dy_points),
        textcoords="offset points",
        va="center",
        fontsize=8.5,
        color=TEXT_PRIMARY,
    )
