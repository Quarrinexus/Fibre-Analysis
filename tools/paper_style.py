"""Shared matplotlib style for the report and paper figures (the style of fig11).

7×4.5 in, 200 dpi, ticks in on all sides with minor ticks, no grid, framed legend, capped error bars.
Used by tools/section3_figures.py … section6_figures.py and tools/results_figures.py; call paper_style() once
before drawing. The apparatus diagrams (tools/apparatus_figures.py) have their own style.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator


def paper_style() -> None:
    plt.rcParams.update(
        {
            "figure.figsize": (7, 4.5),
            "figure.dpi": 100,
            "savefig.dpi": 200,
            "font.size": 12,
            "axes.labelsize": 13,
            "legend.fontsize": 12,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "xtick.major.size": 5,
            "ytick.major.size": 5,
            "xtick.minor.size": 3,
            "ytick.minor.size": 3,
            "axes.grid": False,
            "legend.frameon": True,
            "legend.framealpha": 1.0,
            "legend.edgecolor": "0.8",
            "errorbar.capsize": 3,
            "lines.markersize": 6,
        }
    )


def minor(ax) -> None:
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
