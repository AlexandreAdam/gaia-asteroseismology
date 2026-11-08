"""The figure style of the notes: SciencePlots' "science" style, font sizes, and a colour cycle.

Symbols
-------
==================  ===============================================================
code                meaning
==================  ===============================================================
``COLORS``          colour cycle of the figures
==================  ===============================================================

Reference: none (infrastructure; not part of the LaTeX math reference).
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import scienceplots  # noqa: F401  (registers the 'science' style)

COLORS = ["#0C5DA5", "#00B945", "#FF9500", "#FF2C00", "#845B97", "#474747", "#9e9e9e"]


def apply_style():
    """Use the notes' figure style for every following figure."""
    plt.style.use("science")
    plt.rcParams.update({
        "font.size": 12, "axes.labelsize": 13, "axes.titlesize": 12,
        "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 10,
        "lines.linewidth": 1.2, "savefig.dpi": 200, "figure.dpi": 100,
    })
