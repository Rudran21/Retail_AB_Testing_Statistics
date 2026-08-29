"""
Shared plotting style and figure helpers.

Every figure is saved through `save` so the README, the notebooks, and the
reproducibility script all draw from the same files rather than from separately
re-rendered copies that can drift apart.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

from .config import FIGURES

# A restrained palette: one accent for "correct", one for "wrong", neutrals
# elsewhere. Avoids the default cycle, which makes unrelated series look related.
INK = "#1a1a1a"
MUTED = "#8a8a8a"
GRID = "#e0e0e0"
ACCENT = "#1f6f6f"      # teal: the correct / expected quantity
WARN = "#c1440e"        # rust: the failure mode being demonstrated
FILL = "#d9e6e6"


def use_style() -> None:
    """Apply the project's matplotlib defaults."""
    mpl.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": MUTED,
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "figure.facecolor": "white",
    })


def save(fig, name: str) -> str:
    """Persist a figure to reports/figures and return its path."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return str(path)
