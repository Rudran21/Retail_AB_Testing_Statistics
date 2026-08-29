"""
Smoke test for the plotting layer.

The statistical tests never import matplotlib, so a broken or missing plotting
dependency passes the entire suite and only surfaces when figures are generated.
This closes that gap.
"""

import matplotlib

matplotlib.use("Agg")  # headless backend, so this runs in CI without a display

import matplotlib.pyplot as plt

from src.plotting import save, use_style


def test_style_applies():
    use_style()
    assert plt.rcParams["axes.grid"]


def test_figure_saves(tmp_path, monkeypatch):
    monkeypatch.setattr("src.plotting.FIGURES", tmp_path)
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    path = save(fig, "smoke")
    assert (tmp_path / "smoke.png").exists()