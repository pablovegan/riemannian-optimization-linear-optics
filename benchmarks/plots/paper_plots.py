"""Convergence figures of the paper, drawn from the curves in data/.

Each figure is a 2 x 3 grid: its columns are the Bell, NOON and GHZ state preparations, and
its rows show the infidelity against iteration number (top) and against wall-clock time
(bottom). Every panel shows, for each optimizer, the median infidelity across all its runs
(one per Haar-random initialization) and the interquartile band. A run that has stopped
counts with its final infidelity, so every run counts at every point; the grey line is the
convergence threshold of the benchmark tables.

`FIGURES` lists the figures and the optimizers each compares. convergence.pdf compares
QOptCraft's Riemannian BFGS with Euclidean BFGS over the Clements angles, with
finite-difference and with JAX autodiff gradients.

The curves come from data/<library>_<problem>.npz, which the benchmark notebooks write
(`convergence_plots.save_plot_data`) and export_plot_data.py rebuilds from their saved runs.
Only NumPy and matplotlib are needed, so any of the benchmark environments runs it:

    python benchmarks/plots/paper_plots.py               # as PDF
    python benchmarks/plots/paper_plots.py --format png  # quick previews
"""

import argparse
import sys
from functools import cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

PLOTS = Path(__file__).resolve().parent
sys.path.insert(0, str(PLOTS.parents[1]))

from convergence_plots import COLORS, INFID_FLOOR, load_plot_data  # noqa: E402

PROBLEMS = {"bell": "Bell", "noon": "NOON", "ghz": "GHZ"}

# Each curve: (data file prefix, optimizer name in that file, legend label, color). The
# colors follow the order of convergence_plots.COLORS, so a curve keeps its color in every figure.
SERIES = {
    "riemannian": ("qoptcraft", "Riemannian BFGS", "Riemannian BFGS", COLORS[0]),
    "euclidean": ("qoptcraft", "Euclidean BFGS", "Euclidean BFGS (finite differences)", COLORS[1]),
    "jax": ("jax", "Euclidean BFGS (JAX AD)", "Euclidean BFGS (JAX autodiff)", COLORS[2]),
    "piquasso": ("piquasso", "Piquasso", "Piquasso", COLORS[3]),
    "mrmustard": ("mrmustard", "MrMustard", "MrMustard", COLORS[4]),
}
# File name (without extension): the curves it compares.
FIGURES = {"convergence": ("riemannian", "euclidean", "jax")}

# Written in a panel in place of a curve whose data is missing (default: "<label>: no data")
NOTES = {("mrmustard", "ghz"): "MrMustard not run:\n> 70 GB of RAM"}

AXES = {"iteration": "Iteration", "time": "Wall-clock time (s)"}  # one row each, top to bottom
BAND = (25, 75)  # percentiles bounding the shaded band
INFID_THRESH = 1e-7  # convergence threshold of the benchmark tables

STYLE = {
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "pdf.fonttype": 42,  # embed TrueType, so the text stays editable and searchable
}


@cache
def curves(library, problem):
    """The curves of data/<library>_<problem>.npz by optimizer name, or {} if it is missing."""
    path = PLOTS / "data" / f"{library}_{problem}.npz"
    return load_plot_data(path) if path.exists() else {}


def plot_panel(ax, problem, keys, axis):
    """Median infidelity and interquartile band of the curves `keys` against `axis`.

    Returns:
        The earliest x at which any plotted median leaves its initial value.
    """
    first_move, notes = np.inf, []
    for key in keys:
        library, name, label, color = SERIES[key]
        data = curves(library, problem).get(name)
        if data is None:
            notes.append(NOTES.get((key, problem), f"{label}: no data"))
            continue
        percentiles = list(data["percentiles"])
        # Leave out t = 0 (iteration 0), which a log axis cannot show; NaN past the last run stays NaN.
        x = data[axis][1:]
        infid = np.clip(data[f"infidelity_vs_{axis}"][:, 1:], INFID_FLOOR, None)
        low, median, high = (infid[percentiles.index(p)] for p in (BAND[0], 50, BAND[1]))
        ax.fill_between(x, low, high, color=color, alpha=0.18, linewidth=0)
        ax.plot(x, median, color=color, linewidth=1.4)
        moved = np.flatnonzero(median != median[0])
        if moved.size:
            first_move = min(first_move, x[moved[0]])
    if notes:
        ax.text(0.04, 0.05, "\n".join(notes), transform=ax.transAxes, color="0.35", fontsize=7, va="bottom")
    return first_move


def plot_figure(keys):
    """The 2 x 3 grid of the curves `keys`: problems in columns, iteration and time in rows."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(AXES), len(PROBLEMS), figsize=(7.0, 4.6), sharey=True, layout="constrained")
        for i, (axis, xlabel) in enumerate(AXES.items()):
            for j, problem in enumerate(PROBLEMS):
                ax = axes[i, j]
                first_move = plot_panel(ax, problem, keys, axis)
                ax.set(xscale="log", yscale="log", xlabel=xlabel)
                if axis == "time" and np.isfinite(first_move):
                    # Start at the decade of the first iterate that moves a median: before it there is
                    # only the initial point.
                    ax.set_xlim(left=10 ** np.floor(np.log10(first_move)))
                ax.axhline(INFID_THRESH, color="0.55", linewidth=0.8, zorder=0)
                ax.grid(True, which="major", color="0.92", linewidth=0.5)
                ax.set_axisbelow(True)
                ax.set_title(f"({'abcdefghijklmnopqrstuvwxyz'[i * len(PROBLEMS) + j]})", loc="left", fontweight="bold")
            axes[i, 0].set_ylabel("Infidelity")
        for j, problem in enumerate(PROBLEMS):
            axes[0, j].set_title(PROBLEMS[problem])

        # Each legend entry overlays the median line on a swatch of its band.
        handles = [
            (Patch(color=SERIES[key][3], alpha=0.18, linewidth=0), Line2D([], [], color=SERIES[key][3], linewidth=1.4))
            for key in keys
        ]
        labels = [SERIES[key][2] for key in keys]
        fig.legend(handles, labels, loc="outside upper center", ncol=len(keys), frameon=False)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--format", default="pdf", help="file format of the figures (default: pdf)")
    args = parser.parse_args()
    for name, keys in FIGURES.items():
        path = PLOTS / f"{name}.{args.format}"
        plot_figure(keys).savefig(path, dpi=300)
        print(f"wrote {path.relative_to(PLOTS.parents[1])}")


if __name__ == "__main__":
    main()
