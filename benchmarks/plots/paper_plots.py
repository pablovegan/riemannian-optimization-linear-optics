"""Convergence figures of the paper, drawn from the curves in data/.

Each figure is a 4 x 3 grid: its columns are the Bell, NOON and GHZ state preparations. Its
top two rows show the infidelity against iteration number and against wall-clock time: for
each optimizer, the median infidelity across all its runs (one per Haar-random initialization)
and the interquartile band; the grey line is the convergence threshold of the benchmark tables.
Its bottom two rows show, against the same axes, the fraction of runs that meet the tables'
convergence criterion (infidelity below the threshold and success probability above the
table's), so each curve ends at the table's "Converged (%)". The runs of a problem can end in
different local optima, and the median infidelity then jumps between them with a few runs more
or less on either side; the fraction does not. In every row a run that has stopped counts with
its final iterate, so every run counts at every point.

The x axes of Bell and NOON are linear, shared by the panels of a column against the same
quantity, and run until every plotted curve has converged: an infidelity median to within
`SETTLED_MEDIAN` of its final value, its band edges to within `SETTLED_BAND`, a fraction of
converged runs to within `SETTLED_CONVERGED`. GHZ's are log and show the full length of every
run, which on a linear axis would squash the faster optimizers against its left edge
(`XSCALES`). `--xscale log` or `--xscale linear` puts every column on that scale.

`FIGURES` lists the figures and the optimizers each compares. convergence.pdf compares
QOptCraft's Riemannian BFGS (analytic gradient) with Euclidean BFGS over the Cayley algebra
coordinates and over the Clements angles, both with JAX autodiff gradients. Where curves
coincide, the curve listed first is drawn on top.

The figures fill a portrait A4 page, to read on screen or print; `--size paper` draws them at
the 7-inch width of a two-column figure, with every font and line scaled down to match.

The curves come from data/<library>_<problem>.npz, which the benchmark notebooks write
(`convergence_plots.save_plot_data`) and export_plot_data.py rebuilds from their saved runs.
Only NumPy and matplotlib are needed, so any of the benchmark environments runs it:

    python benchmarks/plots/paper_plots.py               # as PDF
    python benchmarks/plots/paper_plots.py --format png  # quick previews
    python benchmarks/plots/paper_plots.py --xscale log  # log x axes in every column
    python benchmarks/plots/paper_plots.py --size paper  # at the paper's figure width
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

# Each curve: (data file prefix, optimizer name in that file, legend label, color). A curve keeps
# its color in every figure. The Riemannian runs are those of the JAX notebook, which ran them
# in the same session as its Euclidean runs, so their wall-clock times compare directly.
SERIES = {
    "riemannian": ("jax", "Riemannian BFGS", "Riemannian BFGS", COLORS[0]),
    "jax_algebra": ("jax", "Euclidean BFGS (JAX AD, algebra)", "Euclidean BFGS, Cayley algebra", COLORS[1]),
    "jax_clements": ("jax", "Euclidean BFGS (JAX AD)", "Euclidean BFGS, Clements angles", COLORS[2]),
    "piquasso": ("piquasso", "Piquasso", "Piquasso", COLORS[3]),
    "mrmustard": ("mrmustard", "MrMustard", "MrMustard", COLORS[4]),
    "finite_differences": ("qoptcraft", "Euclidean BFGS", "Euclidean BFGS, Clements angles (finite differences)", COLORS[5]),
}
# File name (without extension): the curves it compares.
FIGURES = {"convergence": ("riemannian", "jax_algebra", "jax_clements")}

# Written in a panel in place of a curve whose data is missing (default: "<label>: no data")
NOTES = {("mrmustard", "ghz"): "MrMustard not run:\n> 70 GB of RAM"}

AXES = {"iteration": "Iteration", "time": "Wall-clock time (s)"}
METRICS = {"infidelity": "Infidelity", "converged": "Converged runs"}  # y-axis labels
# The rows, top to bottom: (metric, x axis)
ROWS = (("infidelity", "iteration"), ("infidelity", "time"), ("converged", "iteration"), ("converged", "time"))
BAND = (25, 75)  # percentiles bounding the shaded band
INFID_THRESH = 1e-7  # convergence threshold of the benchmark tables
# x axes of each problem's column: "linear" shows how much longer the slower optimizers take,
# "log" by what factor. GHZ is log: its Clements runs grind on to the iteration cap, ~100 times
# longer than the other optimizers take to settle, whom a linear axis squashes against its left edge.
XSCALES = {"bell": "linear", "noon": "linear", "ghz": "log"}
# A linear x axis ends once every plotted median is within a factor SETTLED_MEDIAN of its final
# value, every band edge within SETTLED_BAND, and every fraction of converged runs within
# SETTLED_CONVERGED of its final value (relative), rather than at the end of the slowest run,
# whose tail would squash the rest. The band edges get a looser factor: the lower one keeps
# creeping down by decades far below the convergence threshold.
SETTLED_MEDIAN = 1.1
SETTLED_BAND = 2.0
SETTLED_CONVERGED = 0.05
X_PAD = 1.25  # a linear x axis runs this far past the last curve to settle, to show it flat

# Page sizes and margins (inches). STYLE is set for the "paper" figure width; a wider figure
# scales every font and line with its width.
SIZES = {"a4": (8.27, 11.69, 0.4), "paper": (7.0, 8.4, 0.0)}
SIZE = "a4"

STYLE = {
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.4,
    "grid.linewidth": 0.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.minor.size": 2.0,
    "ytick.minor.size": 2.0,
    "pdf.fonttype": 42,  # embed TrueType, so the text stays editable and searchable
}
THRESH_WIDTH = 0.8  # line width of the convergence threshold, at the "paper" size


@cache
def curves(library, problem):
    """The curves of data/<library>_<problem>.npz by optimizer name, or {} if it is missing."""
    path = PLOTS / "data" / f"{library}_{problem}.npz"
    return load_plot_data(path) if path.exists() else {}


def _settle(x, y, unsettled):
    """The x from which `unsettled(y, final value of y)` stays false."""
    valid = ~np.isnan(y)
    x, y = x[valid], y[valid]
    away = np.flatnonzero(unsettled(y, y[-1]))
    return x[away[-1] + 1] if away.size else x[0]


def settle_point(x, y, factor):
    """The x from which the positive curve `y` stays within `factor` of its final value."""
    return _settle(x, y, lambda y, final: np.abs(np.log(y / final)) > np.log(factor))


def settle_point_fraction(x, y, tolerance):
    """The x from which the fraction `y` stays within `tolerance` (relative) of its final value."""
    return _settle(x, y, lambda y, final: np.abs(y - final) > tolerance * final)


def plot_panel(ax, problem, keys, metric, axis, xscale):
    """The curves `keys` of `metric` against `axis`: the median infidelity and its interquartile
    band, or the fraction of converged runs.

    Returns:
        The earliest x at which any plotted curve leaves its initial value, the latest x at
        which a plotted curve settles (see `settle_point`), and the last x with data.
    """
    first_move, settled, end, notes = np.inf, 0.0, 0.0, []
    for key in reversed(keys):  # the first curve on top, where curves coincide
        library, name, label, color = SERIES[key]
        data = curves(library, problem).get(name)
        if data is None or f"{metric}_vs_{axis}" not in data:  # files saved before the fraction lack it
            notes.append(NOTES.get((key, problem), f"{label}: no data"))
            continue
        # A log axis cannot show t = 0 (iteration 0), so leave it out; NaN past the last run stays NaN.
        start = 1 if xscale == "log" else 0
        x = data[axis][start:]
        if metric == "infidelity":
            percentiles = list(data["percentiles"])
            infid = np.clip(data[f"infidelity_vs_{axis}"][:, start:], INFID_FLOOR, None)
            low, line, high = (infid[percentiles.index(p)] for p in (BAND[0], 50, BAND[1]))
            ax.fill_between(x, low, high, color=color, alpha=0.18, linewidth=0)
            settled = max(
                settled,
                settle_point(x, line, SETTLED_MEDIAN),
                settle_point(x, low, SETTLED_BAND),
                settle_point(x, high, SETTLED_BAND),
            )
        else:
            line = data[f"converged_vs_{axis}"][start:]
            settled = max(settled, settle_point_fraction(x, line, SETTLED_CONVERGED))
        ax.plot(x, line, color=color)
        moved = np.flatnonzero(line != line[0])
        if moved.size:
            first_move = min(first_move, x[moved[0]])
        end = max(end, x[np.flatnonzero(~np.isnan(line))[-1]])
    if notes:
        ax.text(0.04, 0.05, "\n".join(notes), transform=ax.transAxes, color="0.35", fontsize="small", va="bottom")
    return first_move, settled, end


def plot_figure(keys, xscale=None, size=SIZE):
    """The 4 x 3 grid of the curves `keys`: problems in columns, `ROWS` in rows, on a page of
    `SIZES[size]`. Every x axis is on the scale `xscale` if given, else on its column's `XSCALES`."""
    xscales = {problem: xscale or XSCALES[problem] for problem in PROBLEMS}
    width, height, margin = SIZES[size]
    scale = (width - 2 * margin) / SIZES["paper"][0]
    style = {key: value * scale if key.endswith(("size", "width")) else value for key, value in STYLE.items()}
    with plt.rc_context(style):
        fig = plt.figure(figsize=(width, height), layout="constrained")
        # The panels and legend go in a subfigure laid out inside the margins: a legend of the
        # page itself would sit at the page edge, away from the space reserved for it.
        fig.get_layout_engine().set(rect=(margin / width, margin / height, 1 - 2 * margin / width, 1 - 2 * margin / height))
        content = fig.subfigures()
        axes = content.subplots(len(ROWS), len(PROBLEMS))
        extents = {}  # x extent of the panels of a column against the same axis: (first move, settled, end)
        for i, (metric, axis) in enumerate(ROWS):
            first_row = [row_metric for row_metric, _ in ROWS].index(metric)  # the first row of this metric
            for j, problem in enumerate(PROBLEMS):
                ax = axes[i, j]
                first_move, settled, end = plot_panel(ax, problem, keys, metric, axis, xscales[problem])
                previous = extents.get((axis, j), (np.inf, 0.0, 0.0))
                extents[axis, j] = (min(previous[0], first_move), max(previous[1], settled), max(previous[2], end))
                ax.set(xscale=xscales[problem], xlabel=AXES[axis])
                if metric == "infidelity":
                    # Every infidelity panel shares one log y axis, labeled on the left column only.
                    ax.set_yscale("log")
                    if (i, j) != (first_row, 0):
                        ax.sharey(axes[first_row, 0])
                    ax.tick_params(labelleft=j == 0)
                    ax.axhline(INFID_THRESH, color="0.55", linewidth=THRESH_WIDTH * scale, zorder=0)
                else:
                    # The fractions converged differ by problem, so each column has its own y axis.
                    if i != first_row:
                        ax.sharey(axes[first_row, j])
                    ax.yaxis.set_major_formatter(lambda fraction, _: f"{100 * fraction:g}%")  # 2.5%, 10%
                ax.grid(True, which="major", color="0.92")
                ax.set_axisbelow(True)
                ax.set_title(f"({'abcdefghijklmnopqrstuvwxyz'[i * len(PROBLEMS) + j]})", loc="left", fontweight="bold")
            axes[i, 0].set_ylabel(METRICS[metric])
        for i, (metric, axis) in enumerate(ROWS):
            for j, problem in enumerate(PROBLEMS):
                if metric == "converged":
                    axes[i, j].set_ylim(bottom=0)  # after every row has plotted, so the top fits both
                first_move, settled, end = extents[axis, j]
                if xscales[problem] == "linear" and settled > 0:
                    axes[i, j].set_xlim(0, min(X_PAD * settled, end))
                elif xscales[problem] == "log" and axis == "time" and np.isfinite(first_move):
                    # Start at the decade of the first iterate that moves a curve: before it there is
                    # only the initial point.
                    axes[i, j].set_xlim(left=10 ** np.floor(np.log10(first_move)))
        for j, problem in enumerate(PROBLEMS):
            axes[0, j].set_title(PROBLEMS[problem])

        # Each legend entry overlays the median line on a swatch of its band.
        handles = [
            (Patch(color=SERIES[key][3], alpha=0.18, linewidth=0), Line2D([], [], color=SERIES[key][3]))
            for key in keys
        ]
        labels = [SERIES[key][2] for key in keys]
        content.legend(handles, labels, loc="outside upper center", ncol=len(keys), frameon=False)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--format", default="pdf", help="file format of the figures (default: pdf)")
    parser.add_argument(
        "--xscale",
        choices=("linear", "log"),
        help="scale of every x axis (default: per problem, " + ", ".join(f"{p} {s}" for p, s in XSCALES.items()) + ")",
    )
    parser.add_argument("--size", default=SIZE, choices=list(SIZES), help=f"figure size (default: {SIZE})")
    args = parser.parse_args()
    for name, keys in FIGURES.items():
        path = PLOTS / f"{name}.{args.format}"
        plot_figure(keys, args.xscale, args.size).savefig(path, dpi=300)
        print(f"wrote {path.relative_to(PLOTS.parents[1])}")


if __name__ == "__main__":
    main()
