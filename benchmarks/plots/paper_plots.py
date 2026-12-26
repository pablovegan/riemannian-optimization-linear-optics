"""Convergence figures of the paper (Figs. 3, 5 and 6), drawn from the curves in data/.

Each figure is a grid whose columns are the Bell, NOON and GHZ state preparations and whose rows,
listed in `FIGURES`, each show a metric against iteration number or wall-clock time. Every run
(one per Haar-random initialization) counts at every point, a run that has stopped with its final
iterate, and a curve stops at the end of its optimizer's slowest (or longest) run.

- convergence.pdf (Fig. 3, 2 x 3): the fraction of runs whose latest iterate meets the benchmark
  tables' convergence criterion (infidelity below 1e-7, success probability within 1% of the
  optimum), against iteration and against time. The curves end at the table's "Converged (%)". A
  run can meet the criterion and leave it again, so a curve can fall: MrMustard's AdaBelief, at
  its constant step size, keeps knocking its converged runs back over 1e-7, and more so as it runs
  on, so its NOON curve peaks at 59% near iteration 6700 and ends at 51%. It compares
  QOptCraft's Riemannian BFGS (analytic gradient), scipy's BFGS over the Clements angles and
  over the algebra coordinates of U = expm(iH) with JAX autodiff gradients, scipy's BFGS over the
  Clements angles with Piquasso's (JAX) gradients, and MrMustard's Riemannian AdaBelief (its
  default optimizer, at its default step size 0.001), over 10^4 runs per problem (QOptCraft,
  JAX) or 10^3 (Piquasso, MrMustard).
- convergence_optimizers.pdf (Fig. 5, 2 x 3): as convergence.pdf, for QOptCraft's Riemannian
  optimizers: BFGS, L-BFGS, Adam, Nesterov accelerated gradient descent and gradient descent
  with an Armijo line search, stopped by the same rules, all from the same 10^4 initial points
  (qoptcraft_optimizer_comparison.ipynb).
- convergence_infidelity.pdf (Fig. 6, 2 x 3): for the first three, the infidelity and the success
  probability against time, each as the median across all runs and the interquartile band: the
  optimization dynamics and their run-to-run spread. Each metric is summarized on its own, so the
  median probability need not be that of the run with the median infidelity. Where fewer than
  half of the runs converge (GHZ), the median and band follow runs stuck in other local optima.

The x axes are log: the optimizers take from milliseconds (QOptCraft) to minutes (MrMustard) and
from tens to tens of thousands of iterations, so a linear axis would squash the faster ones
against its left edge. Each curve has its own color, none of which colorblind readers confuse
with another, and its own line style, which tells the curves apart in grayscale. Where curves
coincide, the curve listed first is drawn on top.

The figures are drawn to fill an A4 page between 0.4-inch margins, to read on screen or print,
and saved cropped to their content; `--size paper` draws them at the 7-inch width of a two-column
figure, with every font and line scaled down to match.

The curves come from data/<library>_<problem>.npz, which the benchmark notebooks write
(`convergence_plots.save_plot_data`) and export_plot_data.py rebuilds from their saved runs.
Only NumPy and matplotlib are needed, so any of the benchmark environments runs it:

    python benchmarks/plots/paper_plots.py               # as PDF
    python benchmarks/plots/paper_plots.py --format png  # quick previews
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
from matplotlib.ticker import LogLocator, MultipleLocator  # noqa: E402

PLOTS = Path(__file__).resolve().parent
sys.path.insert(0, str(PLOTS.parent))

from convergence_plots import INFID_FLOOR, load_plot_data  # noqa: E402

PROBLEMS = {"bell": "Bell", "noon": "NOON", "ghz": "GHZ"}

# Each curve: (data file prefix, optimizer name in that file, legend label, color, line style).
# A curve keeps its color and style in every figure. Every pair of colors is at least 16 apart
# (OKLab Delta E x 100) with normal vision and 9 under simulated deuteranopia, protanopia and
# tritanopia: the first three are convergence_plots.COLORS[0, 2, 3], the vermillion is
# Okabe-Ito's, and the magenta a darker step of COLORS[4], which is too close to the vermillion.
SERIES = {
    "riemannian": ("qoptcraft", "Riemannian BFGS", "Riemannian BFGS (QOptCraft)", "#2a78d6", "-"),
    "jax_clements": ("jax", "Euclidean BFGS (JAX AD)", "BFGS, Clements angles (JAX)", "#1baf7a", "--"),
    "jax_exp": ("jax", "Euclidean BFGS (JAX AD, exponential)", "BFGS, exponential algebra (JAX)", "#eda100", "-."),
    "piquasso": ("piquasso", "Piquasso", "BFGS, Clements angles (Piquasso)", "#d55e00", ":"),
    "mrmustard": ("mrmustard", "MrMustard", "Riemannian AdaBelief (MrMustard)", "#a2397a", (0, (5, 1.5, 1, 1.5, 1, 1.5))),
    # QOptCraft's Riemannian optimizers (qoptcraft_optimizer_comparison.ipynb), with the same five
    # colors and styles in the same order: BFGS keeps the color of QOptCraft's BFGS above.
    "opt_bfgs": ("qoptcraft_optimizers", "Riemannian BFGS", "BFGS", "#2a78d6", "-"),
    "opt_lbfgs": ("qoptcraft_optimizers", "Riemannian L-BFGS", "L-BFGS", "#1baf7a", "--"),
    "opt_adam": ("qoptcraft_optimizers", "Riemannian Adam", "Adam", "#eda100", "-."),
    "opt_nag": ("qoptcraft_optimizers", "Riemannian NAG", "Nesterov accelerated GD", "#d55e00", ":"),
    "opt_gd": ("qoptcraft_optimizers", "Riemannian GD", "Gradient descent", "#a2397a", (0, (5, 1.5, 1, 1.5, 1, 1.5))),
}
# File name (without extension): the curves it compares, its rows, top to bottom, each a
# (metric, x axis) pair, and which runs a curve of a run metric (every metric but "converged")
# follows, a key of STATISTICS.
FIGURES = {
    "convergence": (
        ("riemannian", "jax_clements", "jax_exp", "piquasso", "mrmustard"),
        (("converged", "iteration"), ("converged", "time")),
        None,
    ),
    "convergence_optimizers": (
        ("opt_bfgs", "opt_lbfgs", "opt_adam", "opt_nag", "opt_gd"),
        (("converged", "iteration"), ("converged", "time")),
        None,
    ),
    "convergence_infidelity": (
        ("riemannian", "jax_clements", "jax_exp"),
        (("infidelity", "time"), ("prob", "time")),
        "quartiles",
    ),
}
# Which runs a curve of a run metric follows: the legend title that says so. "quartiles": the
# median across all runs, over the interquartile band.
STATISTICS = {"quartiles": "Median and interquartile range across all runs"}
BAND = (25, 75)  # percentiles bounding the band of "quartiles"
BAND_ALPHA = 0.15

# Written in a column's top panel in place of a curve whose data is missing (default: "<label>: no data")
NOTES = {("mrmustard", "ghz"): "MrMustard not run:\n> 70 GB of RAM"}

AXES = {"iteration": "Iteration", "time": "Wall-clock time (s)"}
# metric: (y-axis label, y scale). "converged" is the fraction of converged runs; the others are
# run metrics, summarized across runs as the figure's STATISTICS says. A log metric has one y axis
# across the figure; a linear one is a percentage, which differs by problem, with one y axis per
# column.
METRICS = {
    "converged": ("Optimal seeds", "linear"),
    "infidelity": ("Infidelity", "log"),
    "prob": ("Success probability", "linear"),
}
# The convergence criterion, infidelity below infid_thresh and success probability above
# prob_thresh, on each metric (a grey line), from a curve's data.
THRESHOLDS = {
    "infidelity": lambda data: data["infid_thresh"],
    "prob": lambda data: data["prob_thresh"],
}
# y limits of a metric's panel by (metric, problem, statistic), where they differ from the data's
# range (None: the data's). On GHZ, the interquartile band of the success probability starts at
# the random initial points' ~1.4%, and the median ends near 0.
YLIMITS = {("prob", "ghz", "quartiles"): (0, None)}
LEGEND_COLUMNS = 3
EVERY_DECADE = 100  # a log axis's maximum number of major ticks: more than any of its decades
# A log x axis starts at a decade at least this many decades before the first x that moves a
# curve, so that no curve rises from the panel's left edge
LEFT_MARGIN = 0.1
# Spacing of the labels of the fraction of optimal seeds, by problem: at most 17% of the GHZ runs
# converge, of which a spacing of 10% would label only 0% and 10%
SEEDS_TICK = {"bell": 0.10, "noon": 0.10, "ghz": 0.025}
# Spacing of the success-probability labels by (problem, statistic), where matplotlib's choice is
# too coarse to read the curves' end values off
PROB_TICK = {("bell", "quartiles"): 0.01, ("ghz", "quartiles"): 0.0025}
# A log metric's labels every this many decades (default: matplotlib's choice)
LOG_TICK_DECADES = {"infidelity": 2}

# Page widths and margins (inches). At the "paper" width a figure is ROW_HEIGHT tall per row plus
# HEADER_HEIGHT for its legend and titles; STYLE is set for that width, and a wider figure scales
# every font and line, and its height, with its width.
SIZES = {"a4": (8.27, 0.4), "paper": (7.0, 0.0)}
SIZE = "a4"
ROW_HEIGHT = 2.0
HEADER_HEIGHT = 0.5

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
THRESH_WIDTH = 0.8  # line width of the convergence thresholds, at the "paper" size
THRESH_COLOR = "0.55"
THRESH_LABEL = "Optimality threshold"


@cache
def curves(library, problem):
    """The curves of data/<library>_<problem>.npz by optimizer name, or {} if it is missing."""
    path = PLOTS / "data" / f"{library}_{problem}.npz"
    return load_plot_data(path) if path.exists() else {}


def plot_panel(ax, problem, keys, metric, axis):
    """The curves `keys` of `metric` against `axis`: the fraction of converged runs, or the runs'
    `metric` as the median across all runs over the interquartile band.

    Returns:
        The earliest x at which a plotted curve leaves its initial value, the notes on the curves
        whose data is missing (see `NOTES`), and the convergence thresholds of the plotted data.
    """
    first_move, notes, thresholds = np.inf, [], set()
    for key in reversed(keys):  # the first curve on top, where curves coincide
        library, name, label, color, linestyle = SERIES[key]
        data = curves(library, problem).get(name)
        entry = f"{metric}_vs_{axis}"
        # Missing in files saved before the curve was added, NaN where the runs lack the axis
        if data is None or entry not in data or np.isnan(data[entry]).all():
            notes.append(NOTES.get((key, problem), f"{label}: no data"))
            continue
        # A log axis cannot show t = 0 (iteration 0), so leave it out; NaN past the last run stays NaN.
        x, line = data[axis][1:], data[entry][..., 1:]
        if METRICS[metric][1] == "log":
            line = np.clip(line, INFID_FLOOR, None)
        if line.ndim == 2:  # percentiles across runs: the median over the interquartile band
            percentiles = list(data["percentiles"])
            low, line, high = (line[percentiles.index(p)] for p in (BAND[0], 50, BAND[1]))
            ax.fill_between(x, low, high, color=color, alpha=BAND_ALPHA, linewidth=0)
        ax.plot(x, line, color=color, linestyle=linestyle)
        moved = np.flatnonzero((line != line[0]) & ~np.isnan(line))
        if moved.size:
            first_move = min(first_move, x[moved[0]])
        if metric in THRESHOLDS and {"prob_thresh", "infid_thresh"} <= data.keys():  # not in older files
            thresholds.add(float(THRESHOLDS[metric](data)))
    return first_move, notes, thresholds


def row_major(items, ncol):
    """`items` reordered so that matplotlib's legend, which fills columns first, reads by rows."""
    nrow = -(-len(items) // ncol)
    return [items[r * ncol + c] for c in range(ncol) for r in range(nrow) if r * ncol + c < len(items)]


def plot_figure(keys, rows, statistic, size=SIZE):
    """The grid of the curves `keys`: problems in columns, `rows` ((metric, x axis) pairs) in rows,
    every x axis on a log scale, run metrics summarized as `statistic` says (see `STATISTICS`), at
    the width of `SIZES[size]`."""
    width, margin = SIZES[size]
    scale = (width - 2 * margin) / SIZES["paper"][0]
    height = 2 * margin + scale * (HEADER_HEIGHT + ROW_HEIGHT * len(rows))
    style = {key: value * scale if key.endswith(("size", "width")) else value for key, value in STYLE.items()}
    with plt.rc_context(style):
        fig = plt.figure(figsize=(width, height), layout="constrained")
        # The panels and legend go in a subfigure laid out inside the margins: a legend of the
        # page itself would sit at the page edge, away from the space reserved for it.
        fig.get_layout_engine().set(rect=(margin / width, margin / height, 1 - 2 * margin / width, 1 - 2 * margin / height))
        content = fig.subfigures()
        axes = content.subplots(len(rows), len(PROBLEMS), squeeze=False)
        shared_x, shared_y, has_thresholds = {}, {}, False
        first_moves = {}  # the first x that moves a curve, over the panels of a column against the same axis
        for i, (metric, axis) in enumerate(rows):
            ylabel, yscale = METRICS[metric]
            # The panels of a column against the same x axis share it, labeled under the last of them.
            last = i == len(rows) - 1 or rows[i + 1][1] != axis
            for j, problem in enumerate(PROBLEMS):
                ax = axes[i, j]
                first_move, notes, thresholds = plot_panel(ax, problem, keys, metric, axis)
                first_moves[axis, j] = min(first_moves.get((axis, j), np.inf), first_move)
                for value in thresholds:
                    ax.axhline(value, color=THRESH_COLOR, linewidth=THRESH_WIDTH * scale, zorder=0)
                has_thresholds |= bool(thresholds)
                if notes and i == 0:  # once per column, in its top panel
                    # As the title of an empty legend, which matplotlib places where it hides the least data
                    note = ax.legend([], [], title="\n".join(notes), loc="best", frameon=False, title_fontproperties={"size": "small"})
                    note.get_title().set_color("0.35")
                ax.set(xscale="log", yscale=yscale)
                reference = shared_x.setdefault((axis, j), ax)
                if reference is not ax:
                    ax.sharex(reference)
                # A label at every decade: by default matplotlib labels every other one once the
                # decades outnumber what it guesses the panel width fits.
                ax.xaxis.set_major_locator(LogLocator(numticks=EVERY_DECADE))
                ax.set_xlabel(AXES[axis] if last else "")
                ax.tick_params(labelbottom=last)
                reference = shared_y.setdefault(metric if yscale == "log" else (metric, j), ax)
                if reference is not ax:
                    ax.sharey(reference)
                if yscale == "log":
                    ax.tick_params(labelleft=j == 0)
                    if metric in LOG_TICK_DECADES:
                        base = 10.0 ** LOG_TICK_DECADES[metric]
                        ax.yaxis.set_major_locator(LogLocator(base=base, numticks=EVERY_DECADE))
                else:
                    ax.yaxis.set_major_formatter(lambda fraction, _: f"{100 * fraction:g}%")  # 2.5%, 10%
                    if metric == "converged":  # the same spacing in every figure, not what each range suggests
                        ax.yaxis.set_major_locator(MultipleLocator(SEEDS_TICK[problem]))
                    elif metric == "prob" and (problem, statistic) in PROB_TICK:
                        ax.yaxis.set_major_locator(MultipleLocator(PROB_TICK[problem, statistic]))
                ax.grid(True, which="major", color="0.92")
                ax.set_axisbelow(True)
                ax.set_title(f"({'abcdefghijklmnopqrstuvwxyz'[i * len(PROBLEMS) + j]})", loc="left", fontweight="bold")
            axes[i, 0].set_ylabel(ylabel)
        for i, (metric, axis) in enumerate(rows):
            for j, problem in enumerate(PROBLEMS):
                if (metric, problem, statistic) in YLIMITS:
                    axes[i, j].set_ylim(*YLIMITS[metric, problem, statistic])
                elif metric == "converged":  # a fraction of the runs, from 0
                    axes[i, j].set_ylim(bottom=0)  # after every row has plotted, so the top fits all
                first_move = first_moves[axis, j]
                if np.isfinite(first_move):
                    # Start at the decade of the first iterate that moves a curve (before it every
                    # curve is at its initial value), or the one below if that is within LEFT_MARGIN.
                    axes[i, j].set_xlim(left=10 ** np.floor(np.log10(first_move) - LEFT_MARGIN))
        for j, problem in enumerate(PROBLEMS):
            axes[0, j].set_title(PROBLEMS[problem])

        # A curve of run metrics has a legend title saying which runs it follows; with bands, each
        # entry overlays the median line on a swatch of its band.
        title = None if all(metric == "converged" for metric, _ in rows) else STATISTICS[statistic]
        handles = []
        for key in keys:
            line = Line2D([], [], color=SERIES[key][3], linestyle=SERIES[key][4])
            banded = title is not None and statistic == "quartiles"
            handles.append((Patch(color=SERIES[key][3], alpha=BAND_ALPHA, linewidth=0), line) if banded else line)
        labels = [SERIES[key][2] for key in keys]
        if has_thresholds:
            handles.append(Line2D([], [], color=THRESH_COLOR, linewidth=THRESH_WIDTH * scale))
            labels.append(THRESH_LABEL)
        content.legend(
            row_major(handles, LEGEND_COLUMNS),
            row_major(labels, LEGEND_COLUMNS),
            loc="outside upper center",
            ncol=LEGEND_COLUMNS,
            frameon=False,
            handlelength=3.5,  # long enough to show each line style's pattern
            title=title,
        )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--format", default="pdf", help="file format of the figures (default: pdf)")
    parser.add_argument("--size", default=SIZE, choices=list(SIZES), help=f"figure size (default: {SIZE})")
    args = parser.parse_args()
    for name, (keys, rows, statistic) in FIGURES.items():
        path = PLOTS / f"{name}.{args.format}"
        plot_figure(keys, rows, statistic, args.size).savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02)
        print(f"wrote {path.relative_to(PLOTS.parents[1])}")


if __name__ == "__main__":
    main()
