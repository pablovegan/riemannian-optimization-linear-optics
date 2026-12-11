"""Convergence plots for the optimizer benchmark notebooks.

An optimizer run is traced by storing every iterate in `result.point_array` and the
wall-clock time at which it was reached in `result.time_array` (seconds since the run
started, initial point first). `add_infidelities` scores those iterates with a qoptcraft
problem, so every library is measured with the same infidelity (and, for heralded
problems, the same success probability); `plot_convergence_grid` draws, for each
optimizer, the median across runs and its interquartile band against both iteration
number and wall-clock time.

`save_plot_data` condenses those runs into percentile curves on fixed grids, plus the fraction
of runs that meet the benchmark table's convergence criterion, small enough to keep next to
the paper figures (`benchmarks/plots/`), which `load_plot_data` reads back.
"""

from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INFID_FLOOR = 1e-16  # rounding can push 1 - fidelity to zero or below, which a log axis cannot show

# Grids of save_plot_data: t = 0, then log-spaced times from TIME_START (s) to the slowest run's end;
# iteration 0, then log-spaced iterations up to the longest run.
PERCENTILES = (10, 25, 50, 75, 90)
GRID_POINTS = 500
TIME_START = 1e-5

# metric name: (run attribute holding its value at every iterate, axis label, axis scale)
METRICS = {
    "infidelity": ("infid_array", "Infidelity", "log"),
    "prob": ("prob_array", "Success probability", "linear"),
}


def add_infidelities(result, problem, to_unitary=lambda point: point):
    """Replace the iterates in `result.point_array` by their scores.

    Stores the infidelity of every iterate in `result.infid_array` and, when `problem`
    is heralded, its success (herald) probability in `result.prob_array` (`None`
    otherwise). The iterates are dropped afterwards: keeping every point of thousands of
    runs would exhaust the memory. Evaluating after the run, rather than inside it,
    keeps the scoring out of the timed loop.

    Args:
        result: a run whose `point_array` holds its iterates.
        problem: the qoptcraft problem that scores them.
        to_unitary: maps an iterate to the interferometer unitary, for optimizers that
            iterate over circuit parameters instead.

    Returns:
        `result` itself, for use inside list comprehensions.
    """
    herald_prob = getattr(problem, "herald_prob", None)
    infids, probs = [], []
    for point in result.point_array:
        problem.update(to_unitary(point))
        infids.append(1 - problem.fidelity())
        if herald_prob is not None:
            probs.append(herald_prob())
    result.infid_array = np.array(infids)
    result.prob_array = np.array(probs) if herald_prob is not None else None
    result.point_array = None
    return result


def traced_minimize(optimizer, cost_fun, init_point):
    """`optimizer.minimize` for qoptcraft's optimizers, with `time_array` and the scores
    of `add_infidelities`.

    Works with the Riemannian optimizers, whose callback receives their intermediate
    result, and with `EuclideanOptimizer`, whose (scipy) callback receives the parameter
    vector. The callback only stores each iterate and its timestamp.
    """
    iterates, times = [init_point], [0.0]

    def callback(state):
        if getattr(state, "iterations", None) == 0:
            return  # the Riemannian optimizers also report the initial point
        times.append(perf_counter() - t0)
        iterates.append(state.point if hasattr(state, "point") else state.copy())

    t0 = perf_counter()
    result = optimizer.minimize(cost_fun, init_point, verbose=False, callback=callback)
    result.point_array, result.time_array = iterates, np.array(times)
    return add_infidelities(result, cost_fun.problem, getattr(optimizer, "parametrize", lambda p: p))


def runs_reaching_prob(all_results, problem, prob_min, prob_max=1.0, infid_thresh=1e-7):
    """The runs of each optimizer that converged to a success probability in (`prob_min`, `prob_max`].

    As in the benchmark table, a run converged when the infidelity of its final point is
    below `infid_thresh`; its success probability is the herald probability of that point.
    Use it to plot separately the runs that end in different local optima.

    Args:
        all_results: dict mapping an optimizer name to its list of runs.
        problem: the heralded qoptcraft problem that scores the final points.
        prob_min: the success probability must exceed it.
        prob_max: the success probability must not exceed it.
        infid_thresh: maximum final infidelity.

    Returns:
        A dict with the same keys as `all_results`, each holding the selected runs.
    """

    def reaches(result):
        problem.update(result.point)
        return 1 - problem.fidelity() < infid_thresh and prob_min < problem.herald_prob() <= prob_max

    return {name: [run for run in runs if reaches(run)] for name, runs in all_results.items()}


def _latest_values(xs, ys, grid):
    """Each run's latest value at every grid point, one row per run.

    A run that has stopped keeps its final value, so every run counts at every point.
    """
    return np.array([y[np.searchsorted(x, grid, side="right") - 1] for x, y in zip(xs, ys)])


def _quartiles(xs, ys, grid, floor=None):
    """Quartiles across runs of each run's latest value at every grid point.

    A run that has stopped keeps its final value, so every run counts at every point.
    Values are clipped from below at `floor`, if given.
    """
    curves = _latest_values(xs, ys, grid)
    if floor is not None:
        curves = np.clip(curves, floor, None)
    return np.percentile(curves, [25, 50, 75], axis=0)


def _plot_bands(ax, xs, ys, color, label, floor=None, n_points=300):
    """Median line and interquartile band on an evenly spaced grid of the x axis."""
    grid = np.linspace(0, max(x[-1] for x in xs), n_points)
    q25, median, q75 = _quartiles(xs, ys, grid, floor)
    ax.fill_between(grid, q25, q75, color=color, alpha=0.2, linewidth=0)
    ax.plot(grid, median, color=color, linewidth=2, label=label)


def plot_convergence_grid(
    rows, row_titles=None, title=None, infid_thresh=1e-7, prob_thresh=None, show_counts=False
):
    """One row of panels per entry of `rows`: a metric against iteration number (left) and
    against wall-clock time (right).

    Each optimizer gets its median across all the runs of the row (converged or not) as
    a line and the 25th-75th percentile range as a shaded band. Infidelity axes are
    logarithmic, since infidelities span orders of magnitude; success-probability axes
    are linear, and so are the iteration and time axes. The panels of a column share
    their x axis, and rows of the same metric share their y axis.

    Args:
        rows: list of `(all_results, metric)` pairs. `all_results` maps an optimizer name
            to its list of runs, each with `time_array` and the metric's array (see
            `add_infidelities`); `metric` is "infidelity" or "prob" (success probability).
        row_titles: optional title for each row.
        title: optional figure title.
        infid_thresh: convergence threshold of the benchmark table, drawn as a dashed
            line on the infidelity rows.
        prob_thresh: success-probability threshold of the benchmark table, drawn as a
            dashed line on the success-probability rows, if given.
        show_counts: add each optimizer's number of runs to its legend entry, with a
            legend on every row; for rows that hold different subsets of the runs (see
            `runs_reaching_prob`). Otherwise only the first row has a legend.

    Returns:
        The matplotlib figure.
    """
    fig, axes = plt.subplots(
        len(rows), 2, figsize=(11, 0.5 + 3.5 * len(rows)), sharex="col", squeeze=False, layout="constrained"
    )
    first_axes_of_metric = {}
    for i, ((ax_iter, ax_time), (all_results, metric)) in enumerate(zip(axes, rows)):
        attr, ylabel, yscale = METRICS[metric]
        floor = INFID_FLOOR if yscale == "log" else None
        for color, (name, results) in zip(COLORS, all_results.items()):
            if not results:
                continue  # no run of this optimizer belongs to the row
            ys = [getattr(r, attr, None) for r in results]
            if any(y is None for y in ys):
                raise ValueError(
                    f"Runs of {name!r} have no {attr}: they were scored before it was recorded, "
                    "or by a problem without one (see add_infidelities)."
                )
            label = f"{name} ({len(results)} runs)" if show_counts else name
            _plot_bands(ax_iter, [np.arange(len(y)) for y in ys], ys, color, label, floor)
            _plot_bands(ax_time, [r.time_array for r in results], ys, color, label, floor)

        reference = first_axes_of_metric.setdefault(metric, ax_iter)
        thresh = infid_thresh if metric == "infidelity" else prob_thresh
        for ax in (ax_iter, ax_time):
            if ax is not reference:
                ax.sharey(reference)
            ax.set(yscale=yscale)
            if metric == "prob":
                ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            if thresh is not None:
                ax.axhline(thresh, color="0.4", linestyle="--", linewidth=1)
            ax.grid(True, which="major", color="0.9")
        ax_iter.set(ylabel=ylabel)
        ax_time.tick_params(labelleft=False)
        if row_titles is not None:
            ax_iter.set_title(row_titles[i], loc="left")
        if show_counts or i == 0:
            ax_iter.legend(frameon=False)

    axes[-1, 0].set(xlabel="Iteration")
    axes[-1, 1].set(xlabel="Wall-clock time (s)")
    if title is not None:
        fig.suptitle(title)
    return fig


def plot_convergence(all_results, infid_thresh=1e-7, title=None):
    """Infidelity against iteration number and against wall-clock time, in a single row.

    See `plot_convergence_grid`, which also plots the success probability and several
    sets of runs.

    Args:
        all_results: dict mapping an optimizer name to its list of runs, each with
            `infid_array` and `time_array` (see `add_infidelities`).
        infid_thresh: convergence threshold of the benchmark table, drawn as a dashed line.
        title: optional figure title.

    Returns:
        The matplotlib figure.
    """
    return plot_convergence_grid([(all_results, "infidelity")], title=title, infid_thresh=infid_thresh)


def plot_data(all_results, prob_thresh, infid_thresh=1e-7, percentiles=PERCENTILES, n_points=GRID_POINTS):
    """Percentiles across runs of every metric in `METRICS`, and the fraction of runs that
    have converged, against wall-clock time and against iteration number.

    Every optimizer is sampled on the same two grids: t = 0 followed by `n_points` times
    log-spaced from `TIME_START` to the end of the slowest run, and iteration 0 followed by
    up to `n_points` log-spaced iteration numbers up to the longest run. As in
    `plot_convergence_grid`, every run counts at every grid point, a stopped run with its
    final value. Past the last iterate of an optimizer's slowest (or longest) run its
    curves are NaN, so plotted lines end there.

    A run counts as converged at a grid point when its latest iterate meets the criterion of
    `results_table.benchmarks_table`: success probability above `prob_thresh` and infidelity
    below `infid_thresh`. The fraction therefore ends at the table's "Converged (%)". Runs
    without a success probability (problems without heralds) need only the infidelity.

    Args:
        all_results: dict mapping an optimizer name to its list of runs, each with
            `time_array`, `infid_array` and `prob_array` (see `add_infidelities`).
        prob_thresh: minimum success probability of a converged run, as in the benchmark table.
        infid_thresh: maximum infidelity of a converged run.
        percentiles: the percentiles across runs to store.
        n_points: number of log-spaced points of each grid.

    Returns:
        A dict of arrays for `np.savez`: `optimizers` (names), `n_runs`, `percentiles`,
        `prob_thresh`, `infid_thresh`, the grids `time` and `iteration`, for every metric and
        grid an array of shape (optimizers, percentiles, grid points) under
        `<metric>_vs_<grid>`, e.g. `infidelity_vs_time`, and for every grid the fraction of
        converged runs, of shape (optimizers, grid points), under `converged_vs_<grid>`. A
        metric the runs lack (the success probability of problems without heralds) is NaN.
    """
    names = list(all_results)
    runs = [run for name in names for run in all_results[name]]
    if any(getattr(run, "time_array", None) is None for run in runs):
        raise ValueError("Every run needs a time_array: trace the runs (see traced_minimize).")

    time_grid = np.concatenate([[0.0], np.geomspace(TIME_START, max(r.time_array[-1] for r in runs), n_points)])
    last_iteration = max(len(r.time_array) for r in runs) - 1
    iteration_grid = np.unique(np.rint(np.geomspace(1, max(last_iteration, 1), n_points)).astype(int))
    iteration_grid = np.concatenate([[0], iteration_grid])

    data = {
        "optimizers": np.array(names),
        "n_runs": np.array([len(all_results[name]) for name in names]),
        "percentiles": np.array(percentiles, dtype=float),
        "prob_thresh": np.array(prob_thresh, dtype=float),
        "infid_thresh": np.array(infid_thresh, dtype=float),
        "time": time_grid,
        "iteration": iteration_grid,
    }
    for axis, grid in (("time", time_grid), ("iteration", iteration_grid)):
        curves = {metric: np.full((len(names), len(percentiles), len(grid)), np.nan) for metric in METRICS}
        converged = np.full((len(names), len(grid)), np.nan)
        for k, name in enumerate(names):
            xs = [r.time_array if axis == "time" else np.arange(len(r.time_array)) for r in all_results[name]]
            past_end = grid > max(x[-1] for x in xs)
            latest = {}  # each run's latest value at every grid point, by metric
            for metric, (attr, _, _) in METRICS.items():
                ys = [getattr(run, attr, None) for run in all_results[name]]
                if any(y is None for y in ys):
                    continue
                latest[metric] = _latest_values(xs, ys, grid)
                curves[metric][k] = np.percentile(latest[metric], percentiles, axis=0)
                curves[metric][k][:, past_end] = np.nan
            if "infidelity" in latest:
                met = latest["infidelity"] < infid_thresh
                if "prob" in latest:
                    met &= latest["prob"] > prob_thresh
                converged[k] = met.mean(axis=0)
                converged[k][past_end] = np.nan
        data |= {f"{metric}_vs_{axis}": curves[metric] for metric in METRICS}
        data[f"converged_vs_{axis}"] = converged
    return data


def save_plot_data(all_results, path, prob_thresh, **kwargs):
    """Save the curves of `plot_data` (which takes `prob_thresh` and the keyword arguments)
    to an `.npz` file, for `load_plot_data`. Only NumPy is needed to read it back."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **plot_data(all_results, prob_thresh, **kwargs))


def load_plot_data(path):
    """Load the curves saved by `save_plot_data`.

    Returns:
        A dict mapping each optimizer name to a dict with its number of runs (`n_runs`),
        the `percentiles`, the grids `time` and `iteration`, one array of shape
        (percentiles, grid points) per metric and grid, e.g. `infidelity_vs_time`, and the
        fraction of converged runs per grid, e.g. `converged_vs_time`, with the thresholds
        `prob_thresh` and `infid_thresh` that define it. Files saved before the fraction was
        added have neither.
    """
    with np.load(path) as file:
        data = dict(file)
    shared_keys = ("percentiles", "time", "iteration", "prob_thresh", "infid_thresh")
    shared = {key: data[key] for key in shared_keys if key in data}
    curve_keys = [key for key in data if "_vs_" in key]
    return {
        str(name): shared | {"n_runs": int(data["n_runs"][k])} | {key: data[key][k] for key in curve_keys}
        for k, name in enumerate(data["optimizers"])
    }
