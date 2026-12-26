"""Convergence plots for the optimizer benchmark notebooks.

An optimizer run is traced by storing every iterate in `result.point_array` and the
wall-clock time at which it was reached in `result.time_array` (seconds since the run
started, initial point first); `traced_minimize` can keep only log-spaced iterates of long
runs, numbered in `result.iteration_array`, and `traced_runs` runs it from many seeded starts
in parallel processes. `add_infidelities` scores those iterates with a qoptcraft
problem, so every library is measured with the same infidelity (and, for heralded
problems, the same success probability); `plot_convergence_grid` draws, for each
optimizer, the median across runs and its interquartile band against both iteration
number and wall-clock time. It can also draw the cost each optimizer minimizes, which
`costs_from_scores` rebuilds from those scores.

`save_plot_data` condenses those runs into percentile curves on fixed grids (including the cost
plus 1, from their scores), the median of each metric over the runs with the lowest cost, plus
the fraction of runs whose latest iterate meets the benchmark table's convergence criterion, small enough to keep next to the paper figures (`benchmarks/plots/`),
which `load_plot_data` reads back.
"""

import math
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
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
# (alpha, beta) of the cost every benchmark minimizes, L = -P^alpha * F^beta: the defaults of
# qoptcraft's StanisicCost, which the JAX, Piquasso and MrMustard costs share
COST_EXPONENTS = (1e-3, 4)
# save_plot_data also follows the best runs: at each grid point, this fraction of the runs, those
# with the lowest cost
BEST_FRACTION = 0.1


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


def traced_minimize(optimizer, cost_fun, init_point, max_gap=None):
    """`optimizer.minimize` for qoptcraft's optimizers, with `time_array` and the scores
    of `add_infidelities`.

    Works with the Riemannian optimizers, whose callback receives their intermediate
    result, and with `JaxEuclideanOptimizer`, whose (scipy) callback receives the parameter
    vector. The callback only stores each iterate and its timestamp and, for the Riemannian
    optimizers, which count them, the cost evaluations made by then in `eval_array` (the
    initial point's included).

    First-order optimizers run for up to 10^5 iterations, which would take as long to score
    as to run and hundreds of MB per optimizer to save. `max_gap` keeps fewer: every iterate
    up to iteration 1 / max_gap, then only those at least (1 + max_gap) times the iteration
    of the last one kept (about ln(K * max_gap) / max_gap more up to iteration K), and always
    the last. Their iteration numbers go in `iteration_array`, and `cost_array`, if the
    optimizer records the cost at every iteration (the Riemannian ones do), keeps the costs
    at those iterations only. A curve drawn from them lags
    the full one by at most a fraction max_gap of the iteration (and about as much of the
    time); 0.01 is finer than the log grids of `plot_data`.
    """
    trace = {"point": [init_point], "time": [0.0], "iteration": [0], "evaluations": [1]}
    latest = None  # the latest iterate, while it is not kept: (point, time, iteration, evaluations)
    iteration, next_kept = 0, 1

    def callback(state):
        nonlocal latest, iteration, next_kept
        if getattr(state, "iterations", None) == 0:
            return  # the Riemannian optimizers also report the initial point
        time = perf_counter() - t0
        iteration += 1
        point = state.point if hasattr(state, "point") else state.copy()
        latest = (point, time, iteration, 1 + getattr(state, "n_evals", -1))
        if max_gap is None or iteration >= next_kept:
            for key, value in zip(trace, latest):
                trace[key].append(value)
            latest = None
            if max_gap is not None:
                next_kept = max(iteration + 1, math.ceil(iteration * (1 + max_gap)))

    t0 = perf_counter()
    result = optimizer.minimize(cost_fun, init_point, verbose=False, callback=callback)
    if latest is not None:  # the last iterate, always kept
        for key, value in zip(trace, latest):
            trace[key].append(value)
    result.point_array, result.time_array = trace["point"], np.array(trace["time"])
    if max_gap is not None:
        result.iteration_array = np.array(trace["iteration"])
        if len(result.cost_array) == trace["iteration"][-1] + 1:  # one cost per iteration, not per evaluation
            result.cost_array = np.asarray(result.cost_array)[result.iteration_array]
    if all(count > 0 for count in trace["evaluations"]):  # only the Riemannian optimizers count them
        result.eval_array = np.array(trace["evaluations"])
    return add_infidelities(result, cost_fun.problem, getattr(optimizer, "parametrize", lambda p: p))


# Thread pools of the libraries a worker of `traced_runs` loads, limited to one thread each
ONE_THREAD = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS")
_worker_cost_fun = None  # the cost function of a `traced_runs` worker, sent once per process


def _set_worker_cost(cost_fun):
    global _worker_cost_fun
    _worker_cost_fun = cost_fun


def _traced_seeds(task):
    """The runs of one optimizer from the starts of `seeds`, in a worker of `traced_runs`."""
    optimizer, seeds, max_gap = task
    cost_fun = _worker_cost_fun
    return [traced_minimize(optimizer, cost_fun, cost_fun.manifold.random_point(seed=k), max_gap) for k in seeds]


def traced_runs(optimizers, cost_fun, n_runs, max_gap=None, workers=1):
    """`traced_minimize` of every optimizer from Haar-random starts, run k of each from
    `cost_fun.manifold.random_point(seed=k)`, so the runs of equal k start alike.

    Args:
        optimizers: dict mapping a name to a qoptcraft optimizer.
        cost_fun: the cost to minimize, copied to every worker.
        n_runs: the number of runs of every optimizer, or a dict giving it per name.
        max_gap: see `traced_minimize`.
        workers: processes that run the optimizations, in one thread each (BLAS and numba
            included), so they use `workers` cores; 1 runs them in this process. The runs are
            deterministic, so they are the same for any number of workers. Their times are
            not: on an Apple M4 Max a run takes ~8% longer next to one other than alone (the
            median over optimizers and problems, from 17% shorter to 24% longer), and ~13%
            longer next to 3 or more, since the all-core clock is lower.

    Returns:
        A dict mapping each name to its runs, in the order of their seeds.
    """
    counts = {name: n_runs[name] if isinstance(n_runs, dict) else n_runs for name in optimizers}
    if workers == 1:
        return {
            name: [traced_minimize(optimizer, cost_fun, cost_fun.manifold.random_point(seed=k), max_gap)
                   for k in range(counts[name])]
            for name, optimizer in optimizers.items()
        }
    # About 25 tasks per worker and optimizer: few enough to cost little to send, enough to
    # share the slow runs out evenly.
    names, tasks = [], []
    for name, optimizer in optimizers.items():
        size = max(1, math.ceil(counts[name] / (25 * workers)))
        for start in range(0, counts[name], size):
            names.append(name)
            tasks.append((optimizer, range(start, min(start + size, counts[name])), max_gap))
    saved = {var: os.environ.get(var) for var in ONE_THREAD}
    os.environ.update(dict.fromkeys(ONE_THREAD, "1"))  # the workers inherit it before loading numpy
    try:
        with ProcessPoolExecutor(
            workers, mp_context=get_context("spawn"), initializer=_set_worker_cost, initargs=(cost_fun,)
        ) as pool:
            chunks = list(pool.map(_traced_seeds, tasks))
    finally:
        for var, value in saved.items():
            if value is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = value
    all_results = {name: [] for name in optimizers}
    for name, runs in zip(names, chunks):
        all_results[name] += runs
    return all_results


def costs_from_scores(result, cost_fun):
    """`cost_fun` at every iterate of `result`, rebuilt from the scores of `add_infidelities`.

    Supports qoptcraft's `StanisicCost`, L = -P^alpha * F^beta, which depends on an iterate
    only through its success probability P and conditional fidelity F = 1 - infidelity, so
    runs traced without recording their cost can still be plotted against it. L >= -1, with
    equality only for a perfect preparation (F = 1) that always succeeds (P = 1); a run that
    reaches F = 1 at P < 1 levels off at 1 - P^alpha ~ alpha * ln(1/P) above that bound.
    """
    # Imported here: paper_plots.py imports this module with only NumPy and matplotlib installed
    from qoptcraft.optimization import StanisicCost

    if not isinstance(cost_fun, StanisicCost):
        raise TypeError(
            "Only StanisicCost can be rebuilt from infidelities and success probabilities, "
            f"not {type(cost_fun).__name__}."
        )
    if getattr(result, "infid_array", None) is None or getattr(result, "prob_array", None) is None:
        raise ValueError("Every run needs infid_array and prob_array to plot the cost (see add_infidelities).")
    return -(result.prob_array**cost_fun.alpha) * (1 - result.infid_array) ** cost_fun.beta


def _axis_values(run, axis):
    """Where each iterate of `run` lies on `axis`: its wall-clock time ("time"), iteration number
    ("iteration") or the cost evaluations made by then ("evaluations", see `plot_data`)."""
    if axis == "time":
        return run.time_array
    if axis == "evaluations":
        return run.eval_array
    iterations = getattr(run, "iteration_array", None)  # runs that keep only some iterates (see traced_minimize)
    return np.arange(len(run.time_array)) if iterations is None else iterations


def _latest_values(xs, ys, grid):
    """Each run's latest value at every grid point, one row per run.

    A run that has stopped keeps its final value, and before its first iterate it has its
    initial value (MrMustard timestamps its initial point after its clock starts), so every
    run counts at every point.
    """
    return np.array([y[np.maximum(np.searchsorted(x, grid, side="right") - 1, 0)] for x, y in zip(xs, ys)])


def _converged(infids, probs, infid_thresh, prob_thresh):
    """Whether each iterate of a run meets the convergence criterion: infidelity below
    `infid_thresh` and, if `probs` is given, success probability above `prob_thresh`."""
    met = np.asarray(infids) < infid_thresh
    if probs is not None:
        met &= np.asarray(probs) > prob_thresh
    return met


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


def _plot_converged(ax, results, axis, color, label, infid_thresh, prob_thresh, n_points=300):
    """Fraction of runs whose latest iterate has converged (see `_converged`) at each point on the axis."""
    infids = [getattr(result, "infid_array", None) for result in results]
    if any(values is None for values in infids):
        raise ValueError(
            "Every run needs infid_array to plot the converged fraction (see add_infidelities)."
        )

    probs = [getattr(result, "prob_array", None) for result in results]
    has_probs = [values is not None for values in probs]
    if any(has_probs) and not all(has_probs):
        raise ValueError("Runs must either all have prob_array or all lack it.")
    if all(has_probs) and prob_thresh is None:
        raise ValueError("prob_thresh is required to plot convergence for heralded problems.")

    if axis == "time":
        xs = [getattr(result, "time_array", None) for result in results]
        if any(values is None for values in xs):
            raise ValueError(
                "Every run needs time_array to plot against wall-clock time (see traced_minimize)."
            )
    else:
        xs = [_axis_values(result, "iteration") for result in results]

    grid = np.linspace(0, max(x[-1] for x in xs), n_points)
    statuses = [
        _converged(infid, prob if all(has_probs) else None, infid_thresh, prob_thresh)
        for infid, prob in zip(infids, probs)
    ]
    ax.plot(grid, _latest_values(xs, statuses, grid).mean(axis=0), color=color, linewidth=2, label=label)


def plot_convergence_grid(
    rows, row_titles=None, title=None, infid_thresh=1e-7, prob_thresh=None, cost_fun=None
):
    """One row of panels per entry of `rows`: a metric against iteration number (left) and
    against wall-clock time (right).

    Infidelity, success-probability and cost rows show each optimizer's median across all
    the runs of the row (converged or not) as a line and the 25th-75th percentile range as
    a shaded band. A cost row plots the cost plus 1, its distance to the fixed lower bound
    -1 that only an ideal preparation reaches (see `costs_from_scores`). A "converged"
    row shows the fraction of runs whose latest iterate meets the benchmark criterion (see
    `_converged`); stopped runs keep their final status. Infidelity and cost axes are logarithmic, since they span
    orders of magnitude; success-probability axes are linear, and so are the iteration and
    time axes. The panels of a column share their x axis, and rows of the same metric share
    their y axis.

    Args:
        rows: list of `(all_results, metric)` pairs. `all_results` maps an optimizer name
            to its list of runs, each with `time_array` and the metric's array (see
            `add_infidelities`); `metric` is "infidelity", "prob" (success probability),
            "cost" (`cost_fun`, see `costs_from_scores`) or "converged" (fraction meeting
            `infid_thresh` and, for heralded problems, `prob_thresh`).
        row_titles: optional title for each row.
        title: optional figure title.
        infid_thresh: convergence threshold of the benchmark table, drawn as a dashed
            line on the infidelity rows and used for the "converged" rows.
        prob_thresh: success-probability threshold of the benchmark table, drawn as a
            dashed line on success-probability rows and required for "converged" rows
            when runs have a `prob_array`.
        cost_fun: the cost function the runs minimized, required for "cost" rows.

    Returns:
        The matplotlib figure.
    """
    if cost_fun is None and any(metric == "cost" for _, metric in rows):
        raise ValueError("cost_fun is required to plot the cost.")

    fig, axes = plt.subplots(
        len(rows), 2, figsize=(11, 0.5 + 3.5 * len(rows)), sharex="col", squeeze=False, layout="constrained"
    )
    first_axes_of_metric = {}
    for i, ((ax_iter, ax_time), (all_results, metric)) in enumerate(zip(axes, rows)):
        if metric == "converged":
            attr, ylabel, yscale = None, "Converged seeds", "linear"
        elif metric == "cost":
            attr, ylabel, yscale = None, "Cost + 1", "log"
        else:
            attr, ylabel, yscale = METRICS[metric]
        floor = INFID_FLOOR if yscale == "log" else None
        for color, (name, results) in zip(COLORS, all_results.items()):
            if not results:
                continue  # no run of this optimizer belongs to the row
            if metric == "converged":
                _plot_converged(
                    ax_iter, results, "iteration", color, name, infid_thresh, prob_thresh
                )
                _plot_converged(
                    ax_time, results, "time", color, name, infid_thresh, prob_thresh
                )
                continue
            if metric == "cost":
                ys = [costs_from_scores(r, cost_fun) + 1 for r in results]  # distance to the bound L = -1
            else:
                ys = [getattr(r, attr, None) for r in results]
            if any(y is None for y in ys):
                raise ValueError(
                    f"Runs of {name!r} have no {attr}: they were scored before it was recorded, "
                    "or by a problem without one (see add_infidelities)."
                )
            _plot_bands(ax_iter, [_axis_values(r, "iteration") for r in results], ys, color, name, floor)
            _plot_bands(ax_time, [r.time_array for r in results], ys, color, name, floor)

        reference = first_axes_of_metric.setdefault(metric, ax_iter)
        thresh = None
        if metric == "infidelity":
            thresh = infid_thresh
        elif metric == "prob":
            thresh = prob_thresh
        for ax in (ax_iter, ax_time):
            if ax is not reference:
                ax.sharey(reference)
            ax.set(yscale=yscale)
            if metric in ("prob", "converged"):
                ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            if thresh is not None:
                ax.axhline(thresh, color="0.4", linestyle="--", linewidth=1)
            ax.grid(True, which="major", color="0.9")
        ax_iter.set(ylabel=ylabel)
        ax_time.tick_params(labelleft=False)
        if row_titles is not None:
            ax_iter.set_title(row_titles[i], loc="left")
        if i == 0:
            ax_iter.legend(frameon=False)

    axes[-1, 0].set(xlabel="Iteration")
    axes[-1, 1].set(xlabel="Wall-clock time (s)")
    if title is not None:
        fig.suptitle(title)
    return fig


def plot_convergence(all_results, infid_thresh=1e-7, title=None, prob_thresh=None):
    """Infidelity and, when `prob_thresh` is given, converged fraction against iteration and time.

    Pass `prob_thresh` to add the fraction of runs meeting the convergence criterion.
    See `plot_convergence_grid` to plot success probability and several sets of runs.

    Args:
        all_results: dict mapping an optimizer name to its list of runs, each with
            `infid_array` and `time_array` (see `add_infidelities`).
        infid_thresh: convergence threshold of the benchmark table, drawn as a dashed line.
        title: optional figure title.
        prob_thresh: minimum herald probability for convergence. If omitted, the plot keeps
            its historical infidelity-only layout.

    Returns:
        The matplotlib figure.
    """
    rows = [(all_results, "infidelity")]
    if prob_thresh is not None:
        rows.append((all_results, "converged"))
    return plot_convergence_grid(
        rows, title=title, infid_thresh=infid_thresh, prob_thresh=prob_thresh
    )


def plot_data(
    all_results,
    prob_thresh,
    infid_thresh=1e-7,
    percentiles=PERCENTILES,
    n_points=GRID_POINTS,
    cost_exponents=COST_EXPONENTS,
    best_fraction=BEST_FRACTION,
):
    """Percentiles across runs of every metric in `METRICS` and of the cost plus 1, and the
    fraction of runs that have converged, against wall-clock time, against iteration number and,
    where the runs count them, against cost evaluations.

    The cost is L = -P^alpha * F^beta, rebuilt from each run's success probability P and
    conditional fidelity F = 1 - infidelity at the same iterate (as `costs_from_scores`). L >= -1,
    so L + 1 is its distance to that absolute lower bound, which only a perfect preparation that
    always succeeds reaches.

    The percentiles of each metric come from different runs: the 90th percentile of the success
    probability early on is a run that succeeds often but prepares the wrong state. So for the
    best runs, at each grid point the `best_fraction` of runs with the lowest cost (what every
    optimizer minimizes) are picked, and the median over them of the cost, infidelity and
    success probability is stored, all three of the same runs.

    Every optimizer is sampled on the same two grids: t = 0 followed by `n_points` times
    log-spaced from `TIME_START` to the end of the slowest run, and iteration 0 followed by
    up to `n_points` log-spaced iteration numbers up to the longest run. Runs that carry
    `eval_array`, the cost evaluations their optimizer had made by each iterate (initial point
    first), are also sampled on a third grid, 0
    followed by up to `n_points` log-spaced evaluation counts up to the largest; there an
    optimizer whose runs do not all carry it is NaN. As in
    `plot_convergence_grid`, every run counts at every grid point, a stopped run with its
    final value. Past the last iterate of an optimizer's slowest (or longest) run its
    curves are NaN, so plotted lines end there.

    A run counts as converged at a grid point when its latest iterate meets the criterion of
    `results_table.benchmarks_table`: success probability above `prob_thresh` and infidelity
    below `infid_thresh` (see `_converged`). The fraction therefore ends at the table's
    "Converged (%)". Runs without a success probability (problems without heralds) need only
    the infidelity.

    Args:
        all_results: dict mapping an optimizer name to its list of runs, each with
            `time_array`, `infid_array` and `prob_array` (see `add_infidelities`), and
            optionally `eval_array`.
        prob_thresh: minimum success probability of a converged run, as in the benchmark table.
        infid_thresh: maximum infidelity of a converged run.
        percentiles: the percentiles across runs to store.
        n_points: number of log-spaced points of each grid.
        cost_exponents: (alpha, beta) of the cost.
        best_fraction: fraction of the runs, those with the lowest cost, over which the median
            of the best runs is taken.

    Returns:
        A dict of arrays for `np.savez`: `optimizers` (names), `n_runs`, `percentiles`,
        `prob_thresh`, `infid_thresh`, the grids `time`, `iteration` and, where runs count their
        evaluations, `evaluations`, for every metric (and
        `cost`, the cost plus 1) and grid an array of shape (optimizers, percentiles, grid
        points) under `<metric>_vs_<grid>`, e.g. `infidelity_vs_time`, and for every grid the
        fraction of converged runs, of shape (optimizers, grid points), under
        `converged_vs_<grid>`. The median of every metric over the best runs, of shape
        (optimizers, grid points), is under `<metric>_best_vs_<grid>`, and their fraction
        under `best_fraction`. A metric the runs lack (the success probability, and with it the
        cost, of problems without heralds) is NaN.
    """
    names = list(all_results)
    runs = [run for name in names for run in all_results[name]]
    if any(getattr(run, "time_array", None) is None for run in runs):
        raise ValueError("Every run needs a time_array: trace the runs (see traced_minimize).")

    time_grid = np.concatenate([[0.0], np.geomspace(TIME_START, max(r.time_array[-1] for r in runs), n_points)])
    last_iteration = max(_axis_values(r, "iteration")[-1] for r in runs)
    iteration_grid = np.unique(np.rint(np.geomspace(1, max(last_iteration, 1), n_points)).astype(int))
    iteration_grid = np.concatenate([[0], iteration_grid])
    grids = {"time": time_grid, "iteration": iteration_grid}
    counted = [r for r in runs if getattr(r, "eval_array", None) is not None]
    if counted:
        last_evaluation = max(r.eval_array[-1] for r in counted)
        evaluations_grid = np.unique(np.rint(np.geomspace(1, max(last_evaluation, 1), n_points)).astype(int))
        grids["evaluations"] = np.concatenate([[0], evaluations_grid])

    data = {
        "optimizers": np.array(names),
        "n_runs": np.array([len(all_results[name]) for name in names]),
        "percentiles": np.array(percentiles, dtype=float),
        "prob_thresh": np.array(prob_thresh, dtype=float),
        "infid_thresh": np.array(infid_thresh, dtype=float),
        "best_fraction": np.array(best_fraction, dtype=float),
    } | grids
    for axis, grid in grids.items():
        curves = {metric: np.full((len(names), len(percentiles), len(grid)), np.nan) for metric in (*METRICS, "cost")}
        best_curves = {metric: np.full((len(names), len(grid)), np.nan) for metric in (*METRICS, "cost")}
        converged = np.full((len(names), len(grid)), np.nan)
        for k, name in enumerate(names):
            if axis == "evaluations" and any(getattr(r, "eval_array", None) is None for r in all_results[name]):
                continue  # NaN: a fraction of only some of the runs would be biased
            xs = [_axis_values(r, axis) for r in all_results[name]]
            past_end = grid > max(x[-1] for x in xs)
            latest = {}  # each run's latest value at every grid point, by metric
            for metric, (attr, _, _) in METRICS.items():
                ys = [getattr(run, attr, None) for run in all_results[name]]
                if any(y is None for y in ys):
                    continue
                latest[metric] = _latest_values(xs, ys, grid)
                curves[metric][k] = np.percentile(latest[metric], percentiles, axis=0)
                curves[metric][k][:, past_end] = np.nan
            if "infidelity" in latest and "prob" in latest:
                alpha, beta = cost_exponents
                cost = 1 - latest["prob"] ** alpha * (1 - latest["infidelity"]) ** beta  # L + 1
                curves["cost"][k] = np.percentile(cost, percentiles, axis=0)
                curves["cost"][k][:, past_end] = np.nan
                # At every grid point, the runs with the lowest cost, and the median over them
                best = np.argsort(cost, axis=0, kind="stable")[: max(1, round(best_fraction * len(cost)))]
                for metric, values in (("cost", cost), ("infidelity", latest["infidelity"]), ("prob", latest["prob"])):
                    best_curves[metric][k] = np.median(np.take_along_axis(values, best, axis=0), axis=0)
                    best_curves[metric][k][past_end] = np.nan
            if "infidelity" in latest:
                statuses = [
                    _converged(run.infid_array, run.prob_array if "prob" in latest else None, infid_thresh, prob_thresh)
                    for run in all_results[name]
                ]
                converged[k] = _latest_values(xs, statuses, grid).mean(axis=0)
                converged[k][past_end] = np.nan
        data |= {f"{metric}_vs_{axis}": values for metric, values in curves.items()}
        data |= {f"{metric}_best_vs_{axis}": values for metric, values in best_curves.items()}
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
        the `percentiles`, the grids `time`, `iteration` and (if saved) `evaluations`, one array of shape
        (percentiles, grid points) per metric and grid, e.g. `infidelity_vs_time`, and the
        fraction of converged runs per grid, e.g. `converged_vs_time`, with the thresholds
        `prob_thresh` and `infid_thresh` that define it, and the median over the best runs,
        e.g. `infidelity_best_vs_time`, with their `best_fraction`. Files saved before the
        fraction or the best runs were added lack them.
    """
    with np.load(path) as file:
        data = dict(file)
    shared_keys = ("percentiles", "time", "iteration", "evaluations", "prob_thresh", "infid_thresh", "best_fraction")
    shared = {key: data[key] for key in shared_keys if key in data}
    curve_keys = [key for key in data if "_vs_" in key]
    return {
        str(name): shared | {"n_runs": int(data["n_runs"][k])} | {key: data[key][k] for key in curve_keys}
        for k, name in enumerate(data["optimizers"])
    }
