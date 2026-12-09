"""Shared convergence table for the benchmark notebooks, and saving of their results."""

import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


def save_results(all_results: dict, path: str | Path) -> None:
    """Save a dict mapping an optimizer name to its list of runs, for `load_results`.

    Each run is stored as a plain dict of its attributes, so loading needs neither
    qoptcraft nor the library that produced the runs (the benchmarks run in separate
    environments).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plain = {
        name: [{key: _compact(value) for key, value in vars(run).items()} for run in runs]
        for name, runs in all_results.items()
    }
    with open(path, "wb") as file:
        pickle.dump(plain, file)


def _compact(value):
    """Turn a list of real numbers (e.g. `cost_array`) into an array, which pickles far smaller."""
    if isinstance(value, list) and all(np.isscalar(v) and np.isrealobj(v) for v in value):
        return np.array(value, dtype=float)
    return value  # anything else, e.g. the unitary blocks of a product manifold, is kept as is


def load_results(path: str | Path) -> dict:
    """Load the results saved by `save_results`.

    Each run comes back with the same attributes it was saved with (`point`, `time`,
    `iterations`, `time_array`, ...), so `benchmarks_table` and `plot_convergence`
    accept the loaded dict directly.
    """
    with open(path, "rb") as file:
        plain = pickle.load(file)
    return {name: [SimpleNamespace(**run) for run in runs] for name, runs in plain.items()}

def _annotate(results, problem, infid_thresh: float) -> None:
    """Attach ``fidelity`` and ``prob`` to each result in `results`.

    Multi-herald problems score with ``success_prob()``, summed over every detection
    pattern whose infidelity against a target is below `infid_thresh`. Problems without
    post-selection expose neither method; their runs always succeed, so they are scored
    with a probability of 1.
    """
    herald_prob = getattr(problem, "herald_prob", lambda: 1.0)
    for result in results:
        problem.update(result.point)
        result.fidelity = problem.fidelity()
        if hasattr(problem, "success_prob"):
            result.prob = problem.success_prob(1 - infid_thresh)
        else:
            result.prob = herald_prob()


def _build(problem):
    """Return `problem` itself, or the problem its factory builds."""
    return problem if hasattr(problem, "update") else problem()


def _stat(statistic, values) -> float:
    """`statistic` of the non-NaN `values`, or NaN when there are none."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    return float(statistic(values)) if values.size else float("nan")


def _trimmed_mean(values: np.ndarray, trim: float) -> float:
    """Mean of `values` without the `trim` fraction of smallest and of largest values.

    Cuts ``int(trim * len(values))`` values at each end, as `scipy.stats.trim_mean` does.
    """
    values = np.sort(values)
    cut = int(trim * len(values))
    return float(np.mean(values[cut : len(values) - cut]))


def _time_to_target(result, prob_thresh: float, infid_thresh: float) -> float:
    """Wall-clock time at which `result` first reached an iterate that meets the
    convergence criterion of `benchmarks_table`, read from the run's trace.

    The trace is `time_array` together with `infid_array` and, for heralded problems,
    `prob_array` (see `convergence_plots.add_infidelities`). Returns NaN when the run
    has no trace or none of its traced iterates meets the criterion.
    """
    times = getattr(result, "time_array", None)
    infids = getattr(result, "infid_array", None)
    if times is None or infids is None:
        return float("nan")
    reached = np.asarray(infids) < infid_thresh
    probs = getattr(result, "prob_array", None)
    if probs is not None:
        reached &= np.asarray(probs) > prob_thresh
    hits = np.flatnonzero(reached)
    return float(times[hits[0]]) if hits.size else float("nan")


def _per_row(results, problem):
    """Pair each table row's results with the problem that scores them."""
    if isinstance(results, dict):
        results_dict = results
    elif hasattr(results, "point"):
        results_dict = {"Results": [results]}
    else:
        results_dict = {"Results": list(results)}

    problems = (
        {name: _build(p) for name, p in problem.items()}
        if isinstance(problem, dict)
        else dict.fromkeys(results_dict, _build(problem))
    )
    return results_dict, problems


def benchmarks_table(
    results,
    problem,
    prob_thresh: float = 0.0,
    infid_thresh: float = 1e-7,
    time_format: str = ".3f",
    index_name: str = "Optimizer",
    trim: float = 0.01,
) -> pd.DataFrame:
    """Convergence table for one or several sets of optimizer runs.

    A run counts as converged when its success probability beats `prob_thresh`
    and its infidelity is below `infid_thresh`. Every time and iteration column
    is computed over the converged runs only:

    - Mean time: the mean time until the optimizer stops.
    - Trimmed mean: the same mean without the `trim` fraction of fastest and of
      slowest runs. A handful of runs that grind on for thousands of iterations
      can dominate the plain mean, so the mean alone is not reproducible from one
      sample of runs to the next.
    - Median time: the median time until the optimizer stops.
    - Median time to target: the median time at which a run first reached an
      iterate that meets the convergence criterion, read from its trace
      (`time_array`, `infid_array` and `prob_array`). It leaves out the time an
      optimizer spends after reaching the target until its own stopping criterion
      fires, which differs between libraries. Runs without a trace are left out.

    Args:
        results: a single result, a list of results, or a dict mapping an
            optimizer name to its list of results (one table row per key).
        problem: the qoptcraft problem that scores the runs, or a zero-argument
            factory returning one (as the parallel notebooks use). Pass a dict
            keyed like `results` when each row is scored against its own problem
            (e.g. optimizing the same target over different manifolds).
        prob_thresh: minimum success probability for a run to count as converged.
            Leave at 0 for problems without post-selection.
        infid_thresh: maximum infidelity for a run to count as converged.
        time_format: format spec for the mean-time column, e.g. ``".4f"`` for
            the sub-second timings of the permanent-based optimizers.
        index_name: header of the index column, when the rows compare something
            other than optimizers.
        trim: fraction of the converged runs cut at each end for the trimmed mean.

    Returns:
        A DataFrame indexed by row name, which notebooks display directly.
    """
    results_dict, problems = _per_row(results, problem)

    rows = []
    for name, optimizer_results in results_dict.items():
        _annotate(optimizer_results, problems[name], infid_thresh)
        converged = [
            result
            for result in optimizer_results
            if result.prob > prob_thresh and (1 - result.fidelity) < infid_thresh
        ]
        times = [r.time for r in converged]
        times_to_target = [_time_to_target(r, prob_thresh, infid_thresh) for r in converged]
        trimmed_mean = _stat(lambda t: _trimmed_mean(t, trim), times)
        rows.append({
            index_name: name,
            "Runs": len(optimizer_results),
            "Converged (%)": f"{100 * len(converged) / len(optimizer_results):.1f}%",
            "Mean time (s)": f"{_stat(np.mean, times):{time_format}}",
            f"{100 * trim:g}% trimmed mean (s)": f"{trimmed_mean:{time_format}}",
            "Median time (s)": f"{_stat(np.median, times):{time_format}}",
            "Median time to target (s)": f"{_stat(np.median, times_to_target):{time_format}}",
            "Mean iters": f"{_stat(np.mean, [r.iterations for r in converged]):.0f}",
        })
    return pd.DataFrame(rows).set_index(index_name)


def examples_table(
    results,
    problem,
    infid_thresh: float = 1e-7,
    time_format: str = ".3f",
    prob_format: str = ".3f",
    index_name: str = "Optimizer",
) -> pd.DataFrame:
    """Convergence table for examples with no best-known success probability.

    A run counts as converged when its infidelity is below `infid_thresh`; mean
    time and mean iterations are averaged over the converged runs only, and the
    best success probability found by those runs is reported as is, rather than
    scored against a reference value as `benchmarks_table` does.

    Args:
        results: a single result, a list of results, or a dict mapping an
            optimizer name to its list of results (one table row per key).
        problem: the qoptcraft problem that scores the runs, or a zero-argument
            factory returning one (as the parallel notebooks use). Pass a dict
            keyed like `results` when each row is scored against its own problem
            (e.g. optimizing the same target over different manifolds).
        infid_thresh: maximum infidelity for a run to count as converged.
        time_format: format spec for the mean-time column, e.g. ``".4f"`` for
            the sub-second timings of the permanent-based optimizers.
        prob_format: format spec for the best-probability column, which is
            reported as a percentage.
        index_name: header of the index column, when the rows compare something
            other than optimizers.

    Returns:
        A DataFrame indexed by row name, which notebooks display directly.
    """
    results_dict, problems = _per_row(results, problem)

    rows = []
    for name, optimizer_results in results_dict.items():
        _annotate(optimizer_results, problems[name], infid_thresh)
        converged = [
            result for result in optimizer_results if (1 - result.fidelity) < infid_thresh
        ]
        best_prob = f"{100 * max(r.prob for r in converged):{prob_format}}%" if converged else "nan"
        mean_time = np.mean([r.time for r in converged]) if converged else float("nan")
        mean_iters = np.mean([r.iterations for r in converged]) if converged else float("nan")
        rows.append({
            index_name: name,
            "Runs": len(optimizer_results),
            "Converged (%)": f"{100 * len(converged) / len(optimizer_results):.1f}%",
            "Best prob (%)": best_prob,
            "Mean time (s)": f"{mean_time:{time_format}}",
            "Mean iters": f"{mean_iters:.0f}",
        })
    return pd.DataFrame(rows).set_index(index_name)
