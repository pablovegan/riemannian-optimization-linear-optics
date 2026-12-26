"""Rebuild the plot data in benchmarks/plots/data/ from the runs the notebooks saved.

Each benchmark notebook saves its runs to the results/ folder next to it
(`results_table.save_results`) and their percentile curves to data/ here
(`convergence_plots.save_plot_data`). This script recomputes the curves from the saved runs,
e.g. after changing the grids or percentiles in convergence_plots.py, without rerunning any
optimization. The fraction of converged runs uses the success-probability threshold of the
notebooks' benchmark tables, copied in `PROB_THRESH`. The library comparison counts every saved
run: 10^4 per optimizer for QOptCraft and JAX, 10^3 for Piquasso and MrMustard (`MAX_RUNS` can
cut a library to its first runs). The saved runs only need NumPy (and pandas, which results_table
imports), so any of the benchmark environments runs it, for every library:

    python benchmarks/plots/export_plot_data.py              # every library
    python benchmarks/plots/export_plot_data.py jax piquasso # only these
"""

import sys
from pathlib import Path

PLOTS = Path(__file__).resolve().parent
BENCHMARKS = PLOTS.parent
sys.path.insert(0, str(BENCHMARKS.parent))
sys.path.insert(0, str(BENCHMARKS))

from convergence_plots import save_plot_data  # noqa: E402
from results_table import load_results  # noqa: E402

# data/<library>_<problem>.npz is built from the results file of each library, relative to benchmarks/
SOURCES = {
    "qoptcraft": "qoptcraft/results/riemannian_vs_euclidean_{problem}.pkl",
    "qoptcraft_optimizers": "qoptcraft/results/optimizers_{problem}.pkl",
    "jax": "jax/results/jax_slos_{problem}.pkl",
    "piquasso": "piquasso/results/piquasso_{problem}.pkl",
    "mrmustard": "mrmustard/results/mrmustard_{problem}.pkl",
}
PROBLEMS = ("bell", "noon", "ghz")
# Runs per optimizer and problem to keep, by library: the first MAX_RUNS[library] saved (the runs
# are unseeded, so any first n are an i.i.d. sample). Libraries not listed keep all their runs:
# 10^4 per problem for QOptCraft and JAX, 10^3 for Piquasso and MrMustard.
MAX_RUNS = {}
# Success probability of each problem's optimum, and the threshold of the benchmark tables
# (PROB_THRESH in every notebook): a run converges when it comes within 1% of the optimum with
# an infidelity below 1e-7.
P_OPT = {"bell": 0.0778466, "noon": 0.0564257, "ghz": 0.00926}
PROB_THRESH = {problem: 0.99 * p_opt for problem, p_opt in P_OPT.items()}


def export(libraries=SOURCES):
    for library in libraries:
        for problem in PROBLEMS:
            source = BENCHMARKS / SOURCES[library].format(problem=problem)
            target = PLOTS / "data" / f"{library}_{problem}.npz"
            if not source.exists():
                print(f"skipped {target.name}: {source.relative_to(BENCHMARKS)} not found")
                continue
            all_results = load_results(source)
            if library in MAX_RUNS:
                all_results = {name: runs[: MAX_RUNS[library]] for name, runs in all_results.items()}
            save_plot_data(all_results, target, prob_thresh=PROB_THRESH[problem])
            print(f"wrote {target.name}")


if __name__ == "__main__":
    unknown = set(sys.argv[1:]) - set(SOURCES)
    if unknown:
        sys.exit(f"unknown libraries {sorted(unknown)}; choose from {list(SOURCES)}")
    export(sys.argv[1:] or SOURCES)
