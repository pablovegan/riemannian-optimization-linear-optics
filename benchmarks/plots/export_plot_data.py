"""Rebuild the plot data in benchmarks/plots/data/ from the runs the notebooks saved.

Each benchmark notebook saves its runs to the results/ folder next to it
(`results_table.save_results`) and their percentile curves to data/ here
(`convergence_plots.save_plot_data`). This script recomputes the curves from the saved runs,
e.g. after changing the grids or percentiles in convergence_plots.py, without rerunning any
optimization. The saved runs only need NumPy (and pandas, which results_table imports), so
any of the benchmark environments runs it, for every library:

    python benchmarks/plots/export_plot_data.py              # every library
    python benchmarks/plots/export_plot_data.py jax piquasso # only these
"""

import sys
from pathlib import Path

PLOTS = Path(__file__).resolve().parent
BENCHMARKS = PLOTS.parent
sys.path.insert(0, str(BENCHMARKS.parent))

from convergence_plots import save_plot_data  # noqa: E402
from results_table import load_results  # noqa: E402

# data/<library>_<problem>.npz is built from the results file of each library, relative to benchmarks/
SOURCES = {
    "qoptcraft": "qoptcraft/results/riemannian_vs_euclidean_{problem}.pkl",
    "jax": "jax/results/jax_slos_{problem}.pkl",
    "piquasso": "piquasso/results/piquasso_{problem}.pkl",
    "mrmustard": "mrmustard/results/mrmustard_{problem}.pkl",
}
PROBLEMS = ("bell", "noon", "ghz")


def export(libraries=SOURCES):
    for library in libraries:
        for problem in PROBLEMS:
            source = BENCHMARKS / SOURCES[library].format(problem=problem)
            target = PLOTS / "data" / f"{library}_{problem}.npz"
            if not source.exists():
                print(f"skipped {target.name}: {source.relative_to(BENCHMARKS)} not found")
                continue
            save_plot_data(load_results(source), target)
            print(f"wrote {target.name}")


if __name__ == "__main__":
    unknown = set(sys.argv[1:]) - set(SOURCES)
    if unknown:
        sys.exit(f"unknown libraries {sorted(unknown)}; choose from {list(SOURCES)}")
    export(sys.argv[1:] or SOURCES)
