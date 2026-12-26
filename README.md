# Riemannian optimization for linear optical problems

Code for the paper [Riemannian optimization for linear optical problems](https://arxiv.org/abs/2609.07890). The optimizer itself is implemented in the library QOptCraft ([PyPI](https://pypi.org/project/qoptcraft/), [GitLab](https://gitlab.tel.uva.es/juagar/qoptcraft)); every environment here uses QOptCraft 2.9.0.

The repository has three parts:

- `examples/`: notebooks that design linear optical circuits with QOptCraft: heralded state preparation, graph states, photon catalysis and quantum gates.
- `benchmarks/`: QOptCraft's Riemannian BFGS against JAX, Piquasso and MrMustard, and against QOptCraft's other optimizers. Each library has its own folder with its notebooks and requirements files.
- `benchmarks/plots/`: the scripts that draw the paper's figures.

The repository holds the code only. The benchmark notebooks save their runs to a `results/` folder next to them, and the curves the figures are drawn from to `benchmarks/plots/data/`.

## Installation

Each folder runs in its own conda environment with Python 3.12. Keep the environment names below: `memory_scaling.py` runs each library in its environment by name.

| Folder | Environment | Direct dependencies | Exact versions |
|---|---|---|---|
| `examples/` | any, e.g. `qoptcraft_benchmarks` | `requirements.txt` | `requirements_lock.txt` |
| `benchmarks/qoptcraft/` | `qoptcraft_benchmarks` | `requirements_qoptcraft.txt` | `requirements_qoptcraft_lock.txt` |
| `benchmarks/jax/` | `jax_benchmarks` | `requirements_jax.txt` | `requirements_jax_lock.txt` |
| `benchmarks/piquasso/` | `piquasso_benchmarks` | `requirements_piquasso.txt` | `requirements_piquasso_lock.txt` |
| `benchmarks/mrmustard/` | `mrm_benchmarks` | `requirements_mrm.txt` | `requirements_mrm_lock.txt` |

The lock files pin every package to the version in our environments (macOS on Apple silicon); every pinned version is also available for Linux. For example:

````console
conda create -n qoptcraft_benchmarks python=3.12 -y
conda activate qoptcraft_benchmarks
pip install -r benchmarks/qoptcraft/requirements_qoptcraft_lock.txt
````

Run each notebook from its own folder.

## Reproducing the paper

| Result | Computed by | Drawn by |
|---|---|---|
| Convergence of the libraries on the Bell, NOON and GHZ preparations (`convergence.pdf`), and their infidelity and success probability against time (`convergence_infidelity.pdf`) | `qoptcraft/qoptcraft_state_prep.ipynb`, `jax/jax_slos_state_prep.ipynb`, `piquasso/piquasso_state_prep.ipynb`, `mrmustard/mrmustard_state_prep.ipynb` | `paper_plots.py` |
| Convergence of QOptCraft's Riemannian optimizers (`convergence_optimizers.pdf`) | `qoptcraft/qoptcraft_optimizer_comparison.ipynb` | `paper_plots.py` |
| Benchmark tables | the notebooks above | the notebooks |
| Full against invariant-subspace optimization | `qoptcraft/qoptcraft_invariant_optimization.ipynb` | the notebook |
| Robustness to component errors and photon loss (`noise_robustness.pdf`) | `noise_robustness.py --export` (in `jax_benchmarks`), after the QOptCraft and JAX state-preparation notebooks | `noise_robustness.py` |
| Memory and time per evaluation against the size of the preparation (`memory_scaling.pdf`) | `memory_scaling.py measure`, from any of the four environments | `memory_scaling.py plot` |
| State-preparation examples and the circuit of the NOON preparation | `examples/*.ipynb` | the notebooks |

The scripts are in `benchmarks/plots/` and write the figures there. Drawing needs only NumPy and matplotlib, so any of the environments runs it:

````console
python benchmarks/plots/paper_plots.py
python benchmarks/plots/noise_robustness.py        # --all draws every panel, to noise_robustness_all.pdf
python benchmarks/plots/memory_scaling.py plot
````

`paper_plots.py` writes "no data" in place of a curve whose file in `benchmarks/plots/data/` is missing. `export_plot_data.py` rebuilds those files from the runs in `results/` without rerunning them, e.g. after changing the percentiles or grids in `benchmarks/convergence_plots.py`.

### Notes

- The runs start from Haar-random unitaries without a fixed seed (the optimizer comparison starts run k of every optimizer from seed k), so a rerun reproduces the percentages up to sampling error. The wall-clock times depend on the machine.
- MrMustard was not run on GHZ: one optimization step needed more than 70 GB of RAM. Its GHZ cells are commented out.
- `memory_scaling.py measure` lets each process use up to 70 GB of RAM (`--max-memory`).
- `examples/state_optimization.ipynb` draws the circuit of the NOON |40⟩ + |04⟩ preparation with Perceval (`examples/perceval_draw.py`) to `examples/noon_40_04_circuit.pdf`. Every run ends at a different but equivalent optimum, so the angles differ from those in the paper's figure, whose labels were also rearranged for print.

## License

GNU General Public License v3.0, the same as QOptCraft. See `LICENSE`.
