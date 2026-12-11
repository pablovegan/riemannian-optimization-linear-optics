# User guide

This repository contains the benchmarks for the preprint [Riemannian optimization for linear optical problems](https://arxiv.org/abs/2609.07890). The optimization code for linear optical interferometers is implemented in the library [QOptCraft](https://gitlab.tel.uva.es/juagar/qoptcraft).
 

## Installation
First, clone the repository:
````console
git clone https://github.com/pablovegan/riemannian-optimization-linear-optics.git
````
To run this repository in a conda environment:
````console
conda create -n env_name python==3.12 -y;
conda activate env_name
````
Once the environment is activated, install the requirements:
````console
pip install -r requirements.txt
````
Each benchmark folder has its own requirements file, to run it in a separate conda environment (all of them install QOptCraft from its GitLab `develop` branch, pinned to a commit; that version still reports itself as 2.8.1, so check the commit with `pip freeze | grep qoptcraft` rather than the version number):
````console
conda create -n qoptcraft_benchmarks python==3.12 -y;
conda activate qoptcraft_benchmarks;
pip install -r benchmarks/qoptcraft/requirements_qoptcraft.txt
````
````console
conda create -n mrm_benchmarks python==3.12 -y;
conda activate mrm_benchmarks;
pip install -r benchmarks/mrmustard/requirements_mrm.txt
````
````console
conda create -n piquasso_benchmarks python==3.12 -y;
conda activate piquasso_benchmarks;
pip install -r benchmarks/piquasso/requirements_piquasso.txt
````
The `jax` benchmark reruns QOptCraft's SLOS_gen in JAX, to compare its analytic gradients and Riemannian optimizer against automatic differentiation on the same simulation algorithm:
````console
conda create -n jax_benchmarks python==3.12 -y;
conda activate jax_benchmarks;
pip install -r benchmarks/jax/requirements_jax.txt
````

## Saved results
The benchmark notebooks save their runs to a `results/` folder next to each notebook, together with the convergence plots. To reuse them without rerunning the optimizations:
````python
from results_table import load_results, benchmarks_table
from convergence_plots import plot_convergence

all_results = load_results("results/optimizers_bell.pkl")
plot_convergence(all_results, title="Bell")
````
The saved files only need NumPy to load, so results from the different environments can be combined in one plot.

## Paper figures
The `*_state_prep.ipynb` notebooks also save, in `benchmarks/plots/data/`, the percentiles across runs of the infidelity and the success probability, and the fraction of runs that meet the convergence criterion of the notebook's benchmark table (`PROB_THRESH`), against iteration number and wall-clock time (`convergence_plots.save_plot_data`). These files are a few tens of kB, against hundreds of MB for the runs in `results/`. The paper figures are drawn from them, in any of the environments:
````console
python benchmarks/plots/paper_plots.py
````
It writes `benchmarks/plots/convergence.pdf`, a 4 x 3 grid whose columns are the Bell, NOON and GHZ preparations. Its top two rows show the median infidelity and its interquartile band across all runs against iteration number and wall-clock time, and its bottom two rows the fraction of runs that have converged, which ends at the table's "Converged (%)". When runs end in different local optima, about half of them on either side of one (as on GHZ), the median jumps between optima with a few runs more or less, so the fraction is the measure to compare optimizers by. Its x axes are linear for Bell and NOON, and log for GHZ, whose slowest runs go on ~100 times longer than the other optimizers take to settle (`--xscale linear` or `--xscale log` puts every column on that scale). It fills a portrait A4 page (`--size paper` draws it at the paper's 7-inch figure width). To rebuild the data from the runs saved in `results/` without rerunning any optimization (e.g. after changing the percentiles or grids in `convergence_plots.py`):
````console
python benchmarks/plots/export_plot_data.py
````
