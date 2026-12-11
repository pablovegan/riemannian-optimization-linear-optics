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
