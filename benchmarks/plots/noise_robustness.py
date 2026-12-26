"""Robustness of the optimal interferometers to imperfect components and to photon loss.

The optimal interferometers are the final unitaries of the runs that converged (infidelity below
1e-7, success probability within 1% of the optimum, the criterion of the benchmark tables) for
QOptCraft's Riemannian BFGS and for scipy's BFGS with JAX gradients over the Clements angles and
over the algebra coordinates of U = expm(iH): on the Bell, NOON and GHZ preparations of the
benchmark notebooks.

Each one is built as a rectangular Clements mesh of Mach-Zehnder interferometers (`decompose`):
m (m - 1) / 2 MZIs on m modes, each a phase shifter phi on its upper input, a 50:50 directional
coupler, a phase shifter theta on its upper arm and a second 50:50 coupler, followed by a phase
shifter on every output: m^2 phases and m (m - 1) couplers in all. A coupler of coupling angle
pi/4 + a reflects cos^2(pi/4 + a) = (1 - sin 2a) / 2 of the light, so a = 0.01 is a reflectivity
of 49%.

- Component errors: every phase and every coupling angle gets an independent Gaussian error of
  standard deviation sigma. An optimum's heralded infidelity and success probability P at sigma
  are their means over `N_DRAWS` draws of the errors: the same draws, scaled by sigma, at every
  sigma and for every optimum. The draws come in pairs of opposite sign and are rescaled to a
  sample covariance of exactly the identity (`error_draws`), so the means have no sampling error
  in the terms of first and second order in the errors. An optimum's fidelity is stationary, so
  its mean infidelity grows as c sigma^2 at small sigma, with

      c = sum_p ||(1 - |t><t|) d_p psi||^2 / P,

  the sum running over the mesh parameters p, psi the heralded output (unnormalized, so that
  ||psi||^2 = P) and t the target. The script computes c from exact derivatives (JAX), with the
  part due to the couplers, the coefficient of sigma^2 in the mean relative change of P, and, for
  comparison, c for errors U -> U expm(iH) whose H has independent Gaussian coordinates in an
  orthonormal basis of the algebra: that coefficient does not depend on how the unitary is built.
- Re-tuning the phases: a chip's coupler errors are fixed when it is made, but its phases can be
  tuned afterwards. For `N_RETUNE` optima of each optimizer and `N_CHIPS` draws of the coupler
  errors at each sigma of `RETUNE_SIGMA`, scipy's BFGS minimizes the benchmarks' cost
  (StanisicCost: -P^0.001 F^4) over the m^2 phases, starting from their ideal values, with JAX
  gradients. An MZI whose couplers have errors a1 and a2 only reaches reflectivities between
  sin^2(a1 + a2) and cos^2(a1 - a2), so the MZIs that an optimum sets to full cross or full bar
  (within `EXTREME`) cannot be set exactly; the script counts them.
- Photon loss: a loss 1 - eta in every mode commutes with the interferometer, so it acts as a loss
  at the input, where each input photon survives with probability eta. The input becomes a
  mixture of Fock states with fewer photons, which can still fire the herald but leave fewer
  photons than the target has in the other modes. Only the lossless part overlaps the target, so
  the heralded fidelity is F(eta) = eta^n F P / P(eta), with n the photons, F and P the lossless
  fidelity and success probability, and P(eta) the herald probability with the loss. To first
  order, 1 - F(eta) = k (1 - eta) with k = A_(n-1) / P (see `LossyHerald`).

noise_robustness.pdf (1 x 2), on the Bell, NOON and GHZ preparations: (a) the heralded infidelity
against sigma, up to `SIGMA_MAX`, and (b) against the loss, the median across the optima of
QOptCraft's Riemannian BFGS (those of the other optimizers give the same curves), with the limits
c sigma^2 and k (1 - eta) from the median coefficients of all optima. With `--all`,
noise_robustness_all.pdf (4 x 3) has every problem in columns and, in rows, the
heralded infidelity and the success probability relative to the optimum's against the whole sigma
grid and against the loss: for each optimizer, the median across its optima over their
interquartile band, and the re-tuned optima of the three optimizers, pooled, split into those that
set no MZI to full cross or bar and those that set some. Drawing also prints the
numbers of every problem, the loss's k among them.

The data needs QOptCraft, JAX and the saved runs (the jax_benchmarks environment); drawing only
needs NumPy and matplotlib, and prints a summary table:

    python benchmarks/plots/noise_robustness.py --export   # saved runs -> data/noise_<problem>.npz
    python benchmarks/plots/noise_robustness.py            # data/noise_<problem>.npz -> noise_robustness.pdf
    python benchmarks/plots/noise_robustness.py --all      # data/noise_<problem>.npz -> noise_robustness_all.pdf
"""

import argparse
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import product
from math import comb, prod
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import LogLocator  # noqa: E402

PLOTS = Path(__file__).resolve().parent
BENCHMARKS = PLOTS.parent
sys.path.insert(0, str(BENCHMARKS.parent))
sys.path.insert(0, str(BENCHMARKS))
sys.path.insert(0, str(PLOTS))
sys.path.insert(0, str(BENCHMARKS / "jax"))

from convergence_plots import INFID_FLOOR, PERCENTILES  # noqa: E402
from export_plot_data import P_OPT, SOURCES  # noqa: E402
from paper_plots import (  # noqa: E402
    BAND,
    BAND_ALPHA,
    EVERY_DECADE,
    HEADER_HEIGHT,
    SERIES,
    SIZE,
    SIZES,
    STYLE,
    THRESH_COLOR,
    THRESH_WIDTH,
    row_major,
)
from results_table import load_results  # noqa: E402

PROBLEMS = {"bell": "Bell", "noon": "NOON", "ghz": "GHZ"}
INFID_THRESH = 1e-7
PROB_THRESH = {problem: 0.99 * p_opt for problem, p_opt in P_OPT.items()}
KEYS = ("riemannian", "jax_clements", "jax_exp")  # curves, by their key in paper_plots.SERIES

SIGMA = np.logspace(-3, 0, 16)  # standard deviation of the errors (rad)
RETUNE_SIGMA = np.array([1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 1e-1])  # the same, for re-tuning
LOSS = np.logspace(-3, np.log10(0.5), 16)  # 1 - eta, the probability that a photon is lost
N_DRAWS = 1000  # draws of the errors per sigma and optimum: at least twice the 2 m^2 - m errors
N_RETUNE = 24  # optima of each optimizer whose phases are re-tuned
N_CHIPS = 16  # draws of the coupler errors per sigma and re-tuned optimum
RETUNE_OPTIONS = {"gtol": 1e-10, "maxiter": 10000}  # scipy BFGS
EXTREME = 1e-6  # an MZI with min(R, 1 - R) below this, R its reflectivity, is at full cross or bar
SEED = 2026
WORKERS = 1  # processes that re-tune the phases, besides the main one: two cores in all
# Mesh parameters, in the order `mesh_unitary_jax` takes them: per MZI (theta, phi, first
# coupler, second coupler) in `mesh_layout` order, and the output phases.
GROUPS = ("theta", "phi", "output", "coupler_1", "coupler_2")
RETUNE_FIELDS = ("infidelity_before", "prob_before", "infidelity", "prob", "iterations")
# An optimum's numbers that data/noise_<problem>.npz keeps for every optimum, not only percentiles
COEFFICIENTS = ("infidelity_coefficient", "coupler_coefficient", "algebra_coefficient", "prob_coefficient", "loss_coefficient", "n_extreme")


# ---------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------


def build_problem(problem):
    """The QOptCraft problem of `problem`, as its notebook defines it, with its input Fock state
    and its herald, the pattern detected in its last modes."""
    from qoptcraft import Fock
    from qoptcraft.optimization import HeraldedStatePrep

    in_state, target_state, herald = {
        "bell": (Fock(1, 1, 1, 1, 0, 0), Fock(1, 0, 1, 0) + Fock(0, 1, 0, 1), Fock(1, 1)),
        "noon": (Fock(2, 2, 2, 0), Fock(5, 0) + Fock(0, 5), Fock(1, 0)),
        "ghz": (
            Fock(1, 1, 1, 1, 1, 1) * Fock(0, 0, 0, 0),
            Fock(0, 1, 0, 1, 0, 1) + Fock(1, 0, 1, 0, 1, 0),
            Fock(1, 1, 1, 0),
        ),
    }[problem]
    (input_fock,) = in_state.fock_states
    return HeraldedStatePrep(in_state, target_state, herald), input_fock, tuple(herald)


def source(key, problem):
    """The file with the runs of the curve `key` on `problem`, and their name in it."""
    library, name = SERIES[key][:2]
    return BENCHMARKS / SOURCES[library].format(problem=problem), name


def _jax():
    """JAX and jax.numpy, in double precision."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    return jax, jnp


def mzi(theta, phi):
    """The 2 x 2 transfer matrix of an MZI with ideal couplers: phase phi on the upper input, a
    50:50 coupler [[1, i], [i, 1]] / sqrt(2), phase theta on the upper arm, a second coupler."""
    sin, cos = np.sin(theta / 2), np.cos(theta / 2)
    return 1j * np.exp(1j * theta / 2) * np.array([[np.exp(1j * phi) * sin, cos], [np.exp(1j * phi) * cos, -sin]])


def _output_phases(block):
    """The phases a, b and the MZI angles theta, phi of block = diag(e^ia, e^ib) @ mzi(theta, phi)."""
    sin, cos = abs(block[0, 0]) + abs(block[1, 1]), abs(block[0, 1]) + abs(block[1, 0])
    theta = 2 * np.arctan2(sin, cos)
    common = 1j * np.exp(1j * theta / 2)
    if cos >= sin:  # read the phases off the larger entries
        upper = block[0, 1] / (common * np.cos(theta / 2))
        phi = np.angle(block[0, 0] * np.conj(block[0, 1]))
        lower = block[1, 0] / (common * np.cos(theta / 2)) * np.exp(-1j * phi)
    else:
        lower = -block[1, 1] / (common * np.sin(theta / 2))
        phi = np.angle(-block[1, 0] * np.conj(block[1, 1]))
        upper = block[0, 0] / (common * np.sin(theta / 2)) * np.exp(-1j * phi)
    return np.angle(upper), np.angle(lower), theta, phi


def _nulling_plan(modes):
    """The steps of Clements' decomposition [1]: ("right", u, row) nulls U[row, u] with an MZI on
    columns (u, u + 1) applied from the right, ("left", u, col) nulls U[u + 1, col] with one on
    rows (u, u + 1) applied from the left.

    [1] W. R. Clements et al., Optimal design for universal multiport interferometers, Optica 3,
        1460 (2016).
    """
    plan = []
    for k, i in enumerate(range(modes - 2, -1, -1)):
        if k % 2 == 0:
            plan += [("right", j, i + j + 1) for j in reversed(range(modes - 1 - i))]
        else:
            plan += [("left", i + j, j) for j in range(modes - 1 - i)]
    return plan


@cache
def mesh_layout(modes):
    """The rectangular mesh of `decompose` on `modes` modes.

    Returns:
        The permutation from the order in which the decomposition finds the MZIs to the mesh order,
        and, in mesh order, the upper mode of each MZI and its layer (MZIs of one layer act on
        disjoint pairs of modes; the layers act one after another).
    """
    plan = _nulling_plan(modes)
    uppers = [u for kind, u, _ in plan if kind == "right"] + [u for kind, u, _ in reversed(plan) if kind == "left"]
    reached, layers = np.zeros(modes, dtype=int), []
    for u in uppers:
        layers.append(max(reached[u], reached[u + 1]))
        reached[u] = reached[u + 1] = layers[-1] + 1
    order = np.argsort(layers, kind="stable")
    return order, np.array(uppers)[order], np.array(layers)[order]


def decompose(unitary):
    """The phases that set the MZI mesh of `mesh_layout` to `unitary`, by Clements' algorithm.

    Returns:
        The phases theta and phi of each MZI, in mesh order, and the m output phases.
    """
    modes = len(unitary)
    matrix = np.array(unitary, dtype=complex)
    right, left = [], []
    for kind, u, index in _nulling_plan(modes):
        if kind == "right":
            x, y = matrix[index, u], matrix[index, u + 1]
            theta, phi = 2 * np.arctan2(abs(y), abs(x)), np.angle(-x * np.conj(y))
            matrix[:, u : u + 2] = matrix[:, u : u + 2] @ mzi(theta, phi).conj().T
            right.append((theta, phi))
        else:
            x, y = matrix[u, index], matrix[u + 1, index]
            theta, phi = 2 * np.arctan2(abs(x), abs(y)), np.angle(y * np.conj(x))
            matrix[u : u + 2] = mzi(theta, phi) @ matrix[u : u + 2]
            left.append((u, theta, phi))
    # Now matrix = L U R^dagger = D is diagonal, so U = L^dagger D R. Move D to the outputs
    # through L^dagger one MZI at a time, T^dagger D = D' T', which leaves U = D'' L' R.
    out = np.angle(np.diag(matrix))
    for u, theta, phi in reversed(left):
        out[u], out[u + 1], theta, phi = _output_phases(mzi(theta, phi).conj().T * np.exp(1j * out[u : u + 2]))
        right.append((theta, phi))
    angles = np.array(right)[mesh_layout(modes)[0]]
    return angles[:, 0], angles[:, 1], out


def mesh_params(unitary):
    """The mesh parameters of `unitary`, in `GROUPS` order, with ideal couplers."""
    theta, phi, out = decompose(unitary)
    return np.concatenate([theta, phi, out, np.zeros(2 * len(theta))])


def group_slices(modes):
    """The slice of the mesh parameters that each group of `GROUPS` takes."""
    sizes = [modes * (modes - 1) // 2] * 2 + [modes] + [modes * (modes - 1) // 2] * 2
    bounds = np.cumsum([0] + sizes)
    return {group: slice(start, stop) for group, start, stop in zip(GROUPS, bounds[:-1], bounds[1:])}


def mesh_unitary_jax(modes):
    """The unitary of the MZI mesh of `mesh_layout` as a JAX function of its parameters, in
    `GROUPS` order: phases theta and phi of each MZI, output phases, and the errors of the
    coupling angles of each MZI's first and second couplers (zero for 50:50 couplers)."""
    _, jnp = _jax()

    _, uppers, layers = mesh_layout(modes)
    slices = group_slices(modes)
    layers = [(np.flatnonzero(layers == layer), uppers[layers == layer]) for layer in np.unique(layers)]

    def couple(error, upper, lower):
        cos, sin = jnp.cos(jnp.pi / 4 + error)[:, None], jnp.sin(jnp.pi / 4 + error)[:, None]
        return cos * upper + 1j * sin * lower, 1j * sin * upper + cos * lower

    def unitary(params):
        theta, phi, out, first, second = (params[slices[group]] for group in GROUPS)
        matrix = jnp.eye(modes, dtype=jnp.complex128)
        for index, upper in layers:
            row_1, row_2 = couple(first[index], jnp.exp(1j * phi[index])[:, None] * matrix[upper], matrix[upper + 1])
            row_1, row_2 = couple(second[index], jnp.exp(1j * theta[index])[:, None] * row_1, row_2)
            matrix = matrix.at[upper].set(row_1).at[upper + 1].set(row_2)
        return jnp.exp(1j * out)[:, None] * matrix

    return unitary


def heralded_output_jax(problem):
    """The heralded output psi of `problem` as a JAX function of the unitary, with ||psi||^2 = P
    and |<t|psi>|^2 = F P, and the normalized target t."""
    _, jnp = _jax()
    from jax_slos_optimization import slos_gen_jax

    evolve = slos_gen_jax(problem.in_state.fock_states, problem.herald_states)
    amplitudes = jnp.asarray(problem.in_state.amplitudes, dtype=jnp.complex128)
    target = np.asarray(problem.target_vector, dtype=complex)
    return (lambda unitary: amplitudes @ evolve(unitary)), target / np.linalg.norm(target)


def scorer(problem):
    """JAX function of the mesh parameters returning the success probability P and the heralded
    infidelity ||(1 - |t><t|) psi||^2 / P of `problem`."""
    _, jnp = _jax()

    output, target = heralded_output_jax(problem)
    unitary = mesh_unitary_jax(problem.manifold.modes)

    def score(params):
        psi = output(unitary(params))
        prob = jnp.vdot(psi, psi).real
        residual = psi - target * jnp.vdot(target, psi)
        return prob, jnp.vdot(residual, residual).real / prob

    return score


def sensitivity(problem):
    """Compiled function of an optimum's mesh parameters returning, for each parameter p,
    ||(1 - |t><t|) d_p psi||^2 / P and d_p^2 P / P, and the same coefficient as the sum of the
    first for errors U -> U expm(iH), summed over an orthonormal basis of the algebra."""
    jax, jnp = _jax()
    from jax_slos_optimization import hermitian_from_coords_jax

    modes = problem.manifold.modes
    output, target = heralded_output_jax(problem)
    unitary = mesh_unitary_jax(modes)
    hermitian = hermitian_from_coords_jax(modes)

    def coefficients(params):
        def derivatives(direction):
            return jax.jvp(lambda x: jax.jvp(lambda y: output(unitary(y)), (x,), (direction,))[1], (params,), (direction,))

        first, second = jax.vmap(derivatives)(jnp.eye(params.size))
        matrix = unitary(params)
        psi = output(matrix)
        prob = jnp.vdot(psi, psi).real

        def orthogonal_norms(tangents):
            residual = tangents - (tangents @ target.conj())[:, None] * target
            return jnp.sum(residual.real**2 + residual.imag**2, axis=1) / prob

        prob_curvature = 2 * (jnp.sum(first.real**2 + first.imag**2, axis=1) + (second @ psi.conj()).real) / prob
        along_algebra = jax.vmap(lambda c: jax.jvp(output, (matrix,), (1j * matrix @ hermitian(c),))[1])(jnp.eye(modes**2))
        return orthogonal_norms(first), prob_curvature, jnp.sum(orthogonal_norms(along_algebra))

    return jax.jit(coefficients)


def error_draws(n_params, n_draws=N_DRAWS, seed=SEED):
    """Standard normal draws of the errors of `n_params` parameters, shape (n_draws, n_params).

    They come in pairs of opposite sign, and are rescaled so that their sample covariance is
    exactly the identity. A mean over them then has no sampling error in the terms of first and
    second order in the errors, which are all that matters at small sigma.
    """
    if n_draws < 2 * n_params:
        raise ValueError(f"{n_draws} draws cannot whiten {n_params} parameters; use at least {2 * n_params}.")
    half = np.random.default_rng(seed).standard_normal((n_draws // 2, n_params))
    values, vectors = np.linalg.eigh(half.T @ half / len(half))
    half = half @ (vectors / np.sqrt(values)) @ vectors.T
    return np.concatenate([half, -half])


def count_extreme(params, modes):
    """The MZIs of the mesh parameters `params` that are set to full cross or full bar."""
    sin_sq = np.sin(params[group_slices(modes)["theta"]] / 2) ** 2
    return int(np.sum(np.minimum(sin_sq, 1 - sin_sq) < EXTREME))


class LossyHerald:
    """Herald probability when every input photon survives with probability eta.

    P(eta) = sum_j A_j eta^j (1 - eta)^(n - j), where A_j adds up the herald probabilities of the
    input states left with j of the n photons, each times the number of ways of losing the others.
    A_n is the lossless P.

    Args:
        state: the input Fock state.
        herald: the photon numbers detected in the last modes.
    """

    def __init__(self, state, herald):
        from qoptcraft.algebra import photon_basis
        from qoptcraft.evolution import SlosGenEvolution

        herald = tuple(herald)
        self.photons = sum(state)
        signal_modes = len(state) - len(herald)
        weights = {}  # photons left: {input state left: weight}
        for left in product(*(range(n + 1) for n in state)):
            weights.setdefault(sum(left), {})[left] = float(prod(map(comb, state, left)))
        # The herald needs at least its own photons; the rest end in the other modes.
        self.levels = {
            photons: (
                SlosGenEvolution(list(states), [signal + herald for signal in photon_basis(signal_modes, photons - sum(herald))]),
                np.array(list(states.values())),
            )
            for photons, states in weights.items()
            if photons >= sum(herald)
        }

    def coefficients(self, unitary):
        """The coefficients A_0, ..., A_n of P(eta) for the interferometer `unitary`."""
        coeffs = np.zeros(self.photons + 1)
        for photons, (evolution, weights) in self.levels.items():
            amplitudes = evolution.evolve(unitary)  # (input states, outputs)
            coeffs[photons] = weights @ np.sum(amplitudes.real**2 + amplitudes.imag**2, axis=1)
        return coeffs

    def prob(self, coeffs, eta):
        """P(eta) from the coefficients."""
        j = np.arange(self.photons + 1)
        return (eta[:, None] ** j * (1 - eta[:, None]) ** (self.photons - j)) @ coeffs


class Evaluator:
    """The curves and coefficients of the optima of one problem (in the main process).

    Args:
        problem_name: a key of `PROBLEMS`.
    """

    def __init__(self, problem_name):
        jax, _ = _jax()

        self.problem, input_fock, herald = build_problem(problem_name)
        self.modes = self.problem.manifold.modes
        self.lossy = LossyHerald(input_fock, herald)
        self.draws = error_draws(2 * self.modes**2 - self.modes)
        score = scorer(self.problem)
        self.score = jax.jit(score)
        self.score_batch = jax.jit(jax.vmap(score))
        self.sensitivity = sensitivity(self.problem)
        self.slices = group_slices(self.modes)

    def curves(self, unitary):
        """Mean heralded infidelity and relative success probability of one optimum against
        `SIGMA` and against `LOSS`, and its coefficients."""
        params = mesh_params(unitary)
        prob_0, infid_0 = map(float, self.score(params))
        self.problem.update(unitary)
        fid, herald_prob = self.problem.fidelity(), self.problem.herald_prob()
        assert abs(prob_0 - herald_prob) < 1e-10 * herald_prob and abs(infid_0 - (1 - fid)) < 1e-9, "the mesh does not rebuild the optimum"

        infid, prob = np.empty(len(SIGMA)), np.empty(len(SIGMA))
        for i, sigma in enumerate(SIGMA):
            probs, infids = self.score_batch(params + sigma * self.draws)
            infid[i], prob[i] = float(np.mean(infids)), float(np.mean(probs)) / prob_0

        coeffs = self.lossy.coefficients(unitary)
        assert np.isclose(coeffs[-1], herald_prob, rtol=1e-10), "the lossless term is not the herald probability"
        eta = 1 - LOSS
        prob_loss = self.lossy.prob(coeffs, eta)
        return {
            "infidelity_vs_sigma": infid,
            "prob_vs_sigma": prob,
            "infidelity_vs_loss": 1 - eta**self.lossy.photons * fid * herald_prob / prob_loss,
            "prob_vs_loss": prob_loss / herald_prob,
        } | self.coefficients(unitary, params, coeffs)

    def coefficients(self, unitary, params=None, loss_coeffs=None):
        """An optimum's `COEFFICIENTS`: c, its part from the couplers, c for errors U -> U expm(iH),
        the coefficient of sigma^2 in the relative change of P, k and the MZIs at full cross or bar
        (`params` and `loss_coeffs`, its mesh parameters and `LossyHerald.coefficients`, if known)."""
        params = mesh_params(unitary) if params is None else params
        loss_coeffs = self.lossy.coefficients(unitary) if loss_coeffs is None else loss_coeffs
        per_param, prob_curvature, algebra = (np.asarray(value) for value in self.sensitivity(params))
        couplers = slice(self.slices["coupler_1"].start, None)
        return {
            "infidelity_coefficient": per_param.sum(),
            "coupler_coefficient": per_param[couplers].sum(),
            "algebra_coefficient": float(algebra),
            "prob_coefficient": prob_curvature.sum() / 2,
            "loss_coefficient": loss_coeffs[-2] / loss_coeffs[-1],
            "n_extreme": count_extreme(params, self.modes),
        }


_RETUNERS = {}  # problem: (score, value and gradient of the cost), compiled once per process


def _retuner(problem_name):
    """The compiled functions with which a worker re-tunes the phases of `problem_name`'s optima."""
    if problem_name not in _RETUNERS:
        jax, jnp = _jax()
        from jax_slos_optimization import stanisic_loss_jax

        problem = build_problem(problem_name)[0]
        loss, unitary = stanisic_loss_jax(problem), mesh_unitary_jax(problem.manifold.modes)
        cost = jax.value_and_grad(lambda phases, couplers: loss(unitary(jnp.concatenate([phases, couplers]))))
        _RETUNERS[problem_name] = (jax.jit(scorer(problem)), jax.jit(cost))
    return _RETUNERS[problem_name]


def retune(problem_name, unitary, chips):
    """Re-tune the phases of one optimum of `problem_name` on chips with coupler errors.

    Args:
        problem_name: a key of `PROBLEMS`.
        unitary: the optimum.
        chips: standard normal coupler errors, shape (chips, m (m - 1)), scaled by each sigma of
            `RETUNE_SIGMA`.

    Returns:
        An array of shape (len(RETUNE_SIGMA), chips, len(RETUNE_FIELDS)): the heralded
        infidelity and the success probability relative to the optimum's before and after
        re-tuning, and the iterations of BFGS.
    """
    from scipy.optimize import minimize

    score, cost = _retuner(problem_name)
    params = mesh_params(unitary)
    phases = params[: len(params) - chips.shape[1]]
    prob_0 = float(score(params)[0])

    def objective(x, couplers):
        value, grad = cost(x, couplers)
        return float(value), np.asarray(grad)

    results = np.empty((len(RETUNE_SIGMA), len(chips), len(RETUNE_FIELDS)))
    for (i, sigma), (j, chip) in product(enumerate(RETUNE_SIGMA), enumerate(chips)):
        couplers = sigma * chip
        prob, infid = map(float, score(np.concatenate([phases, couplers])))
        fit = minimize(objective, phases, args=(couplers,), jac=True, method="BFGS", options=RETUNE_OPTIONS)
        prob_after, infid_after = map(float, score(np.concatenate([fit.x, couplers])))
        results[i, j] = infid, prob / prob_0, infid_after, prob_after / prob_0, fit.nit
    return results


def _single_threaded_worker():
    """Keep each worker's XLA to one thread (NPROC sets the size of XLA's thread pool)."""
    os.environ["NPROC"] = "1"


def converged_optima(problem, runs, problem_name):
    """The final unitaries of the `runs` that meet the benchmark tables' convergence criterion."""
    optima = []
    for run in runs:
        problem.update(run.point)
        if 1 - problem.fidelity() < INFID_THRESH and problem.herald_prob() > PROB_THRESH[problem_name]:
            optima.append(run.point)
    return optima


def export_problem(problem_name, pool):
    """Save the curves of every optimizer on `problem_name` to data/noise_<problem_name>.npz,
    re-tuning the phases of `N_RETUNE` optima of each optimizer in `pool`."""
    evaluator = Evaluator(problem_name)
    modes = evaluator.modes
    rng = np.random.default_rng(SEED)
    chips = rng.standard_normal((N_CHIPS, modes * (modes - 1)))

    loaded = {}  # one file can hold several optimizers' runs
    optima, picked, jobs = {}, {}, {}
    for key in KEYS:
        path, name = source(key, problem_name)
        if path not in loaded:
            loaded[path] = load_results(path)
        runs = loaded[path][name]
        optima[key] = (len(runs), converged_optima(evaluator.problem, runs, problem_name))
        picked[key] = np.sort(rng.choice(len(optima[key][1]), min(N_RETUNE, len(optima[key][1])), replace=False))
        jobs[key] = [pool.submit(retune, problem_name, optima[key][1][i], chips) for i in picked[key]]
    del loaded

    columns, per_optimum, n_runs, n_optima, retuned, retuned_extreme = {}, {}, [], [], [], []
    for key in KEYS:
        t0 = perf_counter()
        runs, unitaries = optima[key]
        curves = [evaluator.curves(unitary) for unitary in unitaries]
        n_runs.append(runs)
        n_optima.append(len(unitaries))
        for entry in curves[0]:
            values = np.array([curve[entry] for curve in curves])  # (optima, grid) or (optima,)
            columns.setdefault(entry, []).append(np.percentile(values, PERCENTILES, axis=0))
            if entry in COEFFICIENTS:
                per_optimum.setdefault(entry, []).append(values)
        t1 = perf_counter()
        results = np.full((N_RETUNE, len(RETUNE_SIGMA), N_CHIPS, len(RETUNE_FIELDS)), np.nan)
        extreme = np.full(N_RETUNE, np.nan)
        for row, (i, job) in enumerate(zip(picked[key], jobs[key])):
            results[row] = job.result()
            extreme[row] = curves[i]["n_extreme"]
        retuned.append(results)
        retuned_extreme.append(extreme)
        print(f"  {SERIES[key][1]}: {len(unitaries)} optima of {runs} runs ({t1 - t0:.0f} s), "
              f"{len(picked[key])} re-tuned (waited {perf_counter() - t1:.0f} s)")
    target = PLOTS / "data" / f"noise_{problem_name}.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        series=np.array(KEYS),
        sigma=SIGMA,
        retune_sigma=RETUNE_SIGMA,
        loss=LOSS,
        percentiles=np.array(PERCENTILES),
        p_opt=P_OPT[problem_name],
        photons=evaluator.lossy.photons,
        n_draws=N_DRAWS,
        n_chips=N_CHIPS,
        n_mzis=modes * (modes - 1) // 2,
        n_runs=np.array(n_runs),
        n_optima=np.array(n_optima),
        retuned=np.stack(retuned),
        retuned_extreme=np.stack(retuned_extreme),
        **{entry: np.stack(values) for entry, values in columns.items()},
        **{f"optima_{entry}": np.concatenate(values) for entry, values in per_optimum.items()},
    )
    print(f"wrote {target.relative_to(BENCHMARKS.parent)}")


SHARED = ("sigma", "retune_sigma", "loss", "percentiles", "p_opt", "photons", "n_draws", "n_chips", "n_mzis")


def load_noise_data(problem):
    """The curves of data/noise_<problem>.npz by curve key, each a dict of its arrays (percentiles
    across its optima first; the re-tuning results by optimum, NaN past the last; under "optima",
    each of `COEFFICIENTS` for every optimum), with the shared grids and settings."""
    with np.load(PLOTS / "data" / f"noise_{problem}.npz") as file:
        data = dict(file)
    shared = {key: data[key] for key in SHARED}
    split = np.cumsum(data["n_optima"])[:-1]
    per_optimum = {key.removeprefix("optima_"): np.split(data.pop(key), split) for key in list(data) if key.startswith("optima_")}
    per_series = [key for key in data if key not in shared and key != "series"]
    return {
        str(name): shared | {key: data[key][k] for key in per_series} | {"optima": {entry: values[k] for entry, values in per_optimum.items()}}
        for k, name in enumerate(data["series"])
    }


def retuned_means(data):
    """The re-tuned optima of every optimizer in `data` (`load_noise_data` of a problem): the mean
    over the chips of each of `RETUNE_FIELDS`, shape (optima, sigma, field), and how many MZIs each
    optimum sets to full cross or full bar."""
    extreme = np.concatenate([data[key]["retuned_extreme"] for key in KEYS])
    retuned = np.concatenate([data[key]["retuned"] for key in KEYS])
    return retuned[~np.isnan(extreme)].mean(axis=2), extreme[~np.isnan(extreme)]


def retuned_groups(data, field):
    """Percentiles (`PERCENTILES`) of `field` after re-tuning against `RETUNE_SIGMA`, across the
    re-tuned optima of every optimizer in `data` that set no MZI to full cross or bar ("none") and
    across those that set some ("some")."""
    means, extreme = retuned_means(data)
    groups = {"none": extreme == 0, "some": extreme > 0}
    values = means[..., RETUNE_FIELDS.index(field)]
    return {group: np.percentile(values[mask], PERCENTILES, axis=0) for group, mask in groups.items() if mask.any()}


def median(curves, entry):
    """The median across the optima of `entry`."""
    return curves[entry][list(curves["percentiles"]).index(50)]


def summary_table():
    """A Markdown table of the main numbers of every problem, for QOptCraft's Riemannian BFGS
    (median across its optima; interquartile range in brackets), with the median number of MZIs
    at full cross or bar of each optimizer's optima."""
    lines = [
        "| | c | couplers | c, algebra | 1 − F at σ = 0.01 | σ at 1 − F = 1% | P/P0 − 1 at σ = 0.01 | k (loss) "
        "| MZIs at full cross/bar (" + ", ".join(SERIES[key][1] for key in KEYS) + ") |",
        "|---" * 9 + "|",
    ]
    for problem, title in PROBLEMS.items():
        curves = load_noise_data(problem)[KEYS[0]]
        percentiles = list(curves["percentiles"])
        quartiles = [percentiles.index(p) for p in BAND]
        c, coupler, algebra = (median(curves, entry) for entry in ("infidelity_coefficient", "coupler_coefficient", "algebra_coefficient"))
        c_low, c_high = curves["infidelity_coefficient"][quartiles]
        a_low, a_high = curves["algebra_coefficient"][quartiles]
        extreme = ", ".join(f"{median(data, 'n_extreme'):g}" for data in load_noise_data(problem).values())
        lines.append(
            f"| {title} | {c:.0f} [{c_low:.0f}, {c_high:.0f}] | {coupler / c:.0%} | {algebra:.1f} [{a_low:.1f}, {a_high:.1f}] "
            f"| {c * 1e-4:.2%} | {np.sqrt(0.01 / c):.4f} | {median(curves, 'prob_coefficient') * 1e-4:+.2%} "
            f"| {median(curves, 'loss_coefficient'):.1f} | {extreme} of {int(curves['n_mzis'])} |"
        )
    return "\n".join(lines)


def retuning_table(sigmas=(0.01, 0.02, 0.05)):
    """A Markdown table of the re-tuned optima of all three optimizers, split by whether they set
    any MZI to full cross or full bar: the median across the optima of their mean infidelity and
    P/P0 over the chips after re-tuning, and the best optimum's P/P0, at each of `sigmas`."""
    lines = [
        "| | MZIs at full cross/bar | optima | "
        + " | ".join(f"σ = {sigma}: 1 − F, P/P0 (best)" for sigma in sigmas)
        + " |",
        "|---" * (3 + len(sigmas)) + "|",
    ]
    for problem, title in PROBLEMS.items():
        data = load_noise_data(problem)
        means, extreme = retuned_means(data)
        columns = [list(data[KEYS[0]]["retune_sigma"]).index(sigma) for sigma in sigmas]
        infid, prob = RETUNE_FIELDS.index("infidelity"), RETUNE_FIELDS.index("prob")
        for label, group in (("none", extreme == 0), ("some", extreme > 0)):
            if group.any():
                cells = [
                    f"{np.median(means[group, i, infid]):.0e}, {np.median(means[group, i, prob]):.0%} ({np.max(means[group, i, prob]):.0%})"
                    for i in columns
                ]
                count = "" if label == "none" else f" ({int(np.min(extreme[group]))}–{int(np.max(extreme[group]))})"
                lines.append(f"| {title} | {label}{count} | {int(group.sum())} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------------------------

AXES = {"sigma": "Component error σ (rad)", "loss": "Photon loss 1 − η"}
METRICS = {"infidelity": ("Infidelity", "log"), "prob": ("Success probability P/P₀", "linear")}
# The small-x limit of the heralded infidelity: c sigma^2 (an optimum's fidelity is stationary
# under component errors) and k (1 - eta) (a loss's first order lets in states with fewer photons).
THEORY = {"sigma": ("infidelity_coefficient", 2), "loss": ("loss_coefficient", 1)}
THEORY_STYLE = {"color": THRESH_COLOR, "linestyle": (0, (1, 1.5))}
ROW_HEIGHT = 1.8

# The paper's figure (`plot_paper_figure`): the heralded infidelity against the component errors,
# up to SIGMA_MAX, and against the loss, one line per problem.
SIGMA_MAX = 0.1
PROBLEM_MARKERS = {"bell": "o", "noon": "s", "ghz": "^"}
# Clear of the optimizers' colors (SERIES) of the paper's other figures; the closest pair, Bell
# and GHZ, never meet
PROBLEM_COLORS = {"bell": "#e34948", "noon": "#4a3aa7", "ghz": "#008300"}
LINE_WIDTH = 1.0  # at the "paper" size
MARKER_SIZE = 3.0
PAPER_ROW_HEIGHT = 2.5  # two panels across the page

# `--all` (`plot_figure`): every problem in a column and, in rows, (metric, x axis), over the
# whole grids, with the re-tuned optima pooled across the optimizers: (label, line style) of each
# group of `retuned_groups`. An MZI at full cross or bar reflects 0% or 100% of the light.
ALL_ROWS = (("infidelity", "sigma"), ("prob", "sigma"), ("infidelity", "loss"), ("prob", "loss"))
RETUNED = {"none": ("Recalibrated, no MZI at 0 or 100%", "-"), "some": ("Recalibrated, MZIs at 0 or 100%", (0, (3, 1.5)))}
RETUNED_COLOR = "0.25"
RETUNED_MARKER = {"marker": "o", "markersize": 2.5}
LEGEND_COLUMNS = 3


def pooled(data, entry):
    """`entry` of `COEFFICIENTS` for every optimum of every optimizer in `data` (`load_noise_data`)."""
    return np.concatenate([data[key]["optima"][entry] for key in KEYS])


def _figure(size, rows, columns, row_height=ROW_HEIGHT, **subplots):
    """A figure at the width of `SIZES[size]` with `rows` x `columns` axes, each `row_height` high
    (in, at the "paper" size), under a legend's header, the style scale and the axes."""
    width, margin = SIZES[size]
    scale = (width - 2 * margin) / SIZES["paper"][0]
    height = 2 * margin + scale * (HEADER_HEIGHT + 0.15 + row_height * rows)
    fig = plt.figure(figsize=(width, height), layout="constrained")
    fig.get_layout_engine().set(rect=(margin / width, margin / height, 1 - 2 * margin / width, 1 - 2 * margin / height))
    content = fig.subfigures()
    return fig, content, scale, content.subplots(rows, columns, squeeze=False, **subplots)


def _style(size):
    """`STYLE` scaled to the width of `SIZES[size]`."""
    width, margin = SIZES[size]
    scale = (width - 2 * margin) / SIZES["paper"][0]
    return {key: value * scale if key.endswith(("size", "width")) else value for key, value in STYLE.items()}


def plot_paper_figure(size=SIZE, problems=tuple(PROBLEMS), sigma_max=SIGMA_MAX):
    """The paper's figure, at the width of `SIZES[size]`: the heralded infidelity of `problems`
    (a) against the component errors, up to `sigma_max`, and (b) against the loss, the median
    across the optima of the first of `KEYS`, with the limit of each from the median coefficient
    of all optima."""
    data = {problem: load_noise_data(problem) for problem in problems}
    with plt.rc_context(_style(size)):
        fig, content, scale, axes = _figure(size, 1, 2, row_height=PAPER_ROW_HEIGHT, sharey=True)
        errors, loss = axes[0]
        line = {problem: {"color": PROBLEM_COLORS[problem], "linewidth": LINE_WIDTH * scale, "markersize": MARKER_SIZE * scale}
                for problem in problems}
        for k, (ax, axis, x_max, title) in enumerate(((errors, "sigma", sigma_max, "Component errors"), (loss, "loss", np.inf, "Photon loss"))):
            entry, power = THEORY[axis]
            for problem in problems:
                first = data[problem][KEYS[0]]
                keep = first[axis] <= x_max * (1 + 1e-9)
                x = first[axis][keep]
                ax.plot(x, np.clip(median(first, f"infidelity_vs_{axis}")[keep], INFID_FLOOR, None), marker=PROBLEM_MARKERS[problem], **line[problem])
                limit = np.median(pooled(data[problem], entry)) * x**power
                ax.plot(x[limit < 1], limit[limit < 1], linewidth=THRESH_WIDTH * scale, zorder=0, **THEORY_STYLE | {"color": PROBLEM_COLORS[problem]})
            ax.set(xscale="log", yscale="log", xlabel=AXES[axis])
            ax.xaxis.set_major_locator(LogLocator(numticks=EVERY_DECADE))
            ax.set_title(f"({'ab'[k]})", loc="left", fontweight="bold")
            ax.set_title(title)
            ax.grid(True, which="major", color="0.92")
            ax.set_axisbelow(True)
        errors.set_ylabel(METRICS["infidelity"][0])

        # On top, centred over the gap between (a) and (b): the problems in a row and their limits
        # in a second one, a legend of its own under the first. Both go where the layout has
        # placed the axes, under an invisible two-row legend that makes the layout leave room.
        legend = {"frameon": False, "handlelength": 2.5}
        blank = Line2D([], [], linestyle="none")
        room = content.legend([blank, blank], [" ", " "], loc="outside upper center", **legend)
        fig.draw_without_rendering()
        to_content = content.transSubfigure.inverted()
        top = room.get_window_extent().transformed(to_content).y1
        center = (errors.get_window_extent().transformed(to_content).x1 + loss.get_window_extent().transformed(to_content).x0) / 2
        states = content.legend([Line2D([], [], marker=PROBLEM_MARKERS[problem], **line[problem]) for problem in problems],
                                [PROBLEMS[problem] for problem in problems], loc="upper center", bbox_to_anchor=(center, top),
                                borderaxespad=0, ncol=len(problems), **legend)
        fig.draw_without_rendering()
        box = states.get_window_extent().transformed(to_content)
        # Two legends' rows are 2 borderpad apart, a legend's own labelspacing
        gap = (2 * states.borderpad - states.labelspacing) * states.prop.get_size_in_points() / 72 * fig.dpi / content.bbox.height
        content.legend([Line2D([], [], linewidth=THRESH_WIDTH * scale, **THEORY_STYLE)], ["Small-error limits c σ² and k (1 − η)"],
                       loc="upper left", bbox_to_anchor=(box.x0, box.y0 + gap), borderaxespad=0, **legend)
    return fig


def plot_figure(size=SIZE, problems=tuple(PROBLEMS), rows=ALL_ROWS, sigma_max=None):
    """The figure of `--all`, with `problems` in columns and `rows` (pairs of `ALL_ROWS`), against
    sigma up to `sigma_max` (None: the whole grid), at the width of `SIZES[size]`."""
    x_max = {"sigma": np.inf if sigma_max is None else sigma_max * (1 + 1e-9), "loss": np.inf}
    data = {problem: load_noise_data(problem) for problem in problems}
    with plt.rc_context(_style(size)):
        fig, content, scale, axes = _figure(size, len(rows), len(problems))
        marker = {key: value * scale for key, value in RETUNED_MARKER.items() if key != "marker"} | {"marker": RETUNED_MARKER["marker"]}
        for i, (metric, axis) in enumerate(rows):
            ylabel, yscale = METRICS[metric]
            last = i == len(rows) - 1 or rows[i + 1][1] != axis
            for j, problem in enumerate(problems):
                ax = axes[i, j]
                first = data[problem][KEYS[0]]
                percentiles = list(first["percentiles"])
                lines = [  # (x, percentiles of y, color, line style, marker)
                    (data[problem][key][axis], data[problem][key][f"{metric}_vs_{axis}"], *SERIES[key][3:5], {})
                    for key in reversed(KEYS)  # the first curve on top, where curves coincide
                ]
                if axis == "sigma":
                    lines += [
                        (first["retune_sigma"], line, RETUNED_COLOR, RETUNED[group][1], marker)
                        for group, line in retuned_groups(data[problem], metric).items()
                    ]
                for x, line, color, linestyle, extra in lines:
                    x, line = x[x <= x_max[axis]], line[:, x <= x_max[axis]]
                    if metric == "infidelity":
                        line = np.clip(line, INFID_FLOOR, None)
                    low, mid, high = (line[percentiles.index(p)] for p in (BAND[0], 50, BAND[1]))
                    ax.fill_between(x, low, high, color=color, alpha=BAND_ALPHA, linewidth=0)
                    ax.plot(x, mid, color=color, linestyle=linestyle, **extra)
                if metric == "infidelity":
                    entry, power = THEORY[axis]
                    x = first[axis][first[axis] <= x_max[axis]]
                    theory = median(first, entry) * x**power
                    ax.plot(x[theory < 1], theory[theory < 1], linewidth=THRESH_WIDTH * scale, zorder=0, **THEORY_STYLE)
                    if axis == "loss":  # the problems' symmetries leave a uniform loss's effect unchanged
                        ax.text(0.97, 0.04, "All optima coincide", color="0.35", transform=ax.transAxes,
                                ha="right", va="bottom", fontsize="small")
                else:
                    ax.axhline(1, color=THRESH_COLOR, linewidth=THRESH_WIDTH * scale, zorder=0)
                ax.set(xscale="log", yscale=yscale)
                ax.xaxis.set_major_locator(LogLocator(numticks=EVERY_DECADE))
                if i > 0 and rows[i - 1][1] == axis:
                    ax.sharex(axes[i - 1, j])
                ax.set_xlabel(AXES[axis] if last else "")
                ax.tick_params(labelbottom=last)
                if yscale == "log":
                    if j > 0:
                        ax.sharey(axes[i, 0])
                    ax.tick_params(labelleft=j == 0)
                else:
                    ax.set_ylim(bottom=0)
                    ax.yaxis.set_major_formatter(lambda fraction, _: f"{100 * fraction:g}%")
                ax.grid(True, which="major", color="0.92")
                ax.set_axisbelow(True)
                ax.set_title(f"({'abcdefghijklmnopqrstuvwxyz'[i * len(problems) + j]})", loc="left", fontweight="bold")
            axes[i, 0].set_ylabel(ylabel)
        # How many optima each curve summarizes, in its color, in the empty lower left corner of the
        # success probabilities against sigma
        count_row = rows.index(("prob", "sigma"))
        for j, problem in enumerate(problems):
            axes[0, j].set_title(PROBLEMS[problem])
            counts = [(f"{int(data[problem][key]['n_optima'])} optima", SERIES[key][3]) for key in KEYS]
            _, extreme = retuned_means(data[problem])
            counts += [(f"recalibrated: {np.sum(extreme == 0)} + {np.sum(extreme > 0)}", RETUNED_COLOR)]
            for k, (text, color) in enumerate(reversed(counts)):
                axes[count_row, j].text(0.04, 0.04 + 0.09 * k, text, color=color, transform=axes[count_row, j].transAxes,
                                        ha="left", va="bottom", fontsize="small")

        settings = data[problems[0]][KEYS[0]]
        handles = [
            (Patch(color=SERIES[key][3], alpha=BAND_ALPHA, linewidth=0), Line2D([], [], color=SERIES[key][3], linestyle=SERIES[key][4]))
            for key in KEYS
        ]
        labels = [SERIES[key][2] for key in KEYS]
        handles += [
            (Patch(color=RETUNED_COLOR, alpha=BAND_ALPHA, linewidth=0), Line2D([], [], color=RETUNED_COLOR, linestyle=RETUNED[group][1], **marker))
            for group in RETUNED
        ]
        labels += [RETUNED[group][0] for group in RETUNED]
        handles += [
            Line2D([], [], color=THRESH_COLOR, linewidth=THRESH_WIDTH * scale),
            Line2D([], [], linewidth=THRESH_WIDTH * scale, **THEORY_STYLE),
        ]
        labels += ["Optimum's success probability", "Limits c σ² and k (1 − η)"]
        content.legend(
            row_major(handles, LEGEND_COLUMNS),
            row_major(labels, LEGEND_COLUMNS),
            loc="outside upper center",
            ncol=LEGEND_COLUMNS,
            frameon=False,
            handlelength=3,
            title=(
                f"Median and interquartile range across optima, each averaged over {int(settings['n_draws'])} draws of the errors\n"
                f"Recalibrated: phases re-optimized on {int(settings['n_chips'])} chips per σ whose couplers keep their errors "
                f"({len(settings['retuned'])} optima per optimizer, pooled)"
            ),
        )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--export", action="store_true", help="compute data/noise_<problem>.npz from the saved runs (needs QOptCraft and JAX)")
    parser.add_argument("--problems", nargs="+", default=list(PROBLEMS), choices=list(PROBLEMS), help="problems to export")
    parser.add_argument("--workers", type=int, default=WORKERS, help=f"processes that re-tune the phases (default: {WORKERS})")
    parser.add_argument("--format", default="pdf", help="file format of the figure (default: pdf)")
    parser.add_argument("--size", default=SIZE, choices=list(SIZES), help=f"figure size (default: {SIZE})")
    parser.add_argument("--all", action="store_true", help="draw every problem and row, over the whole grids, to noise_robustness_all")
    args = parser.parse_args()
    if args.export:
        os.environ.setdefault("NPROC", "1")  # the main process's XLA on one thread too
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(args.workers, mp_context=context, initializer=_single_threaded_worker) as pool:
            for problem in args.problems:
                print(PROBLEMS[problem])
                export_problem(problem, pool)
        return
    if args.all:
        path = PLOTS / f"noise_robustness_all.{args.format}"
        figure = plot_figure(args.size)
    else:
        path = PLOTS / f"noise_robustness.{args.format}"
        figure = plot_paper_figure(args.size)
    figure.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    print(f"wrote {path.relative_to(BENCHMARKS.parent)}")
    print(summary_table())
    print()
    print(retuning_table())


if __name__ == "__main__":
    main()
