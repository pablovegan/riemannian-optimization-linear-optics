"""Automatic-differentiation baseline running on QOptCraft's own SLOS_gen.

`JaxStanisicCost` computes QOptCraft's `StanisicCost` in JAX on the same SLOS_gen schedule that
QOptCraft uses, and differentiates it by reverse-mode AD instead of QOptCraft's adjoint pass.
With the simulator fixed, the two ingredients of the Riemannian optimizer can be told apart:

- gradient: `JaxStanisicCost` is a qoptcraft `Cost`, so qoptcraft's Riemannian optimizers run on
  it unchanged, with the AD gradient in place of the adjoint one;
- geometry: `JaxEuclideanOptimizer` runs scipy's BFGS over circuit parameters (Clements mesh, or
  algebra coordinates through the exponential or the Cayley map) with the AD gradient, starting
  from the Haar-random parameters of `HAAR_PARAMS`.
"""

from time import perf_counter

import jax
import jax.numpy as jnp
import jax.scipy.linalg
import numpy as np
from scipy.optimize import minimize

from qoptcraft.algebra import (
    algebra_cayley_haar_params,
    algebra_cayley_params,
    algebra_exp_params,
    algebra_haar_params,
)
from qoptcraft.evolution.fock_evolution import (  # private: hence the pinned qoptcraft
    _build_masked_lattice,
    _build_placement_tree,
)
from qoptcraft.optical_elements import clements_from_params, clements_haar_params
from qoptcraft.optical_elements.clements_decomp import beam_splitter_positions
from qoptcraft.optimization import Cost, HeraldedStatePrep, OptimizerResult

jax.config.update("jax_enable_x64", True)

MACHINE_EPS = np.finfo(np.float64).eps


def slos_gen_jax(input_states, output_states):
    """SLOS_gen [1] in JAX, on the masked lattice and placement tree that QOptCraft's
    `fock_evolution_slos_gen` builds for the same states.

    [1] N. Heurtel, S. Mansfield, J. Senellart and B. Valiron, Strong simulation of linear optical
        processes, Comput. Phys. Commun. 291, 108848 (2023), arXiv:2206.10549.

    Args:
        input_states: Fock states to evolve, all with the same number of photons.
        output_states: Fock states whose amplitudes are computed.

    Returns:
        A function mapping a scattering matrix to the amplitudes, an array of shape
        (len(input_states), len(output_states)).
    """
    inputs = tuple(map(tuple, input_states))
    outputs = tuple(map(tuple, output_states))
    modes, photons = len(inputs[0]), sum(inputs[0])
    level_offsets, occupations, parents = _build_masked_lattice(modes, photons, outputs)
    steps, node_levels, node_offsets, final_positions = _build_placement_tree(modes, photons, inputs, outputs)
    # final_positions indexes QOptCraft's buffer of all node vectors, node n starting at node_offsets[n].
    input_final_nodes = (np.searchsorted(node_offsets, final_positions[:, 0], side="right") - 1).tolist()
    output_order = final_positions[0] - node_offsets[input_final_nodes[0]]

    schedule = []  # one photon added per step, Eq. (6) of [1]
    for parent_node, child_node, mode, src_occ in steps:
        level = node_levels[child_node]
        rows = slice(level_offsets[level], level_offsets[level + 1])
        weights = np.sqrt(occupations[rows] / (src_occ + 1))
        # parents is -1 where t_i = 0; the weight vanishes there, so any index will do.
        level_parents = np.maximum(parents[rows], 0)
        schedule.append((int(parent_node), int(child_node), int(mode), level_parents, weights))

    def evolve(scattering):
        amplitudes = {0: jnp.ones(1, dtype=scattering.dtype)}  # the vacuum
        for parent_node, child_node, mode, parents, weights in schedule:
            # Without the barrier, XLA fuses the gathers and recomputes every earlier level.
            amplitudes[child_node] = jax.lax.optimization_barrier(
                jnp.sum(amplitudes[parent_node][parents] * weights * scattering[:, mode], axis=1)
            )
        return jnp.stack([amplitudes[node][output_order] for node in input_final_nodes])

    return evolve


def stanisic_loss_jax(problem: HeraldedStatePrep, alpha: float = 1e-3, beta: int = 4):
    """JAX counterpart of `StanisicCost(problem, alpha, beta)`, as a function of the unitary.

    Args:
        problem: the heralded state preparation to score.
        alpha: exponent of the herald probability P.
        beta: exponent of the conditional fidelity F.

    Returns:
        A function mapping a scattering matrix to L = -P^alpha * F^beta, with F = 0 when P vanishes.
    """
    prob_and_joint_fidelity = _heralded_state_jax(problem)

    def loss(scattering):
        prob, fid_unnormalized = prob_and_joint_fidelity(scattering)
        vanishing = prob < MACHINE_EPS
        fid = jnp.where(vanishing, 0.0, fid_unnormalized / jnp.where(vanishing, 1.0, prob))
        return -(prob**alpha) * fid**beta

    return loss


def _heralded_state_jax(problem: HeraldedStatePrep):
    """The herald probability P and the joint overlap |<target, herald|phi(S)|in>|^2 of a
    heralded state preparation, as a function of the scattering matrix S."""
    evolve = slos_gen_jax(problem.in_state.fock_states, problem.herald_states)
    in_amplitudes = jnp.asarray(problem.in_state.amplitudes, dtype=jnp.complex128)
    target = jnp.asarray(problem.target_vector, dtype=jnp.complex128)

    def prob_and_joint_fidelity(scattering):
        out = in_amplitudes @ evolve(scattering)
        overlap = jnp.vdot(out, target)
        return jnp.sum(out.real**2 + out.imag**2), overlap.real**2 + overlap.imag**2

    return prob_and_joint_fidelity


def hermitian_from_coords_jax(modes: int):
    """JAX counterpart of `qoptcraft.algebra.basis.hermitian_from_coords`.

    Returns:
        A function mapping coordinates c to H = sum_k c_k b_k, with b_k the orthonormal basis of
        `unitary_algebra_basis`: for each row i, the diagonal element and then, for every j < i,
        the symmetric and antisymmetric elements of (i, j).
    """
    diag_pos, rows, cols, sym_pos = [], [], [], []
    pos = 0
    for i in range(modes):
        diag_pos.append(pos)
        pos += 1
        for j in range(i):
            rows.append(i)
            cols.append(j)
            sym_pos.append(pos)
            pos += 2
    diag = np.arange(modes)
    diag_pos, rows, cols, sym_pos = (np.array(x, dtype=np.int64) for x in (diag_pos, rows, cols, sym_pos))

    def hermitian(coords):
        off_diag = (coords[sym_pos] + 1j * coords[sym_pos + 1]) / np.sqrt(2)
        matrix = jnp.zeros((modes, modes), dtype=jnp.complex128).at[diag, diag].set(coords[diag_pos])
        return matrix.at[rows, cols].set(off_diag).at[cols, rows].set(off_diag.conj())

    return hermitian


def clements_from_params_jax(modes: int):
    """JAX counterpart of `qoptcraft.optical_elements.clements_from_params`, with its default
    'fldzhyan' beam splitters.

    Returns:
        A function mapping the modes**2 parameters to the interferometer unitary.
    """
    positions = beam_splitter_positions(modes)
    # The beam splitters of a mesh column act on disjoint pairs of modes: one vectorized layer each.
    layers = []
    for column in range(modes):
        index = np.array([k for k, (col, _) in enumerate(positions) if col == column], dtype=np.int64)
        if len(index):
            layers.append((index, np.array([positions[k][1] for k in index], dtype=np.int64)))

    def unitary(params):
        matrix = jnp.eye(modes, dtype=jnp.complex128)
        for index, upper in layers:
            angle = params[2 * index][:, None]
            phase = jnp.exp(1j * params[2 * index + 1])[:, None]
            sin, cos = jnp.sin(angle), jnp.cos(angle)
            row_1, row_2 = matrix[upper], matrix[upper + 1]
            matrix = matrix.at[upper].set(phase * sin * row_1 + cos * row_2)
            matrix = matrix.at[upper + 1].set(phase * cos * row_1 - sin * row_2)
        return jnp.exp(1j * params[2 * len(positions) :])[:, None] * matrix

    return unitary


def algebra_exp_params_jax(modes: int):
    """JAX counterpart of `qoptcraft.algebra.algebra_exp_params`: U = expm(iH).

    Returns:
        A function mapping the modes**2 algebra coordinates of H to the unitary.
    """
    hermitian = hermitian_from_coords_jax(modes)

    def unitary(params):
        return jax.scipy.linalg.expm(1j * hermitian(params))

    return unitary


def algebra_cayley_params_jax(modes: int):
    """JAX counterpart of `qoptcraft.algebra.algebra_cayley_params`: U = (I - iH)^-1 (I + iH).

    Returns:
        A function mapping the modes**2 algebra coordinates of H to the unitary.
    """
    hermitian = hermitian_from_coords_jax(modes)
    eye = jnp.eye(modes, dtype=jnp.complex128)

    def unitary(params):
        matrix = hermitian(params)
        return jnp.linalg.solve(eye - 1j * matrix, eye + 1j * matrix)

    return unitary


# name: (JAX map the gradient is taken through, qoptcraft's NumPy map the results are built with)
PARAMETRIZATIONS = {
    "clements": (clements_from_params_jax, clements_from_params),
    "exp": (algebra_exp_params_jax, algebra_exp_params),
    "cayley": (algebra_cayley_params_jax, algebra_cayley_params),
}

# name: parameters of a Haar-random unitary, as `HAAR_PARAMS[name](modes, rng)`
HAAR_PARAMS = {
    "clements": clements_haar_params,
    "exp": algebra_haar_params,
    "cayley": algebra_cayley_haar_params,
}


def _compile(fn, example):
    """Jit `fn` and compile it on `example`, so that no timed run pays for the compilation."""
    compiled = jax.jit(fn)
    jax.block_until_ready(compiled(example))
    return compiled


class JaxStanisicCost(Cost):
    """`StanisicCost` computed in JAX on QOptCraft's SLOS_gen schedule and differentiated by AD.

    A drop-in replacement for `StanisicCost(problem, alpha, beta)` in qoptcraft's Riemannian
    optimizers. Each evaluation computes the cost and its gradient together.

    Args:
        problem: the heralded state preparation to score.
        alpha: exponent of the success probability P in L = -P^alpha * F^beta.
        beta: exponent of the conditional fidelity F.
    """

    def __init__(self, problem: HeraldedStatePrep, alpha: float = 1e-3, beta: int = 4) -> None:
        self.problem = problem
        self.manifold = problem.manifold
        self.loss = stanisic_loss_jax(problem, alpha, beta)
        modes = problem.manifold.modes
        hermitian = hermitian_from_coords_jax(modes)

        # The curve c -> S (I + iH(c)) leaves S with the same velocity as S expm(iH(c)), so its
        # AD gradient at c = 0 gives the Riemannian gradient.
        def along_algebra(coords, point):
            return self.loss(point + 1j * point @ hermitian(coords))

        def value_and_riemannian_grad(point):
            value, grad_coords = jax.value_and_grad(along_algebra)(jnp.zeros(modes**2), point)
            return value, hermitian(grad_coords)

        t0 = perf_counter()
        self._value_and_grad = _compile(value_and_riemannian_grad, np.eye(modes, dtype=np.complex128))
        self.compile_time = {"riemannian": perf_counter() - t0}
        self._value_and_grad_params = {}

    def update(self, point):
        value, grad = self._value_and_grad(point)
        self._cost, self._riemannian_grad = float(value), grad

    def _value(self):
        return self._cost

    def _grad(self):
        return np.asarray(self._riemannian_grad)

    def value_and_grad_params(self, parametrization: str):
        """Compiled function returning the cost and its gradient with respect to the circuit
        parameters of `parametrization` (a key of `PARAMETRIZATIONS`), built on first use."""
        if parametrization not in self._value_and_grad_params:
            modes = self.manifold.modes
            unitary = PARAMETRIZATIONS[parametrization][0](modes)
            t0 = perf_counter()
            self._value_and_grad_params[parametrization] = _compile(
                jax.value_and_grad(lambda params: self.loss(unitary(params))), np.zeros(modes**2)
            )
            self.compile_time[parametrization] = perf_counter() - t0
        return self._value_and_grad_params[parametrization]


class JaxEuclideanOptimizer:
    """scipy's BFGS over circuit parameters, with the AD gradient of a `JaxStanisicCost`.

    Args:
        parametrization: "clements" for the beam-splitter mesh of `clements_from_params`,
            "exp" for the algebra coordinates of `algebra_exp_params` (U = expm(iH)), or
            "cayley" for those of `algebra_cayley_params` (the Cayley transform of H).
        options: passed verbatim to scipy.optimize.minimize.
    """

    def __init__(self, parametrization: str = "clements", options: dict | None = None) -> None:
        if parametrization not in PARAMETRIZATIONS:
            raise ValueError(f"parametrization must be one of {list(PARAMETRIZATIONS)}, got {parametrization!r}.")
        self.parametrization = parametrization
        self.parametrize = PARAMETRIZATIONS[parametrization][1]
        self.options = {"maxiter": 1000, "gtol": 1e-8} if options is None else options

    def minimize(
        self,
        cost: JaxStanisicCost,
        init_params,
        *,
        verbose: bool = False,
        callback=None,
    ) -> OptimizerResult:
        value_and_grad = cost.value_and_grad_params(self.parametrization)  # compiled before the clock starts
        cost_array = []

        def objective(params):
            value, grad = value_and_grad(params)
            cost_array.append(float(value))
            return cost_array[-1], np.asarray(grad)

        def _callback(params):
            if verbose:
                print(f"iter {len(cost_array):4d} | cost = {cost_array[-1]:.6e}")
            if callback is not None:
                callback(params)

        t0 = perf_counter()
        result = minimize(
            objective, init_params, method="BFGS", jac=True, options=self.options, callback=_callback
        )
        t_final = perf_counter() - t0

        return OptimizerResult(
            point=self.parametrize(result.x),
            cost_array=cost_array,
            iterations=result.nit,
            init_point=self.parametrize(init_params),
            message=result.message,
            n_evals=result.nfev,
            time=t_final,
        )


def consistency_check(jax_cost: JaxStanisicCost, reference: Cost, n_points: int = 10, seed=None) -> dict:
    """Largest deviations of `jax_cost` from QOptCraft's `reference` cost at random points.

    Compares the costs and the Riemannian gradients at Haar-random unitaries, and the JAX
    parametrizations with QOptCraft's NumPy ones at random parameters.

    Returns:
        A dict with the largest relative error of the cost, of the gradient (in norm), and the
        largest entrywise error of each parametrization.
    """
    rng = np.random.default_rng(seed)
    modes = jax_cost.manifold.modes
    errors = {"cost": 0.0, "gradient": 0.0} | {name: 0.0 for name in PARAMETRIZATIONS}
    for _ in range(n_points):
        point = jax_cost.manifold.random_point(seed=rng)
        value, ref_value = jax_cost(point), reference(point)
        grad, ref_grad = jax_cost._grad(), reference._grad()
        errors["cost"] = max(errors["cost"], abs(value - ref_value) / abs(ref_value))
        errors["gradient"] = max(errors["gradient"], np.linalg.norm(grad - ref_grad) / np.linalg.norm(ref_grad))
        params = rng.uniform(-np.pi, np.pi, modes**2)
        for name, (jax_map, numpy_map) in PARAMETRIZATIONS.items():
            deviation = np.max(np.abs(np.asarray(jax_map(modes)(params)) - numpy_map(params)))
            errors[name] = max(errors[name], deviation)
    return {name: float(error) for name, error in errors.items()}
