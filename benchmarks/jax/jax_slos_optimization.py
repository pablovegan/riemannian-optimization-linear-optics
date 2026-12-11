"""Automatic-differentiation baseline running on QOptCraft's own SLOS_gen.

QOptCraft's heralded state preparation (`HeraldedStatePrep` scored by `StanisicCost`) evolves
the input with SLOS_gen and differentiates the result with a hand-derived adjoint pass.
`JaxStanisicCost` computes the same loss in JAX on the very same SLOS_gen schedule, read from
QOptCraft's own precomputation (the masked lattice of the herald states, the shared-prefix trie
of the inputs and the order of the photon-addition steps), so its forward pass runs the same
steps over the same lattice as QOptCraft's numba kernel. Its gradient comes from reverse-mode
automatic differentiation instead.

With the simulator fixed, the two ingredients of the Riemannian optimizer can be told apart:

- gradient: `JaxStanisicCost` is a qoptcraft `Cost`, so qoptcraft's Riemannian optimizers run on
  it unchanged, with the AD gradient in place of the adjoint one;
- geometry: `JaxEuclideanOptimizer` runs scipy's BFGS over the circuit parameters of qoptcraft's
  `EuclideanOptimizer` (Clements mesh or Cayley algebra coordinates), with the AD gradient in
  place of finite differences.
"""

from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from qoptcraft.algebra import algebra_cayley_params
from qoptcraft.evolution.fock_evolution import (  # private: hence the pinned qoptcraft
    _build_masked_lattice,
    _slos_gen_trie,
)
from qoptcraft.optical_elements import clements_from_params
from qoptcraft.optical_elements.clements_decomp import beam_splitter_positions
from qoptcraft.optimization import Cost, HeraldedStatePrep, OptimizerResult

jax.config.update("jax_enable_x64", True)

MACHINE_EPS = np.finfo(np.float64).eps


def slos_gen_jax(input_states, output_states):
    """JAX counterpart of `qoptcraft.evolution.fock_evolution_slos_gen` for fixed states.

    Runs the photon-addition steps QOptCraft precomputes for these states, each one the
    vectorized form of its numba `_slos_step` (which skips the missing parents that this
    form multiplies by a zero weight):

        amp_out[t] = sum_i sqrt(t_i / (src_occ + 1)) * U[i, mode] * amp_in[t - e_i]

    Args:
        input_states: Fock states to evolve, all with the same number of photons.
        output_states: Fock states whose amplitudes are computed.

    Returns:
        A function mapping a scattering matrix to the (len(input_states), len(output_states))
        amplitudes, as `fock_evolution_slos_gen` returns them for a list of inputs.
    """
    inputs = tuple(map(tuple, input_states))
    outputs = tuple(map(tuple, output_states))
    modes, photons = len(inputs[0]), sum(inputs[0])
    # The lattice stores its levels back to back: level k is rows level_offsets[k]:level_offsets[k + 1]
    # of `occupations` and `parents`, the latter indexing into level k - 1 (-1 where mode i is empty).
    level_offsets, occupations, parents = _build_masked_lattice(modes, photons, outputs)
    steps, node_levels, node_offsets, final_positions = _slos_gen_trie(modes, photons, inputs, outputs)
    # QOptCraft lays the node vectors out back to back in one buffer, node n starting at node_offsets[n],
    # and final_positions[c, o] is where output o of input c sits in it. Every node vector is nonempty,
    # so the offsets increase strictly and locate each input's final node and the output order.
    input_final_nodes = (np.searchsorted(node_offsets, final_positions[:, 0], side="right") - 1).tolist()
    output_order = final_positions[0] - node_offsets[input_final_nodes[0]]

    schedule = []
    for parent_node, child_node, mode, src_occ in steps:
        level = node_levels[child_node]
        rows = slice(level_offsets[level], level_offsets[level + 1])
        weights = np.sqrt(occupations[rows] / (src_occ + 1))
        # A state has no parent along mode i exactly when t_i = 0, where the weight vanishes,
        # so any amplitude can stand in for the missing parent: index 0 does.
        level_parents = np.maximum(parents[rows], 0)
        schedule.append((int(parent_node), int(child_node), int(mode), level_parents, weights))

    def evolve(scattering):
        amplitudes = {0: jnp.ones(1, dtype=scattering.dtype)}  # the vacuum, root of the trie
        for parent_node, child_node, mode, parents, weights in schedule:
            gathered = amplitudes[parent_node][parents]  # (states at the next level, modes)
            # The barrier stores each level, as SLOS does. Otherwise XLA fuses the chain of
            # gathers and recomputes every earlier level once per amplitude that reads it,
            # which made the 6-photon GHZ forward pass ~1000 times slower.
            amplitudes[child_node] = jax.lax.optimization_barrier(
                jnp.sum(gathered * weights * scattering[:, mode], axis=1)
            )
        return jnp.stack([amplitudes[node][output_order] for node in input_final_nodes])

    return evolve


def stanisic_loss_jax(problem: HeraldedStatePrep, alpha: float = 1e-3, beta: int = 4):
    """JAX counterpart of `StanisicCost(problem, alpha, beta)`, as a function of the unitary.

    Computes what `HeraldedStatePrep` does: the amplitudes of the herald states, their norm
    (the herald probability P) and their overlap with the target, which gives the conditional
    fidelity F = |<target|out>|^2 / P, set to 0 when P vanishes.

    Returns:
        A function mapping a scattering matrix to L = -P^alpha * F^beta.
    """
    evolve = slos_gen_jax(problem.in_state.fock_states, problem.herald_states)
    in_amplitudes = jnp.asarray(problem.in_state.amplitudes, dtype=jnp.complex128)
    target = jnp.asarray(problem.target_vector, dtype=jnp.complex128)

    def loss(scattering):
        out = in_amplitudes @ evolve(scattering)
        prob = jnp.sum(out.real**2 + out.imag**2)
        overlap = jnp.vdot(out, target)
        fid_unnormalized = overlap.real**2 + overlap.imag**2
        vanishing = prob < MACHINE_EPS
        fid = jnp.where(vanishing, 0.0, fid_unnormalized / jnp.where(vanishing, 1.0, prob))
        return -(prob**alpha) * fid**beta

    return loss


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
    'fldzhyan' beam splitters. The beam splitters of a mesh column act on disjoint pairs of
    modes, so each column is applied as one vectorized layer.

    Returns:
        A function mapping the modes**2 parameters to the interferometer unitary.
    """
    positions = beam_splitter_positions(modes)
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
    "algebra": (algebra_cayley_params_jax, algebra_cayley_params),
}


def _compile(fn, example):
    """Jit `fn` and compile it on `example`, so that no timed run pays for the compilation."""
    compiled = jax.jit(fn)
    jax.block_until_ready(compiled(example))
    return compiled


class JaxStanisicCost(Cost):
    """`StanisicCost` computed in JAX on QOptCraft's SLOS_gen schedule and differentiated by AD.

    A drop-in replacement for `StanisicCost(problem, alpha, beta)` in qoptcraft's Riemannian
    optimizers. Their gradient is the hermitian G with <G, X> = d/dt L(S expm(itX)) at t = 0
    for every hermitian X. It is the reverse-mode gradient of c -> L(S (I + iH(c))) at c = 0,
    with H(c) the hermitian matrix of algebra coordinates c: that curve leaves S with the same
    velocity S iH as the exponential, so both have the same derivative there.

    Every evaluation returns the cost and its gradient from one compiled call, as scipy does
    with a `jac=True` objective. Evaluating lazily like QOptCraft (the value at every trial
    point, the gradient only when the line search asks for it) costs a second call, which
    recomputes the forward pass, and timed slower on the converged runs of the Bell, NOON and
    GHZ benchmarks.

    `value_and_grad_params` gives `JaxEuclideanOptimizer` the same loss as a function of the
    circuit parameters.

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

    The counterpart of qoptcraft's `EuclideanOptimizer`, which hands scipy no gradient so that
    it falls back on finite differences, and with the same interface: `traced_minimize` drives
    both, and `parametrize` builds the unitary of a parameter vector.

    Args:
        parametrization: "clements" for the beam-splitter mesh of `clements_from_params`, or
            "algebra" for the Cayley algebra coordinates of `algebra_cayley_params`.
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
