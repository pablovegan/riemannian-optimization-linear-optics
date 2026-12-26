from __future__ import annotations

from time import perf_counter

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

import mrmustard.math as mm
import mrmustard.lab as lab

mm.change_backend("jax")

from mrmustard import settings              # noqa: E402
from mrmustard.parameters import Variable   # noqa: E402
from mrmustard.training import Optimizer    # noqa: E402

settings.PROGRESSBAR = False

from qoptcraft.state import PureState, Fock  # noqa: E402
from qoptcraft.optimization import OptimizerResult  # noqa: E402


def _fock_state(fock: tuple[int, ...], cutoffs: list[int], modes: range | list[int] | None = None):
    """Multi-mode lab.Number product state for one Fock occupation pattern.

    `modes` defaults to `range(len(fock))`; pass an explicit sequence to place
    the pattern on a different (e.g. non-zero-based) set of mode indices.
    """
    modes = range(len(fock)) if modes is None else modes
    modes = list(modes)
    state = lab.Number(mode=modes[0], n=fock[0], cutoff=cutoffs[0] - 1)
    for mode, n, cutoff in zip(modes[1:], fock[1:], cutoffs[1:]):
        state = state.contract(lab.Number(mode=mode, n=n, cutoff=cutoff - 1))
    return state


@eqx.filter_jit
def _step_and_grad_norm(optim, cost_fn, by_optimizing, opt_state):
    """`Optimizer.make_step` for one unitary Variable, also returning the Frobenius norm of the
    Riemannian gradient at the point it steps from: skew(U^dag conj(dL/dU)), the update
    direction of `update_unitary`, whose norm is the one QOptCraft's `tol_grad` tests."""
    loss_value, grads = jax.value_and_grad(cost_fn, argnums=tuple(range(len(by_optimizing))))(*by_optimizing)
    conj_grads = jax.tree.map(jnp.conj, grads)
    updates, new_opt_state = optim.update(conj_grads, opt_state, by_optimizing)
    new_by_optimizing = eqx.apply_updates(by_optimizing, updates)
    [var], [grad] = by_optimizing, conj_grads
    grad_norm = jnp.linalg.norm(mm.euclidean_to_unitary(var.value, grad.value))
    return new_by_optimizing, new_opt_state, loss_value, grad_norm


class _TimedOptimizer(Optimizer):
    """MrMustard's Optimizer, timestamping each step and also stopping once the norm of the
    Riemannian gradient falls below `tol_grad`.

    `should_stop` runs once before every step and once after the last one, so its calls
    line up with the iterates kept by `parameter_history` (initial point first). A point whose
    gradient is below `tol_grad` is not stepped from: `make_step` returns it unchanged, so the
    loop records it twice, and `stop_message` says why the run ended.
    """

    def __init__(self, tol_grad: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        self.tol_grad = tol_grad
        self.step_times = []
        self.stop_message = None

    def make_step(self, optim, cost_fn, by_optimizing, opt_state):
        new_by_optimizing, new_opt_state, loss_value, grad_norm = _step_and_grad_norm(
            optim, cost_fn, by_optimizing, opt_state
        )
        if grad_norm < self.tol_grad:
            self.stop_message = "Gradient norm tolerance reached."
            return by_optimizing, opt_state, loss_value
        return new_by_optimizing, new_opt_state, loss_value

    def should_stop(self, max_steps: int) -> bool:
        self.step_times.append(perf_counter())
        if self.stop_message is not None:
            return True
        if super().should_stop(max_steps):
            reached_max = max_steps != 0 and len(self.opt_history) > max_steps
            self.stop_message = "Maximum number of iterations reached." if reached_max else "Loss is stable."
            return True
        return False


class MrMustardOptimizer:
    """MrMustard Riemannian optimizer for heralded state prep."""

    def __init__(
        self,
        in_state: PureState,
        target_state: PureState,
        herald: Fock,
        *,
        cutoffs: list[int] | None = None,
        cost_type: str = "gubarev",
        alpha: float = 1e-3,
        beta: float = 4,
    ) -> None:
        self._parse_qoptcraft(in_state, target_state, herald, cutoffs)
        if cost_type not in ("gubarev", "piecewise"):
            raise ValueError(f"cost_type must be 'gubarev' or 'piecewise', got {cost_type!r}.")
        self.cost_type = cost_type
        self.alpha = alpha
        self.beta = beta

    def _cost_from_fid_prob(self, fid, prob):
        """fid is the *heralded* fidelity (already divided by prob), matching
        both cost() implementations below."""
        if self.cost_type == "piecewise":
            infid = 1 - fid
            return jnp.where(infid < self.min_infid, infid - self.lagrange_multiplier * prob, infid)
        return -(prob ** self.alpha) * (fid ** self.beta)

    def _parse_qoptcraft(
        self,
        in_state: PureState,
        target_state: PureState,
        herald: Fock,
        cutoffs: list[int] | None,
    ) -> None:
        """Parse qoptcraft PureStates into the MrMustard objects the cost needs."""
        self.modes = in_state.modes
        self.herald_pattern = herald.fock_states[0]

        if cutoffs is None:
            signal_modes = self.modes - herald.modes
            signal_cutoff = in_state.photons - herald.photons + 1
            base = [signal_cutoff] * signal_modes + [n + 1 for n in self.herald_pattern]
            # Widen per mode if in_state itself occupies that mode more than the
            # herald-conditioned bound above (the bound only constrains the output
            # after the interferometer, not the input pattern).
            max_input = [max(fock[i] for fock in in_state.fock_states) for i in range(self.modes)]
            cutoffs = [max(b, n + 1) for b, n in zip(base, max_input)]
        if len(cutoffs) != self.modes:
            raise ValueError(f"cutoffs must have length {self.modes} (in_state.modes), got {len(cutoffs)}.")
        self.cutoffs = cutoffs

        self.input_terms = [
            (_fock_state(fock, self.cutoffs), amp)
            for fock, amp in zip(in_state.fock_states, in_state.amplitudes)
        ]
        self.target_terms = list(zip(target_state.fock_states, target_state.amplitudes))

    def cost(self, unitary):
        """Gubarev cost function."""
        gate = lab.Interferometer(modes=tuple(range(self.modes)), unitary=unitary)
        for wire, cutoff in zip(gate.wires.output.ket, self.cutoffs):
            wire.fock_shape = cutoff
        state_vector = None
        for state, amp in self.input_terms:
            out = (state >> gate).fock_array(shape=self.cutoffs)
            state_vector = out * amp if state_vector is None else state_vector + out * amp
        signal = state_vector[(...,) + self.herald_pattern]   # fix the trailing herald modes
        prob = mm.sum(mm.abs(signal) ** 2)
        overlap = sum(amp * signal[fock] for fock, amp in self.target_terms)
        fid = mm.abs(overlap) ** 2 / (prob + 1e-16)
        return -(prob ** self.alpha) * (fid ** self.beta)

    def minimize(
        self,
        max_iter: int = 10000,
        unitary_lr: float = 0.001,
        tol_grad: float = 1e-10,
        stable_threshold: float = 0.0,
        seed: int | None = None,
    ) -> OptimizerResult:
        """Riemannian AdaBelief, MrMustard's default optimizer, from a Haar-random starting unitary.

        Args:
            max_iter: maximum number of steps.
            unitary_lr: AdaBelief's learning rate (MrMustard's default).
            tol_grad: stop once the Frobenius norm of the Riemannian gradient falls below it.
            stable_threshold: stop once the cost changes by less than this in total over 19
                steps, MrMustard's own stopping rule (its default is 1e-6); 0 never stops.
            seed: seed of the starting unitary; None draws it from MrMustard's global generator.

        Returns:
            OptimizerResult: the final point, the cost before every step, every iterate
                (initial first) with the time it was reached, and the reason the run stopped.
        """
        var = Variable(value=mm.random_unitary(self.modes, seed=seed), name="unitary", update_fn="update_unitary")
        opt = _TimedOptimizer(tol_grad=tol_grad, unitary_lr=unitary_lr, stable_threshold=stable_threshold)

        t0 = perf_counter()
        [var] = opt.minimize(self.cost, by_optimizing=[var], max_steps=max_iter, parameter_history=True)
        elapsed = perf_counter() - t0
        cost_array = [float(c) for c in opt.opt_history[1:]]
        point_array = list(opt.parameter_history["unitary"])  # every iterate, initial first
        step_times = opt.step_times
        if opt.stop_message == "Gradient norm tolerance reached.":
            # Drop the record of the step make_step skipped
            cost_array, point_array, step_times = cost_array[:-1], point_array[:-1], step_times[:-1]

        result = OptimizerResult(
            point=np.array(mm.asnumpy(var.value)),
            iterations=len(cost_array),
            time=elapsed,
            cost_array=cost_array,
            point_array=point_array,
            message=opt.stop_message,
        )
        result.time_array = np.array(step_times) - t0
        return result
