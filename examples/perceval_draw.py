"""Draw the beamsplitter / phase-shifter decomposition of a unitary with Perceval."""

from typing import Literal

from contextlib import contextmanager
from pathlib import Path

import matplotlib
import numpy as np
from numpy.typing import NDArray

from qoptcraft.optical_elements.clements_decomp import clements_rectangle_angles


TWO_PI = 2 * np.pi


def perceval_decomposition(
    unitary: NDArray,
    shape: Literal["clements", "reck"] = "clements",
    labels: Literal["perceval", "qoptcraft"] = "perceval",
    draw: bool = True,
    save_path: str | Path | None = None,
    font_scale: float = 1.0,
    **opts,
):
    """Decompose a unitary into beam splitters and phase shifters and draw it with Perceval.

    Args:
        labels: ``"perceval"`` labels each beam splitter with the arguments of the Perceval
            component it is, e.g. ``Θ`` and ``Φ_tl`` for ``BS.Ry(theta=Θ, phi_tl=Φ_tl)``,
            so the drawn values can be typed straight into Perceval (saved files typeset the
            subscript, the inline drawing prints ``Φ_tl`` as Perceval does). ``"qoptcraft"``
            (Clements shape only) labels it with qoptcraft's Clements angle and shift,
            ``theta / 2`` and ``phi_tl``, for a block of reflectivity ``cos(angle)``.

    References:
        [1] Clements et al., "An Optimal Design for Universal Multiport Interferometers",
            Optica 3, 1460 (2016). https://arxiv.org/abs/1603.08788
        [2] Reck et al., "Experimental realization of any discrete unitary operator",
            Phys. Rev. Lett. 73, 58 (1994).
    """
    try:
        import perceval as pcvl
        from perceval.components import BS, PS, Circuit
        from perceval.rendering.circuit import SymbSkin
    except ImportError as error:
        raise ImportError(
            "perceval is required for perceval_decomposition. "
            "Install it with `pip install perceval-quandela`."
        ) from error

    _register_tikz_colors()

    if labels not in ("perceval", "qoptcraft"):
        raise ValueError(f"labels must be 'perceval' or 'qoptcraft', got '{labels}'.")

    if shape == "clements":
        circuit = _clements_circuit(pcvl, unitary)
        display_skin = _clements_skin(labels)
        file_skin = _clements_skin(labels, mathtext=True)
    elif shape == "reck":
        if labels == "qoptcraft":
            raise ValueError("labels='qoptcraft' is only available for shape='clements'.")
        matrix = pcvl.Matrix(np.asarray(unitary, dtype=complex))
        circuit = Circuit.decomposition(
            matrix,
            BS(theta=pcvl.P("theta"), phi_tr=pcvl.P("phi_tr")),
            phase_shifter_fn=PS,
            shape=pcvl.InterferometerShape.TRIANGLE,
        )
        display_skin = file_skin = SymbSkin(compact_display=True)  # perceval's own decomposition
    else:
        raise ValueError(f"shape must be 'clements' or 'reck', got '{shape}'.")

    opts.setdefault("precision", 1e-2)
    opts.setdefault("nsimplify", False)
    if "skin" in opts:
        display_skin = file_skin = opts.pop("skin")

    with _scaled_text(font_scale):
        if save_path is not None:
            # Keep the labels as text instead of glyph outlines, so they stay editable in
            # Inkscape or Illustrator: 'none' writes <text> in an SVG, and 42 embeds TrueType
            # fonts in a PDF (matplotlib's default Type 3 fonts are refused by some journals).
            rc = {
                "svg.fonttype": "none",
                "pdf.fonttype": 42,
                "savefig.bbox": "tight",
                "savefig.pad_inches": 0.02,
            }
            with matplotlib.rc_context(rc), _cropped_to_circuit():
                pcvl.pdisplay_to_file(circuit, str(save_path), skin=file_skin, **opts)
        if draw:
            _show(pcvl.pdisplay(circuit, skin=display_skin, **opts))
    return circuit


@contextmanager
def _scaled_text(factor: float):
    """Enlarge every label perceval draws, by patching the canvases for the duration."""
    if factor == 1:
        yield
        return

    from perceval.rendering.canvas import Canvas

    def scale(add_text):
        def scaled_add_text(self, points, text, size, *args, **kwargs):
            return add_text(self, points, text, size * factor, *args, **kwargs)

        return scaled_add_text

    originals = {canvas: canvas.add_text for canvas in Canvas.__subclasses__()}
    for canvas, add_text in originals.items():
        canvas.add_text = scale(add_text)
    try:
        yield
    finally:
        for canvas, add_text in originals.items():
            canvas.add_text = add_text


@contextmanager
def _cropped_to_circuit():
    """Crop the figure perceval saves to the circuit, by patching ``plt.savefig``.

    Perceval draws on a fixed 12 x 10 inch figure with ``axis('equal')``, which pads the
    view limits to the figure's aspect ratio. Shrinking the axes box to the circuit's own
    aspect ratio instead lets a tight bounding box drop the empty bands around it.
    """
    import matplotlib.pyplot as plt

    savefig = plt.savefig

    def cropped_savefig(*args, **kwargs):
        for ax in plt.gcf().axes:
            ax.set_adjustable("box")
            ax.margins(0.01)
            ax.autoscale_view()
        return savefig(*args, **kwargs)

    plt.savefig = cropped_savefig
    try:
        yield
    finally:
        plt.savefig = savefig


def _clements_circuit(pcvl, unitary: NDArray):
    """Fill perceval's rectangular mesh with qoptcraft's Clements angles.

    The shift rides along as the beam splitter's own top-left phase instead of a separate
    ``PS`` in front of it. Same unitary, but one component per mesh slot rather than two,
    which is what keeps the drawing narrow.
    """
    from perceval.components import GenericInterferometer

    angles, output_phases = clements_rectangle_angles(unitary)

    def beam_splitter(idx: int):
        angle, shift = angles[idx]
        # Both wraps are exact: the block is built from cos(angle), sin(angle) and
        # exp(1j * shift), so each is 2pi-periodic in qoptcraft's convention.
        return pcvl.BS.Ry(theta=2 * (angle % TWO_PI), phi_tl=shift % TWO_PI)

    return GenericInterferometer(
        unitary.shape[0],
        beam_splitter,
        shape=pcvl.InterferometerShape.RECTANGLE,
        phase_shifter_fun_gen=lambda mode: pcvl.PS(output_phases[mode] % TWO_PI),
        phase_at_output=True,
    )


def _clements_skin(
    labels: Literal["perceval", "qoptcraft"], mathtext: bool = False, compact: bool = True
):
    """A skin that prints the angle and phase of every block in the Clements mesh.

    Perceval's own skin leaves out any parameter within 1e-6 of its default, so a 50:50
    beam splitter loses its angle or keeps it depending on numerical noise. This skin always
    prints both. With ``labels="perceval"`` they are the ``BS.Ry`` arguments ``theta`` and
    ``phi_tl``, which Perceval prints as ``Φ_tl``; ``mathtext`` typesets it as
    ``$\\Phi_{tl}$`` instead, which only the matplotlib canvas of a saved file renders. With
    ``labels="qoptcraft"`` they are qoptcraft's Clements angle and shift: Perceval reads a
    beam splitter half-angled -- reflectivity ``cos(theta / 2)`` against qoptcraft's
    ``cos(angle)`` -- so ``theta`` is halved, and the top-left phase prints as plain ``phi``.
    """
    from perceval.components import BS, PS
    from perceval.rendering.circuit import SymbSkin
    from perceval.utils import format_parameters

    # Perceval's bs_shape replaces 'phi' with 'Φ', which leaves the capital-P '\Phi' alone.
    phase_key = r"$\Phi_{tl}$" if mathtext else "phi_tl"

    class ClementsSkin(SymbSkin):
        def _get_display_content(self, circuit) -> str:
            if isinstance(circuit, BS):
                theta, phase = float(circuit.param("theta")), float(circuit.param("phi_tl"))
                if labels == "qoptcraft":
                    variables = {"theta": theta / 2, "phi": phase}
                else:
                    variables = {"theta": theta, phase_key: phase}
            elif isinstance(circuit, PS):
                variables = {"phi": float(circuit.param("phi"))}
            else:
                return super()._get_display_content(circuit)
            return format_parameters(variables, self.precision, self.nsimplify)

    return ClementsSkin(compact_display=compact)


def _register_tikz_colors() -> None:
    """Teach perceval's LaTeX canvas a color its own skins paint with."""
    from perceval.rendering.canvas import latex_canvas

    latex_canvas.tikz_implemented_colors.setdefault(
        "lightsalmon", "\\definecolor{lightsalmon}{rgb}{1.0, 0.63, 0.48}"
    )


def _show(drawing) -> None:
    """Display whatever ``pcvl.pdisplay`` hands back instead of drawing itself."""
    if drawing is None:
        return
    try:
        from IPython.display import display
    except ImportError:
        print(drawing)
    else:
        display(drawing)
