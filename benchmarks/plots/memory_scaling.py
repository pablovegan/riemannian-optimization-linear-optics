"""Memory and time that each benchmarked library needs to evaluate the cost function and its
gradient, against the size of the state preparation.

For each library and problem of `PROBLEMS`, a fresh process in the library's conda environment
records the peak resident memory above its memory after the imports, the setup time (up to the end
of the first evaluation, compilation included) and the median time of up to `MAX_EVALS` further
evaluations. A process past `--max-memory` or `--max-time` is stopped: its values are lower bounds
and its library skips the larger GHZ states.

    python benchmarks/plots/memory_scaling.py measure   # updates data/memory_scaling.json
    python benchmarks/plots/memory_scaling.py plot      # draws memory_scaling.pdf
"""

import argparse
import importlib
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

PLOTS = Path(__file__).resolve().parent
BENCHMARKS = PLOTS.parent
DATA = PLOTS / "data" / "memory_scaling.json"

# Library (a key of paper_plots.SERIES): (conda environment, benchmark folder, module it imports)
LIBRARIES = {
    "riemannian": ("qoptcraft_benchmarks", "qoptcraft", None),
    "jax_clements": ("jax_benchmarks", "jax", "jax_slos_optimization"),
    "jax_exp": ("jax_benchmarks", "jax", "jax_slos_optimization"),
    "piquasso": ("piquasso_benchmarks", "piquasso", "piquasso_optimization"),
    "mrmustard": ("mrm_benchmarks", "mrmustard", "mrmustard_state_prep"),
}

GHZ_QUBITS = range(3, 8)  # from the paper's GHZ preparation


def ghz(qubits):
    """Input, target and herald of the GHZ preparation with `qubits` dual-rail qubits."""
    return {
        "in_state": (1,) * (2 * qubits) + (0,) * (qubits + 1),
        "target": [(0, 1) * qubits, (1, 0) * qubits],
        "herald": (1,) * qubits + (0,),
    }


# Each problem: input Fock state, the two Fock states of the target, herald, and MrMustard's
# cutoffs where its benchmark sets them.
PROBLEMS = {
    "bell": {"in_state": (1, 1, 1, 1, 0, 0), "target": [(1, 0, 1, 0), (0, 1, 0, 1)], "herald": (1, 1)},
    "noon": {"in_state": (2, 2, 2, 0), "target": [(5, 0), (0, 5)], "herald": (1, 0), "mrmustard_cutoffs": [6, 6, 3, 2]},
} | {f"ghz{qubits}": ghz(qubits) for qubits in GHZ_QUBITS}

MAX_EVALS = 20
EVAL_BUDGET = 60.0  # seconds: the timed evaluations stop after the one that passes it
MAX_MEMORY = 70.0  # GB of resident memory
MAX_TIME = 15.0  # minutes per process
POLL = 0.1  # seconds between two reads of a process's memory
GB = 1e9


# --- Measurement, in each library's environment ---


def peak_memory():
    """Peak resident memory of this process so far, in bytes."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if platform.system() == "Darwin" else 1024 * peak  # Linux reports kB


def emit(record):
    print(json.dumps(record), flush=True)


def versions():
    """Versions of the packages this process runs, and the commit QOptCraft was installed from."""
    from importlib.metadata import PackageNotFoundError, distribution, version

    import qoptcraft

    path = Path(qoptcraft.__file__).parent
    found = {"qoptcraft_path": str(path)}
    for package in ("qoptcraft", "numpy", "numba", "jax", "piquasso", "mrmustard"):
        try:
            found[package] = version(package)
        except PackageNotFoundError:
            pass
    try:
        installed = distribution("qoptcraft")
        if Path(installed.locate_file("qoptcraft")).resolve() == path.resolve():  # not another copy on the path
            vcs = json.loads(installed.read_text("direct_url.json") or "{}").get("vcs_info", {})
            found["qoptcraft_commit"] = vcs.get("commit_id")
    except PackageNotFoundError:
        pass
    return found


def machine():
    """The processor and memory of this computer."""
    name = platform.processor() or platform.machine()
    try:
        if platform.system() == "Darwin":
            name = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        import psutil

        return f"{name}, {psutil.virtual_memory().total / 2**30:.0f} GB RAM, {platform.platform()}"
    except (OSError, ImportError):
        return f"{name}, {platform.platform()}"


def evaluations(library, spec):
    """Generator of the durations of successive cost and gradient evaluations of `library` on the
    problem `spec`, the first one after building the cost function and its gradient."""
    import numpy as np
    from qoptcraft import Fock
    from qoptcraft.optimization import HeraldedStatePrep

    start = time.perf_counter()
    in_state = Fock(*spec["in_state"])
    target = Fock(*spec["target"][0]) + Fock(*spec["target"][1])
    herald = Fock(*spec["herald"])
    modes = in_state.modes
    rng = np.random.default_rng(0)

    if library == "riemannian":
        from qoptcraft.optimization import StanisicCost

        cost = StanisicCost(HeraldedStatePrep(in_state, target, herald))
        while True:
            point = cost.manifold.random_point(seed=rng)
            t0 = time.perf_counter()
            cost(point)
            cost._grad()
            yield time.perf_counter() - (start if start else t0)
            start = None

    elif library in ("jax_clements", "jax_exp"):
        import jax
        from jax_slos_optimization import HAAR_PARAMS, PARAMETRIZATIONS, stanisic_loss_jax

        parametrization = library.removeprefix("jax_")
        loss = stanisic_loss_jax(HeraldedStatePrep(in_state, target, herald))
        unitary = PARAMETRIZATIONS[parametrization][0](modes)
        value_and_grad = jax.jit(jax.value_and_grad(lambda params: loss(unitary(params))))
        random_params = HAAR_PARAMS[parametrization]
        while True:
            params = random_params(modes, rng)
            t0 = time.perf_counter()
            jax.block_until_ready(value_and_grad(params))
            yield time.perf_counter() - (start if start else t0)
            start = None

    elif library == "piquasso":
        import jax
        import jax.numpy as jnp
        from piquasso_optimization import PiquassoOptimizer, haar_random_clements_params

        optimizer = PiquassoOptimizer(in_state, target, herald)  # compiles and evaluates once
        while True:
            params = jnp.array(haar_random_clements_params(modes, rng))
            t0 = time.perf_counter()
            jax.block_until_ready(optimizer.loss_and_grad(params))
            yield time.perf_counter() - (start if start else t0)
            start = None

    elif library == "mrmustard":
        from mrmustard_state_prep import MrMustardOptimizer

        optimizer = MrMustardOptimizer(in_state, target, herald, cutoffs=spec.get("mrmustard_cutoffs"))
        build_time = time.perf_counter() - start
        # Optimizer steps, timed from the iterate before each: the first compiles the step.
        steps = np.diff(optimizer.minimize(max_iter=MAX_EVALS + 1).time_array)
        yield build_time + steps[0]
        yield from steps[1:]

    else:
        raise ValueError(f"unknown library {library!r}")


def worker(library, problem):
    """Measure `library` on `problem` in this process, printing the results as JSON lines."""
    import numpy as np
    import psutil

    sys.path.insert(0, str(BENCHMARKS / LIBRARIES[library][1]))
    import qoptcraft.optimization  # noqa: F401

    if LIBRARIES[library][2] is not None:
        importlib.import_module(LIBRARIES[library][2])
        import jax

        jax.block_until_ready(jax.numpy.zeros(1))  # start the backend, part of importing JAX
    memory_import = psutil.Process().memory_info().rss
    # If importing peaked above every later point, "memory" overstates what the problem needs.
    emit({"memory_import": memory_import, "peak_import": peak_memory()})

    spec = PROBLEMS[problem]
    times = evaluations(library, spec)
    setup_time = next(times)
    emit({"setup_time": setup_time, "memory_setup": peak_memory() - memory_import})
    eval_times, spent = [], 0.0
    for duration in times:
        eval_times.append(duration)
        spent += duration
        if len(eval_times) == MAX_EVALS or spent > EVAL_BUDGET:
            break
    emit(
        {
            "status": "ok",
            "memory": peak_memory() - memory_import,
            "time_per_eval": float(np.median(eval_times)),
            "eval_times": [float(t) for t in eval_times],
            "versions": versions(),
        }
    )


# --- Driver ---


def conda_envs():
    """The envs directory of the conda installation this Python belongs to."""
    prefix = Path(sys.executable).parents[1]  # <prefix>/bin/python
    return prefix.parent if prefix.parent.name == "envs" else prefix / "envs"


def problem_size(problem):
    in_state = PROBLEMS[problem]["in_state"]
    return len(in_state), sum(in_state)


def run_worker(python, library, problem, environ, max_memory, max_time, log_dir):
    """Run `worker(library, problem)` with `python`, stopping it past `max_memory` bytes of resident
    memory or `max_time` seconds. Returns its results, with "status" "ok", "memory", "time" (stopped)
    or "error"."""
    import psutil

    log = log_dir / f"{library}_{problem}"
    start = time.monotonic()
    with open(f"{log}.out", "w") as out, open(f"{log}.err", "w") as err:
        process = subprocess.Popen(
            [python, __file__, "worker", library, problem], stdout=out, stderr=err, env=environ, cwd=PLOTS
        )
        watched, observed, status = psutil.Process(process.pid), 0, None
        while process.poll() is None:
            try:
                memory = sum(p.memory_info().rss for p in [watched, *watched.children(recursive=True)])
            except psutil.Error:  # it exited between poll() and here
                memory = 0
            observed = max(observed, memory)
            if memory > max_memory:
                status = "memory"
            elif time.monotonic() - start > max_time:
                status = "time"
            if status:
                process.kill()
                process.wait()
                break
            time.sleep(POLL)
    elapsed = time.monotonic() - start

    modes, photons = problem_size(problem)
    record = {
        "modes": modes,
        "photons": photons,
        "elapsed": elapsed,
        "max_memory_gb": max_memory / GB,
        "max_time_min": max_time / 60,
    }
    for line in Path(f"{log}.out").read_text().splitlines():
        if line.startswith("{"):
            record |= json.loads(line)
    if status:  # stopped: what it had reached are lower bounds
        record["status"] = status
        record["memory"] = observed - record.get("memory_import", 0)
        record.setdefault("setup_time", elapsed)
    elif record.get("status") != "ok":
        record["status"] = "error"
        record["error"] = Path(f"{log}.err").read_text()[-2000:]
    return record


def measure(args):
    environments = Path(args.envs)
    environ = os.environ.copy()
    if args.qoptcraft_path:
        qoptcraft_path = str(Path(args.qoptcraft_path).resolve())
        environ["PYTHONPATH"] = os.pathsep.join(filter(None, [qoptcraft_path, environ.get("PYTHONPATH")]))
    data = json.loads(DATA.read_text()) if DATA.exists() else {"results": {}}
    DATA.parent.mkdir(parents=True, exist_ok=True)
    data["meta"] = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "machine": machine(),
        "max_memory_gb": args.max_memory,
        "max_time_min": args.max_time,
        "max_evals": MAX_EVALS,
        "qoptcraft_path": args.qoptcraft_path,
    }
    log_dir = Path(tempfile.mkdtemp(prefix="memory_scaling_"))
    print(f"worker logs in {log_dir}")

    def python(library):
        environment = LIBRARIES[library][0]
        if args.qoptcraft_path:  # numba caches the shared QOptCraft once per environment
            environ["NUMBA_CACHE_DIR"] = str(Path(qoptcraft_path) / "numba_cache" / environment)
        return str(environments / environment / "bin" / "python")

    if not args.no_warmup:  # numba compiles QOptCraft's functions on their first use ever
        for library in args.libraries:
            print(f"warming up {library}", flush=True)
            run_worker(python(library), library, "bell", environ, args.max_memory * GB, args.max_time * 60, log_dir)

    stopped = set()  # libraries stopped on a smaller GHZ state
    for problem in args.problems:
        for library in args.libraries:
            results = data["results"].setdefault(library, {})
            if problem.startswith("ghz") and library in stopped:
                results[problem] = {"status": "skipped"}
                continue
            record = run_worker(python(library), library, problem, environ, args.max_memory * GB, args.max_time * 60, log_dir)
            results[problem] = record
            if record["status"] != "ok" and problem.startswith("ghz"):
                stopped.add(library)
            DATA.write_text(json.dumps(data, indent=1))
            print(summary_line(library, problem, record), flush=True)
    DATA.write_text(json.dumps(data, indent=1))  # the libraries skipped after the last run
    print(f"wrote {DATA.relative_to(BENCHMARKS.parent)}")


def summary_line(library, problem, record):
    status = record["status"]
    if status == "skipped":
        return f"{library:13s} {problem:5s}  skipped"
    memory = f"{record['memory'] / GB:8.3f} GB" if "memory" in record else " " * 11
    setup = f"{record['setup_time']:9.2f} s" if "setup_time" in record else " " * 11
    per_eval = f"{1e3 * record['time_per_eval']:10.3f} ms" if "time_per_eval" in record else " " * 13
    bound = {"ok": "", "memory": "  (stopped: memory limit)", "time": "  (stopped: time limit)"}.get(status, "  ERROR")
    return f"{library:13s} {problem:5s} {record['modes']:3d} modes {record['photons']:3d} photons  peak {memory}  setup {setup}  eval {per_eval}{bound}"


# --- Figure ---

LABELS = {"bell": "Bell", "noon": "NOON"} | {f"ghz{qubits}": f"GHZ$_{qubits}$" for qubits in GHZ_QUBITS}
# x position of each problem: a gap separates Bell and NOON from the GHZ family
POSITIONS = {"bell": 0.0, "noon": 1.0} | {f"ghz{qubits}": 2.5 + i for i, qubits in enumerate(GHZ_QUBITS)}
DODGE = 0.11  # distance along x between the points of two libraries on the same problem
PANELS = [
    ("memory", "Peak memory (GB)", 1 / GB),
    ("setup_time", "Setup time (s)", 1.0),
    ("time_per_eval", "Time per evaluation (s)", 1.0),
]
BOUND_LABEL = "Hollow: stopped at the memory or time\nlimit (a lower bound)"
LIMIT_COLOR = "0.55"
HEIGHT = 1.6  # inches of each panel, at the "paper" width
# Each library's marker and its size (points, at the "paper" width): shapes that tell the libraries
# apart in grayscale too, and stay recognizable hollow.
MARKERS = {
    "riemannian": ("o", 4.0),
    "jax_clements": ("s", 3.6),
    "jax_exp": ("D", 3.4),
    "piquasso": ("P", 4.6),
    "mrmustard": ("X", 4.6),
}


def marker_style(library, scale):
    """Keyword arguments of `plot` that draw `library`'s points."""
    from paper_plots import SERIES

    marker, size = MARKERS[library]
    return {"color": SERIES[library][3], "marker": marker, "markersize": size * scale, "markeredgewidth": 0.9 * scale}


def plot(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import LogLocator

    from paper_plots import SERIES, SIZES, STYLE, HEADER_HEIGHT

    data = json.loads(DATA.read_text())
    results, meta = data["results"], data["meta"]
    libraries = [library for library in SERIES if library in results]
    problems = [problem for problem in PROBLEMS if any(problem in results[library] for library in libraries)]

    width, margin = SIZES[args.size]
    scale = (width - 2 * margin) / SIZES["paper"][0]
    height = 2 * margin + scale * (2 * HEADER_HEIGHT + len(PANELS) * HEIGHT)
    style = {key: value * scale if key.endswith(("size", "width")) else value for key, value in STYLE.items()}
    with plt.rc_context(style):
        fig = plt.figure(figsize=(width, height), layout="constrained")
        fig.get_layout_engine().set(rect=(margin / width, margin / height, 1 - 2 * margin / width, 1 - 2 * margin / height))
        content = fig.subfigures()
        # One panel per row, so that every problem's label fits under the shared x axis
        axes = content.subplots(len(PANELS), 1, sharex=True)
        for ax, (index, (key, ylabel, unit)) in zip(axes, enumerate(PANELS)):
            last = index == len(PANELS) - 1
            for i, library in enumerate(libraries):
                # Each library sits a little off its problem's position, so that equal values don't hide each other.
                offset = DODGE * (i - (len(libraries) - 1) / 2)
                points = {p: r for p, r in results[library].items() if p in problems and key in r}
                done = [p for p in points if points[p]["status"] == "ok"]
                stopped = [p for p in points if points[p]["status"] in ("memory", "time")]  # lower bounds
                for group, face in ((done, SERIES[library][3]), (stopped, "none")):
                    ax.plot(
                        [POSITIONS[p] + offset for p in group], [unit * points[p][key] for p in group], linestyle="none",
                        **marker_style(library, scale), markerfacecolor=face,
                    )
            limit = {
                "memory": (meta["max_memory_gb"], f"{meta['max_memory_gb']:g} GB limit"),
                "setup_time": (60 * meta["max_time_min"], f"{meta['max_time_min']:g} min limit"),
            }.get(key)
            if limit:
                ax.axhline(limit[0], color=LIMIT_COLOR, linewidth=0.8 * scale, linestyle="--", zorder=0)
                ax.annotate(
                    limit[1], (0, limit[0]), xycoords=("axes fraction", "data"), xytext=(3, -2), textcoords="offset points",
                    ha="left", va="top", color=LIMIT_COLOR, fontsize="small",
                )
            ax.axvline((POSITIONS["noon"] + POSITIONS[f"ghz{GHZ_QUBITS[0]}"]) / 2, color="0.8", linewidth=0.6 * scale, zorder=0)
            ax.set_yscale("log")
            if key != "memory":  # a tick at every power of ten, however short the panel
                ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0,), numticks=20))
            ax.set_xticks(
                [POSITIONS[p] for p in problems],
                [f"{LABELS[p]}\n{problem_size(p)[0]}, {problem_size(p)[1]}" for p in problems],
            )
            ax.tick_params(labelbottom=last)
            ax.set_xlabel("Problem (modes, photons)" if last else "")
            ax.set_ylabel(ylabel)
            ax.grid(True, which="major", color="0.92")
            ax.set_axisbelow(True)
            ax.set_title(f"({'abc'[index]})", loc="left", fontweight="bold")
        handles = [Line2D([], [], linestyle="none", **marker_style(library, scale)) for library in libraries]
        labels = [SERIES[library][2] for library in libraries]
        handles.append(Line2D([], [], linestyle="none", **marker_style("riemannian", scale) | {"color": "0.3", "markerfacecolor": "none"}))
        labels.append(BOUND_LABEL)
        content.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False, handlelength=1.5)
        content.align_ylabels(axes)
    path = PLOTS / f"memory_scaling.{args.format}"
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    print(f"wrote {path.relative_to(BENCHMARKS.parent)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("measure", help="measure the libraries, one process per library and problem")
    run.add_argument("--libraries", nargs="+", default=list(LIBRARIES), choices=list(LIBRARIES))
    run.add_argument("--problems", nargs="+", default=list(PROBLEMS), choices=list(PROBLEMS))
    run.add_argument("--envs", default=str(conda_envs()), help="directory of the conda environments (default: %(default)s)")
    run.add_argument("--max-memory", type=float, default=MAX_MEMORY, help=f"GB of resident memory a process may use (default: {MAX_MEMORY:g})")
    run.add_argument("--max-time", type=float, default=MAX_TIME, help=f"minutes a process may run (default: {MAX_TIME:g})")
    run.add_argument("--qoptcraft-path", help="directory holding a `qoptcraft` package to run instead of the installed one")
    run.add_argument("--no-warmup", action="store_true", help="skip the first, unrecorded run of each library on Bell")
    draw = commands.add_parser("plot", help="draw memory_scaling.pdf from data/memory_scaling.json")
    draw.add_argument("--format", default="pdf", help="file format of the figure (default: pdf)")
    draw.add_argument("--size", default="a4", choices=["a4", "paper"], help="figure width (default: a4)")
    worker_parser = commands.add_parser("worker")  # internal: one measurement, in the library's environment
    worker_parser.add_argument("library")
    worker_parser.add_argument("problem")
    args = parser.parse_args()
    if args.command == "measure":
        measure(args)
    elif args.command == "plot":
        plot(args)
    else:
        worker(args.library, args.problem)


if __name__ == "__main__":
    main()
