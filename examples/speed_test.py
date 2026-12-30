"""Measure toydiff and direct PyTorch operations on matching CPU inputs.

The default run compares addition and matrix multiplication. Use
--operations all for arithmetic, reductions, activations, and a loss.
Forward measures calculations without gradients. Training includes clearing
leaf gradients, a new forward calculation, and weighted backward.

Input creation and correctness checks are outside timing. Array allocation,
write-counter checks, and garbage collection are included. Results are medians
with the middle-half spread after automatic warmup and calibration.
"""

import argparse
import csv
import gc
import math
import os
import platform
from functools import partial
from pathlib import Path

OPERATIONS = (
    "add",
    "multiply",
    "matmul",
    "sum",
    "mean",
    "exp",
    "tanh",
    "sigmoid",
    "softmax",
    "cross_entropy",
)
PHASES = ("forward", "training")
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)


def positive_integer(value):
    """Read a positive dimension or thread count.

    Parameters
    ----------
    value : str
        Command-line value to read.

    Returns
    -------
    int
        Positive count.

    Raises
    ------
    ValueError
        If value is not an integer.
    argparse.ArgumentTypeError
        If the count is zero or negative.
    """
    number = int(value)

    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")

    return number


def positive_seconds(value):
    """Read a finite, positive duration in seconds.

    Parameters
    ----------
    value : str
        Command-line duration to read.

    Returns
    -------
    float
        Positive measurement duration.

    Raises
    ------
    ValueError
        If value is not a number.
    argparse.ArgumentTypeError
        If the duration is nonfinite, zero, or negative.
    """
    number = float(value)

    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a finite positive duration")

    return number


def parse_arguments(argv=None):
    """Read benchmark settings before importing numerical libraries.

    Parameters
    ----------
    argv : list of str, optional
        Arguments to read; None uses the current process arguments.

    Returns
    -------
    argparse.Namespace
        Validated command-line settings.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=positive_integer,
        default=[16, 64, 256, 512],
        metavar="N",
    )
    parser.add_argument(
        "--operations",
        nargs="+",
        choices=(*OPERATIONS, "all"),
        default=["add", "matmul"],
    )
    parser.add_argument(
        "--mode",
        choices=(*PHASES, "both"),
        default="both",
        help="training measures forward plus backward",
    )
    parser.add_argument(
        "--min-run-time",
        type=positive_seconds,
        default=0.2,
        help="minimum measured seconds per backend and case",
    )
    parser.add_argument("--threads", type=positive_integer, default=1)
    parser.add_argument(
        "--backend", choices=("numpy", "torch"), default="numpy"
    )
    parser.add_argument("--plot", type=Path, help="optional comparison image")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--csv", type=Path, help="optional output CSV path")
    return parser.parse_args(argv)


def configure_threads(threads):
    """Request equal native thread limits before numerical library imports.

    Parameters
    ----------
    threads : int
        Maximum thread count requested from OpenMP and common BLAS backends.
        Native runtimes may interpret their environment settings differently.

    Returns
    -------
    None
        Set thread-limit environment variables for later library imports.
    """
    for name in THREAD_VARIABLES:
        os.environ[name] = str(threads)


def make_case(size, operation, phase, seed, backend="numpy"):
    """Prepare independent inputs, timed callables, and a correctness check.

    Parameters
    ----------
    size : int
        Side length of both square input matrices.
    operation : str
        Operation to measure; see OPERATIONS.
    phase : {"forward", "training"}
        Inference or a complete forward/backward iteration.
    seed : int
        Seed for matching input values.
    backend : {"numpy", "torch"}, optional
        Storage used by toydiff.

    Returns
    -------
    runners : dict of str to callable
        Zero-argument operations with all input preparation completed.
    validate : callable
        Check outputs and, for training, both operand gradients against PyTorch.
    """
    import numpy as np
    import torch

    import toydiff as tdf
    from toydiff.nn import functional

    binary = operation in {"add", "multiply", "matmul", "cross_entropy"}
    rng = np.random.default_rng(seed)
    arrays = [
        rng.uniform(0.1, 0.9, (size, size)).astype(np.float32)
        for _ in range(2 if binary else 1)
    ]
    if operation == "cross_entropy":
        arrays[1] /= arrays[1].sum(axis=1, keepdims=True)
    tracking = phase == "training"
    toy_inputs = [
        tdf.Tensor(data, track_gradient=tracking, backend=backend)
        for data in arrays
    ]
    torch_inputs = [
        torch.tensor(data, device="cpu", requires_grad=tracking)
        for data in arrays
    ]
    if operation == "softmax":
        toy_operation = partial(functional.softmax, axis=1)
        torch_operation = partial(torch.softmax, dim=1)
    elif operation in {"tanh", "sigmoid"}:
        toy_operation = getattr(functional, operation)
        torch_operation = getattr(torch, operation)
    elif operation == "cross_entropy":
        toy_operation = functional.cross_entropy_loss
        torch_operation = torch.nn.functional.cross_entropy
    else:
        toy_operation = getattr(tdf, operation)
        torch_operation = getattr(torch, operation)
    with tdf.no_grad():
        shape = toy_operation(*toy_inputs).shape
    weights = np.linspace(
        0.3, 1.3, math.prod(shape), dtype=np.float32
    ).reshape(shape)
    toy_gradient = tdf.Tensor(weights, backend=backend)
    torch_gradient = torch.tensor(weights, device="cpu")

    def run_toydiff():
        """Compute one toydiff iteration with fresh leaf gradients."""
        if tracking:
            for tensor in toy_inputs:
                tensor.zero_grad()

        output = toy_operation(*toy_inputs)

        if tracking:
            output.backward(toy_gradient)

        return output

    def run_pytorch():
        """Compute the equivalent PyTorch iteration with fresh leaf gradients."""
        if tracking:
            for tensor in torch_inputs:
                tensor.grad = None

        output = torch_operation(*torch_inputs)

        if tracking:
            output.backward(torch_gradient)

        return output

    def validate():
        """Reject incorrect outputs or gradients before measuring their speed."""
        actual, expected = run_toydiff(), run_pytorch()
        np.testing.assert_allclose(
            actual.numpy(), expected.detach().numpy(), rtol=2e-5, atol=2e-6
        )

        if tracking:
            for actual_input, expected_input in zip(toy_inputs, torch_inputs):
                np.testing.assert_allclose(
                    actual_input.gradient.numpy(),
                    expected_input.grad.numpy(),
                    rtol=2e-5,
                    atol=2e-6,
                )

    return {"toydiff": run_toydiff, "pytorch": run_pytorch}, validate


def measure_case(size, operation, phase, args):
    """Check one calculation, then time both implementations.

    Parameters
    ----------
    size : int
        Side length of each square input array.
    operation : str
        Function to compare; see OPERATIONS.
    phase : str
        Either forward or training.
    args : argparse.Namespace
        Backend, seed, thread count, and minimum measurement duration.

    Returns
    -------
    dict
        Input settings, median times, middle-half spreads, and time ratio.
        Times are milliseconds; the ratio is toydiff divided by PyTorch.
    """
    from torch.utils.benchmark import Timer

    runners, validate = make_case(
        size, operation, phase, args.seed, args.backend
    )
    validate()
    measurements = {}

    for backend, runner in runners.items():
        gc.collect()
        timer = Timer(
            stmt="run()",
            setup="gc.enable()",
            globals={"run": runner, "gc": gc},
            num_threads=args.threads,
        )
        measurements[backend] = timer.blocked_autorange(
            min_run_time=args.min_run_time
        )

    toy = measurements["toydiff"]
    reference = measurements["pytorch"]
    return {
        "n": size,
        "operation": operation,
        "phase": phase,
        "threads": args.threads,
        "backend": args.backend,
        "seed": args.seed,
        "min_run_time": args.min_run_time,
        "toydiff_ms": toy.median * 1000,
        "pytorch_ms": reference.median * 1000,
        "ratio": toy.median / reference.median,
        "toydiff_iqr_ms": toy.iqr * 1000,
        "pytorch_iqr_ms": reference.iqr * 1000,
    }


def save_csv(path, rows):
    """Save measurements as a CSV, creating the parent directory if needed.

    Parameters
    ----------
    path : Path
        Destination file.
    rows : list of dict
        Nonempty measurements with the same keys.

    Returns
    -------
    None
        Write one header and one row per measurement.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def plot_results(path, rows, backend):
    """Plot elapsed time against matrix size.

    Parameters
    ----------
    path : Path
        Image destination.
    rows : list of dict
        Benchmark measurements in milliseconds.
    backend : str
        toydiff storage backend.

    Returns
    -------
    None
        Save the figure to path.
    """
    import matplotlib.pyplot as plt

    with plt.rc_context(
        {
            "font.family": "serif",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 11,
        }
    ):
        cases = list(dict.fromkeys((r["operation"], r["phase"]) for r in rows))
        height = math.ceil(len(cases) / 2)
        figure, axes = plt.subplots(
            height,
            2,
            figsize=(10, 3 * height),
            constrained_layout=True,
            squeeze=False,
        )
        for axis, (operation, phase) in zip(axes.flat, cases):
            selected = [
                r
                for r in rows
                if r["operation"] == operation and r["phase"] == phase
            ]
            for key, label, color in [
                ("toydiff_ms", f"toydiff ({backend})", "#245681"),
                ("pytorch_ms", "PyTorch", "#ab493d"),
            ]:
                axis.plot(
                    [r["n"] for r in selected],
                    [r[key] for r in selected],
                    "o-",
                    label=label,
                    color=color,
                    linewidth=1.5,
                )
            axis.set(
                title=f"{operation.replace('_', ' ').capitalize()} — {phase}",
                xlabel="Matrix side length n",
                ylabel="Median time (ms)",
                yscale="log",
            )
            axis.grid(alpha=0.25, which="both", linewidth=0.5)
            axis.legend(frameon=False, fontsize=9)
        for axis in list(axes.flat)[len(cases) :]:
            axis.set_visible(False)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=180)
        plt.close(figure)


def main(argv=None):
    """Run selected CPU comparisons and print their measurements.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments, defaulting to the current process arguments.

    Returns
    -------
    None
        Print timings and save any requested CSV or plot.
    """
    args = parse_arguments(argv)
    configure_threads(args.threads)

    import numpy as np
    import torch

    torch.set_num_threads(args.threads)
    phases = PHASES if args.mode == "both" else (args.mode,)
    print(
        f"CPU float32 | Python {platform.python_version()} | "
        f"NumPy {np.__version__} | PyTorch {torch.__version__}"
    )
    print(f"Requested thread limit: {args.threads}; seed: {args.seed}")
    print("training = gradient reset + forward + backward; inputs are reused")
    print("ratio = toydiff / PyTorch; above 1 means toydiff took longer")
    print(
        f"{'n':>6} {'operation':>9} {'phase':>9} "
        f"{'toydiff ms':>12} {'PyTorch ms':>12} {'ratio':>9}"
    )
    rows = []

    operations = OPERATIONS if "all" in args.operations else args.operations
    for size in args.sizes:
        for operation in operations:
            for phase in phases:
                row = measure_case(size, operation, phase, args)
                rows.append(row)
                print(
                    f"{size:6d} {operation:>9} {phase:>9} "
                    f"{row['toydiff_ms']:12.6f} {row['pytorch_ms']:12.6f} "
                    f"{row['ratio']:8.2f}x",
                    flush=True,
                )

    if args.plot is not None:
        plot_results(args.plot, rows, args.backend)

    if args.csv is not None:
        save_csv(args.csv, rows)
        print(f"Saved {len(rows)} measurements to {args.csv}")


if __name__ == "__main__":
    main()
