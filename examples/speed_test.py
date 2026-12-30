"""Compare Toydiff and PyTorch CPU operation times on square matrices.

Addition performs n**2 additions; matrix multiplication performs roughly
2*n**3 arithmetic operations. Both libraries receive identical contiguous
float32 inputs. Forward mode disables gradient tracking. Training mode
measures clearing leaf gradients, a fresh forward pass, and backward with
an all-ones incoming gradient. It does not measure backward in isolation.

Input creation and correctness checks are outside the timed region. Result
allocation, Toydiff's mutation-check snapshots, and Python garbage collection
are included. Timings are medians after automatic warmup and calibration.
They describe this machine and these settings, rather than a universal speed
ranking. Native BLAS thread limits are requested before importing NumPy.

Examples
--------
Run the default sizes and both measurement modes::

    python examples/speed_test.py

Select sizes and save measurements::

    python examples/speed_test.py --sizes 32 128 512 --csv /tmp/speed.csv
"""

import argparse
import csv
import gc
import math
import os
import platform
from pathlib import Path

OPERATIONS = ("add", "matmul")
PHASES = ("forward", "training")
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)


def positive_integer(value):
    """Parse a positive integer for dimensions and requested thread counts."""
    number = int(value)

    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")

    return number


def positive_seconds(value):
    """Parse a finite positive measurement duration in seconds."""
    number = float(value)

    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a finite positive duration")

    return number


def parse_arguments(argv=None):
    """Parse benchmark controls without importing numerical libraries."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=positive_integer,
        default=[16, 64, 256, 512],
        metavar="N",
    )
    parser.add_argument(
        "--operations", nargs="+", choices=OPERATIONS, default=list(OPERATIONS)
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
    """
    for name in THREAD_VARIABLES:
        os.environ[name] = str(threads)


def make_case(size, operation, phase, seed, backend="numpy"):
    """Prepare independent inputs, timed callables, and a correctness check.

    Parameters
    ----------
    size : int
        Side length of both square input matrices.
    operation : {"add", "matmul"}
        Operation to measure.
    phase : {"forward", "training"}
        Inference or a complete forward/backward iteration.
    seed : int
        Seed for generating identical inputs in the two libraries.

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

    rng = np.random.default_rng(seed)
    arrays = [
        rng.uniform(0.1, 0.9, (size, size)).astype(np.float32)
        for _ in range(2)
    ]
    tracking = phase == "training"
    toy_inputs = [
        tdf.Tensor(data, track_gradient=tracking, backend=backend)
        for data in arrays
    ]
    torch_inputs = [
        torch.tensor(data, device="cpu", requires_grad=tracking)
        for data in arrays
    ]
    toy_operation = getattr(tdf, operation)
    torch_operation = getattr(torch, operation)
    toy_gradient = tdf.ones((size, size), backend=backend)
    torch_gradient = torch.ones((size, size), device="cpu")

    def run_toydiff():
        """Compute one Toydiff iteration with fresh leaf gradients."""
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
    """Validate a case, warm up both backends, and report median timings."""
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
        "toydiff_ms": toy.median * 1000,
        "pytorch_ms": reference.median * 1000,
        "ratio": toy.median / reference.median,
        "toydiff_iqr_ms": toy.iqr * 1000,
        "pytorch_iqr_ms": reference.iqr * 1000,
    }


def save_csv(path, rows):
    """Write timings and middle-half timing ranges to a requested CSV file."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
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
        Toydiff storage backend.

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
        figure, axes = plt.subplots(
            2, 2, figsize=(10, 7), constrained_layout=True
        )
        for axis, (operation, phase) in zip(
            axes.flat, ((op, mode) for op in OPERATIONS for mode in PHASES)
        ):
            selected = [
                r
                for r in rows
                if r["operation"] == operation and r["phase"] == phase
            ]
            for key, label, color in [
                ("toydiff_ms", f"Toydiff ({backend})", "#245681"),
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
                title=f"{operation.capitalize()} — {phase}",
                xlabel="Matrix side length n",
                ylabel="Median time (ms)",
                yscale="log",
            )
            axis.grid(alpha=0.25, which="both", linewidth=0.5)
            axis.legend(frameon=False, fontsize=9)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=180)
        plt.close(figure)


def main(argv=None):
    """Run selected CPU comparisons and print their measurements.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments, defaulting to the current process arguments.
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
    print("ratio = Toydiff / PyTorch; above 1 means Toydiff took longer")
    print(
        f"{'n':>6} {'operation':>9} {'phase':>9} "
        f"{'Toydiff ms':>12} {'PyTorch ms':>12} {'ratio':>9}"
    )
    rows = []

    for size in args.sizes:
        for operation in args.operations:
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
