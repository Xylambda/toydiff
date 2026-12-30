"""Check the wider benchmark without asserting machine-specific speed."""

import argparse
import csv
import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "speed_comparison",
    Path(__file__).parents[1] / "examples" / "speed_test.py",
)
benchmark = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(benchmark)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("operation", benchmark.OPERATIONS)
@pytest.mark.parametrize("phase", benchmark.PHASES)
def test_operation_outputs_and_gradients(backend, operation, phase):
    """Every advertised case validates against an independent PyTorch result."""
    _, validate = benchmark.make_case(4, operation, phase, 0, backend)
    validate()


def test_wider_csv_and_plot_cover_requested_cases(tmp_path, monkeypatch):
    """New operations keep their measurement settings and appear in the plot."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    args = argparse.Namespace(
        seed=0, backend="numpy", threads=1, min_run_time=0.01
    )
    rows = [
        benchmark.measure_case(4, op, "training", args)
        for op in ("mean", "softmax", "cross_entropy")
    ]
    path = tmp_path / "nested" / "results.csv"
    benchmark.save_csv(path, rows)
    with path.open(newline="") as handle:
        saved = list(csv.DictReader(handle))
    assert {row["operation"] for row in saved} == {
        "mean",
        "softmax",
        "cross_entropy",
    }
    assert all(
        row["backend"] == "numpy" and row["threads"] == "1" for row in saved
    )
    assert all(float(row["ratio"]) > 0 for row in saved)
    closed = []
    close = plt.close

    def record_figure(figure):
        """Capture the plotted axes before releasing their memory."""
        if hasattr(figure, "axes"):
            closed.append(figure)
        close(figure)

    monkeypatch.setattr(plt, "close", record_figure)
    image = tmp_path / "plots" / "comparison.png"
    benchmark.plot_results(image, rows, "numpy")
    assert image.stat().st_size > 0
    axes = [axis for axis in closed[-1].axes if axis.get_visible()]
    assert len(axes) == len(rows)
    assert all(len(axis.lines) == 2 for axis in axes)
    assert all(axis.get_xlabel() and axis.get_ylabel() for axis in axes)
    assert {axis.get_title().split(" — ")[0] for axis in axes} == {
        "Mean",
        "Softmax",
        "Cross entropy",
    }
