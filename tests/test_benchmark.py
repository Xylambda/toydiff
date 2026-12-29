"""Exercise the benchmark command without asserting machine-specific speed."""

import csv
import subprocess
import sys
from pathlib import Path

import pytest


def test_speed_benchmark_command(tmp_path):
    """The CLI must validate both operations and write every requested case."""
    root = Path(__file__).resolve().parents[1]
    destination = tmp_path / "timings.csv"
    completed = subprocess.run(
        [
            sys.executable,
            str(root / "examples" / "speed_test.py"),
            "--sizes",
            "2",
            "4",
            "--min-run-time",
            "0.01",
            "--csv",
            str(destination),
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )

    with destination.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 8
    assert {
        (int(row["n"]), row["operation"], row["phase"]) for row in rows
    } == {
        (size, operation, phase)
        for size in (2, 4)
        for operation in ("add", "matmul")
        for phase in ("forward", "training")
    }

    for row in rows:
        toy_ms = float(row["toydiff_ms"])
        torch_ms = float(row["pytorch_ms"])
        assert toy_ms > 0 and torch_ms > 0
        assert float(row["ratio"]) == pytest.approx(toy_ms / torch_ms)

    assert "ratio = Toydiff / PyTorch" in completed.stdout
    assert "Saved 8 measurements" in completed.stdout
