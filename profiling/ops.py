"""Profile the same complete iterations used by the speed comparison."""

import argparse
import cProfile
import pstats
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from speed_test import configure_threads, make_case  # noqa: E402


def main() -> None:
    """Print cumulative Python costs and save a profile for inspection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend", choices=("numpy", "torch"), default="numpy"
    )
    parser.add_argument(
        "--operation", choices=("add", "matmul"), default="add"
    )
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument(
        "--output", type=Path, default=Path("/tmp/toydiff.prof")
    )
    args = parser.parse_args()
    configure_threads(1)
    import torch

    torch.set_num_threads(1)
    runners, validate = make_case(
        args.size, args.operation, "training", 0, args.backend
    )
    validate()
    for name, run in runners.items():
        profiler = cProfile.Profile()
        profiler.enable()
        for _ in range(args.iterations):
            run()
        profiler.disable()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        profiler.dump_stats(str(args.output) + f".{name}")
        print(f"\n{name}: {args.backend}, {args.operation}, n={args.size}")
        pstats.Stats(profiler).strip_dirs().sort_stats(
            "cumulative"
        ).print_stats(18)


if __name__ == "__main__":
    main()
