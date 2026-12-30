# Toydiff

Toydiff is a small Python library for learning how automatic differentiation
works. It handles arrays, calculates derivatives, and trains simple neural
networks. NumPy stores the values by default; PyTorch is also supported.

## Install

```bash
git clone https://github.com/Xylambda/toydiff.git
cd toydiff
pip install .
```

For development:

```bash
uv sync --all-extras
source .venv/bin/activate
```

## First calculation

```python
import toydiff as tdf

with tdf.use_backend("numpy"):
    x = tdf.Tensor([2.0, 3.0], track_gradient=True)
    loss = (x * x).sum()
    loss.backward()
    print(loss.tolist())        # 13.0
    print(x.gradient.tolist())  # [4.0, 6.0]
```

The result is `2² + 3²`. Its derivative is `2x`, giving `[4, 6]`.
Gradients add up across calls. Use `x.zero_grad()` to clear them.

## Choose a backend

A backend is the library that stores arrays and runs their numerical work.
To use PyTorch, install `pip install '.[torch]'` and change the context to
`tdf.use_backend("torch")`. Toydiff calculates gradients in both cases.

Existing tensors keep their backend. Use `x.to_backend("torch")` to copy one
to another backend. The copy starts a new calculation history.

## Train a model

The [linear regression example](examples/backend_example.py) learns `y = 2x + 1`:

```bash
python examples/backend_example.py --backend numpy
python examples/backend_example.py --backend torch
```

See the [usage guide](docs/usage.rst) for the training loop and the
[design guide](docs/design.rst) for how Toydiff works.

## Documentation and checks

```bash
sphinx-build -W -b html docs docs/_build/html
pytest -q
black -l 79 --check src tests examples/*.py
ruff check src tests examples/*.py
unref check
```

Open `docs/_build/html/index.html` to read the guide and API reference,
including equations and examples. Generated HTML is ignored by Git.

## Benchmarks

Compare addition and matrix multiplication on CPU float32 arrays:

```bash
python examples/speed_test.py --sizes 16 64 256 512 --csv /tmp/speed.csv
```

`forward` times the calculation without gradients. `training` includes clearing
gradients, forward, and backward. Inputs and correctness checks are outside
timing. Allocation, mutation checks, and garbage collection are included.
Each value is a median after warmup. A ratio above 1 means Toydiff is slower.

Reference: commit `5fc5141`, 2026-12-30, macOS ARM64, Python 3.12.13,
NumPy 2.6.0, PyTorch 2.16.0, NumPy backend, one requested thread, seed zero,
and `--min-run-time 0.1`. Results depend on the machine and its load.

| n | Operation | Mode | Toydiff (ms) | PyTorch (ms) | Ratio |
| ---: | --- | --- | ---: | ---: | ---: |
| 16 | add | forward | 0.003296 | 0.000462 | 7.14x |
| 16 | add | training | 0.023637 | 0.008552 | 2.76x |
| 16 | matmul | forward | 0.004964 | 0.000899 | 5.52x |
| 16 | matmul | training | 0.045220 | 0.012555 | 3.60x |
| 64 | add | forward | 0.003438 | 0.000686 | 5.01x |
| 64 | add | training | 0.035775 | 0.009500 | 3.77x |
| 64 | matmul | forward | 0.005395 | 0.001298 | 4.16x |
| 64 | matmul | training | 0.062050 | 0.014045 | 4.42x |
| 256 | add | forward | 0.008690 | 0.005642 | 1.54x |
| 256 | add | training | 0.198243 | 0.022817 | 8.69x |
| 256 | matmul | forward | 0.027432 | 0.022634 | 1.21x |
| 256 | matmul | training | 0.348873 | 0.082357 | 4.24x |
| 512 | add | forward | 0.022772 | 0.021366 | 1.07x |
| 512 | add | training | 0.694304 | 0.063260 | 10.98x |
| 512 | matmul | forward | 0.169048 | 0.168090 | 1.01x |
| 512 | matmul | training | 1.562933 | 0.490471 | 3.19x |
