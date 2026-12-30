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

Install plotting tools with `pip install '.[profile,test]'`.

```bash
python examples/speed_test.py --backend numpy --csv /tmp/numpy.csv --plot assets/benchmark-numpy.png
python examples/speed_test.py --backend torch --csv /tmp/torch.csv --plot assets/benchmark-torch.png
python profiling/ops.py --backend numpy --operation add --size 512
```

Forward measures calculation alone. Training includes clearing gradients,
forward, and backward. Both sides use identical CPU float32 inputs, one
requested thread, seed zero, warmup, and repeated median measurements
(`--min-run-time 0.2`). Input creation and correctness checks are not timed.
Plots use logarithmic time axes. Lower is faster.

### NumPy storage

![Toydiff with NumPy versus PyTorch](assets/benchmark-numpy.png)

### PyTorch storage

![Toydiff with PyTorch storage versus PyTorch](assets/benchmark-torch.png)

Reference run: macOS ARM64, Python 3.12.13, NumPy 2.6.0, PyTorch 2.16.0.
Timings vary with machine load. Matplotlib is only needed to draw plots.

### Where the time goes

The main cost is checking saved arrays for edits before backward. In a
100-iteration profile of size-512 addition, these checks took 63 of 83 ms
with NumPy storage and 159 of 184 ms with PyTorch storage. Array copies
added about 10 and 14 ms respectively. These nested profile times overlap;
profiling also adds overhead, so use the plots for speed comparisons.

Changing storage to PyTorch keeps Toydiff's checks, copies, and Python
bookkeeping. It does not use PyTorch's backward engine. That is why the
PyTorch backend does not remove the slowdown. Direct PyTorch is the
reference line in both plots. The profiler measures that loop too.

A useful next optimization is cheaper mutation detection. Simply removing
checks would lose the safety guarantees tested by the library.
