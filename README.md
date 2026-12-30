<p align="center">
  <img src="assets/logo.png" width="700">
</p>

toydiff is a small Python library for learning how automatic differentiation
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
`tdf.use_backend("torch")`. toydiff calculates gradients in both cases.

Existing tensors keep their backend. Use `x.to_backend("torch")` to copy one
to another backend. The copy starts a new calculation history.

The [backend tutorial](docs/backend_tutorial.rst) builds a small backend
from Python lists and uses it to calculate gradients.

## Train a model

The [linear regression example](examples/backend_example.py) learns `y = 2x + 1`:

```bash
python examples/backend_example.py --backend numpy
python examples/backend_example.py --backend torch
```

The [regression walkthrough](docs/regression.rst) explains each training step.
For choosing a class instead of predicting a number, follow the
[classification walkthrough](docs/classification.rst):

```bash
python examples/classification.py --backend numpy
python examples/classification.py --backend torch
```

Use `tdf.no_grad()` for predictions without saving gradient history.
`tdf.gradcheck(function, inputs)` checks small float64 calculations by
comparing backward with numerical estimates. `stack`, `concatenate`,
`squeeze`, and `unsqueeze` help arrange tensors.

See the [usage guide](docs/usage.rst) for the training loop and the
[design guide](docs/design.rst) for how toydiff works.

## Documentation and checks

```bash
sphinx-build -W -b html docs docs/_build/html
pytest -q
black -l 79 --check src tests examples profiling docs/conf.py
ruff check .
unref check
```

Open `docs/_build/html/index.html` to read the guide and API reference,
including equations and examples. Generated HTML is ignored by Git.
For a documentation-only environment, install `pip install '.[docs]'`.
The API pages inspect both backends, so this extra includes PyTorch.

See [related libraries](ALTERNATIVES.md) for other approaches to automatic
differentiation.

## Benchmarks

Compare ten operations at four input sizes in the [benchmark guide](docs/benchmarks.rst).
Results include streamlined forward paths and specialized backward functions
on both storage backends:

- [NumPy backend results](docs/benchmarks.rst#numpy-storage).
- [PyTorch backend results](docs/benchmarks.rst#pytorch-storage).
- [Commands to repeat the comparison](docs/benchmarks.rst#repeat-the-full-comparison).
- [How to investigate slow operations](docs/benchmarks.rst#find-where-time-goes).

Build the documentation with the command above, then open
`docs/_build/html/benchmarks.html` for the rendered plots and result tables.
