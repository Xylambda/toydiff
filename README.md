# Toydiff

`toydiff` is a simple automatic differentiation library that I created to wrap
my head around how autodiff works. Its engine supports independent storage
backends, using NumPy/SciPy by default and PyTorch as a numerical reference.

The library is very versatile, and can be used to create and train neural
networks (WIP, only linear layers for now).

## Installation
Normal user:
```bash
git clone https://github.com/Xylambda/toydiff.git
pip install toydiff/.
```

Developer:
```bash
git clone https://github.com/Xylambda/toydiff.git
cd toydiff
uv sync --all-extras
source .venv/bin/activate
```

## Tests
To run test, you must install the library as a `developer`.

```bash
cd toydiff/
pytest -v tests/
```

## Benchmarks

Compare addition and matrix multiplication on square CPU float32 inputs:

```bash
python examples/speed_test.py --sizes 16 64 256 512 --csv /tmp/speed.csv
```

`forward` disables gradient tracking. `training` includes clearing gradients,
a fresh forward pass, and backward. Inputs and correctness checks are outside
timing; result allocation, mutation-check snapshots, and garbage collection
are included. Automatic warmups precede repeated median measurements.
`ratio` is Toydiff time divided by PyTorch time; values above one are slower.

Reference run from the audited working tree on `enh/backend-design`,
2026-12-30: default NumPy backend, macOS ARM64, Python 3.12.13, NumPy 2.6.0,
PyTorch 2.16.0, requested thread limit one, seed zero, and
`--min-run-time 0.1`. These are machine-specific measurements, not universal
speed claims. Re-run the command above to measure your own setup.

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

Native thread limits are requests to the linked numerical libraries; timing
also depends on processor, power settings, memory allocation, and system load.

## Backends and engine contracts

The default backend remains NumPy. Select independent PyTorch CPU storage
explicitly or within a factory context:

```python
import toydiff as tdf

with tdf.use_backend("torch"):
    x = tdf.Tensor([2.0, 3.0], track_gradient=True)
    (x * x).sum().backward()
    print(x.gradient.tolist())  # [4.0, 6.0]
```

Install `toydiff[torch]` to use that optional adapter. PyTorch autograd stays
disabled: Toydiff computes the derivatives on both storage implementations.
This PyTorch release itself imports NumPy; the adapter demonstrates independent
storage, not a NumPy-free PyTorch installation. NumPy/SciPy remain the default
package dependencies. The engine can run against an opaque adapter without
importing any of these libraries; no Rust adapter is included yet.
Custom adapters implement `toydiff.backends.Backend` and can be registered
with `tdf.register_backend(name, adapter)` without inheriting a base class.

- Shape, dtype promotion, axis validation, and first-order gradient rules
  belong to the engine. Only floating-point tensors may track gradients.
  Tracking choices are recorded during forward execution. Only leaves may
  change their tracking flag; changing it cannot create an earlier graph edge.
- `Tensor.dtype` is a portable string enum, accepting the existing NumPy
  dtype inputs. Arrays preserve precision; Python inputs default to float32.
- Kernels operate on backend-owned buffers. Missing native mean, standard
  deviation, sigmoid, softmax, and log-softmax kernels use shared
  decompositions with the same logical gradient rule.
- Kernel failures propagate; they never trigger silent fallback or transfer.
  Mixed-backend operations require an explicit `tensor.to_backend(name)`.
  That host copy creates a new leaf and stops the previous gradient graph.
- Seeds belong to each backend's generator. Identical seeds do not promise
  identical streams across libraries.
- Float16 reductions, normalization, and backward calculations use float32
  working values; outputs and accumulated gradients retain their declared dtype.
- Empty normalization preserves the input shape. Standard deviation uses
  `max(N - ddof, 0)` as its divisor; insufficient samples yield NaN or infinity.
- `numpy()` and the legacy `value` property explicitly expose writable CPU
  NumPy views. Saved-value copies retain mutation detection for this API;
  the numerical engine does not use it. Prefer `assign()` for portable
  parameter updates and `tolist()` when NumPy is not wanted.
  Replacing a tensor's shape or dtype clears its stored gradient. Indexed
  assignment also rejects floating-point values into integer storage.

Both built-in adapters run on the CPU. Native kernels may reject unsupported
dtypes or indexing forms; for example, PyTorch does not support negative-step
slices. These errors propagate rather than switching backends. Nonfinite
values also retain backend conventions where an operation does not define a
shared one; for example, NumPy and PyTorch differ on the result of `sign(NaN)`.

## API documentation

Build the Sphinx API reference with rendered mathematical equations:

```bash
uv sync --all-extras
sphinx-build -W -b html docs /tmp/toydiff-docs
```

The reference uses NumPy-style docstrings, `.. math::` blocks, inline
`:math:` roles, and MathJax. Open `/tmp/toydiff-docs/index.html` to consult the
formulas, derivatives, shapes, and edge conventions beside each API.

## Differentiable operations

Choose the factory backend before creating tensors. Existing tensors keep
using the backend that owns their storage.

```python
import toydiff as tdf

with tdf.use_backend("numpy"):  # choose "torch" for PyTorch storage
    x: tdf.Tensor = tdf.Tensor([2.0, 3.0], track_gradient=True)
    loss: tdf.Tensor = (x * x).sum()
    loss.backward()
    print(loss.tolist())        # 13.0
    print(x.gradient.tolist())  # [4.0, 6.0]
```

Leaf gradients accumulate across backward calls. Call `x.zero_grad()` before
starting a fresh calculation when accumulation is unwanted. Intermediate
gradients remain available after backward.

## Neural networks (WIP)

Run the complete [linear regression example](examples/backend_example.py)
with either storage backend:

```bash
python examples/backend_example.py --backend numpy
python examples/backend_example.py --backend torch
```

The example fits `y = 2x + 1` using Toydiff's gradients on both backends.
Its training loop follows this pattern:

```python
import toydiff as tdf
from toydiff.nn.blocks import Linear
from toydiff.nn.functional import mse_loss
from toydiff.nn.optim import SGD

with tdf.use_backend("numpy"):  # choose "torch" for PyTorch storage
    inputs: tdf.Tensor = tdf.Tensor([[-1.0], [0.0], [1.0], [2.0]])
    targets: tdf.Tensor = 2 * inputs + 1
    model: Linear = Linear(1, 1, bias=True)
    assert model.bias is not None
    optimizer: SGD = SGD(model, lr=0.1, beta=0)

    for _ in range(200):
        optimizer.zero_grad()
        loss: tdf.Tensor = mse_loss(model(inputs), targets)
        loss.backward()
        optimizer.step()

    print(model.weights.tolist())
    print(model.bias.tolist())
```
