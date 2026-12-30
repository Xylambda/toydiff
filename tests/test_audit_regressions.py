"""Numerical, storage, and graph invariants across the CPU backends."""

from collections.abc import Callable, Iterator

import numpy as np
import pytest

import toydiff as tdf
from toydiff.backends import get_backend
from toydiff.execution import execute
from toydiff.nn.blocks import Linear
from toydiff.nn.optim import SGD
from toydiff.testing import generate_input


@pytest.fixture(params=["numpy", "torch"])
def backend(request: pytest.FixtureRequest) -> Iterator[str]:
    """Choose storage for the entire calculation."""
    with tdf.use_backend(request.param):
        yield request.param


def test_unsupported_operation_options(backend: str) -> None:
    x = tdf.Tensor([1.0, 2.0], track_gradient=True)
    buffer = np.zeros(2, dtype=np.float32)
    with pytest.raises(TypeError, match="where"):
        x.sum(where=np.array([True, False]))
    with pytest.raises(TypeError, match="alpha"):
        tdf.add(2, x, alpha=3)
    with pytest.raises(TypeError, match="out"):
        tdf.sin(x, out=buffer)
    np.testing.assert_array_equal(buffer, [0, 0])


def test_mixed_power_gradient(backend: str) -> None:
    x = tdf.Tensor([1.01], dtype="float64", track_gradient=True)
    (x ** tdf.Tensor([-128], dtype="int8")).backward()
    assert x.gradient.tolist() == pytest.approx([-128 * 1.01**-129])


def test_float64_assignment(backend: str) -> None:
    x = tdf.zeros(2, dtype="float64")
    x.assign([1.0000000001, 0.0])
    x[1] = 1.0000000001
    assert x.tolist() == [1.0000000001, 1.0000000001]


def test_linear_parameter_replacement(backend: str) -> None:
    layer = Linear(1, 1, bias=True)
    optimizer = SGD(layer, lr=0.5)
    layer.weights = tdf.Tensor([[2.0]], track_gradient=True)
    layer.bias = tdf.Tensor([1.0], track_gradient=True)
    layer(tdf.Tensor([[3.0]])).backward()
    assert layer.weight.gradient.tolist() == [[3.0]]
    assert layer.bias.gradient.tolist() == [1.0]
    optimizer.step()
    state = layer.state_dict()
    assert state["weight"].tolist() == layer.weights.tolist() == [[0.5]]
    assert state["bias"].tolist() == layer.bias.tolist() == [0.5]


def test_integer_division(backend: str) -> None:
    y = tdf.Tensor([16777217], dtype="int64") / 1
    assert y.dtype == tdf.DType.float64
    assert y.tolist() == [16777217.0]


def test_failed_index_write_preserves_graph(backend: str) -> None:
    x = tdf.Tensor([2.0], track_gradient=True)
    y = x * x
    with pytest.raises(IndexError):
        x[9] = 1
    assert x.tolist() == [2.0]
    y.backward()
    assert x.gradient.tolist() == [4.0]


@pytest.mark.parametrize("shape, expected", [(3, (3,)), ((), ())])
def test_generate_input_shapes(
    backend: str, shape: int | tuple[int, ...], expected: tuple[int, ...]
) -> None:
    ((x, reference),) = generate_input(shape)
    assert x.shape == tuple(reference.shape) == expected
    np.testing.assert_array_equal(x.numpy(), reference.detach().numpy())


@pytest.mark.parametrize("name, expected", [("mean", 2.0), ("std", 1.0)])
def test_fallback_integer_axis(name: str, expected: float) -> None:
    backend = get_backend("torch")
    data = backend.array([1.0, 3.0], tdf.DType.float64)
    assert backend.to_list(execute(backend, name, data, axis=0)) == expected


@pytest.mark.parametrize("shape", [(2,), (2, 0, 3)])
def test_backend_transfer(backend: str, shape: tuple[int, ...]) -> None:
    x = tdf.ones(shape, dtype="float64", track_gradient=True)
    target = "torch" if backend == "numpy" else "numpy"
    source = x + 1
    y = source.to_backend(target)
    assert y.backend.name == target and y.shape == shape
    assert y.is_leaf and y.track_gradient and y.dtype == x.dtype
    np.testing.assert_array_equal(y.numpy(), x.numpy() + 1)
    y.assign(tdf.zeros(shape, backend=target))
    np.testing.assert_array_equal(source.numpy(), np.full(shape, 2.0))


@pytest.mark.parametrize(
    "factory", [tdf.ones_like, tdf.zeros_like, tdf.empty_like]
)
def test_like_factory_dtype(backend: str, factory: Callable) -> None:
    assert factory(tdf.ones(2, dtype="float64")).dtype == tdf.DType.float64


def test_iteration_gradient(backend: str) -> None:
    x = tdf.Tensor([[1.0], [2.0]], track_gradient=True)
    first, second = x
    (first + 2 * second).backward()
    assert x.gradient.tolist() == [[1.0], [2.0]]
