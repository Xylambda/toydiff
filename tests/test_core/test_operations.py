"""Forward and backward comparisons for elementwise and matrix operations."""

import operator

import numpy as np
import pytest
import torch

import toydiff as tdf
from tests.helpers import assert_close, compare_operation, tensor_pair

UNARY_NAMES = [
    "log",
    "negative",
    "sigmoid",
    "sin",
    "cos",
    "tan",
    "exp",
    "sign",
    "abs",
    "cosh",
    "sinh",
]
BINARY_NAMES = [
    "add",
    "subtract",
    "multiply",
    "divide",
    "power",
    "maximum",
    "minimum",
]
SHAPES = [(), (5,), (2, 3), (2, 1, 3)]
BROADCAST_SHAPES = [
    ((2, 3), (2, 3)),
    ((2, 3), (3,)),
    ((2, 1), (1, 3)),
    ((), (2, 3)),
    ((2, 3), ()),
    ((2, 1, 3), (1, 4, 1)),
    ((2, 1, 3), (1, 1, 3)),
]


@pytest.mark.parametrize("name", UNARY_NAMES)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("tracking", [False, True])
def test_unary_operations(name, shape, tracking):
    """Compare each unary operation across scalar and multidimensional data."""
    data = np.linspace(-0.9, 0.9, max(1, int(np.prod(shape))))
    if name == "log":
        data = np.abs(data) + 0.3
    data = data.reshape(shape)
    compare_operation(
        getattr(tdf, name), getattr(torch, name), [data], [tracking]
    )


@pytest.mark.parametrize("name", BINARY_NAMES)
@pytest.mark.parametrize("shapes", BROADCAST_SHAPES)
@pytest.mark.parametrize(
    "tracking", [(True, True), (True, False), (False, True), (False, False)]
)
def test_binary_operations(name, shapes, tracking):
    """Compare both operand gradients, including broadcast dimensions."""
    rng = np.random.default_rng(25)
    values = [rng.uniform(0.4, 1.7, shape) for shape in shapes]
    compare_operation(
        getattr(tdf, name),
        torch.pow if name == "power" else getattr(torch, name),
        values,
        tracking,
    )


@pytest.mark.parametrize("name", ["maximum", "minimum"])
@pytest.mark.parametrize("offset", [0.0, 1e-6, -1e-6])
def test_extrema_exact_and_near_ties(name, offset):
    """Only exact ties should split the incoming gradient between operands."""
    left = np.array([-1.0, 0.0, 1.0])
    compare_operation(
        getattr(tdf, name), getattr(torch, name), [left, left + offset]
    )


@pytest.mark.parametrize("shape", [(), (3,), (2, 3)])
def test_absolute_value_at_negative_positive_and_zero(shape):
    """Absolute value must reverse the gradient for negative input values."""
    data = np.resize([-2.0, 0.0, 3.0], max(1, int(np.prod(shape))))
    compare_operation(tdf.abs, torch.abs, [data.reshape(shape)])


@pytest.mark.parametrize(
    "shapes",
    [
        ((2, 3), (3, 4)),
        ((3,), (3,)),
        ((2, 3), (3,)),
        ((3,), (3, 4)),
        ((2, 3, 4), (2, 4, 5)),
        ((2, 3, 4), (4, 5)),
        ((1, 2, 3), (4, 3, 2)),
    ],
)
def test_matmul_shapes(shapes):
    """Compare dot products, matrix products, and batched broadcasting."""
    rng = np.random.default_rng(30)
    compare_operation(
        tdf.matmul, torch.matmul, [rng.normal(size=shape) for shape in shapes]
    )


@pytest.mark.parametrize(
    "tracking", [(True, True, True), (True, False, False)]
)
def test_fma(tracking):
    """Compare matrix multiplication plus a broadcast bias."""
    rng = np.random.default_rng(31)
    values = [rng.normal(size=shape) for shape in [(2, 3), (3, 4), (4,)]]
    compare_operation(tdf.fma, lambda a, b, c: a @ b + c, values, tracking)


@pytest.mark.parametrize(
    "operation",
    [
        operator.add,
        operator.sub,
        operator.mul,
        operator.truediv,
        operator.pow,
    ],
)
@pytest.mark.parametrize("reverse", [False, True])
def test_scalar_arithmetic_operators(operation, reverse):
    """Python operators should match their tensor and reflected forms."""

    def apply(tensor):
        """Apply the selected operator with a scalar on either side."""
        return operation(2.0, tensor) if reverse else operation(tensor, 2.0)

    compare_operation(apply, apply, [[0.5, 1.5, 2.5]])


@pytest.mark.parametrize("name", ["exp", "log", "sigmoid", "add", "multiply"])
def test_float64_precision_is_preserved(name):
    """Float64 operands should not silently become float32 outputs."""
    left, reference = tensor_pair([0.123456789, 1.123456789], dtype=np.float64)
    if name in {"add", "multiply"}:
        actual = getattr(tdf, name)(left, left)
        expected = getattr(torch, name)(reference, reference)
    else:
        actual = getattr(tdf, name)(left)
        expected = getattr(torch, name)(reference)
    assert actual.numpy().dtype == expected.detach().numpy().dtype
    assert_close(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("name", ["add", "multiply", "matmul"])
def test_invalid_operand_shapes(name):
    """Incompatible shapes should fail rather than produce a wrong result."""
    function = getattr(tdf, name)
    reference = getattr(torch, name)
    with pytest.raises(RuntimeError):
        reference(torch.ones(2, 3), torch.ones(4, 2))
    with pytest.raises(ValueError):
        function(tdf.Tensor(np.ones((2, 3))), tdf.Tensor(np.ones((4, 2))))


def test_subtract_accepts_python_scalar():
    """The public subtraction function should support numeric operands."""
    actual = tdf.subtract(2.0, 1.0)
    assert_close(actual, torch.tensor(1.0))


def test_zero_base_with_fixed_zero_exponent():
    """A constant zero exponent should have zero gradients even at zero base."""
    with np.errstate(divide="raise", invalid="raise"):
        compare_operation(lambda x: x**0, lambda x: x**0, [[0.0, -1.0, 2.0]])


@pytest.mark.parametrize("name", ["maximum", "minimum"])
def test_scalar_extrema_tie(name):
    """Scalar ties should split gradients without requiring array assignment."""
    compare_operation(getattr(tdf, name), getattr(torch, name), [0.0, 0.0])
