"""Array assembly and shape gradients compared with PyTorch."""

import numpy as np
import pytest
import torch

import toydiff as tdf
from tests.helpers import assert_close
from toydiff.exceptions import InplaceModificationError


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize(
    "operation,axis,shapes",
    [
        ("stack", 0, [(2, 3), (2, 3)]),
        ("stack", -1, [(2, 3), (2, 3)]),
        ("stack", -3, [(2, 3), (2, 3)]),
        ("stack", 0, [(), ()]),
        ("stack", 1, [(0, 3), (0, 3)]),
        ("concatenate", 0, [(2, 3), (1, 3)]),
        ("concatenate", -1, [(2, 3), (2, 0), (2, 1)]),
        ("concatenate", 0, [(0,), (0,)]),
    ],
)
def test_join_values_and_weighted_gradients(backend, operation, axis, shapes):
    """Joining preserves values and sends each gradient slice to its source."""
    values = [
        np.arange(np.prod(s)).reshape(s).astype(np.float64) for s in shapes
    ]
    actual_inputs = [
        tdf.Tensor(v, backend=backend, track_gradient=True) for v in values
    ]
    reference_inputs = [torch.tensor(v, requires_grad=True) for v in values]
    actual = getattr(tdf, operation)(actual_inputs, axis=axis)
    expected = getattr(
        torch, "cat" if operation == "concatenate" else "stack"
    )(reference_inputs, dim=axis)
    assert_close(actual, expected)
    weights = np.linspace(0.3, 1.3, actual.size).reshape(actual.shape)
    actual.backward(tdf.Tensor(weights, backend=backend))
    expected.backward(torch.tensor(weights))
    for a, b in zip(actual_inputs, reference_inputs):
        assert_close(a.gradient, b.grad)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("operation", ["stack", "concatenate"])
def test_repeated_inputs_and_mutation(backend, operation):
    """Reusing a tensor sums gradients; edits invalidate the saved operation."""
    x = tdf.Tensor([1.0, 2.0], backend=backend, track_gradient=True)
    fn = getattr(tdf, operation)
    fn((x, x)).sum().backward()
    assert x.gradient.tolist() == [2.0, 2.0]
    result = fn((x, x)).sum()
    x[0] = 3.0
    with pytest.raises(InplaceModificationError):
        result.backward()


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize(
    "shape,axis", [((), 0), ((2, 3), 0), ((2, 3), -1), ((0, 3), -3)]
)
def test_insert_and_remove_axis(backend, shape, axis):
    """Reshaping through a new length-one axis preserves weighted gradients."""
    values = np.arange(np.prod(shape)).reshape(shape).astype(np.float64)
    x = tdf.Tensor(values, backend=backend, track_gradient=True)
    reference = torch.tensor(values, requires_grad=True)
    actual = tdf.squeeze(tdf.unsqueeze(x, axis), axis=axis)
    expected = reference.unsqueeze(axis).squeeze(axis)
    assert_close(actual, expected)
    actual.sum().backward()
    expected.sum().backward()
    assert_close(x.gradient, reference.grad)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_squeeze_all_and_tuple_axes(backend):
    """All singleton dimensions or an explicit tuple can be removed."""
    x = tdf.ones((1, 2, 1, 1), backend=backend, track_gradient=True)
    assert tdf.squeeze(x).shape == (2,)
    y = tdf.squeeze(x, axis=(0, -1))
    assert y.shape == (2, 1)
    y.sum().backward()
    assert x.gradient.tolist() == [[[[1.0]], [[1.0]]]]


def test_shape_errors_and_backend_ownership():
    """Bad axes, empty inputs, incompatible shapes, and implicit transfers fail."""
    x = tdf.ones((2, 3))
    for operation in (tdf.stack, tdf.concatenate):
        with pytest.raises(ValueError):
            operation(())
        with pytest.raises(ValueError):
            operation((x, x), axis=4)
        with pytest.raises(ValueError):
            operation((x, tdf.ones((3, 2))))
        with pytest.raises(ValueError):
            operation((x, tdf.ones((2, 3), backend="torch")))
    with pytest.raises(ValueError):
        tdf.concatenate((tdf.Tensor(2.0),))
    with pytest.raises(ValueError):
        tdf.unsqueeze(x, 3)
    with pytest.raises(ValueError):
        tdf.squeeze(x, 0)
    with pytest.raises(ValueError):
        tdf.squeeze(tdf.ones((1, 1)), (0, 0))
