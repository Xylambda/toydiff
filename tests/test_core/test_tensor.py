"""Tensor construction, transforms, indexing, gradient lifecycle, and errors."""

import operator

import numpy as np
import pytest
import torch

import toydiff as tdf
from tests.helpers import assert_close, compare_operation, tensor_pair
from toydiff.exceptions import (
    GradientShapeError,
    InplaceModificationError,
    NullBackwardFunctionError,
    ZeroGradientError,
)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32])
@pytest.mark.parametrize("shape", [(), (0,), (2, 3)])
def test_construction_and_metadata(dtype, shape):
    """Construction should preserve explicit dtype, dimensions, and values."""
    data = np.arange(int(np.prod(shape)), dtype=dtype).reshape(shape)
    actual = tdf.Tensor(data, dtype=dtype)
    expected = torch.tensor(data)
    assert_close(actual, expected)
    assert actual.numpy().dtype == data.dtype
    assert (actual.shape, actual.ndim, actual.size) == (
        tuple(expected.shape),
        expected.ndim,
        expected.numel(),
    )
    data[...] = -10
    assert_close(actual, expected)


@pytest.mark.parametrize("shape", [(6,), (3, 2), (-1, 1), (1, 2, 3)])
def test_reshape(shape):
    """Reshaping should preserve values and map gradients to the old shape."""
    compare_operation(
        lambda x: x.reshape(shape),
        lambda x: x.reshape(shape),
        [np.arange(6).reshape(2, 3)],
    )


def test_fortran_order_reshape():
    """Column-major reshape must reverse its own layout during backward."""
    data = np.arange(6).reshape(2, 3)
    compare_operation(
        lambda x: x.reshape((3, 2), order="F"),
        lambda x: x.T.contiguous().reshape(2, 3).T,
        [data],
    )


@pytest.mark.parametrize("axes", [None, (2, 0, 1), (0, 2, 1), (-1, -3, -2)])
def test_transpose_permutations(axes):
    """The backward permutation must invert the supplied axis order."""
    permutation = (2, 1, 0) if axes is None else axes
    compare_operation(
        lambda x: tdf.transpose(x, axes),
        lambda x: x.permute(permutation),
        [np.arange(24).reshape(2, 3, 4)],
    )


@pytest.mark.parametrize(
    "key",
    [
        1,
        slice(1, None),
        (slice(None), 1),
        (slice(None), slice(None, None, 2)),
        ([0, 0, 1], [1, 1, 2]),
        np.array([[True, False, True], [False, True, False]]),
    ],
)
def test_indexing_and_scatter_gradients(key):
    """Index backward must scatter weighted gradients and sum repeats."""
    compare_operation(
        lambda x: x[key], lambda x: x[key], [np.arange(6).reshape(2, 3)]
    )


@pytest.mark.parametrize(
    "comparison", [operator.gt, operator.ge, operator.lt, operator.le]
)
def test_comparison_values_and_dtype(comparison):
    """Comparison results should be boolean tensors without gradients."""
    left, reference_left = tensor_pair([-1.0, 0.0, 2.0])
    right, reference_right = tensor_pair([0.0, 0.0, 1.0])
    actual = comparison(left, right)
    expected = comparison(reference_left, reference_right)
    assert_close(actual, expected)
    assert actual.numpy().dtype == np.bool_
    assert not actual.track_gradient


@pytest.mark.parametrize(
    "comparison", [operator.gt, operator.ge, operator.lt, operator.le]
)
def test_comparisons_with_python_scalar(comparison):
    """Comparison operators should accept a numeric right-hand operand."""
    actual, expected = tensor_pair([-1.0, 0.0, 2.0])
    assert_close(comparison(actual, 0.0), comparison(expected, 0.0))


def test_detach_is_independent_and_stops_gradients():
    """Detached values should not carry a computation graph or share storage."""
    leaf = tdf.Tensor([1.0, 2.0], track_gradient=True)
    result = leaf * 3
    detached = result.detach()
    assert not detached.track_gradient
    assert detached.is_leaf and detached.parents is None
    assert detached.gradient is None and detached.backward_fn is None
    detached[0] = 100
    np.testing.assert_array_equal(result.numpy(), [3.0, 6.0])


@pytest.mark.parametrize("criterion", ["none", "zero"])
def test_zero_grad_and_recompute(criterion):
    """Clearing a leaf gradient must allow a fresh independent training step."""
    actual, expected = tensor_pair([1.0, 2.0])
    (actual * 2).sum().backward()
    (expected * 2).sum().backward()
    actual.zero_grad(criterion)
    expected.grad = None if criterion == "none" else torch.zeros_like(expected)
    if criterion == "none":
        assert actual.gradient is None
    else:
        assert_close(actual.gradient, expected.grad)
    (actual * 3).sum().backward()
    (expected * 3).sum().backward()
    assert_close(actual.gradient, expected.grad)


def test_invalid_zero_grad_criterion():
    """Misspelled gradient clearing modes must raise a useful error."""
    with pytest.raises(ValueError):
        tdf.Tensor([1.0], track_gradient=True).zero_grad("invalid")


def test_zero_grad_without_tracking():
    """Gradient clearing on an untracked tensor must report misuse."""
    with pytest.raises(ZeroGradientError):
        tdf.Tensor([1.0]).zero_grad()


def test_backward_without_a_graph():
    """Backward on an untracked operation must report the missing function."""
    output = tdf.Tensor([1.0]) + tdf.Tensor([2.0])
    with pytest.raises(NullBackwardFunctionError):
        output.backward()


def test_wrong_upstream_gradient_shape():
    """A gradient with incompatible dimensions must be rejected explicitly."""
    leaf = tdf.Tensor([1.0, 2.0], track_gradient=True)
    output = tdf.sin(leaf)
    with pytest.raises(GradientShapeError):
        output.backward(tdf.Tensor(np.ones((2, 2))))


def test_leaf_backward_uses_supplied_gradient():
    """Leaf backward should store an explicit incoming gradient."""
    tensor = tdf.Tensor([1.0, 2.0], track_gradient=True)
    with pytest.warns(UserWarning, match="leaf"):
        tensor.backward(tdf.Tensor([0.5, -2.0]))
    np.testing.assert_array_equal(tensor.gradient.numpy(), [0.5, -2.0])


def test_protect_result_after_backward():
    """A result already used for backward must reject item assignment."""
    result = tdf.Tensor([1.0, 2.0], track_gradient=True) * 2
    result.backward()
    assert result.backward_called
    with pytest.raises(InplaceModificationError):
        result[0] = 0


def test_leaf_mutation_after_forward():
    """Changing a saved operand should be rejected rather than corrupt a grad."""
    leaf = tdf.Tensor([2.0], track_gradient=True)
    output = leaf * leaf
    with pytest.raises(InplaceModificationError):
        leaf[0] = 10
        output.backward()


def test_copy_preserves_values_and_gradient_path():
    """A tensor copy should behave like a differentiable PyTorch clone."""
    compare_operation(lambda x: x.copy(), lambda x: x.clone(), [[1.0, 2.0]])


def test_invalid_leaf_operation_name():
    """Leaf tensors cannot claim to be produced by an operation."""
    with pytest.raises(ValueError):
        tdf.Tensor([1.0], is_leaf=True, op_name="Add")


def test_iteration_length_and_repr():
    """Tensor inspection should expose its values without changing them."""
    tensor = tdf.Tensor([[1.0, 2.0], [3.0, 4.0]])
    assert len(tensor) == 2
    np.testing.assert_array_equal(list(tensor), tensor.numpy())
    assert "Tensor" in repr(tensor) and "track_gradient=False" in repr(tensor)
    assert "Backward" in repr(tensor + tensor)


@pytest.mark.parametrize("name", ["log", "exp", "sigmoid", "abs"])
def test_tensor_unary_method(name):
    """Tensor convenience methods should match the corresponding reference."""
    compare_operation(
        lambda x: getattr(x, name)(), getattr(torch, name), [[0.3, 0.7, 1.2]]
    )


@pytest.mark.parametrize("name", ["maximum", "minimum", "matmul"])
def test_tensor_binary_method(name):
    """Tensor binary methods should preserve both operand gradient paths."""
    compare_operation(
        lambda x, y: getattr(x, name)(y),
        getattr(torch, name),
        [[[1.0, 2.0], [3.0, 4.0]], [[0.5, 1.5], [2.5, 3.5]]],
    )


@pytest.mark.parametrize("name", ["max", "min"])
def test_tensor_extreme_reduction_method(name):
    """Tensor extrema methods should retain the correct winning gradient."""
    reference = torch.amax if name == "max" else torch.amin
    compare_operation(
        lambda x: getattr(x, name)(),
        reference,
        [[[1.0, -2.0, 0.3], [0.7, 3.0, 1.2]]],
    )


def test_transpose_property_and_matmul_operators():
    """Transpose and both matrix operator directions must retain gradients."""
    compare_operation(
        lambda x: x @ x.T, lambda x: x @ x.T, [np.arange(6).reshape(2, 3)]
    )
    compare_operation(
        lambda x: x.__rmatmul__(tdf.Tensor([[1.0, 2.0]])),
        lambda x: torch.tensor([[1.0, 2.0]]) @ x,
        [[[1.0], [3.0]]],
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32])
def test_numpy_input_precision_is_inferred(dtype):
    """NumPy inputs should retain their dtype without an explicit override."""
    data = np.array([1, 2], dtype=dtype)
    actual = tdf.Tensor(data)
    expected = torch.tensor(data)
    assert actual.numpy().dtype == expected.numpy().dtype
    assert_close(actual, expected)


@pytest.mark.parametrize("mutation", ["operand", "output"])
def test_exported_array_is_independent(mutation):
    """Editing exported arrays leaves saved forward values unchanged."""
    leaf = tdf.Tensor([0.3, 0.7], track_gradient=True)
    output = leaf.exp()
    modified = leaf if mutation == "operand" else output
    modified.numpy()[0] = 100
    modified.value[0] = 100
    assert modified.tolist()[0] != 100
    output.backward()
    np.testing.assert_allclose(leaf.gradient.numpy(), np.exp([0.3, 0.7]))


def test_array_upstream_gradient():
    """An explicit NumPy gradient should preserve the receiving dtype."""
    actual, expected = tensor_pair([0.3, 0.7], dtype=np.float64)
    output, reference = actual * actual, expected * expected
    incoming = np.array([0.2, -0.5], dtype=np.float64)
    output.backward(incoming)
    reference.backward(torch.tensor(incoming))
    assert_close(actual.gradient, expected.grad, rtol=1e-12, atol=1e-12)
    assert actual.gradient.numpy().dtype == np.float64
