"""Small helpers for comparing independent Toydiff and PyTorch graphs."""

import numpy as np
import torch

import toydiff as tdf


def tensor_pair(values, track_gradient=True, dtype=np.float32):
    """Create independent tensors containing identical input values.

    Parameters
    ----------
    values : array_like
        Input data shared by value, never by mutable storage.
    track_gradient : bool, optional
        Whether both tensors should accumulate gradients.
    dtype : numpy.dtype, optional
        Data type for both tensors.

    Returns
    -------
    tuple of toydiff.Tensor and torch.Tensor
        Independent tensors for the two computation graphs.
    """
    data = np.asarray(values, dtype=dtype)
    return (
        tdf.Tensor(data.copy(), dtype=dtype, track_gradient=track_gradient),
        torch.tensor(data.copy(), requires_grad=track_gradient),
    )


def assert_close(actual, expected, rtol=2e-5, atol=2e-6):
    """Compare tensor shapes and values, allowing float32 rounding error.

    Parameters
    ----------
    actual : toydiff.Tensor
        Result produced by the library under test.
    expected : torch.Tensor
        Independent reference result.
    rtol, atol : float, optional
        Relative and absolute numerical tolerances.
    """
    assert actual is not None, "expected a tensor, received None"
    assert actual.shape == tuple(expected.shape)
    np.testing.assert_allclose(
        actual.numpy(), expected.detach().numpy(), rtol=rtol, atol=atol
    )


def compare_operation(toy_function, torch_function, values, tracking=None):
    """Compare outputs and weighted backward passes for an operation.

    Parameters
    ----------
    toy_function, torch_function : callable
        Equivalent computations in the two libraries.
    values : sequence of array_like
        Operands used to construct independent leaf tensors.
    tracking : sequence of bool, optional
        Gradient tracking per operand; defaults to all operands.

    Returns
    -------
    tuple of toydiff.Tensor and torch.Tensor
        Forward results after checking gradients where enabled.
    """
    if tracking is None:
        tracking = [True] * len(values)
    pairs = [tensor_pair(data, track) for data, track in zip(values, tracking)]
    actual = toy_function(*(pair[0] for pair in pairs))
    expected = torch_function(*(pair[1] for pair in pairs))
    assert_close(actual, expected)
    assert actual.track_gradient == expected.requires_grad
    if expected.requires_grad:
        weights = np.linspace(0.3, 1.3, expected.numel(), dtype=np.float32)
        weights = weights.reshape(tuple(expected.shape))
        actual.backward(tdf.Tensor(weights))
        expected.backward(torch.tensor(weights))
        for toy_input, torch_input in pairs:
            if torch_input.requires_grad:
                assert_close(toy_input.gradient, torch_input.grad)
            else:
                assert toy_input.gradient is None
    else:
        assert actual.backward_fn is None
    return actual, expected
