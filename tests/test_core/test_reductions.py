"""Reduction values, output shapes, and weighted gradients against PyTorch."""

import numpy as np
import pytest
import torch

import toydiff as tdf
from tests.helpers import assert_close, compare_operation, tensor_pair

AXES = [None, 0, 1, -1, (0, 2)]


@pytest.mark.parametrize("name", ["sum", "mean", "max", "min"])
@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("keepdims", [False, True])
def test_reductions(name, axis, keepdims):
    """Reduced axes must be restored before distributing incoming gradients."""
    data = np.random.default_rng(42).normal(size=(2, 3, 4))
    reference = {
        "sum": torch.sum,
        "mean": torch.mean,
        "max": torch.amax,
        "min": torch.amin,
    }[name]
    compare_operation(
        lambda x: getattr(tdf, name)(x, axis=axis, keepdims=keepdims),
        lambda x: reference(x, dim=axis, keepdim=keepdims),
        [data],
    )


@pytest.mark.parametrize("name", ["max", "min"])
def test_reduction_ties(name):
    """Global extrema should share gradients between equally extreme values."""
    data = [[-2.0, 3.0, 3.0], [-2.0, 1.0, 0.0]]
    reference = torch.amax if name == "max" else torch.amin
    compare_operation(getattr(tdf, name), reference, [data])


@pytest.mark.parametrize("axis", [None, 0, 1, -1])
@pytest.mark.parametrize("keepdims", [False, True])
@pytest.mark.parametrize("ddof", [0, 1])
def test_standard_deviation(axis, keepdims, ddof):
    """Standard deviation should use the selected axes and sample count."""
    data = np.array([[0.2, 1.3, -0.5], [2.4, -1.2, 0.7]])
    compare_operation(
        lambda x: tdf.std(x, axis=axis, keepdims=keepdims, ddof=ddof),
        lambda x: torch.std(x, dim=axis, keepdim=keepdims, correction=ddof),
        [data],
    )


def test_standard_deviation_constant_input():
    """Zero variance should not turn a finite reference gradient into NaN."""
    compare_operation(
        lambda x: x.std(ddof=0),
        lambda x: x.std(correction=0),
        [[2.0, 2.0, 2.0]],
    )


@pytest.mark.parametrize("name", ["sum", "mean", "max", "min", "std"])
def test_reductions_without_gradient_tracking(name):
    """Inference reductions should produce values without a backward graph."""
    data = [[0.2, 1.3, 0.8], [2.4, 1.2, 0.7]]
    reference = {
        "sum": torch.sum,
        "mean": torch.mean,
        "max": torch.amax,
        "min": torch.amin,
        "std": lambda x: torch.std(x, correction=0),
    }[name]
    compare_operation(getattr(tdf, name), reference, [data], [False])


def test_empty_sum_and_mean():
    """Empty reductions should follow the reference's zero and NaN results."""
    actual, expected = tensor_pair([], track_gradient=False)
    assert_close(actual.sum(), expected.sum())
    with pytest.warns(RuntimeWarning):
        mean = actual.mean()
    assert np.isnan(mean.numpy()) and torch.isnan(expected.mean())


@pytest.mark.parametrize("name", ["max", "min"])
def test_empty_extrema_raise(name):
    """An empty tensor has no minimum or maximum."""
    with pytest.raises(ValueError):
        getattr(tdf, name)(tdf.Tensor([]))


@pytest.mark.parametrize("name", ["sum", "mean", "max", "min"])
def test_invalid_reduction_axis(name):
    """Axis validation must reject dimensions outside the input rank."""
    with pytest.raises((ValueError, IndexError)):
        getattr(tdf, name)(tdf.Tensor([[1.0, 2.0]]), axis=3)


@pytest.mark.parametrize("name", ["sum", "mean", "max", "min", "std"])
@pytest.mark.parametrize("axis", [None, 0, -1])
def test_scalar_reductions(name, axis):
    """A scalar's valid reduction axes should agree with the reference."""
    references = {
        "sum": torch.sum,
        "mean": torch.mean,
        "max": torch.amax,
        "min": torch.amin,
        "std": lambda x, dim: torch.std(x, dim=dim, correction=0),
    }
    compare_operation(
        lambda x: getattr(tdf, name)(x, axis=axis),
        lambda x: references[name](x, dim=axis),
        [0.7],
    )


def test_duplicate_reduction_axes_are_rejected():
    """Repeating an axis must fail before attempting a reduction."""
    with pytest.raises(ValueError, match="unique"):
        tdf.sum(tdf.Tensor([[1.0, 2.0]]), axis=(0, 0))
