"""Composed graphs and gradient accumulation compared with PyTorch."""

import numpy as np
import pytest
import torch

import toydiff as tdf
from tests.helpers import assert_close, compare_operation, tensor_pair
from toydiff.core import Add, OperationRunner, Sin


def test_shared_subgraph_gradient():
    """A shared intermediate should receive the sum of all downstream paths."""
    compare_operation(
        lambda x: (x * x) + (x * x),
        lambda x: (x * x) + (x * x),
        [[-1.0, 0.3, 2.0]],
    )
    leaf, reference = tensor_pair([-1.0, 0.3, 2.0])
    shared, reference_shared = leaf * leaf, reference * reference
    actual, expected = (shared * shared + shared).sum(), (
        reference_shared * reference_shared + reference_shared
    ).sum()
    actual.backward()
    expected.backward()
    assert_close(actual, expected)
    assert_close(leaf.gradient, reference.grad)


def test_intermediate_gradients_are_retained():
    """Retained intermediate gradients should match PyTorch retain_grad."""
    leaf, reference = tensor_pair([0.3, 0.7, 1.2])
    intermediate, reference_intermediate = leaf * leaf, reference * reference
    reference_intermediate.retain_grad()
    actual, expected = (
        intermediate.exp().sum(),
        reference_intermediate.exp().sum(),
    )
    actual.backward()
    expected.backward()
    assert_close(intermediate.gradient, reference_intermediate.grad)
    assert_close(leaf.gradient, reference.grad)


def test_repeated_backward_accumulates_only_new_contributions():
    """A second backward call should add one contribution, not reuse old ones."""
    leaf, reference = tensor_pair([0.2, 0.8])
    actual, expected = ((leaf * leaf) * 3).sum(), (
        (reference * reference) * 3
    ).sum()
    for _ in range(2):
        actual.backward()
        expected.backward(retain_graph=True)
    assert_close(leaf.gradient, reference.grad)


def test_independent_graphs_accumulate_leaf_gradients():
    """Reusing leaves in fresh graphs should accumulate their contributions."""
    leaf, reference = tensor_pair([0.2, 0.8])
    for factor in (2, 3):
        (leaf * factor).sum().backward()
        (reference * factor).sum().backward()
    assert_close(leaf.gradient, reference.grad)


def test_composed_nonlinear_graph():
    """A graph with matrix, logarithm, trigonometric, and exponential paths agrees."""
    values = [
        np.array([[0.2, 0.7], [0.8, 1.2]]),
        np.array([[0.5, 0.3], [0.1, 0.9]]),
    ]
    compare_operation(
        lambda x, y: (tdf.sin(x @ y) + (x * y).exp()).log().mean(),
        lambda x, y: (torch.sin(x @ y) + (x * y).exp()).log().mean(),
        values,
    )


def test_operation_runner_matches_public_operation():
    """Direct operation execution should attach the same backward behavior."""
    compare_operation(
        lambda x, y: OperationRunner(Add, x, y).run(),
        torch.add,
        [[1.0, 2.0], [0.3, 0.8]],
    )


def test_operation_gradient_before_forward():
    """An operation cannot expose an output gradient before it has run."""
    operation = Sin(tdf.Tensor([1.0], track_gradient=True))
    with pytest.raises(ValueError):
        operation.get_gradient()


def test_operation_rejects_non_tensor_when_casting_disabled():
    """Disabling automatic casts must reject unsupported input objects."""
    operation = Sin(tdf.Tensor([1.0]))
    with pytest.raises(TypeError):
        operation.check_dtype_and_cast([1.0], cast=False)


def test_untracked_intermediate_in_a_tracked_graph():
    """Backward should stop at an untracked branch rather than call it."""
    compare_operation(
        lambda x, y: x + tdf.sin(y),
        lambda x, y: x + torch.sin(y),
        [[0.3, 0.7], [0.2, 0.8]],
        [True, False],
    )


def test_constant_exponent_does_not_evaluate_undefined_derivative():
    """A fixed integer power of negative values needs no exponent derivative."""
    with np.errstate(invalid="raise"):
        compare_operation(lambda x: x**2, lambda x: x**2, [[-2.0, -0.5, 1.0]])
