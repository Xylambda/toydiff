"""Activation and loss values and gradients compared with PyTorch."""

import pytest
import torch.nn.functional as torch_functional

import toydiff as tdf
from tests.helpers import compare_operation
from toydiff.nn import functional


@pytest.mark.parametrize("name", ["relu", "sigmoid", "tanh"])
@pytest.mark.parametrize(
    "data",
    [
        [-1.5, -0.5, 0.3, 1.2],
        [-1.0, 0.0, 1.0],
        [[-1.0, 0.5, 2.0], [1.5, -0.3, -2.0]],
    ],
)
def test_activations(name, data):
    """Activation gradients must cover both sides of zero and zero itself."""
    compare_operation(
        getattr(functional, name), getattr(torch_functional, name), [data]
    )


@pytest.mark.parametrize("name", ["softmax", "log_softmax", "softmin"])
@pytest.mark.parametrize("axis", [None, 0, 1, -1])
@pytest.mark.parametrize("keepdims", [False, True])
def test_normalized_activations(name, axis, keepdims):
    """Axis normalization must preserve input shape and weighted gradients."""
    data = [[-0.8, 0.4, 1.2], [0.2, -0.3, 0.7]]

    def reference(x):
        """Use explicit reference axes, including whole-array normalization."""
        function = getattr(torch_functional, name)
        if axis is None:
            return function(x.flatten(), dim=0).reshape(x.shape)
        return function(x, dim=axis)

    compare_operation(
        lambda x: getattr(functional, name)(x, axis=axis, keepdims=keepdims),
        reference,
        [data],
    )


@pytest.mark.parametrize("name", ["softmax", "log_softmax", "softmin", "tanh"])
def test_large_activation_inputs(name):
    """Finite logits should not overflow when the reference remains finite."""
    data = [[-1000.0, 0.0, 1000.0]]
    reference = getattr(torch_functional, name)
    if name == "tanh":
        compare_operation(getattr(functional, name), reference, [data])
    else:
        compare_operation(
            getattr(functional, name), lambda x: reference(x, dim=-1), [data]
        )


@pytest.mark.parametrize(
    "name,reference_name", [("mse_loss", "mse_loss"), ("mae_loss", "l1_loss")]
)
@pytest.mark.parametrize("reduction", ["mean", "sum"])
@pytest.mark.parametrize("tracking", [(True, True), (True, False)])
def test_regression_losses(name, reference_name, reduction, tracking):
    """Loss gradients must handle positive and negative prediction errors."""
    prediction = [[-1.5, 0.2, 2.0], [0.3, -0.7, 1.2]]
    target = [[0.1, -0.5, 1.0], [0.8, 0.2, -1.0]]
    compare_operation(
        lambda x, y: getattr(functional, name)(x, y, reduction=reduction),
        lambda x, y: getattr(torch_functional, reference_name)(
            x, y, reduction=reduction
        ),
        [prediction, target],
        tracking,
    )


@pytest.mark.parametrize("name", ["mse_loss", "mae_loss"])
@pytest.mark.parametrize("axis", [0, 1, -1])
@pytest.mark.parametrize("keepdims", [False, True])
def test_loss_axis_reductions(name, axis, keepdims):
    """The library's axis options should reduce elementwise reference losses."""
    reference_name = "mse_loss" if name == "mse_loss" else "l1_loss"
    values = [
        [[0.2, -0.4, 1.2], [1.5, 0.8, -0.1]],
        [[0.8, 0.3, -0.2], [0.1, -0.5, 0.7]],
    ]
    compare_operation(
        lambda x, y: getattr(functional, name)(
            x, y, axis=axis, keepdims=keepdims
        ),
        lambda x, y: getattr(torch_functional, reference_name)(
            x, y, reduction="none"
        ).mean(dim=axis, keepdim=keepdims),
        values,
    )


@pytest.mark.parametrize("reduction", ["mean", "sum"])
@pytest.mark.parametrize("axis", [None, 1])
def test_cross_entropy_with_probability_targets(reduction, axis):
    """Soft-label cross entropy should normalize each example's classes."""
    logits = [[1.0, -0.5, 0.3], [0.1, 0.5, -1.0]]
    targets = [[0.7, 0.2, 0.1], [0.1, 0.6, 0.3]]
    compare_operation(
        lambda x, y: functional.cross_entropy_loss(
            x, y, axis=axis, reduction=reduction
        ),
        lambda x, y: torch_functional.cross_entropy(x, y, reduction=reduction),
        [logits, targets],
    )


@pytest.mark.parametrize(
    "name", ["mse_loss", "mae_loss", "cross_entropy_loss"]
)
def test_invalid_loss_reduction(name):
    """Unsupported reductions must report an error rather than use a default."""
    with pytest.raises(ValueError, match="Unsupported"):
        getattr(functional, name)(
            tdf.Tensor([1.0]), tdf.Tensor([0.0]), reduction="invalid"
        )


def test_cross_entropy_rejects_mismatched_target_shape():
    """Probability targets must not silently broadcast across examples."""
    with pytest.raises(ValueError, match="match"):
        functional.cross_entropy_loss(
            tdf.Tensor([[0.3, 0.7]]), tdf.Tensor([0.3, 0.7])
        )


def test_unbatched_cross_entropy():
    """An unbatched score vector should normalize its only class dimension."""
    compare_operation(
        functional.cross_entropy_loss,
        torch_functional.cross_entropy,
        [[0.2, -0.5, 1.0], [0.1, 0.3, 0.6]],
    )
