"""Optimizer trajectories compared with independent PyTorch SGD parameters."""

import numpy as np
import pytest
import torch

import toydiff as tdf
from tests.helpers import assert_close
from toydiff.nn.blocks import Module
from toydiff.nn.optim import SGD, Optimizer


def model_pair():
    """Create two models with the same two independent parameter tensors.

    Returns
    -------
    tuple of Module and list of torch.nn.Parameter
        Model parameters in matching registration order.
    """
    model = Module()
    reference = []
    for name, values in [("weight", [1.0, -2.0]), ("bias", [0.5])]:
        model.register_parameter(name, tdf.Tensor(values, track_gradient=True))
        reference.append(torch.nn.Parameter(torch.tensor(values)))
    return model, reference


@pytest.mark.parametrize("beta", [None, 0.0, 0.9])
@pytest.mark.parametrize("steps", [1, 3])
def test_sgd_parameter_trajectories(beta, steps):
    """Momentum belongs to each parameter and must persist across steps."""
    model, parameters = model_pair()
    actual = SGD(model, lr=0.1, beta=beta)
    expected = torch.optim.SGD(
        parameters, lr=0.1, momentum=0.0 if beta is None else beta
    )
    for step in range(steps):
        for index, (parameter, reference) in enumerate(
            zip(model.parameters(), parameters)
        ):
            gradient = np.full(
                parameter.shape,
                (index + 1) * (step + 1) * 0.2,
                dtype=np.float32,
            )
            parameter.gradient = tdf.Tensor(gradient)
            reference.grad = torch.tensor(gradient)
        actual.step()
        expected.step()
        for parameter, reference in zip(model.parameters(), parameters):
            assert_close(parameter, reference)


def test_sgd_skips_parameters_without_gradients():
    """An unused parameter should remain unchanged during an optimizer step."""
    model, parameters = model_pair()
    first = next(model.parameters())
    first.gradient = tdf.Tensor([0.2, 0.3])
    parameters[0].grad = torch.tensor([0.2, 0.3])
    SGD(model, lr=0.1, beta=None).step()
    torch.optim.SGD(parameters, lr=0.1).step()
    for actual, expected in zip(model.parameters(), parameters):
        assert_close(actual, expected)


@pytest.mark.parametrize("criterion", ["none", "zero"])
def test_optimizer_zero_grad(criterion):
    """Optimizer gradient clearing must reach every registered parameter."""
    model, _ = model_pair()
    for parameter in model.parameters():
        parameter.gradient = tdf.Tensor(np.ones(parameter.shape))
    SGD(model).zero_grad(criterion)
    for parameter in model.parameters():
        if criterion == "none":
            assert parameter.gradient is None
        else:
            np.testing.assert_array_equal(
                parameter.gradient.numpy(), np.zeros(parameter.shape)
            )


def test_base_optimizer_requires_step_implementation():
    """The optimizer base class must not silently perform an empty update."""
    model, _ = model_pair()
    with pytest.raises(NotImplementedError):
        Optimizer(model, lr=0.1).step()


@pytest.mark.parametrize("lr,beta", [(-0.1, 0.9), (0.1, -0.5)])
def test_invalid_optimizer_hyperparameters(lr, beta):
    """Invalid step sizes and momentum values must be rejected before training."""
    model, parameters = model_pair()
    with pytest.raises(ValueError):
        torch.optim.SGD(parameters, lr=lr, momentum=beta)
    with pytest.raises(ValueError):
        SGD(model, lr=lr, beta=beta)


def test_optimizer_rejects_wrong_gradient_shape():
    """A malformed gradient must never resize a parameter through broadcasting."""
    from toydiff.exceptions import GradientShapeError

    model, _ = model_pair()
    first = next(model.parameters())
    first.gradient = tdf.Tensor(np.ones((2, 2)))
    before = first.numpy().copy()
    with pytest.raises(GradientShapeError):
        SGD(model).step()
    np.testing.assert_array_equal(first.numpy(), before)


def test_training_steps_match_pytorch():
    """A full forward, loss, backward, and momentum loop should match PyTorch."""
    from toydiff.nn.blocks import Linear
    from toydiff.nn.functional import mse_loss

    actual = Linear(2, 1, bias=True)
    expected = torch.nn.Linear(2, 1)
    actual.weights.value[:] = [[0.2, -0.3]]
    actual.bias.value[:] = [0.1]
    with torch.no_grad():
        expected.weight.copy_(torch.tensor(actual.weights.numpy()))
        expected.bias.copy_(torch.tensor(actual.bias.numpy()))
    features = np.array([[0.2, 0.7], [-0.5, 1.0]], dtype=np.float32)
    targets = np.array([[0.3], [-0.8]], dtype=np.float32)
    optimizer = SGD(actual, lr=0.1, beta=0.9)
    reference_optimizer = torch.optim.SGD(
        expected.parameters(), lr=0.1, momentum=0.9
    )
    for _ in range(4):
        optimizer.zero_grad()
        reference_optimizer.zero_grad()
        loss = mse_loss(actual(tdf.Tensor(features)), tdf.Tensor(targets))
        reference_loss = torch.nn.functional.mse_loss(
            expected(torch.tensor(features)), torch.tensor(targets)
        )
        assert_close(loss, reference_loss)
        loss.backward()
        reference_loss.backward()
        optimizer.step()
        reference_optimizer.step()
        assert_close(actual.weights, expected.weight)
        assert_close(actual.bias, expected.bias)
