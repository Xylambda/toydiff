"""Linear layers, parameter discovery, and module state behavior."""

import numpy as np
import pytest
import torch

import toydiff as tdf
from tests.helpers import assert_close, tensor_pair
from toydiff.nn.blocks import Linear, Module


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("shape", [(3,), (2, 3), (2, 4, 3)])
def test_linear_forward_and_backward(bias, shape):
    """Identical linear parameters should yield identical input and parameter grads."""
    actual = Linear(3, 2, bias=bias)
    expected = torch.nn.Linear(3, 2, bias=bias)
    weights = np.array([[0.2, -0.4, 0.6], [0.5, 0.1, -0.3]], dtype=np.float32)
    actual.weights.value[:] = weights
    with torch.no_grad():
        expected.weight.copy_(torch.tensor(weights))
        if bias:
            actual.bias.value[:] = [0.1, -0.2]
            expected.bias.copy_(torch.tensor([0.1, -0.2]))
    data = np.random.default_rng(42).normal(size=shape)
    leaf, reference = tensor_pair(data)
    output, reference_output = actual(leaf), expected(reference)
    assert_close(output, reference_output)
    weights = torch.linspace(0.3, 1.3, reference_output.numel()).reshape(
        reference_output.shape
    )
    output.backward(tdf.Tensor(weights.numpy()))
    reference_output.backward(weights)
    assert_close(leaf.gradient, reference.grad)
    assert_close(actual.weights.gradient, expected.weight.grad)
    if bias:
        assert_close(actual.bias.gradient, expected.bias.grad)


class TwoLayerModel(Module):
    """Two ordinary child modules used to exercise recursive discovery."""

    def __init__(self):
        """Create two child layers without custom parameter traversal."""
        super().__init__()
        self.first = Linear(3, 2, bias=True)
        self.second = Linear(2, 1, bias=True)

    def forward(self, tensor):
        """Apply both layers to a tensor."""
        return self.second(self.first(tensor))


@pytest.mark.parametrize("nested", [False, True])
def test_parameter_discovery_is_repeatable(nested):
    """Repeated traversal should return each parameter once without mutation."""
    model = TwoLayerModel() if nested else Linear(3, 2, bias=True)
    expected_count = 4 if nested else 2
    first = list(model.parameters())
    second = list(model.parameters())
    assert len(first) == expected_count
    assert all(isinstance(parameter, tdf.Tensor) for parameter in first)
    assert [id(parameter) for parameter in first] == [id(p) for p in second]
    assert len({id(parameter) for parameter in first}) == expected_count


@pytest.mark.parametrize("criterion", ["none", "zero"])
def test_module_zero_grad(criterion):
    """Clearing module gradients should affect every registered parameter."""
    model = Linear(2, 1, bias=True)
    model(tdf.Tensor([[1.0, 2.0]])).sum().backward()
    model.zero_grad(criterion)
    for parameter in model.parameters():
        if criterion == "none":
            assert parameter.gradient is None
        else:
            np.testing.assert_array_equal(
                parameter.gradient.numpy(), np.zeros(parameter.shape)
            )


def test_state_dict_matches_registered_values():
    """A state dictionary must contain the numerical values of all parameters."""
    model = Linear(2, 1, bias=True)
    state = model.state_dict()
    assert len(state) == 2
    for value, parameter in zip(state.values(), model.parameters()):
        np.testing.assert_array_equal(value.numpy(), parameter.numpy())


def test_state_dict_round_trip():
    """Loading saved parameters should restore a model's predictions."""
    original = Linear(2, 1, bias=True)
    restored = Linear(2, 1, bias=True)
    restored.load_parameters(original.state_dict())
    data = tdf.Tensor([[0.2, 0.8]])
    np.testing.assert_allclose(restored(data).numpy(), original(data).numpy())


def test_register_before_module_initialization():
    """Registering parameters before the base initializer must fail clearly."""
    model = Module.__new__(Module)
    with pytest.raises(AttributeError, match="Module.__init__"):
        model.register_parameter("weight", tdf.Tensor([1.0]))


def test_nested_parameter_names_are_unique_paths():
    """Nested parameter names should identify the owning child module."""
    model = TwoLayerModel()
    expected = torch.nn.Module()
    expected.first = torch.nn.Linear(3, 2)
    expected.second = torch.nn.Linear(2, 1)
    assert {name for name, _ in model.named_parameters()} == {
        name for name, _ in expected.named_parameters()
    }


def test_parameter_discovery_ignores_plain_metadata():
    """Ordinary configuration attributes must not be mistaken for modules."""
    model = TwoLayerModel()
    model.hidden_width = 2
    assert len(list(model.parameters())) == 4


@pytest.mark.parametrize("invalid", ["missing", "shape", "dtype"])
def test_loading_invalid_state_is_atomic(invalid):
    """A malformed state must leave every parameter unchanged."""
    model = Linear(2, 1, bias=True)
    before = model.state_dict()
    state = model.state_dict()
    if invalid == "missing":
        state.pop("bias")
    elif invalid == "shape":
        state["bias"] = tdf.Tensor([0.0, 1.0])
    else:
        state["bias"] = np.array(["invalid"])
    with pytest.raises((ValueError, TypeError)):
        model.load_parameters(state)
    for name, parameter in model.named_parameters():
        np.testing.assert_array_equal(parameter.numpy(), before[name].numpy())


def test_shared_modules_and_optional_parameters():
    """Shared children must not duplicate parameters or recurse through cycles."""
    model = TwoLayerModel()
    model.alias = model.first
    model.first.parent = model
    model.register_parameter("optional", None)
    assert len(list(model.parameters())) == 4


@pytest.mark.parametrize("name", ["", "invalid.name", 1])
def test_invalid_parameter_names(name):
    """Invalid names must be rejected before entering the parameter registry."""
    with pytest.raises(ValueError):
        Module().register_parameter(name, tdf.Tensor([1.0]))


def test_invalid_parameter_value():
    """Plain arrays cannot accidentally become trainable module parameters."""
    with pytest.raises(TypeError):
        Module().register_parameter("weight", np.ones(2))
