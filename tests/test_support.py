"""Factories, random sampling, initialization, graph helpers, and test inputs."""

import numpy as np
import pytest
import torch

import toydiff as tdf
from tests.helpers import assert_close, tensor_pair
from toydiff.nn.init import kaiming_uniform
from toydiff.testing import generate_input
from toydiff.utils import draw_graph, gradient_collapse, topological_sort


@pytest.mark.parametrize("name", ["zeros", "ones", "empty"])
@pytest.mark.parametrize("shape", [(), (0, 3), (2, 3)])
@pytest.mark.parametrize("tracking", [False, True])
def test_tensor_factories(name, shape, tracking):
    """Factories should honor shape and tracking without relying on empty data."""
    actual = getattr(tdf, name)(
        shape, dtype=np.float32, track_gradient=tracking
    )
    expected = getattr(torch, name)(
        shape, dtype=torch.float32, requires_grad=tracking
    )
    assert actual.shape == tuple(expected.shape)
    assert actual.track_gradient == expected.requires_grad
    assert actual.is_leaf
    if name != "empty":
        assert_close(actual, expected)


@pytest.mark.parametrize("name", ["zeros_like", "ones_like", "empty_like"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32])
def test_like_factories_and_dtype(name, dtype):
    """Like factories should honor explicit dtype and allocate independent data."""
    original = tdf.Tensor(np.ones((2, 3)))
    actual = getattr(tdf, name)(original, dtype=dtype)
    expected_dtype = torch.from_numpy(np.empty(0, dtype=dtype)).dtype
    expected = getattr(torch, name)(torch.ones(2, 3), dtype=expected_dtype)
    assert actual.shape == tuple(expected.shape)
    assert actual.numpy().dtype == expected.detach().numpy().dtype
    assert not np.shares_memory(actual.numpy(), original.numpy())
    if name != "empty_like":
        assert_close(actual, expected)


@pytest.mark.parametrize("name", ["zeros", "ones", "empty"])
@pytest.mark.parametrize("dtype", [np.float64, np.int32])
def test_factory_explicit_dtype(name, dtype):
    """A factory must not discard the dtype passed by the caller."""
    actual = getattr(tdf, name)((2, 3), dtype=dtype)
    assert actual.numpy().dtype == dtype


@pytest.mark.parametrize("name", ["rand", "randn"])
@pytest.mark.parametrize("shape", [(), (2, 3), (2, 1, 3)])
@pytest.mark.parametrize("tracking", [False, True])
def test_random_tensor_contract(name, shape, tracking):
    """Random constructors should produce independent float32 leaf tensors."""
    actual = getattr(tdf.random, name)(shape, track_gradient=tracking)
    expected = getattr(torch, name)(shape, requires_grad=tracking)
    assert actual.shape == tuple(expected.shape)
    assert actual.numpy().dtype == expected.detach().numpy().dtype
    assert actual.track_gradient == expected.requires_grad
    assert actual.is_leaf and actual.gradient is None
    assert np.isfinite(actual.numpy()).all()
    if name == "rand":
        assert np.all((actual.numpy() >= 0) & (actual.numpy() < 1))


@pytest.mark.parametrize("name", ["rand", "randn"])
def test_random_distribution_and_reproducibility(name):
    """Sample moments should agree with independently sampled reference data."""
    np.random.seed(123)
    first = getattr(tdf.random, name)((20000,)).numpy()
    np.random.seed(123)
    second = getattr(tdf.random, name)((20000,)).numpy()
    np.testing.assert_array_equal(first, second)
    reference = getattr(torch, name)((20000,)).numpy()
    np.testing.assert_allclose(first.mean(), reference.mean(), atol=0.03)
    np.testing.assert_allclose(first.std(), reference.std(), rtol=0.04)


@pytest.mark.parametrize("shape", [(64, 128), (16, 8, 3, 3)])
@pytest.mark.parametrize(
    "nonlinearity,gain", [("linear", 1.0), ("relu", np.sqrt(2.0))]
)
def test_kaiming_distribution(shape, nonlinearity, gain):
    """Initializer scale should match PyTorch for dense and convolution weights."""
    actual = tdf.zeros(shape, dtype=np.float32, track_gradient=True)
    reference = torch.empty(shape)
    torch.nn.init.kaiming_uniform_(reference, nonlinearity=nonlinearity)
    kaiming_uniform(actual, gain=gain)
    np.testing.assert_allclose(
        actual.numpy().std(), reference.numpy().std(), rtol=0.08
    )
    assert abs(actual.numpy().mean()) < 0.03
    assert actual.track_gradient and actual.shape == shape


def test_initializer_preserves_dtype():
    """In-place initialization should retain the original tensor dtype."""
    tensor = tdf.zeros((3, 4), dtype=np.float32)
    kaiming_uniform(tensor)
    assert tensor.numpy().dtype == np.float32
    assert tensor.dtype == tensor.numpy().dtype


def test_vector_initializer_extension():
    """The library's one-dimensional extension should use unit fan-in."""
    tensor = tdf.zeros((1000,))
    kaiming_uniform(tensor, gain=1)
    assert np.all(np.abs(tensor.numpy()) <= np.sqrt(3))
    assert tensor.numpy().std() == pytest.approx(1.0, rel=0.06)


@pytest.mark.parametrize("count", [0, 1, 2, 4])
def test_generate_input_requested_count(count):
    """The testing helper must return exactly the requested number of pairs."""
    pairs = generate_input((2, 3), n_tensors=count)
    assert len(pairs) == count
    for actual, expected in pairs:
        assert_close(actual, expected)
        assert actual.track_gradient and expected.requires_grad
        assert not np.shares_memory(actual.numpy(), expected.detach().numpy())


def test_generate_input_default_count():
    """The documented default should generate one independent tensor pair."""
    assert len(generate_input((2, 3))) == 1


def test_topological_sort_shared_graph():
    """Parents must precede children, with shared nodes visited just once."""
    leaf = tdf.Tensor([1.0, 2.0], track_gradient=True)
    shared = leaf * leaf
    output = shared + shared
    ordered = topological_sort(output)
    assert len(ordered) == len({id(node) for node in ordered})
    assert ordered[0] is leaf and ordered[-1] is output
    positions = {id(node): index for index, node in enumerate(ordered)}
    for node in ordered:
        for parent in node.parents or []:
            assert positions[id(parent)] < positions[id(node)]


@pytest.mark.parametrize(
    "shapes",
    [((2, 3), (3,)), ((2, 1), (1, 3)), ((), (2, 3)), ((2, 1, 3), (1, 4, 1))],
)
def test_gradient_collapse_against_broadcast_autograd(shapes):
    """Broadcast gradient reduction should match reference leaf gradients."""
    left = np.ones(shapes[0], dtype=np.float32)
    right = np.ones(shapes[1], dtype=np.float32)
    _, reference_left = tensor_pair(left)
    _, reference_right = tensor_pair(right)
    output = reference_left + reference_right
    weights = torch.arange(1, output.numel() + 1, dtype=torch.float32)
    weights = weights.reshape(output.shape)
    output.backward(weights)
    gradient_left, gradient_right = gradient_collapse(
        left, right, weights.numpy(), weights.numpy()
    )
    np.testing.assert_allclose(gradient_left, reference_left.grad.numpy())
    np.testing.assert_allclose(gradient_right, reference_right.grad.numpy())


def test_graph_drawing_is_explicitly_unimplemented():
    """The graph visualizer should clearly advertise its current limitation."""
    with pytest.raises(NotImplementedError):
        draw_graph(tdf.Tensor([1.0]))


@pytest.mark.parametrize("count", [-1, 1.5])
def test_generate_input_rejects_invalid_count(count):
    """Invalid helper counts should fail clearly before producing any data."""
    with pytest.raises(ValueError, match="nonnegative integer"):
        generate_input((2, 3), n_tensors=count)


@pytest.mark.parametrize("case", ["scalar", "integer", "negative_gain"])
def test_initializer_rejects_invalid_configuration(case):
    """Invalid initialization requests must not silently change a tensor."""
    dtype = np.int32 if case == "integer" else np.float32
    shape = () if case == "scalar" else (2, 3)
    tensor = tdf.zeros(shape, dtype=dtype)
    gain = -1 if case == "negative_gain" else 1
    with pytest.raises((ValueError, TypeError)):
        kaiming_uniform(tensor, gain=gain)


def test_initializer_accepts_empty_weights():
    """An empty floating-point weight tensor should remain empty."""
    tensor = tdf.zeros((0, 3))
    kaiming_uniform(tensor)
    assert tensor.shape == (0, 3) and tensor.size == 0
