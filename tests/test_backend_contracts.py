"""Regression checks for portable storage, shapes, and gradient state."""

from collections.abc import Callable

import numpy as np
import pytest
import torch

import toydiff as tdf
from tests.helpers import assert_close
from toydiff.backends import Backend, get_backend
from toydiff.backends.numpy import NumPyBackend
from toydiff.backends.torch import TorchBackend
from toydiff.exceptions import InplaceModificationError
from toydiff.nn.functional import log_softmax, softmax


@pytest.fixture(params=["numpy", "numpy-composed", "torch"])
def backend(request: pytest.FixtureRequest) -> Backend:
    """Build independent adapters so kernel overrides cannot leak into tests.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Adapter variant selected by pytest.

    Returns
    -------
    Backend
        Fresh native adapter, optionally exercising shared decompositions.
    """
    if request.param == "torch":
        return TorchBackend()

    adapter = NumPyBackend()
    if request.param == "numpy-composed":
        for name in ("mean", "std", "sigmoid", "softmax", "log_softmax"):
            adapter.kernels.pop(name)
    return adapter


@pytest.mark.parametrize("shape", [(0,), (2, 0), (0, 3)])
@pytest.mark.parametrize("function", [softmax, log_softmax])
def test_empty_normalization(
    backend: Backend, shape: tuple[int, ...], function: Callable
) -> None:
    """Empty normalization preserves shape and has an empty input gradient."""
    values = np.empty(shape, dtype=np.float64)
    x = tdf.Tensor(values, backend=backend, track_gradient=True)
    reference = torch.tensor(values, requires_grad=True)
    actual = function(x, axis=-1)
    expected = getattr(torch, function.__name__)(reference, dim=-1)
    assert_close(actual, expected)
    actual.sum().backward()
    expected.sum().backward()
    assert_close(x.gradient, reference.grad)


@pytest.mark.parametrize("scalar", [2, 0.5])
@pytest.mark.parametrize("operation", ["add", "multiply"])
def test_boolean_scalar_promotion(
    backend: Backend, scalar: float, operation: str
) -> None:
    """Numerical scalar values must not be collapsed into boolean constants."""
    values = np.array([True, False])
    x = tdf.Tensor(values, backend=backend)
    actual = getattr(tdf, operation)(x, scalar)
    expected = getattr(np, operation)(values, scalar)
    np.testing.assert_array_equal(actual.numpy(), expected)
    assert actual.dtype.value == expected.dtype.name


@pytest.mark.parametrize("correction", [3, 4])
@pytest.mark.parametrize("values", [[1.0, 2.0, 3.0], [2.0, 2.0, 2.0]])
def test_exhausted_standard_deviation(
    backend: Backend, correction: int, values: list[float]
) -> None:
    """Too few samples follow PyTorch's infinite/NaN values and gradients."""
    x = tdf.Tensor(
        values, dtype="float64", backend=backend, track_gradient=True
    )
    reference = torch.tensor(values, dtype=torch.float64, requires_grad=True)
    with np.errstate(all="ignore"):
        actual = x.std(ddof=correction)
        expected = reference.std(correction=correction)
        assert_close(actual, expected)
        actual.backward()
        expected.backward()
    assert_close(x.gradient, reference.grad)


@pytest.mark.parametrize("exponent", [-2.0, 0.0, 0.5])
def test_zero_base_power_gradient(backend: Backend, exponent: float) -> None:
    """Requested exponent gradients distinguish zero bases and negative powers."""
    x = tdf.Tensor([0.0], backend=backend, track_gradient=True)
    y = tdf.Tensor([exponent], backend=backend, track_gradient=True)
    reference_x = torch.tensor([0.0], requires_grad=True)
    reference_y = torch.tensor([exponent], requires_grad=True)
    with np.errstate(all="ignore"):
        actual = x**y
        expected = reference_x**reference_y
        actual.backward()
        expected.backward()
    assert_close(actual, expected)
    assert_close(x.gradient, reference_x.grad)
    assert_close(y.gradient, reference_y.grad)


@pytest.mark.parametrize("name", ["maximum", "minimum"])
def test_nan_extreme_gradient(backend: Backend, name: str) -> None:
    """Undefined elementwise extrema use PyTorch's explicit NaN convention."""
    left = [float("nan"), 2.0]
    right = [1.0, float("nan")]
    x = tdf.Tensor(left, backend=backend, track_gradient=True)
    y = tdf.Tensor(right, backend=backend, track_gradient=True)
    reference_x = torch.tensor(left, requires_grad=True)
    reference_y = torch.tensor(right, requires_grad=True)
    actual = getattr(tdf, name)(x, y)
    expected = getattr(torch, name)(reference_x, reference_y)
    actual.sum().backward()
    expected.sum().backward()
    assert_close(actual, expected)
    assert_close(x.gradient, reference_x.grad)
    assert_close(y.gradient, reference_y.grad)


@pytest.mark.parametrize("kind", ["mask", "repeated", "tuple-mask"])
def test_tensor_indexing(backend: Backend, kind: str) -> None:
    """Tensor indices stay on their adapter and accumulate repeated gradients."""
    values = np.arange(6, dtype=np.float32).reshape(2, 3)
    x = tdf.Tensor(values, backend=backend, track_gradient=True)
    reference = torch.tensor(values, requires_grad=True)
    if kind == "mask":
        actual, expected = x[x > 2], reference[reference > 2]
    elif kind == "repeated":
        key = tdf.Tensor([0, 0, 1], dtype="int64", backend=backend)
        actual, expected = x[key], reference[[0, 0, 1]]
    else:
        key = tdf.Tensor([True, False, True], dtype="bool", backend=backend)
        actual, expected = x[:, key], reference[:, [True, False, True]]
    assert_close(actual, expected)
    actual.sum().backward()
    expected.sum().backward()
    assert_close(x.gradient, reference.grad)


def test_negative_stride_host_array(backend: Backend) -> None:
    """A reversed NumPy input is copied without changing its logical values."""
    values = np.arange(6, dtype=np.float64).reshape(2, 3)[:, ::-1]
    actual = tdf.Tensor(values, backend=backend)
    np.testing.assert_array_equal(actual.numpy(), values)
    actual.value = values
    np.testing.assert_array_equal(actual.numpy(), values)


@pytest.mark.parametrize("replacement", [1.5, [1.5, 2.5]])
def test_index_assignment_rejects_float_into_integer(
    backend: Backend, replacement: object
) -> None:
    """Indexed assignment rejects floating-point truncation before writing."""
    x = tdf.Tensor([1, 2], dtype="int32", backend=backend)
    with pytest.raises(TypeError, match="floating"):
        x[:] = replacement
    assert x.tolist() == [1, 2]
    x[:] = [3, 4]
    assert x.tolist() == [3, 4]


def test_nonleaf_tracking_cannot_change(backend: Backend) -> None:
    """Changing a recorded computation's tracking cannot cut its graph."""
    leaf = tdf.Tensor([2.0], backend=backend, track_gradient=True)
    tracked = leaf * leaf
    with pytest.raises(ValueError, match="leaf"):
        tracked.track_gradient = False
    untracked = tracked.detach() * 2
    with pytest.raises(ValueError, match="leaf"):
        untracked.track_gradient = True


def test_enabling_leaf_after_forward_does_not_create_edge(
    backend: Backend,
) -> None:
    """Backward follows the tracking choices made during forward evaluation."""
    x = tdf.Tensor([2.0], backend=backend)
    y = tdf.Tensor([3.0], backend=backend, track_gradient=True)
    result = (x * y).sum()
    x.track_gradient = True
    result.backward()
    assert x.gradient is None
    assert y.gradient.tolist() == [2.0]


def test_mutation_failure_does_not_partly_accumulate(backend: Backend) -> None:
    """All saved values are checked before any leaf gradient is changed."""
    x = tdf.Tensor([2.0], backend=backend, track_gradient=True)
    y = tdf.Tensor([3.0], backend=backend, track_gradient=True)
    (y * 3).sum().backward()
    result = (x * x + y * y).sum()
    x[0] = 9.0
    with pytest.raises(InplaceModificationError):
        result.backward()
    assert x.gradient is None
    assert y.gradient.tolist() == [3.0]


def test_signed_zero_mutation_is_detected(backend: Backend) -> None:
    """Signed zeros compare equal numerically but can change later arithmetic."""
    x = tdf.Tensor([0.0], backend=backend, track_gradient=True)
    result = (x * 2).sum()
    x[0] = -0.0
    with pytest.raises(InplaceModificationError):
        result.backward()


def test_numpy_automatic_order_backward() -> None:
    """Automatic reshape order must be resolved from the forward input layout."""
    values = np.asfortranarray([[1.0, 2.0], [3.0, 4.0]])
    x = tdf.Tensor(values, backend="numpy", track_gradient=True)
    result = x.reshape((4,), order="A")
    result.backward(tdf.Tensor([1.0, 2.0, 3.0, 4.0], backend="numpy"))
    assert x.gradient.tolist() == [[1.0, 3.0], [2.0, 4.0]]


@pytest.mark.parametrize("shape", [(), (1,), (1, 1)])
@pytest.mark.parametrize("value", [0.0, 1.0])
def test_single_element_truth(
    backend: Backend, shape: tuple[int, ...], value: float
) -> None:
    """One-element truth depends on the value, not the leading dimension."""
    x = tdf.Tensor(np.full(shape, value), backend=backend)
    assert bool(x) is bool(value)


@pytest.mark.parametrize("values", [[], [0.0, 1.0]])
def test_ambiguous_truth_raises(backend: Backend, values: list[float]) -> None:
    """Empty and multi-element tensors cannot silently choose a branch."""
    with pytest.raises(ValueError, match="ambiguous"):
        bool(tdf.Tensor(values, backend=backend))


def test_backend_copy_uses_operand_owner(backend: Backend) -> None:
    """A tensor copy preserves its owner despite the factory default context."""
    source = tdf.Tensor([2.0], backend=backend)
    other = "numpy" if backend.name == "torch" else "torch"
    with tdf.use_backend(other):
        copied = tdf.Tensor(source)
    assert copied.backend is backend
    copied[0] = 8.0
    assert source.tolist() == [2.0]


@pytest.mark.parametrize("bad", [object(), 42])
def test_invalid_backend_rejected_at_selection(bad: object) -> None:
    """Adapter validation fails at selection instead of later storage access."""
    with pytest.raises(TypeError, match="Backend"):
        get_backend(bad)


@pytest.mark.parametrize(
    "name", ["mean", "std", "sigmoid", "softmax", "log_softmax"]
)
def test_float16_working_precision(backend: Backend, name: str) -> None:
    """Half-precision groups exceeding 65504 elements use wider intermediates."""
    values = np.ones(70000, dtype=np.float16)
    values[0] = 2
    x = tdf.Tensor(values, backend=backend, track_gradient=True)
    reference = torch.tensor(values, requires_grad=True)
    if name in {"softmax", "log_softmax"}:
        function = softmax if name == "softmax" else log_softmax
        actual = function(x, axis=0)
        expected = getattr(torch, name)(reference, dim=0)
    elif name == "std":
        actual = x.std(ddof=0)
        expected = reference.std(correction=0)
    else:
        actual = getattr(x, name)()
        expected = getattr(reference, name)()
    assert actual.dtype == tdf.DType.float16
    np.testing.assert_allclose(
        actual.numpy(), expected.detach().numpy(), rtol=2e-3, atol=2e-7
    )
    weights = np.linspace(0.5, 1.5, expected.numel(), dtype=np.float16)
    weights = weights.reshape(tuple(expected.shape))
    actual.backward(tdf.Tensor(weights, backend=backend))
    expected.backward(torch.tensor(weights))
    assert x.gradient.dtype == tdf.DType.float16
    np.testing.assert_allclose(
        x.gradient.numpy(), reference.grad.numpy(), rtol=2e-3, atol=2e-7
    )


@pytest.mark.parametrize("metadata", ["shape", "dtype"])
def test_value_metadata_change_discards_stale_gradient(
    backend: Backend, metadata: str
) -> None:
    """A gradient accumulated for old shape or precision cannot be reused."""
    x = tdf.Tensor([1.0, 2.0], backend=backend, track_gradient=True)
    (x * x).sum().backward()
    replacement = (
        np.array([3.0], dtype=np.float32)
        if metadata == "shape"
        else np.array([3.0, 4.0], dtype=np.float64)
    )
    x.value = replacement
    assert x.gradient is None
    (x * x).sum().backward()
    np.testing.assert_array_equal(x.gradient.numpy(), 2 * replacement)
    assert x.gradient.dtype == x.dtype


def test_non_native_byte_order_input(backend: Backend) -> None:
    """Host byte order is normalized at the adapter rather than rejected."""
    values = np.array([1.0, 2.0], dtype=">f8")
    x = tdf.Tensor(values, backend=backend)
    np.testing.assert_array_equal(x.numpy(), [1.0, 2.0])
    assert x.dtype == tdf.DType.float64


def test_numpy_integer_reshape_dimension(backend: Backend) -> None:
    """Reshape accepts NumPy integer dimensions just as tensor factories do."""
    x = tdf.Tensor([[1.0, 2.0], [3.0, 4.0]], backend=backend)
    assert x.reshape(np.int64(4)).tolist() == [1.0, 2.0, 3.0, 4.0]


def test_backend_copy_is_independent(backend: Backend) -> None:
    """Updating a copy must leave the original storage unchanged."""
    x = backend.array([1.0], tdf.DType.float32)
    copy = backend.copy(x)
    backend.assign(copy, backend.array([2.0], tdf.DType.float32))
    assert backend.to_list(copy) == [2.0]
    assert backend.to_list(x) == [1.0]


def test_optimizer_preflight_preserves_parameters(backend: Backend) -> None:
    """A later invalid gradient cannot partly update parameters or momentum."""
    from toydiff.exceptions import GradientShapeError
    from toydiff.nn.blocks import Module
    from toydiff.nn.optim import SGD

    model = Module()
    first = tdf.Tensor([1.0], backend=backend, track_gradient=True)
    last = tdf.Tensor([2.0], backend=backend, track_gradient=True)
    model.register_parameter("first", first)
    model.register_parameter("last", last)
    first.gradient = tdf.Tensor([1.0], backend=backend)
    last.gradient = tdf.Tensor([1.0, 2.0], backend=backend)
    optimizer = SGD(model)
    with pytest.raises(GradientShapeError):
        optimizer.step()
    assert first.tolist() == [1.0]
    assert last.tolist() == [2.0]
    assert optimizer._momentum == {}


def test_tensor_mask_assignment(backend: Backend) -> None:
    """Mask assignment uses backend buffers without iterating Tensor values."""
    x = tdf.Tensor([-2.0, 0.0, 3.0], backend=backend)
    x[x > 0] = 7.0
    assert x.tolist() == [-2.0, 0.0, 7.0]


def test_tensor_index_rejects_cross_backend(backend: Backend) -> None:
    """Indices cannot silently transfer between adapters, even on the CPU."""
    other = NumPyBackend() if backend.name == "torch" else TorchBackend()
    x = tdf.Tensor([1.0, 2.0], backend=backend)
    key = tdf.Tensor([True, False], dtype="bool", backend=other)
    with pytest.raises(ValueError, match="backend"):
        x[key]


def test_factory_context_restores_after_error(backend: Backend) -> None:
    """Nested defaults restore the enclosing adapter and survive exceptions."""
    original = get_backend()
    with tdf.use_backend(backend):
        assert tdf.Tensor([1.0]).backend is backend
        with pytest.raises(RuntimeError, match="example failure"):
            with tdf.use_backend(NumPyBackend()):
                raise RuntimeError("example failure")
        assert get_backend() is backend
    assert get_backend() is original


def test_native_kernel_errors_do_not_trigger_fallback(
    backend: Backend, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A broken native kernel remains visible rather than being bypassed."""

    def fail(*args: object, **kwargs: object) -> object:
        """Reject execution with a recognizable native diagnostic.

        Parameters
        ----------
        *args, **kwargs : object
            Unused native kernel operands and attributes.

        Raises
        ------
        RuntimeError
            Always, to simulate failure inside an available kernel.
        """
        raise RuntimeError("native kernel failed")

    monkeypatch.setitem(backend.kernels, "mean", fail)
    x = tdf.Tensor([1.0, 2.0], backend=backend)
    with pytest.raises(RuntimeError, match="native kernel failed"):
        x.mean()


def test_package_import_does_not_load_array_libraries() -> None:
    """Engine imports remain usable before an optional adapter is loaded."""
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent("""
        import builtins
        import sys

        original_import = builtins.__import__

        def no_array_libraries(name, *args, **kwargs):
            if name.split('.')[0] in {'numpy', 'scipy', 'torch'}:
                raise ImportError('array libraries deliberately unavailable')
            return original_import(name, *args, **kwargs)

        builtins.__import__ = no_array_libraries
        import toydiff
        assert toydiff.DType.float32.floating
        assert not {'numpy', 'scipy', 'torch'}.intersection(sys.modules)
        """)
    subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )


@pytest.mark.parametrize("left", list(tdf.DType))
@pytest.mark.parametrize("right", list(tdf.DType))
def test_portable_dtype_promotion(left: tdf.DType, right: tdf.DType) -> None:
    """Every supported strong dtype pair agrees with the independent NumPy rule."""
    from toydiff.dtypes import promote

    expected = np.result_type(np.dtype(left.value), np.dtype(right.value))
    assert promote(left, right).value == expected.name


def test_missing_primitive_is_explicit(
    backend: Backend, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing required kernels raise rather than running on another adapter."""
    monkeypatch.delitem(backend.kernels, "matmul")
    x = tdf.Tensor([[1.0]], backend=backend, track_gradient=True)
    with pytest.raises(NotImplementedError, match="matmul"):
        x @ x
    assert x.gradient is None


def test_nonintegral_scalar_axis_is_rejected(backend: Backend) -> None:
    """Scalar axis compatibility cannot accidentally admit floating indices."""
    x = tdf.Tensor(2.0, backend=backend)
    with pytest.raises(ValueError, match="axis"):
        x.sum(axis=(0.0,))


def test_optimizer_rejects_foreign_gradient(backend: Backend) -> None:
    """A foreign gradient is rejected before creating persistent momentum."""
    from toydiff.nn.blocks import Module
    from toydiff.nn.optim import SGD

    model = Module()
    parameter = tdf.Tensor([1.0], backend=backend, track_gradient=True)
    model.register_parameter("weight", parameter)
    other = NumPyBackend() if backend.name == "torch" else TorchBackend()
    parameter.gradient = tdf.Tensor([1.0], backend=other)
    optimizer = SGD(model)
    with pytest.raises(ValueError, match="backend"):
        optimizer.step()
    assert parameter.tolist() == [1.0]
    assert optimizer._momentum == {}


def test_optimizer_rejects_resized_momentum(backend: Backend) -> None:
    """Resizing a legacy value cannot broadcast old momentum into a new shape."""
    from toydiff.exceptions import GradientShapeError
    from toydiff.nn.blocks import Module
    from toydiff.nn.optim import SGD

    model = Module()
    parameter = tdf.Tensor([1.0], backend=backend, track_gradient=True)
    model.register_parameter("weight", parameter)
    optimizer = SGD(model)
    parameter.gradient = tdf.Tensor([1.0], backend=backend)
    optimizer.step()
    parameter.value = [1.0, 2.0]
    parameter.gradient = tdf.Tensor([1.0, 1.0], backend=backend)
    with pytest.raises(GradientShapeError, match="Momentum"):
        optimizer.step()
    assert parameter.tolist() == [1.0, 2.0]
