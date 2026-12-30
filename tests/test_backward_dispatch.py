"""Check strict contracts and array-only derivatives without changing API tests."""

from copy import deepcopy

import numpy as np
import pytest
import torch

import toydiff as tdf
from toydiff.backends import REQUIRED_PRIMITIVES, get_backend, register_backend
from toydiff.backends.numpy import NumPyBackend
from toydiff.backends.torch import TorchBackend
from toydiff.backward import execute_backward
from toydiff.dtypes import DType
from toydiff.nn import functional


@pytest.fixture(params=[NumPyBackend, TorchBackend])
def adapter(request):
    """Use a fresh adapter so removed kernels cannot affect another test."""
    return request.param()


@pytest.mark.parametrize("operation", sorted(REQUIRED_PRIMITIVES))
@pytest.mark.parametrize("replacement", [None, "absent"])
def test_every_primitive_is_required(adapter, operation, replacement):
    """Even one missing or noncallable primitive prevents backend selection."""
    if replacement == "absent":
        del adapter.kernels[operation]
    else:
        adapter.kernels[operation] = replacement
    with pytest.raises(TypeError, match=operation):
        get_backend(adapter)


def test_registration_reports_all_missing_entries_without_registering(adapter):
    """Registration rejects the whole adapter and reports multiple problems."""
    del adapter.kernels["matmul"]
    adapter.kernels["sum"] = None
    adapter.copy = None
    name = f"incomplete-{adapter.name}"
    with pytest.raises(TypeError) as error:
        register_backend(name, adapter)
    assert all(name in str(error.value) for name in ("matmul", "sum", "copy"))
    with pytest.raises(ValueError, match="Unknown backend"):
        get_backend(name)
    with pytest.raises(TypeError, match="matmul"):
        with tdf.use_backend(adapter):
            pass


def test_registered_backend_cannot_bypass_later_validation(
    adapter, monkeypatch
):
    """Selecting a registered name also checks its current primitive mapping."""
    import toydiff.backends as backends

    name = f"changed-{adapter.name}"
    monkeypatch.setitem(backends._BACKENDS, name, adapter)
    del adapter.kernels["sum"]
    with pytest.raises(TypeError, match="sum"):
        get_backend(name)


def test_builtin_loading_checks_the_contract(monkeypatch):
    """Lazy built-in loading cannot bypass validation."""
    import toydiff.backends as backends

    adapter = NumPyBackend()
    del adapter.kernels["scatter_add"]
    monkeypatch.delitem(backends._BACKENDS, "numpy", raising=False)
    monkeypatch.setattr(
        "toydiff.backends.numpy.create_backend", lambda: adapter
    )
    with pytest.raises(TypeError, match="scatter_add"):
        get_backend("numpy")
    assert "numpy" not in backends._BACKENDS


@pytest.mark.parametrize("operation", ["tanh", "sigmoid"])
@pytest.mark.parametrize("dtype", ["float16", "float32", "float64"])
def test_native_and_shared_derivatives_match_pytorch(
    adapter, operation, dtype
):
    """Both routes preserve values, gradients, and saved data."""
    values = np.array([-0.7, 0, 0.3, 5], dtype=dtype)
    weights = np.array([0.3, -0.9, 0.8, 1.2], dtype=dtype)
    actual = []
    snapshots = []
    for native in (True, False):
        kernels = adapter.backward_kernels.copy()
        if not native:
            adapter.backward_kernels.clear()
        x = tdf.Tensor(values, backend=adapter, track_gradient=True)
        y = getattr(functional, operation)(x)
        before_x, before_y = x.numpy(), y.numpy()
        y.backward(weights)
        actual.append(x.gradient.numpy())
        snapshots.append((before_x, before_y, x.numpy(), y.numpy()))
        adapter.backward_kernels.update(kernels)
    reference = torch.tensor(values, requires_grad=True)
    getattr(torch, operation)(reference).backward(torch.tensor(weights))
    tolerance = 3e-3 if dtype == "float16" else 2e-6
    for result in actual:
        np.testing.assert_allclose(
            result, reference.grad.numpy(), rtol=tolerance, atol=tolerance
        )
    for before_x, before_y, after_x, after_y in snapshots:
        np.testing.assert_array_equal(before_x, after_x)
        np.testing.assert_array_equal(before_y, after_y)


def test_native_backward_failure_is_not_retried(adapter):
    """A failing available derivative must not silently use the shared rule."""

    def fail(*args):
        """Raise a recognizable backend error."""
        raise RuntimeError("native derivative failed")

    adapter.backward_kernels["tanh"] = fail
    x = tdf.Tensor([0.2], backend=adapter, track_gradient=True)
    with pytest.raises(RuntimeError, match="native derivative failed"):
        functional.tanh(x).backward()
    assert x.gradient is None


@pytest.mark.parametrize(
    "operation", ["tanh", "sigmoid", "mean", "softmax", "log_softmax"]
)
def test_shared_backward_does_not_construct_tensors(
    adapter, monkeypatch, operation
):
    """Derivative formulas use arrays even when backend shortcuts are absent."""
    adapter.backward_kernels.clear()
    x = tdf.Tensor([[0.2, -0.3], [0.8, 0.4]], backend=adapter)
    function = getattr(functional, operation, None)
    y = (
        x.mean(axis=1)
        if operation == "mean"
        else function(x, axis=1) if "softmax" in operation else function(x)
    )
    gradient = adapter.array(np.ones(y.shape), DType.float64)
    options = {"_op": operation, "axis": (1,)}
    before = x.numpy(), y.numpy(), adapter.to_numpy(adapter.copy(gradient))

    def fail(*args, **kwargs):
        """Reject attempts to create a tensor within a derivative."""
        raise AssertionError("derivative constructed a Tensor")

    monkeypatch.setattr(tdf.Tensor, "__init__", fail)
    monkeypatch.setattr(tdf.Tensor, "_from_data", fail)
    result = execute_backward(
        adapter, operation, 0, (x._data,), y._data, gradient, deepcopy(options)
    )
    assert adapter.shape(result) == x.shape
    np.testing.assert_array_equal(adapter.to_numpy(x._data), before[0])
    np.testing.assert_array_equal(adapter.to_numpy(y._data), before[1])
    np.testing.assert_array_equal(adapter.to_numpy(gradient), before[2])
    assert options == {"_op": operation, "axis": (1,)}


def test_optional_backward_mapping_is_not_required(adapter):
    """A complete primitive-only backend can train without native derivatives."""
    del adapter.backward_kernels
    get_backend(adapter)
    x = tdf.Tensor([2.0, 3.0], backend=adapter, track_gradient=True)
    (x * x).mean().backward()
    np.testing.assert_allclose(x.numpy(), [2.0, 3.0])
    np.testing.assert_allclose(x.gradient.numpy(), [2.0, 3.0])


# each case names its logical derivative even when the public API composes it
_NATIVE_CASES = [
    ("add", lambda x, y: x + y, lambda x, y: x + y, 2),
    ("subtract", lambda x, y: x - y, lambda x, y: x - y, 2),
    ("multiply", lambda x, y: x * y, lambda x, y: x * y, 2),
    ("divide", lambda x, y: x / y, lambda x, y: x / y, 2),
    ("power", lambda x, y: x**y, lambda x, y: x**y, 2),
    ("negative", lambda x: -x, lambda x: -x, 1),
    ("exp", tdf.exp, torch.exp, 1),
    ("log", tdf.log, torch.log, 1),
    ("sin", tdf.sin, torch.sin, 1),
    ("cos", tdf.cos, torch.cos, 1),
    ("tan", tdf.tan, torch.tan, 1),
    ("tanh", functional.tanh, torch.tanh, 1),
    ("sigmoid", functional.sigmoid, torch.sigmoid, 1),
    ("absolute", tdf.abs, torch.abs, 1),
    ("sign", tdf.sign, torch.sign, 1),
    ("maximum", tdf.maximum, torch.maximum, 2),
    ("minimum", tdf.minimum, torch.minimum, 2),
    ("sum", lambda x: x.sum(axis=1), lambda x: x.sum(dim=1), 1),
    ("mean", lambda x: x.mean(axis=1), lambda x: x.mean(dim=1), 1),
    ("max", lambda x: x.max(axis=1), lambda x: x.amax(dim=1), 1),
    ("min", lambda x: x.min(axis=1), lambda x: x.amin(dim=1), 1),
    (
        "std",
        lambda x: x.std(axis=1, ddof=1),
        lambda x: x.std(dim=1, correction=1),
        1,
    ),
    ("copy", lambda x: x.copy(), lambda x: x.clone(), 1),
    ("reshape", lambda x: x.reshape((3, 2)), lambda x: x.reshape(3, 2), 1),
    (
        "transpose",
        lambda x: tdf.transpose(x, (1, 0)),
        lambda x: x.permute(1, 0),
        1,
    ),
    ("slice", lambda x: x[[0, 0, 1]], lambda x: x[[0, 0, 1]], 1),
    (
        "where",
        lambda x, y: tdf.where(x > 0.5, x, y),
        lambda x, y: torch.where(x > 0.5, x, y),
        2,
    ),
    (
        "concatenate",
        lambda x, y: tdf.concatenate((x, y), axis=1),
        lambda x, y: torch.cat((x, y), dim=1),
        2,
    ),
    (
        "softmax",
        lambda x: functional.softmax(x, axis=1),
        lambda x: x.softmax(dim=1),
        1,
    ),
    (
        "log_softmax",
        lambda x: functional.log_softmax(x, axis=1),
        lambda x: x.log_softmax(dim=1),
        1,
    ),
]


def _compare_backward_routes(adapter, function, reference_function, values):
    """Check both routes against PyTorch, including saved values and weights."""
    reference_inputs = [
        torch.tensor(value, requires_grad=True) for value in values
    ]
    reference = reference_function(*reference_inputs)
    weights = (
        np.linspace(0.2, 1.1, reference.numel())
        .reshape(tuple(reference.shape))
        .astype(values[0].dtype)
    )
    reference.backward(torch.tensor(weights))
    saved = adapter.backward_kernels.copy()
    tolerance = (
        3e-3
        if values[0].dtype == np.float16
        else 1e-5 if values[0].dtype == np.float32 else 1e-12
    )
    results = []
    for native in (True, False):
        adapter.backward_kernels = saved.copy() if native else {}
        inputs = [
            tdf.Tensor(value, backend=adapter, track_gradient=True)
            for value in values
        ]
        actual = function(*inputs)
        before_output = actual.numpy()
        before_inputs = [x.numpy() for x in inputs]
        upstream = tdf.Tensor(weights, backend=adapter)
        actual.backward(upstream)
        np.testing.assert_array_equal(upstream.numpy(), weights)
        np.testing.assert_array_equal(actual.numpy(), before_output)
        np.testing.assert_allclose(
            actual.numpy(),
            reference.detach().numpy(),
            rtol=tolerance,
            atol=tolerance,
            equal_nan=True,
        )
        gradients = []
        for x, before, expected in zip(
            inputs, before_inputs, reference_inputs
        ):
            np.testing.assert_array_equal(x.numpy(), before)
            np.testing.assert_allclose(
                x.gradient.numpy(),
                expected.grad.numpy(),
                rtol=tolerance,
                atol=tolerance,
                equal_nan=True,
            )
            gradients.append(x.gradient.numpy())
        results.append(gradients)
    adapter.backward_kernels = saved
    for native, shared in zip(*results):
        np.testing.assert_allclose(
            native, shared, rtol=tolerance, atol=tolerance, equal_nan=True
        )


@pytest.mark.parametrize(
    "operation,function,reference,arity",
    _NATIVE_CASES,
    ids=[case[0] for case in _NATIVE_CASES],
)
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_all_native_rules_match_shared_and_pytorch(
    adapter, operation, function, reference, arity, dtype
):
    """Every standard route preserves outputs, gradients, and saved arrays."""
    left = np.array([[0.2, 0.5, 0.8], [0.7, 0.4, 0.9]], dtype=dtype)
    right = np.array([[0.8, 0.5, 0.3], [0.2, 0.6, 0.9]], dtype=dtype)
    assert operation in adapter.backward_kernels
    _compare_backward_routes(
        adapter, function, reference, [left, right][:arity]
    )


def test_native_mapping_covers_every_logical_derivative(adapter):
    """Built-in adapters supply a direct route for every differentiable node."""
    from toydiff.backward import BACKWARD_RULES

    assert set(adapter.backward_kernels) == set(BACKWARD_RULES)


@pytest.mark.parametrize(
    "left_shape,right_shape",
    [
        ((3,), (3,)),
        ((3,), (2, 3, 4)),
        ((2, 4, 3), (3,)),
        ((2, 1, 4, 3), (1, 3, 3, 2)),
        ((2, 0), (0, 3)),
    ],
)
def test_native_matmul_vectors_batches_and_empty_dimensions(
    adapter, left_shape, right_shape
):
    """Matrix shortcuts preserve vector axes and repeated batch contributions."""
    values = [
        np.linspace(0.2, 0.8, np.prod(shape)).reshape(shape)
        for shape in (left_shape, right_shape)
    ]
    _compare_backward_routes(
        adapter, lambda x, y: x @ y, lambda x, y: x @ y, values
    )


@pytest.mark.parametrize("operation", ["softmax", "log_softmax"])
@pytest.mark.parametrize(
    "shape,axes",
    [((2, 3, 4), (0, 2)), ((2, 3), ()), ((), ()), ((2, 0, 3), (1,))],
)
def test_native_normalization_multiple_empty_and_scalar_axes(
    adapter, operation, shape, axes
):
    """The native route covers axis selections without a one-axis kernel."""
    values = np.linspace(0.2, 0.8, np.prod(shape, dtype=int)).reshape(shape)

    def reference(x):
        """Normalize the same groups with PyTorch array operations."""
        if not axes:
            return x * 0 if operation == "log_softmax" else x * 0 + 1
        shifted = (
            x - x.amax(dim=axes, keepdim=True)
            if all(shape[a] for a in axes)
            else x
        )
        total = shifted.exp().sum(dim=axes, keepdim=True)
        return (
            shifted - total.log()
            if operation == "log_softmax"
            else shifted.exp() / total
        )

    _compare_backward_routes(
        adapter,
        lambda x: getattr(functional, operation)(x, axis=axes),
        reference,
        [values],
    )


@pytest.mark.parametrize("operation", ["maximum", "minimum", "power"])
def test_native_edge_values_ties_nan_and_zero_powers(adapter, operation):
    """Native expressions preserve the established real derivative rules."""
    left = np.array([-2.0, 0.0, 0.0, 1.0, 1.0, np.nan, 0.0, 1.0])
    right = np.array([3.0, 0.0, -1.0, 1.0, 2.0, 2.0, np.nan, np.nan])
    with np.errstate(all="ignore"):
        _compare_backward_routes(
            adapter,
            getattr(tdf, operation),
            getattr(torch, "pow" if operation == "power" else operation),
            [left, right],
        )


@pytest.mark.parametrize("operation", ["sum", "mean", "max", "min", "std"])
@pytest.mark.parametrize("axes", [(), (0,), (0, 1)])
def test_native_reductions_ties_and_no_reduction_axes(
    adapter, operation, axes
):
    """Reduction shortcuts preserve ties, kept dimensions, and empty axes."""
    values = np.array([[1.0, 1.0, 2.0], [1.0, 2.0, 2.0]])

    def function(x):
        """Use the public reduction with retained axes."""
        return getattr(x, operation)(axis=axes, keepdims=True)

    def reference(x):
        """Keep PyTorch's empty-axis meaning aligned with toydiff."""
        if not axes:
            return x * 0 if operation == "std" else x.clone()
        name = {"max": "amax", "min": "amin"}.get(operation, operation)
        options = {"correction": 0} if operation == "std" else {}
        return getattr(x, name)(dim=axes, keepdim=True, **options)

    _compare_backward_routes(adapter, function, reference, [values])


def test_native_broadcast_and_repeated_input_accumulation(adapter):
    """A repeated broadcast input receives both gradient paths."""
    from toydiff.ops import apply

    values = [np.array([[0.2, 0.4, 0.8]])]
    _compare_backward_routes(
        adapter,
        lambda x: apply("broadcast_to", x, shape=(2, 3)) + x,
        lambda x: x.expand(2, 3) + x,
        values,
    )


def test_native_mixed_precision_and_repeated_operands(adapter):
    """Promoted arithmetic still stores each input's own gradient dtype."""
    values = [
        np.array([[0.2], [0.4]], dtype=np.float32),
        np.array([[0.5, 0.8, 1.2]], dtype=np.float64),
    ]
    _compare_backward_routes(
        adapter, lambda x, y: x * y + x / y, lambda x, y: x * y + x / y, values
    )


def test_native_and_shared_log_avoid_reciprocal_overflow(adapter):
    """Dividing two tiny float32 values should not overflow an intermediate."""
    values = np.array([1e-40, 1e-30], dtype=np.float32)
    reference = torch.tensor(values, requires_grad=True)
    reference.log().backward(torch.tensor(values))
    saved = adapter.backward_kernels.copy()
    for native in (True, False):
        adapter.backward_kernels = saved.copy() if native else {}
        x = tdf.Tensor(values, backend=adapter, track_gradient=True)
        x.log().backward(tdf.Tensor(values, backend=adapter))
        np.testing.assert_array_equal(
            x.gradient.numpy(), reference.grad.numpy()
        )
    adapter.backward_kernels = saved
