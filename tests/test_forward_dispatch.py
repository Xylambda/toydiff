"""Preserve public behavior while internal forward paths reuse backend arrays."""

import operator

import numpy as np
import pytest
import torch

import toydiff as tdf
from toydiff.backends.numpy import NumPyBackend
from toydiff.backends.torch import TorchBackend
from toydiff.exceptions import InplaceModificationError
from toydiff.nn import functional
from toydiff.ops import apply


@pytest.fixture(params=[NumPyBackend, TorchBackend])
def adapter(request):
    """Use fresh storage adapters without changing the factory default."""
    return request.param()


@pytest.mark.parametrize("function", [tdf.sum, tdf.exp, tdf.sin, tdf.sigmoid])
@pytest.mark.parametrize("shape", [(), (0,), (2, 3)])
@pytest.mark.parametrize(
    "dtype", [np.float16, np.float32, np.float64, np.int32]
)
def test_tensor_and_raw_input_paths_agree(adapter, function, shape, dtype):
    """The common tensor path matches array inputs for dtype, shape, and values."""
    values = np.ones(shape, dtype=dtype)
    fast = function(tdf.Tensor(values, backend=adapter))
    with tdf.use_backend(adapter):
        general = function(values)
    assert fast.shape == general.shape
    assert fast.dtype == general.dtype
    np.testing.assert_array_equal(fast.numpy(), general.numpy())


@pytest.mark.parametrize(
    "function",
    [
        tdf.sum,
        tdf.mean,
        tdf.exp,
        functional.sigmoid,
        functional.softmax,
        functional.log_softmax,
        lambda x: x.max(),
        lambda x: x.min(),
        lambda x: x.std(),
        lambda x: operator.add(x, x),
        lambda x: x > 0,
    ],
)
def test_scalar_results_remain_writable_arrays(adapter, function):
    """Backend scalar normalization preserves assignment and NumPy exports."""
    source = tdf.Tensor(np.array(1.0, dtype=np.float32), backend=adapter)
    result = function(source)
    assert result.shape == ()
    assert isinstance(result.numpy(), np.ndarray)
    replacement = (
        np.array(True)
        if result.dtype == tdf.DType.bool
        else np.array(2.0, dtype=result.dtype.value)
    )
    result.assign(replacement)
    np.testing.assert_array_equal(result.numpy(), replacement)
    assert source.tolist() == 1.0


def test_indexed_scalar_result_does_not_alias_its_input(adapter):
    """Scalar indexing still creates independently writable tensor storage."""
    source = tdf.Tensor([1.0, 2.0], backend=adapter)
    result = source[0]
    result.assign(9.0)
    assert result.tolist() == 9.0
    assert source.tolist() == [1.0, 2.0]


def test_public_construction_still_copies_native_input(adapter):
    """The trusted internal constructor does not weaken public copy behavior."""
    values = adapter.array([1.0, 2.0], tdf.DType.float32)
    tensor = tdf.Tensor(values, backend=adapter)
    adapter.assign(values, adapter.array([8.0, 9.0], tdf.DType.float32))
    assert tensor.tolist() == [1.0, 2.0]


def test_empty_axis_sum_does_not_alias_its_input(adapter):
    """Selecting no reduction dimensions returns separate writable values."""
    source = tdf.Tensor([1.0, 2.0], backend=adapter)
    result = source.sum(axis=())
    result.assign([8.0, 9.0])
    assert result.tolist() == [8.0, 9.0]
    assert source.tolist() == [1.0, 2.0]


@pytest.mark.parametrize(
    "dtype", [np.int32, np.float16, np.float32, np.float64]
)
def test_unary_promotion_and_gradients_are_preserved(adapter, dtype):
    """Integer conversion and floating-point gradient precision remain intact."""
    values = np.array([1.0, 2.0, 4.0], dtype=dtype)
    floating = np.issubdtype(dtype, np.floating)
    x = tdf.Tensor(values, backend=adapter, track_gradient=floating)
    actual = x.log()
    reference_dtype = (
        getattr(torch, np.dtype(dtype).name) if floating else torch.float64
    )
    reference = torch.tensor(
        values, dtype=reference_dtype, requires_grad=floating
    )
    expected = reference.log()
    np.testing.assert_allclose(
        actual.numpy(), expected.detach().numpy(), rtol=2e-3
    )
    assert actual.dtype.value == str(reference_dtype).split(".")[-1]
    if floating:
        actual.sum().backward()
        expected.sum().backward()
        assert x.gradient.dtype == x.dtype
        np.testing.assert_allclose(
            x.gradient.numpy(), reference.grad.numpy(), rtol=2e-3
        )


@pytest.mark.parametrize("axis", [3, (0, 0), 0.5])
def test_unary_path_still_rejects_invalid_axes(adapter, axis):
    """Skipping operand lists must not skip reduction-axis validation."""
    x = tdf.Tensor([[1.0, 2.0]], backend=adapter)
    with pytest.raises((TypeError, ValueError)):
        x.sum(axis=axis)


def test_unary_path_still_rejects_unknown_options(adapter):
    """Operation options are checked before the optimized path runs."""
    with pytest.raises(TypeError, match="option"):
        apply("exp", tdf.Tensor([1.0], backend=adapter), axis=0)


def test_unary_path_preserves_mutation_detection(adapter):
    """Reusing an input array still detects edits before backward."""
    x = tdf.Tensor([1.0, 2.0], backend=adapter, track_gradient=True)
    result = x.exp().sum()
    x.assign([2.0, 3.0])
    with pytest.raises(InplaceModificationError):
        result.backward()
    assert x.gradient is None
