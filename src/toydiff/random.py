"""Backend-owned float32 random constructors with explicit factory selection."""

from __future__ import annotations

from toydiff.backends import Backend
from toydiff.core import Tensor
from toydiff.dtypes import DType
from toydiff.ops import _factory

__all__ = ["rand", "randn"]


def rand(
    shape: int | tuple[int, ...],
    track_gradient: bool = False,
    *,
    backend: str | Backend | None = None,
) -> Tensor:
    r"""Create uniform samples in the interval :math:`[0,1)`.

    Parameters
    ----------
    shape : tuple of int
        Requested dimensions.
    track_gradient : bool, optional
        Whether the independent leaf should accumulate gradients.
    backend : str or Backend, optional
        Execution adapter; otherwise use the current factory default.

    Returns
    -------
    Tensor
        Independent float32 leaf on the resolved backend, with the
        requested dimensions and gradient-tracking setting.

    Examples
    --------
    >>> samples = rand((2, 3), backend="numpy")
    >>> samples.shape, samples.dtype.value, samples.is_leaf
    ((2, 3), 'float32', True)
    """
    return _factory("uniform", shape, DType.float32, track_gradient, backend)


def randn(
    shape: int | tuple[int, ...],
    track_gradient: bool = False,
    *,
    backend: str | Backend | None = None,
) -> Tensor:
    r"""Create samples from :math:`\mathcal{N}(0,1)` on the selected backend.

    Seeds belong to each backend's generator. Reproducibility within one
    implementation does not require identical streams across implementations.

    Parameters
    ----------
    shape : int or tuple[int, ...]
        Requested dimensions; an integer specifies a one-dimensional shape.
    track_gradient : bool, optional
        Whether the floating-point leaf should accumulate gradients.
    backend : str or Backend or None, optional
        Adapter or registered name; None uses the current factory default.

    Returns
    -------
    Tensor
        Independent float32 leaf on the resolved backend, with the
        requested dimensions and gradient-tracking setting.

    Examples
    --------
    >>> samples = randn((2,), track_gradient=True, backend="numpy")
    >>> samples.shape, samples.track_gradient
    ((2,), True)
    """
    return _factory("normal", shape, DType.float32, track_gradient, backend)
