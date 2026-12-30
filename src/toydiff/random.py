"""Create float32 random tensors on the chosen backend."""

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
    shape : int or tuple of int
        Shape; an integer gives the length of a vector.
    track_gradient : bool, optional
        Whether to calculate gradients for this tensor.
    backend : str or Backend, optional
        Backend name or object; None uses the current choice.

    Returns
    -------
    Tensor
        Independent float32 leaf on the resolved backend, with the requested
        dimensions and gradient-tracking setting.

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
        Shape; an integer gives the length of a vector.
    track_gradient : bool, optional
        Whether to calculate gradients for this tensor.
    backend : str or Backend or None, optional
        Backend name or object; None uses the current choice.

    Returns
    -------
    Tensor
        Independent float32 leaf on the resolved backend, with the requested
        dimensions and gradient-tracking setting.

    Examples
    --------
    >>> samples = randn((2,), track_gradient=True, backend="numpy")
    >>> samples.shape, samples.track_gradient
    ((2,), True)
    """
    return _factory("normal", shape, DType.float32, track_gradient, backend)
