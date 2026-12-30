"""Fill model weights before training."""

from __future__ import annotations

from math import prod, sqrt

from toydiff.core import Tensor
from toydiff.ops import _factory

__all__ = ["kaiming_uniform"]


def kaiming_uniform(tensor: Tensor, gain: float = 1) -> None:
    r"""Fill weights with uniformly sampled values.

    Parameters
    ----------
    tensor : Tensor
        Matrix or convolution weights; the vector extension uses fan-in one.
    gain : float, optional
        Nonnegative scale; sqrt(2) is appropriate for ReLU layers.

    Returns
    -------
    None
        Fills the supplied tensor in place while preserving its object
        identity, storage, and dtype.

    Raises
    ------
    ValueError
        If gain is negative or NaN, or tensor has no dimensions.
    TypeError
        If the tensor dtype is not floating-point.

    Notes
    -----
    .. math::

        W\sim\mathcal U(-b,b),\quad
        b=\frac{\sqrt3\,\mathrm{gain}}{\sqrt{\mathrm{fan}_{in}}},\quad
        \operatorname{Var}(W)=\frac{\mathrm{gain}^2}{\mathrm{fan}_{in}}.

    fan-in is the number of inputs to one output, including spatial positions
    for convolution weights. gain=sqrt(2) is useful before ReLU, which removes
    negative values. A vector uses fan-in one. Empty tensors are unchanged;
    scalars are rejected.

    Examples
    --------
    >>> weights = Tensor([[0.0, 0.0]], track_gradient=True)
    >>> kaiming_uniform(weights, gain=0)
    >>> weights.tolist() == [[0.0, 0.0]]
    True
    """
    if not gain >= 0 or tensor.ndim == 0:
        raise ValueError(
            "Gain must be nonnegative and weights must have dimensions"
        )

    if not tensor.dtype.floating:
        raise TypeError("Initialization requires a floating-point tensor")

    fan: int = prod(tensor.shape[1:]) if tensor.ndim > 1 else 1

    if fan == 0 or tensor.size == 0:
        return

    bound: float = sqrt(3) * gain / sqrt(fan)
    samples: Tensor = _factory(
        "uniform",
        tensor.shape,
        tensor.dtype,
        False,
        tensor.backend,
        low=-bound,
        high=bound,
    )
    tensor.assign(samples)
