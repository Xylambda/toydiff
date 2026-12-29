"""Initializers that preserve a tensor's shape, dtype, and storage."""

import numpy as np

from toydiff.core import Tensor

__all__ = ["kaiming_uniform"]


def kaiming_uniform(tensor: Tensor, gain: float = 1) -> None:
    """Fill a tensor with Kaiming uniform values using its full input fan.

    Parameters
    ----------
    tensor : Tensor
        Floating-point weights to initialize in place. Matrix and convolution
        layouts use the second dimension and all spatial dimensions as fan-in.
        The one-dimensional extension uses a fan-in of one.
    gain : float, optional
        Nonnegative gain; use sqrt(2) for ReLU layers.

    Raises
    ------
    ValueError
        If the gain is negative or the tensor is scalar.
    TypeError
        If the tensor does not contain floating-point values.

    Notes
    -----
    Samples come from Uniform(-b, b), where
    b = sqrt(3) * gain / sqrt(fan_in).
    A uniform distribution on this interval has variance b**2 / 3,
    so the weight variance is gain**2 / fan_in. For ReLU, gain=sqrt(2)
    gives variance 2 / fan_in to compensate for discarding negative
    activations under the usual independent, centered-input assumptions.
    For shape (out, in, spatial...), fan_in is in * product(spatial).
    The one-dimensional extension uses fan_in=1. Filling the existing
    storage preserves the tensor dtype and gradient-tracking setting.
    """

    if not gain >= 0 or tensor.ndim == 0:
        raise ValueError(
            "Gain must be nonnegative and weights must have dimensions"
        )

    if not np.issubdtype(tensor.dtype, np.floating):
        raise TypeError("Initialization requires a floating-point tensor")

    fan = int(np.prod(tensor.shape[1:])) if tensor.ndim > 1 else 1

    if fan == 0 or tensor.size == 0:
        return

    bound = np.sqrt(3) * gain / np.sqrt(fan)
    tensor.value[...] = np.random.uniform(-bound, bound, tensor.shape)
