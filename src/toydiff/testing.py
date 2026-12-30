"""Create matching inputs for toydiff and PyTorch tests."""

from __future__ import annotations

import numpy as np
import torch

import toydiff as tdf
from toydiff.gradcheck import gradcheck as gradcheck


def generate_input(
    shape: int | tuple[int, ...], n_tensors: int = 1
) -> list[tuple[tdf.Tensor, torch.Tensor]]:
    """Create independent toydiff and PyTorch tensor pairs for comparisons.

    Parameters
    ----------
    shape : int or tuple of int
        Shape of each generated tensor. Use () for a scalar.
    n_tensors : int, optional
        Number of pairs to return; must be nonnegative.

    Returns
    -------
    list of tuple
        Independent tensors with matching float32 values and tracking enabled.
    """

    if not isinstance(n_tensors, (int, np.integer)) or n_tensors < 0:
        raise ValueError("n_tensors must be a nonnegative integer")

    tensors: list[tuple[tdf.Tensor, torch.Tensor]] = []
    for _ in range(n_tensors):
        arr = np.asarray(np.random.random(shape), dtype=np.float32)
        tensor = tdf.Tensor(arr, track_gradient=True)
        torch_tensor = torch.tensor(arr, requires_grad=True)
        tensors.append((tensor, torch_tensor))

    return tensors
