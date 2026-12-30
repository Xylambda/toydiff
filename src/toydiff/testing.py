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
    shape : tuple of int
        Shape of each generated tensor.
    n_tensors : int, optional
        Number of pairs to return; must be nonnegative.

    Returns
    -------
    list of tuple
        Independent tensors with matching float32 values and tracking enabled.
    """

    if not isinstance(n_tensors, (int, np.integer)) or n_tensors < 0:
        raise ValueError("n_tensors must be a nonnegative integer")

    def create(
        shape: int | tuple[int, ...],
    ) -> tuple[tdf.Tensor, torch.Tensor]:
        """Construct one pair without sharing mutable storage.

        Parameters
        ----------
        shape : int or tuple[int, ...]
            Shape; an integer gives the length of a vector.

        Returns
        -------
        tuple of Tensor and torch.Tensor
            Independent float32 comparison tensors with identical initial
            values and gradient tracking enabled; neither shares writable
            storage with the other.
        """
        arr: np.ndarray = np.random.rand(*shape)
        tensor: tdf.Tensor = tdf.Tensor(
            arr, dtype=np.float32, track_gradient=True
        )
        torch_tensor: torch.Tensor = torch.Tensor(arr)
        torch_tensor.requires_grad = True
        return tensor, torch_tensor

    tensors: list[tuple[tdf.Tensor, torch.Tensor]] = []

    for _ in range(n_tensors):
        tensors.append(create(shape))

    return tensors
