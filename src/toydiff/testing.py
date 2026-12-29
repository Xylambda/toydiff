"""
Useful functions for testing
"""

import numpy as np
import torch

import toydiff as tdf


def generate_input(shape, n_tensors=1):
    """Create independent Toydiff and PyTorch tensor pairs for comparisons.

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

    def create(shape):
        """Construct one pair without sharing mutable storage."""
        arr = np.random.rand(*shape)
        tensor = tdf.Tensor(arr, dtype=np.float32, track_gradient=True)
        torch_tensor = torch.Tensor(arr)
        torch_tensor.requires_grad = True
        return tensor, torch_tensor

    tensors = []

    for _ in range(n_tensors):
        tensors.append(create(shape))

    return tensors
