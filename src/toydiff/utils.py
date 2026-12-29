"""
Useful utilities for the use of toydiff.
"""

from typing import TYPE_CHECKING, List, Tuple

import numpy as np
from numpy.typing import ArrayLike

if TYPE_CHECKING:
    from toydiff.core import Tensor

__all__ = ["topological_sort", "draw_graph", "gradient_collapse"]


def topological_sort(last: "Tensor") -> List["Tensor"]:
    """Topological sort of a graph.

    Assumes `last` is a Tensor with accesible parents to traverse through.

    Parameters
    ----------
    last : Tensor

    Returns
    -------
    t_sort : list of Tensor
        List containing the nodes sorted in topological order.
    """
    t_sort = []
    visited = set()

    def _topological_sort(node):
        """Visit each parent before its dependent node exactly once."""
        if node not in visited:
            visited.add(node)

            if node.parents is not None:
                for parent in node.parents:
                    _topological_sort(parent)

            t_sort.append(node)

    _topological_sort(last)
    return t_sort


def draw_graph(last_node: "Tensor"):
    """Report that graph drawing is not implemented."""
    raise NotImplementedError("Not implement func")


def gradient_collapse(
    data_a: ArrayLike,
    data_b: ArrayLike,
    gradient_a: ArrayLike,
    gradient_b: ArrayLike,
) -> Tuple[ArrayLike, ArrayLike]:
    """Collapse gradient helper function.

    When forward operation needed a broadcast of one of the arrays, the
    gradient of the broadcast array needs to be adjusted to match the original
    array shape.

    See References to know the author of this code.

    Parameters
    ----------
    data_a : numpy.ndarray
    data_b : numpy.ndarray
    gradient_a, gradient_b : numpy.ndarray
        Uncollapsed contributions for the first and second operands.

    Returns
    -------
    grad_a : numpy.ndarray
    grad_b : numpy.ndarray

    References
    ----------
    .. [1] StackOverflow - More Pythonic Way to Compute derivatives of
       broadcasting addition in numpy
       https://stackoverflow.com/questions/45428696/more-pythonic-way-to-
       compute-derivatives-of-broadcast-addition-in-numpy
    """
    return (
        _sum_to_shape(gradient_a, data_a.shape),
        _sum_to_shape(gradient_b, data_b.shape),
    )


def _sum_to_shape(gradient, shape):
    """Sum broadcast dimensions to restore an original operand shape.

    Parameters
    ----------
    gradient : numpy.ndarray
        Gradient with expanded broadcast dimensions.
    shape : tuple of int
        Original operand shape.

    Returns
    -------
    numpy.ndarray
        Gradient reduced to the original operand dimensions.
    """
    values = np.asarray(gradient)

    while values.ndim > len(shape):
        values = values.sum(axis=0)

    axes = tuple(
        axis
        for axis, size in enumerate(shape)
        if size == 1 and values.shape[axis] != 1
    )

    if axes:
        values = values.sum(axis=axes, keepdims=True)

    return values.reshape(shape)
