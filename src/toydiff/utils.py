"""Backend-independent graph traversal and legacy broadcast utilities."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from toydiff.core import Tensor


def topological_sort(last: Tensor) -> list[Tensor]:
    """Return parents before their users without Python recursion limits.

    Parameters
    ----------
    last : Tensor
        Final graph node.

    Returns
    -------
    list of Tensor
        Every reachable node once, with parents preceding their dependents.

    Notes
    -----
    The traversal uses an explicit stack instead of Python recursion, so
    long computation chains do not consume the interpreter call stack.
    Shared parents appear once in the output, even when multiple branches
    use them. The input must be an acyclic computation graph.

    Examples
    --------
    >>> from toydiff import Tensor
    >>> x = Tensor([2.0], track_gradient=True)
    >>> y = (x * x).sum()
    >>> order = topological_sort(y)
    >>> order[0] is x, order[-1] is y, len(order)
    (True, True, 3)
    """
    ordered: list[Tensor] = []
    visited: set[Tensor] = set()
    pending: list[tuple[Tensor, bool]] = [(last, False)]

    while pending:
        node, expanded = pending.pop()

        if expanded:
            ordered.append(node)
        elif node not in visited:
            visited.add(node)
            pending.append((node, True))
            pending.extend(
                (parent, False) for parent in reversed(node.parents or [])
            )

    return ordered


def draw_graph(last_node: Tensor) -> None:
    """Report that graph drawing is not implemented.

    Parameters
    ----------
    last_node : Tensor
        Final graph node that would be drawn.

    Raises
    ------
    NotImplementedError
        Always; this function is a placeholder for graph visualization.
    """
    raise NotImplementedError("Graph drawing is not implemented")


def gradient_collapse(
    data_a: Any, data_b: Any, gradient_a: Any, gradient_b: Any
) -> tuple[Any, Any]:
    """Return legacy NumPy gradients after summing broadcast repetitions.

    This is an explicit host-array interoperability helper. The engine uses
    the same shape rule directly on tensors, without exporting numerical data.

    Parameters
    ----------
    data_a : object
        First original host array; only its shape is inspected.
    data_b : object
        Second original host array; only its shape is inspected.
    gradient_a : object
        Host gradient to reduce to the first original array shape.
    gradient_b : object
        Host gradient to reduce to the second original array shape.

    Returns
    -------
    tuple of numpy.ndarray
        Two host gradients reduced to data_a.shape and data_b.shape
        respectively; these are explicit NumPy exports.
    """
    from toydiff.core import Tensor
    from toydiff.ops import _sum_to_shape

    return (
        _sum_to_shape(Tensor(gradient_a), data_a.shape).numpy(),
        _sum_to_shape(Tensor(gradient_b), data_b.shape).numpy(),
    )


__all__ = ["topological_sort", "draw_graph", "gradient_collapse"]
