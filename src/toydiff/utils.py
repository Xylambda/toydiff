"""Walk calculation history in dependency order."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from toydiff.core import Tensor


def topological_sort(last: Tensor) -> list[Tensor]:
    """Visit inputs before the results that depend on them.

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
    Use a stack rather than recursive calls, so long chains work. Include each
    shared input once. The calculation must have no cycles.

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
