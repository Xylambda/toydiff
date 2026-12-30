"""Choose whether operations remember how to calculate gradients."""

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator

_ENABLED: ContextVar[bool] = ContextVar("toydiff_grad_enabled", default=True)


def is_grad_enabled() -> bool:
    """Return whether operations currently record gradient history.

    Returns
    -------
    bool
        False inside no_grad, otherwise the enclosing setting.
    """
    return _ENABLED.get()


@contextmanager
def no_grad() -> Iterator[None]:
    """Run calculations without saving gradient history.

    Yields
    ------
    None
        Control to the body with recording disabled.

    Notes
    -----
    Existing tensors keep their tracking flags. An explicit track_gradient
    argument on a new tensor is still respected. The old setting returns on
    exit, even after an error. Nested contexts and separate tasks are safe.

    Examples
    --------
    >>> from toydiff import Tensor
    >>> x = Tensor([2.0], track_gradient=True)
    >>> with no_grad():
    ...     result = x * x
    >>> result.track_gradient, x.track_gradient
    (False, True)
    """
    token = _ENABLED.set(False)
    try:
        yield
    finally:
        _ENABLED.reset(token)
