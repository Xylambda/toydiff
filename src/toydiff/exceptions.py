"""Errors raised by tensor and gradient operations."""


class ToyDiffError(Exception):
    """Base class for Toydiff errors."""


class NullBackwardFunctionError(ToyDiffError):
    """Raised when a tensor has no gradient rule."""


class GradientShapeError(ToyDiffError):
    """Raised when a gradient has the wrong shape."""


class InplaceModificationError(ToyDiffError):
    """Raised when an edit makes a saved calculation invalid."""


class ZeroGradientError(ToyDiffError):
    """Raised when clearing gradients on a tensor that does not track them."""
