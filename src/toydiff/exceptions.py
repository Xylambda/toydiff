"""
Specific exceptions known to the use of ToyDiff.
"""

from __future__ import annotations


class ToyDiffError(Exception):
    """Base class for for exception in this module"""


class NullBackwardFunctionError(ToyDiffError):
    """Exception raised when a call to a non-existing backward function is
    made

    Parameters
    ----------
    message : str
        Human-readable description of the error.
    """

    def __init__(self, message: str) -> None:
        """Store the error message.

        Parameters
        ----------
        message : str
            Human-readable description of the error.
        """
        self.message = message


class GradientShapeError(ToyDiffError):
    """Exception raised when a gradient tensor shape does not match the shape
    of the tensor it is associated with.

    Parameters
    ----------
    message : str
        Human-readable description of the error.
    """

    def __init__(self, message: str) -> None:
        """Store the error message.

        Parameters
        ----------
        message : str
            Human-readable description of the error.
        """
        self.message = message


class InplaceModificationError(ToyDiffError):
    """Exception raised when user is trying to modify a tensor whose
    `backward_fn` has already been called.

    Parameters
    ----------
    message : str
        Human-readable description of the error.
    """

    def __init__(self, message: str) -> None:
        """Store the error message.

        Parameters
        ----------
        message : str
            Human-readable description of the error.
        """
        self.message = message


class ZeroGradientError(ToyDiffError):
    """Exception reaised when is not possible to zero the gradient of a Tensor.

    Parameters
    ----------
    message : str
        Human-readable description of the error.
    """

    def __init__(self, message: str) -> None:
        """Store the error message.

        Parameters
        ----------
        message : str
            Human-readable description of the error.
        """
        self.message = message
