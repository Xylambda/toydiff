"""Tensor automatic differentiation library."""

from importlib.metadata import version

from . import exceptions, nn, random, utils
from .backends import register_backend as register_backend
from .backends import use_backend as use_backend
from .core import *  # noqa: F403
from .core import Tensor as Tensor
from .dtypes import DType as DType

__version__ = version("toydiff")

__all__ = [
    "exceptions",
    "utils",
    "nn",
    "Tensor",
    "random",
    "DType",
    "use_backend",
    "register_backend",
]
