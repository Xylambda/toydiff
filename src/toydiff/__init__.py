"""Tensor automatic differentiation library."""

from importlib.metadata import version

from . import exceptions, nn, random, utils
from .core import *  # noqa: F403
from .core import Tensor as Tensor

__version__ = version("toydiff")

__all__ = ["exceptions", "utils", "nn", "Tensor", "random"]
