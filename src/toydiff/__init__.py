"""Tensor automatic differentiation library."""

from importlib.metadata import version

from . import exceptions, nn, ops, random, utils
from .backends import register_backend as register_backend
from .backends import use_backend as use_backend
from .core import Tensor as Tensor
from .dtypes import DType as DType
from .grad_mode import is_grad_enabled as is_grad_enabled
from .grad_mode import no_grad as no_grad
from .gradcheck import gradcheck as gradcheck
from .ops import *  # noqa: F403

__version__ = version("toydiff")

__all__ = [
    "exceptions",
    "utils",
    "nn",
    "Tensor",
    *ops.__all__,
    "no_grad",
    "gradcheck",
    "is_grad_enabled",
    "random",
    "DType",
    "use_backend",
    "register_backend",
]
