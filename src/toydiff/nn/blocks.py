"""Composable neural network modules and linear layers."""

from collections import OrderedDict

import numpy as np

from toydiff.core import Tensor, fma, matmul
from toydiff.random import randn

__all__ = ["Module", "Linear"]


class Module:
    """Base class for layers with registered parameters and child modules."""

    def __init__(self):
        """Initialize an ordered parameter registry and training flag."""
        self._parameters = OrderedDict()
        self._training = True

    def __call__(self, *args, **kwargs):
        """Compute the module's forward result."""
        return self.forward(*args, **kwargs)

    def register_parameter(self, key, value):
        """Register a tensor or an explicitly absent optional parameter.

        Parameters
        ----------
        key : str
            Nonempty local parameter name without dots.
        value : Tensor or None
            Trainable tensor or an absent optional parameter.
        """

        if "_parameters" not in self.__dict__:
            raise AttributeError(
                "Call Module.__init__ before registering parameters"
            )

        if not isinstance(key, str) or not key or "." in key:
            raise ValueError(
                "Parameter names must be nonempty strings without dots"
            )

        if value is not None and not isinstance(value, Tensor):
            raise TypeError("A parameter must be a Tensor or None")

        self._parameters[key] = value

    def forward(self, *args, **kwargs):
        """Compute a result in subclasses that implement a forward pass."""
        raise NotImplementedError("Subclasses must implement forward")

    def parameters(self):
        """Yield each parameter once in stable registration order."""

        for _, parameter in self.named_parameters():
            yield parameter

    def _walk_parameters(self, prefix, seen_parameters, seen_modules):
        """Traverse actual child modules without rewriting their registries."""

        if id(self) in seen_modules:
            return

        seen_modules.add(id(self))

        for name, parameter in self._parameters.items():
            if parameter is not None and id(parameter) not in seen_parameters:
                seen_parameters.add(id(parameter))
                yield prefix + name, parameter

        for name, child in self.__dict__.items():
            if isinstance(child, Module):
                yield from child._walk_parameters(
                    prefix + name + ".", seen_parameters, seen_modules
                )

    def named_parameters(self):
        """Yield unique hierarchical names and their associated tensors.

        Yields
        ------
        tuple of str and Tensor
            Dotted child-module path and parameter tensor.
        """
        yield from self._walk_parameters("", set(), set())

    def zero_grad(self, criterion="none"):
        """Clear the gradients of all parameters using the requested mode."""

        for parameter in self.parameters():
            parameter.zero_grad(criterion)

    def state_dict(self):
        """Return an independent snapshot of named parameter values.

        Returns
        -------
        collections.OrderedDict
            Untracked tensor copies indexed by hierarchical parameter name.
        """
        return OrderedDict(
            (name, parameter.detach())
            for name, parameter in self.named_parameters()
        )

    def load_parameters(self, named_params_dict):
        """Validate and load every named value without replacing parameters.

        Parameters
        ----------
        named_params_dict : mapping of str to Tensor or array_like
            Parameter values with exactly the model's names and shapes.

        Raises
        ------
        ValueError
            If keys or shapes do not match the model.
        TypeError
            If a value cannot be cast to the parameter dtype safely by kind.
        """
        parameters = dict(self.named_parameters())

        if parameters.keys() != named_params_dict.keys():
            raise ValueError("Saved parameter names do not match the model")

        prepared = []

        for name, parameter in parameters.items():
            value = named_params_dict[name]
            data = (
                value.numpy()
                if isinstance(value, Tensor)
                else np.asarray(value)
            )

            if data.shape != parameter.shape:
                raise ValueError(f"Wrong shape for parameter {name!r}")

            if not np.can_cast(
                data.dtype, parameter.dtype, casting="same_kind"
            ):
                raise TypeError(f"Unsupported dtype for parameter {name!r}")

            prepared.append((parameter, data.copy()))

        for parameter, data in prepared:
            parameter.value[...] = data

    def __repr__(self):
        """Return the module type for inspection."""
        return type(self).__name__


class Linear(Module):
    """Linear transformation over the last dimension of an input tensor.

    Notes
    -----
    For inputs X with shape (..., in_features), weights W have shape
    (out_features, in_features) and Y = X @ W.T + b.
    The optional bias b has shape (out_features,) and broadcasts over
    all leading dimensions. Given incoming gradient G, dX = G @ W;
    dW sums G.T @ X over batch positions, and db sums G over those
    positions. Initial weights and biases use standard normal samples.
    """

    def __init__(self, in_features, out_features, bias=False):
        """Create a weight matrix and an optional output bias."""
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weights = randn((out_features, in_features), track_gradient=True)
        self.bias = (
            randn((out_features,), track_gradient=True) if bias else None
        )
        self.register_parameter("weight", self.weights)

        if bias:
            self.register_parameter("bias", self.bias)

    def forward(self, tensor):
        """Apply the same linear transformation to every leading input index."""

        if self.bias is None:
            return matmul(tensor, self.weights.T)

        return fma(tensor, self.weights.T, self.bias)

    def __repr__(self):
        """Return the input and output dimensions for inspection."""
        return f"Linear(in_features={self.in_features}, out_features={self.out_features})"
