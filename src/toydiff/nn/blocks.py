"""Models and linear layers."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Iterator, Mapping

from toydiff.core import Tensor, _as_tensor
from toydiff.ops import fma, matmul
from toydiff.random import randn

__all__ = ["Module", "Linear"]


class Module:
    """Group a layer's parameters and any layers it contains."""

    def __init__(self) -> None:
        """Create a place to keep the layer's parameters."""
        self._parameters: OrderedDict[str, Tensor | None] = OrderedDict()

    def __call__(self, *args: Any, **kwargs: Any) -> Tensor:
        """Compute the module's forward result.

        Parameters
        ----------
        *args : object
            Inputs passed to forward.
        **kwargs : object
            Extra options passed to the backend function.

        Returns
        -------
        Tensor
            Forward result defined by the module. Linear maps (...,
            in_features) to (..., out_features).
        """
        return self.forward(*args, **kwargs)

    def register_parameter(self, key: str, value: Tensor | None) -> None:
        """Register a tensor or an explicitly absent optional parameter.

        Parameters
        ----------
        key : str
            Nonempty local parameter name without dots.
        value : Tensor or None
            Trainable tensor or an absent optional parameter.

        Returns
        -------
        None
            Adds or replaces the local named parameter entry without copying
            its tensor.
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

    def forward(self, *args: Any, **kwargs: Any) -> Tensor:
        """Compute a result in subclasses that implement a forward pass.

        Parameters
        ----------
        *args : object
            Inputs passed to forward.
        **kwargs : object
            Extra options passed to the backend function.

        Raises
        ------
        NotImplementedError
            Always for this base implementation; subclasses provide the
            operation.
        """
        raise NotImplementedError("Subclasses must implement forward")

    def parameters(self) -> Iterator[Tensor]:
        """Yield each parameter once in stable registration order.

        Yields
        ------
        Tensor
            Each unique registered parameter in traversal order.

        Examples
        --------
        >>> layer = Linear(2, 1, bias=True)
        >>> [parameter.shape for parameter in layer.parameters()]
        [(1, 2), (1,)]
        """

        for _, parameter in self.named_parameters():
            yield parameter

    def _walk_parameters(
        self, prefix: str, seen_parameters: set[int], seen_modules: set[int]
    ) -> Iterator[tuple[str, Tensor]]:
        """Visit the layers contained in this module.

        Parameters
        ----------
        prefix : str
            Dotted parent path prepended to local parameter names.
        seen_parameters : set[int]
            Parameter identities already yielded by this traversal.
        seen_modules : set[int]
            Module identities already visited, preventing cycles.

        Yields
        ------
        tuple of str and Tensor
            Hierarchical parameter name and its original tensor, each tensor
            yielded once.

        Notes
        -----
        Track visited modules to avoid loops, and visited tensors to avoid
        returning a shared parameter twice. Add child names while walking; do
        not copy them into the parent's registry.
        """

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

    def named_parameters(self) -> Iterator[tuple[str, Tensor]]:
        """Yield parameter names and tensors, including parameters in child layers.

        Yields
        ------
        tuple of str and Tensor
            Hierarchical parameter name and its original tensor, each tensor
            yielded once.
        """
        yield from self._walk_parameters("", set(), set())

    def zero_grad(self, criterion: str = "none") -> None:
        """Clear the gradients of all parameters using the requested mode.

        Parameters
        ----------
        criterion : str, optional
            Use "none" to remove the gradient or "zero" to replace it with
            zeros.

        Returns
        -------
        None
            Clears gradient state in place according to criterion; no tensor or
            model is returned.
        """

        for parameter in self.parameters():
            parameter.zero_grad(criterion)

    def state_dict(self) -> OrderedDict[str, Tensor]:
        """Copy the model's parameter values into a named dictionary.

        Returns
        -------
        collections.OrderedDict of str to Tensor
            Parameter copies that do not track gradients, indexed by hierarchical
            name. Editing a snapshot does not edit the live model.

        Examples
        --------
        >>> layer = Linear(2, 1)
        >>> saved = layer.state_dict()
        >>> saved["weight"] is layer.weights
        False
        >>> saved["weight"].shape
        (1, 2)
        """
        return OrderedDict(
            (name, parameter.detach())
            for name, parameter in self.named_parameters()
        )

    def load_parameters(self, named_params_dict: Mapping[str, Any]) -> None:
        """Validate and load every named value without replacing parameters.

        Parameters
        ----------
        named_params_dict : mapping of str to Tensor or array_like
            Parameter values with exactly the model's names and shapes.

        Returns
        -------
        None
            Copies validated saved values into existing parameter storage;
            parameter objects retain their identities.

        Raises
        ------
        ValueError
            If keys or shapes do not match the model.
        TypeError
            If a value cannot be cast to the parameter dtype safely by kind.

        Notes
        -----
        Check every name, shape, and dtype before writing anything. This keeps
        a bad saved value from leaving a model partly updated. Tensors must
        already use the parameter's backend.
        """
        parameters: dict[str, Tensor] = dict(self.named_parameters())

        if parameters.keys() != named_params_dict.keys():
            raise ValueError("Saved parameter names do not match the model")

        prepared: list[tuple[Tensor, Tensor]] = []

        for name, parameter in parameters.items():
            value = named_params_dict[name]
            data = _as_tensor(value, parameter.backend)

            if data.shape != parameter.shape:
                raise ValueError(f"Wrong shape for parameter {name!r}")

            if not parameter.dtype.floating and data.dtype.floating:
                raise TypeError(f"Unsupported dtype for parameter {name!r}")

            prepared.append((parameter, data.detach()))

        for parameter, data in prepared:
            parameter.assign(data)

    def __repr__(self) -> str:
        """Return the module type for inspection.

        Returns
        -------
        str
            Module type and, for Linear, its input and output feature counts.
        """
        return type(self).__name__


class Linear(Module):
    r"""Linear transformation over the last dimension of an input tensor.

    Parameters
    ----------
    in_features : int
        Number of input features in the last dimension.
    out_features : int
        Number of output features in the last dimension.
    bias : bool, optional
        Whether to create a trainable output bias.

    Notes
    -----
    With weights W shaped (out_features, in_features), input X shaped (...,
    in_features), and optional bias b shaped (out_features,):

    .. math::

        Y = XW^{\mathsf T}+b,\qquad
        \bar X=GW,\qquad
        \bar W=\sum_i g_i x_i^{\mathsf T},\qquad
        \bar b=\sum_i g_i.

    The index i enumerates all leading batch positions; g_i and x_i are column
    vectors at one position. Initial parameters use standard normal samples on
    the current factory backend. ``weight`` and ``weights`` refer to the
    same registered matrix. Assigning a new tensor to either name replaces
    the parameter. Use ``weight.assign(values)`` to keep its optimizer state.
    """

    def __init__(
        self, in_features: int, out_features: int, bias: bool = False
    ) -> None:
        """Create a weight matrix and an optional output bias.

        Parameters
        ----------
        in_features : int
            Number of input features in the last dimension.
        out_features : int
            Number of output features in the last dimension.
        bias : bool, optional
            Whether to create a trainable output bias.
        """
        super().__init__()
        self.in_features: int = in_features
        self.out_features: int = out_features
        self.weights = randn((out_features, in_features), track_gradient=True)
        self.bias = (
            randn((out_features,), track_gradient=True) if bias else None
        )

    @property
    def weight(self) -> Tensor:
        """Return the matrix used by forward and the optimizer."""
        weight = self._parameters["weight"]
        if weight is None:
            raise ValueError("Linear requires a weight matrix")
        return weight

    @weight.setter
    def weight(self, value: Tensor) -> None:
        if value is None:
            raise TypeError("Linear requires a weight matrix")
        self.register_parameter("weight", value)

    weights = weight

    @property
    def bias(self) -> Tensor | None:
        """Return the registered bias, or None for a bias-free layer."""
        return self._parameters["bias"]

    @bias.setter
    def bias(self, value: Tensor | None) -> None:
        self.register_parameter("bias", value)

    def forward(self, tensor: Tensor) -> Tensor:
        """Apply the same linear transformation to every leading input index.

        Parameters
        ----------
        tensor : Tensor
            Input tensor.

        Returns
        -------
        Tensor
            Forward result defined by the module. Linear maps (...,
            in_features) to (..., out_features).
        """

        if self.bias is None:
            return matmul(tensor, self.weights.T)

        return fma(tensor, self.weights.T, self.bias)

    def __repr__(self) -> str:
        """Return the input and output dimensions for inspection.

        Returns
        -------
        str
            Module type and, for Linear, its input and output feature counts.
        """
        return f"Linear(in_features={self.in_features}, out_features={self.out_features})"
