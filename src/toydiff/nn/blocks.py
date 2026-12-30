"""Composable neural network modules and linear layers."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Iterator, Mapping

from toydiff.core import Tensor, _as_tensor, fma, matmul
from toydiff.random import randn

__all__ = ["Module", "Linear"]


class Module:
    """Base class for layers with registered parameters and child modules."""

    def __init__(self) -> None:
        """Initialize an ordered parameter registry and training flag."""
        self._parameters: OrderedDict[str, Tensor | None] = OrderedDict()
        self._training: bool = True

    def __call__(self, *args: Any, **kwargs: Any) -> Tensor:
        """Compute the module's forward result.

        Parameters
        ----------
        *args : object
            Positional inputs forwarded to the module or compatibility
            operation.
        **kwargs : object
            Additional keyword options forwarded to the operation kernel.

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
            Adds or replaces the local named parameter entry without
            copying its tensor.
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
            Positional inputs forwarded to the module or compatibility
            operation.
        **kwargs : object
            Additional keyword options forwarded to the operation kernel.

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
        """Traverse actual child modules without rewriting their registries.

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
        The two identity sets serve different purposes: one prevents revisiting
        modules, and the other prevents yielding a shared tensor twice. This
        supports shared layers or parameters without duplicate optimizer
        updates. Child paths are derived during traversal; registries are not
        rewritten to contain their descendants.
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
        """Yield unique hierarchical names and their associated tensors.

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
            Gradient reset mode: "none" removes storage; "zero" fills it with
            zeros.

        Returns
        -------
        None
            Clears gradient state in place according to criterion; no
            tensor or model is returned.
        """

        for parameter in self.parameters():
            parameter.zero_grad(criterion)

    def state_dict(self) -> OrderedDict[str, Tensor]:
        """Return an independent snapshot of named parameter values.

        Returns
        -------
        collections.OrderedDict of str to Tensor
            Independent untracked parameter copies indexed by hierarchical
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
        Names, shapes, and dtype kinds are checked for every supplied value
        before any parameter is assigned. This prevents a metadata mismatch
        late in the input mapping from leaving an earlier parameter updated.
        Values must already use the parameter backend or be host constants;
        implicit cross-backend transfers are rejected.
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
            Module type and, for Linear, its input and output feature
            counts.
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
    With weights W shaped (out_features, in_features), input X shaped
    (..., in_features), and optional bias b shaped (out_features,):

    .. math::

        Y = XW^{\mathsf T}+b,\qquad
        \bar X=GW,\qquad
        \bar W=\sum_i g_i x_i^{\mathsf T},\qquad
        \bar b=\sum_i g_i.

    The index i enumerates all leading batch positions; g_i and x_i are
    column vectors at one position. Initial parameters use standard normal
    samples on the current factory backend.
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
        self.weights: Tensor = randn(
            (out_features, in_features), track_gradient=True
        )
        self.bias: Tensor | None = (
            randn((out_features,), track_gradient=True) if bias else None
        )
        self.register_parameter("weight", self.weights)

        if bias:
            self.register_parameter("bias", self.bias)

    def forward(self, tensor: Tensor) -> Tensor:
        """Apply the same linear transformation to every leading input index.

        Parameters
        ----------
        tensor : Tensor
            Input tensor on the backend that owns the computation.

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
            Module type and, for Linear, its input and output feature
            counts.
        """
        return f"Linear(in_features={self.in_features}, out_features={self.out_features})"
