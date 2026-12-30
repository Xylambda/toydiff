"""Store CPU arrays in PyTorch; calculate gradients with toydiff."""

from __future__ import annotations

import math
from numbers import Integral
from typing import Any, Callable

import torch

from toydiff.dtypes import DType, as_dtype


class TorchBackend:
    """Store CPU arrays in PyTorch; let toydiff calculate gradients."""

    name = "torch"

    def __init__(self) -> None:
        """Register array functions; no tensor ever enables torch autograd."""
        self._dtypes: dict[torch.dtype, DType] = {
            getattr(torch, kind.value): kind
            for kind in DType
            if hasattr(torch, kind.value)
        }
        names = (
            "add multiply divide power negative exp log sin cos tan tanh "
            "absolute sign maximum minimum equal greater greater_equal less "
            "less_equal where matmul"
        ).split()
        aliases = {"power": "pow", "equal": "eq"}
        self.kernels: dict[str, Callable[..., Any]] = {
            name: getattr(torch, aliases.get(name, name)) for name in names
        }
        self.kernels.update(
            sum=self.sum,
            concatenate=self.concatenate,
            max=self.max,
            min=self.min,
            reshape=self.reshape,
            transpose=self.transpose,
            broadcast_to=self.broadcast_to,
            slice=self.slice,
            setitem=self.setitem,
            scatter_add=self.scatter_add,
            full=self.full,
            empty=self.empty,
            uniform=self.uniform,
            normal=self.normal,
        )

        self.kernels.update(
            mean=self.mean,
            sigmoid=torch.sigmoid,
            softmax=self.softmax,
            log_softmax=self.log_softmax,
        )
        self.backward_kernels = dict.fromkeys(
            "negative exp log sin cos tan tanh sigmoid absolute sign".split(),
            self._unary_backward,
        )
        self.backward_kernels.update(
            dict.fromkeys(
                "add subtract multiply divide copy broadcast_to".split(),
                self._arithmetic_backward,
            )
        )
        self.backward_kernels.update(
            dict.fromkeys(
                "sum mean max min std".split(),
                self._reduction_backward,
            )
        )
        self.backward_kernels.update(
            dict.fromkeys(
                "reshape transpose slice where concatenate".split(),
                self._shape_backward,
            )
        )
        self.backward_kernels.update(
            power=self._power_backward,
            maximum=self._extreme_backward,
            minimum=self._extreme_backward,
            matmul=self._matmul_backward,
            softmax=self._normalized_backward,
            log_softmax=self._normalized_backward,
        )

    def _arithmetic_backward(
        self,
        index: int,
        inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
        gradient: torch.Tensor,
        attributes: dict[str, Any],
    ) -> torch.Tensor:
        """Pass through or scale gradients for basic arithmetic.

        Parameters
        ----------
        index : int
            Position of the input receiving this contribution.
        inputs : tuple of torch.Tensor
            Saved input arrays, treated as read-only.
        output, gradient : torch.Tensor
            Saved result and arriving gradient, both read-only.
        attributes : dict of str to object
            Forward options; _op gives the operation name.

        Returns
        -------
        torch.Tensor
            One contribution before broadcast dimensions are summed.
            The result may be a view; the engine owns gradient copies.
        """
        operation = attributes["_op"]
        if operation in {"add", "copy", "broadcast_to"}:
            return gradient
        if operation == "subtract":
            return gradient if index == 0 else -gradient
        if operation == "multiply":
            return gradient * inputs[1 - index]
        if index == 0:
            return gradient / inputs[1]
        return -gradient * inputs[0] / inputs[1].square()

    def _power_backward(
        self,
        index: int,
        inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
        gradient: torch.Tensor,
        attributes: dict[str, Any],
    ) -> torch.Tensor:
        """Differentiate powers, preserving zero and negative-base rules.

        Parameters
        ----------
        index : int
            Position of the input receiving this contribution.
        inputs : tuple of torch.Tensor
            Saved input arrays, treated as read-only.
        output, gradient : torch.Tensor
            Saved result and arriving gradient, both read-only.
        attributes : dict of str to object
            Forward options; _op gives the operation name.

        Returns
        -------
        torch.Tensor
            Base or exponent contribution; invalid real derivatives retain NaNs.
            The result may be a view; the engine owns gradient copies.
        """
        base, exponent = inputs
        if index == 0:
            safe = torch.where(exponent == 0, 1, base)
            return gradient * exponent * torch.pow(safe, exponent - 1)
        positive = base > 0
        safe = torch.where(positive, base, 1)
        derivative = torch.where(positive, output, 0) * safe.log()
        at_zero = torch.where(
            exponent.isnan(), math.nan, torch.where(exponent < 0, -math.inf, 0)
        )
        derivative = torch.where(base == 0, at_zero, derivative)
        return gradient * torch.where(
            (base < 0) | base.isnan(), math.nan, derivative
        )

    def _extreme_backward(
        self,
        index: int,
        inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
        gradient: torch.Tensor,
        attributes: dict[str, Any],
    ) -> torch.Tensor:
        """Choose winning inputs, split ties, and preserve NaN gradients.

        Parameters
        ----------
        index : int
            Position of the input receiving this contribution.
        inputs : tuple of torch.Tensor
            Saved input arrays, treated as read-only.
        output, gradient : torch.Tensor
            Saved result and arriving gradient, both read-only.
        attributes : dict of str to object
            Forward options; _op gives the operation name.

        Returns
        -------
        torch.Tensor
            Weighted contribution for the requested input.
            The result may be a view; the engine owns gradient copies.
        """
        left, right = inputs[index], inputs[1 - index]
        winner = (
            left > right if attributes["_op"] == "maximum" else left < right
        )
        weight = torch.where(left == right, 0.5, winner.to(output.dtype))
        weight = torch.where(left.isnan() | right.isnan(), 1, weight)
        return gradient * weight

    def _reduction_backward(
        self,
        index: int,
        inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
        gradient: torch.Tensor,
        attributes: dict[str, Any],
    ) -> torch.Tensor:
        """Spread a reduced gradient using views where possible.

        Parameters
        ----------
        index : int
            Position of the input receiving this contribution.
        inputs : tuple of torch.Tensor
            Saved input arrays, treated as read-only.
        output, gradient : torch.Tensor
            Saved result and arriving gradient, both read-only.
        attributes : dict of str to object
            Forward options; _op gives the operation name.

        Returns
        -------
        torch.Tensor
            Input-shaped contribution, with ties shared for extreme values.
            The result may be a view; the engine owns gradient copies.
        """
        data = inputs[0]
        axes = attributes["axis"]
        shape = tuple(1 if i in axes else n for i, n in enumerate(data.shape))
        incoming = gradient.reshape(shape)
        operation = attributes["_op"]
        count = math.prod(data.shape[i] for i in axes)
        if operation == "sum":
            return incoming.expand(data.shape)
        if operation == "mean":
            return (incoming / count).expand(data.shape)
        expanded = output.reshape(shape)
        if operation in {"max", "min"}:
            winners = (data == expanded).to(output.dtype)
            total = winners.sum(dim=axes, keepdim=True) if axes else winners
            return incoming * winners / total
        safe = torch.where(expanded == 0, 1, expanded)
        divisor = max(count - attributes.get("ddof", 0), 0)
        mean = data.mean(dim=axes, keepdim=True) if axes else data
        derivative = (data - mean) / (divisor * safe)
        return incoming * torch.where(expanded == 0, 0, derivative)

    def _shape_backward(
        self,
        index: int,
        inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
        gradient: torch.Tensor,
        attributes: dict[str, Any],
    ) -> torch.Tensor:
        """Undo rearrangement, indexing, joining, or branch selection.

        Parameters
        ----------
        index : int
            Position of the input receiving this contribution.
        inputs : tuple of torch.Tensor
            Saved input arrays, treated as read-only.
        output, gradient : torch.Tensor
            Saved result and arriving gradient, both read-only.
        attributes : dict of str to object
            Forward options; _op gives the operation name.

        Returns
        -------
        torch.Tensor
            Contribution before the engine sums broadcast dimensions.
            The result may be a view; the engine owns gradient copies.
        """
        operation = attributes["_op"]
        if operation == "reshape":
            order = attributes.get("order", "C")
            if order != "F":
                return gradient.reshape(inputs[0].shape)
            return self.reshape(gradient, inputs[0].shape, order=order)
        if operation == "transpose":
            axes = attributes.get("axes")
            axes = (
                tuple(reversed(range(inputs[0].ndim)))
                if axes is None
                else axes
            )
            axes = tuple(axis % inputs[0].ndim for axis in axes)
            return gradient.permute(
                tuple(axes.index(i) for i in range(len(axes)))
            )
        if operation == "slice":
            return self.scatter_add(
                gradient, tuple(inputs[0].shape), attributes["key"]
            )
        if operation == "where":
            return torch.where(
                inputs[0],
                gradient if index == 1 else 0,
                gradient if index == 2 else 0,
            )
        axis, offsets = attributes["axis"], attributes["offsets"]
        return gradient.narrow(
            axis, offsets[index], offsets[index + 1] - offsets[index]
        )

    def _matmul_backward(
        self,
        index: int,
        inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
        gradient: torch.Tensor,
        attributes: dict[str, Any],
    ) -> torch.Tensor:
        """Calculate matrix-product gradients using native views and products.

        Parameters
        ----------
        index : int
            Position of the input receiving this contribution.
        inputs : tuple of torch.Tensor
            Saved input arrays, treated as read-only.
        output, gradient : torch.Tensor
            Saved result and arriving gradient, both read-only.
        attributes : dict of str to object
            Forward options; _op gives the operation name.

        Returns
        -------
        torch.Tensor
            Contribution including any batch dimensions to sum in the engine.
            The result may be a view; the engine owns gradient copies.
        """
        left, right = inputs
        a = left.unsqueeze(0) if left.ndim == 1 else left
        b = right.unsqueeze(-1) if right.ndim == 1 else right
        if left.ndim == 1 and right.ndim == 1:
            incoming = gradient.reshape(1, 1)
        elif left.ndim == 1:
            incoming = gradient.unsqueeze(-2)
        elif right.ndim == 1:
            incoming = gradient.unsqueeze(-1)
        else:
            incoming = gradient
        contribution = (
            incoming @ b.transpose(-1, -2)
            if index == 0
            else a.transpose(-1, -2) @ incoming
        )
        if inputs[index].ndim == 1:
            contribution = contribution.squeeze(-2 if index == 0 else -1)
        return contribution

    def _normalized_backward(
        self,
        index: int,
        inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
        gradient: torch.Tensor,
        attributes: dict[str, Any],
    ) -> torch.Tensor:
        """Calculate softmax or log-softmax derivatives directly.

        Parameters
        ----------
        index : int
            Position of the input receiving this contribution.
        inputs : tuple of torch.Tensor
            Saved input arrays, treated as read-only.
        output, gradient : torch.Tensor
            Saved result and arriving gradient, both read-only.
        attributes : dict of str to object
            Forward options; _op gives the operation name.

        Returns
        -------
        torch.Tensor
            Input-shaped contribution along the saved normalization axes.
            The result may be a view; the engine owns gradient copies.
        """
        axes = attributes["axis"]
        logarithmic = attributes["_op"] == "log_softmax"
        if len(axes) == 1 and not logarithmic:
            return torch.ops.aten._softmax_backward_data(
                gradient, output, axes[0], output.dtype
            )
        # separate operations preserve small half-precision gradients near zero
        if logarithmic:
            total = gradient.sum(dim=axes, keepdim=True) if axes else gradient
            return gradient - output.exp() * total
        weighted = gradient * output
        total = weighted.sum(dim=axes, keepdim=True) if axes else weighted
        return output * (gradient - total)

    def array(
        self, value: Any, dtype: DType, copy: bool = True
    ) -> torch.Tensor:
        """Create independent CPU storage with PyTorch gradient tracking disabled.

        Parameters
        ----------
        value : object
            Tensor, array, or number to copy.
        dtype : DType
            Number type, such as "float32".
        copy : bool, optional
            Copy values when True; otherwise reuse storage if possible.

        Returns
        -------
        torch.Tensor
            Backend array with the requested dtype. copy=True makes independent
            storage; copy=False may reuse a compatible native input.
        """
        kind = getattr(torch, dtype.value, None)

        if kind is None:
            raise TypeError(f"This PyTorch version does not support {dtype}")

        if isinstance(value, torch.Tensor):
            result = value.detach().to(dtype=kind, device="cpu")
            return result.clone() if copy else result

        if any(stride < 0 for stride in getattr(value, "strides", ())):
            value = value.copy()

        if not getattr(getattr(value, "dtype", None), "isnative", True):
            value = value.astype(dtype.value)

        return torch.tensor(value, dtype=kind, device="cpu")

    def shape(self, data: torch.Tensor) -> tuple[int, ...]:
        """Read dimensions without NumPy conversion.

        Parameters
        ----------
        data : torch.Tensor
            Array stored by this backend.

        Returns
        -------
        tuple of int
            Array shape; () for a scalar.
        """
        return tuple(data.shape)

    def dtype(self, data: torch.Tensor) -> DType:
        """Translate PyTorch metadata into a dtype.

        Parameters
        ----------
        data : torch.Tensor
            Array stored by this backend.

        Returns
        -------
        DType
            Portable dtype corresponding to the actual backend array type.
        """
        kind = self._dtypes.get(data.dtype)
        return kind if kind is not None else as_dtype(data.dtype)

    def copy(self, data: torch.Tensor) -> torch.Tensor:
        """Clone array storage without an autograd connection.

        Parameters
        ----------
        data : torch.Tensor
            Array stored by this backend.

        Returns
        -------
        torch.Tensor
            Independent backend array with identical shape, dtype, and values,
            and no PyTorch gradient tracking connection.
        """
        return data.detach().clone()

    def assign(self, destination: Any, source: Any) -> None:
        """Copy values into the original backend array.

        Parameters
        ----------
        destination : object
            Array to update.
        source : object
            Values to copy into destination.

        Returns
        -------
        None
            Copies source values into destination storage without replacing its
            backend array.
        """
        destination.copy_(source)

    def to_numpy(self, data: torch.Tensor) -> Any:
        """Export a writable CPU view only when the caller requests NumPy.

        Parameters
        ----------
        data : torch.Tensor
            Array stored by this backend.

        Returns
        -------
        numpy.ndarray
            Writable CPU NumPy view sharing the backend array storage. This
            conversion path may import NumPy.
        """
        return data.detach().numpy()

    def to_list(self, data: torch.Tensor) -> Any:
        """Export explicit host values without NumPy.

        Parameters
        ----------
        data : torch.Tensor
            Array stored by this backend.

        Returns
        -------
        bool, int, float, or list
            Python scalar or nested lists with the backend array values; edits
            to exported lists do not alter storage.
        """
        return data.tolist()

    def lookup(
        self, operation: str, dtype: DType, attributes: dict[str, Any]
    ) -> Callable[..., Any] | None:
        """Find a function for this operation.

        Parameters
        ----------
        operation : str
            Operation name, such as "add".
        dtype : DType
            Number type, such as "float32".
        attributes : dict of str to object
            Operation options.

        Returns
        -------
        callable or None
            Function, or None when this backend does not provide the requested
            operation. The engine decides whether a calculation from simpler
            operations exists.
        """
        if operation in {"softmax", "log_softmax"}:
            axis = attributes.get("axis")
            if not isinstance(axis, int) and not (
                isinstance(axis, tuple) and len(axis) == 1
            ):
                return None
        return self.kernels.get(operation)

    def mean(
        self,
        data: torch.Tensor,
        axis: int | tuple[int, ...] | None = None,
        keepdims: bool = False,
    ) -> torch.Tensor:
        """Average selected dimensions, preserving empty-axis behavior.

        Parameters
        ----------
        data : torch.Tensor
            Input array without PyTorch gradient history.
        axis : int, tuple of int, or None, optional
            Dimensions to combine. An empty tuple combines none.
        keepdims : bool, optional
            Keep combined dimensions with length one.

        Returns
        -------
        torch.Tensor
            Mean values, or a copy when no dimensions are selected.
        """
        return (
            data.clone()
            if axis == ()
            else data.mean(dim=axis, keepdim=keepdims)
        )

    def softmax(
        self, data: torch.Tensor, axis: int | tuple[int]
    ) -> torch.Tensor:
        """Turn one dimension of scores into probabilities.

        Parameters
        ----------
        data : torch.Tensor
            Scores without PyTorch gradient history.
        axis : int or tuple of int
            One normalized dimension. Lookup selects the shared formula for
            other axis selections.

        Returns
        -------
        torch.Tensor
            Probabilities with the input shape.
        """
        return torch.softmax(
            data, dim=axis[0] if isinstance(axis, tuple) else axis
        )

    def log_softmax(
        self, data: torch.Tensor, axis: int | tuple[int]
    ) -> torch.Tensor:
        """Calculate log probabilities directly along one dimension.

        Parameters
        ----------
        data : torch.Tensor
            Scores without PyTorch gradient history.
        axis : int or tuple of int
            One normalized dimension, selected by lookup.

        Returns
        -------
        torch.Tensor
            Log probabilities without taking the log of rounded probabilities.
        """
        return torch.log_softmax(
            data, dim=axis[0] if isinstance(axis, tuple) else axis
        )

    def _unary_backward(
        self,
        index: int,
        inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
        gradient: torch.Tensor,
        attributes: dict[str, Any],
    ) -> torch.Tensor:
        """Calculate one-value derivatives without invoking autograd.

        Parameters
        ----------
        index : int
            Input position, always zero.
        inputs : tuple of torch.Tensor
            Saved input array used when the derivative depends on its values.
        output, gradient : torch.Tensor
            Saved result and arriving gradient.
        attributes : dict of str to object
            Forward options; _op gives the one-value operation name.

        Returns
        -------
        torch.Tensor
            Independent derivative contribution with no gradient history.
        """
        operation = attributes["_op"]
        data = inputs[0]
        if operation == "negative":
            return -gradient
        if operation == "exp":
            return gradient * output
        if operation == "log":
            return gradient / data
        if operation == "sin":
            return gradient * data.cos()
        if operation == "cos":
            return -gradient * data.sin()
        if operation == "tan":
            return gradient / data.cos().square()
        if operation == "absolute":
            return gradient * data.sign()
        if operation == "sign":
            return gradient * 0
        kernel = getattr(torch.ops.aten, operation + "_backward")
        return kernel(gradient, output)

    def sum(
        self,
        data: torch.Tensor,
        axis: int | tuple[int, ...] | None = None,
        keepdims: bool = False,
    ) -> torch.Tensor:
        """Preserve NumPy's no-reduction meaning for an empty axis tuple.

        Parameters
        ----------
        data : torch.Tensor
            Array stored by this backend.
        axis : int or tuple[int, ...] or None, optional
            Dimensions to combine; None selects all.
        keepdims : bool, optional
            Keep combined dimensions with length one.

        Returns
        -------
        torch.Tensor
            Native sums over axis, with singleton reduced dimensions when
            requested. axis=() returns a copy without reducing.
        """
        if axis == ():
            return data.clone()

        return data.sum(dim=axis, keepdim=keepdims)

    def max(
        self,
        data: torch.Tensor,
        axis: int | tuple[int, ...] | None = None,
        keepdims: bool = False,
    ) -> torch.Tensor:
        """Compute value-only maxima over the requested dimensions.

        Parameters
        ----------
        data : torch.Tensor
            Array stored by this backend.
        axis : int or tuple[int, ...] or None, optional
            Dimensions to combine; None selects all.
        keepdims : bool, optional
            Keep combined dimensions with length one.

        Returns
        -------
        torch.Tensor
            Native maxima over axis, with singleton reduced dimensions when
            requested. axis=() returns a copy without reducing.
        """
        if axis == ():
            return data.clone()

        return torch.amax(data, dim=axis, keepdim=keepdims)

    def min(
        self,
        data: torch.Tensor,
        axis: int | tuple[int, ...] | None = None,
        keepdims: bool = False,
    ) -> torch.Tensor:
        """Compute value-only minima over the requested dimensions.

        Parameters
        ----------
        data : torch.Tensor
            Array stored by this backend.
        axis : int or tuple[int, ...] or None, optional
            Dimensions to combine; None selects all.
        keepdims : bool, optional
            Keep combined dimensions with length one.

        Returns
        -------
        torch.Tensor
            Native minima over axis, with singleton reduced dimensions when
            requested. axis=() returns a copy without reducing.
        """
        if axis == ():
            return data.clone()

        return torch.amin(data, dim=axis, keepdim=keepdims)

    def reshape(
        self,
        data: torch.Tensor,
        newshape: int | tuple[int, ...],
        order: str = "C",
        like: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Implement C and Fortran logical traversal without a NumPy round trip.

        Parameters
        ----------
        data : torch.Tensor
            Array stored by this backend.
        newshape : int or tuple[int, ...]
            Output dimensions; one dimension may be -1 to infer its size.
        order : str, optional
            Traversal order: C for row-major, F for column-major, A for native
            order.
        like : torch.Tensor or None, optional
            Forward layout reference accepted for the common reshape contract.
            This backend always resolves order A as C, so this value is unused.

        Returns
        -------
        torch.Tensor
            Independent backend array with the requested dimensions and
            traversal order.
        """
        shape = (
            (int(newshape),)
            if isinstance(newshape, Integral)
            else tuple(newshape)
        )

        if order not in {"C", "F", "A"}:
            raise ValueError("order must be C, F, or A")

        if order != "F":
            return data.reshape(shape).clone()

        reverse = tuple(reversed(range(data.ndim)))
        flat = data.permute(reverse).reshape(-1)
        output = flat.reshape(tuple(reversed(shape)))
        return output.permute(tuple(reversed(range(len(shape))))).clone()

    def transpose(
        self, data: torch.Tensor, axes: tuple[int, ...] | None = None
    ) -> torch.Tensor:
        """Permute tensor axes.

        Parameters
        ----------
        data : torch.Tensor
            Array stored by this backend.
        axes : tuple[int, ...] or None, optional
            Axis permutation; None reverses all dimensions.

        Returns
        -------
        torch.Tensor
            Independent backend array with the requested axis permutation; None
            reverses all axes.
        """
        axes = tuple(reversed(range(data.ndim))) if axes is None else axes
        return data.permute(axes).clone()

    def setitem(self, data: torch.Tensor, key: Any, value: Any) -> None:
        """Assign selected array values without exporting the buffer.

        Parameters
        ----------
        data : torch.Tensor
            Array stored by this backend.
        key : object
            Index, slice, or tuple accepted by the backend.
        value : object
            Tensor, array, or number to copy.

        Returns
        -------
        None
            Writes values into the selected backend array positions.
        """
        data[key] = value

    def slice(self, data: torch.Tensor, key: Any) -> torch.Tensor:
        """Select values into independent storage.

        Parameters
        ----------
        data : torch.Tensor
            Array stored by this backend.
        key : object
            Index, slice, or tuple accepted by the backend.

        Returns
        -------
        torch.Tensor
            Selected values copied into independent array storage; the input
            and output cannot be edited through each other.
        """
        return data[key].clone()

    def broadcast_to(
        self, data: torch.Tensor, shape: tuple[int, ...]
    ) -> torch.Tensor:
        """Materialize broadcast values without exposing a writable alias.

        Parameters
        ----------
        data : torch.Tensor
            Array stored by this backend.
        shape : tuple[int, ...]
            Requested backend array dimensions.

        Returns
        -------
        torch.Tensor
            Materialized, writable buffer with the target shape; broadcast
            positions do not alias the input.
        """
        return torch.broadcast_to(data, shape).clone()

    def scatter_add(
        self, gradient: torch.Tensor, shape: tuple[int, ...], key: Any
    ) -> torch.Tensor:
        """Scatter weighted values and add duplicate indices exactly once each.

        Parameters
        ----------
        gradient : torch.Tensor
            Gradient arriving from the result.
        shape : tuple[int, ...]
            Requested backend array dimensions.
        key : object
            Index, slice, or tuple accepted by the backend.

        Returns
        -------
        torch.Tensor
            Zero-initialized input-shaped buffer with all selected gradients
            added. Repeated indices contribute repeatedly.
        """
        positions = torch.arange(math.prod(shape)).reshape(shape)[key]
        output: torch.Tensor = torch.zeros(
            math.prod(shape), dtype=gradient.dtype
        )
        output.scatter_add_(0, positions.reshape(-1), gradient.reshape(-1))
        return output.reshape(shape)

    def full(
        self,
        shape: tuple[int, ...],
        fill_value: float | int,
        dtype: str = "float32",
    ) -> torch.Tensor:
        """Allocate a constant buffer in the requested dtype.

        Parameters
        ----------
        shape : tuple[int, ...]
            Requested backend array dimensions.
        fill_value : float or int
            Scalar value to fill every output element.
        dtype : str, optional
            Number type, such as "float32".

        Returns
        -------
        torch.Tensor
            Backend array filled with fill_value, with the requested shape and
            dtype.
        """
        return torch.full(
            tuple(shape), fill_value, dtype=getattr(torch, str(dtype))
        )

    def empty(
        self, shape: tuple[int, ...], dtype: str = "float32"
    ) -> torch.Tensor:
        """Allocate uninitialized CPU storage.

        Parameters
        ----------
        shape : tuple[int, ...]
            Requested backend array dimensions.
        dtype : str, optional
            Number type, such as "float32".

        Returns
        -------
        torch.Tensor
            Uninitialized backend array; its values must be written before
            meaningful use.
        """
        return torch.empty(tuple(shape), dtype=getattr(torch, str(dtype)))

    def uniform(
        self,
        shape: tuple[int, ...],
        low: float = 0,
        high: float = 1,
        dtype: str = "float32",
    ) -> torch.Tensor:
        """Generate CPU uniform samples without PyTorch gradient tracking.

        Parameters
        ----------
        shape : tuple[int, ...]
            Requested backend array dimensions.
        low : float, optional
            Inclusive lower bound of the uniform distribution.
        high : float, optional
            Exclusive upper bound of the uniform distribution.
        dtype : str, optional
            Number type, such as "float32".

        Returns
        -------
        torch.Tensor
            Backend array of uniform samples in [low, high), in the requested
            dimensions and dtype.
        """
        return torch.empty(
            tuple(shape), dtype=getattr(torch, str(dtype))
        ).uniform_(low, high)

    def normal(
        self, shape: tuple[int, ...], dtype: str = "float32"
    ) -> torch.Tensor:
        """Generate CPU standard normal samples without PyTorch gradient tracking.

        Parameters
        ----------
        shape : tuple[int, ...]
            Requested backend array dimensions.
        dtype : str, optional
            Number type, such as "float32".

        Returns
        -------
        torch.Tensor
            Backend array of independent standard normal samples in the
            requested dimensions and dtype.
        """
        return torch.randn(tuple(shape), dtype=getattr(torch, str(dtype)))

    def concatenate(self, *data: torch.Tensor, axis: int = 0) -> torch.Tensor:
        """Join backend arrays along one existing dimension.

        Parameters
        ----------
        *data : torch.Tensor
            Arrays with matching shapes outside axis.
        axis : int, optional
            Dimension to join.

        Returns
        -------
        torch.Tensor
            Joined array in separate storage.
        """
        return torch.cat(data, dim=axis)


def create_backend() -> TorchBackend:
    """Create this backend when first requested.

    Returns
    -------
    TorchBackend
        New backend instance with dtype mappings and kernel lookup table
        initialized. Selection caches this instance when first requested.
    """
    return TorchBackend()
