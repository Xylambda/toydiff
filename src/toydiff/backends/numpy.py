"""Store arrays and run operations with NumPy and SciPy."""

from __future__ import annotations

import math
from functools import partial
from typing import Any, Callable

import numpy as np
from scipy.special import expit, log_softmax, softmax

from toydiff.dtypes import DType, as_dtype


def _array_result(
    function: Callable[..., Any], *args: Any, **kwargs: Any
) -> np.ndarray:
    """Keep scalar numerical results in writable NumPy array storage.

    Parameters
    ----------
    function : callable
        Array-producing backend function. Assignment functions are not wrapped.
    *args, **kwargs : object
        Values and options forwarded unchanged to the function.

    Returns
    -------
    numpy.ndarray
        The original array, or a zero-dimensional array for a scalar result.
        Existing arrays are not copied.
    """
    return np.asarray(function(*args, **kwargs))


class NumPyBackend:
    """Store CPU arrays in NumPy and use SciPy for selected functions."""

    name = "numpy"

    def __init__(self) -> None:
        """Bind backend functions once rather than branching in public operations."""
        self._dtypes: dict[np.dtype, DType] = {
            np.dtype(kind.value): kind for kind in DType
        }
        names = (
            "add multiply divide power negative exp log sin cos tan tanh "
            "absolute sign maximum minimum equal greater greater_equal less "
            "less_equal where sum mean max min std matmul full empty"
        ).split()
        self.kernels: dict[str, Callable[..., Any]] = {
            name: getattr(np, name) for name in names
        }
        self.kernels.update(
            sigmoid=expit,
            concatenate=self.concatenate,
            softmax=softmax,
            log_softmax=log_softmax,
            slice=self.slice,
            setitem=self.setitem,
            reshape=self.reshape,
            transpose=self.transpose,
            broadcast_to=self.broadcast_to,
            scatter_add=self.scatter_add,
            uniform=self.uniform,
            normal=self.normal,
        )

        self.kernels = {
            name: (
                partial(_array_result, function)
                if name != "setitem"
                else function
            )
            for name, function in self.kernels.items()
        }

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

    def _unary_backward(
        self,
        index: int,
        inputs: tuple[np.ndarray, ...],
        output: np.ndarray,
        gradient: np.ndarray,
        attributes: dict[str, Any],
    ) -> np.ndarray:
        """Calculate one-value derivatives with native array expressions.

        Parameters
        ----------
        index : int
            Input position, always zero.
        inputs : tuple of numpy.ndarray
            Saved input array used when the derivative depends on its values.
        output, gradient : numpy.ndarray
            Saved result and arriving gradient.
        attributes : dict of str to object
            Forward options; _op gives the one-value operation name.

        Returns
        -------
        numpy.ndarray
            Independent derivative contribution.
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
            return gradient * np.cos(data)
        if operation == "cos":
            return -gradient * np.sin(data)
        if operation == "tan":
            cosine = np.cos(data)
            return gradient / (cosine * cosine)
        if operation == "absolute":
            return gradient * np.sign(data)
        if operation == "sign":
            return gradient * 0
        derivative = (
            1 - output * output
            if operation == "tanh"
            else output * (1 - output)
        )
        return gradient * derivative

    def _arithmetic_backward(
        self,
        index: int,
        inputs: tuple[np.ndarray, ...],
        output: np.ndarray,
        gradient: np.ndarray,
        attributes: dict[str, Any],
    ) -> np.ndarray:
        """Pass through or scale gradients for basic arithmetic.

        Parameters
        ----------
        index : int
            Position of the input receiving this contribution.
        inputs : tuple of np.ndarray
            Saved input arrays, treated as read-only.
        output, gradient : np.ndarray
            Saved result and arriving gradient, both read-only.
        attributes : dict of str to object
            Forward options; _op gives the operation name.

        Returns
        -------
        np.ndarray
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
        return -gradient * inputs[0] / (inputs[1] * inputs[1])

    def _power_backward(
        self,
        index: int,
        inputs: tuple[np.ndarray, ...],
        output: np.ndarray,
        gradient: np.ndarray,
        attributes: dict[str, Any],
    ) -> np.ndarray:
        """Differentiate powers, preserving zero and negative-base rules.

        Parameters
        ----------
        index : int
            Position of the input receiving this contribution.
        inputs : tuple of np.ndarray
            Saved input arrays, treated as read-only.
        output, gradient : np.ndarray
            Saved result and arriving gradient, both read-only.
        attributes : dict of str to object
            Forward options; _op gives the operation name.

        Returns
        -------
        np.ndarray
            Base or exponent contribution; invalid real derivatives retain NaNs.
            The result may be a view; the engine owns gradient copies.
        """
        base, exponent = inputs
        if index == 0:
            safe = np.where(exponent == 0, 1, base)
            return gradient * exponent * np.power(safe, exponent - 1)
        positive = base > 0
        safe = np.where(positive, base, 1)
        derivative = np.where(positive, output, 0) * np.log(safe)
        at_zero = np.where(
            np.isnan(exponent), np.nan, np.where(exponent < 0, -np.inf, 0)
        )
        derivative = np.where(base == 0, at_zero, derivative)
        return gradient * np.where(
            (base < 0) | np.isnan(base), np.nan, derivative
        )

    def _extreme_backward(
        self,
        index: int,
        inputs: tuple[np.ndarray, ...],
        output: np.ndarray,
        gradient: np.ndarray,
        attributes: dict[str, Any],
    ) -> np.ndarray:
        """Choose winning inputs, split ties, and preserve NaN gradients.

        Parameters
        ----------
        index : int
            Position of the input receiving this contribution.
        inputs : tuple of np.ndarray
            Saved input arrays, treated as read-only.
        output, gradient : np.ndarray
            Saved result and arriving gradient, both read-only.
        attributes : dict of str to object
            Forward options; _op gives the operation name.

        Returns
        -------
        np.ndarray
            Weighted contribution for the requested input.
            The result may be a view; the engine owns gradient copies.
        """
        left, right = inputs[index], inputs[1 - index]
        winner = (
            left > right if attributes["_op"] == "maximum" else left < right
        )
        weight = np.where(
            left == right, output.dtype.type(0.5), winner.astype(output.dtype)
        )
        weight = np.where(np.isnan(left) | np.isnan(right), 1, weight)
        return gradient * weight

    def _reduction_backward(
        self,
        index: int,
        inputs: tuple[np.ndarray, ...],
        output: np.ndarray,
        gradient: np.ndarray,
        attributes: dict[str, Any],
    ) -> np.ndarray:
        """Spread a reduced gradient using views where possible.

        Parameters
        ----------
        index : int
            Position of the input receiving this contribution.
        inputs : tuple of np.ndarray
            Saved input arrays, treated as read-only.
        output, gradient : np.ndarray
            Saved result and arriving gradient, both read-only.
        attributes : dict of str to object
            Forward options; _op gives the operation name.

        Returns
        -------
        np.ndarray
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
            return np.broadcast_to(incoming, data.shape)
        if operation == "mean":
            if count:
                return np.broadcast_to(incoming / count, data.shape)
            return np.broadcast_to(incoming, data.shape) / count
        expanded = output.reshape(shape)
        if operation in {"max", "min"}:
            winners = (data == expanded).astype(output.dtype)
            total = winners.sum(axis=axes, keepdims=True)
            return incoming * winners / total
        safe = np.where(expanded == 0, 1, expanded)
        divisor = max(count - attributes.get("ddof", 0), 0)
        centered = data - data.mean(axis=axes, keepdims=True)
        derivative = centered / (divisor * safe)
        return incoming * np.where(expanded == 0, 0, derivative)

    def _shape_backward(
        self,
        index: int,
        inputs: tuple[np.ndarray, ...],
        output: np.ndarray,
        gradient: np.ndarray,
        attributes: dict[str, Any],
    ) -> np.ndarray:
        """Undo rearrangement, indexing, joining, or branch selection.

        Parameters
        ----------
        index : int
            Position of the input receiving this contribution.
        inputs : tuple of np.ndarray
            Saved input arrays, treated as read-only.
        output, gradient : np.ndarray
            Saved result and arriving gradient, both read-only.
        attributes : dict of str to object
            Forward options; _op gives the operation name.

        Returns
        -------
        np.ndarray
            Contribution before the engine sums broadcast dimensions.
            The result may be a view; the engine owns gradient copies.
        """
        operation = attributes["_op"]
        if operation == "reshape":
            order = attributes.get("order", "C")
            if order == "A":
                order = "F" if inputs[0].flags.f_contiguous else "C"
            return np.reshape(gradient, inputs[0].shape, order=order)
        if operation == "transpose":
            axes = attributes.get("axes")
            axes = (
                tuple(reversed(range(inputs[0].ndim)))
                if axes is None
                else axes
            )
            axes = tuple(axis % inputs[0].ndim for axis in axes)
            return gradient.transpose(
                tuple(axes.index(i) for i in range(len(axes)))
            )
        if operation == "slice":
            return self.scatter_add(
                gradient, inputs[0].shape, attributes["key"]
            )
        if operation == "where":
            return np.where(
                inputs[0],
                gradient if index == 1 else 0,
                gradient if index == 2 else 0,
            )
        axis, offsets = attributes["axis"], attributes["offsets"]
        key = [slice(None)] * gradient.ndim
        key[axis] = slice(offsets[index], offsets[index + 1])
        return gradient[tuple(key)]

    def _matmul_backward(
        self,
        index: int,
        inputs: tuple[np.ndarray, ...],
        output: np.ndarray,
        gradient: np.ndarray,
        attributes: dict[str, Any],
    ) -> np.ndarray:
        """Calculate matrix-product gradients using native views and products.

        Parameters
        ----------
        index : int
            Position of the input receiving this contribution.
        inputs : tuple of np.ndarray
            Saved input arrays, treated as read-only.
        output, gradient : np.ndarray
            Saved result and arriving gradient, both read-only.
        attributes : dict of str to object
            Forward options; _op gives the operation name.

        Returns
        -------
        np.ndarray
            Contribution including any batch dimensions to sum in the engine.
            The result may be a view; the engine owns gradient copies.
        """
        left, right = inputs
        a = left[None, :] if left.ndim == 1 else left
        b = right[:, None] if right.ndim == 1 else right
        if left.ndim == 1 and right.ndim == 1:
            incoming = gradient.reshape(1, 1)
        elif left.ndim == 1:
            incoming = np.expand_dims(gradient, -2)
        elif right.ndim == 1:
            incoming = np.expand_dims(gradient, -1)
        else:
            incoming = gradient
        contribution = (
            incoming @ b.swapaxes(-1, -2)
            if index == 0
            else a.swapaxes(-1, -2) @ incoming
        )
        if inputs[index].ndim == 1:
            contribution = np.squeeze(
                contribution, axis=-2 if index == 0 else -1
            )
        return contribution

    def _normalized_backward(
        self,
        index: int,
        inputs: tuple[np.ndarray, ...],
        output: np.ndarray,
        gradient: np.ndarray,
        attributes: dict[str, Any],
    ) -> np.ndarray:
        """Calculate softmax or log-softmax derivatives directly.

        Parameters
        ----------
        index : int
            Position of the input receiving this contribution.
        inputs : tuple of np.ndarray
            Saved input arrays, treated as read-only.
        output, gradient : np.ndarray
            Saved result and arriving gradient, both read-only.
        attributes : dict of str to object
            Forward options; _op gives the operation name.

        Returns
        -------
        np.ndarray
            Input-shaped contribution along the saved normalization axes.
            The result may be a view; the engine owns gradient copies.
        """
        axes = attributes["axis"]
        if attributes["_op"] == "log_softmax":
            return gradient - np.exp(output) * gradient.sum(
                axis=axes, keepdims=True
            )
        weighted = gradient * output
        return output * (gradient - weighted.sum(axis=axes, keepdims=True))

    def array(self, value: Any, dtype: DType, copy: bool = True) -> np.ndarray:
        """Create independent storage with the requested dtype.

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
        numpy.ndarray
            Backend array with the requested dtype. copy=True makes independent
            storage; copy=False may reuse a compatible native input.
        """
        return (
            np.array(value, dtype=dtype.value)
            if copy
            else np.asarray(value, dtype=dtype.value)
        )

    def shape(self, data: np.ndarray) -> tuple[int, ...]:
        """Return array shape as a Python tuple.

        Parameters
        ----------
        data : np.ndarray
            Array stored by this backend.

        Returns
        -------
        tuple of int
            Array shape; () for a scalar.
        """
        return tuple(data.shape)

    def dtype(self, data: np.ndarray) -> DType:
        """Read the array's dtype.

        Parameters
        ----------
        data : np.ndarray
            Array stored by this backend.

        Returns
        -------
        DType
            Portable dtype corresponding to the actual backend array type.
        """
        kind = self._dtypes.get(data.dtype)
        return kind if kind is not None else as_dtype(data.dtype)

    def copy(self, data: np.ndarray) -> np.ndarray:
        """Copy scalar or array storage independently.

        Parameters
        ----------
        data : np.ndarray
            Array stored by this backend.

        Returns
        -------
        numpy.ndarray
            Independent backend array with identical shape, dtype, and values,
            and no PyTorch gradient tracking connection.

        Notes
        -----
        The copy preserves C or Fortran memory order. Gradient snapshots must
        retain this layout to invert a forward reshape with order="A"
        correctly.
        """
        return np.asarray(data).copy(order="K")

    def assign(self, destination: Any, source: Any) -> None:
        """Write into the original buffer without changing its metadata.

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
        destination[...] = source

    def to_numpy(self, data: np.ndarray) -> Any:
        """Expose the existing writable NumPy buffer for compatibility.

        Parameters
        ----------
        data : np.ndarray
            Array stored by this backend.

        Returns
        -------
        numpy.ndarray
            Writable CPU NumPy view sharing the backend array storage. This
            conversion path may import NumPy.
        """
        return data

    def to_list(self, data: np.ndarray) -> Any:
        """Export Python host values for an explicit backend transfer.

        Parameters
        ----------
        data : np.ndarray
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
        return self.kernels.get(operation)

    def setitem(self, data: np.ndarray, key: Any, value: Any) -> None:
        """Assign selected array values without exporting the buffer.

        Parameters
        ----------
        data : np.ndarray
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

    def slice(self, data: np.ndarray, key: Any) -> np.ndarray:
        """Select values without sharing writable storage with the operand.

        Parameters
        ----------
        data : np.ndarray
            Array stored by this backend.
        key : object
            Index, slice, or tuple accepted by the backend.

        Returns
        -------
        numpy.ndarray
            Selected values copied into independent array storage; the input
            and output cannot be edited through each other.
        """
        return np.asarray(data[key]).copy()

    def reshape(
        self,
        data: np.ndarray,
        newshape: int | tuple[int, ...],
        order: str = "C",
        like: np.ndarray | None = None,
    ) -> np.ndarray:
        """Preserve explicit traversal order without NumPy's removed keyword.

        Parameters
        ----------
        data : np.ndarray
            Array stored by this backend.
        newshape : int or tuple[int, ...]
            Output dimensions; one dimension may be -1 to infer its size.
        order : str, optional
            Traversal order: C for row-major, F for column-major, A for native
            order.
        like : numpy.ndarray or None, optional
            Original forward buffer whose layout resolves order A during
            backward. Only its layout is inspected; its numerical values are
            not used.

        Returns
        -------
        numpy.ndarray
            Independent backend array with the requested dimensions and
            traversal order.
        """
        if order == "A" and like is not None:
            order = "F" if like.flags.f_contiguous else "C"

        return np.reshape(data, newshape, order=order).copy()

    def transpose(
        self, data: np.ndarray, axes: tuple[int, ...] | None = None
    ) -> np.ndarray:
        """Permute values into independent output storage.

        Parameters
        ----------
        data : np.ndarray
            Array stored by this backend.
        axes : tuple[int, ...] or None, optional
            Axis permutation; None reverses all dimensions.

        Returns
        -------
        numpy.ndarray
            Independent backend array with the requested axis permutation; None
            reverses all axes.
        """
        return np.transpose(data, axes).copy()

    def broadcast_to(
        self, data: np.ndarray, shape: tuple[int, ...]
    ) -> np.ndarray:
        """Materialize the broadcast result for safe writable conversion.

        Parameters
        ----------
        data : np.ndarray
            Array stored by this backend.
        shape : tuple[int, ...]
            Requested backend array dimensions.

        Returns
        -------
        numpy.ndarray
            Materialized, writable buffer with the target shape; broadcast
            positions do not alias the input.
        """
        return np.broadcast_to(data, shape).copy()

    def scatter_add(
        self, gradient: np.ndarray, shape: tuple[int, ...], key: Any
    ) -> np.ndarray:
        """Accumulate repeated-index contributions into an input-shaped buffer.

        Parameters
        ----------
        gradient : np.ndarray
            Gradient arriving from the result.
        shape : tuple[int, ...]
            Requested backend array dimensions.
        key : object
            Index, slice, or tuple accepted by the backend.

        Returns
        -------
        numpy.ndarray
            Zero-initialized input-shaped buffer with all selected gradients
            added. Repeated indices contribute repeatedly.
        """
        output: np.ndarray = np.zeros(shape, dtype=gradient.dtype)
        np.add.at(output, key, gradient)
        return output

    def uniform(
        self,
        shape: tuple[int, ...],
        low: float = 0,
        high: float = 1,
        dtype: str = "float32",
    ) -> np.ndarray:
        """Sample using NumPy's seed-compatible uniform generator.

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
        numpy.ndarray
            Backend array of uniform samples in [low, high), in the requested
            dimensions and dtype.
        """
        return np.asarray(np.random.uniform(low, high, shape), dtype=dtype)

    def normal(
        self, shape: tuple[int, ...], dtype: str = "float32"
    ) -> np.ndarray:
        """Sample using NumPy's seed-compatible normal generator.

        Parameters
        ----------
        shape : tuple[int, ...]
            Requested backend array dimensions.
        dtype : str, optional
            Number type, such as "float32".

        Returns
        -------
        numpy.ndarray
            Backend array of independent standard normal samples in the
            requested dimensions and dtype.
        """
        return np.asarray(np.random.standard_normal(shape), dtype=dtype)

    def concatenate(self, *data: np.ndarray, axis: int = 0) -> np.ndarray:
        """Join backend arrays along one existing dimension.

        Parameters
        ----------
        *data : np.ndarray
            Arrays with matching shapes outside axis.
        axis : int, optional
            Dimension to join.

        Returns
        -------
        np.ndarray
            Joined array in separate storage.
        """
        return np.concatenate(data, axis=axis)


def create_backend() -> NumPyBackend:
    """Create this backend when first requested.

    Returns
    -------
    NumPyBackend
        New backend instance with dtype mappings and kernel lookup table
        initialized. Selection caches this instance when first requested.
    """
    return NumPyBackend()
