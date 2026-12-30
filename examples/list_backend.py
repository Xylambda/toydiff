"""A teaching backend for finite float64 scalars and vectors.

Run python examples/list_backend.py to calculate a mean and its gradients.
Only explicit numpy() conversion imports NumPy; arithmetic uses Python lists.
Every required primitive is present; shapes are limited to scalars and vectors.
Only float64 numbers and boolean masks are supported.
"""

import math
import operator
from dataclasses import dataclass
from functools import partial
from math import isfinite, prod
from operator import add, mul, truediv
from random import Random
from typing import Any, Callable

import toydiff as tdf
from toydiff.dtypes import DType, as_dtype


@dataclass
class _Buffer:
    """Store values separately from the shape that describes them.

    Parameters
    ----------
    values : list of float
        Finite numbers in storage order.
    shape : tuple of int
        Empty for a scalar, or one length for a vector.
    kind : DType, optional
        float64 for numerical values or bool for comparison masks.
    """

    values: list[float]
    shape: tuple[int, ...]
    kind: DType = DType.float64

    def __post_init__(self) -> None:
        """Reject storage that this small backend cannot represent.

        Returns
        -------
        None
            Keep a valid scalar or vector.

        Raises
        ------
        NotImplementedError
            If shape has more than one dimension.
        ValueError
            If shape and values disagree, or a number is not finite.
        """
        if len(self.shape) > 1:
            raise NotImplementedError(
                "The teaching backend only supports vectors"
            )
        if any(n < 0 for n in self.shape) or prod(self.shape) != len(
            self.values
        ):
            raise ValueError("Shape and number of values differ")
        if not all(isfinite(v) for v in self.values):
            raise ValueError("The teaching backend requires finite values")


class ListBackend:
    """Perform a small set of operations on Python lists.

    Attributes
    ----------
    name : str
        Label used in tensor descriptions and errors.

    Notes
    -----
    No inheritance is needed. Registration checks storage methods and all
    required primitive entries. Shapes remain limited to scalars and vectors;
    float64 values must be finite. Boolean arrays support comparisons.
    """

    name = "python-list"

    def __init__(self) -> None:
        """Provide every primitive for finite float64 scalars and vectors."""
        self.random = Random(0)
        binary = {
            "add": add,
            "multiply": mul,
            "divide": truediv,
            "power": operator.pow,
            "maximum": max,
            "minimum": min,
            "equal": operator.eq,
            "greater": operator.gt,
            "greater_equal": operator.ge,
            "less": operator.lt,
            "less_equal": operator.le,
        }
        unary = {
            "negative": operator.neg,
            "absolute": abs,
            "sign": lambda x: float((x > 0) - (x < 0)),
            **{
                name: getattr(math, name)
                for name in ("exp", "log", "sin", "cos", "tan", "tanh")
            },
        }
        self.kernels = {
            name: partial(self._binary, function)
            for name, function in binary.items()
        }
        self.kernels.update(
            {
                name: partial(self._unary, function)
                for name, function in unary.items()
            }
        )
        for name in (
            "sum",
            "full",
            "empty",
            "reshape",
            "broadcast_to",
            "transpose",
            "concatenate",
            "matmul",
            "setitem",
            "uniform",
            "normal",
        ):
            self.kernels[name] = getattr(self, name)
        self.kernels.update(
            max=partial(self._reduce, max),
            min=partial(self._reduce, min),
            where=self.where,
            slice=self.slice,
            scatter_add=self.scatter_add,
        )

    def array(self, value: Any, dtype: DType, copy: bool = True) -> _Buffer:
        """Create storage from a Python scalar, flat list, or existing buffer.

        Parameters
        ----------
        value : number, list, tuple, or _Buffer
            Values to store.
        dtype : DType
            Must be float64 or bool for this example.
        copy : bool, optional
            Whether an existing buffer needs a separate copy.

        Returns
        -------
        _Buffer
            Scalar or vector storage.

        Raises
        ------
        TypeError
            If dtype is unsupported or values are not scalar numbers.
        """
        if dtype not in {DType.float64, DType.bool}:
            raise TypeError(
                "The teaching backend only supports float64 and bool"
            )
        if isinstance(value, _Buffer):
            if value.kind == dtype:
                return self.copy(value) if copy else value
            return _Buffer(
                [
                    bool(v) if dtype == DType.bool else float(v)
                    for v in value.values
                ],
                value.shape,
                dtype,
            )
        convert = bool if dtype == DType.bool else float
        if isinstance(value, (list, tuple)):
            return _Buffer([convert(v) for v in value], (len(value),), dtype)
        return _Buffer([convert(value)], (), dtype)

    def shape(self, data: _Buffer) -> tuple[int, ...]:
        """Read the array shape without reading each value.

        Parameters
        ----------
        data : _Buffer
            Stored values.

        Returns
        -------
        tuple of int
            Shape attached to the storage.
        """
        return data.shape

    def dtype(self, data: _Buffer) -> DType:
        """Read the stored number type.

        Parameters
        ----------
        data : _Buffer
            Stored values; their type was checked at creation.

        Returns
        -------
        DType
            float64 or bool.
        """
        return data.kind

    def copy(self, data: _Buffer) -> _Buffer:
        """Make storage whose values can be edited independently.

        Parameters
        ----------
        data : _Buffer
            Source storage.

        Returns
        -------
        _Buffer
            Separate values with the same shape.
        """
        return _Buffer(data.values.copy(), data.shape, data.kind)

    def assign(self, destination: _Buffer, source: _Buffer) -> None:
        """Update an array without replacing its list.

        Parameters
        ----------
        destination, source : _Buffer
            Same-shaped arrays; the engine checks the shape before this call.

        Returns
        -------
        None
            Replace the destination values in place.
        """
        destination.values[:] = source.values

    def to_list(self, data: _Buffer) -> float | list[float]:
        """Give the caller ordinary Python values.

        Parameters
        ----------
        data : _Buffer
            Source array.

        Returns
        -------
        float or list of float
            Scalar value or independent vector list.
        """
        return data.values.copy() if data.shape else data.values[0]

    def to_numpy(self, data: _Buffer) -> Any:
        """Convert values when the caller explicitly requests a NumPy array.

        Parameters
        ----------
        data : _Buffer
            Source array.

        Returns
        -------
        numpy.ndarray
            Independent float64 array with the stored shape.
        """
        import numpy as np

        return np.array(data.values, dtype=data.kind.value).reshape(data.shape)

    def lookup(
        self, operation: str, dtype: DType, attributes: dict
    ) -> Callable | None:
        """Find one supported operation without running it yet.

        Parameters
        ----------
        operation : str
            Name requested by the engine.
        dtype : DType
            Input or requested output dtype.
        attributes : dict
            Options such as axis or shape, passed to the returned function.

        Returns
        -------
        callable or None
            Function to run, or None for a missing optional operation.

        Notes
        -----
        partial fills in the arithmetic function. The returned function still
        waits for its two arrays. There is deliberately no native mean here. All required primitives are
        registered once in __init__.
        """
        return self.kernels.get(operation)

    def _common_shape(self, *shapes: tuple[int, ...]) -> tuple[int, ...]:
        """Find a shared scalar or vector shape without doing arithmetic.

        Parameters
        ----------
        *shapes : tuple of int
            Scalar or vector dimensions to combine.

        Returns
        -------
        tuple of int
            Broadcast shape; incompatible vector lengths raise ValueError.
        """
        vectors = [shape[0] for shape in shapes if shape]
        if not vectors:
            return ()
        length = next((n for n in vectors if n != 1), 1)
        if any(n not in (1, length) for n in vectors):
            raise ValueError("Vector lengths must match or be one")
        return (length,)

    def _binary(
        self, function: Callable, left: _Buffer, right: _Buffer
    ) -> _Buffer:
        """Repeat compatible inputs, then calculate each pair of values.

        Parameters
        ----------
        function : callable
            Arithmetic on two Python numbers.
        left, right : _Buffer
            Scalars or vectors to combine.

        Returns
        -------
        _Buffer
            New array with the shared shape.

        Raises
        ------
        ValueError
            If vector lengths cannot work together.
        """
        shape = self._common_shape(left.shape, right.shape)
        a = self.broadcast_to(left, shape)
        b = self.broadcast_to(right, shape)
        values = [function(x, y) for x, y in zip(a.values, b.values)]
        kind = (
            DType.bool
            if function
            in {
                operator.eq,
                operator.gt,
                operator.ge,
                operator.lt,
                operator.le,
            }
            else left.kind
        )
        return _Buffer(values, shape, kind)

    def sum(
        self, data: _Buffer, axis: tuple | None = None, keepdims: bool = False
    ) -> _Buffer:
        """Add vector values, or copy a scalar or an empty axis selection.

        Parameters
        ----------
        data : _Buffer
            Array to sum.
        axis : tuple or None, optional
            None or (0,) sums a vector; () combines no dimensions.
        keepdims : bool, optional
            Keep the combined dimension with length one.

        Returns
        -------
        _Buffer
            Sum or independent unchanged values.

        Raises
        ------
        ValueError
            If an axis is outside this backend's supported range.
        """
        if axis == ():
            return self.copy(data)
        if axis not in (None, (0,)):
            raise ValueError("Only axis zero is supported")
        return _Buffer(
            [sum(data.values, 0.0)], (1,) if keepdims and data.shape else ()
        )

    def full(
        self, shape: tuple[int, ...], fill_value: float, dtype: str
    ) -> _Buffer:
        """Fill new storage with a repeated value.

        Parameters
        ----------
        shape : tuple of int
            Requested scalar or vector shape.
        fill_value : float
            Value for every element.
        dtype : str
            Must name float64.

        Returns
        -------
        _Buffer
            New values on this backend.
        """
        return self.array(
            _Buffer([float(fill_value)] * prod(shape), shape), as_dtype(dtype)
        )

    def reshape(
        self,
        data: _Buffer,
        newshape: int | tuple,
        order: str = "C",
        like: _Buffer | None = None,
    ) -> _Buffer:
        """Change between supported scalar and vector shapes.

        Parameters
        ----------
        data : _Buffer
            Source values.
        newshape : int or tuple
            Target shape; (-1,) infers the vector length.
        order : {'C', 'F', 'A'}, optional
            Orders are equivalent for scalars and vectors.
        like : _Buffer or None, optional
            Accepted for the common reshape interface; no layout is needed.

        Returns
        -------
        _Buffer
            Separate values with the requested shape.

        Raises
        ------
        ValueError
            If order is unsupported or the element count changes.
        """
        if order not in {"C", "F", "A"}:
            raise ValueError("Unsupported reshape order")
        shape = (newshape,) if isinstance(newshape, int) else tuple(newshape)
        if shape == (-1,):
            shape = (len(data.values),)
        return _Buffer(data.values.copy(), shape, data.kind)

    def broadcast_to(self, data: _Buffer, shape: tuple[int, ...]) -> _Buffer:
        """Repeat one value to fill a vector.

        Parameters
        ----------
        data : _Buffer
            Scalar or vector source.
        shape : tuple of int
            Target shape.

        Returns
        -------
        _Buffer
            Separate values of the requested shape.

        Raises
        ------
        ValueError
            If the source cannot be repeated to the target shape.
        """
        if data.shape == shape:
            return self.copy(data)
        if shape and len(data.values) == 1:
            return _Buffer(data.values * prod(shape), shape, data.kind)
        raise ValueError("Cannot repeat these values to the requested shape")

    def _unary(self, function: Callable, data: _Buffer) -> _Buffer:
        """Apply function to each stored value.

        Parameters
        ----------
        function : callable
            One-number Python function.
        data : _Buffer
            Finite scalar or vector.

        Returns
        -------
        _Buffer
            New values with the original shape and dtype.
        """
        return _Buffer(
            [function(v) for v in data.values], data.shape, data.kind
        )

    def _reduce(
        self,
        function: Callable,
        data: _Buffer,
        axis: tuple | None = None,
        keepdims: bool = False,
    ) -> _Buffer:
        """Select an extreme from a vector, or copy unchanged dimensions.

        Parameters
        ----------
        function : callable
            Python min or max.
        data : _Buffer
            Input scalar or vector.
        axis : tuple or None, optional
            Empty for no reduction; otherwise select the vector dimension.
        keepdims : bool, optional
            Keep a reduced vector dimension with length one.

        Returns
        -------
        _Buffer
            Extreme value, with the selected reduction shape.
        """
        if axis == ():
            return self.copy(data)
        if axis not in (None, (0,), 0):
            raise ValueError("Only axis zero is supported")
        return _Buffer(
            [function(data.values)],
            (1,) if keepdims and data.shape else (),
            data.kind,
        )

    def transpose(self, data: _Buffer, axes: tuple | None = None) -> _Buffer:
        """Copy a scalar or vector after checking the permutation.

        Parameters
        ----------
        data : _Buffer
            Source values.
        axes : tuple or None, optional
            Identity permutation for the supported rank.

        Returns
        -------
        _Buffer
            Independent unchanged values; vectors have no axes to exchange.
        """
        if axes not in (None, tuple(range(len(data.shape)))):
            raise ValueError("Invalid scalar or vector permutation")
        return self.copy(data)

    def concatenate(self, *data: _Buffer, axis: int = 0) -> _Buffer:
        """Join vectors along their only dimension.

        Parameters
        ----------
        *data : _Buffer
            Vectors to join.
        axis : int, optional
            Must be zero.

        Returns
        -------
        _Buffer
            Independent vector containing all input values.
        """
        if axis != 0 or any(len(d.shape) != 1 for d in data):
            raise ValueError("Only vector concatenation is supported")
        values = [v for d in data for v in d.values]
        return _Buffer(values, (len(values),), data[0].kind)

    def matmul(self, left: _Buffer, right: _Buffer) -> _Buffer:
        """Calculate a dot product of two equal-length vectors.

        Parameters
        ----------
        left, right : _Buffer
            Vector operands. This example does not store matrices.

        Returns
        -------
        _Buffer
            Scalar dot product.
        """
        if len(left.shape) != 1 or left.shape != right.shape:
            raise ValueError("Dot products need equal-length vectors")
        return _Buffer(
            [sum((a * b for a, b in zip(left.values, right.values)), 0.0)], ()
        )

    def where(
        self, condition: _Buffer, left: _Buffer, right: _Buffer
    ) -> _Buffer:
        """Choose vector values using a boolean scalar or vector.

        Parameters
        ----------
        condition : _Buffer
            Boolean choices.
        left, right : _Buffer
            Values selected for true and false positions.

        Returns
        -------
        _Buffer
            New values with the shared broadcast shape.
        """
        shape = self._common_shape(condition.shape, left.shape, right.shape)
        condition = self.broadcast_to(condition, shape)
        left, right = self.broadcast_to(left, shape), self.broadcast_to(
            right, shape
        )
        return _Buffer(
            [
                a if flag else b
                for flag, a, b in zip(
                    condition.values, left.values, right.values
                )
            ],
            shape,
            left.kind,
        )

    def slice(self, data: _Buffer, key: Any) -> _Buffer:
        """Read scalar, slice, integer-list, or boolean-list positions.

        Parameters
        ----------
        data : _Buffer
            Source vector.
        key : object
            One-dimensional Python indexing selection.

        Returns
        -------
        _Buffer
            Independent selected values.
        """
        indices = self._indices(len(data.values), key)
        if isinstance(indices, int):
            return _Buffer([data.values[indices]], (), data.kind)
        return _Buffer(
            [data.values[i] for i in indices], (len(indices),), data.kind
        )

    def _indices(self, length: int, key: Any) -> int | list[int]:
        """Translate a one-dimensional index into positions.

        Parameters
        ----------
        length : int
            Vector length.
        key : object
            Integer, slice, list, tuple of one index, or stored index array.

        Returns
        -------
        int or list of int
            Selected positions; integers retain scalar selection.
        """
        if isinstance(key, tuple):
            (key,) = key
        if isinstance(key, _Buffer):
            key = key.values
        if isinstance(key, list):
            if key and all(isinstance(v, bool) for v in key):
                if len(key) != length:
                    raise IndexError("Boolean index length differs")
                return [i for i, flag in enumerate(key) if flag]
            return [list(range(length))[i] for i in key]
        return list(range(length))[key]

    def setitem(self, data: _Buffer, key: Any, value: _Buffer) -> None:
        """Write selected positions without replacing storage.

        Parameters
        ----------
        data : _Buffer
            Destination vector.
        key : object
            Supported one-dimensional selection.
        value : _Buffer
            Scalar or matching vector values.

        Returns
        -------
        None
            Update each selected position.
        """
        indices = self._indices(len(data.values), key)
        indices = [indices] if isinstance(indices, int) else indices
        values = self.broadcast_to(value, (len(indices),)).values
        for i, v in zip(indices, values):
            data.values[i] = v

    def scatter_add(
        self, gradient: _Buffer, shape: tuple[int, ...], key: Any
    ) -> _Buffer:
        """Add selected gradients, counting repeated indices each time.

        Parameters
        ----------
        gradient : _Buffer
            Selected gradient values.
        shape : tuple of int
            Original vector shape.
        key : object
            Original selection.

        Returns
        -------
        _Buffer
            Zero-filled vector with contributions added at selected positions.
        """
        result = self.full(shape, 0, gradient.kind)
        indices = self._indices(len(result.values), key)
        indices = [indices] if isinstance(indices, int) else indices
        for i, v in zip(indices, gradient.values):
            result.values[i] += v
        return result

    def empty(self, shape: tuple[int, ...], dtype: str) -> _Buffer:
        """Allocate zero-filled storage; empty contents are otherwise unspecified.

        Parameters
        ----------
        shape : tuple of int
            Scalar or vector shape.
        dtype : str
            Supported dtype.

        Returns
        -------
        _Buffer
            Independent storage.
        """
        return self.full(shape, 0, dtype)

    def uniform(
        self,
        shape: tuple[int, ...],
        low: float = 0,
        high: float = 1,
        dtype: str = "float64",
    ) -> _Buffer:
        """Draw from this backend's own uniform generator.

        Parameters
        ----------
        shape : tuple of int
            Scalar or vector shape.
        low, high : float, optional
            Lower and upper bounds.
        dtype : str, optional
            Supported output dtype.

        Returns
        -------
        _Buffer
            Independent samples from Python's random generator.
        """
        return self.array(
            _Buffer(
                [
                    low + (high - low) * self.random.random()
                    for _ in range(prod(shape))
                ],
                shape,
            ),
            as_dtype(dtype),
        )

    def normal(
        self, shape: tuple[int, ...], dtype: str = "float64"
    ) -> _Buffer:
        """Draw standard normal values from this backend's generator.

        Parameters
        ----------
        shape : tuple of int
            Scalar or vector shape.
        dtype : str, optional
            Supported output dtype.

        Returns
        -------
        _Buffer
            Independent normal samples.
        """
        return self.array(
            _Buffer(
                [self.random.gauss(0, 1) for _ in range(prod(shape))], shape
            ),
            as_dtype(dtype),
        )


def main() -> None:
    """Register the backend, calculate a mean, and check its derivatives.

    Returns
    -------
    None
        Print the result and gradients from Python-list storage.
    """
    backend = ListBackend()
    tdf.register_backend("python-list", backend)
    with tdf.use_backend("python-list"):
        x = tdf.Tensor([2.0, 3.0], dtype="float64", track_gradient=True)
        result = (x * x).mean()
        result.backward()
        print(f"Backend: {x.backend.name}")
        print(f"Mean of squares: {result.tolist()}")
        print(f"Gradients: {x.gradient.tolist()}")


if __name__ == "__main__":
    main()
