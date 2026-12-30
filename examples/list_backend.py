"""A teaching backend for finite float64 scalars and vectors.

Run python examples/list_backend.py to calculate a mean and its gradients.
Only explicit numpy() conversion imports NumPy; arithmetic uses Python lists.
This example omits matrices, other dtypes, and most operations on purpose.
"""

from dataclasses import dataclass
from functools import partial
from math import copysign, isfinite, prod
from operator import add, mul, truediv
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
    """

    values: list[float]
    shape: tuple[int, ...]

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
    No inheritance is needed. Registration checks for the methods listed by
    toydiff.backends.Backend. The example supports only finite float64 values.
    """

    name = "python-list"

    def array(self, value: Any, dtype: DType, copy: bool = True) -> _Buffer:
        """Create storage from a Python scalar, flat list, or existing buffer.

        Parameters
        ----------
        value : number, list, tuple, or _Buffer
            Values to store.
        dtype : DType
            Must be float64 for this example.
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
        if dtype != DType.float64:
            raise TypeError("The teaching backend only supports float64")
        if isinstance(value, _Buffer):
            return self.copy(value) if copy else value
        if isinstance(value, (list, tuple)):
            return _Buffer([float(v) for v in value], (len(value),))
        return _Buffer([float(value)], ())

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
        """Report the only number type this backend supports.

        Parameters
        ----------
        data : _Buffer
            Stored values; their type was checked at creation.

        Returns
        -------
        DType
            float64.
        """
        return DType.float64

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
        return _Buffer(data.values.copy(), data.shape)

    def equal(self, left: _Buffer, right: _Buffer) -> bool:
        """Compare finite values, shape, and the signs of zeros.

        Parameters
        ----------
        left, right : _Buffer
            Arrays to compare.

        Returns
        -------
        bool
            Whether the supported values match exactly.
        """
        return left.shape == right.shape and all(
            a == b and (a != 0 or copysign(1, a) == copysign(1, b))
            for a, b in zip(left.values, right.values)
        )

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

        return np.array(data.values, dtype="float64").reshape(data.shape)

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
            Function to run, or None for a missing operation or dtype.

        Notes
        -----
        partial fills in the arithmetic function. The returned function still
        waits for its two arrays. There is deliberately no native mean here.
        """
        if dtype != DType.float64:
            return None
        functions = {
            "add": partial(self._binary, add),
            "multiply": partial(self._binary, mul),
            "divide": partial(self._binary, truediv),
            "sum": self.sum,
            "full": self.full,
            "reshape": self.reshape,
            "broadcast_to": self.broadcast_to,
        }
        return functions.get(operation)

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
        if left.shape == right.shape:
            shape = left.shape
        elif not left.shape:
            shape = right.shape
        elif not right.shape:
            shape = left.shape
        elif left.shape == (1,):
            shape = right.shape
        elif right.shape == (1,):
            shape = left.shape
        else:
            raise ValueError("Vector lengths must match or be one")
        a = self.broadcast_to(left, shape)
        b = self.broadcast_to(right, shape)
        return _Buffer(
            [function(x, y) for x, y in zip(a.values, b.values)], shape
        )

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
        return _Buffer(data.values.copy(), shape)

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
            return _Buffer(data.values * prod(shape), shape)
        raise ValueError("Cannot repeat these values to the requested shape")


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
