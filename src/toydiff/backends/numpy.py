"""Store arrays and run operations with NumPy and SciPy."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy.special import expit, log_softmax, softmax

from toydiff.dtypes import DType, as_dtype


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

    def equal(self, left: Any, right: Any) -> bool:
        """Detect value, shape, or dtype changes, including NaN-containing data.

        Parameters
        ----------
        left : object
            Array stored by this backend.
        right : object
            Array stored by this backend.

        Returns
        -------
        bool
            True only when shape, dtype, and values match exactly; matching
            NaNs count as equal.

        Notes
        -----
        Positive and negative zero are distinguished because their signs can
        affect division and other later computations. Matching NaNs are treated
        as unchanged, irrespective of their payload or sign.
        """
        return bool(
            left.shape == right.shape
            and left.dtype == right.dtype
            and np.array_equal(left, right, equal_nan=True)
            and (
                left.dtype.kind != "f"
                or np.all(
                    (left != 0) | (np.signbit(left) == np.signbit(right))
                )
            )
        )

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
