"""NumPy-owned CPU storage and optional SciPy numerical kernels."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy.special import expit, log_softmax, softmax

from toydiff.dtypes import DType, as_dtype


class NumPyBackend:
    """Reference eager backend; NumPy and SciPy stay inside this adapter."""

    name = "numpy"

    def __init__(self) -> None:
        """Bind native kernels once rather than branching in public operations."""
        self._dtypes: dict[np.dtype, DType] = {
            np.dtype(kind.value): kind for kind in DType
        }
        names = (
            "add multiply divide power negative exp log sin cos tan tanh "
            "absolute sign maximum minimum equal greater greater_equal less "
            "less_equal where sum mean max min std reshape transpose "
            "broadcast_to matmul full empty"
        ).split()
        self.kernels: dict[str, Callable[..., Any]] = {
            name: getattr(np, name) for name in names
        }
        self.kernels.update(
            sigmoid=expit,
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
        """Create independent storage with the requested portable dtype.

        Parameters
        ----------
        value : object
            Tensor, array-like, or scalar values accepted by the owning
            backend.
        dtype : DType
            Portable scalar type of the native input or requested output.
        copy : bool, optional
            Create independent storage when True; otherwise reuse it when
            possible.

        Returns
        -------
        numpy.ndarray
            Native buffer with the requested dtype. copy=True makes
            independent storage; copy=False may reuse a compatible native
            input.
        """
        return (
            np.array(value, dtype=dtype.value)
            if copy
            else np.asarray(value, dtype=dtype.value)
        )

    def shape(self, data: np.ndarray) -> tuple[int, ...]:
        """Return native dimensions as a Python tuple.

        Parameters
        ----------
        data : np.ndarray
            Native buffer owned by this adapter.

        Returns
        -------
        tuple of int
            Native dimensions as Python integers, with () for scalar
            storage.
        """
        return tuple(data.shape)

    def dtype(self, data: np.ndarray) -> DType:
        """Translate native metadata into a portable dtype.

        Parameters
        ----------
        data : np.ndarray
            Native buffer owned by this adapter.

        Returns
        -------
        DType
            Portable dtype corresponding to the actual native buffer type.
        """
        kind = self._dtypes.get(data.dtype)
        return kind if kind is not None else as_dtype(data.dtype)

    def copy(self, data: np.ndarray) -> np.ndarray:
        """Copy scalar or array storage independently.

        Parameters
        ----------
        data : np.ndarray
            Native buffer owned by this adapter.

        Returns
        -------
        numpy.ndarray
            Independent native buffer with identical shape, dtype, and
            values, and no native autograd connection.

        Notes
        -----
        The copy preserves C or Fortran memory order. Gradient snapshots must
        retain this layout to invert a forward reshape with order="A" correctly.
        """
        return np.asarray(data).copy(order="K")

    def equal(self, left: Any, right: Any) -> bool:
        """Detect value, shape, or dtype changes, including NaN-containing data.

        Parameters
        ----------
        left : object
            Native operand buffer on this adapter; no host conversion is
            performed.
        right : object
            Native operand buffer on this adapter; no host conversion is
            performed.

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
            Existing native buffer to update in place.
        source : object
            Native values with shape and dtype compatible with the destination.

        Returns
        -------
        None
            Copies source values into destination storage without replacing
            its native buffer.
        """
        destination[...] = source

    def to_numpy(self, data: np.ndarray) -> Any:
        """Expose the existing writable NumPy buffer for compatibility.

        Parameters
        ----------
        data : np.ndarray
            Native buffer owned by this adapter.

        Returns
        -------
        numpy.ndarray
            Writable CPU NumPy view sharing the native buffer storage. This
            explicit interoperability path may import NumPy.
        """
        return data

    def to_list(self, data: np.ndarray) -> Any:
        """Export Python host values for an explicit backend transfer.

        Parameters
        ----------
        data : np.ndarray
            Native buffer owned by this adapter.

        Returns
        -------
        bool, int, float, or list
            Python scalar or nested lists with the native buffer values;
            edits to exported lists do not alter storage.
        """
        return data.tolist()

    def lookup(
        self, operation: str, dtype: DType, attributes: dict[str, Any]
    ) -> Callable[..., Any] | None:
        """Look up native support without converting data to another backend.

        Parameters
        ----------
        operation : str
            Logical operation name used to select a kernel and gradient rule.
        dtype : DType
            Portable scalar type of the native input or requested output.
        attributes : dict of str to object
            Operation-specific options such as axes, shapes, or indices.

        Returns
        -------
        callable or None
            Native callable, or None when this adapter does not provide the
            requested operation. The engine decides whether a decomposition
            exists.
        """
        return self.kernels.get(operation)

    def setitem(self, data: np.ndarray, key: Any, value: Any) -> None:
        """Assign selected native values without exporting the buffer.

        Parameters
        ----------
        data : np.ndarray
            Native buffer owned by this adapter.
        key : object
            Index, slice, or tuple of indices supported by the owning backend.
        value : object
            Tensor, array-like, or scalar values accepted by the owning
            backend.

        Returns
        -------
        None
            Writes values into the selected native buffer positions.
        """
        data[key] = value

    def slice(self, data: np.ndarray, key: Any) -> np.ndarray:
        """Select values without sharing writable storage with the operand.

        Parameters
        ----------
        data : np.ndarray
            Native buffer owned by this adapter.
        key : object
            Index, slice, or tuple of indices supported by the owning backend.

        Returns
        -------
        numpy.ndarray
            Selected values copied into independent native storage; the
            input and output cannot be edited through each other.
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
            Native buffer owned by this adapter.
        newshape : int or tuple[int, ...]
            Output dimensions; one dimension may be -1 to infer its size.
        order : str, optional
            Traversal order: C for row-major, F for column-major, A for native
            order.
        like : numpy.ndarray or None, optional
            Original forward buffer whose layout resolves order A during backward.
            Only its layout is inspected; its numerical values are not used.

        Returns
        -------
        numpy.ndarray
            Independent native buffer with the requested dimensions and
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
            Native buffer owned by this adapter.
        axes : tuple[int, ...] or None, optional
            Axis permutation; None reverses all dimensions.

        Returns
        -------
        numpy.ndarray
            Independent native buffer with the requested axis permutation;
            None reverses all axes.
        """
        return np.transpose(data, axes).copy()

    def broadcast_to(
        self, data: np.ndarray, shape: tuple[int, ...]
    ) -> np.ndarray:
        """Materialize the broadcast result for safe writable interoperability.

        Parameters
        ----------
        data : np.ndarray
            Native buffer owned by this adapter.
        shape : tuple[int, ...]
            Requested native buffer dimensions.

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
            Native output sensitivity to scatter into the input shape.
        shape : tuple[int, ...]
            Requested native buffer dimensions.
        key : object
            Index, slice, or tuple of indices supported by the owning backend.

        Returns
        -------
        numpy.ndarray
            Zero-initialized input-shaped buffer with all selected
            sensitivities added. Repeated indices contribute repeatedly.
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
            Requested native buffer dimensions.
        low : float, optional
            Inclusive lower bound of the uniform distribution.
        high : float, optional
            Exclusive upper bound of the uniform distribution.
        dtype : str, optional
            Portable scalar type of the native input or requested output.

        Returns
        -------
        numpy.ndarray
            Native buffer of uniform samples in [low, high), in the
            requested dimensions and dtype.
        """
        return np.asarray(np.random.uniform(low, high, shape), dtype=dtype)

    def normal(
        self, shape: tuple[int, ...], dtype: str = "float32"
    ) -> np.ndarray:
        """Sample using NumPy's seed-compatible normal generator.

        Parameters
        ----------
        shape : tuple[int, ...]
            Requested native buffer dimensions.
        dtype : str, optional
            Portable scalar type of the native input or requested output.

        Returns
        -------
        numpy.ndarray
            Native buffer of independent standard normal samples in the
            requested dimensions and dtype.
        """
        return np.asarray(np.random.standard_normal(shape), dtype=dtype)


def create_backend() -> NumPyBackend:
    """Create the reference backend lazily.

    Returns
    -------
    NumPyBackend
        New adapter instance with native dtype mappings and kernel
        lookup table initialized. Selection caches this instance when
        first requested.
    """
    return NumPyBackend()
