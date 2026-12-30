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

    def equal(self, left: Any, right: Any) -> bool:
        """Compare values and metadata using only PyTorch primitives.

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
        if left.shape != right.shape or left.dtype != right.dtype:
            return False

        matching = (
            torch.all(
                (left != 0) | (torch.signbit(left) == torch.signbit(right))
            )
            if left.is_floating_point()
            else True
        )
        return bool(matching) and bool(
            torch.all(
                (left == right) | (torch.isnan(left) & torch.isnan(right))
            )
        )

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
        return self.kernels.get(operation)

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
