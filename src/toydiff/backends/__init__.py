"""Lazy backend selection and the eager CPU storage contract.

Backends own buffers and kernels. The engine owns shapes, dtype promotion,
operation meanings, and first-order derivatives. Kernels never record their
own autograd graph. Missing kernels return None from lookup; kernel errors
propagate rather than silently selecting another implementation.

NumPy conversion is explicit interoperability. Its legacy writable views
remain supported, so graph nodes retain snapshots for mutation detection.
Mixed-backend operations require an explicit transfer with to_backend.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from importlib import import_module
from typing import Any, Callable, Iterator, Protocol, runtime_checkable

from toydiff.dtypes import DType

_DEFAULT: ContextVar[str | Backend] = ContextVar(
    "toydiff_backend", default="numpy"
)
_BACKENDS: dict[str, Backend] = {}


@runtime_checkable
class Backend(Protocol):
    """Small storage and kernel interface implemented without inheritance.

    Attributes
    ----------
    name : str
        Adapter label shown in tensor descriptions and error messages.

    Notes
    -----
    Buffers are opaque to the engine: only this interface inspects them.
    Arrays are independent copies on construction; assign preserves storage.
    Shapes are tuples of Python integers and dtypes are portable DType values.
    Lookup may reject a dtype or attribute combination by returning None.
    """

    name: str

    def array(self, value: Any, dtype: DType, copy: bool = True) -> Any:
        """Copy host values or a native buffer into owned storage.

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
        object
            Native buffer with the requested dtype. copy=True makes
            independent storage; copy=False may reuse a compatible native
            input.
        """
        ...

    def shape(self, data: Any) -> tuple[int, ...]:
        """Return dimensions without transferring numerical data.

        Parameters
        ----------
        data : object
            Opaque native buffer owned by the selected backend.

        Returns
        -------
        tuple of int
            Native dimensions as Python integers, with () for scalar
            storage.
        """
        ...

    def dtype(self, data: Any) -> DType:
        """Return a portable scalar type without exporting the buffer.

        Parameters
        ----------
        data : object
            Opaque native buffer owned by the selected backend.

        Returns
        -------
        DType
            Portable dtype corresponding to the actual native buffer type.
        """
        ...

    def copy(self, data: Any) -> Any:
        """Return an independent native buffer.

        Parameters
        ----------
        data : object
            Opaque native buffer owned by the selected backend.

        Returns
        -------
        object
            Independent native buffer with identical shape, dtype, and
            values, and no native autograd connection.
        """
        ...

    def equal(self, left: Any, right: Any) -> bool:
        """Compare values exactly, treating matching NaNs as equal.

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
        ...

    def assign(self, destination: Any, source: Any) -> None:
        """Copy values into existing compatible storage.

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
        ...

    def to_numpy(self, data: Any) -> Any:
        """Explicitly expose a legacy writable NumPy view on CPU storage.

        Parameters
        ----------
        data : object
            Opaque native buffer owned by the selected backend.

        Returns
        -------
        numpy.ndarray
            Writable CPU NumPy view sharing the native buffer storage. This
            explicit interoperability path may import NumPy.
        """
        ...

    def to_list(self, data: Any) -> Any:
        """Explicitly export host values without requiring NumPy.

        Parameters
        ----------
        data : object
            Opaque native buffer owned by the selected backend.

        Returns
        -------
        bool, int, float, or list
            Python scalar or nested lists with the native buffer values;
            edits to exported lists do not alter storage.
        """
        ...

    def lookup(
        self, operation: str, dtype: DType, attributes: dict[str, Any]
    ) -> Callable[..., Any] | None:
        """Return a native callable, or None to request decomposition.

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
        ...


def register_backend(name: str, backend: Backend) -> None:
    """Register an adapter, including one supplied by a native extension.

    Parameters
    ----------
    name : str
        Unique name used to select this registered backend.
    backend : Backend
        Adapter that owns every input and output buffer.

    Returns
    -------
    None
        Adds the adapter to the process-local backend registry under
        name.

    Raises
    ------
    TypeError
        If the adapter does not implement the storage contract.
    ValueError
        If name is already registered.
    """
    if not isinstance(backend, Backend):
        raise TypeError(
            "Backend adapter does not implement the storage contract"
        )

    if name in _BACKENDS:
        raise ValueError(f"Backend {name!r} is already registered")

    _BACKENDS[name] = backend


def get_backend(backend: str | Backend | None = None) -> Backend:
    """Resolve an adapter only when a tensor is created or explicitly moved.

    Parameters
    ----------
    backend : str or Backend or None, optional
        Adapter or registered name; None uses the current factory default.

    Returns
    -------
    Backend
        Resolved storage adapter.
    """
    backend = _DEFAULT.get() if backend is None else backend

    if not isinstance(backend, str):
        if not isinstance(backend, Backend):
            raise TypeError(
                "Backend adapter does not implement the storage contract"
            )
        return backend

    if backend not in _BACKENDS:
        if backend not in {"numpy", "torch"}:
            raise ValueError(f"Unknown backend: {backend!r}")

        module = import_module(f"toydiff.backends.{backend}")
        _BACKENDS[backend] = module.create_backend()

    return _BACKENDS[backend]


@contextmanager
def use_backend(backend: str | Backend) -> Iterator[None]:
    """Select a factory default within this context without moving old tensors.

    Parameters
    ----------
    backend : str or Backend
        Adapter or registered name to use for factories within the context.

    Yields
    ------
    None
        Control inside the context with the selected factory default active.

    Notes
    -----
    The factory default is local to this execution context and is restored
    on exit, including when the body raises an exception. Nested contexts
    restore the enclosing selection. Tensors already created retain their
    original adapter; this context never moves their storage.

    Examples
    --------
    >>> from toydiff import Tensor
    >>> with use_backend("numpy"):
    ...     x = Tensor([1.0])
    >>> x.backend.name
    'numpy'
    """
    token = _DEFAULT.set(get_backend(backend))

    try:
        yield
    finally:
        _DEFAULT.reset(token)
