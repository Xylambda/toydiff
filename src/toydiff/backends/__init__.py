"""Choose where arrays are stored and how operations run.

A backend supplies array operations. toydiff keeps the calculation history and
finds gradients. See Backend for the methods an implementation needs.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from importlib import import_module
from typing import Any, Callable, Iterator, Protocol, runtime_checkable

from toydiff.dtypes import DType

_DEFAULT: ContextVar[str | Backend] = ContextVar(
    "toydiff_backend", default="numpy"
)
_BACKENDS: dict[str, Backend] = {}


REQUIRED_PRIMITIVES: frozenset[str] = frozenset(
    "add multiply divide power negative absolute sign exp log sin cos tan "
    "tanh equal greater greater_equal less less_equal where maximum minimum "
    "sum max min matmul reshape transpose broadcast_to concatenate slice "
    "setitem scatter_add full empty uniform normal".split()
)
_STORAGE_METHODS = (
    "array",
    "shape",
    "dtype",
    "copy",
    "assign",
    "to_numpy",
    "to_list",
    "lookup",
)


def _validate_backend(backend: Backend) -> Backend:
    """Reject an incomplete adapter before it can store tensor values.

    Parameters
    ----------
    backend : Backend
        Adapter to inspect without executing its numerical functions.

    Returns
    -------
    Backend
        The same adapter when its storage methods and primitives are callable.

    Raises
    ------
    TypeError
        If a required method or primitive is absent or not callable.
    """
    missing = [
        name
        for name in _STORAGE_METHODS
        if not callable(getattr(backend, name, None))
    ]
    kernels = getattr(backend, "kernels", None)
    if not isinstance(kernels, Mapping):
        missing.append("kernels mapping")
        kernels = {}
    missing.extend(
        name
        for name in sorted(REQUIRED_PRIMITIVES)
        if not callable(kernels.get(name))
    )
    if missing:
        name = getattr(backend, "name", type(backend).__name__)
        raise TypeError(
            f"Backend {name!r} is missing required callables: "
            + ", ".join(missing)
        )
    if not isinstance(getattr(backend, "name", None), str):
        raise TypeError("Backend name must be a string")
    backward = getattr(backend, "backward_kernels", {})
    if not isinstance(backward, Mapping) or any(
        not callable(kernel) for kernel in backward.values()
    ):
        raise TypeError("Backend backward_kernels must map names to callables")
    return backend


@runtime_checkable
class Backend(Protocol):
    """Methods an array backend must provide.

    Attributes
    ----------
    name : str
        Backend label shown in tensor descriptions and error messages.
    kernels : mapping of str to callable
        Direct numerical functions, including every REQUIRED_PRIMITIVES name.
        An optional backward_kernels mapping supplies array-level derivatives;
        omitted derivative entries use shared formulas.

    Notes
    -----
    The engine uses these methods instead of inspecting array elements. Create
    separate storage when copying, keep it when assigning, and return None from
    lookup when an operation is not provided.
    """

    name: str
    kernels: Mapping[str, Callable[..., Any]]

    def array(self, value: Any, dtype: DType, copy: bool = True) -> Any:
        """Create backend storage from Python values or an existing array.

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
        object
            Backend array with the requested dtype. copy=True makes independent
            storage; copy=False may reuse a compatible native input.
        """
        ...

    def shape(self, data: Any) -> tuple[int, ...]:
        """Return dimensions without transferring numerical data.

        Parameters
        ----------
        data : object
            Array stored by this backend.

        Returns
        -------
        tuple of int
            Array shape; () for a scalar.
        """
        ...

    def dtype(self, data: Any) -> DType:
        """Read the array's number type without copying its values.

        Parameters
        ----------
        data : object
            Array stored by this backend.

        Returns
        -------
        DType
            Portable dtype corresponding to the actual backend array type.
        """
        ...

    def copy(self, data: Any) -> Any:
        """Return an independent backend array.

        Parameters
        ----------
        data : object
            Array stored by this backend.

        Returns
        -------
        object
            Independent backend array with identical shape, dtype, and values,
            and no gradient history recorded by the backend library.
        """
        ...

    def assign(self, destination: Any, source: Any) -> None:
        """Copy values into existing compatible storage.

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
        ...

    def to_numpy(self, data: Any) -> Any:
        """Convert stored values to a NumPy array.

        Parameters
        ----------
        data : object
            Array stored by this backend.

        Returns
        -------
        numpy.ndarray
            CPU NumPy array. It may share storage with data; callers that need
            isolation must copy first. This conversion may import NumPy.
        """
        ...

    def to_list(self, data: Any) -> Any:
        """Export Python values without requiring NumPy.

        Parameters
        ----------
        data : object
            Array stored by this backend.

        Returns
        -------
        bool, int, float, or list
            Python scalar or nested lists with the backend array values; edits
            to exported lists do not alter storage.
        """
        ...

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
        ...


def register_backend(name: str, backend: Backend) -> None:
    """Register a backend under a name.

    Parameters
    ----------
    name : str
        Unique name used to select this registered backend.
    backend : Backend
        Backend storing the input and result arrays.

    Returns
    -------
    None
        Adds the backend to the process-local backend registry under name.

    Raises
    ------
    TypeError
        If any required storage method or primitive is missing or noncallable.
    ValueError
        If name is already registered.
    """
    _validate_backend(backend)

    if name in _BACKENDS:
        raise ValueError(f"Backend {name!r} is already registered")

    _BACKENDS[name] = backend


def get_backend(backend: str | Backend | None = None) -> Backend:
    """Find the chosen backend.

    Parameters
    ----------
    backend : str or Backend or None, optional
        Backend name or object; None uses the current choice.

    Returns
    -------
    Backend
        Resolved storage backend.
    """
    backend = _DEFAULT.get() if backend is None else backend

    if not isinstance(backend, str):
        return _validate_backend(backend)

    if backend not in _BACKENDS:
        if backend not in {"numpy", "torch"}:
            raise ValueError(f"Unknown backend: {backend!r}")

        module = import_module(f"toydiff.backends.{backend}")
        register_backend(backend, module.create_backend())

    return _validate_backend(_BACKENDS[backend])


@contextmanager
def use_backend(backend: str | Backend) -> Iterator[None]:
    """Select a factory default within this context without moving old tensors.

    Parameters
    ----------
    backend : str or Backend
        Backend or registered name to use for factories within the context.

    Yields
    ------
    None
        Control inside the context with the selected factory default active.

    Notes
    -----
    The old choice returns on exit, including after an error. Nested contexts
    restore the enclosing choice. Existing tensors stay put.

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
