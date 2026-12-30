"""One native-or-composed dispatch path, independent of array implementations.

Decompositions call required raw kernels, not Tensor operations, so a logical
operation records exactly one engine gradient rule. Dependencies point only
toward simpler operations. Kernel errors propagate unchanged.
"""

from __future__ import annotations

from math import prod
from typing import Any, Callable

from toydiff.backends import Backend
from toydiff.dtypes import DType, as_dtype


def execute(
    backend: Backend, operation: str, *data: Any, **attributes: Any
) -> Any:
    """Run native support or the shared decomposition for an operation.

    Parameters
    ----------
    backend : Backend
        Adapter that owns every input and output buffer.
    operation : str
        Logical operation name used to select a kernel and gradient rule.
    *data : object
        Opaque native input buffers owned by the selected backend.
    **attributes : object
        Operation-specific options such as axes, shapes, or indices.

    Returns
    -------
    object
        Native output buffer owned by backend. Only Toydiff dispatch
        wraps this result in a Tensor or records gradient state.

    Raises
    ------
    NotImplementedError
        If neither a native kernel nor a shared decomposition is available.

    Notes
    -----
    A missing lookup result requests the registered shared decomposition.
    If neither exists, execution raises NotImplementedError. An exception
    from an available native kernel propagates unchanged; it does not cause
    a fallback or a backend transfer. Factory calls without input buffers
    must supply dtype in their attributes.

    Mean, standard deviation, sigmoid, and normalization use float32 working
    buffers for float16 inputs, then cast outputs back to float16. This
    prevents sample counts or intermediate sums from overflowing half
    precision. Empty softmax and log-softmax inputs return independent
    empty buffers without attempting an undefined maximum reduction.

    Examples
    --------
    >>> from toydiff.backends import get_backend
    >>> backend = get_backend("numpy")
    >>> data = backend.array([1.0, 3.0], DType.float32)
    >>> backend.to_list(execute(backend, "mean", data, axis=(0,)))
    2.0
    """
    dtype: DType = (
        backend.dtype(data[0]) if data else as_dtype(attributes["dtype"])
    )

    if dtype == DType.float16 and operation in {
        "mean",
        "std",
        "sigmoid",
        "softmax",
        "log_softmax",
    }:
        work = backend.array(data[0], DType.float32, copy=False)
        output = execute(backend, operation, work, **attributes)
        return backend.array(output, dtype, copy=False)
    if operation in {"softmax", "log_softmax"} and 0 in backend.shape(data[0]):
        return backend.copy(data[0])

    kernel = backend.lookup(operation, dtype, attributes)

    if kernel is None:
        decomposition = _DECOMPOSITIONS.get(operation)

        if decomposition is None:
            raise NotImplementedError(
                f"{backend.name} does not implement primitive {operation!r}"
            )

        return decomposition(backend, *data, **attributes)

    return kernel(*data, **attributes)


def _constant(backend: Backend, data: Any, value: float | int) -> Any:
    """Create a scalar in the calculation's dtype on the same backend.

    Parameters
    ----------
    backend : Backend
        Adapter that owns every input and output buffer.
    data : object
        Opaque native buffer owned by the selected backend.
    value : float or int
        Scalar value to create in the buffer dtype.

    Returns
    -------
    object
        Scalar native buffer in the same dtype as data, allocated on
        the same backend.
    """
    return backend.array(value, backend.dtype(data))


def _subtract(backend: Backend, left: Any, right: Any) -> Any:
    """Compose subtraction from addition and negation.

    Parameters
    ----------
    backend : Backend
        Adapter that owns every input and output buffer.
    left : object
        Native operand buffer on this adapter; no host conversion is performed.
    right : object
        Native operand buffer on this adapter; no host conversion is performed.

    Returns
    -------
    object
        Native elementwise difference with the broadcast shape of left
        and right.
    """
    return execute(backend, "add", left, execute(backend, "negative", right))


def _mean(
    backend: Backend,
    data: Any,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> Any:
    r"""Reduce a sum using the exact selected sample count.

    Parameters
    ----------
    backend : Backend
        Adapter that owns every input and output buffer.
    data : object
        Opaque native buffer owned by the selected backend.
    axis : int or tuple[int, ...] or None, optional
        Axes to reduce or normalize; None selects all axes.
    keepdims : bool, optional
        Keep reduced axes as dimensions of size one.

    Returns
    -------
    object
        Native mean buffer with the selected axes removed, or retained
        as singleton dimensions when keepdims is true.

    Notes
    -----
    .. math::

        \mu = \frac{1}{N}\sum_{i=1}^{N}x_i

    Here N is the product of reduced dimension sizes.
    """
    shape = backend.shape(data)
    axes = tuple(range(len(shape))) if axis is None else axis
    count = prod(shape[index] for index in axes)
    total = execute(backend, "sum", data, axis=axes, keepdims=keepdims)
    return execute(backend, "divide", total, _constant(backend, total, count))


def _std(
    backend: Backend,
    data: Any,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
    ddof: int = 0,
) -> Any:
    r"""Compose corrected standard deviation without changing its logical VJP.

    Parameters
    ----------
    backend : Backend
        Adapter that owns every input and output buffer.
    data : object
        Opaque native buffer owned by the selected backend.
    axis : int or tuple[int, ...] or None, optional
        Axes to reduce or normalize; None selects all axes.
    keepdims : bool, optional
        Keep reduced axes as dimensions of size one.
    ddof : int, optional
        Correction subtracted from the sample count in the variance divisor.

    Returns
    -------
    object
        Native corrected-standard-deviation buffer, following the
        reduction shape selected by axis and keepdims.

    Notes
    -----
    .. math::

        s = \sqrt{\frac{\sum_i (x_i-\mu)^2}{\max(N-\mathrm{ddof},0)}}
    """
    shape = backend.shape(data)
    axes = tuple(range(len(shape))) if axis is None else axis
    count = prod(shape[index] for index in axes)
    center = execute(
        backend,
        "subtract",
        data,
        execute(backend, "mean", data, axis=axes, keepdims=True),
    )
    squared = execute(backend, "multiply", center, center)
    total = execute(backend, "sum", squared, axis=axes, keepdims=keepdims)
    variance = execute(
        backend,
        "divide",
        total,
        _constant(backend, total, max(count - ddof, 0)),
    )
    return execute(
        backend, "power", variance, _constant(backend, variance, 0.5)
    )


def _sigmoid(backend: Backend, data: Any) -> Any:
    r"""Use a nonpositive exponential argument on both sign branches.

    Parameters
    ----------
    backend : Backend
        Adapter that owns every input and output buffer.
    data : object
        Opaque native buffer owned by the selected backend.

    Returns
    -------
    object
        Native probabilities with the input shape, evaluated without a
        positive exponential argument for finite inputs.

    Notes
    -----
    .. math::

        z=e^{-|x|},\qquad
        \sigma(x)=\begin{cases}(1+z)^{-1}&x\geq0\\z/(1+z)&x<0\end{cases}
    """
    zero, one = _constant(backend, data, 0), _constant(backend, data, 1)
    absolute = execute(backend, "absolute", data)
    decay = execute(backend, "exp", execute(backend, "negative", absolute))
    denominator = execute(backend, "add", one, decay)
    positive = execute(backend, "divide", one, denominator)
    negative = execute(backend, "divide", decay, denominator)
    return execute(
        backend,
        "where",
        execute(backend, "greater_equal", data, zero),
        positive,
        negative,
    )


def _normalized(
    backend: Backend,
    data: Any,
    axis: int | tuple[int, ...] | None,
    logarithmic: bool,
) -> Any:
    """Shift scores before exponentiation, preserving normalization axes.

    Parameters
    ----------
    backend : Backend
        Adapter that owns every input and output buffer.
    data : object
        Opaque native buffer owned by the selected backend.
    axis : int or tuple[int, ...] or None
        Axes to reduce or normalize; None selects all axes.
    logarithmic : bool
        Return log probabilities when True, probabilities otherwise.

    Returns
    -------
    object
        Native probabilities or log probabilities with the input shape;
        normalization groups are defined by axis.

    Notes
    -----
    Subtracting the largest score makes every exponential argument
    nonpositive for finite inputs, reducing overflow risk. Reductions retain
    singleton axes so the group maximum and denominator broadcast over the
    input. The logarithmic branch works directly with shifted scores and
    log of the denominator, avoiding log of underflowed probabilities.
    """
    maximum = execute(backend, "max", data, axis=axis, keepdims=True)
    shifted = execute(backend, "subtract", data, maximum)
    numerator = execute(backend, "exp", shifted)
    denominator = execute(backend, "sum", numerator, axis=axis, keepdims=True)

    if logarithmic:
        return execute(
            backend, "subtract", shifted, execute(backend, "log", denominator)
        )

    return execute(backend, "divide", numerator, denominator)


def _softmax(
    backend: Backend, data: Any, axis: int | tuple[int, ...] | None = None
) -> Any:
    """Compose stable probabilities from extrema, exponentials, and a sum.

    Parameters
    ----------
    backend : Backend
        Adapter that owns every input and output buffer.
    data : object
        Opaque native buffer owned by the selected backend.
    axis : int or tuple[int, ...] or None, optional
        Axes to reduce or normalize; None selects all axes.

    Returns
    -------
    object
        Native normalized probabilities with the input shape, using the
        stable shared decomposition.
    """
    return _normalized(backend, data, axis, logarithmic=False)


def _log_softmax(
    backend: Backend, data: Any, axis: int | tuple[int, ...] | None = None
) -> Any:
    """Compose stable log probabilities without logging underflowed values.

    Parameters
    ----------
    backend : Backend
        Adapter that owns every input and output buffer.
    data : object
        Opaque native buffer owned by the selected backend.
    axis : int or tuple[int, ...] or None, optional
        Axes to reduce or normalize; None selects all axes.

    Returns
    -------
    object
        Native log probabilities with the input shape, computed without
        taking logarithms of rounded probabilities.
    """
    return _normalized(backend, data, axis, logarithmic=True)


_DECOMPOSITIONS: dict[str, Callable[..., Any]] = {
    "subtract": _subtract,
    "mean": _mean,
    "std": _std,
    "sigmoid": _sigmoid,
    "softmax": _softmax,
    "log_softmax": _log_softmax,
}
