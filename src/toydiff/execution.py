"""Run backend functions or combine simpler operations.

These functions work on backend arrays. The operation layer handles Tensor
objects and saves the derivative rules.
"""

from __future__ import annotations

from math import prod
from numbers import Integral
from typing import Any, Callable

from toydiff.backends import Backend
from toydiff.dtypes import DType, as_dtype


def execute(
    backend: Backend, operation: str, *data: Any, **attributes: Any
) -> Any:
    """Call the backend, or use simpler operations when needed.

    Parameters
    ----------
    backend : Backend
        Backend storing the input and result arrays.
    operation : str
        Operation name, such as "add".
    *data : object
        Input arrays stored by the backend.
    **attributes : object
        Options such as axes, shapes, or indices.

    Returns
    -------
    object
        Backend array containing the result.

    Raises
    ------
    NotImplementedError
        If neither a backend function nor a simpler calculation is available.

    Notes
    -----
    Use the backend function if it exists. Otherwise, try a calculation built
    from simpler operations. Errors from a function are passed on.

    Float16 means, standard deviations, sigmoid, and softmax use float32 for
    intermediate values to avoid overflow. Results return to float16. Empty
    softmax inputs stay empty.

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
        Backend storing the input and result arrays.
    data : object
        Array stored by this backend.
    value : float or int
        Scalar value to create in the buffer dtype.

    Returns
    -------
    object
        Scalar backend array in the same dtype as data, allocated on the same
        backend.
    """
    return backend.array(value, backend.dtype(data))


def _subtract(backend: Backend, left: Any, right: Any) -> Any:
    """Subtract by adding the negative of the second input.

    Parameters
    ----------
    backend : Backend
        Backend storing the input and result arrays.
    left : object
        Array stored by this backend.
    right : object
        Array stored by this backend.

    Returns
    -------
    object
        Native elementwise difference with the broadcast shape of left and
        right.
    """
    return execute(backend, "add", left, execute(backend, "negative", right))


def _mean(
    backend: Backend,
    data: Any,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> Any:
    r"""Calculate a mean by dividing a sum by its number of values.

    Parameters
    ----------
    backend : Backend
        Backend storing the input and result arrays.
    data : object
        Array stored by this backend.
    axis : int or tuple[int, ...] or None, optional
        Dimensions to combine; None selects all.
    keepdims : bool, optional
        Keep combined dimensions with length one.

    Returns
    -------
    object
        Mean values in backend storage. Summed dimensions disappear unless
        keepdims is true, in which case their length becomes one.

    Notes
    -----
    .. math::

        \mu = \frac{1}{N}\sum_{i=1}^{N}x_i

    Here N is the product of reduced dimension sizes.
    """
    shape = backend.shape(data)
    if isinstance(axis, Integral):
        axis = (int(axis),)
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
    r"""Calculate standard deviation using simpler operations.

    Parameters
    ----------
    backend : Backend
        Backend storing the input and result arrays.
    data : object
        Array stored by this backend.
    axis : int or tuple[int, ...] or None, optional
        Dimensions to combine; None selects all.
    keepdims : bool, optional
        Keep combined dimensions with length one.
    ddof : int, optional
        Correction subtracted from the sample count in the variance divisor.

    Returns
    -------
    object
        Standard deviation in backend storage. Its shape follows axis and
        keepdims, just as a sum does.

    Notes
    -----
    .. math::

        s = \sqrt{\frac{\sum_i (x_i-\mu)^2}{\max(N-\mathrm{ddof},0)}}
    """
    shape = backend.shape(data)
    if isinstance(axis, Integral):
        axis = (int(axis),)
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
    r"""Calculate sigmoid without overflowing the exponential.

    Parameters
    ----------
    backend : Backend
        Backend storing the input and result arrays.
    data : object
        Array stored by this backend.

    Returns
    -------
    object
        Native probabilities with the input shape, evaluated without a positive
        exponential argument for finite inputs.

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
    """Subtract the largest score before taking exponentials.

    Parameters
    ----------
    backend : Backend
        Backend storing the input and result arrays.
    data : object
        Array stored by this backend.
    axis : int or tuple[int, ...] or None
        Dimensions to combine; None selects all.
    logarithmic : bool
        Return log probabilities when True, probabilities otherwise.

    Returns
    -------
    object
        Native probabilities or log probabilities with the input shape; groups
        are defined by axis.

    Notes
    -----
    Subtract the largest score before taking exponentials to avoid overflow.
    Keep the combined axes so division can repeat their values over the input.
    The log form avoids taking log of tiny probabilities.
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
    """Turn scores into probabilities without overflowing.

    Parameters
    ----------
    backend : Backend
        Backend storing the input and result arrays.
    data : object
        Array stored by this backend.
    axis : int or tuple[int, ...] or None, optional
        Dimensions to combine; None selects all.

    Returns
    -------
    object
        Native normalized probabilities with the input shape, using the stable
        shared calculation from simpler operations.
    """
    return _normalized(backend, data, axis, logarithmic=False)


def _log_softmax(
    backend: Backend, data: Any, axis: int | tuple[int, ...] | None = None
) -> Any:
    """Calculate log probabilities without taking the log of rounded zeros.

    Parameters
    ----------
    backend : Backend
        Backend storing the input and result arrays.
    data : object
        Array stored by this backend.
    axis : int or tuple[int, ...] or None, optional
        Dimensions to combine; None selects all.

    Returns
    -------
    object
        Native log probabilities with the input shape, computed without taking
        logarithms of rounded probabilities.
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
