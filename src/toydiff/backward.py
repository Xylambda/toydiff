"""Calculate derivative contributions on backend arrays, without Tensor objects.

Each rule receives the input position, saved arrays, output, arriving gradient,
and forward options. It returns one contribution before broadcast dimensions
are summed. The engine owns mutation checks and gradient accumulation.
"""

from functools import partial
from math import prod
from typing import Any, Callable

from toydiff.backends import Backend
from toydiff.execution import _constant, execute

BackwardKernel = Callable[
    [int, tuple[Any, ...], Any, Any, dict[str, Any]], Any
]


def sum_to_shape(backend: Backend, data: Any, shape: tuple[int, ...]) -> Any:
    """Add contributions where forward repeated an input.

    Parameters
    ----------
    backend : Backend
        Array owner.
    data : object
        Gradient contribution before undoing broadcasting.
    shape : tuple of int
        Original input shape.

    Returns
    -------
    object
        Contribution with exactly the original shape.
    """
    current = backend.shape(data)
    if current == shape:
        return data
    run = partial(execute, backend)
    leading = len(current) - len(shape)
    axes = tuple(range(leading)) + tuple(
        leading + i
        for i, size in enumerate(shape)
        if size == 1 and current[leading + i] != 1
    )
    if axes:
        data = run("sum", data, axis=axes, keepdims=True)
    return run("reshape", data, newshape=shape)


def _restore(
    backend: Backend,
    data: Any,
    shape: tuple[int, ...],
    axes: tuple[int, ...],
    keepdims: bool,
) -> Any:
    """Put reduced dimensions back before repeating a gradient.

    Parameters
    ----------
    backend : Backend
        Array owner.
    data : object
        Reduced values.
    shape : tuple of int
        Original input dimensions.
    axes : tuple of int
        Dimensions combined in forward.
    keepdims : bool
        Whether those dimensions already have length one.

    Returns
    -------
    object
        Values repeated across the original shape.
    """
    if not keepdims:
        restored = tuple(1 if i in axes else n for i, n in enumerate(shape))
        data = execute(backend, "reshape", data, newshape=restored)
    return execute(backend, "broadcast_to", data, shape=shape)


def execute_backward(
    backend: Backend,
    operation: str,
    index: int,
    inputs: tuple[Any, ...],
    output: Any,
    gradient: Any,
    attributes: dict[str, Any],
) -> Any:
    """Use a backend derivative when supplied, otherwise the shared formula.

    Parameters
    ----------
    backend : Backend
        Owner of every supplied array.
    operation : str
        Forward operation name.
    index : int
        Input whose contribution is requested.
    inputs : tuple of object
        Saved input arrays, promoted to the calculation dtype when needed.
    output : object
        Saved forward result.
    gradient : object
        Gradient arriving from the result.
    attributes : dict of str to object
        Forward options. Arrays and options must be treated as read-only.

    Returns
    -------
    object
        Gradient contribution before summing broadcast dimensions.

    Notes
    -----
    Backend errors propagate. Neither route may edit the supplied arrays or
    invoke another library's autograd. The engine handles working precision.
    """
    kernel: BackwardKernel | None = getattr(
        backend, "backward_kernels", {}
    ).get(operation)
    if kernel is not None:
        return kernel(index, inputs, output, gradient, attributes)
    return BACKWARD_RULES[operation](
        backend, index, inputs, output, gradient, attributes
    )


def _elementwise(
    backend: Backend,
    index: int,
    inputs: tuple[Any, ...],
    output: Any,
    gradient: Any,
    attrs: dict[str, Any],
) -> Any:
    """Apply an arithmetic or one-value derivative.

    Parameters
    ----------
    backend : Backend
        Array owner.
    index : int
        Input position.
    inputs : tuple of object
        Saved input arrays.
    output, gradient : object
        Saved result and arriving gradient.
    attrs : dict of str to object
        Forward options; _op gives the operation name.

    Returns
    -------
    object
        Local gradient contribution, using only array operations.
    """
    run = partial(execute, backend)
    constant = partial(_constant, backend, output)
    operation = attrs["_op"]
    x = inputs[0]
    if operation in {"add", "copy", "broadcast_to"}:
        return gradient

    if operation in {"negative", "subtract"}:
        return (
            gradient
            if operation == "subtract" and index == 0
            else run("negative", gradient)
        )

    if operation == "multiply":
        return run("multiply", gradient, inputs[1 - index])

    if operation == "divide":
        if index == 0:
            return run("divide", gradient, inputs[1])
        numerator = run("multiply", run("negative", gradient), x)
        return run("divide", numerator, run("multiply", inputs[1], inputs[1]))

    if operation == "exp":
        derivative = output

    elif operation == "log":
        return run("divide", gradient, x)

    elif operation == "sin":
        derivative = run("cos", x)

    elif operation == "cos":
        derivative = run("negative", run("sin", x))

    elif operation == "tan":
        cosine = run("cos", x)
        derivative = run(
            "divide", constant(1), run("multiply", cosine, cosine)
        )

    elif operation == "tanh":
        derivative = run(
            "subtract", constant(1), run("multiply", output, output)
        )

    elif operation == "sigmoid":
        derivative = run(
            "multiply", output, run("subtract", constant(1), output)
        )

    elif operation == "absolute":
        derivative = run("sign", x)

    else:
        derivative = constant(0)

    return run("multiply", gradient, derivative)


def _power(
    backend: Backend,
    index: int,
    inputs: tuple[Any, ...],
    output: Any,
    gradient: Any,
    attrs: dict[str, Any],
) -> Any:
    """Differentiate powers, preserving zero and negative-base conventions.

    Parameters
    ----------
    backend : Backend
        Array owner.
    index : int
        Zero for the base; one for the exponent.
    inputs : tuple of object
        Base and exponent arrays.
    output, gradient : object
        Saved powers and arriving gradient.
    attrs : dict of str to object
        Forward options.

    Returns
    -------
    object
        Requested derivative contribution, including defined NaN cases.
    """
    run = partial(execute, backend)
    constant = partial(_constant, backend, output)
    base, exponent = inputs
    zero, one = constant(0), constant(1)
    if index == 0:
        safe = run("where", run("equal", exponent, zero), one, base)
        power = run("power", safe, run("subtract", exponent, one))
        return run("multiply", run("multiply", gradient, exponent), power)
    positive = run("greater", base, zero)
    safe = run("where", positive, base, one)
    derivative = run(
        "multiply", run("where", positive, output, zero), run("log", safe)
    )
    at_zero = run(
        "where", run("less", exponent, zero), constant(float("-inf")), zero
    )
    at_zero = run(
        "where",
        run("equal", exponent, exponent),
        at_zero,
        constant(float("nan")),
    )
    derivative = run("where", run("equal", base, zero), at_zero, derivative)
    derivative = run(
        "where", run("less", base, zero), constant(float("nan")), derivative
    )
    derivative = run(
        "where", run("equal", base, base), derivative, constant(float("nan"))
    )
    return run("multiply", gradient, derivative)


def _extreme(
    backend: Backend,
    index: int,
    inputs: tuple[Any, ...],
    output: Any,
    gradient: Any,
    attrs: dict[str, Any],
) -> Any:
    """Send gradients to winners, splitting ties and preserving NaN rules.

    Parameters
    ----------
    backend : Backend
        Array owner.
    index : int
        Input position.
    inputs : tuple of object
        Compared arrays.
    output, gradient : object
        Saved result and arriving gradient.
    attrs : dict of str to object
        Forward options, including the operation name.

    Returns
    -------
    object
        Weighted gradient for one input.
    """
    run = partial(execute, backend)
    constant = partial(_constant, backend, output)
    left, right = inputs[index], inputs[1 - index]
    comparison = "greater" if attrs["_op"] == "maximum" else "less"
    winner = run(comparison, left, right)
    weight = run(
        "where",
        run("equal", left, right),
        constant(0.5),
        run("where", winner, constant(1), constant(0)),
    )
    weight = run("where", run("equal", left, left), weight, constant(1))
    weight = run("where", run("equal", right, right), weight, constant(1))
    return run("multiply", gradient, weight)


def _reduce(
    backend: Backend,
    index: int,
    inputs: tuple[Any, ...],
    output: Any,
    gradient: Any,
    attrs: dict[str, Any],
) -> Any:
    """Spread gradients across reduced values, sharing extreme-value ties.

    Parameters
    ----------
    backend : Backend
        Array owner.
    index : int
        Input position, always zero.
    inputs : tuple of object
        Saved input array.
    output, gradient : object
        Saved reduced result and arriving gradient.
    attrs : dict of str to object
        Operation name, axes, keepdims, and optional variance correction.

    Returns
    -------
    object
        Input-shaped gradient contribution.
    """
    run = partial(execute, backend)
    constant = partial(_constant, backend, output)
    data = inputs[0]
    shape = backend.shape(data)
    axes, keepdims = attrs["axis"], attrs.get("keepdims", False)
    incoming = _restore(backend, gradient, shape, axes, keepdims)
    count = prod(shape[i] for i in axes)
    operation = attrs["_op"]
    if operation == "sum":
        return incoming
    if operation == "mean":
        return run("divide", incoming, constant(count))
    expanded = _restore(backend, output, shape, axes, keepdims)
    if operation in {"max", "min"}:
        winners = backend.array(
            run("equal", data, expanded), backend.dtype(output), copy=False
        )
        total = run("sum", winners, axis=axes, keepdims=True)
        return run("divide", run("multiply", incoming, winners), total)
    is_zero = run("equal", expanded, constant(0))
    safe = run("where", is_zero, constant(1), expanded)
    divisor = constant(max(count - attrs.get("ddof", 0), 0))
    centered = run(
        "subtract", data, run("mean", data, axis=axes, keepdims=True)
    )
    derivative = run("divide", centered, run("multiply", divisor, safe))
    return run(
        "multiply", incoming, run("where", is_zero, constant(0), derivative)
    )


def _shape(
    backend: Backend,
    index: int,
    inputs: tuple[Any, ...],
    output: Any,
    gradient: Any,
    attrs: dict[str, Any],
) -> Any:
    """Undo reshaping, permutation, slicing, joining, or branch selection.

    Parameters
    ----------
    backend : Backend
        Array owner.
    index : int
        Input position.
    inputs : tuple of object
        Saved input arrays.
    output, gradient : object
        Saved result and arriving gradient.
    attrs : dict of str to object
        Forward shape, axis, indexing, and operation options.

    Returns
    -------
    object
        Contribution before final broadcast reduction.
    """
    run = partial(execute, backend)
    operation = attrs["_op"]
    shape = backend.shape(inputs[index])
    if operation == "reshape":
        options = {"order": attrs.get("order", "C")}
        if options["order"] == "A":
            options["like"] = inputs[0]
        return run("reshape", gradient, newshape=shape, **options)
    if operation == "transpose":
        ndim = len(shape)
        axes = attrs.get("axes")
        axes = tuple(reversed(range(ndim))) if axes is None else axes
        axes = tuple(axis % ndim for axis in axes)
        return run(
            "transpose",
            gradient,
            axes=tuple(axes.index(i) for i in range(ndim)),
        )
    if operation == "slice":
        return run("scatter_add", gradient, shape=shape, key=attrs["key"])
    if operation == "where":
        zero = _constant(backend, gradient, 0)
        left, right = (gradient, zero) if index == 1 else (zero, gradient)
        return run("where", inputs[0], left, right)
    axis, offsets = attrs["axis"], attrs["offsets"]
    key = [slice(None)] * len(backend.shape(gradient))
    key[axis] = slice(offsets[index], offsets[index + 1])
    return run("slice", gradient, key=tuple(key))


def _matmul(
    backend: Backend,
    index: int,
    inputs: tuple[Any, ...],
    output: Any,
    gradient: Any,
    attrs: dict[str, Any],
) -> Any:
    """Calculate matrix-product gradients, including vectors and batches.

    Parameters
    ----------
    backend : Backend
        Array owner.
    index : int
        Input position.
    inputs : tuple of object
        Left and right operands.
    output, gradient : object
        Saved result and arriving gradient.
    attrs : dict of str to object
        Forward options.

    Returns
    -------
    object
        Contribution before summing repeated batch dimensions.
    """
    run = partial(execute, backend)
    left, right = inputs
    a_shape, b_shape = backend.shape(left), backend.shape(right)
    a = (
        run("reshape", left, newshape=(1, a_shape[0]))
        if len(a_shape) == 1
        else left
    )
    b = (
        run("reshape", right, newshape=(b_shape[0], 1))
        if len(b_shape) == 1
        else right
    )
    incoming = gradient
    g_shape = backend.shape(gradient)
    if len(a_shape) == 1 and len(b_shape) == 1:
        incoming = run("reshape", gradient, newshape=(1, 1))
    elif len(a_shape) == 1:
        incoming = run(
            "reshape", gradient, newshape=(*g_shape[:-1], 1, g_shape[-1])
        )
    elif len(b_shape) == 1:
        incoming = run("reshape", gradient, newshape=(*g_shape, 1))
    other = b if index == 0 else a
    ndim = len(backend.shape(other))
    permutation = (*range(ndim - 2), ndim - 1, ndim - 2)
    transposed = run("transpose", other, axes=permutation)
    contribution = (
        run("matmul", incoming, transposed)
        if index == 0
        else run("matmul", transposed, incoming)
    )
    if len(backend.shape(inputs[index])) == 1:
        shape = backend.shape(contribution)
        shape = shape[:-2] + (shape[-1],) if index == 0 else shape[:-1]
        contribution = run("reshape", contribution, newshape=shape)
    return contribution


def _normalized(
    backend: Backend,
    index: int,
    inputs: tuple[Any, ...],
    output: Any,
    gradient: Any,
    attrs: dict[str, Any],
) -> Any:
    """Differentiate probabilities or log probabilities along saved axes.

    Parameters
    ----------
    backend : Backend
        Array owner.
    index : int
        Input position, always zero.
    inputs : tuple of object
        Saved scores.
    output, gradient : object
        Saved result and arriving gradient.
    attrs : dict of str to object
        Operation name and normalized axes.

    Returns
    -------
    object
        Gradient contribution with the input shape.
    """
    run = partial(execute, backend)
    axes = attrs["axis"]
    if attrs["_op"] == "log_softmax":
        total = run("sum", gradient, axis=axes, keepdims=True)
        return run(
            "subtract", gradient, run("multiply", run("exp", output), total)
        )
    weighted = run("multiply", gradient, output)
    total = run("sum", weighted, axis=axes, keepdims=True)
    return run("multiply", output, run("subtract", gradient, total))


BACKWARD_RULES: dict[str, Callable[..., Any]] = dict.fromkeys(
    "add subtract multiply divide negative exp log sin cos tan tanh sigmoid "
    "absolute sign copy broadcast_to".split(),
    _elementwise,
)
BACKWARD_RULES.update(dict.fromkeys("sum mean std max min".split(), _reduce))
BACKWARD_RULES.update(
    dict.fromkeys("reshape transpose slice where concatenate".split(), _shape)
)
BACKWARD_RULES.update(
    power=_power,
    maximum=_extreme,
    minimum=_extreme,
    matmul=_matmul,
    softmax=_normalized,
    log_softmax=_normalized,
)
