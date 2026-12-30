"""Logical operations, one dispatch path, and backend-independent VJPs.

VJP means the derivative multiplied by the incoming output sensitivity.
Only this module records gradient nodes. Native kernels and raw-buffer
fallbacks share exactly the same mathematical first-order derivative.

In the equations below, G is the incoming sensitivity: how much the final
quantity changes when an operation's output changes. A barred input denotes
the contribution sent toward that input. Elementwise formulas are evaluated
at the broadcast output shape; repeated contributions are then summed back
to the original operand shape. This final sum is why adding a scalar to a
matrix produces one accumulated scalar gradient rather than a matrix of
independent scalar gradients.
"""

from __future__ import annotations

import warnings
from copy import deepcopy
from dataclasses import dataclass, field
from itertools import zip_longest
from math import prod
from numbers import Integral
from typing import Any, Callable

from toydiff.backends import Backend, get_backend
from toydiff.core import Tensor, _as_tensor
from toydiff.dtypes import DType, as_dtype, promote
from toydiff.exceptions import InplaceModificationError
from toydiff.execution import execute

_COMPARISONS: set[str] = {
    "equal",
    "greater",
    "greater_equal",
    "less",
    "less_equal",
}
_REDUCTIONS: set[str] = {"sum", "mean", "max", "min", "std"}
_TRANSCENDENTAL: set[str] = {
    "exp",
    "log",
    "sin",
    "cos",
    "tan",
    "tanh",
    "sigmoid",
    "softmax",
    "log_softmax",
    "mean",
    "std",
}


def _axes(
    tensor: Tensor, axis: int | tuple[int, ...] | None
) -> tuple[int, ...]:
    """Normalize axes using Python metadata, including scalar reductions.

    Parameters
    ----------
    tensor : Tensor
        Input tensor on the backend that owns the computation.
    axis : int or tuple[int, ...] or None
        Axes to reduce or normalize; None selects all axes.

    Returns
    -------
    tuple of int
        Unique, nonnegative reduction axes in the requested order.
        Scalars and an explicitly empty axis selection return ().

    Raises
    ------
    ValueError
        If an axis entry is nonintegral, out of range, or repeated after
        normalization.
    TypeError
        If axis is neither an integer nor an iterable of axis entries.

    Notes
    -----
    Negative axes count from the last dimension: -1 denotes the final axis.
    The returned tuple preserves the requested order after conversion to
    nonnegative indices. None selects every dimension, whereas () selects
    none; these meanings differ for a nonscalar tensor.

    A scalar has no dimensions. For compatibility with NumPy reductions,
    a single axis of 0 or -1 is accepted for scalars and becomes ().
    Only shape metadata is read; numerical values stay on their backend.

    Examples
    --------
    >>> x = Tensor([[1.0, 2.0], [3.0, 4.0]])
    >>> _axes(x, None)
    (0, 1)
    >>> _axes(x, -1)
    (1,)
    >>> _axes(x, ())
    ()
    >>> _axes(Tensor(3.0), 0)
    ()

    >>> _axes(x, (0, -2))
    Traceback (most recent call last):
        ...
    ValueError: Reduction axes must be unique
    """
    if axis is None:
        return tuple(range(tensor.ndim))

    values = (axis,) if isinstance(axis, Integral) else tuple(axis)
    result: list[int] = []

    for value in values:
        if (
            tensor.ndim == 0
            and isinstance(value, Integral)
            and value in (0, -1)
            and len(values) == 1
        ):
            return ()

        if (
            not isinstance(value, Integral)
            or not -tensor.ndim <= value < tensor.ndim
        ):
            raise ValueError(
                f"Invalid reduction axis {value!r} for {tensor.ndim} dimensions"
            )

        value = int(value) % tensor.ndim

        if value in result:
            raise ValueError("Reduction axes must be unique")

        result.append(value)

    return tuple(result)


def _inputs(
    values: tuple[Any, ...], backend: str | Backend | None = None
) -> tuple[tuple[Tensor, ...], Backend]:
    """Use operand ownership, not a mutable global, to select execution.

    Parameters
    ----------
    values : tuple of object
        Operands to normalize; existing tensors determine the backend.
    backend : str or Backend or None, optional
        Adapter or registered name; None uses the current factory default.

    Returns
    -------
    tuple of tuple of Tensor and Backend
        Normalized operands in their original order, followed by their
        common storage adapter. Existing tensors are reused; constants
        become leaves.

    Notes
    -----
    The first Tensor operand determines storage ownership. Python scalar
    constants follow that tensor's dtype, except a floating-point scalar
    combined with integer storage uses float64. Array-like constants keep
    their declared dtype when available. Existing tensors from another
    backend are rejected rather than silently copied.

    Boolean storage combined with a Python integer promotes to int64,
    preserving the integer value rather than coercing it to True or False.

    Examples
    --------
    >>> x = Tensor([1.0])
    >>> (left, right), backend = _inputs((x, 2))
    >>> left is x, right.dtype == x.dtype, backend is x.backend
    (True, True, True)
    """
    existing: list[Tensor] = [
        value for value in values if isinstance(value, Tensor)
    ]
    backend = existing[0].backend if existing else get_backend(backend)
    output: list[Tensor] = []

    for value in values:
        dtype: DType | None = None

        if existing and type(value) in {int, float, bool}:
            dtype = existing[0].dtype

            if dtype == DType.bool and type(value) is int:
                dtype = DType.int64

            if not dtype.floating and isinstance(value, float):
                dtype = DType.float64

        output.append(_as_tensor(value, backend, dtype))

    return tuple(output), backend


def _broadcast_shape(*shapes: tuple[int, ...]) -> tuple[int, ...]:
    """Validate broadcasting from metadata, with consistent backend errors.

    Parameters
    ----------
    *shapes : tuple[int, ...]
        Operand shapes whose dimensions must broadcast together.

    Returns
    -------
    tuple of int
        Joint elementwise output shape, or () when every supplied shape
        is scalar or no shapes are supplied.

    Raises
    ------
    ValueError
        If aligned dimensions contain unequal sizes other than one.

    Notes
    -----
    Dimensions are compared from right to left. At each position, all sizes
    other than one must agree; missing leading dimensions behave as ones.
    A zero dimension can therefore broadcast with one, producing zero.
    No arrays are allocated and no numerical data is inspected.

    Examples
    --------
    >>> _broadcast_shape((2, 1), (3,))
    (2, 3)
    >>> _broadcast_shape((0, 1), (1, 3))
    (0, 3)
    """
    result: list[int] = []

    for dimensions in zip_longest(
        *(reversed(shape) for shape in shapes), fillvalue=1
    ):
        nonunit = {dimension for dimension in dimensions if dimension != 1}

        if len(nonunit) > 1:
            raise ValueError(f"Incompatible broadcast shapes: {shapes}")

        result.append(nonunit.pop() if nonunit else 1)

    return tuple(reversed(result))


def _validate_shapes(operation: str, inputs: tuple[Tensor, ...]) -> None:
    """Reject incompatible numerical shapes before entering native kernels.

    Parameters
    ----------
    operation : str
        Logical operation name used to select a kernel and gradient rule.
    inputs : tuple[Tensor, ...]
        Operands saved from the forward computation.

    Returns
    -------
    None
        Leaves the operands unchanged when their metadata satisfies the
        operation's shape requirements.

    Notes
    -----
    For matrix products, neither operand may be scalar and the contracted
    matrix dimensions must match. Leading batch dimensions must broadcast.
    Other binary operations use ordinary elementwise broadcasting. This
    helper leaves operation-specific checks beyond these rules to dispatch
    or the native kernel; calls with other operand counts are unchanged.
    """
    if len(inputs) != 2:
        return

    left, right = inputs

    if operation == "matmul":
        if left.ndim == 0 or right.ndim == 0:
            raise ValueError(
                "Matrix multiplication requires non-scalar operands"
            )

        contracted = right.shape[-2] if right.ndim > 1 else right.shape[-1]

        if left.shape[-1] != contracted:
            raise ValueError("Matrix multiplication dimensions do not match")

        _broadcast_shape(left.shape[:-2], right.shape[:-2])
    else:
        _broadcast_shape(left.shape, right.shape)


def apply(operation: str, *values: Any, **attributes: Any) -> Tensor:
    """Validate operands, select native or composed execution, and record once.

    Parameters
    ----------
    operation : str
        Logical operation name used to select a kernel and gradient rule.
    *values : Tensor or array_like
        Tensor operands or constants converted on the operand backend.
    **attributes : object
        Operation-specific options such as axes, shapes, or indices.

    Returns
    -------
    Tensor
        One logical operation result on the operand backend. Floating-
        point results track gradients when an operand requests them;
        comparisons do not.

    Notes
    -----
    Operands are normalized before kernel selection. The engine resolves
    dtype promotion and reduction axes once, then executes a native kernel
    or the shared decomposition. If tracking is enabled, one gradient node
    saves independent operand/output snapshots for mutation detection.
    Numerical kernels never create their own differentiation graph.

    Examples
    --------
    >>> apply("multiply", Tensor([2.0, 3.0]), 2).tolist()
    [4.0, 6.0]
    """
    inputs, backend = _inputs(values)
    _validate_shapes(operation, inputs)
    dtype: DType = inputs[0].dtype

    for tensor in inputs[1:]:
        dtype = promote(dtype, tensor.dtype)

    if operation in _TRANSCENDENTAL and not dtype.floating:
        dtype = DType.float64

    if operation in _REDUCTIONS or operation in {"softmax", "log_softmax"}:
        attributes["axis"] = _axes(inputs[0], attributes.get("axis"))

        count = prod(inputs[0].shape[i] for i in attributes["axis"])

        if operation in {"max", "min"} and count == 0:
            raise ValueError("An empty reduction group has no extreme value")

        if operation == "mean" and count == 0:
            warnings.warn("Mean of empty slice", RuntimeWarning, stacklevel=2)

    data = [
        backend.array(tensor._data, dtype, copy=False) for tensor in inputs
    ]

    if operation == "copy":
        output = backend.copy(data[0])
    else:
        output = execute(backend, operation, *data, **attributes)

    if operation == "sum" and not dtype.floating:
        accumulator = DType.uint64 if dtype.startswith("uint") else DType.int64
        output = backend.array(output, accumulator, copy=False)

    tracking = operation not in _COMPARISONS and any(
        t.track_gradient for t in inputs
    )
    result = Tensor._from_data(
        output,
        backend,
        tracking=tracking,
        parents=list(inputs) if tracking else None,
        op_name=operation,
    )

    if tracking:
        result.backward_fn = _Node(
            operation,
            inputs,
            attributes,
            tuple(backend.copy(t._data) for t in inputs),
            backend.copy(result._data),
        )

    return result


@dataclass(slots=True)
class _Node:
    """A gradient record with no strong reference back to its output tensor.

    Attributes
    ----------
    operation : str
        Logical operation whose shared derivative rule is applied.
    inputs : tuple of Tensor
        Original operands that receive accumulated gradient contributions.
    attributes : dict of str to object
        Forward options, copied to isolate mutable indices or permutations.
    saved : tuple of object
        Independent native copies of the input values at forward evaluation.
    output : object
        Independent native copy of the forward output values.

    tracked_inputs : tuple of bool
        Tracking choices captured at forward evaluation; later changes to a
        leaf cannot invent a missing gradient edge.

    Notes
    -----
    The result tensor owns this record, so retaining that same tensor here
    would create a reference cycle. Backward supplies the live result as an
    argument instead. Native snapshots detect edits made after forward,
    including changes through writable NumPy views. Gradient rules operate
    on untracked wrappers of those snapshots, leaving the forward graph
    unchanged during differentiation.
    """

    operation: str
    inputs: tuple[Tensor, ...]
    attributes: dict[str, Any]
    saved: tuple[Any, ...]
    output: Any
    tracked_inputs: tuple[bool, ...] = field(init=False)

    def __post_init__(self) -> None:
        """Keep mutable index/permutation arguments tied to forward evaluation.

        Returns
        -------
        None
            Copies mutable forward attributes so later caller edits cannot
            change the saved backward rule.
        """
        if self.attributes:
            self.attributes = deepcopy(self.attributes)
        self.tracked_inputs = tuple(t.track_gradient for t in self.inputs)

    def validate(self, result: Tensor) -> None:
        """Reject stale snapshots before backward changes any gradient.

        Parameters
        ----------
        result : Tensor
            Live output tensor associated with this record.

        Returns
        -------
        None
            Leaves graph and gradient state unchanged when snapshots match.

        Raises
        ------
        InplaceModificationError
            If an operand or output differs from its forward snapshot.
        """
        backend = result.backend

        if not backend.equal(result._data, self.output):
            raise InplaceModificationError("The output changed after forward")

        for tensor, saved in zip(self.inputs, self.saved):
            if not backend.equal(tensor._data, saved):
                raise InplaceModificationError(
                    "An operand changed after forward"
                )

    def __call__(self, gradient: Tensor, result: Tensor) -> None:
        """Apply one shared rule after graph-level snapshot validation.

        Parameters
        ----------
        gradient : Tensor
            Incoming output sensitivity on the same backend.
        result : Tensor
            Forward result receiving the incoming gradient.

        Returns
        -------
        None
            Accumulates local gradient contributions on forward-tracked operands.

        Notes
        -----
        Tensor.backward validates all records before invoking any of them.
        Half-precision operands and sensitivities use float32 working values;
        accumulation converts each contribution to its receiving leaf dtype.
        """
        backend = result.backend

        inputs = tuple(Tensor._from_data(data, backend) for data in self.saved)
        output = Tensor._from_data(self.output, backend)
        inputs = tuple(
            t._cast(DType.float32) if t.dtype == DType.float16 else t
            for t in inputs
        )

        if output.dtype == DType.float16:
            output = output._cast(DType.float32)

        if gradient.dtype == DType.float16:
            gradient = gradient._cast(DType.float32)

        rule = _RULES[self.operation]

        for index, tensor in enumerate(self.inputs):
            if self.tracked_inputs[index] and tensor.track_gradient:
                contribution = rule(
                    index,
                    inputs,
                    output,
                    gradient,
                    {**self.attributes, "_op": self.operation},
                )
                tensor._accumulate_gradient(
                    _sum_to_shape(contribution, tensor.shape)
                )


def _sum_to_shape(tensor: Tensor, shape: tuple[int, ...]) -> Tensor:
    """Undo forward broadcasting by summing only dimensions actually repeated.

    Parameters
    ----------
    tensor : Tensor
        Input tensor on the backend that owns the computation.
    shape : tuple of int
        Original operand dimensions before the forward broadcast or reduction.

    Returns
    -------
    Tensor
        Sensitivity summed to the original operand shape. Returns the
        same tensor when its shape already matches.

    Notes
    -----
    Broadcasting can repeat values across new leading axes and across axes
    that originally had size one. Backward must add those repeated
    contributions rather than select or average them. The requested shape
    must be a tuple describing an operand that could broadcast to the
    incoming tensor shape; this helper does not validate arbitrary shapes.

    Examples
    --------
    >>> incoming = Tensor([[1.0, 2.0], [3.0, 4.0]])
    >>> _sum_to_shape(incoming, (1, 2)).tolist()
    [[4.0, 6.0]]
    """
    if tensor.shape == shape:
        return tensor

    while tensor.ndim > len(shape):
        tensor = tensor.sum(axis=0)

    axes = tuple(
        i for i, size in enumerate(shape) if size == 1 and tensor.shape[i] != 1
    )

    if axes:
        tensor = tensor.sum(axis=axes, keepdims=True)

    return tensor.reshape(shape)


def _restore(
    tensor: Tensor,
    shape: tuple[int, ...],
    axes: tuple[int, ...],
    keepdims: bool,
) -> Tensor:
    """Insert the singleton dimensions removed by a reduction.

    Parameters
    ----------
    tensor : Tensor
        Input tensor on the backend that owns the computation.
    shape : tuple of int
        Original operand dimensions before the forward broadcast or reduction.
    axes : tuple of int
        Normalized reduction axes whose dimensions must be restored.
    keepdims : bool
        Keep reduced axes as dimensions of size one.

    Returns
    -------
    Tensor
        Sensitivity broadcast to the original input shape after
        reinserting any removed reduction dimensions.

    Notes
    -----
    A reduction may remove axes from its output. Their positions must be
    reinserted as singleton dimensions before the incoming sensitivity can
    broadcast over the original input. When keepdims is true, those
    singleton axes are already present. The shape and axes arguments are
    normalized tuples supplied by the forward reduction.

    Examples
    --------
    >>> reduced = Tensor([10.0, 20.0])
    >>> _restore(reduced, (2, 3), (1,), False).tolist()
    [[10.0, 10.0, 10.0], [20.0, 20.0, 20.0]]
    """
    if not keepdims:
        restored = tuple(
            1 if i in axes else shape[i] for i in range(len(shape))
        )
        tensor = tensor.reshape(restored)

    return apply("broadcast_to", tensor, shape=shape)


def _identity_vjp(
    index: int,
    inputs: tuple[Tensor, ...],
    output: Tensor,
    gradient: Tensor,
    attrs: dict[str, Any],
) -> Tensor:
    """Pass an unchanged derivative through addition or copying.

    Parameters
    ----------
    index : int
        Operand position whose gradient contribution is requested.
    inputs : tuple[Tensor, ...]
        Operands saved from the forward computation.
    output : Tensor
        Saved forward result.
    gradient : Tensor
        Incoming output sensitivity on the same backend.
    attrs : dict of str to object
        Forward attributes, including the logical operation under "_op".

    Returns
    -------
    Tensor
        Incoming sensitivity unchanged; broadcasting is undone by the
        caller.

    Notes
    -----
    The backward engine supplies saved, untracked operands and output
    sensitivities. The returned local contribution is reduced to the original
    operand shape by the caller before accumulation; it does not create
    a higher-order gradient graph.
    """
    return gradient


def _subtract_vjp(
    index: int,
    inputs: tuple[Tensor, ...],
    output: Tensor,
    gradient: Tensor,
    attrs: dict[str, Any],
) -> Tensor:
    """Reverse the derivative only for the subtracted operand.

    Parameters
    ----------
    index : int
        Operand position whose gradient contribution is requested.
    inputs : tuple[Tensor, ...]
        Operands saved from the forward computation.
    output : Tensor
        Saved forward result.
    gradient : Tensor
        Incoming output sensitivity on the same backend.
    attrs : dict of str to object
        Forward attributes, including the logical operation under "_op".

    Returns
    -------
    Tensor
        Incoming sensitivity for the left operand, or its negative for
        the right operand.

    Notes
    -----
    The backward engine supplies saved, untracked operands and output
    sensitivities. The returned local contribution is reduced to the original
    operand shape by the caller before accumulation; it does not create
    a higher-order gradient graph.
    """
    return gradient if index == 0 else -gradient


def _multiply_vjp(
    index: int,
    inputs: tuple[Tensor, ...],
    output: Tensor,
    gradient: Tensor,
    attrs: dict[str, Any],
) -> Tensor:
    """Multiply by the other operand, without backend-specific arithmetic.

    Parameters
    ----------
    index : int
        Operand position whose gradient contribution is requested.
    inputs : tuple[Tensor, ...]
        Operands saved from the forward computation.
    output : Tensor
        Saved forward result.
    gradient : Tensor
        Incoming output sensitivity on the same backend.
    attrs : dict of str to object
        Forward attributes, including the logical operation under "_op".

    Returns
    -------
    Tensor
        Incoming sensitivity multiplied by the other saved operand,
        before removing broadcast repetitions.

    Notes
    -----
    The backward engine supplies saved, untracked operands and output
    sensitivities. The returned local contribution is reduced to the original
    operand shape by the caller before accumulation; it does not create
    a higher-order gradient graph.
    """
    return gradient * inputs[1 - index]


def _divide_vjp(
    index: int,
    inputs: tuple[Tensor, ...],
    output: Tensor,
    gradient: Tensor,
    attrs: dict[str, Any],
) -> Tensor:
    """Differentiate only the requested side of a quotient.

    Parameters
    ----------
    index : int
        Operand position whose gradient contribution is requested.
    inputs : tuple[Tensor, ...]
        Operands saved from the forward computation.
    output : Tensor
        Saved forward result.
    gradient : Tensor
        Incoming output sensitivity on the same backend.
    attrs : dict of str to object
        Forward attributes, including the logical operation under "_op".

    Returns
    -------
    Tensor
        Requested quotient derivative multiplied by the incoming
        sensitivity, before broadcast reduction.

    Notes
    -----
    The backward engine supplies saved, untracked operands and output
    sensitivities. The returned local contribution is reduced to the original
    operand shape by the caller before accumulation; it does not create
    a higher-order gradient graph.
    """
    left, right = inputs
    return gradient / right if index == 0 else -gradient * left / (right**2)


def _power_vjp(
    index: int,
    inputs: tuple[Tensor, ...],
    output: Tensor,
    gradient: Tensor,
    attrs: dict[str, Any],
) -> Tensor:
    """Avoid evaluating undefined derivatives of inactive power operands.

    Parameters
    ----------
    index : int
        Operand position whose gradient contribution is requested.
    inputs : tuple[Tensor, ...]
        Operands saved from the forward computation.
    output : Tensor
        Saved forward result.
    gradient : Tensor
        Incoming output sensitivity on the same backend.
    attrs : dict of str to object
        Forward attributes, including the logical operation under "_op".

    Returns
    -------
    Tensor
        Sensitivity for the requested base or exponent. Inactive
        derivatives are not evaluated.

    Notes
    -----
    The backward engine supplies saved, untracked operands and output
    sensitivities. The returned local contribution is reduced to the original
    operand shape by the caller before accumulation; it does not create
    a higher-order gradient graph.
    """
    base, exponent = inputs

    if index == 0:
        safe = where(apply("equal", exponent, 0), 1, base)
        return gradient * exponent * safe ** (exponent - 1)

    safe = where(base > 0, base, 1)
    derivative = where(base > 0, output, 0) * log(safe)
    derivative = where(
        apply("equal", base, 0),
        where(exponent < 0, float("-inf"), 0),
        derivative,
    )
    derivative = where(base < 0, float("nan"), derivative)
    return gradient * derivative


def _unary_vjp(
    index: int,
    inputs: tuple[Tensor, ...],
    output: Tensor,
    gradient: Tensor,
    attrs: dict[str, Any],
) -> Tensor:
    """Apply the local derivative documented on each public unary operation.

    Parameters
    ----------
    index : int
        Operand position whose gradient contribution is requested.
    inputs : tuple[Tensor, ...]
        Operands saved from the forward computation.
    output : Tensor
        Saved forward result.
    gradient : Tensor
        Incoming output sensitivity on the same backend.
    attrs : dict of str to object
        Forward attributes, including the logical operation under "_op".

    Returns
    -------
    Tensor
        Incoming sensitivity multiplied by the local derivative
        selected by attrs["_op"].

    Notes
    -----
    The backward engine supplies saved, untracked operands and output
    sensitivities. The returned local contribution is reduced to the original
    operand shape by the caller before accumulation; it does not create
    a higher-order gradient graph.
    """
    return gradient * _DERIVATIVES[attrs["_op"]](inputs[0], output)


def _extreme_vjp(
    index: int,
    inputs: tuple[Tensor, ...],
    output: Tensor,
    gradient: Tensor,
    attrs: dict[str, Any],
) -> Tensor:
    """Split exact elementwise ties while preserving strict winning masks.

    Parameters
    ----------
    index : int
        Operand position whose gradient contribution is requested.
    inputs : tuple[Tensor, ...]
        Operands saved from the forward computation.
    output : Tensor
        Saved forward result.
    gradient : Tensor
        Incoming output sensitivity on the same backend.
    attrs : dict of str to object
        Forward attributes, including the logical operation under "_op".

    Returns
    -------
    Tensor
        Sensitivity masked to the winning operand, with half assigned
        to each operand at exact ties.

    Notes
    -----
    The backward engine supplies saved, untracked operands and output
    sensitivities. The returned local contribution is reduced to the original
    operand shape by the caller before accumulation; it does not create
    a higher-order gradient graph.
    """
    left, right = inputs[index], inputs[1 - index]
    winner = left > right if attrs["_op"] == "maximum" else left < right
    weight = where(apply("equal", left, right), 0.5, where(winner, 1, 0))
    weight = where(apply("equal", left, left), weight, 1)
    weight = where(apply("equal", right, right), weight, 1)
    return gradient * weight


def _reduce_vjp(
    index: int,
    inputs: tuple[Tensor, ...],
    output: Tensor,
    gradient: Tensor,
    attrs: dict[str, Any],
) -> Tensor:
    """Restore axes, counts, tie sharing, and corrected deviation gradients.

    Parameters
    ----------
    index : int
        Operand position whose gradient contribution is requested.
    inputs : tuple[Tensor, ...]
        Operands saved from the forward computation.
    output : Tensor
        Saved forward result.
    gradient : Tensor
        Incoming output sensitivity on the same backend.
    attrs : dict of str to object
        Forward attributes, including the logical operation under "_op".

    Returns
    -------
    Tensor
        Sensitivity restored to the input shape, including sample-count
        scaling or exact-tie sharing as needed.

    Notes
    -----
    The backward engine supplies saved, untracked operands and output
    sensitivities. The returned local contribution is reduced to the original
    operand shape by the caller before accumulation; it does not create
    a higher-order gradient graph.
    """
    tensor = inputs[0]
    axes, keepdims = attrs["axis"], attrs.get("keepdims", False)
    incoming = _restore(gradient, tensor.shape, axes, keepdims)
    count = prod(tensor.shape[i] for i in axes)
    operation = attrs["_op"]

    if operation == "sum":
        return incoming

    if operation == "mean":
        return incoming / count

    expanded = _restore(output, tensor.shape, axes, keepdims)

    if operation in {"max", "min"}:
        winners = apply("equal", tensor, expanded)
        return incoming * winners / winners.sum(axis=axes, keepdims=True)

    safe = where(apply("equal", expanded, 0), 1, expanded)
    divisor = count - attrs.get("ddof", 0)
    divisor = divisor if divisor > 0 else 0
    derivative = (tensor - tensor.mean(axis=axes, keepdims=True)) / (
        divisor * safe
    )
    return incoming * where(apply("equal", expanded, 0), 0, derivative)


def _reshape_vjp(
    index: int,
    inputs: tuple[Tensor, ...],
    output: Tensor,
    gradient: Tensor,
    attrs: dict[str, Any],
) -> Tensor:
    """Use the same C or F traversal order to restore the original shape.

    Parameters
    ----------
    index : int
        Operand position whose gradient contribution is requested.
    inputs : tuple[Tensor, ...]
        Operands saved from the forward computation.
    output : Tensor
        Saved forward result.
    gradient : Tensor
        Incoming output sensitivity on the same backend.
    attrs : dict of str to object
        Forward attributes, including the logical operation under "_op".

    Returns
    -------
    Tensor
        Sensitivity reshaped to the original input dimensions using the
        forward traversal order.

    Notes
    -----
    The backward engine supplies saved, untracked operands and output
    sensitivities. The returned local contribution is reduced to the original
    operand shape by the caller before accumulation; it does not create
    a higher-order gradient graph.

    Order A must be resolved from the forward input, not the incoming
    gradient layout. The optional native reshape attribute like supplies
    that saved layout reference without exposing array flags to the engine.
    """
    options: dict[str, Any] = {"order": attrs.get("order", "C")}

    if options["order"] == "A":
        options["like"] = inputs[0]._data

    return apply("reshape", gradient, newshape=inputs[0].shape, **options)


def _transpose_vjp(
    index: int,
    inputs: tuple[Tensor, ...],
    output: Tensor,
    gradient: Tensor,
    attrs: dict[str, Any],
) -> Tensor:
    """Invert a normalized forward permutation.

    Parameters
    ----------
    index : int
        Operand position whose gradient contribution is requested.
    inputs : tuple[Tensor, ...]
        Operands saved from the forward computation.
    output : Tensor
        Saved forward result.
    gradient : Tensor
        Incoming output sensitivity on the same backend.
    attrs : dict of str to object
        Forward attributes, including the logical operation under "_op".

    Returns
    -------
    Tensor
        Sensitivity permuted by the inverse forward axis permutation.

    Notes
    -----
    The backward engine supplies saved, untracked operands and output
    sensitivities. The returned local contribution is reduced to the original
    operand shape by the caller before accumulation; it does not create
    a higher-order gradient graph.
    """
    axes = attrs.get("axes")
    axes = tuple(reversed(range(inputs[0].ndim))) if axes is None else axes
    axes = tuple(axis % inputs[0].ndim for axis in axes)
    inverse = tuple(axes.index(i) for i in range(len(axes)))
    return transpose(gradient, inverse)


def _matmul_vjp(
    index: int,
    inputs: tuple[Tensor, ...],
    output: Tensor,
    gradient: Tensor,
    attrs: dict[str, Any],
) -> Tensor:
    """Promote vectors, swap matrix axes, and restore the chosen operand.

    Parameters
    ----------
    index : int
        Operand position whose gradient contribution is requested.
    inputs : tuple[Tensor, ...]
        Operands saved from the forward computation.
    output : Tensor
        Saved forward result.
    gradient : Tensor
        Incoming output sensitivity on the same backend.
    attrs : dict of str to object
        Forward attributes, including the logical operation under "_op".

    Returns
    -------
    Tensor
        Requested matrix-product sensitivity with vector dimensions
        restored. The caller sums any broadcast batch dimensions.

    Notes
    -----
    The backward engine supplies saved, untracked operands and output
    sensitivities. The returned local contribution is reduced to the original
    operand shape by the caller before accumulation; it does not create
    a higher-order gradient graph.
    """
    left, right = inputs
    a = left.reshape((1, left.shape[0])) if left.ndim == 1 else left
    b = right.reshape((right.shape[0], 1)) if right.ndim == 1 else right
    incoming = gradient

    if left.ndim == 1 and right.ndim == 1:
        incoming = gradient.reshape((1, 1))
    elif left.ndim == 1:
        incoming = gradient.reshape(
            (*gradient.shape[:-1], 1, gradient.shape[-1])
        )
    elif right.ndim == 1:
        incoming = gradient.reshape((*gradient.shape, 1))

    other = b if index == 0 else a
    permutation = (*range(other.ndim - 2), other.ndim - 1, other.ndim - 2)
    contribution = (
        incoming @ transpose(b, permutation)
        if index == 0
        else (transpose(a, permutation) @ incoming)
    )

    if inputs[index].ndim == 1:
        shape = (
            contribution.shape[:-2] + (contribution.shape[-1],)
            if index == 0
            else contribution.shape[:-1]
        )
        contribution = contribution.reshape(shape)

    return contribution


def _slice_vjp(
    index: int,
    inputs: tuple[Tensor, ...],
    output: Tensor,
    gradient: Tensor,
    attrs: dict[str, Any],
) -> Tensor:
    """Accumulate all repeated-index contributions through a required kernel.

    Parameters
    ----------
    index : int
        Operand position whose gradient contribution is requested.
    inputs : tuple[Tensor, ...]
        Operands saved from the forward computation.
    output : Tensor
        Saved forward result.
    gradient : Tensor
        Incoming output sensitivity on the same backend.
    attrs : dict of str to object
        Forward attributes, including the logical operation under "_op".

    Returns
    -------
    Tensor
        Input-shaped sensitivity containing the sum of all
        contributions to each selected index; unselected positions are
        zero.

    Notes
    -----
    The backward engine supplies saved, untracked operands and output
    sensitivities. The returned local contribution is reduced to the original
    operand shape by the caller before accumulation; it does not create
    a higher-order gradient graph.
    """
    return apply(
        "scatter_add", gradient, shape=inputs[0].shape, key=attrs["key"]
    )


def _broadcast_vjp(
    index: int,
    inputs: tuple[Tensor, ...],
    output: Tensor,
    gradient: Tensor,
    attrs: dict[str, Any],
) -> Tensor:
    """Let common unbroadcasting restore the operand shape.

    Parameters
    ----------
    index : int
        Operand position whose gradient contribution is requested.
    inputs : tuple[Tensor, ...]
        Operands saved from the forward computation.
    output : Tensor
        Saved forward result.
    gradient : Tensor
        Incoming output sensitivity on the same backend.
    attrs : dict of str to object
        Forward attributes, including the logical operation under "_op".

    Returns
    -------
    Tensor
        Incoming sensitivity unchanged; the caller sums the repeated
        broadcast dimensions.

    Notes
    -----
    The backward engine supplies saved, untracked operands and output
    sensitivities. The returned local contribution is reduced to the original
    operand shape by the caller before accumulation; it does not create
    a higher-order gradient graph.
    """
    return gradient


def _where_vjp(
    index: int,
    inputs: tuple[Tensor, ...],
    output: Tensor,
    gradient: Tensor,
    attrs: dict[str, Any],
) -> Tensor:
    """Pass gradients only through the branch selected in forward.

    Parameters
    ----------
    index : int
        Operand position whose gradient contribution is requested.
    inputs : tuple[Tensor, ...]
        Operands saved from the forward computation.
    output : Tensor
        Saved forward result.
    gradient : Tensor
        Incoming output sensitivity on the same backend.
    attrs : dict of str to object
        Forward attributes, including the logical operation under "_op".

    Returns
    -------
    Tensor
        Sensitivity masked to the selected numerical branch, or zeros
        for the condition operand.

    Notes
    -----
    The backward engine supplies saved, untracked operands and output
    sensitivities. The returned local contribution is reduced to the original
    operand shape by the caller before accumulation; it does not create
    a higher-order gradient graph.
    """
    if index == 0:
        return zeros_like(inputs[0])

    return (
        where(inputs[0], gradient, 0)
        if index == 1
        else where(inputs[0], 0, gradient)
    )


def _normalized_vjp(
    index: int,
    inputs: tuple[Tensor, ...],
    output: Tensor,
    gradient: Tensor,
    attrs: dict[str, Any],
) -> Tensor:
    """Use the same normalization derivative for native and decomposed kernels.

    Parameters
    ----------
    index : int
        Operand position whose gradient contribution is requested.
    inputs : tuple[Tensor, ...]
        Operands saved from the forward computation.
    output : Tensor
        Saved forward result.
    gradient : Tensor
        Incoming output sensitivity on the same backend.
    attrs : dict of str to object
        Forward attributes, including the logical operation under "_op".

    Returns
    -------
    Tensor
        Softmax or log-softmax sensitivity with the input shape and
        forward normalization axes.

    Notes
    -----
    The backward engine supplies saved, untracked operands and output
    sensitivities. The returned local contribution is reduced to the original
    operand shape by the caller before accumulation; it does not create
    a higher-order gradient graph.
    """
    axes = attrs["axis"]

    if attrs["_op"] == "log_softmax":
        return gradient - output.exp() * gradient.sum(axis=axes, keepdims=True)

    return output * (
        gradient - (gradient * output).sum(axis=axes, keepdims=True)
    )


_DERIVATIVES: dict[str, Callable[[Tensor, Tensor], Tensor]] = {
    "negative": lambda x, y: -ones_like(x, dtype=x.dtype),
    "exp": lambda x, y: y,
    "log": lambda x, y: 1 / x,
    "sin": lambda x, y: cos(x),
    "cos": lambda x, y: -sin(x),
    "tan": lambda x, y: 1 / cos(x) ** 2,
    "tanh": lambda x, y: 1 - y**2,
    "sigmoid": lambda x, y: y * (1 - y),
    "absolute": lambda x, y: sign(x),
    "sign": lambda x, y: zeros_like(x, dtype=x.dtype),
}
_RULES: dict[
    str,
    Callable[
        [int, tuple[Tensor, ...], Tensor, Tensor, dict[str, Any]], Tensor
    ],
] = {name: _unary_vjp for name in _DERIVATIVES}
_RULES.update({name: _reduce_vjp for name in _REDUCTIONS})
_RULES.update(
    add=_identity_vjp,
    subtract=_subtract_vjp,
    multiply=_multiply_vjp,
    divide=_divide_vjp,
    power=_power_vjp,
    maximum=_extreme_vjp,
    minimum=_extreme_vjp,
    copy=_identity_vjp,
    reshape=_reshape_vjp,
    transpose=_transpose_vjp,
    matmul=_matmul_vjp,
    slice=_slice_vjp,
    broadcast_to=_broadcast_vjp,
    where=_where_vjp,
    softmax=_normalized_vjp,
    log_softmax=_normalized_vjp,
)


def add(left: Any, right: Any, **kwargs: Any) -> Tensor:
    r"""Add operands with broadcast-aware gradients.

    Parameters
    ----------
    left : Tensor or array_like
        Left operand; Tensor or broadcastable array-like constant.
    right : Tensor or array_like
        Right operand; Tensor or broadcastable array-like constant.
    **kwargs : object
        Additional keyword options forwarded to the operation kernel.

    Returns
    -------
    Tensor
        Elementwise sum with the broadcast shape and promoted operand
        dtype.

    Notes
    -----
    .. math::

        y=a+b,\qquad \bar a=G,\quad \bar b=G.

    Examples
    --------
    >>> add(Tensor([[1.0], [2.0]]), [10.0, 20.0]).tolist()
    [[11.0, 21.0], [12.0, 22.0]]
    """
    return apply("add", left, right, **kwargs)


def subtract(left: Any, right: Any, **kwargs: Any) -> Tensor:
    r"""Subtract operands with opposite backward signs.

    Parameters
    ----------
    left : Tensor or array_like
        Left operand; Tensor or broadcastable array-like constant.
    right : Tensor or array_like
        Right operand; Tensor or broadcastable array-like constant.
    **kwargs : object
        Additional keyword options forwarded to the operation kernel.

    Returns
    -------
    Tensor
        Elementwise difference with the broadcast shape and promoted
        dtype.

    Notes
    -----
    .. math::

        y=a-b,\qquad \bar a=G,\quad \bar b=-G.

    Examples
    --------
    >>> subtract(Tensor([3.0, 5.0]), 1).tolist()
    [2.0, 4.0]
    """
    return apply("subtract", left, right, **kwargs)


def multiply(left: Any, right: Any, **kwargs: Any) -> Tensor:
    r"""Multiply elementwise and sum any broadcast gradient dimensions.

    Parameters
    ----------
    left : Tensor or array_like
        Left operand; Tensor or broadcastable array-like constant.
    right : Tensor or array_like
        Right operand; Tensor or broadcastable array-like constant.
    **kwargs : object
        Additional keyword options forwarded to the operation kernel.

    Returns
    -------
    Tensor
        Elementwise product with the broadcast shape and promoted
        dtype.

    Notes
    -----
    .. math::

        y=ab,\qquad \bar a=Gb,\quad \bar b=Ga.

    Examples
    --------
    >>> multiply(Tensor([2.0, 3.0]), 4).tolist()
    [8.0, 12.0]
    """
    return apply("multiply", left, right, **kwargs)


def divide(left: Any, right: Any, **kwargs: Any) -> Tensor:
    r"""Divide elementwise with backend-independent quotient derivatives.

    Parameters
    ----------
    left : Tensor or array_like
        Left operand; Tensor or broadcastable array-like constant.
    right : Tensor or array_like
        Right operand; Tensor or broadcastable array-like constant.
    **kwargs : object
        Additional keyword options forwarded to the operation kernel.

    Returns
    -------
    Tensor
        Elementwise quotient with the broadcast shape. Integer inputs
        produce floating-point results.

    Notes
    -----
    .. math::

        y=\frac ab,\qquad \bar a=\frac Gb,\quad
        \bar b=-\frac{Ga}{b^2}.

    Examples
    --------
    >>> divide(Tensor([2.0, 6.0]), 2).tolist()
    [1.0, 3.0]
    """
    return apply("divide", left, right, **kwargs)


def power(base: Any, exponent: Any, **kwargs: Any) -> Tensor:
    r"""Raise values to a power, evaluating only requested derivatives.

    Parameters
    ----------
    base : Tensor or array_like
        Base values; Tensor or array-like constant.
    exponent : Tensor or array_like
        Exponent values; Tensor or array-like constant.
    **kwargs : object
        Additional keyword options forwarded to the operation kernel.

    Returns
    -------
    Tensor
        Elementwise powers with the broadcast shape. Domain errors
        follow the numerical backend.

    Notes
    -----
    .. math::

        y=a^b,\qquad \bar a=Gba^{b-1},\quad \bar b=Ga^b\log a.

    Real exponent derivatives require positive bases. Fixed integer powers
    permit negative bases. Zero exponents have a zero base derivative.

    Examples
    --------
    >>> power(Tensor([-2.0, 3.0]), 2).tolist()
    [4.0, 9.0]
    """
    return apply("power", base, exponent, **kwargs)


def negative(tensor: Any, **kwargs: Any) -> Tensor:
    r"""Negate values; the local derivative is :math:`-1`.

    Parameters
    ----------
    tensor : Tensor or array_like
        Tensor or array-like values; constants use the current factory backend.
    **kwargs : object
        Additional keyword options forwarded to the operation kernel.

    Returns
    -------
    Tensor
        Negated values with the input shape and dtype.

    Examples
    --------
    >>> negative(Tensor([-1.0, 2.0])).tolist()
    [1.0, -2.0]
    """
    return apply("negative", tensor, **kwargs)


def exp(tensor: Any) -> Tensor:
    r"""Compute :math:`y=e^x`, with backward contribution :math:`Gy`.

    Parameters
    ----------
    tensor : Tensor or array_like
        Tensor or array-like values; constants use the current factory backend.

    Returns
    -------
    Tensor
        Elementwise exponential with the input shape; integer inputs
        are promoted to float64.

    Examples
    --------
    >>> exp(Tensor([0.0])).tolist()
    [1.0]
    """
    return apply("exp", tensor)


def log(tensor: Any, **kwargs: Any) -> Tensor:
    r"""Compute :math:`\log x`, with backward :math:`G/x` for positive x.

    Parameters
    ----------
    tensor : Tensor or array_like
        Tensor or array-like values; constants use the current factory backend.
    **kwargs : object
        Additional keyword options forwarded to the operation kernel.

    Returns
    -------
    Tensor
        Natural logarithms with the input shape. Nonpositive real
        inputs follow the backend domain conventions.

    Examples
    --------
    >>> log(Tensor([1.0])).tolist()
    [0.0]
    """
    return apply("log", tensor, **kwargs)


def sin(tensor: Any, **kwargs: Any) -> Tensor:
    r"""Compute sine in radians, with backward :math:`G\cos x`.

    Parameters
    ----------
    tensor : Tensor or array_like
        Tensor or array-like values; constants use the current factory backend.
    **kwargs : object
        Additional keyword options forwarded to the operation kernel.

    Returns
    -------
    Tensor
        Elementwise sine with the input shape, interpreting values in
        radians.

    Examples
    --------
    >>> sin(Tensor([0.0])).tolist()
    [0.0]
    """
    return apply("sin", tensor, **kwargs)


def cos(tensor: Any, **kwargs: Any) -> Tensor:
    r"""Compute cosine in radians, with backward :math:`-G\sin x`.

    Parameters
    ----------
    tensor : Tensor or array_like
        Tensor or array-like values; constants use the current factory backend.
    **kwargs : object
        Additional keyword options forwarded to the operation kernel.

    Returns
    -------
    Tensor
        Elementwise cosine with the input shape, interpreting values in
        radians.

    Examples
    --------
    >>> cos(Tensor([0.0])).tolist()
    [1.0]
    """
    return apply("cos", tensor, **kwargs)


def tan(tensor: Any, **kwargs: Any) -> Tensor:
    r"""Compute tangent in radians, with backward :math:`G/\cos^2x`.

    Parameters
    ----------
    tensor : Tensor or array_like
        Tensor or array-like values; constants use the current factory backend.
    **kwargs : object
        Additional keyword options forwarded to the operation kernel.

    Returns
    -------
    Tensor
        Elementwise tangent with the input shape, interpreting values
        in radians.

    Examples
    --------
    >>> tan(Tensor([0.0])).tolist()
    [0.0]
    """
    return apply("tan", tensor, **kwargs)


def sigmoid(tensor: Any, **kwargs: Any) -> Tensor:
    r"""Compute the stable logistic function using native or composed execution.

    Parameters
    ----------
    tensor : Tensor or array_like
        Tensor or array-like values; constants use the current factory backend.
    **kwargs : object
        Additional keyword options forwarded to the operation kernel.

    Returns
    -------
    Tensor
        Probabilities between zero and one with the input shape. Finite
        extreme inputs use a stable evaluation.

    Notes
    -----
    .. math::

        y=(1+e^{-x})^{-1},\qquad \bar x=Gy(1-y).

    Examples
    --------
    >>> sigmoid(Tensor([0.0])).tolist()
    [0.5]
    """
    return apply("sigmoid", tensor, **kwargs)


def sign(tensor: Any) -> Tensor:
    r"""Return the sign with a zero derivative at the discontinuity.

    Parameters
    ----------
    tensor : Tensor or array_like
        Tensor or array-like values; constants use the current factory backend.

    Returns
    -------
    Tensor
        Values -1, 0, or 1 with the input shape; NaNs follow the
        backend convention.

    Notes
    -----
    .. math::

        \operatorname{sign}(x)=
        \begin{cases}-1&x<0\\0&x=0\\1&x>0\end{cases},\qquad \bar x=0.

    The zero derivative at the origin is a convention, matching PyTorch.

    Examples
    --------
    >>> sign(Tensor([-3.0, 0.0, 4.0])).tolist()
    [-1.0, 0.0, 1.0]
    """
    return apply("sign", tensor)


def abs(tensor: Any) -> Tensor:
    r"""Return absolute values, with zero derivative at the origin.

    Parameters
    ----------
    tensor : Tensor or array_like
        Tensor or array-like values; constants use the current factory backend.

    Returns
    -------
    Tensor
        Nonnegative absolute values with the input shape and dtype.

    Notes
    -----
    .. math::

        y=|x|,\qquad \bar x=G\operatorname{sign}(x).

    Examples
    --------
    >>> abs(Tensor([-2.0, 3.0])).tolist()
    [2.0, 3.0]
    """
    return apply("absolute", tensor)


def maximum(left: Any, right: Any, **kwargs: Any) -> Tensor:
    r"""Take elementwise maxima with shared exact-tie gradients.

    Parameters
    ----------
    left : Tensor or array_like
        Left operand; Tensor or broadcastable array-like constant.
    right : Tensor or array_like
        Right operand; Tensor or broadcastable array-like constant.
    **kwargs : object
        Additional keyword options forwarded to the operation kernel.

    Returns
    -------
    Tensor
        Larger values at each broadcast position, with promoted operand
        dtype.

    Notes
    -----
    .. math::

        y=\max(a,b),\quad
        \bar a=G\left(\mathbf{1}_{a>b}+\tfrac12\mathbf{1}_{a=b}\right),\quad
        \bar b=G\left(\mathbf{1}_{b>a}+\tfrac12\mathbf{1}_{a=b}\right).

    Broadcast dimensions are summed before either gradient is accumulated.

    If either operand is NaN, both operands receive the incoming sensitivity
    at that position. This explicitly follows PyTorch's NaN-gradient
    convention rather than choosing an arbitrary winner.

    Examples
    --------
    >>> maximum(Tensor([1.0, 4.0]), 2).tolist()
    [2.0, 4.0]
    """
    return apply("maximum", left, right, **kwargs)


def minimum(left: Any, right: Any, **kwargs: Any) -> Tensor:
    r"""Take elementwise minima with shared exact-tie gradients.

    Parameters
    ----------
    left : Tensor or array_like
        Left operand; Tensor or broadcastable array-like constant.
    right : Tensor or array_like
        Right operand; Tensor or broadcastable array-like constant.
    **kwargs : object
        Additional keyword options forwarded to the operation kernel.

    Returns
    -------
    Tensor
        Smaller values at each broadcast position, with promoted
        operand dtype.

    Notes
    -----
    .. math::

        y=\min(a,b),\quad
        \bar a=G\left(\mathbf{1}_{a<b}+\tfrac12\mathbf{1}_{a=b}\right).

    The other operand uses the reversed strict comparison. Unequal nearby
    values are never treated as ties.

    If either operand is NaN, both operands receive the incoming sensitivity
    at that position. This explicitly follows PyTorch's NaN-gradient
    convention rather than choosing an arbitrary winner.

    Examples
    --------
    >>> minimum(Tensor([1.0, 4.0]), 2).tolist()
    [1.0, 2.0]
    """
    return apply("minimum", left, right, **kwargs)


def matmul(left: Any, right: Any, **kwargs: Any) -> Tensor:
    r"""Multiply vectors, matrices, or broadcast batches.

    Parameters
    ----------
    left : Tensor or array_like
        Left operand; Tensor or broadcastable array-like constant.
    right : Tensor or array_like
        Right operand; Tensor or broadcastable array-like constant.
    **kwargs : object
        Additional keyword options forwarded to the operation kernel.

    Returns
    -------
    Tensor
        Vector dot product, matrix product, or broadcast batch of
        matrix products. Two vectors yield a scalar.

    Raises
    ------
    ValueError
        If either operand is scalar, contracted dimensions differ, batch
        dimensions cannot broadcast, or operands use different backends.

    Notes
    -----
    .. math::

        Y=AB,\qquad \bar A=GB^\mathsf{T},\quad \bar B=A^\mathsf{T}G.

    Transpose only matrix axes; sum broadcast batch dimensions in backward.

    Examples
    --------
    >>> matmul(Tensor([1.0, 2.0]), Tensor([3.0, 4.0])).tolist()
    11.0
    >>> matmul(ones((2, 3)), ones((3, 4))).shape
    (2, 4)
    """
    return apply("matmul", left, right, **kwargs)


def fma(left: Any, right: Any, bias: Any) -> Tensor:
    r"""Compose a matrix product and bias addition without promising fusion.

    Parameters
    ----------
    left : Tensor or array_like
        Left operand; Tensor or broadcastable array-like constant.
    right : Tensor or array_like
        Right operand; Tensor or broadcastable array-like constant.
    bias : Tensor or array_like
        Bias tensor or constant broadcastable to the matrix-product output.

    Returns
    -------
    Tensor
        Matrix product plus the broadcast bias, recorded as the
        composition of matmul and addition.

    Notes
    -----
    .. math::

        Y=AB+C,\qquad \bar A=GB^{\mathsf T},\qquad
        \bar B=A^{\mathsf T}G.

    The bias gradient sums G over broadcast dimensions. This is a composition,
    not a promise of one instruction or one floating-point rounding.

    Examples
    --------
    >>> fma(Tensor([[1.0, 2.0]]), Tensor([[3.0], [4.0]]), 1).tolist()
    [[12.0]]
    """
    return matmul(left, right) + bias


def cosh(tensor: Any) -> Tensor:
    r"""Compose :math:`\cosh x=(e^x+e^{-x})/2`, with derivative sinh(x).

    Parameters
    ----------
    tensor : Tensor or array_like
        Tensor or array-like values; constants use the current factory backend.

    Returns
    -------
    Tensor
        Elementwise hyperbolic cosine with the input shape. The
        exponential composition can overflow for large magnitudes.

    Examples
    --------
    >>> cosh(Tensor([0.0])).tolist()
    [1.0]
    """
    return (exp(tensor) + exp(-tensor)) / 2


def sinh(tensor: Any) -> Tensor:
    r"""Compose :math:`\sinh x=(e^x-e^{-x})/2`, with derivative cosh(x).

    Parameters
    ----------
    tensor : Tensor or array_like
        Tensor or array-like values; constants use the current factory backend.

    Returns
    -------
    Tensor
        Elementwise hyperbolic sine with the input shape. The
        exponential composition can overflow for large magnitudes.

    Examples
    --------
    >>> sinh(Tensor([0.0])).tolist()
    [0.0]
    """
    return (exp(tensor) - exp(-tensor)) / 2


def reshape(
    tensor: Any, newshape: int | tuple[int, ...], order: str = "C"
) -> Tensor:
    r"""Reshape values and invert the same traversal order in backward.

    Parameters
    ----------
    tensor : Tensor or array_like
        Tensor or array-like values; constants use the current factory backend.
    newshape : int or tuple[int, ...]
        Output dimensions; one dimension may be -1 to infer its size.
    order : str, optional
        Traversal order: C for row-major, F for column-major, A for native
        order.

    Returns
    -------
    Tensor
        Tensor with the requested shape and unchanged element count,
        connected to the input gradient graph.

    Notes
    -----
    .. math::

        Y=\operatorname{reshape}(X,s),\qquad
        \bar X=\operatorname{reshape}(G,\operatorname{shape}(X)).

    Both maps use the same C or F traversal order so each value retains its
    association with its original input position.

    Examples
    --------
    >>> reshape(Tensor([1.0, 2.0, 3.0, 4.0]), (2, 2)).tolist()
    [[1.0, 2.0], [3.0, 4.0]]
    """
    return apply("reshape", tensor, newshape=newshape, order=order)


def transpose(tensor: Any, axes: tuple[int, ...] | None = None) -> Tensor:
    r"""Permute axes and invert their order during backward.

    Parameters
    ----------
    tensor : Tensor or array_like
        Tensor or array-like values; constants use the current factory backend.
    axes : tuple[int, ...] or None, optional
        Axis permutation; None reverses all dimensions.

    Returns
    -------
    Tensor
        Tensor with dimensions permuted by axes; the dtype and element
        count are unchanged.

    Notes
    -----
    .. math::

        Y=\operatorname{permute}(X,p),\qquad
        \bar X=\operatorname{permute}(G,p^{-1}).

    Negative axes are normalized before constructing the inverse permutation.

    Examples
    --------
    >>> transpose(Tensor([[1.0, 2.0], [3.0, 4.0]])).tolist()
    [[1.0, 3.0], [2.0, 4.0]]
    """
    return apply("transpose", tensor, axes=axes)


def sum(
    tensor: Any,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
    **kwargs: Any,
) -> Tensor:
    r"""Sum a reduction group, broadcasting :math:`G` to every member.

    Parameters
    ----------
    tensor : Tensor or array_like
        Tensor or array-like values; constants use the current factory backend.
    axis : int or tuple[int, ...] or None, optional
        Axes to reduce or normalize; None selects all axes.
    keepdims : bool, optional
        Keep reduced axes as dimensions of size one.
    **kwargs : object
        Additional keyword options forwarded to the operation kernel.

    Returns
    -------
    Tensor
        Sums with selected dimensions removed or retained as ones.
        Integer accumulation uses int64, or uint64 for unsigned inputs.

    Notes
    -----
    An axis of None reduces every dimension; () selects no dimensions.
    Negative indices count from the last axis. keepdims retains the
    selected positions as size-one dimensions, which is useful when the
    result must broadcast back against the input.

    Examples
    --------
    >>> x = Tensor([[1.0, 2.0], [3.0, 4.0]])
    >>> sum(x, axis=0).tolist()
    [4.0, 6.0]
    >>> sum(x, axis=1, keepdims=True).shape
    (2, 1)
    """
    return apply("sum", tensor, axis=axis, keepdims=keepdims, **kwargs)


def mean(
    tensor: Any,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> Tensor:
    r"""Average a reduction group of N values.

    Parameters
    ----------
    tensor : Tensor or array_like
        Tensor or array-like values; constants use the current factory backend.
    axis : int or tuple[int, ...] or None, optional
        Axes to reduce or normalize; None selects all axes.
    keepdims : bool, optional
        Keep reduced axes as dimensions of size one.

    Returns
    -------
    Tensor
        Averages with selected dimensions removed or retained as ones.
        Integer inputs are promoted to float64.

    Warns
    -----
    RuntimeWarning
        If a selected reduction group has zero elements.

    Notes
    -----
    .. math::

        y=\frac1N\sum_i x_i,\qquad \bar x_i=\frac GN.

    An axis of None reduces every dimension; () selects no dimensions.
    Negative indices count from the last axis. keepdims retains the
    selected positions as size-one dimensions, which is useful when the
    result must broadcast back against the input.

    Examples
    --------
    >>> mean(Tensor([[1.0, 3.0], [5.0, 7.0]]), axis=1).tolist()
    [2.0, 6.0]
    """
    return apply("mean", tensor, axis=axis, keepdims=keepdims)


def max(
    tensor: Any,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
    **kwargs: Any,
) -> Tensor:
    r"""Reduce maxima and share gradients among exactly tied winners.

    Parameters
    ----------
    tensor : Tensor or array_like
        Tensor or array-like values; constants use the current factory backend.
    axis : int or tuple[int, ...] or None, optional
        Axes to reduce or normalize; None selects all axes.
    keepdims : bool, optional
        Keep reduced axes as dimensions of size one.
    **kwargs : object
        Additional keyword options forwarded to the operation kernel.

    Returns
    -------
    Tensor
        Largest value in each reduction group, with selected dimensions
        removed or retained as ones.

    Raises
    ------
    ValueError
        If a selected reduction group is empty or axes are invalid.

    Notes
    -----
    .. math::

        y=\max_i x_i,\qquad
        m=\sum_j\mathbf{1}_{x_j=y},\qquad
        \bar x_i=\frac Gm\mathbf{1}_{x_i=y}.

    Each selected reduction group has its own output y and tie count m.

    An axis of None reduces every dimension; () selects no dimensions.
    Negative indices count from the last axis. keepdims retains the
    selected positions as size-one dimensions, which is useful when the
    result must broadcast back against the input.

    Examples
    --------
    >>> max(Tensor([[1.0, 5.0], [3.0, 2.0]]), axis=0).tolist()
    [3.0, 5.0]
    """
    return apply("max", tensor, axis=axis, keepdims=keepdims, **kwargs)


def min(
    tensor: Any,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
    **kwargs: Any,
) -> Tensor:
    r"""Reduce minima and share gradients among exactly tied winners.

    Parameters
    ----------
    tensor : Tensor or array_like
        Tensor or array-like values; constants use the current factory backend.
    axis : int or tuple[int, ...] or None, optional
        Axes to reduce or normalize; None selects all axes.
    keepdims : bool, optional
        Keep reduced axes as dimensions of size one.
    **kwargs : object
        Additional keyword options forwarded to the operation kernel.

    Returns
    -------
    Tensor
        Smallest value in each reduction group, with selected
        dimensions removed or retained as ones.

    Raises
    ------
    ValueError
        If a selected reduction group is empty or axes are invalid.

    Notes
    -----
    .. math::

        y=\min_i x_i,\qquad
        \bar x_i=\frac{G\,\mathbf{1}_{x_i=y}}{\sum_j\mathbf{1}_{x_j=y}}.

    Reduced dimensions are restored before the output sensitivity is broadcast.

    An axis of None reduces every dimension; () selects no dimensions.
    Negative indices count from the last axis. keepdims retains the
    selected positions as size-one dimensions, which is useful when the
    result must broadcast back against the input.

    Examples
    --------
    >>> min(Tensor([[1.0, 5.0], [3.0, 2.0]]), axis=1).tolist()
    [1.0, 2.0]
    """
    return apply("min", tensor, axis=axis, keepdims=keepdims, **kwargs)


def std(
    tensor: Any,
    axis: int | tuple[int, ...] | None = None,
    ddof: int = 0,
    keepdims: bool = False,
) -> Tensor:
    r"""Compute corrected standard deviation with a zero-variance convention.

    Parameters
    ----------
    tensor : Tensor or array_like
        Tensor or array-like values; constants use the current factory backend.
    axis : int or tuple[int, ...] or None, optional
        Axes to reduce or normalize; None selects all axes.
    ddof : int, optional
        Correction subtracted from the sample count in the variance divisor.
    keepdims : bool, optional
        Keep reduced axes as dimensions of size one.

    Returns
    -------
    Tensor
        Standard deviations with selected dimensions removed or
        retained as ones. Integer inputs are promoted to float64.

    Notes
    -----
    .. math::

        \mu=\frac1N\sum_i x_i,\qquad
        s=\sqrt{\frac{\sum_i(x_i-\mu)^2}{\max(N-\mathrm{ddof},0)}},\qquad
        \bar x_i=\frac{G(x_i-\mu)}{(\max(N-\mathrm{ddof},0))s}.

    The derivative at s=0 is defined as zero. Each selected reduction group
    has its own sample count. A nonpositive effective divisor produces NaN
    for constant groups and infinity for nonconstant groups. Such gradients
    are undefined.

    An axis of None reduces every dimension; () selects no dimensions.
    Negative indices count from the last axis. keepdims retains the
    selected positions as size-one dimensions, which is useful when the
    result must broadcast back against the input.

    Examples
    --------
    >>> std(Tensor([1.0, 3.0])).tolist()
    1.0
    """
    return apply("std", tensor, axis=axis, ddof=ddof, keepdims=keepdims)


def where(condition: Any, left: Any, right: Any) -> Tensor:
    r"""Select values and route gradients only through the chosen branch.

    Parameters
    ----------
    condition : Tensor or array_like
        Boolean Tensor or array-like mask selecting left where true.
    left : Tensor or array_like
        Left operand; Tensor or broadcastable array-like constant.
    right : Tensor or array_like
        Right operand; Tensor or broadcastable array-like constant.

    Returns
    -------
    Tensor
        Values selected from left and right with the joint broadcast
        shape and the numerical branches' promoted dtype.

    Notes
    -----
    For a boolean condition c:

    .. math::

        y=\operatorname{where}(c,a,b),\quad
        \bar a=\operatorname{where}(c,G,0),\quad
        \bar b=\operatorname{where}(c,0,G).

    Conditions are nondifferentiable. Repeated broadcast dimensions are summed
    before gradients reach the original numerical operands.

    Examples
    --------
    >>> x = Tensor([-2.0, 3.0])
    >>> where(x > 0, x, 0).tolist()
    [0.0, 3.0]
    """
    requested = condition.backend if isinstance(condition, Tensor) else None
    branches, backend = _inputs((left, right), backend=requested)
    condition = _as_tensor(condition, backend, DType.bool)

    if condition.dtype != DType.bool:
        condition = condition._cast(DType.bool)

    left, right = branches
    tensors = (condition, left, right)
    _broadcast_shape(*(tensor.shape for tensor in tensors))
    dtype = promote(left.dtype, right.dtype)
    data = execute(
        backend,
        "where",
        condition._data,
        left._cast(dtype)._data,
        right._cast(dtype)._data,
    )
    tracking = left.track_gradient or right.track_gradient
    result = Tensor._from_data(
        data,
        backend,
        tracking=tracking,
        parents=list(tensors) if tracking else None,
        op_name="where",
    )

    if tracking:
        result.backward_fn = _Node(
            "where",
            tensors,
            {},
            tuple(backend.copy(x._data) for x in tensors),
            backend.copy(result._data),
        )

    return result


def _factory(
    operation: str,
    shape: int | tuple[int, ...],
    dtype: Any,
    tracking: bool,
    backend: str | Backend | None,
    **kwargs: Any,
) -> Tensor:
    """Allocate one independent leaf on the requested factory backend.

    Parameters
    ----------
    operation : str
        Logical operation name used to select a kernel and gradient rule.
    shape : int or tuple[int, ...]
        Requested dimensions; an integer specifies a one-dimensional shape.
    dtype : DType or str or dtype
        Portable dtype name or supported library dtype; see DType.
    tracking : bool
        Whether this floating-point tensor participates in differentiation.
    backend : str or Backend or None
        Adapter or registered name; None uses the current factory default.
    **kwargs : object
        Additional keyword options forwarded to the operation kernel.

    Returns
    -------
    Tensor
        Independent leaf with the requested dimensions, dtype, gradient
        setting, and resolved storage backend.
    """
    backend = get_backend(backend)
    kind = as_dtype(dtype)
    data = execute(
        backend,
        operation,
        shape=(int(shape),) if isinstance(shape, Integral) else tuple(shape),
        dtype=kind.value,
        **kwargs,
    )
    return Tensor._from_data(data, backend, tracking=tracking)


def ones(
    shape: int | tuple[int, ...],
    dtype: Any = DType.float32,
    track_gradient: bool = False,
    *,
    backend: str | Backend | None = None,
    **kwargs: Any,
) -> Tensor:
    """Create a constant one leaf in an explicit dtype and backend.

    Parameters
    ----------
    shape : int or tuple[int, ...]
        Requested dimensions; an integer specifies a one-dimensional shape.
    dtype : DType or str or dtype, optional
        Portable dtype name or supported library dtype; see DType.
    track_gradient : bool, optional
        Whether the floating-point leaf should accumulate gradients.
    backend : str or Backend or None, optional
        Adapter or registered name; None uses the current factory default.
    **kwargs : object
        Additional keyword options forwarded to the operation kernel.

    Returns
    -------
    Tensor
        Independent leaf filled with ones, using the requested shape,
        dtype, and backend.

    Examples
    --------
    >>> ones((2, 1)).tolist()
    [[1.0], [1.0]]
    """
    return _factory(
        "full", shape, dtype, track_gradient, backend, fill_value=1, **kwargs
    )


def zeros(
    shape: int | tuple[int, ...],
    dtype: Any = DType.float32,
    track_gradient: bool = False,
    *,
    backend: str | Backend | None = None,
    **kwargs: Any,
) -> Tensor:
    """Create a constant zero leaf in an explicit dtype and backend.

    Parameters
    ----------
    shape : int or tuple[int, ...]
        Requested dimensions; an integer specifies a one-dimensional shape.
    dtype : DType or str or dtype, optional
        Portable dtype name or supported library dtype; see DType.
    track_gradient : bool, optional
        Whether the floating-point leaf should accumulate gradients.
    backend : str or Backend or None, optional
        Adapter or registered name; None uses the current factory default.
    **kwargs : object
        Additional keyword options forwarded to the operation kernel.

    Returns
    -------
    Tensor
        Independent leaf filled with zeros, using the requested shape,
        dtype, and backend.

    Examples
    --------
    >>> zeros((2,)).tolist()
    [0.0, 0.0]
    """
    return _factory(
        "full", shape, dtype, track_gradient, backend, fill_value=0, **kwargs
    )


def empty(
    shape: int | tuple[int, ...],
    dtype: Any = DType.float32,
    track_gradient: bool = False,
    *,
    backend: str | Backend | None = None,
    **kwargs: Any,
) -> Tensor:
    """Allocate an uninitialized leaf; its values have no promised meaning.

    Parameters
    ----------
    shape : int or tuple[int, ...]
        Requested dimensions; an integer specifies a one-dimensional shape.
    dtype : DType or str or dtype, optional
        Portable dtype name or supported library dtype; see DType.
    track_gradient : bool, optional
        Whether the floating-point leaf should accumulate gradients.
    backend : str or Backend or None, optional
        Adapter or registered name; None uses the current factory default.
    **kwargs : object
        Additional keyword options forwarded to the operation kernel.

    Returns
    -------
    Tensor
        Independent leaf with uninitialized values. Read it only after
        assigning every element.

    Examples
    --------
    >>> x = empty((2,))
    >>> x.assign([4.0, 5.0]).tolist()
    [4.0, 5.0]
    """
    return _factory("empty", shape, dtype, track_gradient, backend, **kwargs)


def ones_like(
    tensor: Tensor,
    dtype: Any = DType.float32,
    track_gradient: bool = False,
    **kwargs: Any,
) -> Tensor:
    """Create ones with matching shape/backend and the legacy float32 default.

    Parameters
    ----------
    tensor : Tensor
        Input tensor on the backend that owns the computation.
    dtype : DType or str or dtype, optional
        Portable dtype name or supported library dtype; see DType.
    track_gradient : bool, optional
        Whether the floating-point leaf should accumulate gradients.
    **kwargs : object
        Additional keyword options forwarded to the operation kernel.

    Returns
    -------
    Tensor
        Independent ones with the input shape and backend. The default
        dtype is float32; dtype=None preserves the input dtype.

    Examples
    --------
    >>> x = Tensor([1.0, 2.0], dtype="float64")
    >>> ones_like(x).dtype.value
    'float32'
    >>> ones_like(x, dtype=None).dtype.value
    'float64'
    """
    return ones(
        tensor.shape,
        dtype or tensor.dtype,
        track_gradient,
        backend=tensor.backend,
        **kwargs,
    )


def zeros_like(
    tensor: Tensor,
    dtype: Any = DType.float32,
    track_gradient: bool = False,
    **kwargs: Any,
) -> Tensor:
    """Create zeros with matching shape and backend.

    Parameters
    ----------
    tensor : Tensor
        Input tensor on the backend that owns the computation.
    dtype : DType or str or dtype, optional
        Portable dtype name or supported library dtype; see DType.
    track_gradient : bool, optional
        Whether the floating-point leaf should accumulate gradients.
    **kwargs : object
        Additional keyword options forwarded to the operation kernel.

    Returns
    -------
    Tensor
        Independent zeros with the input shape and backend. The default
        dtype is float32; dtype=None preserves the input dtype.

    Examples
    --------
    >>> zeros_like(Tensor([[1.0, 2.0]])).tolist()
    [[0.0, 0.0]]
    """
    return zeros(
        tensor.shape,
        dtype or tensor.dtype,
        track_gradient,
        backend=tensor.backend,
        **kwargs,
    )


def empty_like(
    tensor: Tensor,
    dtype: Any = DType.float32,
    track_gradient: bool = False,
    **kwargs: Any,
) -> Tensor:
    """Allocate matching shape and backend without initializing numerical values.

    Parameters
    ----------
    tensor : Tensor
        Input tensor on the backend that owns the computation.
    dtype : DType or str or dtype, optional
        Portable dtype name or supported library dtype; see DType.
    track_gradient : bool, optional
        Whether the floating-point leaf should accumulate gradients.
    **kwargs : object
        Additional keyword options forwarded to the operation kernel.

    Returns
    -------
    Tensor
        Independent uninitialized tensor with the input shape and
        backend. The default dtype is float32; dtype=None preserves the
        input dtype.

    Examples
    --------
    >>> x = empty_like(Tensor([1.0, 2.0]))
    >>> x.assign([5.0, 6.0]).tolist()
    [5.0, 6.0]
    """
    return empty(
        tensor.shape,
        dtype or tensor.dtype,
        track_gradient,
        backend=tensor.backend,
        **kwargs,
    )
