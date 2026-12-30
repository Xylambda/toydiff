"""Operations and their derivative rules.

G denotes the gradient arriving from a result. A barred input is the
contribution sent back to that input. If an operation repeated values, backward
sums those contributions back to the original input shape.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable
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
from toydiff.grad_mode import is_grad_enabled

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
    """Check reduction axes and turn negative axes into positive ones.

    Parameters
    ----------
    tensor : Tensor
        Input tensor.
    axis : int or tuple[int, ...] or None
        Dimensions to combine; None selects all.

    Returns
    -------
    tuple of int
        Selected axes, all nonnegative. () means no axes.

    Raises
    ------
    ValueError
        If an axis entry is nonintegral, out of range, or repeated after
        normalization.
    TypeError
        If axis is neither an integer nor an iterable of axis entries.

    Notes
    -----
    Negative axes count from the end: -1 is the last dimension. None selects
    all dimensions, while () selects none. Duplicate axes are rejected.

    Scalars have no dimensions. A single axis of 0 or -1 is accepted for NumPy
    compatibility and becomes (). Only the shape is read.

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
    """Convert constants and choose the inputs' backend.

    Parameters
    ----------
    values : tuple of object
        Operands to normalize; existing tensors determine the backend.
    backend : str or Backend or None, optional
        Backend name or object; None uses the current choice.

    Returns
    -------
    inputs : tuple of Tensor
        Original tensors, with constants converted to tensors.
    backend : Backend
        Backend shared by the inputs.

    Notes
    -----
    The first Tensor chooses the backend. Other tensors must use the same one.
    Python numbers usually keep that tensor's dtype; a float combined with
    integer storage uses float64. A Python integer combined with boolean
    storage uses int64.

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
    """Find the shape that all inputs can share.

    Parameters
    ----------
    *shapes : tuple[int, ...]
        Operand shapes whose dimensions must broadcast together.

    Returns
    -------
    tuple of int
        Joint elementwise output shape, or () when every supplied shape is
        scalar or no shapes are supplied.

    Raises
    ------
    ValueError
        If aligned dimensions contain unequal sizes other than one.

    Notes
    -----
    Compare dimensions from right to left. Sizes must match, or one must be 1.
    Missing dimensions count as 1. A zero can match a 1, giving zero. No arrays
    are read or created here.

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
    """Check whether input shapes fit the operation.

    Parameters
    ----------
    operation : str
        Operation name, such as "add".
    inputs : tuple[Tensor, ...]
        Saved input tensors.

    Returns
    -------
    None
        Leave the operands unchanged when their shapes satisfy the
        operation's shape requirements.

    Notes
    -----
    Matrix products need matching inner dimensions and compatible batch shapes.
    Other pairs use elementwise broadcasting. The backend checks any remaining
    operation-specific requirements.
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
    """Run an operation and save its gradient rule when needed.

    Parameters
    ----------
    operation : str
        Operation name, such as "add".
    *values : Tensor or array_like
        Tensor operands or constants converted on the operand backend.
    **attributes : object
        Options such as axes, shapes, or indices.

    Returns
    -------
    Tensor
        Operation result, with gradient history when tracking is enabled.

    Notes
    -----
    Convert inputs, choose a common dtype, and check shapes before calling the
    backend. If needed, save one gradient rule and copies of the values it
    needs. The where condition stays boolean.

    Examples
    --------
    >>> apply("multiply", Tensor([2.0, 3.0]), 2).tolist()
    [4.0, 6.0]
    """
    condition: Tensor | None = None

    if operation == "where":
        mask, left, right = values
        requested = mask.backend if isinstance(mask, Tensor) else None
        inputs, backend = _inputs((left, right), backend=requested)
        condition = _as_tensor(mask, backend, DType.bool)._cast(DType.bool)
    else:
        inputs, backend = _inputs(values)

    if operation != "concatenate":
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

    if condition is not None:
        inputs = (condition, *inputs)
        data.insert(0, condition._data)
        _broadcast_shape(*(tensor.shape for tensor in inputs))

    if operation == "copy":
        output = backend.copy(data[0])
    else:
        output = execute(backend, operation, *data, **attributes)

    if operation == "sum" and not dtype.floating:
        accumulator = DType.uint64 if dtype.startswith("uint") else DType.int64
        output = backend.array(output, accumulator, copy=False)

    tracking = (
        is_grad_enabled()
        and operation not in _COMPARISONS
        and any(t.track_gradient for t in inputs)
    )
    result = Tensor._from_data(
        output,
        backend,
        tracking=tracking,
        parents=list(inputs) if tracking else None,
        op_name=operation if is_grad_enabled() else None,
    )

    if tracking:
        result.backward_fn = _Node(
            operation,
            inputs,
            attributes,
            tuple(t._data for t in inputs),
            result._data,
        )

    return result


@dataclass(slots=True)
class _Node:
    """Remember one operation for backward.

    Attributes
    ----------
    operation : str
        Logical operation whose shared derivative rule is applied.
    inputs : tuple of Tensor
        Original operands that receive accumulated gradient contributions.
    attributes : dict of str to object
        Forward options, copied to isolate mutable indices or permutations.
    saved : tuple of object
        Input arrays retained from forward evaluation.
    output : object
        Output array retained from forward evaluation.
    tracked_inputs : tuple of bool
        Tracking choices captured at forward evaluation; later changes to a
        leaf cannot invent a missing gradient edge.

    Notes
    -----
    Keep input tensors, copied values, and the rule name. The result holds this
    record, so the record does not hold the result tensor. This avoids a
    reference cycle. Saved write counters let backward detect later edits.
    """

    operation: str
    inputs: tuple[Tensor, ...]
    attributes: dict[str, Any]
    saved: tuple[Any, ...]
    output: Any
    tracked_inputs: tuple[bool, ...] = field(init=False)
    versions: tuple[int, ...] = field(init=False)

    def __post_init__(self) -> None:
        """Copy indexing and axis options so later edits cannot change backward.

        Returns
        -------
        None
            Copies mutable forward attributes so later caller edits cannot
            change the saved backward rule.
        """
        if self.attributes:
            self.attributes = deepcopy(self.attributes)
        self.tracked_inputs = tuple(t.track_gradient for t in self.inputs)
        self.versions = tuple(t._version for t in self.inputs)

    def validate(self, result: Tensor) -> None:
        """Check write counters before backward changes any gradient.

        Parameters
        ----------
        result : Tensor
            Live output tensor associated with this record.

        Returns
        -------
        None
            Leave the calculation history and gradients unchanged when no writes
            have occurred.

        Raises
        ------
        InplaceModificationError
            If an operand or output was written after forward.
        """
        if result._version:
            raise InplaceModificationError("The output changed after forward")

        for tensor, version in zip(self.inputs, self.versions):
            if tensor._version != version:
                raise InplaceModificationError(
                    "An operand changed after forward"
                )

    def __call__(self, gradient: Tensor, result: Tensor) -> None:
        """Calculate one input gradient after checking for changed tensors.

        Parameters
        ----------
        gradient : Tensor
            Gradient arriving from the result.
        result : Tensor
            Forward result receiving the incoming gradient.

        Returns
        -------
        None
            Accumulates local gradient contributions on forward-tracked
            operands.

        Notes
        -----
        Tensor.backward validates all records before invoking any of them.
        Half-precision operands and gradients use float32 working values;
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
    """Sum repeated gradient values back to the input shape.

    Parameters
    ----------
    tensor : Tensor
        Input tensor.
    shape : tuple of int
        Original operand dimensions before the forward broadcast or reduction.

    Returns
    -------
    Tensor
        Gradient summed to the original input shape.

    Notes
    -----
    Broadcasting repeats values. Backward adds the repeated contributions to
    recover the original input shape. shape must be the tuple from a valid
    earlier broadcast.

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
    """Restore removed axes and repeat values to the input shape.

    Parameters
    ----------
    tensor : Tensor
        Input tensor.
    shape : tuple of int
        Original operand dimensions before the forward broadcast or reduction.
    axes : tuple of int
        Normalized reduction axes whose dimensions must be restored.
    keepdims : bool
        Keep combined dimensions with length one.

    Returns
    -------
    Tensor
        Values repeated to fill the original input shape.

    Notes
    -----
    Put removed dimensions back as length-one axes, then repeat the values to
    fill the original shape. With keepdims=True, the axes already exist.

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
    """Pass the gradient through unchanged.

    Parameters
    ----------
    index : int
        Which input to differentiate.
    inputs : tuple[Tensor, ...]
        Saved input tensors.
    output : Tensor
        Saved result.
    gradient : Tensor
        Gradient arriving from the result.
    attrs : dict of str to object
        Operation options; "_op" gives its name.

    Returns
    -------
    Tensor
        The incoming gradient, unchanged.
    """
    return gradient


def _subtract_vjp(
    index: int,
    inputs: tuple[Tensor, ...],
    output: Tensor,
    gradient: Tensor,
    attrs: dict[str, Any],
) -> Tensor:
    """Negate the gradient for the subtracted input.

    Parameters
    ----------
    index : int
        Which input to differentiate.
    inputs : tuple[Tensor, ...]
        Saved input tensors.
    output : Tensor
        Saved result.
    gradient : Tensor
        Gradient arriving from the result.
    attrs : dict of str to object
        Operation options; "_op" gives its name.

    Returns
    -------
    Tensor
        The gradient, negated for the right input.
    """
    return gradient if index == 0 else -gradient


def _multiply_vjp(
    index: int,
    inputs: tuple[Tensor, ...],
    output: Tensor,
    gradient: Tensor,
    attrs: dict[str, Any],
) -> Tensor:
    """Multiply the gradient by the other input.

    Parameters
    ----------
    index : int
        Which input to differentiate.
    inputs : tuple[Tensor, ...]
        Saved input tensors.
    output : Tensor
        Saved result.
    gradient : Tensor
        Gradient arriving from the result.
    attrs : dict of str to object
        Operation options; "_op" gives its name.

    Returns
    -------
    Tensor
        The gradient times the other input.
    """
    return gradient * inputs[1 - index]


def _divide_vjp(
    index: int,
    inputs: tuple[Tensor, ...],
    output: Tensor,
    gradient: Tensor,
    attrs: dict[str, Any],
) -> Tensor:
    """Apply the derivative of division.

    Parameters
    ----------
    index : int
        Which input to differentiate.
    inputs : tuple[Tensor, ...]
        Saved input tensors.
    output : Tensor
        Saved result.
    gradient : Tensor
        Gradient arriving from the result.
    attrs : dict of str to object
        Operation options; "_op" gives its name.

    Returns
    -------
    Tensor
        The gradient times the requested quotient derivative.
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
    """Calculate the requested base or exponent gradient.

    Parameters
    ----------
    index : int
        Which input to differentiate.
    inputs : tuple[Tensor, ...]
        Saved input tensors.
    output : Tensor
        Saved result.
    gradient : Tensor
        Gradient arriving from the result.
    attrs : dict of str to object
        Operation options; "_op" gives its name.

    Returns
    -------
    Tensor
        The requested base or exponent gradient.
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
    """Multiply by the operation's derivative.

    Parameters
    ----------
    index : int
        Which input to differentiate.
    inputs : tuple[Tensor, ...]
        Saved input tensors.
    output : Tensor
        Saved result.
    gradient : Tensor
        Gradient arriving from the result.
    attrs : dict of str to object
        Operation options; "_op" gives its name.

    Returns
    -------
    Tensor
        The gradient times the local derivative.
    """
    return gradient * _DERIVATIVES[attrs["_op"]](inputs[0], output)


def _extreme_vjp(
    index: int,
    inputs: tuple[Tensor, ...],
    output: Tensor,
    gradient: Tensor,
    attrs: dict[str, Any],
) -> Tensor:
    """Send gradients to winners and split exact ties.

    Parameters
    ----------
    index : int
        Which input to differentiate.
    inputs : tuple[Tensor, ...]
        Saved input tensors.
    output : Tensor
        Saved result.
    gradient : Tensor
        Gradient arriving from the result.
    attrs : dict of str to object
        Operation options; "_op" gives its name.

    Returns
    -------
    Tensor
        Gradients for winning values, split equally at exact ties.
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
    """Spread a reduced result's gradient back to its inputs.

    Parameters
    ----------
    index : int
        Which input to differentiate.
    inputs : tuple[Tensor, ...]
        Saved input tensors.
    output : Tensor
        Saved result.
    gradient : Tensor
        Gradient arriving from the result.
    attrs : dict of str to object
        Operation options; "_op" gives its name.

    Returns
    -------
    Tensor
        Gradients spread back to the input shape.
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
    """Reshape the gradient to the original input shape.

    Parameters
    ----------
    index : int
        Which input to differentiate.
    inputs : tuple[Tensor, ...]
        Saved input tensors.
    output : Tensor
        Saved result.
    gradient : Tensor
        Gradient arriving from the result.
    attrs : dict of str to object
        Operation options; "_op" gives its name.

    Returns
    -------
    Tensor
        Gradient reshaped to the original input dimensions.

    Notes
    -----
    Backward supplies the saved inputs and the arriving gradient. The caller
    sums repeated contributions to match the original input shape, then adds
    them to its gradient. These steps do not record another gradient history.

    Order A follows the original input's memory order. The arriving gradient
    may have a different layout, so the like argument tells the backend which
    input to follow. The engine does not need to inspect library array flags.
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
    """Undo the forward axis permutation.

    Parameters
    ----------
    index : int
        Which input to differentiate.
    inputs : tuple[Tensor, ...]
        Saved input tensors.
    output : Tensor
        Saved result.
    gradient : Tensor
        Gradient arriving from the result.
    attrs : dict of str to object
        Operation options; "_op" gives its name.

    Returns
    -------
    Tensor
        Gradient with the forward axis permutation undone.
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
    """Calculate one input's matrix-product gradient.

    Parameters
    ----------
    index : int
        Which input to differentiate.
    inputs : tuple[Tensor, ...]
        Saved input tensors.
    output : Tensor
        Saved result.
    gradient : Tensor
        Gradient arriving from the result.
    attrs : dict of str to object
        Operation options; "_op" gives its name.

    Returns
    -------
    Tensor
        One input's gradient; the caller sums repeated batch contributions.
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
    """Add selected gradients back to their original positions.

    Parameters
    ----------
    index : int
        Which input to differentiate.
    inputs : tuple[Tensor, ...]
        Saved input tensors.
    output : Tensor
        Saved result.
    gradient : Tensor
        Gradient arriving from the result.
    attrs : dict of str to object
        Operation options; "_op" gives its name.

    Returns
    -------
    Tensor
        Input-shaped gradient, adding contributions for repeated indices.
    """
    return apply(
        "scatter_add", gradient, shape=inputs[0].shape, key=attrs["key"]
    )


def _where_vjp(
    index: int,
    inputs: tuple[Tensor, ...],
    output: Tensor,
    gradient: Tensor,
    attrs: dict[str, Any],
) -> Tensor:
    """Send gradients through the selected branch.

    Parameters
    ----------
    index : int
        Which input to differentiate.
    inputs : tuple[Tensor, ...]
        Saved input tensors.
    output : Tensor
        Saved result.
    gradient : Tensor
        Gradient arriving from the result.
    attrs : dict of str to object
        Operation options; "_op" gives its name.

    Returns
    -------
    Tensor
        Gradients for the selected branch.
    """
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
    """Calculate softmax or log-softmax gradients.

    Parameters
    ----------
    index : int
        Which input to differentiate.
    inputs : tuple[Tensor, ...]
        Saved input tensors.
    output : Tensor
        Saved result.
    gradient : Tensor
        Gradient arriving from the result.
    attrs : dict of str to object
        Operation options; "_op" gives its name.

    Returns
    -------
    Tensor
        Softmax or log-softmax gradients with the input shape.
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
    broadcast_to=_identity_vjp,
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
        Extra options passed to the backend function.

    Returns
    -------
    Tensor
        Sum, using the shared shape and dtype.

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
        Extra options passed to the backend function.

    Returns
    -------
    Tensor
        Difference, using the shared shape and dtype.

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
        Extra options passed to the backend function.

    Returns
    -------
    Tensor
        Product, using the shared shape and dtype.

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
        Extra options passed to the backend function.

    Returns
    -------
    Tensor
        Quotient, using the shared shape. Integer inputs give floats.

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
        Extra options passed to the backend function.

    Returns
    -------
    Tensor
        Powers, using the shared shape. Invalid real powers follow backend
        rules.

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
        Tensor or values to turn into a tensor.
    **kwargs : object
        Extra options passed to the backend function.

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
        Tensor or values to turn into a tensor.

    Returns
    -------
    Tensor
        Exponentials with the input shape; integer inputs become float64.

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
        Tensor or values to turn into a tensor.
    **kwargs : object
        Extra options passed to the backend function.

    Returns
    -------
    Tensor
        Natural logarithms with the input shape; integer inputs become float64.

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
        Tensor or values to turn into a tensor.
    **kwargs : object
        Extra options passed to the backend function.

    Returns
    -------
    Tensor
        Sines with the input shape. Inputs are in radians.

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
        Tensor or values to turn into a tensor.
    **kwargs : object
        Extra options passed to the backend function.

    Returns
    -------
    Tensor
        Cosines with the input shape. Inputs are in radians.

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
        Tensor or values to turn into a tensor.
    **kwargs : object
        Extra options passed to the backend function.

    Returns
    -------
    Tensor
        Tangents with the input shape. Inputs are in radians.

    Examples
    --------
    >>> tan(Tensor([0.0])).tolist()
    [0.0]
    """
    return apply("tan", tensor, **kwargs)


def sigmoid(tensor: Any, **kwargs: Any) -> Tensor:
    r"""Compute the stable logistic function using backend functions or simpler
    operations.

    Parameters
    ----------
    tensor : Tensor or array_like
        Tensor or values to turn into a tensor.
    **kwargs : object
        Extra options passed to the backend function.

    Returns
    -------
    Tensor
        Values between zero and one, with the input shape.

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
        Tensor or values to turn into a tensor.

    Returns
    -------
    Tensor
        -1, 0, or 1 for each value. NaNs follow backend rules.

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
        Tensor or values to turn into a tensor.

    Returns
    -------
    Tensor
        Absolute values with the input shape and dtype.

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
        Extra options passed to the backend function.

    Returns
    -------
    Tensor
        Larger values at each position in the shared shape.

    Notes
    -----
    .. math::

        y=\max(a,b),\quad
        \bar a=G\left(\mathbf{1}_{a>b}+\tfrac12\mathbf{1}_{a=b}\right),\quad
        \bar b=G\left(\mathbf{1}_{b>a}+\tfrac12\mathbf{1}_{a=b}\right).

    Broadcast dimensions are summed before either gradient is accumulated.

    If either operand is NaN, both operands receive the incoming gradient at
    that position. This explicitly follows PyTorch's NaN-gradient convention
    rather than choosing an arbitrary winner.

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
        Extra options passed to the backend function.

    Returns
    -------
    Tensor
        Smaller values at each position in the shared shape.

    Notes
    -----
    .. math::

        y=\min(a,b),\quad
        \bar a=G\left(\mathbf{1}_{a<b}+\tfrac12\mathbf{1}_{a=b}\right).

    The other operand uses the reversed strict comparison. Unequal nearby
    values are never treated as ties.

    If either operand is NaN, both operands receive the incoming gradient at
    that position. This explicitly follows PyTorch's NaN-gradient convention
    rather than choosing an arbitrary winner.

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
        Extra options passed to the backend function.

    Returns
    -------
    Tensor
        Matrix product or vector dot product. Two vectors give a scalar.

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
        Matrix product plus the bias.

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
        Tensor or values to turn into a tensor.

    Returns
    -------
    Tensor
        Hyperbolic cosines with the input shape.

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
        Tensor or values to turn into a tensor.

    Returns
    -------
    Tensor
        Hyperbolic sines with the input shape.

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
        Tensor or values to turn into a tensor.
    newshape : int or tuple[int, ...]
        Output dimensions; one dimension may be -1 to infer its size.
    order : str, optional
        Traversal order: C for row-major, F for column-major, A for native
        order.

    Returns
    -------
    Tensor
        The same values in the requested shape, with gradients still connected.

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
        Tensor or values to turn into a tensor.
    axes : tuple[int, ...] or None, optional
        Axis permutation; None reverses all dimensions.

    Returns
    -------
    Tensor
        The same values with dimensions in the requested order.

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
        Tensor or values to turn into a tensor.
    axis : int or tuple[int, ...] or None, optional
        Dimensions to combine; None selects all.
    keepdims : bool, optional
        Keep combined dimensions with length one.
    **kwargs : object
        Extra options passed to the backend function.

    Returns
    -------
    Tensor
        Sums over the selected dimensions. Integer sums use int64 or uint64.

    Notes
    -----
    An axis of None reduces every dimension; () selects no dimensions. Negative
    indices count from the last axis. keepdims retains the selected positions
    as size-one dimensions, which is useful when the result must broadcast back
    against the input.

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
        Tensor or values to turn into a tensor.
    axis : int or tuple[int, ...] or None, optional
        Dimensions to combine; None selects all.
    keepdims : bool, optional
        Keep combined dimensions with length one.

    Returns
    -------
    Tensor
        Averages over the selected dimensions. Integer inputs become float64.

    Warns
    -----
    RuntimeWarning
        If a selected reduction group has zero elements.

    Notes
    -----
    .. math::

        y=\frac1N\sum_i x_i,\qquad \bar x_i=\frac GN.

    An axis of None reduces every dimension; () selects no dimensions. Negative
    indices count from the last axis. keepdims retains the selected positions
    as size-one dimensions, which is useful when the result must broadcast back
    against the input.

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
        Tensor or values to turn into a tensor.
    axis : int or tuple[int, ...] or None, optional
        Dimensions to combine; None selects all.
    keepdims : bool, optional
        Keep combined dimensions with length one.
    **kwargs : object
        Extra options passed to the backend function.

    Returns
    -------
    Tensor
        Largest values over the selected dimensions.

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

    An axis of None reduces every dimension; () selects no dimensions. Negative
    indices count from the last axis. keepdims retains the selected positions
    as size-one dimensions, which is useful when the result must broadcast back
    against the input.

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
        Tensor or values to turn into a tensor.
    axis : int or tuple[int, ...] or None, optional
        Dimensions to combine; None selects all.
    keepdims : bool, optional
        Keep combined dimensions with length one.
    **kwargs : object
        Extra options passed to the backend function.

    Returns
    -------
    Tensor
        Smallest values over the selected dimensions.

    Raises
    ------
    ValueError
        If a selected reduction group is empty or axes are invalid.

    Notes
    -----
    .. math::

        y=\min_i x_i,\qquad
        \bar x_i=\frac{G\,\mathbf{1}_{x_i=y}}{\sum_j\mathbf{1}_{x_j=y}}.

    Reduced dimensions are restored before the output gradient is broadcast.

    An axis of None reduces every dimension; () selects no dimensions. Negative
    indices count from the last axis. keepdims retains the selected positions
    as size-one dimensions, which is useful when the result must broadcast back
    against the input.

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
        Tensor or values to turn into a tensor.
    axis : int or tuple[int, ...] or None, optional
        Dimensions to combine; None selects all.
    ddof : int, optional
        Correction subtracted from the sample count in the variance divisor.
    keepdims : bool, optional
        Keep combined dimensions with length one.

    Returns
    -------
    Tensor
        Standard deviations over the selected dimensions.

    Notes
    -----
    .. math::

        \mu=\frac1N\sum_i x_i,\qquad
        s=\sqrt{\frac{\sum_i(x_i-\mu)^2}{\max(N-\mathrm{ddof},0)}},\qquad
        \bar x_i=\frac{G(x_i-\mu)}{(\max(N-\mathrm{ddof},0))s}.

    The derivative at s=0 is defined as zero. Each selected reduction group has
    its own sample count. A nonpositive effective divisor produces NaN for
    constant groups and infinity for nonconstant groups. Such gradients are
    undefined.

    An axis of None reduces every dimension; () selects no dimensions. Negative
    indices count from the last axis. keepdims retains the selected positions
    as size-one dimensions, which is useful when the result must broadcast back
    against the input.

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
        Selected values, using the shared shape and the branches' common dtype.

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
    return apply("where", condition, left, right)


def _factory(
    operation: str,
    shape: int | tuple[int, ...],
    dtype: Any,
    tracking: bool,
    backend: str | Backend | None,
    **kwargs: Any,
) -> Tensor:
    """Create a tensor on the chosen backend.

    Parameters
    ----------
    operation : str
        Operation name, such as "add".
    shape : int or tuple[int, ...]
        Shape; an integer gives the length of a vector.
    dtype : DType or str or dtype
        Number type, such as "float32".
    tracking : bool
        Whether to calculate gradients for this tensor.
    backend : str or Backend or None
        Backend name or object; None uses the current choice.
    **kwargs : object
        Extra options passed to the backend function.

    Returns
    -------
    Tensor
        New tensor with the requested shape, dtype, tracking, and backend.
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
        Shape; an integer gives the length of a vector.
    dtype : DType or str or dtype, optional
        Number type, such as "float32".
    track_gradient : bool, optional
        Whether to calculate gradients for this tensor.
    backend : str or Backend or None, optional
        Backend name or object; None uses the current choice.
    **kwargs : object
        Extra options passed to the backend function.

    Returns
    -------
    Tensor
        New tensor filled with ones on the chosen backend.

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
        Shape; an integer gives the length of a vector.
    dtype : DType or str or dtype, optional
        Number type, such as "float32".
    track_gradient : bool, optional
        Whether to calculate gradients for this tensor.
    backend : str or Backend or None, optional
        Backend name or object; None uses the current choice.
    **kwargs : object
        Extra options passed to the backend function.

    Returns
    -------
    Tensor
        New tensor filled with zeros on the chosen backend.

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
        Shape; an integer gives the length of a vector.
    dtype : DType or str or dtype, optional
        Number type, such as "float32".
    track_gradient : bool, optional
        Whether to calculate gradients for this tensor.
    backend : str or Backend or None, optional
        Backend name or object; None uses the current choice.
    **kwargs : object
        Extra options passed to the backend function.

    Returns
    -------
    Tensor
        New tensor with uninitialized values. Assign values before reading it.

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
        Input tensor.
    dtype : DType or str or dtype, optional
        Number type, such as "float32".
    track_gradient : bool, optional
        Whether to calculate gradients for this tensor.
    **kwargs : object
        Extra options passed to the backend function.

    Returns
    -------
    Tensor
        Ones with matching shape and backend. dtype=None keeps the input dtype.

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
        Input tensor.
    dtype : DType or str or dtype, optional
        Number type, such as "float32".
    track_gradient : bool, optional
        Whether to calculate gradients for this tensor.
    **kwargs : object
        Extra options passed to the backend function.

    Returns
    -------
    Tensor
        Zeros with matching shape and backend. dtype=None keeps the input
        dtype.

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
        Input tensor.
    dtype : DType or str or dtype, optional
        Number type, such as "float32".
    track_gradient : bool, optional
        Whether to calculate gradients for this tensor.
    **kwargs : object
        Extra options passed to the backend function.

    Returns
    -------
    Tensor
        Uninitialized values with matching shape and backend.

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


def concatenate(tensors: Iterable[Any], axis: int = 0) -> Tensor:
    r"""Join arrays along a dimension that already exists.

    Parameters
    ----------
    tensors : sequence of Tensor or array_like
        Nonempty inputs with equal shapes except along axis.
    axis : int, optional
        Dimension to join; negative axes count from the end.

    Returns
    -------
    Tensor
        Joined values. The length along axis is the sum of input lengths.

    Raises
    ------
    ValueError
        If inputs are empty, scalar, or have incompatible shapes or axes.

    Notes
    -----
    Backward gives each input the corresponding slice of the result gradient.
    Repeated uses of one input add their contributions.

    .. math::

        Y=\operatorname{concat}(X_1,\ldots,X_m),\qquad
        \bar X_k=G[\ldots,s_k:s_{k+1},\ldots].

    The slice is along axis; each s is the sum of earlier input lengths.

    Examples
    --------
    >>> concatenate((Tensor([1.0, 2.0]), Tensor([3.0]))).tolist()
    [1.0, 2.0, 3.0]
    """
    tensors = tuple(tensors)
    if not tensors:
        raise ValueError("concatenate needs at least one input")
    inputs, _ = _inputs(tensors)
    first = inputs[0]
    if first.ndim == 0 or not isinstance(axis, Integral):
        raise ValueError("concatenate needs arrays and an integer axis")
    axis = _axes(first, axis)[0]
    for tensor in inputs:
        if tensor.ndim != first.ndim or any(
            a != b
            for i, (a, b) in enumerate(zip(tensor.shape, first.shape))
            if i != axis
        ):
            raise ValueError(
                "concatenate input shapes must match outside axis"
            )
    return apply("concatenate", *inputs, axis=axis)


def stack(tensors: Iterable[Any], axis: int = 0) -> Tensor:
    r"""Place equal-shaped arrays along a new dimension.

    Parameters
    ----------
    tensors : sequence of Tensor or array_like
        Nonempty inputs, all with the same shape.
    axis : int, optional
        Position of the new dimension, from -ndim-1 through ndim.

    Returns
    -------
    Tensor
        Joined values with one extra dimension of length len(tensors).

    Raises
    ------
    ValueError
        If inputs are empty, shapes differ, or axis is invalid.

    See Also
    --------
    toydiff.ops.reshape : Shape changes and their derivative rule.
    toydiff.ops.concatenate : Joining arrays and splitting their gradients.

    Examples
    --------
    >>> stack((Tensor([1.0, 2.0]), Tensor([3.0, 4.0]))).tolist()
    [[1.0, 2.0], [3.0, 4.0]]
    """
    inputs, _ = _inputs(tuple(tensors))
    if not inputs or any(t.shape != inputs[0].shape for t in inputs):
        raise ValueError("stack needs nonempty inputs with equal shapes")
    return concatenate(tuple(unsqueeze(t, axis) for t in inputs), axis=axis)


def unsqueeze(tensor: Tensor, axis: int) -> Tensor:
    r"""Insert a dimension of length one.

    Parameters
    ----------
    tensor : Tensor
        Input values.
    axis : int
        Position of the new dimension, from -ndim-1 through ndim.

    Returns
    -------
    Tensor
        Reshaped values with one extra dimension; gradients still connect.

    Raises
    ------
    ValueError
        If axis is not an integer or is out of range.

    See Also
    --------
    toydiff.ops.reshape : Shape changes and their derivative rule.
    toydiff.ops.concatenate : Joining arrays and splitting their gradients.

    Examples
    --------
    >>> unsqueeze(Tensor([1.0, 2.0]), 1).shape
    (2, 1)
    """
    if (
        not isinstance(axis, Integral)
        or not -tensor.ndim - 1 <= axis <= tensor.ndim
    ):
        raise ValueError("Invalid unsqueeze axis")
    axis = int(axis) % (tensor.ndim + 1)
    return tensor.reshape((*tensor.shape[:axis], 1, *tensor.shape[axis:]))


def squeeze(
    tensor: Tensor, axis: int | tuple[int, ...] | None = None
) -> Tensor:
    r"""Remove dimensions whose length is one.

    Parameters
    ----------
    tensor : Tensor
        Input values.
    axis : int or tuple of int, optional
        Dimensions to remove; None selects every length-one dimension.

    Returns
    -------
    Tensor
        Reshaped values, still connected for gradients. A scalar stays scalar.

    Raises
    ------
    ValueError
        If an explicit axis is invalid, repeated, or has length other than one.

    Notes
    -----
    Explicit non-unit axes raise an error, following NumPy rather than
    PyTorch's no-op behavior for those axes.

    See Also
    --------
    toydiff.ops.reshape : Shape changes and their derivative rule.
    toydiff.ops.concatenate : Joining arrays and splitting their gradients.

    Examples
    --------
    >>> squeeze(Tensor([[1.0, 2.0]])).shape
    (2,)
    """
    axes = (
        tuple(i for i, size in enumerate(tensor.shape) if size == 1)
        if axis is None
        else _axes(tensor, axis)
    )
    if any(tensor.shape[i] != 1 for i in axes):
        raise ValueError("squeeze axes must have length one")
    return tensor.reshape(
        tuple(s for i, s in enumerate(tensor.shape) if i not in axes)
    )


def _concatenate_vjp(
    index: int,
    inputs: tuple[Tensor, ...],
    output: Tensor,
    gradient: Tensor,
    attrs: dict[str, Any],
) -> Tensor:
    """Return the gradient slice belonging to one joined input.

    Parameters
    ----------
    index : int
        Input position.
    inputs : tuple of Tensor
        Saved inputs.
    output : Tensor
        Saved result, unused by this rule.
    gradient : Tensor
        Gradient arriving from the result.
    attrs : dict
        Join axis.

    Returns
    -------
    Tensor
        Slice with the original input shape.
    """
    axis = attrs["axis"]
    start = 0
    for tensor in inputs[:index]:
        start += tensor.shape[axis]
    key = [slice(None)] * gradient.ndim
    key[axis] = slice(start, start + inputs[index].shape[axis])
    return gradient[tuple(key)]


_RULES["concatenate"] = _concatenate_vjp
