"""
Core of the library toydiff. It contains:
    1. A set of composable differentiable operations for toydiff.Tensor
    objects.
    2. A Tensor class.

The module is structured as follows:
    1. First, the base classes are defined. 3 types of operations can be
    performed:
        * Unary: f(a) = b, keeps dimensions. e.g. log, exp.
        * Reduce: f(a) = b, reduce dimensions. e.g. sum, max.
        * Binary: f(a, b) = c. e.g. add, matmul.

    2. Then, a class is defined for each operation. Each class extends the
    appropiate base class.

    3. After each class, a function is created. The function makes use of the
    class and adds the backward function if needed to the result tensor.

    4. The Tensor class is created using the above function and, if possible,
    dunder/magic methods are used to ensure a smooth usage of the library.

"""

import warnings
from abc import ABC, abstractmethod
from typing import Literal, Optional, Tuple, Union

import numpy as np
from scipy.special import expit

from toydiff.exceptions import (
    GradientShapeError,
    InplaceModificationError,
    NullBackwardFunctionError,
    ZeroGradientError,
)
from toydiff.utils import _sum_to_shape, gradient_collapse, topological_sort

__UNARY_OPS = [
    "log",
    "negative",
    "sigmoid",
    "sin",
    "cos",
    "tan",
    "reshape",
    "exp",
    "transpose",
    "sign",
    "abs",
    "cosh",
    "sinh",
]

__BINARY_OPS = [
    "add",
    "subtract",
    "matmul",
    "multiply",
    "power",
    "maximum",
    "minimum",
    "divide",
]

__REDUCE_OPS = ["max", "min", "sum", "mean", "std"]

# other functions of this module
__OTHER = [
    "ones",
    "ones_like",
    "zeros",
    "zeros_like",
    "empty",
    "empty_like",
    "fma",  # todo: at some point, we may need to add ternary ops
]

__all__ = ["Tensor"] + __UNARY_OPS + __BINARY_OPS + __REDUCE_OPS + __OTHER


class Operation(ABC):
    """Base class for differentiable forward and backward operations.

    Notes
    -----
    For y = f(x), backward receives an output sensitivity G and computes
    J_f(x).T @ G: the gradient of sum_i G_i * y_i with respect to x.
    Contributions from separate graph paths add at their shared operands.
    Saved values detect mutations that would invalidate this calculation.
    """

    __slots__ = ["out", "track_gradient", "_saved_values", "_saved_output"]

    def __init__(self, track_gradient: bool = False):
        """Initialize tracking and storage for the forward result."""
        self.track_gradient = track_gradient
        self.out = None
        self._saved_values = []
        self._saved_output = None

    def __call__(self, *args, **kwargs):
        """Compute the output and save operands needed to validate backward."""
        self.out = self.forward(*args, **kwargs)

        if self.track_gradient:
            self._saved_values = [
                parent.numpy().copy() for parent in self.parents
            ]
            self._saved_output = self.out.numpy().copy()

        return self.out

    def check_dtype_and_cast(self, obj, cast=True, dtype=None):
        """Return a tensor, treating converted constants as untracked.

        Parameters
        ----------
        obj : object
            Tensor or numeric input.
        cast : bool, optional
            Whether non-tensor inputs may be converted.
        dtype : numpy.dtype, optional
            Dtype for a converted constant.

        Returns
        -------
        Tensor
            Original tensor or an independent untracked constant.
        """

        if isinstance(obj, Tensor):
            return obj

        if not cast:
            raise TypeError("Operations require toydiff.Tensor instances")

        return Tensor(obj, dtype=dtype)

    def get_gradient(self):
        """Return the output gradient after a forward computation."""

        if self.out is None:
            raise ValueError("Run the forward computation first")

        return self.out.gradient

    @abstractmethod
    def get_value(self):
        """Return the numerical values of the operands."""
        raise NotImplementedError

    @abstractmethod
    def forward(self, *args, **kwargs):
        """Compute the numerical result and its graph connections."""
        raise NotImplementedError

    @abstractmethod
    def _set_gradients(self, *args, **kwargs):
        """Accumulate gradients into tracked operands."""
        raise NotImplementedError

    def _backward_fn(self, gradient=None):
        """Validate saved operands before distributing an incoming gradient."""

        if self._saved_output is not None and not np.array_equal(
            self.out.numpy(), self._saved_output, equal_nan=True
        ):
            raise InplaceModificationError(
                "The output changed after the forward computation"
            )

        for parent, saved in zip(self.parents, self._saved_values):
            current = parent.numpy()

            if (
                current.dtype != saved.dtype
                or current.shape != saved.shape
                or not np.array_equal(current, saved, equal_nan=True)
            ):
                raise InplaceModificationError(
                    "An operand changed after the forward computation"
                )

        if gradient is None:
            gradient = self.get_gradient()

        self.backward(gradient)

    @abstractmethod
    def backward(self, gradient=None):
        """Distribute an incoming gradient using the operation's derivative."""
        raise NotImplementedError

    def try_reshape(self, tensor, grad):
        """Restore an equivalent operand shape or report an invalid gradient."""

        if tensor.shape != grad.shape:
            try:
                grad.value = grad.value.reshape(tensor.shape)
            except ValueError as error:
                raise GradientShapeError(
                    f"Wrong gradient shape {grad.shape} for {tensor.shape}"
                ) from error


class UnaryOp(Operation):
    """Base class for operations with one tensor operand.

    Notes
    -----
    For y = f(x), an incoming gradient G becomes J_f(x).T @ G.
    The contribution is added to the operand gradient in its original dtype.
    Untracked operands receive no gradient.
    """

    __slots__ = ["tensor", "parents"]

    def __init__(self, tensor):
        """Keep the operand and inherit its gradient tracking setting."""
        tensor = self.check_dtype_and_cast(tensor)
        super().__init__(track_gradient=tensor.track_gradient)
        self.tensor = tensor
        self.parents = [tensor]

    def get_value(self):
        """Return the operand's NumPy array."""
        return self.tensor.numpy()

    def _set_gradients(self, gradient):
        """Accumulate an incoming gradient in the operand's dtype."""

        if self.tensor.track_gradient and gradient is not None:
            self.try_reshape(self.tensor, gradient)
            self.tensor._accumulate_gradient(gradient)


class BinaryOp(Operation):
    """Base class for operations with two independently tracked operands.

    Notes
    -----
    For y = f(a, b), backward distributes the partial derivatives for a
    and b separately. If forward broadcasting repeated an operand, its
    backward contribution must sum over those repeated dimensions.
    Numeric constants do not request their own derivatives.
    """

    __slots__ = ["tensor_a", "tensor_b", "parents"]

    def __init__(self, tensor_a, tensor_b):
        """Normalize constants while preserving the other operand's precision."""
        dtype_a = dtype_b = None

        if isinstance(tensor_a, Tensor) and np.isscalar(tensor_b):
            dtype_b = np.result_type(tensor_a.numpy(), tensor_b)

        if isinstance(tensor_b, Tensor) and np.isscalar(tensor_a):
            dtype_a = np.result_type(tensor_b.numpy(), tensor_a)

        self.tensor_a = self.check_dtype_and_cast(tensor_a, dtype=dtype_a)
        self.tensor_b = self.check_dtype_and_cast(tensor_b, dtype=dtype_b)
        super().__init__(
            self.tensor_a.track_gradient or self.tensor_b.track_gradient
        )
        self.parents = [self.tensor_a, self.tensor_b]

    def get_value(self):
        """Return operand arrays in their original order."""
        return self.tensor_a.numpy(), self.tensor_b.numpy()

    def _set_gradients(self, gradient_a, gradient_b):
        """Accumulate each active operand's contribution independently."""

        for tensor, gradient in zip(self.parents, (gradient_a, gradient_b)):
            if tensor.track_gradient and gradient is not None:
                self.try_reshape(tensor, gradient)
                tensor._accumulate_gradient(gradient)


class ReduceOp(UnaryOp):
    """Base class for reductions that remember their axes and output layout.

    Notes
    -----
    Reduction axes identify the input dimensions combined into each
    output. Backward first restores removed dimensions as size-one axes,
    then broadcasts the incoming gradient to the original input shape.
    The sample count is the product of the reduced dimension sizes.
    """

    def _setup_reduction(self, axis, keepdims):
        """Normalize axes and remember how to restore reduced dimensions."""
        ndim = self.tensor.ndim

        if axis is None:
            axes = tuple(range(ndim))
        elif isinstance(axis, (int, np.integer)):
            axes = (axis,)
        else:
            axes = tuple(axis)

        normalized = []

        for value in axes:
            if ndim == 0 and value in (0, -1):
                continue

            if not -ndim <= value < ndim:
                raise np.exceptions.AxisError(value, ndim=ndim)

            value = value % ndim

            if value in normalized:
                raise ValueError("Reduction axes must be unique")

            normalized.append(value)

        self.axes = tuple(normalized)
        self.keepdims = keepdims
        self.count = int(np.prod([self.tensor.shape[i] for i in self.axes]))

    def _restore_dimensions(self, values):
        """Insert the singleton dimensions removed by the forward reduction."""

        if not self.keepdims:
            for axis in sorted(self.axes):
                values = np.expand_dims(values, axis)

        return values

    def _broadcast_gradient(self, gradient):
        """Expand an incoming gradient to the original operand shape."""
        values = self._restore_dimensions(gradient.numpy())
        return np.broadcast_to(values, self.tensor.shape)


class OperationRunner:
    """Operation runner will take care of running an operation appropiately.

    In this context, "appropiately" means the following 2 steps:
        * The runner will compute the forward step of the operation contained
        in self.
        * The runner will update the parameter "track_gradient" of the output
        tensor and add a backward function if this parameter is True. The
        backward will correspond to the backward pass of the passed operation.

    The parameter "operation" must be a class, not an instance of a class.

    Parameters
    ----------
    opration : toydiff.Operation
        Operation to run.
    tensors : iterable of tensors
        Operands for the operation

    Example
    -------
    >>> import toydiff as tdf
    >>> tensor = tdf.Tensor([1, 2, 3, 4])
    >>> args, **kwargs = ...
    >>> out = tdf.OperationRunner(tdf.core.Add, tensor).run(*args, **kwargs)
    """

    __slots__ = ["operation"]

    def __init__(self, operation: Operation, *tensors):
        """Initialize the operation and its retained forward state."""
        self.operation = operation(*tensors)

    def run(self, *args, **kwargs) -> "Tensor":
        """Run forward and attach backward when gradient tracking is enabled."""
        operation = self.operation
        out = operation(*args, **kwargs)

        if operation.track_gradient:
            out.track_gradient = operation.track_gradient
            out.backward_fn = operation._backward_fn

        return out


# -----------------------------------------------------------------------------
# ----------------------------- BINARY OPERATIONS -----------------------------
# -----------------------------------------------------------------------------
class Add(BinaryOp):
    """Elementwise addition with broadcast-aware gradients.

    Notes
    -----
    For Y = A + B and incoming gradient G, both local derivatives are G.
    Each operand receives the sum over dimensions introduced by
    broadcasting, so its gradient retains its original shape.
    """

    def forward(self, *args, **kwargs) -> "Tensor":
        """Compute the forward values described in the operation notes."""
        data_a, data_b = self.get_value()
        return Tensor(
            np.add(data_a, data_b, *args, **kwargs),
            parents=self.parents,
            is_leaf=False,
            op_name=self.__repr__(),
        )

    def backward(self, gradient: Optional["Tensor"] = None) -> None:
        """Apply the derivative described in the operation notes."""
        data_a, data_b = self.get_value()
        np_grad = gradient.numpy()

        grad_a, grad_b = gradient_collapse(data_a, data_b, np_grad, np_grad)
        self._set_gradients(Tensor(grad_a), Tensor(grad_b))

    def __repr__(self):
        """Return a description of values and gradient-tracking state."""
        return "Add(BinaryOp)"


def add(tensor_a: "Tensor", tensor_b: "Tensor", *args, **kwargs) -> "Tensor":
    """Element-wise addition between 2 tensors.

    If any of the tensors involved in the addition has track_gradient=True, a
    backward function will be added to the output.

    Parameters
    ----------
    tensor_a : toydiff.Tensor
        Tensor to be added.
    tensor_b : toydiff.Tensor
        Tensor to be added.

    Returns
    -------
    out : toydiff.Tensor
        The sum of tensor_a and tensor_b, element-wise.
    """
    return OperationRunner(Add, tensor_a, tensor_b).run(*args, **kwargs)


def subtract(
    tensor_a: "Tensor", tensor_b: "Tensor", *args, **kwargs
) -> "Tensor":
    """Element-wise subtraction between 2 tensors.

    tensor_b will be subtracted from tensor_a.

    If any of the tensors involved in the subtraction has track_gradient=True,
    a backward function will be added to the output.

    Parameters
    ----------
    tensor_a : toydiff.Tensor
        Tensor to subtract from.
    tensor_b : toydiff.Tensor
        Subtracted tensor.

    Returns
    -------
    out : toydiff.Tensor
        The difference of tensor_a and tensor_b, element-wise.
    """
    return OperationRunner(Add, tensor_a, -tensor_b).run(*args, **kwargs)


# -----------------------------------------------------------------------------
class MatrixMultiplication(BinaryOp):
    """Matrix multiplication including vector and broadcast batch dimensions.

    Notes
    -----
    For C = A @ B, C[i, j] = sum_k A[i, k] * B[k, j].
    Given incoming gradient G, dA = G @ B.T and dB = A.T @ G.
    For batches, transpose only the final two axes and sum any broadcast
    batch dimensions. Vectors are temporarily promoted to matrices, then
    restored to their original gradient shapes.
    """

    def forward(self, *args, **kwargs):
        """Compute NumPy's matrix product with the original operand shapes."""
        left, right = self.get_value()
        return Tensor(
            np.matmul(left, right, *args, **kwargs),
            parents=self.parents,
            is_leaf=False,
            op_name=repr(self),
        )

    def backward(self, gradient=None):
        """Undo vector promotion and collapse broadcast batch gradients."""
        left, right = self.get_value()
        promoted_left = left[np.newaxis, :] if left.ndim == 1 else left
        promoted_right = right[:, np.newaxis] if right.ndim == 1 else right
        incoming = gradient.numpy()

        if left.ndim == 1 and right.ndim == 1:
            incoming = incoming.reshape(1, 1)
        elif left.ndim == 1:
            incoming = np.expand_dims(incoming, -2)
        elif right.ndim == 1:
            incoming = np.expand_dims(incoming, -1)

        grad_left = np.matmul(incoming, np.swapaxes(promoted_right, -1, -2))
        grad_right = np.matmul(np.swapaxes(promoted_left, -1, -2), incoming)

        if left.ndim == 1:
            grad_left = np.squeeze(grad_left, -2)

        if right.ndim == 1:
            grad_right = np.squeeze(grad_right, -1)

        self._set_gradients(
            Tensor(_sum_to_shape(grad_left, left.shape)),
            Tensor(_sum_to_shape(grad_right, right.shape)),
        )

    def __repr__(self):
        """Return the operation name used by tensor inspection."""
        return "MatrixMultiplication(BinaryOp)"


def matmul(
    tensor_a: "Tensor", tensor_b: "Tensor", *args, **kwargs
) -> "Tensor":
    """Matrix product of two tensors.

    Parameters
    ----------
    tensor_a : toydiff.Tensor
    tensor_b : toydiff.Tensor

    Return
    ------
    out : toydiff.Tensor
        Matrix product of the input tensors.
    """
    return OperationRunner(MatrixMultiplication, tensor_a, tensor_b).run(
        *args, **kwargs
    )


# -----------------------------------------------------------------------------
# todo: implement a more low-level operations
def fma(
    tensor_a: "Tensor", tensor_b: "Tensor", tensor_c: "Tensor"
) -> "Tensor":
    """Fused matrix multiplication and addition operator.

    Parameters
    ----------
    tensor_a : toydiff.Tensor
        Tensor A of the matrix multiplication A x B.
    tensor_b : toydiff.Tensor
        Tensor B of the matrix multiplication A x B.
    tensor_c : toydiff.Tensor
        Tensor C of the operation (A x B) + C

    Returns
    -------
    toydiff.Tensor
        Output tensor.

    Warning
    -------
    Currently, this operation is not performed by fusing the operations but by
    chaining them. Expect this to change in the future.

    Notes
    -----
    For Y = A @ B + C, dA = G @ B.T and dB = A.T @ G.
    The bias derivative sums G over dimensions introduced by broadcasting.
    This implementation composes ordinary operations; it does not promise
    a single fused instruction or a single rounding step.
    """
    # todo: https://github.com/nschloe/pyfma
    return add(matmul(tensor_a, tensor_b), tensor_c)


# -----------------------------------------------------------------------------
class Multiply(BinaryOp):
    """Elementwise multiplication with broadcast-aware gradients.

    Notes
    -----
    For Y = A * B, the incoming gradient G gives dA = G * B and
    dB = G * A, with elementwise products. Sum broadcast dimensions
    before accumulating either operand's contribution.
    """

    def forward(self, *args, **kwargs):
        """Compute the forward values described in the operation notes."""
        data_a, data_b = self.get_value()
        return Tensor(
            np.multiply(data_a, data_b, *args, **kwargs),
            parents=self.parents,
            is_leaf=False,
            op_name=self.__repr__(),
        )

    def backward(self, gradient: Optional["Tensor"] = None):
        """Apply the derivative described in the operation notes."""
        data_a, data_b = self.get_value()
        np_grad = gradient.numpy()

        grad_a = data_b * np_grad
        grad_b = data_a * np_grad

        grad_a, grad_b = gradient_collapse(data_a, data_b, grad_a, grad_b)
        self._set_gradients(Tensor(grad_a), Tensor(grad_b))

    def __repr__(self):
        """Return a description of values and gradient-tracking state."""
        return "Multiply(BinaryOp)"


def multiply(
    tensor_a: "Tensor", tensor_b: "Tensor", *args, **kwargs
) -> "Tensor":
    """Multiply two tensors element-wise.

    Paremeters
    ----------
    tensor_a : toydiff.Tensor
    tensor_b : toydiff.Tensor

    Returns
    -------
    toydiff.Tensor
    """
    return OperationRunner(Multiply, tensor_a, tensor_b).run(*args, **kwargs)


def divide(
    tensor_a: "Tensor", tensor_b: "Tensor", *args, **kwargs
) -> "Tensor":
    """Returns a true division of the inputs, element-wise.

    Operation performed is tensor_a / tensor_b. Output is achieved by combining
    multiply and power operations.

    Paremeters
    ----------
    tensor_a : toydiff.Tensor
    tensor_b : toydiff.Tensor

    Returns
    -------
    toydiff.Tensor
    """
    return OperationRunner(Multiply, tensor_a, power(tensor_b, -1)).run(
        *args, **kwargs
    )


# -----------------------------------------------------------------------------
class Power(BinaryOp):
    """Elementwise powers with derivatives only for active operands.

    Notes
    -----
    For Y = A**B, dA = G * B * A**(B - 1) and
    dB = G * Y * log(A), where G is the incoming gradient.
    The real exponent derivative generally requires A > 0. A fixed
    integer exponent still permits negative bases because its unused
    exponent derivative is not evaluated. B = 0 gives a zero base
    derivative, including at A = 0. The zero-base exponent derivative
    uses the library convention of zero.
    """

    def forward(self, *args, **kwargs):
        """Compute and retain the output needed by the exponent derivative."""
        base, exponent = self.get_value()
        self.power = np.power(base, exponent, *args, **kwargs)
        return Tensor(
            self.power,
            parents=self.parents,
            is_leaf=False,
            track_gradient=self.track_gradient,
            op_name=repr(self),
        )

    def backward(self, gradient=None):
        """Avoid evaluating an undefined derivative for a constant exponent."""
        base, exponent = self.get_value()
        incoming = gradient.numpy()
        grad_base = grad_exponent = None

        if self.tensor_a.track_gradient:
            base_values, exponents = np.broadcast_arrays(base, exponent)
            derivative = np.zeros_like(self.power)
            np.power(
                base_values,
                exponents - 1,
                out=derivative,
                where=exponents != 0,
            )
            grad_base = _sum_to_shape(
                derivative * exponents * incoming, base.shape
            )
            grad_base = Tensor(grad_base)

        if self.tensor_b.track_gradient:
            with np.errstate(divide="ignore", invalid="ignore"):
                derivative = self.power * np.log(base)

            derivative = np.where(base == 0, 0, derivative)
            grad_exponent = Tensor(
                _sum_to_shape(derivative * incoming, exponent.shape)
            )

        self._set_gradients(grad_base, grad_exponent)

    def __repr__(self):
        """Return the operation name used by tensor inspection."""
        return "Power(BinaryOp)"


def power(tensor_a: "Tensor", tensor_b: "Tensor", *args, **kwargs) -> "Tensor":
    """First tensor elements raised to powers from second tensor, element-wise.

    Parameters
    ----------
    tensor_a : toydiff.Tensor
    tensor_b : toydiff.Tensor

    Return
    ------
    out : toydiff.Tensor
        Power operation of the input tensors.
    """
    return OperationRunner(Power, tensor_a, tensor_b).run(*args, **kwargs)


# -----------------------------------------------------------------------------
class Maximum(BinaryOp):
    """Elementwise maximum with equal gradient shares only at exact ties.

    Notes
    -----
    For Y = maximum(A, B), the larger operand receives the full incoming
    gradient and the smaller receives zero. Exactly equal values split
    it equally. Unequal nearby values are not ties. Broadcast dimensions
    are summed when restoring each operand's gradient shape.
    """

    def forward(self, *args, **kwargs):
        """Compute the elementwise extreme of the two operands."""
        left, right = self.get_value()
        return Tensor(
            np.maximum(left, right, *args, **kwargs),
            parents=self.parents,
            is_leaf=False,
            track_gradient=self.track_gradient,
            op_name=repr(self),
        )

    def backward(self, gradient=None):
        """Distribute gradients with exact rather than approximate tie masks."""
        left, right = self.get_value()
        ties = (left == right) * 0.5
        grad_left = (np.greater(left, right) + ties) * gradient.numpy()
        grad_right = (np.greater(right, left) + ties) * gradient.numpy()
        self._set_gradients(
            Tensor(_sum_to_shape(grad_left, left.shape)),
            Tensor(_sum_to_shape(grad_right, right.shape)),
        )

    def __repr__(self):
        """Return the operation name used by tensor inspection."""
        return "Maximum(BinaryOp)"


def maximum(
    tensor_a: "Tensor", tensor_b: "Tensor", *args, **kwargs
) -> "Tensor":
    """Element-wise maximum of tensor elements.

    Compare two tensors and return a new tensor containing the element-wise
    maxima.

    Paremeters
    ----------
    tensor_a : toydiff.Tensor
    tensor_b : toydiff.Tensor

    Returns
    -------
    out : toydiff.Tensor
        The maximum of tensor_1 and tensor_b, element-wise.
    """
    return OperationRunner(Maximum, tensor_a, tensor_b).run(*args, **kwargs)


# -----------------------------------------------------------------------------
class Minimum(BinaryOp):
    """Elementwise minimum with equal gradient shares only at exact ties.

    Notes
    -----
    For Y = minimum(A, B), the smaller operand receives the full incoming
    gradient and the larger receives zero. Exactly equal values split
    it equally. Broadcast dimensions are summed in each operand gradient.
    """

    def forward(self, *args, **kwargs):
        """Compute the elementwise extreme of the two operands."""
        left, right = self.get_value()
        return Tensor(
            np.minimum(left, right, *args, **kwargs),
            parents=self.parents,
            is_leaf=False,
            track_gradient=self.track_gradient,
            op_name=repr(self),
        )

    def backward(self, gradient=None):
        """Distribute gradients with exact rather than approximate tie masks."""
        left, right = self.get_value()
        ties = (left == right) * 0.5
        grad_left = (np.less(left, right) + ties) * gradient.numpy()
        grad_right = (np.less(right, left) + ties) * gradient.numpy()
        self._set_gradients(
            Tensor(_sum_to_shape(grad_left, left.shape)),
            Tensor(_sum_to_shape(grad_right, right.shape)),
        )

    def __repr__(self):
        """Return the operation name used by tensor inspection."""
        return "Minimum(BinaryOp)"


def minimum(
    tensor_a: "Tensor", tensor_b: "Tensor", *args, **kwargs
) -> "Tensor":
    """Element-wise minimum of tensor elements.

    Compare two tensors and return a new tensor containing the element-wise
    minima.

    Paremeters
    ----------
    tensor_a : toydiff.Tensor
    tensor_b : toydiff.Tensor

    Returns
    -------
    out : toydiff.Tensor
        The minimum of tensor_1 and tensor_b, element-wise.
    """
    return OperationRunner(Minimum, tensor_a, tensor_b).run(*args, **kwargs)


# -----------------------------------------------------------------------------
# ----------------------------- UNARY OPERATIONS ------------------------------
# -----------------------------------------------------------------------------
class Log(UnaryOp):
    """Elementwise natural logarithm.

    Notes
    -----
    For y = log(x), the derivative is G / x, where G is the incoming
    gradient. A finite real logarithm requires x > 0. NumPy determines
    the infinities, NaNs, and warnings for values outside this domain.
    """

    def forward(self, *args, **kwargs):
        """Compute the forward values described in the operation notes."""
        return Tensor(
            np.log(self.get_value(), *args, **kwargs),
            is_leaf=False,
            parents=self.parents,
            track_gradient=self.track_gradient,
            op_name=self.__repr__(),
        )

    def backward(self, gradient: Optional["Tensor"] = None):
        """Apply the derivative described in the operation notes."""
        self._set_gradients(Tensor(gradient.numpy() / self.get_value()))

    def __repr__(self) -> str:
        """Return a description of values and gradient-tracking state."""
        return "Log(UnaryOp)"


def log(tensor: "Tensor", *args, **kwargs) -> "Tensor":
    """Element-wise natural logarithm.

    Parameters
    ----------
    tensor : toydiff.Tensor
    """
    return OperationRunner(Log, tensor).run(*args, **kwargs)


# -----------------------------------------------------------------------------
class Sigmoid(UnaryOp):
    """Stable elementwise logistic sigmoid.

    Notes
    -----
    For y = 1 / (1 + exp(-x)), the derivative is G * y * (1 - y).
    SciPy expit evaluates the forward value without directly overflowing
    exp(-x) for large negative inputs.
    """

    __slots__ = ["sigmoid"]

    def __init__(self, tensor: "Tensor"):
        """Initialize the operation and its retained forward state."""
        super().__init__(tensor)
        self.sigmoid = None  # avoid multiple computations

    def forward(self, *args, **kwargs):
        """Compute the forward values described in the operation notes."""
        self.sigmoid = expit(self.get_value(), *args, **kwargs)
        return Tensor(
            self.sigmoid,
            is_leaf=False,
            parents=self.parents,
            track_gradient=self.track_gradient,
            op_name=self.__repr__(),
        )

    def backward(self, gradient: Optional["Tensor"] = None):
        """Apply the derivative described in the operation notes."""
        self._set_gradients(
            Tensor((self.sigmoid * (1 - self.sigmoid)) * gradient.numpy())
        )

    def __repr__(self) -> str:
        """Return a description of values and gradient-tracking state."""
        return "Sigmoid(UnaryOp)"


def sigmoid(tensor: "Tensor", *args, **kwargs) -> "Tensor":
    """Computes the logistic sigmoid function of the elements of the input
    tensor.

    Paremters
    ---------
    tensor : toydiff.Tensor
        Tensor to apply the sigmoid to.

    Returns
    -------
    out : toydiff.Tensor
        Logistic sigmoid.
    """
    return OperationRunner(Sigmoid, tensor).run(*args, **kwargs)


# -----------------------------------------------------------------------------
class Negative(UnaryOp):
    """Elementwise sign reversal.

    Notes
    -----
    For y = -x, backward returns -G for incoming gradient G.
    The input shape and precision are preserved.
    """

    def forward(self, *args, **kwargs):
        """Compute the forward values described in the operation notes."""
        return Tensor(
            np.negative(self.get_value(), *args, **kwargs),
            parents=self.parents,
            track_gradient=self.track_gradient,
            is_leaf=False,
            op_name=self.__repr__(),
        )

    def backward(self, gradient: Optional["Tensor"] = None) -> None:
        """Apply the derivative described in the operation notes."""
        self._set_gradients(
            Tensor(-np.ones_like(self.get_value()) * gradient.numpy())
        )

    def __repr__(self) -> str:
        """Return a description of values and gradient-tracking state."""
        return "Negative(UnaryOp)"


def negative(tensor: "Tensor", *args, **kwargs) -> "Tensor":
    """Numerical negative, element-wise.

    Parameters
    ----------
    tensor : toydiff.Tensor
        Input tensor.

    Returns
    -------
    out : toydiff.Tensor
        Returned tensor.
    """
    return OperationRunner(Negative, tensor).run(*args, **kwargs)


# -----------------------------------------------------------------------------
class Sin(UnaryOp):
    """Elementwise sine.

    Notes
    -----
    For y = sin(x), backward returns G * cos(x).
    Inputs are angles in radians; G is the incoming gradient.
    """

    def forward(self):
        """Compute the forward values described in the operation notes."""
        return Tensor(
            np.sin(self.get_value()),
            parents=self.parents,
            track_gradient=self.track_gradient,
            is_leaf=False,
            op_name=self.__repr__(),
        )

    def backward(self, gradient: Optional["Tensor"] = None) -> None:
        """Apply the derivative described in the operation notes."""
        self._set_gradients(
            Tensor(np.cos(self.get_value()) * gradient.numpy())
        )

    def __repr__(self) -> str:
        """Return a description of values and gradient-tracking state."""
        return "Sin(UnaryOp)"


def sin(tensor: "Tensor", *args, **kwargs) -> "Tensor":
    """Sine element-wise.

    Parameters
    ----------
    tensor : toydiff.Tensor

    Return
    ------
    out : toydiff.Tensor
    """
    return OperationRunner(Sin, tensor).run(*args, **kwargs)


# -----------------------------------------------------------------------------
class Cos(UnaryOp):
    """Elementwise cosine.

    Notes
    -----
    For y = cos(x), backward returns -G * sin(x).
    Inputs are angles in radians; G is the incoming gradient.
    """

    def forward(self):
        """Compute the forward values described in the operation notes."""
        return Tensor(
            np.cos(self.get_value()),
            parents=self.parents,
            track_gradient=self.track_gradient,
            is_leaf=False,
            op_name=self.__repr__(),
        )

    def backward(self, gradient: Optional["Tensor"] = None) -> None:
        """Apply the derivative described in the operation notes."""
        self._set_gradients(
            Tensor(-np.sin(self.get_value()) * gradient.numpy())
        )

    def __repr__(self) -> str:
        """Return a description of values and gradient-tracking state."""
        return "Cos(UnaryOp)"


def cos(tensor: "Tensor", *args, **kwargs) -> "Tensor":
    """Cosine element-wise.

    Parameters
    ----------
    tensor : toydiff.Tensor

    Return
    ------
    out : toydiff.Tensor
    """
    return OperationRunner(Cos, tensor).run(*args, **kwargs)


# -----------------------------------------------------------------------------
class Tan(UnaryOp):
    """Elementwise tangent.

    Notes
    -----
    For y = tan(x), backward returns G / cos(x)**2.
    Inputs are in radians. Values near pi/2 + k*pi are close to poles,
    where both the function and its derivative grow without bound.
    """

    def forward(self):
        """Compute the forward values described in the operation notes."""
        return Tensor(
            np.tan(self.get_value()),
            parents=self.parents,
            track_gradient=self.track_gradient,
            is_leaf=False,
            op_name=self.__repr__(),
        )

    def backward(self, gradient: Optional["Tensor"] = None) -> None:
        """Apply the derivative described in the operation notes."""
        self._set_gradients(
            Tensor(1 / (np.cos(self.get_value()) ** 2) * gradient.numpy())
        )

    def __repr__(self) -> str:
        """Return a description of values and gradient-tracking state."""
        return "Tan(UnaryOp)"


def tan(tensor: "Tensor", *args, **kwargs) -> "Tensor":
    """Tangent function element-wise.

    Parameters
    ----------
    tensor : toydiff.Tensor

    Return
    ------
    out : toydiff.Tensor
    """
    return OperationRunner(Tan, tensor).run(*args, **kwargs)


# -----------------------------------------------------------------------------
def cosh(tensor: "Tensor") -> "Tensor":
    """Element-wise hyperbolic cosine function.

    Parameters
    ----------
    tensor : toydiff.Tensor

    Return
    ------
    out : toydiff.Tensor

    Notes
    -----
    cosh(x) = (exp(x) + exp(-x)) / 2, with derivative sinh(x).
    Backward multiplies that derivative by the incoming gradient.
    The function is unbounded and can overflow at large magnitudes.
    """
    return (tensor.exp() + (-tensor).exp()) / 2


def sinh(tensor: "Tensor") -> "Tensor":
    """Element-wise hyperbolic sine function.

    Parameters
    ----------
    tensor : toydiff.Tensor

    Return
    ------
    out : toydiff.Tensor

    Notes
    -----
    sinh(x) = (exp(x) - exp(-x)) / 2, with derivative cosh(x).
    Backward multiplies that derivative by the incoming gradient.
    """
    return (tensor.exp() - (-tensor).exp()) / 2


# -----------------------------------------------------------------------------
class Reshape(UnaryOp):
    """Reshape values and gradients with the same memory traversal order.

    Notes
    -----
    Reshape rearranges the indexing of the same sequence of values.
    Backward applies the inverse reshape using the same C or F traversal
    order. The derivative reorders G without changing its numerical
    values or losing their association with the original input elements.
    """

    def forward(self, newshape, order="C"):
        """Remember the requested order while reshaping the operand."""
        self.order = order
        return Tensor(
            np.reshape(self.get_value(), newshape, order=order),
            parents=self.parents,
            is_leaf=False,
            track_gradient=self.track_gradient,
            op_name=repr(self),
        )

    def backward(self, gradient=None):
        """Restore the original shape using the forward traversal order."""
        values = gradient.numpy().reshape(self.tensor.shape, order=self.order)
        self._set_gradients(Tensor(values))

    def __repr__(self):
        """Return the operation name used by tensor inspection."""
        return "Reshape(UnaryOp)"


def reshape(
    tensor: "Tensor",
    newshape: Union[int, Tuple[int]],
    order: Literal["C", "F", "A"] = "C",
) -> "Tensor":
    """Gives a new shape to a Tensor without changing its data.

    Parameters
    ----------
    tensor : toydiff.Tensor
        Tensor to be reshaped.
    newshape : int or tuple or ints
        The new shape should be compatible with the original shape. If an
        integer, then the result will be a 1-D tensor of that length. One shape
        dimension can be -1. In this case, the value is inferred from the
        length of the tensor and remaining dimensions.
    order : {"C", "F", "A"}, optional, default: "C"
        Read the elements of a using this index order, and place the elements
        into the reshaped tensor using this index order. 'C' means to read /
        write the elements using C-like index order, with the last axis index
        changing fastest, back to the first axis index changing slowest. 'F'
        means to read / write the elements using Fortran-like index order, with
        the first index changing fastest, and the last index changing slowest.

    Returns
    -------
    toydiff.Tensor
        This will be a new view object if possible; otherwise, it will be a
        copy. Note there is no guarantee of the memory layout (C- or Fortran-
        contiguous) of the returned tensor.
    """
    return OperationRunner(Reshape, tensor).run(newshape=newshape, order=order)


# -----------------------------------------------------------------------------
class Exponential(UnaryOp):
    """Elementwise exponential.

    Notes
    -----
    For y = exp(x), backward returns G * y using the saved forward
    result. Very large positive inputs may overflow the input dtype;
    the exponential itself is unbounded.
    """

    def forward(self) -> "Tensor":
        """Compute the forward values described in the operation notes."""
        return Tensor(
            np.exp(self.get_value()),
            is_leaf=False,
            track_gradient=self.track_gradient,
            parents=self.parents,
            op_name=self.__repr__(),
        )

    def backward(self, gradient: Optional["Tensor"] = None) -> "Tensor":
        """Apply the derivative described in the operation notes."""
        self._set_gradients(Tensor(self.out.numpy() * gradient.numpy()))

    def __repr__(self):
        """Return a description of values and gradient-tracking state."""
        return "Exponential(UnaryOp)"


def exp(tensor: "Tensor") -> "Tensor":
    """Calculate the exponential of all elements in the input tensor."""
    return OperationRunner(Exponential, tensor).run()


# -----------------------------------------------------------------------------
class Transpose(UnaryOp):
    """Transpose with a normalized permutation that can be inverted.

    Notes
    -----
    If forward permutes axes by p, backward permutes incoming gradient
    G by the inverse of p. Negative axis numbers are normalized first.
    No reduction or numerical scaling is involved.
    """

    def forward(self, axes=None):
        """Normalize negative axes after NumPy validates the permutation."""
        values = np.transpose(self.get_value(), axes=axes)

        if axes is None:
            self.axes = tuple(reversed(range(self.tensor.ndim)))
        else:
            self.axes = tuple(axis % self.tensor.ndim for axis in axes)

        return Tensor(
            values,
            parents=self.parents,
            is_leaf=False,
            track_gradient=self.track_gradient,
            op_name=repr(self),
        )

    def backward(self, gradient=None):
        """Apply the inverse of the saved forward permutation."""
        inverse = np.argsort(self.axes)
        self._set_gradients(Tensor(np.transpose(gradient.numpy(), inverse)))

    def __repr__(self):
        """Return the operation name used by tensor inspection."""
        return "Transpose(UnaryOp)"


def transpose(tensor: "Tensor", axes: tuple = None) -> "Tensor":
    """Returns a tensor with axes transposed.

    For a 1-D tensor, this returns an unchanged view of the original tensor, as
    a transposed vector is simply the same vector.
    """
    return OperationRunner(Transpose, tensor).run(axes=axes)


# -----------------------------------------------------------------------------
class Sign(UnaryOp):
    """Elementwise sign with a zero backward convention.

    Notes
    -----
    The sign is -1 below zero, 0 at zero, and 1 above zero.
    Its derivative is zero away from the origin. At the discontinuity,
    the library also returns zero, matching the PyTorch convention.
    """

    def forward(self):
        """Compute the forward values described in the operation notes."""
        return Tensor(
            np.sign(self.get_value()),
            is_leaf=False,
            track_gradient=self.track_gradient,
            parents=self.parents,
            op_name=self.__repr__(),
        )

    def backward(self, gradient: "Tensor" = None) -> None:
        """Apply the derivative described in the operation notes."""
        self._set_gradients(Tensor(np.zeros_like(self.get_value())))

    def __repr__(self):
        """Return a description of values and gradient-tracking state."""
        return "Sign(UnaryOp)"


def sign(tensor: "Tensor") -> "Tensor":
    """Element-wise sign function"""
    return OperationRunner(Sign, tensor).run()


# -----------------------------------------------------------------------------
class Absolute(UnaryOp):
    """Absolute values with signed gradients and a zero derivative at zero.

    Notes
    -----
    For y = abs(x), backward returns G * sign(x). Negative inputs
    reverse the incoming gradient. At x = 0, the chosen derivative is
    zero, matching PyTorch rather than choosing an arbitrary side.
    """

    def forward(self):
        """Compute absolute values without changing operand precision."""
        return Tensor(
            np.abs(self.get_value()),
            parents=self.parents,
            is_leaf=False,
            track_gradient=self.track_gradient,
            op_name=repr(self),
        )

    def backward(self, gradient=None):
        """Multiply incoming gradients by the operand's sign."""
        self._set_gradients(
            Tensor(np.sign(self.get_value()) * gradient.numpy())
        )

    def __repr__(self):
        """Return the operation name used by tensor inspection."""
        return "Absolute(UnaryOp)"


def abs(tensor: "Tensor") -> "Tensor":
    """Element-wise absolute value function"""
    return OperationRunner(Absolute, tensor).run()


# -----------------------------------------------------------------------------
# ----------------------------- REDUCE OPERATIONS -----------------------------
# -----------------------------------------------------------------------------
class Max(ReduceOp):
    """Value-only max reduction with gradients shared at exact ties.

    Notes
    -----
    Each output is the largest input over the selected axes. An input
    receives G / m if it equals that output and zero otherwise, where
    m is the number of exactly tied winners in its reduction group.
    This matches value-only amax semantics, not an indexed argmax choice.
    """

    def forward(self, axis=None, keepdims=False, **kwargs):
        """Remember the axes and compute the reduced extreme."""
        self._setup_reduction(axis, keepdims)
        values = np.max(
            self.get_value(), axis=self.axes, keepdims=keepdims, **kwargs
        )
        return Tensor(
            values,
            parents=self.parents,
            is_leaf=False,
            track_gradient=self.track_gradient,
            op_name=repr(self),
        )

    def backward(self, gradient=None):
        """Share each reduced output's gradient among its winning operands."""
        extreme = self._restore_dimensions(self.out.numpy())
        mask = self.get_value() == extreme
        count = np.sum(mask, axis=self.axes, keepdims=True)
        values = mask * self._broadcast_gradient(gradient) / count
        self._set_gradients(Tensor(values))

    def __repr__(self):
        """Return the operation name used by tensor inspection."""
        return "Max(ReduceOp)"


def max(tensor: "Tensor", *args, **kwargs) -> "Tensor":
    """Return the maximum along a given axis.

    Parameters
    ----------
    tensor : toydiff.Tensor
    """
    return OperationRunner(Max, tensor).run(*args, **kwargs)


# -----------------------------------------------------------------------------
class Min(ReduceOp):
    """Value-only min reduction with gradients shared at exact ties.

    Notes
    -----
    Each output is the smallest input over the selected axes. Exactly
    tied winners share its incoming gradient G equally; all other values
    receive zero. Reduction dimensions are restored before broadcasting.
    """

    def forward(self, axis=None, keepdims=False, **kwargs):
        """Remember the axes and compute the reduced extreme."""
        self._setup_reduction(axis, keepdims)
        values = np.min(
            self.get_value(), axis=self.axes, keepdims=keepdims, **kwargs
        )
        return Tensor(
            values,
            parents=self.parents,
            is_leaf=False,
            track_gradient=self.track_gradient,
            op_name=repr(self),
        )

    def backward(self, gradient=None):
        """Share each reduced output's gradient among its winning operands."""
        extreme = self._restore_dimensions(self.out.numpy())
        mask = self.get_value() == extreme
        count = np.sum(mask, axis=self.axes, keepdims=True)
        values = mask * self._broadcast_gradient(gradient) / count
        self._set_gradients(Tensor(values))

    def __repr__(self):
        """Return the operation name used by tensor inspection."""
        return "Min(ReduceOp)"


def min(tensor: "Tensor", *args, **kwargs) -> "Tensor":
    """Return the minimum along a given axis.

    Parameters
    ----------
    tensor : toydiff.Tensor
    """
    return OperationRunner(Min, tensor).run(*args, **kwargs)


# -----------------------------------------------------------------------------
class Sum(ReduceOp):
    """Sum reduction with axes restored before backward broadcasting.

    Notes
    -----
    For y = sum_i x_i over a reduction group, every input in the group
    receives the corresponding incoming gradient G. Removed dimensions
    are restored before broadcasting G to the input shape.
    """

    def forward(self, axis=None, keepdims=False, **kwargs):
        """Remember the selected axes and compute the reduced values."""
        self._setup_reduction(axis, keepdims)
        values = np.sum(
            self.get_value(), axis=self.axes, keepdims=keepdims, **kwargs
        )
        return Tensor(
            values,
            parents=self.parents,
            is_leaf=False,
            track_gradient=self.track_gradient,
            op_name=repr(self),
        )

    def backward(self, gradient=None):
        """Broadcast the incoming gradient over the original reduced axes."""
        values = self._broadcast_gradient(gradient)
        self._set_gradients(Tensor(values))

    def __repr__(self):
        """Return the operation name used by tensor inspection."""
        return "Sum(ReduceOp)"


def sum(tensor: "Tensor", *args, **kwargs) -> "Tensor":
    """Sum of tensor elements over a given axis.

    Parameters
    ----------
    tensor : toydiff.Tensor
        Elements to sum.

    Returns
    -------
    out : toydiff.Tensor
        Added elements.
    """
    return OperationRunner(Sum, tensor).run(*args, **kwargs)


# -----------------------------------------------------------------------------
class Slice(UnaryOp):
    """Index values and accumulate gradients when indices are repeated.

    Notes
    -----
    For y = x[key], backward adds each incoming gradient value into
    its selected input position. If the same position is selected more
    than once, all contributions must add there; assignment alone would
    incorrectly discard earlier contributions.
    """

    def forward(self, key):
        """Remember the index expression used to select output values."""
        self.key = key
        return Tensor(
            self.get_value()[key],
            parents=self.parents,
            is_leaf=False,
            track_gradient=self.track_gradient,
            op_name=repr(self),
        )

    def backward(self, gradient=None):
        """Scatter incoming values into the original shape, summing repeats."""
        values = np.zeros_like(self.get_value())
        np.add.at(values, self.key, gradient.numpy())
        self._set_gradients(Tensor(values))

    def __repr__(self):
        """Return the operation name used by tensor inspection."""
        return "Slice(UnaryOp)"


# -----------------------------------------------------------------------------
class Mean(ReduceOp):
    """Mean reduction with axes restored before backward broadcasting.

    Notes
    -----
    For y = sum_i x_i / N, each input receives G / N. N is the product
    of the selected dimension sizes, not necessarily len(x). An empty
    reduction follows NumPy's NaN and warning behavior.
    """

    def forward(self, axis=None, keepdims=False, **kwargs):
        """Remember the selected axes and compute the reduced values."""
        self._setup_reduction(axis, keepdims)
        values = np.mean(
            self.get_value(), axis=self.axes, keepdims=keepdims, **kwargs
        )
        return Tensor(
            values,
            parents=self.parents,
            is_leaf=False,
            track_gradient=self.track_gradient,
            op_name=repr(self),
        )

    def backward(self, gradient=None):
        """Broadcast the incoming gradient over the original reduced axes."""
        values = self._broadcast_gradient(gradient) / self.count
        self._set_gradients(Tensor(values))

    def __repr__(self):
        """Return the operation name used by tensor inspection."""
        return "Mean(ReduceOp)"


def mean(
    tensor: "Tensor", axis: Optional[int] = None, keepdims: bool = False
) -> "Tensor":
    """Compute the arithmetic mean along the specified axis.

    Parameters
    ----------
    tensor : toydiff.Tensor
    axis : int, optional, default: None
        Axis or axes along which the means are computed. The default is to
        compute the mean of the flattened array.
    keepdims : bool, optional, default: False
        If this is set to True, the axes which are reduced are left in the
        result as dimensions with size one. With this option, the result will
        broadcast correctly against the input array
    """
    return OperationRunner(Mean, tensor).run(axis=axis, keepdims=keepdims)


# -----------------------------------------------------------------------------
class StandardDeviation(ReduceOp):
    """Standard deviation with axis-aware counts and zero-variance handling.

    Notes
    -----
    Let mu be the mean of a reduction group containing N values.
    The output is s = sqrt(sum_i (x_i - mu)**2 / (N - ddof)).
    For positive s, each input receives
    G * (x_i - mu) / ((N - ddof) * s).
    At zero variance the derivative is defined as zero, matching PyTorch.
    Counts that do not exceed ddof follow NumPy's undefined-result rules.
    """

    def forward(self, axis=None, ddof=0, keepdims=False):
        """Compute the corrected deviation over the selected dimensions."""
        self._setup_reduction(axis, keepdims)
        self.ddof = ddof
        values = np.std(
            self.get_value(), axis=self.axes, keepdims=keepdims, ddof=ddof
        )
        return Tensor(
            values,
            parents=self.parents,
            is_leaf=False,
            track_gradient=self.track_gradient,
            op_name=repr(self),
        )

    def backward(self, gradient=None):
        """Return zero at constant inputs rather than dividing zero by zero."""
        values = self.get_value()
        centered = values - np.mean(values, axis=self.axes, keepdims=True)
        deviation = self._restore_dimensions(self.out.numpy())
        denominator = (self.count - self.ddof) * deviation
        derivative = np.divide(
            centered,
            denominator,
            out=np.zeros_like(values),
            where=denominator != 0,
        )
        self._set_gradients(
            Tensor(derivative * self._broadcast_gradient(gradient))
        )

    def __repr__(self):
        """Return the operation name used by tensor inspection."""
        return "StandardDeviation(ReduceOp)"


def std(tensor, axis=None, ddof=0, keepdims=False):
    """Compute standard deviation over the selected dimensions.

    Parameters
    ----------
    tensor : Tensor
        Input values.
    axis : int or tuple of int, optional
        Dimensions to reduce; all dimensions by default.
    ddof : int, optional
        Correction subtracted from the number of reduced values.
    keepdims : bool, optional
        Retain reduced dimensions with size one.

    Returns
    -------
    Tensor
        Corrected standard deviation, with gradients when requested.
    """
    return OperationRunner(StandardDeviation, tensor).run(
        axis=axis, ddof=ddof, keepdims=keepdims
    )


# -----------------------------------------------------------------------------
# ------------------------------ OTHER FUNCTIONS ------------------------------
# -----------------------------------------------------------------------------
def ones(
    shape: Tuple[int], dtype=np.float32, track_gradient=False, **kwargs
) -> "Tensor":
    """Create ones values with explicit dtype and tracking."""
    return Tensor(
        np.ones(shape=shape, dtype=dtype, **kwargs),
        track_gradient=track_gradient,
    )


def ones_like(
    tensor: "Tensor", dtype=np.float32, track_gradient=False, **kwargs
) -> "Tensor":
    """Create ones like values with explicit dtype and tracking."""
    return Tensor(
        np.ones_like(tensor.numpy(), dtype=dtype, **kwargs),
        track_gradient=track_gradient,
    )


def zeros(
    shape: Tuple[int], dtype=np.float32, track_gradient=False, **kwargs
) -> "Tensor":
    """Create zeros values with explicit dtype and tracking."""
    return Tensor(
        np.zeros(shape=shape, dtype=dtype, **kwargs),
        track_gradient=track_gradient,
    )


def zeros_like(
    tensor: "Tensor", dtype=np.float32, track_gradient=False, **kwargs
) -> "Tensor":
    """Create zeros like values with explicit dtype and tracking."""
    return Tensor(
        np.zeros_like(tensor.numpy(), dtype=dtype, **kwargs),
        track_gradient=track_gradient,
    )


def empty(
    shape: Tuple[int], dtype=np.float32, track_gradient=False, **kwargs
) -> "Tensor":
    """Create empty values with explicit dtype and tracking."""
    return Tensor(
        np.empty(shape=shape, dtype=dtype, **kwargs),
        track_gradient=track_gradient,
    )


def empty_like(
    tensor: "Tensor", dtype=np.float32, track_gradient=False, **kwargs
) -> "Tensor":
    """Create empty like values with explicit dtype and tracking."""
    return Tensor(
        np.empty_like(tensor.numpy(), dtype=dtype, **kwargs),
        track_gradient=track_gradient,
    )


# -----------------------------------------------------------------------------
# ------------------------------- Tensor Class --------------------------------
# -----------------------------------------------------------------------------
class Copy(UnaryOp):
    """Differentiable copying with independent output storage.

    Notes
    -----
    Forward copies the values without sharing mutable storage.
    The copy is an identity map mathematically, so backward passes
    G unchanged to the original tensor.
    """

    def forward(self):
        """Copy the operand and preserve its graph connection."""
        return Tensor(
            self.get_value().copy(),
            parents=self.parents,
            is_leaf=False,
            track_gradient=self.track_gradient,
            op_name="Copy(UnaryOp)",
        )

    def backward(self, gradient=None):
        """Return the unchanged incoming derivative to the source tensor."""
        self._set_gradients(gradient)


class Tensor:
    """A toydiff.Tensor is a multi-dimensional matrix containing elements of a
    single data type.

    Chaining tensors with arbitrary operations will generate a differentiable
    computational graph. Derivatives are computed using the chain rule. Only
    Tensors with `track_gradient=True` will receive a gradient Tensor once
    'backward' is called.

    Intermediate derivates are stored by default.

    Tensor creation
    ---------------
    You can create a tensor passing an array or an array-wrappable object:
    >>> import toydiff as tdf
    >>> import numpy as np
    >>> a = tdf.Tensor([1, 2, 3], track_gradient=True)
    >>> b = tdf.Tensor(np.random.rand(3, 3), track_gradient=True)

    ToyDiff also supports some functions to generate Tensors with ease:
    >>> tdf.rand((3,3), track_gradient=True)
    >>> tdf.zeros((3,3), track_gradient=True)
    >>> tdf.ones_like(a, track_gradient=True)

    Forward computation
    -------------------
    Simply operate like you would in NumPy
    >>> c = a + b

    `c` is now a non-leaf tensor whose parents are `a` and `b` and whose
    backward operation is the derivative of the addition function.

    We can add as many operations as we want:

    >>> d = tdf.log(c)
    >>> e = tdf.sum(d)

    Backward computation
    --------------------
    Calling backward on the last node of the graph will fill the gradients of
    all tensors in the graph that have `track_gradient=True`, storing them in
    an attribute called `gradient`:

    >>> e.backward()
    >>> print(a.gradient)

    Parameters
    ----------
    value : obj
        Object for the Tensor to wrap.
    is_leaf : bool, optional, default: True
        Whether this Tensor is a leaf node (no parents) or not.
    track_gradient : optional, default: False
        If True, gradients will be tracked for this tensor.
    parents : list of Tensor, optional, default: None
        Tensors that originated self. For example, the operation a + b = c will
        generate a Tensor `c` whose parents are `a` and `b`.
    op_name : str
        Name of the operation that generated self Tensor. Should be None for
        leaf tensors.

    Attributes
    ----------
    gradient : Tensor, default: None
        Gradient (of Tensor type) of self Tensor.
    backward_fn : callable, default: None
        Backward function of self Tensor if it has been created using an
        operation.

    Notes
    -----
    For an output y and incoming sensitivity G, backward computes the
    gradient of sum_i G_i * y_i with respect to tracked graph inputs.
    Leaf gradients accumulate across calls; intermediate gradients are
    fresh for each call. Mutating saved operands or results invalidates
    the original calculation and is detected during backward.
    NumPy inputs retain their dtype unless explicitly overridden; ordinary
    Python inputs default to float32.
    """

    __slots__ = [
        "value",
        "dtype",
        "is_leaf",
        "track_gradient",
        "parents",
        "gradient",
        "backward_fn",
        "op_name",
        "__backward_called",
    ]

    def __init__(
        self,
        value,
        dtype=None,
        is_leaf=True,
        track_gradient=False,
        parents=None,
        op_name=None,
    ):
        """Construct an independent tensor with explicit or inferred precision.

        Parameters
        ----------
        value : array_like
            Input values, copied into independent storage.
        dtype : numpy.dtype, optional
            Preserve NumPy input precision when omitted; Python inputs default
            to float32.
        is_leaf : bool, optional
            Whether this tensor is a graph input.
        track_gradient : bool, optional
            Whether backward should accumulate derivatives.
        parents : list of Tensor, optional
            Operands producing this result.
        op_name : str, optional
            Operation label for non-leaf tensors.
        """

        if op_name is not None and is_leaf:
            raise ValueError("An operation name cannot be assigned to a leaf")

        if dtype is None:
            dtype = (
                value.dtype
                if isinstance(value, (np.ndarray, np.generic))
                else np.float32
            )

        self.value = np.array(value, dtype=dtype)
        self.dtype = self.value.dtype
        self.is_leaf = is_leaf
        self.track_gradient = track_gradient
        self.parents = parents
        self.gradient = None
        self.backward_fn = None
        self.op_name = op_name
        self.__backward_called = False

    def _accumulate_gradient(self, gradient):
        """Add one derivative contribution in the receiving tensor's dtype."""
        values = np.asarray(gradient.numpy(), dtype=self.dtype)

        if values.shape != self.shape:
            raise GradientShapeError(
                f"Wrong gradient shape {values.shape} for {self.shape}"
            )

        if self.gradient is None:
            self.gradient = Tensor(values, dtype=self.dtype)
        else:
            self.gradient.value += values

    def detach(self) -> "Tensor":
        """Detach tensor from the graph.

        Generates a new instance (leaf) Tensor with no gradients and no
        parents. The attribute `track_gradient` will be set to False.

        The internal numpy array will also be copied.

        Returns
        -------
        toydiff.Tensor
            Detached tensor.
        """
        return Tensor(self.value.copy(), dtype=self.dtype, is_leaf=True)

    def __iter__(self):
        """Iterate over stored NumPy values without creating graph nodes."""
        return self.value.__iter__()  # should return tensors, not arrays

    def __setitem__(self, key, value):
        """Assign values unless backward has already used this result."""
        if self.__backward_called:
            msg = (
                "Can't modify Tensor when backwad has been already called. Use"
                " 'detach' method to generate a new instance with same"
                " properties but no gradient"
            )
            raise InplaceModificationError(msg)

        # todo: not sure if this is right
        self.value.__setitem__(key, value)

    def __getitem__(self, key):
        """Select indexed values with a differentiable scatter backward."""
        return OperationRunner(Slice, self).run(key)

    def __gt__(self, other):
        """Compare values with a tensor or scalar and return boolean data."""
        values = other.numpy() if isinstance(other, Tensor) else other
        return Tensor(self.value > values, dtype=np.bool_)

    def __ge__(self, other):
        """Compare values with a tensor or scalar and return boolean data."""
        values = other.numpy() if isinstance(other, Tensor) else other
        return Tensor(self.value >= values, dtype=np.bool_)

    def __lt__(self, other):
        """Compare values with a tensor or scalar and return boolean data."""
        values = other.numpy() if isinstance(other, Tensor) else other
        return Tensor(self.value < values, dtype=np.bool_)

    def __le__(self, other):
        """Compare values with a tensor or scalar and return boolean data."""
        values = other.numpy() if isinstance(other, Tensor) else other
        return Tensor(self.value <= values, dtype=np.bool_)

    def __neg__(self):
        """Return the differentiable elementwise negative."""
        return negative(self)

    def __truediv__(self, other):
        """Divide this tensor by another tensor or numeric value."""
        return divide(self, other)

    def __rtruediv__(self, other):
        """Divide a left-hand operand by this tensor."""
        return divide(other, self)

    def __add__(self, other):
        """Add a tensor or numeric value to this tensor."""
        return add(self, other)

    def __radd__(self, other):
        """Add this tensor to a left-hand operand."""
        return add(other, self)

    def __sub__(self, other):
        """Subtract a tensor or numeric value from this tensor."""
        return subtract(self, other)

    def __rsub__(self, other):
        """Subtract this tensor from a left-hand operand."""
        return subtract(other, self)

    def __pow__(self, exponent):
        """Raise this tensor to a tensor or numeric exponent."""
        return power(self, exponent)

    def __rpow__(self, base):
        """Raise a left-hand base to the power of this tensor."""
        return power(base, self)

    def __mul__(self, other):
        """Multiply this tensor elementwise by another operand."""
        return multiply(self, other)

    def __rmul__(self, other):
        """Multiply a left-hand operand elementwise by this tensor."""
        return multiply(other, self)

    def __matmul__(self, other):
        """Compute a matrix product with this tensor on the left."""
        return matmul(self, other)

    def __rmatmul__(self, other):
        """Compute a matrix product with this tensor on the right."""
        return matmul(other, self)

    def matmul(self, other, *args, **kwargs) -> "Tensor":
        """Matrix multiplication between self and passed tensor"""
        return matmul(self, other, *args, **kwargs)

    def max(self, *args, **kwargs) -> "Tensor":
        """Maximum of self tensor along given axis."""
        return max(self, *args, **kwargs)

    def maximum(self, other) -> "Tensor":
        """Element-wise maximum operation between self and passed tensor."""
        return maximum(self, other)

    def min(self, *args, **kwargs) -> "Tensor":
        """Minimum of self tensor along given axis."""
        return min(self, *args, **kwargs)

    def minimum(self, other) -> "Tensor":
        """Element-wise minimum operation between self and passed tensor."""
        return minimum(self, other)

    def mean(self, axis=None, keepdims=False) -> "Tensor":
        """Compute the arithmetic mean along the specified axis."""
        return mean(self, axis=axis, keepdims=keepdims)

    def std(self, axis=None, ddof=0, keepdims=False) -> "Tensor":
        """Compute the standard deviation along the specified axis."""
        return std(self, axis=axis, ddof=ddof, keepdims=keepdims)

    def sum(self, *args, **kwargs) -> "Tensor":
        """Compute sum along the specified axis."""
        return sum(self, *args, **kwargs)

    def log(self, *args, **kwargs) -> "Tensor":
        """Calculate the natural log of all elements in self tensor."""
        return log(self, *args, **kwargs)

    def exp(self) -> "Tensor":
        """Calculate the exponential of all elements in self tensor."""
        return exp(self)

    def sigmoid(self, *args, **kwargs) -> "Tensor":
        """Calculate sigmoid for all elements in self tensor."""
        return sigmoid(self, *args, **kwargs)

    def abs(self, *args, **kwargs) -> "Tensor":
        """Calculate absolute value for all elements in self tensor."""
        return abs(self, *args, **kwargs)

    def __repr__(self):
        """Return a description of values and gradient-tracking state."""
        rpr_ = self.value.__repr__().replace("array", "Tensor")[:-1]

        if self.op_name is not None:
            func_name = f"{self.op_name}.Backward"
            rpr_ = f"{rpr_}, backward_fn=<{func_name}>)"
        else:
            rpr_ = f"{rpr_}, track_gradient={self.track_gradient})"

        return rpr_

    def __len__(self):
        """Return the length of the leading input dimension."""
        return len(self.value)

    @property
    def size(self):
        """Return the number of stored elements."""
        return self.value.size

    @property
    def shape(self):
        """Return the actual storage shape."""
        return self.value.shape

    @property
    def ndim(self):
        """Return the actual number of dimensions."""
        return self.value.ndim

    @property
    def backward_called(self):
        """If True, the backward pass has already been called on this tensor"""
        return self.__backward_called

    @backward_called.setter
    def backward_called(self, val: bool):
        """Set whether backward has already used this result."""
        self.__backward_called = val

    @property
    def T(self):
        """Reverse the axis order while retaining the gradient connection."""
        return transpose(self)

    def zero_grad(self, criterion="none"):
        """Clear accumulated gradients using an explicit supported mode.

        Parameters
        ----------
        criterion : {"none", "zero"}, optional
            Remove the gradient or replace it with a tensor of zeros.

        Raises
        ------
        ZeroGradientError
            If this tensor does not track gradients.
        ValueError
            If the clearing mode is unsupported.
        """

        if criterion not in {"none", "zero"}:
            raise ValueError(f"Unsupported criterion parameter: {criterion!r}")

        if not self.track_gradient:
            raise ZeroGradientError("This tensor does not track gradients")

        self.gradient = (
            None if criterion == "none" else Tensor(np.zeros_like(self.value))
        )

    def numpy(self) -> np.ndarray:
        """Returns the internal numpy array."""
        return self.value

    def copy(self):
        """Return an independent copy that retains the gradient connection.

        Returns
        -------
        Tensor
            Copied values connected to this tensor's backward graph.
        """
        return OperationRunner(Copy, self).run()

    def reshape(
        self,
        newshape: Union[int, Tuple[int]],
        order: Literal["C", "F", "A"] = "C",
    ) -> "Tensor":
        """Reshape values with an inverse gradient map of the same order."""
        return reshape(self, newshape=newshape, order=order)

    def backward(self, gradient=None):
        """Propagate a gradient while accumulating only new leaf contributions.

        Parameters
        ----------
        gradient : Tensor, optional
            Incoming gradient with the output shape; defaults to ones.

        Raises
        ------
        GradientShapeError
            If the incoming gradient has the wrong shape.
        NullBackwardFunctionError
            If this tensor has no tracked backward computation.
        InplaceModificationError
            If an operand changed after its forward computation.
        """

        if not self.track_gradient:
            raise NullBackwardFunctionError(
                "This tensor does not track gradients"
            )

        if gradient is None:
            gradient = Tensor(np.ones_like(self.value))
        elif not isinstance(gradient, Tensor):
            gradient = Tensor(gradient, dtype=self.dtype)

        if gradient.shape != self.shape:
            raise GradientShapeError(
                f"Wrong gradient shape {gradient.shape} for {self.shape}"
            )

        if self.is_leaf:
            warnings.warn(
                "Calling backward on a leaf tensor fills its gradient",
                stacklevel=2,
            )
            self._accumulate_gradient(gradient)
            return

        sorted_tensors = topological_sort(self)

        for tensor in sorted_tensors:
            if not tensor.is_leaf:
                tensor.gradient = None

        self.gradient = Tensor(gradient.numpy(), dtype=self.dtype)

        for tensor in reversed(sorted_tensors):
            if tensor.is_leaf or not tensor.track_gradient:
                continue

            if tensor.backward_fn is None:
                raise NullBackwardFunctionError(
                    "The tensor has no backward function"
                )

            tensor.backward_fn()
            tensor.backward_called = True
