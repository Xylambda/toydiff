"""Tensors, calculation history, and backward."""

from __future__ import annotations

import math
import warnings
from numbers import Integral
from typing import Any, Iterator

from toydiff.backends import Backend, get_backend
from toydiff.dtypes import DType, as_dtype
from toydiff.exceptions import (
    GradientShapeError,
    InplaceModificationError,
    NullBackwardFunctionError,
    ZeroGradientError,
)
from toydiff.utils import topological_sort


class Tensor:
    r"""Store numbers and optionally track their gradients.

    Parameters
    ----------
    value : array_like or Tensor
        Values to copy.
    dtype : dtype or str, optional
        Arrays keep their dtype. Python values default to float32.
    is_leaf : bool, optional
        Whether the tensor was created directly.
    track_gradient : bool, optional
        Whether to calculate gradients; requires floating-point values.
    parents : list of Tensor, optional
        Input tensors, set automatically for calculated results.
    op_name : str, optional
        Operation name for a calculated result.
    backend : str or Backend, optional
        Where to store values. Tensor inputs keep their backend by default;
        other inputs use the current choice.

    Attributes
    ----------
    gradient : Tensor or None
        Stored gradient with this tensor's shape, dtype, and backend.
    backward_called : bool
        True once backward has used this calculated result; later edits fail.

    Notes
    -----
    A tensor created directly is a leaf. Calculations save their history so
    backward can pass gradients to those leaves. For weighted outputs y:

    .. math::

        L = \sum_i G_i y_i,\qquad \nabla_x L = J_f(x)^\mathsf{T}G.

    G gives each output's weight. J contains the derivatives of y with respect
    to x. Backward applies these derivatives without building J. Leaf gradients
    add up across calls. Saved copies detect edits to values needed by a
    pending backward call.

    Examples
    --------
    >>> x = Tensor([2.0], track_gradient=True)
    >>> (x * x).sum().backward()
    >>> x.gradient.tolist()
    [4.0]
    """

    backend: Backend
    _data: Any
    is_leaf: bool
    _tracking: bool
    _version: int
    parents: list[Tensor] | None
    op_name: str | None
    gradient: Tensor | None
    backward_fn: _Node | None
    backward_called: bool

    __slots__ = (
        "backend",
        "_data",
        "is_leaf",
        "_tracking",
        "_version",
        "parents",
        "op_name",
        "gradient",
        "backward_fn",
        "backward_called",
        "__weakref__",
    )

    def __init__(
        self,
        value: Any,
        dtype: Any = None,
        is_leaf: bool = True,
        track_gradient: bool = False,
        parents: list[Tensor] | None = None,
        op_name: str | None = None,
        *,
        backend: str | Backend | None = None,
    ) -> None:
        """Check the requested shape and number type, then copy the values.

        Parameters
        ----------
        value : Tensor or array_like
            Tensor, array, or number to copy.
        dtype : DType or str or dtype, optional
            Number type, such as "float32".
        is_leaf : bool, optional
            Whether the tensor was created directly.
        track_gradient : bool, optional
            Whether to calculate gradients for this tensor.
        parents : list[Tensor] or None, optional
            Input tensors, or None for a tensor created directly.
        op_name : str or None, optional
            Operation name, or None for a tensor created directly.
        backend : str or Backend or None, optional
            Backend or registered name. Tensor inputs retain their owner when
            omitted; host inputs use the active factory default.
        """
        if op_name is not None and is_leaf:
            raise ValueError("An operation name cannot be assigned to a leaf")

        if backend is None and isinstance(value, Tensor):
            backend = value.backend

        self.backend = get_backend(backend)
        kind: DType = as_dtype(dtype or getattr(value, "dtype", DType.float32))

        if isinstance(value, Tensor):
            if value.backend is not self.backend:
                raise ValueError("Use to_backend for an explicit transfer")

            value = value._data

        self._data = self.backend.array(value, kind)
        self._initialize_graph(is_leaf, track_gradient, parents, op_name)

    def _initialize_graph(
        self,
        is_leaf: bool,
        tracking: bool,
        parents: list[Tensor] | None,
        op_name: str | None,
    ) -> None:
        """Set the tensor's tracking and gradient state.

        Parameters
        ----------
        is_leaf : bool
            Whether the tensor was created directly.
        tracking : bool
            Whether to calculate gradients for this tensor.
        parents : list[Tensor] or None
            Input tensors, or None for a tensor created directly.
        op_name : str or None
            Operation name, or None for a tensor created directly.

        Returns
        -------
        None
            Set tracking, parents, gradient, and backward state.
        """
        self._version = 0
        self.is_leaf = is_leaf
        self.track_gradient = tracking
        self.parents = parents
        self.op_name = op_name
        self.gradient = None
        self.backward_fn = None
        self.backward_called = False

    @classmethod
    def _from_data(
        cls,
        data: Any,
        backend: Backend,
        *,
        tracking: bool = False,
        parents: list[Tensor] | None = None,
        op_name: str | None = None,
    ) -> Tensor:
        """Wrap an existing backend array without copying it.

        Parameters
        ----------
        data : object
            Array stored by this backend.
        backend : Backend
            Backend storing these values.
        tracking : bool, optional
            Whether to calculate gradients for this tensor.
        parents : list[Tensor] or None, optional
            Input tensors, or None for a tensor created directly.
        op_name : str or None, optional
            Operation name, or None for a tensor created directly.

        Returns
        -------
        Tensor
            Tensor using the supplied backend array, without another copy.

        Notes
        -----
        The caller supplies an array that this tensor may safely use directly.
        This method sets up tensor state; the operation chooses the gradient
        rule separately.
        """
        result = cls.__new__(cls)
        result.backend = backend
        kind = backend.dtype(data)
        result._data = backend.array(data, kind, copy=False)
        result._initialize_graph(op_name is None, tracking, parents, op_name)
        return result

    @property
    def track_gradient(self) -> bool:
        """Whether this tensor requests first-order derivatives.

        Returns
        -------
        bool
            Whether the tensor requests first-order derivatives.
        """
        return self._tracking

    @track_gradient.setter
    def track_gradient(self, enabled: bool) -> None:
        """Reject non-floating storage when enabling differentiation.

        Parameters
        ----------
        enabled : bool
            Whether to enable differentiation; requires floating-point storage.

        Returns
        -------
        None
            Updates the tensor's gradient-tracking flag after validating its
            dtype.

        Raises
        ------
        TypeError
            If differentiation is enabled for non-floating-point storage.

        ValueError
            If a non-leaf computation changes its gradient-tracking setting.

        Notes
        -----
        A leaf may change its tracking flag. Existing graph edges retain the
        tracking choices from forward evaluation; enabling a formerly untracked
        leaf does not retroactively connect it to an already computed result.
        """
        if (
            hasattr(self, "_tracking")
            and not self.is_leaf
            and bool(enabled) != self._tracking
        ):
            raise ValueError("Only leaf tensors can change gradient tracking")

        if enabled and not self.dtype.floating:
            raise TypeError("Only floating-point tensors can track gradients")

        self._tracking = bool(enabled)

    @property
    def dtype(self) -> DType:
        """Read the number type from the stored array.

        Returns
        -------
        DType
            Dtype read from the stored array.
        """
        return self.backend.dtype(self._data)

    @property
    def shape(self) -> tuple[int, ...]:
        """Read the array shape without copying its values.

        Returns
        -------
        tuple of int
            Array shape; () for a scalar.
        """
        return self.backend.shape(self._data)

    @property
    def ndim(self) -> int:
        """Return the number of dimensions.

        Returns
        -------
        int
            Number of dimensions; zero for a scalar.
        """
        return len(self.shape)

    @property
    def size(self) -> int:
        """Return the number of stored elements.

        Returns
        -------
        int
            Number of elements; one for a scalar.
        """
        return math.prod(self.shape)

    @property
    def value(self) -> Any:
        """Return a separate NumPy array.

        Returns
        -------
        numpy.ndarray
            Independent NumPy copy. Use assign to change this tensor.
        """
        return self.numpy()

    @value.setter
    def value(self, values: Any) -> None:
        """Replace storage while keeping dtype and shape metadata consistent.

        Parameters
        ----------
        values : Tensor or array_like
            Tensor, array, or number to copy.

        Returns
        -------
        None
            Replaces tensor storage with a copied buffer and updates its actual
            shape and dtype metadata.

        Raises
        ------
        TypeError
            If replacement storage is non-floating-point while tracking is
            enabled.
        InplaceModificationError
            If the result has already been consumed by backward.

        Notes
        -----
        Changing shape or dtype discards any stored gradient, which belongs to
        the previous metadata. A same-shape, same-dtype replacement preserves
        the gradient, matching ordinary parameter assignment.
        """
        self._check_writable()
        dtype = as_dtype(getattr(values, "dtype", self.dtype))

        if self.track_gradient and not dtype.floating:
            raise TypeError("Only floating-point tensors can track gradients")
        data = self.backend.array(values, dtype)

        if dtype != self.dtype or self.backend.shape(data) != self.shape:
            self.gradient = None

        self._data = data
        self._version += 1

    def numpy(self) -> Any:
        """Return a NumPy copy of the stored values.

        Returns
        -------
        numpy.ndarray
            Independent NumPy copy; editing it leaves this tensor unchanged.
        """
        return self.backend.to_numpy(self.backend.copy(self._data))

    def tolist(self) -> Any:
        """Export Python host values without requiring NumPy.

        Returns
        -------
        bool, int, float, or list
            Python scalar for a zero-dimensional tensor, otherwise nested
            lists. Exported values do not share mutable tensor storage.
        """
        return self.backend.to_list(self._data)

    def to_backend(self, backend: str | Backend | None) -> Tensor:
        """Explicitly copy values to an new tensor on another backend.

        This host transfer deliberately stops the previous gradient graph.

        Parameters
        ----------
        backend : str or Backend or None
            Backend name or object; None uses the current choice.

        Returns
        -------
        Tensor
            Separate copy on the target backend, with no earlier gradient
            history.

        Notes
        -----
        Copy through Python values, keeping shape, dtype, and tracking choice.
        The copy starts a new calculation history. Gradients cannot pass back
        to the original tensor.

        Examples
        --------
        >>> x = Tensor([2.0], track_gradient=True)
        >>> moved = (x * x).to_backend("numpy")
        >>> moved.is_leaf, moved.track_gradient, moved.tolist()
        (True, True, [4.0])
        """
        result = Tensor(self.tolist(), dtype=self.dtype, backend=backend)

        if result.shape != self.shape:
            result = result.reshape(self.shape).detach()

        result.track_gradient = self.track_gradient
        return result

    def detach(self) -> Tensor:
        """Copy values into a tensor that starts a new calculation history.

        Returns
        -------
        Tensor
            Separate copy with no gradient history.

        Notes
        -----
        The copy has separate storage and no link to earlier calculations. Use
        copy when gradients should still reach the original tensor.

        Examples
        --------
        >>> x = Tensor([2.0], track_gradient=True)
        >>> independent = x.detach()
        >>> independent[0] = 9.0
        >>> x.tolist(), independent.track_gradient
        ([2.0], False)
        """
        return self._from_data(self.backend.copy(self._data), self.backend)

    def _cast(self, dtype: Any) -> Tensor:
        """Convert values for gradient storage without recording a calculation.

        Parameters
        ----------
        dtype : DType or str or dtype
            Number type, such as "float32".

        Returns
        -------
        Tensor
            Tensor of the requested dtype, without tracking; storage may be
            shared.
        """
        dtype = as_dtype(dtype)

        if dtype == self.dtype and not self.track_gradient:
            return self

        data = self.backend.array(self._data, dtype, copy=False)
        return self._from_data(data, self.backend)

    def assign(self, values: Any) -> Tensor:
        """Write same-shaped values without replacing parameter storage.

        Parameters
        ----------
        values : Tensor or array_like
            Tensor, array, or number to copy.

        Returns
        -------
        Tensor
            This tensor, after updating its values.

        Raises
        ------
        ValueError
            If the source shape differs or a Tensor source uses another
            backend.
        TypeError
            If floating-point values would be assigned to integer storage.
        InplaceModificationError
            If this result has already been consumed by backward.

        Notes
        -----
        The shape must match. Values are converted to this tensor's dtype;
        floating-point values cannot be written into integer storage. Keeping
        the same tensor and storage lets an optimizer retain its state.

        Examples
        --------
        >>> x = Tensor([1.0, 2.0])
        >>> updated = x.assign([3.0, 4.0])
        >>> updated is x
        True
        >>> x.tolist()
        [3.0, 4.0]
        """
        self._check_writable()
        values = self._assignment_value(values)

        if values.shape != self.shape:
            raise ValueError(
                f"Wrong assignment shape {values.shape} for {self.shape}"
            )

        self._version += 1
        self.backend.assign(self._data, values._cast(self.dtype)._data)
        return self

    def _check_writable(self) -> None:
        """Check that this tensor can still be edited.

        Returns
        -------
        None
            Leaves the tensor unchanged when no completed backward pass
            prohibits modification.

        Raises
        ------
        InplaceModificationError
            If backward has already consumed this result.
        """
        if self.backward_called:
            raise InplaceModificationError(
                "Cannot modify a result after backward"
            )

    def _accumulate_gradient(self, gradient: Tensor) -> None:
        """Add a gradient contribution to this tensor.

        Parameters
        ----------
        gradient : Tensor
            Gradient arriving from the result.

        Returns
        -------
        None
            Add to this tensor's gradient in its dtype.

        Raises
        ------
        TypeError
            If the receiving storage is not floating-point.
        GradientShapeError
            If the contribution shape does not match the receiving tensor.
        """
        if not self.dtype.floating:
            raise TypeError(
                "Only floating-point tensors can receive gradients"
            )

        if gradient.shape != self.shape:
            raise GradientShapeError(
                f"Wrong gradient shape {gradient.shape} for {self.shape}"
            )

        gradient = gradient._cast(self.dtype)

        if self.gradient is None:
            self.gradient = gradient.detach()
        else:
            self.gradient.assign(self.gradient + gradient)

    def zero_grad(self, criterion: str = "none") -> None:
        """Clear a tracked gradient with either None or an explicit zero tensor.

        Parameters
        ----------
        criterion : str, optional
            Use "none" to remove the gradient or "zero" to replace it with
            zeros.

        Returns
        -------
        None
            Clear or replace the stored gradient.

        Raises
        ------
        ValueError
            If criterion is neither "none" nor "zero".
        ZeroGradientError
            If this tensor does not track gradients.

        Notes
        -----
        "none" removes the gradient. "zero" replaces it with a zero tensor of
        the same shape, dtype, and backend.

        Examples
        --------
        >>> x = Tensor([2.0], track_gradient=True)
        >>> (x * x).sum().backward()
        >>> x.zero_grad("zero")
        >>> x.gradient.tolist()
        [0.0]
        >>> x.zero_grad()
        >>> x.gradient is None
        True
        """
        if criterion not in {"none", "zero"}:
            raise ValueError(f"Unsupported criterion parameter: {criterion!r}")

        if not self.track_gradient:
            raise ZeroGradientError("This tensor does not track gradients")

        self.gradient = (
            None if criterion == "none" else zeros_like(self, dtype=self.dtype)
        )

    def backward(self, gradient: Any = None) -> None:
        """Accumulate first-order gradients using only backend-independent rules.

        Parameters
        ----------
        gradient : object, optional
            Output gradient with the result shape; None uses ones.

        Returns
        -------
        None
            Fill gradients; add new contributions to leaf gradients.

        Raises
        ------
        NullBackwardFunctionError
            If this tensor is untracked or a required backward rule is absent.
        GradientShapeError
            If the supplied gradient does not match the output shape.
        InplaceModificationError
            If saved forward values were changed before backward evaluation.

        Notes
        -----
        Without a gradient argument, differentiate the sum of all result
        values. A supplied gradient must have exactly the result's shape.

        Leaf gradients add up across calls. Call zero_grad for a fresh training
        step. All saved values are checked before any gradients change.

        Examples
        --------
        >>> x = Tensor([2.0, 3.0], track_gradient=True)
        >>> y = x * x
        >>> y.backward([1.0, 2.0])
        >>> x.gradient.tolist()
        [4.0, 12.0]
        """
        if not self.track_gradient:
            raise NullBackwardFunctionError(
                "This tensor does not track gradients"
            )

        gradient = (
            ones_like(self, dtype=self.dtype)
            if gradient is None
            else _as_tensor(gradient, self.backend, dtype=self.dtype)
        )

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

        nodes: list[Tensor] = [
            tensor
            for tensor in topological_sort(self)
            if not tensor.is_leaf and tensor.track_gradient
        ]

        for tensor in nodes:
            if tensor.backward_fn is None:
                raise NullBackwardFunctionError(
                    "The tensor has no backward function"
                )
            tensor.backward_fn.validate(tensor)

        for tensor in nodes:
            tensor.gradient = None

        self.gradient = gradient._cast(self.dtype).detach()

        for tensor in reversed(nodes):
            tensor.backward_fn(tensor.gradient, tensor)
            tensor.backward_called = True

    def _assignment_value(self, value: Any) -> Tensor:
        """Prepare values for assignment without truncating floats.

        Parameters
        ----------
        value : Tensor or array_like
            Source values on this backend, or host constants.

        Returns
        -------
        Tensor
            Values ready to assign; integer Python containers keep integer
            kind.

        Raises
        ------
        TypeError
            If floating-point values would be truncated into integer storage.
        """
        dtype = self.dtype if _integral_values(value) else None
        result = _as_tensor(value, self.backend, dtype=dtype)

        if not self.dtype.floating and result.dtype.floating:
            raise TypeError(
                "Cannot assign floating-point values to integer storage"
            )

        return result

    def _index_key(self, key: Any) -> Any:
        """Replace Tensor indices with their backend arrays.

        Parameters
        ----------
        key : object
            Native index, Tensor index, or tuple combining indices and slices.

        Returns
        -------
        object
            Index with Tensor entries replaced by their backend arrays.

        Raises
        ------
        ValueError
            If a Tensor index belongs to another backend.
        TypeError
            If a Tensor index has floating-point dtype.
        """
        if isinstance(key, Tensor):
            key = _as_tensor(key, self.backend)

            if key.dtype.floating:
                raise TypeError(
                    "Tensor indices must have integer or boolean dtype"
                )

            return key._data

        if isinstance(key, tuple):
            return tuple(self._index_key(item) for item in key)

        return key

    def __bool__(self) -> bool:
        """Evaluate one scalar value and reject ambiguous multi-value truth.

        Returns
        -------
        bool
            Truth of the sole element, irrespective of its surrounding shape.

        Raises
        ------
        ValueError
            If the tensor has zero or more than one element.

        Notes
        -----
        This explicit control-flow decision exports one value to the host; it
        is not differentiable. Use elementwise operations for tensor masks.
        """
        if self.size != 1:
            raise ValueError("The truth value of this tensor is ambiguous")

        value = self.tolist()

        while isinstance(value, list):
            value = value[0]

        return bool(value)

    def __iter__(self) -> Iterator[Any]:
        """Retain the legacy explicit NumPy iteration interface.

        Returns
        -------
        iterator
            Iterator over the first dimension through a NumPy view.
        """
        return iter(self.numpy())

    def __len__(self) -> int:
        """Return the leading dimension, rejecting unsized scalars.

        Returns
        -------
        int
            Size of the first dimension. Scalar tensors are unsized.
        """
        if not self.shape:
            raise TypeError("len() of an unsized tensor")

        return self.shape[0]

    def __getitem__(self, key: Any) -> Tensor:
        """Select values with accumulating scatter in backward.

        Parameters
        ----------
        key : object
            Index, slice, or tuple accepted by the backend.

        Returns
        -------
        Tensor
            Selected values, still connected to the input for gradients.
        """
        return apply("slice", self, key=self._index_key(key))

    def __setitem__(self, key: Any, value: Any) -> None:
        """Write indexed values through the owning backend.

        Parameters
        ----------
        key : object
            Index, slice, or tuple accepted by the backend.
        value : Tensor or array_like
            Tensor, array, or number to copy.

        Returns
        -------
        None
            Writes the selected values into existing native tensor storage.
        """
        self._check_writable()
        value = self._assignment_value(value)
        key = self._index_key(key)
        kernel = self.backend.lookup("setitem", self.dtype, {"key": key})

        if kernel is None:
            raise NotImplementedError(
                "The backend does not support indexed assignment"
            )

        self._version += 1
        kernel(self._data, key, value._data)

    def __repr__(self) -> str:
        """Describe the tensor without converting its stored values.

        Returns
        -------
        str
            Shape, dtype, backend, and tracking status.
        """
        detail: str = (
            f"Backward={self.op_name}"
            if self.op_name
            else f"track_gradient={self.track_gradient}"
        )
        return f"Tensor(shape={self.shape}, dtype={self.dtype}, backend={self.backend.name}, {detail})"

    def __gt__(self, other: Any) -> Tensor:
        """Compare values without tracking gradients.

        Parameters
        ----------
        other : Tensor or array_like
            Other operand; Tensor or compatible scalar or array-like constant.

        Returns
        -------
        Tensor
            Operation result.
        """
        return apply("greater", self, other)

    def __ge__(self, other: Any) -> Tensor:
        """Compare values without tracking gradients.

        Parameters
        ----------
        other : Tensor or array_like
            Other operand; Tensor or compatible scalar or array-like constant.

        Returns
        -------
        Tensor
            Operation result.
        """
        return apply("greater_equal", self, other)

    def __lt__(self, other: Any) -> Tensor:
        """Compare values without tracking gradients.

        Parameters
        ----------
        other : Tensor or array_like
            Other operand; Tensor or compatible scalar or array-like constant.

        Returns
        -------
        Tensor
            Operation result.
        """
        return apply("less", self, other)

    def __le__(self, other: Any) -> Tensor:
        """Compare values without tracking gradients.

        Parameters
        ----------
        other : Tensor or array_like
            Other operand; Tensor or compatible scalar or array-like constant.

        Returns
        -------
        Tensor
            Operation result.
        """
        return apply("less_equal", self, other)

    def __neg__(self) -> Tensor:
        """Return the differentiable negative.

        Returns
        -------
        Tensor
            Operation result.

        See Also
        --------
        toydiff.ops.negative : Operation semantics and gradient conventions.
        """
        return negative(self)

    def __add__(self, other: Any) -> Tensor:
        """Add a tensor or scalar.

        Parameters
        ----------
        other : Tensor or array_like
            Other operand; Tensor or compatible scalar or array-like constant.

        Returns
        -------
        Tensor
            Operation result.

        See Also
        --------
        toydiff.ops.add : Operation semantics and gradient conventions.
        """
        return add(self, other)

    def __radd__(self, other: Any) -> Tensor:
        """Add a left-hand scalar or tensor.

        Parameters
        ----------
        other : Tensor or array_like
            Other operand; Tensor or compatible scalar or array-like constant.

        Returns
        -------
        Tensor
            Operation result.

        See Also
        --------
        toydiff.ops.add : Operation semantics and gradient conventions.
        """
        return add(other, self)

    def __sub__(self, other: Any) -> Tensor:
        """Subtract a tensor or scalar.

        Parameters
        ----------
        other : Tensor or array_like
            Other operand; Tensor or compatible scalar or array-like constant.

        Returns
        -------
        Tensor
            Operation result.

        See Also
        --------
        toydiff.ops.subtract : Operation semantics and gradient conventions.
        """
        return subtract(self, other)

    def __rsub__(self, other: Any) -> Tensor:
        """Subtract from a left-hand operand.

        Parameters
        ----------
        other : Tensor or array_like
            Other operand; Tensor or compatible scalar or array-like constant.

        Returns
        -------
        Tensor
            Operation result.

        See Also
        --------
        toydiff.ops.subtract : Operation semantics and gradient conventions.
        """
        return subtract(other, self)

    def __mul__(self, other: Any) -> Tensor:
        """Multiply elementwise.

        Parameters
        ----------
        other : Tensor or array_like
            Other operand; Tensor or compatible scalar or array-like constant.

        Returns
        -------
        Tensor
            Operation result.

        See Also
        --------
        toydiff.ops.multiply : Operation semantics and gradient conventions.
        """
        return multiply(self, other)

    def __rmul__(self, other: Any) -> Tensor:
        """Multiply by a left-hand operand.

        Parameters
        ----------
        other : Tensor or array_like
            Other operand; Tensor or compatible scalar or array-like constant.

        Returns
        -------
        Tensor
            Operation result.

        See Also
        --------
        toydiff.ops.multiply : Operation semantics and gradient conventions.
        """
        return multiply(other, self)

    def __truediv__(self, other: Any) -> Tensor:
        """Divide by a tensor or scalar.

        Parameters
        ----------
        other : Tensor or array_like
            Other operand; Tensor or compatible scalar or array-like constant.

        Returns
        -------
        Tensor
            Operation result.

        See Also
        --------
        toydiff.ops.divide : Operation semantics and gradient conventions.
        """
        return divide(self, other)

    def __rtruediv__(self, other: Any) -> Tensor:
        """Divide a left-hand operand by this tensor.

        Parameters
        ----------
        other : Tensor or array_like
            Other operand; Tensor or compatible scalar or array-like constant.

        Returns
        -------
        Tensor
            Operation result.

        See Also
        --------
        toydiff.ops.divide : Operation semantics and gradient conventions.
        """
        return divide(other, self)

    def __pow__(self, other: Any) -> Tensor:
        """Raise values to a tensor or scalar exponent.

        Parameters
        ----------
        other : Tensor or array_like
            Other operand; Tensor or compatible scalar or array-like constant.

        Returns
        -------
        Tensor
            Operation result.

        See Also
        --------
        toydiff.ops.power : Operation semantics and gradient conventions.
        """
        return power(self, other)

    def __rpow__(self, other: Any) -> Tensor:
        """Raise a left-hand base to these exponents.

        Parameters
        ----------
        other : Tensor or array_like
            Other operand; Tensor or compatible scalar or array-like constant.

        Returns
        -------
        Tensor
            Operation result.

        See Also
        --------
        toydiff.ops.power : Operation semantics and gradient conventions.
        """
        return power(other, self)

    def __matmul__(self, other: Any) -> Tensor:
        """Multiply matrices with this operand on the left.

        Parameters
        ----------
        other : Tensor or array_like
            Other operand; Tensor or compatible scalar or array-like constant.

        Returns
        -------
        Tensor
            Operation result.

        See Also
        --------
        toydiff.ops.matmul : Operation semantics and gradient conventions.
        """
        return matmul(self, other)

    def __rmatmul__(self, other: Any) -> Tensor:
        """Multiply matrices with this operand on the right.

        Parameters
        ----------
        other : Tensor or array_like
            Other operand; Tensor or compatible scalar or array-like constant.

        Returns
        -------
        Tensor
            Operation result.

        See Also
        --------
        toydiff.ops.matmul : Operation semantics and gradient conventions.
        """
        return matmul(other, self)

    def matmul(self, other: Any, **kwargs: Any) -> Tensor:
        """Return a vector, matrix, or batched matrix product.

        Parameters
        ----------
        other : Tensor or array_like
            Other operand; Tensor or compatible scalar or array-like constant.
        **kwargs : object
            Extra options passed to the backend function.

        Returns
        -------
        Tensor
            Vector dot product, matrix product, or broadcast batch of matrix
            products. Two vectors yield a scalar.

        See Also
        --------
        toydiff.ops.matmul : Operation semantics and gradient conventions.
        """
        return matmul(self, other, **kwargs)

    def maximum(self, other: Any) -> Tensor:
        """Return elementwise maxima with shared exact-tie gradients.

        Parameters
        ----------
        other : Tensor or array_like
            Other operand; Tensor or compatible scalar or array-like constant.

        Returns
        -------
        Tensor
            Larger values at each broadcast position, with promoted operand
            dtype.

        See Also
        --------
        toydiff.ops.maximum : Operation semantics and gradient conventions.
        """
        return maximum(self, other)

    def minimum(self, other: Any) -> Tensor:
        """Return elementwise minima with shared exact-tie gradients.

        Parameters
        ----------
        other : Tensor or array_like
            Other operand; Tensor or compatible scalar or array-like constant.

        Returns
        -------
        Tensor
            Smaller values at each broadcast position, with promoted operand
            dtype.

        See Also
        --------
        toydiff.ops.minimum : Operation semantics and gradient conventions.
        """
        return minimum(self, other)

    def sum(
        self,
        axis: int | tuple[int, ...] | None = None,
        keepdims: bool = False,
        **kwargs: Any,
    ) -> Tensor:
        """Sum over selected axes.

        Parameters
        ----------
        axis : int or tuple[int, ...] or None, optional
            Dimensions to combine; None selects all.
        keepdims : bool, optional
            Keep combined dimensions with length one.
        **kwargs : object
            Extra options passed to the backend function.

        Returns
        -------
        Tensor
            Sums with selected dimensions removed or retained as ones. Integer
            accumulation uses int64, or uint64 for unsigned inputs.

        See Also
        --------
        toydiff.ops.sum : Operation semantics and gradient conventions.
        """
        return sum(self, axis=axis, keepdims=keepdims, **kwargs)

    def mean(
        self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False
    ) -> Tensor:
        """Average over selected axes.

        Parameters
        ----------
        axis : int or tuple[int, ...] or None, optional
            Dimensions to combine; None selects all.
        keepdims : bool, optional
            Keep combined dimensions with length one.

        Returns
        -------
        Tensor
            Averages with selected dimensions removed or retained as ones.
            Integer inputs are promoted to float64.

        See Also
        --------
        toydiff.ops.mean : Operation semantics and gradient conventions.
        """
        return mean(self, axis=axis, keepdims=keepdims)

    def max(
        self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False
    ) -> Tensor:
        """Reduce maxima over selected axes.

        Parameters
        ----------
        axis : int or tuple[int, ...] or None, optional
            Dimensions to combine; None selects all.
        keepdims : bool, optional
            Keep combined dimensions with length one.

        Returns
        -------
        Tensor
            Largest value in each reduction group, with selected dimensions
            removed or retained as ones.

        See Also
        --------
        toydiff.ops.max : Operation semantics and gradient conventions.
        """
        return max(self, axis=axis, keepdims=keepdims)

    def min(
        self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False
    ) -> Tensor:
        """Reduce minima over selected axes.

        Parameters
        ----------
        axis : int or tuple[int, ...] or None, optional
            Dimensions to combine; None selects all.
        keepdims : bool, optional
            Keep combined dimensions with length one.

        Returns
        -------
        Tensor
            Smallest value in each reduction group, with selected dimensions
            removed or retained as ones.

        See Also
        --------
        toydiff.ops.min : Operation semantics and gradient conventions.
        """
        return min(self, axis=axis, keepdims=keepdims)

    def std(
        self,
        axis: int | tuple[int, ...] | None = None,
        ddof: int = 0,
        keepdims: bool = False,
    ) -> Tensor:
        """Compute corrected standard deviation over selected axes.

        Parameters
        ----------
        axis : int or tuple[int, ...] or None, optional
            Dimensions to combine; None selects all.
        ddof : int, optional
            Correction subtracted from the sample count in the variance
            divisor.
        keepdims : bool, optional
            Keep combined dimensions with length one.

        Returns
        -------
        Tensor
            Standard deviations with selected dimensions removed or retained as
            ones. Integer inputs are promoted to float64.

        See Also
        --------
        toydiff.ops.std : Operation semantics and gradient conventions.
        """
        return std(self, axis=axis, ddof=ddof, keepdims=keepdims)

    def log(self) -> Tensor:
        """Return the natural logarithm.

        Returns
        -------
        Tensor
            Natural logarithms with the input shape. Nonpositive real inputs
            follow the backend domain conventions.

        See Also
        --------
        toydiff.ops.log : Operation semantics and gradient conventions.
        """
        return log(self)

    def exp(self) -> Tensor:
        """Return the elementwise exponential.

        Returns
        -------
        Tensor
            Elementwise exponential with the input shape; integer inputs are
            promoted to float64.

        See Also
        --------
        toydiff.ops.exp : Operation semantics and gradient conventions.
        """
        return exp(self)

    def sigmoid(self) -> Tensor:
        """Return the stable logistic sigmoid.

        Returns
        -------
        Tensor
            Probabilities between zero and one with the input shape. Finite
            extreme inputs use a stable evaluation.

        See Also
        --------
        toydiff.ops.sigmoid : Operation semantics and gradient conventions.
        """
        return sigmoid(self)

    def abs(self) -> Tensor:
        """Return absolute values with signed backward contributions.

        Returns
        -------
        Tensor
            Nonnegative absolute values with the input shape and dtype.

        See Also
        --------
        toydiff.ops.abs : Operation semantics and gradient conventions.
        """
        return abs(self)

    def reshape(
        self, newshape: int | tuple[int, ...], order: str = "C"
    ) -> Tensor:
        """Reshape values and gradients with matching traversal order.

        Parameters
        ----------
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

        See Also
        --------
        toydiff.ops.reshape : Operation semantics and gradient conventions.
        """
        return reshape(self, newshape, order=order)

    def copy(self) -> Tensor:
        """Return an independent differentiable copy.

        Returns
        -------
        Tensor
            Separate copy that still passes gradients to the original.
        """
        return apply("copy", self)

    @property
    def T(self) -> Tensor:
        """Reverse all axes with the inverse backward permutation.

        Returns
        -------
        Tensor
            Tensor with all axes reversed, including batch axes.

        See Also
        --------
        toydiff.ops.transpose : Operation semantics and gradient conventions.
        """
        return transpose(self)


def _integral_values(value: Any) -> bool:
    """Check for integers in Python scalars or nested lists.

    Parameters
    ----------
    value : object
        Scalar, list, tuple, or other assignment input.

    Returns
    -------
    bool
        True only for integer scalars and nested integer lists or tuples.
        Native arrays and Tensor inputs preserve their own dtype instead.
    """
    return isinstance(value, Integral) or (
        isinstance(value, (list, tuple))
        and all(_integral_values(v) for v in value)
    )


def _as_tensor(value: Any, backend: Backend, dtype: Any = None) -> Tensor:
    """Keep an existing tensor or create one from values.

    Parameters
    ----------
    value : Tensor or array_like
        Tensor, array, or number to copy.
    backend : Backend
        Backend storing these values.
    dtype : DType or str or dtype, optional
        Number type, such as "float32".

    Returns
    -------
    Tensor
        The existing tensor, or a new tensor made from the values.

    Notes
    -----
    Existing tensors keep their identity, dtype, and calculation history. dtype
    applies only to new constants. Use to_backend for a copy to another
    backend.

    Examples
    --------
    >>> from toydiff.backends import get_backend
    >>> x = Tensor([1.0])
    >>> _as_tensor(x, x.backend) is x
    True
    >>> _as_tensor(2.0, get_backend("numpy")).tolist()
    2.0
    """
    if isinstance(value, Tensor):
        if value.backend is not backend:
            raise ValueError(
                "Mixed backends require an explicit to_backend transfer"
            )

        return value

    return Tensor(value, dtype=dtype, backend=backend)


from toydiff.ops import (  # noqa: E402
    _Node,
    abs,
    add,
    apply,
    concatenate,
    cos,
    cosh,
    divide,
    empty,
    empty_like,
    exp,
    fma,
    log,
    matmul,
    max,
    maximum,
    mean,
    min,
    minimum,
    multiply,
    negative,
    ones,
    ones_like,
    power,
    reshape,
    sigmoid,
    sign,
    sin,
    sinh,
    squeeze,
    stack,
    std,
    subtract,
    sum,
    tan,
    transpose,
    unsqueeze,
    zeros,
    zeros_like,
)

__all__ = [
    "Tensor",
    "concatenate",
    "stack",
    "squeeze",
    "unsqueeze",
    "abs",
    "add",
    "cos",
    "cosh",
    "divide",
    "empty",
    "empty_like",
    "exp",
    "fma",
    "log",
    "matmul",
    "max",
    "maximum",
    "mean",
    "min",
    "minimum",
    "multiply",
    "negative",
    "ones",
    "ones_like",
    "power",
    "reshape",
    "sigmoid",
    "sign",
    "sin",
    "sinh",
    "std",
    "subtract",
    "sum",
    "tan",
    "transpose",
    "zeros",
    "zeros_like",
]


class _OperationAdapter:
    """Compatibility for direct operation inspection, outside ordinary operation
    calls.

    Parameters
    ----------
    *values : Tensor or array_like
        Tensor operands or constants converted on the operand backend.
    """

    name: str
    values: tuple[Any, ...]
    out: Tensor | None

    def __init__(self, *values: Any) -> None:
        """Retain operands until the legacy runner executes them.

        Parameters
        ----------
        *values : Tensor or array_like
            Tensor operands or constants converted on the operand backend.
        """
        self.values = values
        self.out = None

    def __call__(self, *args: Any, **kwargs: Any) -> Tensor:
        """Delegate execution and all differentiation to the shared operation
        runner.

        Parameters
        ----------
        *args : object
            Inputs passed to forward.
        **kwargs : object
            Extra options passed to the backend function.

        Returns
        -------
        Tensor
            Operation result.
        """
        self.out = apply(self.name, *self.values, **kwargs)
        return self.out

    def get_gradient(self) -> Tensor | None:
        """Return the output gradient only after forward evaluation.

        Returns
        -------
        Tensor or None
            Result gradient, or None if backward has not filled it.

        Raises
        ------
        ValueError
            If forward evaluation has not produced an output.
        """
        if self.out is None:
            raise ValueError("Run the forward computation first")

        return self.out.gradient

    def check_dtype_and_cast(self, value: Any, cast: bool = True) -> Tensor:
        """Preserve legacy explicit cast validation.

        Parameters
        ----------
        value : Tensor or array_like
            Tensor, array, or number to copy.
        cast : bool, optional
            Allow converting non-Tensor inputs to tensors when True.

        Returns
        -------
        Tensor
            The tensor, or a new one if converting values is allowed.
        """
        if not isinstance(value, Tensor) and not cast:
            raise TypeError("Operations require Tensor inputs")

        return value if isinstance(value, Tensor) else Tensor(value)


class Add(_OperationAdapter):
    """Legacy backend; the mathematical rule lives in add."""

    name = "add"


class Sin(_OperationAdapter):
    """Legacy backend; the mathematical rule lives in sin."""

    name = "sin"


class OperationRunner:
    """Legacy operation entry point; normal tensor operations call apply.

    Parameters
    ----------
    operation : type[_OperationAdapter]
        Compatibility operation class to instantiate with the operands.
    *values : Tensor or array_like
        Tensor operands or constants converted on the operand backend.
    """

    def __init__(
        self, operation: type[_OperationAdapter], *values: Any
    ) -> None:
        """Create the requested compatibility backend.

        Parameters
        ----------
        operation : type[_OperationAdapter]
            Compatibility operation class to instantiate with the operands.
        *values : Tensor or array_like
            Tensor operands or constants converted on the operand backend.
        """
        self.operation = operation(*values)

    def run(self, *args: Any, **kwargs: Any) -> Tensor:
        """Evaluate the backend without an additional gradient node.

        Parameters
        ----------
        *args : object
            Inputs passed to forward.
        **kwargs : object
            Extra options passed to the backend function.

        Returns
        -------
        Tensor
            Result from the operation.
        """
        return self.operation(*args, **kwargs)
