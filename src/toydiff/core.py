"""Backend-independent tensors and first-order reverse differentiation."""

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
    r"""Owned numerical values with an optional first-order gradient graph.

    Parameters
    ----------
    value : array_like or Tensor
        Values copied into independent backend-owned storage.
    dtype : dtype or str, optional
        Preserve array precision; Python inputs default to float32.
    is_leaf : bool, optional
        Whether this tensor is a graph input.
    track_gradient : bool, optional
        Request derivatives; only floating-point tensors may track gradients.
    parents : list of Tensor, optional
        Graph inputs, normally assigned by operation dispatch.
    op_name : str, optional
        Label for a non-leaf computation.
    backend : str or Backend, optional
        Storage implementation. Existing Tensor values retain their adapter
        when omitted; host values use the active factory default.

    Attributes
    ----------
    gradient : Tensor or None
        Accumulated output sensitivity for this tensor, with matching shape,
        dtype, and backend. None means no gradient is currently stored.
    backward_called : bool
        Whether this result has been consumed by a backward pass. Public
        assignment methods reject later writes to a consumed result.

    Notes
    -----
    Given output sensitivities G, backward computes

    .. math::

        L = \sum_i G_i y_i,\qquad \nabla_x L = J_f(x)^\mathsf{T}G.

    Here f maps input values x to outputs y. Its Jacobian J collects the
    derivative of each output with respect to each input. Backward applies
    these derivatives to G without constructing the full Jacobian matrix.

    Leaf gradients accumulate across calls. Intermediate gradients are fresh
    for each call. Backend-owned copies detect invalidating mutations.
    ``numpy()`` and ``value`` retain the legacy writable CPU NumPy interface;
    numerical engine code never uses this interoperability interface.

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
        """Normalize metadata and create independent native storage.

        Parameters
        ----------
        value : Tensor or array_like
            Tensor, array-like, or scalar values accepted by the owning
            backend.
        dtype : DType or str or dtype, optional
            Portable dtype name or supported library dtype; see DType.
        is_leaf : bool, optional
            Whether this tensor is a graph input rather than an operation
            result.
        track_gradient : bool, optional
            Whether the floating-point leaf should accumulate gradients.
        parents : list[Tensor] or None, optional
            Input nodes of the computation; None for an independent leaf.
        op_name : str or None, optional
            Operation label for a non-leaf tensor, or None for a leaf.
        backend : str or Backend or None, optional
            Adapter or registered name. Tensor inputs retain their owner when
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
        """Initialize graph state independently of native buffer types.

        Parameters
        ----------
        is_leaf : bool
            Whether this tensor is a graph input rather than an operation
            result.
        tracking : bool
            Whether this floating-point tensor participates in differentiation.
        parents : list[Tensor] or None
            Input nodes of the computation; None for an independent leaf.
        op_name : str or None
            Operation label for a non-leaf tensor, or None for a leaf.

        Returns
        -------
        None
            Initializes leaf status, graph links, gradient storage, and
            backward state on this tensor.
        """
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
        """Wrap an owned kernel result without a redundant numerical copy.

        Parameters
        ----------
        data : object
            Opaque native buffer owned by the selected backend.
        backend : Backend
            Adapter owning the values; implicit transfers are rejected.
        tracking : bool, optional
            Whether this floating-point tensor participates in differentiation.
        parents : list[Tensor] or None, optional
            Input nodes of the computation; None for an independent leaf.
        op_name : str or None, optional
            Operation label for a non-leaf tensor, or None for a leaf.

        Returns
        -------
        Tensor
            Tensor wrapping the owned kernel buffer without a redundant
            numerical copy. Graph metadata is initialized from the supplied
            arguments.

        Notes
        -----
        This is an internal ownership boundary: data must already belong to
        backend and be safe for this tensor to own. A kernel must return
        independent writable storage when the public operation promises a copy.
        The method initializes graph metadata but does not choose a gradient
        rule.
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
            Updates the tensor's gradient-tracking flag after validating
            its dtype.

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
        """Read portable dtype metadata from the actual native buffer.

        Returns
        -------
        DType
            Current portable dtype read from the native storage, rather
            than a cached construction-time value.
        """
        return self.backend.dtype(self._data)

    @property
    def shape(self) -> tuple[int, ...]:
        """Read shape metadata without exporting values.

        Returns
        -------
        tuple of int
            Current dimensions of the native buffer. A scalar has shape ().
        """
        return self.backend.shape(self._data)

    @property
    def ndim(self) -> int:
        """Return the number of logical dimensions.

        Returns
        -------
        int
            Number of axes; zero for a scalar.
        """
        return len(self.shape)

    @property
    def size(self) -> int:
        """Return the number of stored elements.

        Returns
        -------
        int
            Product of the dimensions; one for a scalar and zero for any
            empty dimension.
        """
        return math.prod(self.shape)

    @property
    def value(self) -> Any:
        """Expose the legacy writable NumPy view through explicit conversion.

        Returns
        -------
        numpy.ndarray
            Writable CPU view sharing this tensor's storage. Prefer assign
            for portable updates.
        """
        return self.numpy()

    @value.setter
    def value(self, values: Any) -> None:
        """Replace storage while keeping dtype and shape metadata consistent.

        Parameters
        ----------
        values : Tensor or array_like
            Tensor, array-like, or scalar values accepted by the owning
            backend.

        Returns
        -------
        None
            Replaces tensor storage with a copied buffer and updates its
            actual shape and dtype metadata.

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

    def numpy(self) -> Any:
        """Explicitly expose a writable CPU NumPy view for compatibility.

        Returns
        -------
        numpy.ndarray
            Writable CPU view sharing this tensor's storage. In-place edits
            may invalidate a saved backward computation.
        """
        return self.backend.to_numpy(self._data)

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
        """Explicitly copy values to an independent leaf on another backend.

        This host transfer deliberately stops the previous gradient graph.

        Parameters
        ----------
        backend : str or Backend or None
            Adapter or registered name; None uses the current factory default.

        Returns
        -------
        Tensor
            Independent leaf on the target backend, preserving shape,
            dtype, and gradient-tracking setting. Previous graph
            connections are discarded.

        Notes
        -----
        Values cross the host as Python scalars or lists. This is an explicit
        copy, including when source and target adapters are the same. Empty
        shapes are restored from metadata because nested empty lists cannot
        encode every zero-length dimension. Differentiation starts at the new
        leaf and never crosses back into the old graph.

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
        """Copy values into an independent untracked leaf on the same backend.

        Returns
        -------
        Tensor
            Independent untracked leaf on the same backend. Unlike a view,
            its writable storage is separate from the source.

        Notes
        -----
        Both the gradient connection and storage sharing are removed. A later
        edit to the detached tensor does not alter the original tensor. Use
        copy instead when an independent result should remain differentiable.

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
        """Return an untracked same-backend cast for gradient and state storage.

        Parameters
        ----------
        dtype : DType or str or dtype
            Portable dtype name or supported library dtype; see DType.

        Returns
        -------
        Tensor
            Untracked tensor in the requested dtype. An already untracked
            matching-dtype tensor is returned unchanged and may therefore
            alias the input.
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
            Tensor, array-like, or scalar values accepted by the owning
            backend.

        Returns
        -------
        Tensor
            This tensor, after copying compatible values into its existing
            storage without changing shape or dtype.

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
        Assignment preserves parameter identity and native storage, which lets
        optimizers retain state keyed by the parameter object. Shapes must
        match
        exactly. Floating-point values cannot be assigned to integer storage;
        other accepted conversions use the destination dtype. Mutation checks
        still apply to values saved for a pending backward pass.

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

        self.backend.assign(self._data, values._cast(self.dtype)._data)
        return self

    def _check_writable(self) -> None:
        """Protect results already consumed by a backward pass.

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
        """Add a correctly shaped contribution in the receiving input dtype.

        Parameters
        ----------
        gradient : Tensor
            Incoming output sensitivity on the same backend.

        Returns
        -------
        None
            Adds the contribution to this tensor's gradient in its storage
            dtype, creating independent gradient storage when necessary.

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
            Gradient reset mode: "none" removes storage; "zero" fills it with
            zeros.

        Returns
        -------
        None
            Clears gradient state in place according to criterion; no
            tensor or model is returned.

        Raises
        ------
        ValueError
            If criterion is neither "none" nor "zero".
        ZeroGradientError
            If this tensor does not track gradients.

        Notes
        -----
        The "none" mode releases the current gradient reference; the next
        backward call allocates an accumulator. The "zero" mode installs an
        explicit zero tensor with the parameter's shape, dtype, and backend.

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
            Output sensitivity with the result shape; None uses ones.

        Returns
        -------
        None
            Populates gradients on reachable tracked tensors. Leaf
            gradients accumulate; intermediate gradients are reset for this
            backward call.

        Raises
        ------
        NullBackwardFunctionError
            If this tensor is untracked or a required backward rule is absent.
        GradientShapeError
            If the supplied sensitivity does not match the output shape.
        InplaceModificationError
            If saved forward values were changed before backward evaluation.

        Notes
        -----
        Without an explicit gradient, every output element receives sensitivity
        one; for a nonscalar result this differentiates the sum of its
        elements.
        An explicit sensitivity must match the complete output shape: it is not
        broadcast. Repeated calls add to leaf gradients, so zero_grad is needed
        when independent training steps should not accumulate.

        Every reachable tracked node validates its snapshots before gradients
        are reset or accumulated. A stale forward value therefore raises before
        a successful branch can partly update the leaves.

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

        ordered: list[Tensor] = topological_sort(self)

        for tensor in ordered:
            if not tensor.is_leaf and tensor.track_gradient:
                if tensor.backward_fn is None:
                    raise NullBackwardFunctionError(
                        "The tensor has no backward function"
                    )
                tensor.backward_fn.validate(tensor)

        for tensor in ordered:
            if not tensor.is_leaf:
                tensor.gradient = None

        self.gradient = gradient._cast(self.dtype).detach()

        for tensor in reversed(ordered):
            if tensor.is_leaf or not tensor.track_gradient:
                continue

            if tensor.backward_fn is None:
                raise NullBackwardFunctionError(
                    "The tensor has no backward function"
                )

            tensor.backward_fn(tensor.gradient, tensor)
            tensor.backward_called = True

    def _assignment_value(self, value: Any) -> Tensor:
        """Normalize assignment values before potentially lossy casting.

        Parameters
        ----------
        value : Tensor or array_like
            Source values on this backend, or host constants.

        Returns
        -------
        Tensor
            Normalized source; integer Python containers retain integer kind.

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
        """Unwrap same-backend tensor indices without exporting their values.

        Parameters
        ----------
        key : object
            Native index, Tensor index, or tuple combining indices and slices.

        Returns
        -------
        object
            Native index with Tensor entries replaced by their owned buffers.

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
        This explicit control-flow decision exports one value to the host;
        it is not differentiable. Use elementwise operations for tensor masks.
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
            Iterator over the first dimension through the legacy NumPy
            view. Values yielded are NumPy objects, not graph-connected
            Toydiff tensors.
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
            Index, slice, or tuple of indices supported by the owning backend.

        Returns
        -------
        Tensor
            Selected values in independent storage. Backward adds
            contributions when the same input position is selected
            repeatedly.
        """
        return apply("slice", self, key=self._index_key(key))

    def __setitem__(self, key: Any, value: Any) -> None:
        """Write indexed values through the owning backend.

        Parameters
        ----------
        key : object
            Index, slice, or tuple of indices supported by the owning backend.
        value : Tensor or array_like
            Tensor, array-like, or scalar values accepted by the owning
            backend.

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

        kernel(self._data, key, value._data)

    def __repr__(self) -> str:
        """Describe metadata without forcing a host data transfer.

        Returns
        -------
        str
            Shape, dtype, backend name, and gradient metadata; numerical
            values are not exported.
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
            Boolean elementwise comparison with the broadcast operand
            shape. Comparison results never track gradients.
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
            Boolean elementwise comparison with the broadcast operand
            shape. Comparison results never track gradients.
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
            Boolean elementwise comparison with the broadcast operand
            shape. Comparison results never track gradients.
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
            Boolean elementwise comparison with the broadcast operand
            shape. Comparison results never track gradients.
        """
        return apply("less_equal", self, other)

    def __neg__(self) -> Tensor:
        """Return the differentiable negative.

        Returns
        -------
        Tensor
            Negated values with the input shape and dtype.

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
            Elementwise sum with the broadcast shape and promoted operand
            dtype.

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
            Elementwise sum with the broadcast shape and promoted operand
            dtype.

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
            Elementwise difference with the broadcast shape and promoted
            dtype.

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
            Elementwise difference with the broadcast shape and promoted
            dtype.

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
            Elementwise product with the broadcast shape and promoted
            dtype.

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
            Elementwise product with the broadcast shape and promoted
            dtype.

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
            Elementwise quotient with the broadcast shape. Integer inputs
            produce floating-point results.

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
            Elementwise quotient with the broadcast shape. Integer inputs
            produce floating-point results.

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
            Elementwise powers with the broadcast shape. Domain errors
            follow the numerical backend.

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
            Elementwise powers with the broadcast shape. Domain errors
            follow the numerical backend.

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
            Vector dot product, matrix product, or broadcast batch of
            matrix products. Two vectors yield a scalar.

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
            Vector dot product, matrix product, or broadcast batch of
            matrix products. Two vectors yield a scalar.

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
            Additional keyword options forwarded to the operation kernel.

        Returns
        -------
        Tensor
            Vector dot product, matrix product, or broadcast batch of
            matrix products. Two vectors yield a scalar.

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
            Smaller values at each broadcast position, with promoted
            operand dtype.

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
            Axes to reduce or normalize; None selects all axes.
        keepdims : bool, optional
            Keep reduced axes as dimensions of size one.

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
            Axes to reduce or normalize; None selects all axes.
        keepdims : bool, optional
            Keep reduced axes as dimensions of size one.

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
            Axes to reduce or normalize; None selects all axes.
        keepdims : bool, optional
            Keep reduced axes as dimensions of size one.

        Returns
        -------
        Tensor
            Smallest value in each reduction group, with selected
            dimensions removed or retained as ones.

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
            Axes to reduce or normalize; None selects all axes.
        ddof : int, optional
            Correction subtracted from the sample count in the variance
            divisor.
        keepdims : bool, optional
            Keep reduced axes as dimensions of size one.

        Returns
        -------
        Tensor
            Standard deviations with selected dimensions removed or
            retained as ones. Integer inputs are promoted to float64.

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
            Natural logarithms with the input shape. Nonpositive real
            inputs follow the backend domain conventions.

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
            Elementwise exponential with the input shape; integer inputs
            are promoted to float64.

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
            Independent copy that remains connected to the source gradient
            graph when tracking is enabled.
        """
        return apply("copy", self)

    @property
    def T(self) -> Tensor:
        """Reverse all axes with the inverse backward permutation.

        Returns
        -------
        Tensor
            Tensor with all axes reversed, including batch axes; a scalar
            remains scalar.

        See Also
        --------
        toydiff.ops.transpose : Operation semantics and gradient conventions.
        """
        return transpose(self)


def _integral_values(value: Any) -> bool:
    """Recognize integer host literals without guessing array-library types.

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
    """Normalize a constant without importing or exporting an array library.

    Parameters
    ----------
    value : Tensor or array_like
        Tensor, array-like, or scalar values accepted by the owning backend.
    backend : Backend
        Adapter owning the values; implicit transfers are rejected.
    dtype : DType or str or dtype, optional
        Portable dtype name or supported library dtype; see DType.

    Returns
    -------
    Tensor
        Original tensor when already on the requested backend,
        otherwise a new leaf constructed from the supplied values.

    Notes
    -----
    Existing tensors keep their identity and dtype; dtype is used only
    when constructing a constant. This distinction avoids accidentally
    casting a tracked operand or losing its graph connections. Transfers
    between backends require an explicit Tensor.to_backend call.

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
    std,
    subtract,
    sum,
    tan,
    transpose,
    zeros,
    zeros_like,
)

__all__ = [
    "Tensor",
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
    """Compatibility for direct operation inspection, outside normal dispatch.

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
        """Delegate execution and all differentiation to central dispatch.

        Parameters
        ----------
        *args : object
            Positional inputs forwarded to the module or compatibility
            operation.
        **kwargs : object
            Additional keyword options forwarded to the operation kernel.

        Returns
        -------
        Tensor
            Result returned by central operation dispatch; the adapter
            retains it for later gradient inspection.
        """
        self.out = apply(self.name, *self.values, **kwargs)
        return self.out

    def get_gradient(self) -> Tensor | None:
        """Return the output gradient only after forward evaluation.

        Returns
        -------
        Tensor or None
            Current output gradient, possibly None before backward. Forward
            evaluation must already have produced an output.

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
            Tensor, array-like, or scalar values accepted by the owning
            backend.
        cast : bool, optional
            Allow converting non-Tensor inputs to tensors when True.

        Returns
        -------
        Tensor
            Original tensor, or a new tensor from a constant when casting
            is enabled.
        """
        if not isinstance(value, Tensor) and not cast:
            raise TypeError("Operations require Tensor inputs")

        return value if isinstance(value, Tensor) else Tensor(value)


class Add(_OperationAdapter):
    """Legacy adapter; the mathematical rule lives in add."""

    name = "add"


class Sin(_OperationAdapter):
    """Legacy adapter; the mathematical rule lives in sin."""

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
        """Create the requested compatibility adapter.

        Parameters
        ----------
        operation : type[_OperationAdapter]
            Compatibility operation class to instantiate with the operands.
        *values : Tensor or array_like
            Tensor operands or constants converted on the operand backend.
        """
        self.operation = operation(*values)

    def run(self, *args: Any, **kwargs: Any) -> Tensor:
        """Evaluate the adapter without an additional gradient node.

        Parameters
        ----------
        *args : object
            Positional inputs forwarded to the module or compatibility
            operation.
        **kwargs : object
            Additional keyword options forwarded to the operation kernel.

        Returns
        -------
        Tensor
            Compatibility operation result, using the same dispatch and
            gradient rule as ordinary tensor operations.
        """
        return self.operation(*args, **kwargs)
