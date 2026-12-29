"""Differentiable activations and losses with stable numerical formulas."""

import numpy as np
from scipy.special import log_softmax as scipy_log_softmax
from scipy.special import softmax as scipy_softmax

from toydiff.core import OperationRunner, Tensor, UnaryOp

__all__ = [
    "relu",
    "sigmoid",
    "softmax",
    "log_softmax",
    "softmin",
    "tanh",
    "mse_loss",
    "mae_loss",
    "cross_entropy_loss",
]


class _ReLU(UnaryOp):
    """Rectification with the PyTorch convention of zero derivative at zero."""

    def forward(self):
        """Replace negative values with zero."""
        return Tensor(
            np.maximum(self.get_value(), 0),
            parents=self.parents,
            is_leaf=False,
            track_gradient=self.track_gradient,
            op_name="ReLU(UnaryOp)",
        )

    def backward(self, gradient=None):
        """Pass gradients only through strictly positive values."""
        self._set_gradients(Tensor((self.get_value() > 0) * gradient.numpy()))


class _Tanh(UnaryOp):
    """Hyperbolic tangent without overflowing intermediate exponentials."""

    def forward(self):
        """Compute NumPy's stable hyperbolic tangent."""
        return Tensor(
            np.tanh(self.get_value()),
            parents=self.parents,
            is_leaf=False,
            track_gradient=self.track_gradient,
            op_name="Tanh(UnaryOp)",
        )

    def backward(self, gradient=None):
        """Differentiate using the retained finite forward result."""
        self._set_gradients(
            Tensor((1 - self.out.numpy() ** 2) * gradient.numpy())
        )


class _NormalizedExponential(UnaryOp):
    """Stable softmax and log-softmax with an explicit normalization axis."""

    def forward(self, axis=None, logarithmic=False):
        """Use SciPy's stable implementation without changing output shape."""
        self.axis = axis
        self.logarithmic = logarithmic
        function = scipy_log_softmax if logarithmic else scipy_softmax
        return Tensor(
            function(self.get_value(), axis=axis),
            parents=self.parents,
            is_leaf=False,
            track_gradient=self.track_gradient,
            op_name="NormalizedExponential(UnaryOp)",
        )

    def backward(self, gradient=None):
        """Differentiate normalization without constructing a dense Jacobian."""
        incoming = gradient.numpy()
        values = self.out.numpy()
        if self.logarithmic:
            total = incoming.sum(axis=self.axis, keepdims=True)
            result = incoming - np.exp(values) * total
        else:
            total = (incoming * values).sum(axis=self.axis, keepdims=True)
            result = values * (incoming - total)
        self._set_gradients(Tensor(result))


def relu(tensor):
    """Return positive input values and zero elsewhere."""
    return OperationRunner(_ReLU, tensor).run()


def sigmoid(tensor):
    """Return the elementwise logistic sigmoid."""
    return tensor.sigmoid()


def softmax(tensor, axis=None, keepdims=False):
    """Normalize exponentials over an axis while preserving input shape.

    Parameters
    ----------
    tensor : Tensor
        Input scores.
    axis : int or tuple of int, optional
        Normalization dimensions; all dimensions by default.
    keepdims : bool, optional
        Accepted for compatibility; normalization always preserves shape.

    Returns
    -------
    Tensor
        Probabilities with the same shape as the input.
    """
    return OperationRunner(_NormalizedExponential, tensor).run(axis=axis)


def log_softmax(tensor, axis=None, keepdims=False):
    """Return stable log probabilities with the same axis rules as softmax.

    Parameters
    ----------
    tensor : Tensor
        Input scores.
    axis : int or tuple of int, optional
        Normalization dimensions; all dimensions by default.
    keepdims : bool, optional
        Accepted for compatibility; output shape always matches the input.

    Returns
    -------
    Tensor
        Log probabilities computed without taking the log of underflowed values.
    """
    return OperationRunner(_NormalizedExponential, tensor).run(
        axis=axis, logarithmic=True
    )


def softmin(tensor, axis=None, keepdims=False):
    """Normalize negated scores using the same axis rules as softmax."""
    return softmax(-tensor, axis=axis, keepdims=keepdims)


def tanh(tensor):
    """Return the stable elementwise hyperbolic tangent."""
    return OperationRunner(_Tanh, tensor).run()


def _reduce_loss(loss, reduction, axis=None, keepdims=False):
    """Apply one supported reduction to elementwise loss values."""
    if reduction == "mean":
        return loss.mean(axis=axis, keepdims=keepdims)
    if reduction == "sum":
        return loss.sum(axis=axis, keepdims=keepdims)
    raise ValueError(f"Unsupported reduction: {reduction!r}")


def mse_loss(output, target, axis=None, keepdims=False, reduction="mean"):
    """Reduce squared prediction errors over the requested dimensions.

    Parameters
    ----------
    output, target : Tensor
        Predictions and reference values, with broadcast-compatible shapes.
    axis : int or tuple of int, optional
        Dimensions to reduce; all dimensions by default.
    keepdims : bool, optional
        Retain reduced dimensions with size one.
    reduction : {"mean", "sum"}, optional
        How to combine elementwise errors.

    Returns
    -------
    Tensor
        Reduced squared error.
    """
    return _reduce_loss((output - target) ** 2, reduction, axis, keepdims)


def mae_loss(output, target, axis=None, keepdims=False, reduction="mean"):
    """Reduce absolute prediction errors using the same options as MSE.

    Parameters
    ----------
    output, target : Tensor
        Predictions and reference values, with broadcast-compatible shapes.
    axis : int or tuple of int, optional
        Dimensions to reduce; all dimensions by default.
    keepdims : bool, optional
        Retain reduced dimensions with size one.
    reduction : {"mean", "sum"}, optional
        How to combine elementwise errors.

    Returns
    -------
    Tensor
        Reduced absolute error.
    """
    return _reduce_loss((output - target).abs(), reduction, axis, keepdims)


def cross_entropy_loss(
    output, target, axis=None, keepdims=False, reduction="mean"
):
    """Compute cross entropy for probability targets matching the score shape.

    Parameters
    ----------
    output, target : Tensor
        Unnormalized scores and class probabilities of identical shape.
    axis : int, optional
        Class dimension; defaults to dimension one for batches and zero for
        a single unbatched example.
    keepdims : bool, optional
        Retain reduced dimensions with size one.
    reduction : {"mean", "sum"}, optional
        Reduction over examples and any remaining spatial dimensions.

    Returns
    -------
    Tensor
        Cross entropy with gradients for scores and probability targets.
    """
    if output.shape != target.shape:
        raise ValueError("Probability targets must match the score shape")
    if axis is None:
        axis = 1 if output.ndim > 1 else 0
    loss = -(target * log_softmax(output, axis=axis)).sum(
        axis=axis, keepdims=keepdims
    )
    return _reduce_loss(loss, reduction, keepdims=keepdims)
