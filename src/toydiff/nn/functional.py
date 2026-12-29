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
    """Rectification with the PyTorch convention of zero derivative at zero.

    Notes
    -----
    For y = max(x, 0), backward is G for x > 0 and zero for x <= 0.
    Choosing zero at the origin matches PyTorch ReLU and differs from
    splitting the gradient at an elementwise maximum tie.
    """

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
    """Hyperbolic tangent without overflowing intermediate exponentials.

    Notes
    -----
    For y = tanh(x), backward is G * (1 - y**2). The stable NumPy
    primitive keeps y in [-1, 1] even where a quotient of exponentials
    would overflow. The derivative approaches zero in saturated regions.
    """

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
    """Stable softmax and log-softmax with an explicit normalization axis.

    Notes
    -----
    For each normalization group, p_i = exp(x_i - m) / sum_j exp(x_j - m),
    where m is its largest score. Subtracting m preserves probabilities
    while avoiding overflow. The log form is
    l_i = x_i - m - log(sum_j exp(x_j - m)).
    Softmax backward is p_i * (G_i - sum_j G_j * p_j).
    Log-softmax backward is G_i - p_i * sum_j G_j.
    Every sum uses the normalization axes and retains dimensions for
    broadcasting. With axis=None, one group contains the whole array.
    """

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

    Notes
    -----
    For errors e_i = output_i - target_i, the elementwise loss is e_i**2.
    Its prediction derivative is 2*e_i; the target derivative is -2*e_i.
    A sum uses these derivatives directly, while a mean divides by the
    number of reduced elements. Axis and keepdims control that reduction.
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

    Notes
    -----
    For errors e_i = output_i - target_i, the loss is abs(e_i).
    Prediction and target derivatives have opposite signs: sign(e_i)
    and -sign(e_i). At zero error both use zero. A mean additionally
    divides by the number of reduced elements.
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

    Notes
    -----
    For scores x and probability targets t, each example has loss
    L = -sum_c t_c * log_softmax(x)_c over the class axis.
    For normalized targets, the score derivative is softmax(x) - t;
    more generally it is softmax(x) * sum_c t_c - t.
    The target derivative is -log_softmax(x). Mean reduction averages
    examples and remaining spatial positions after summing classes.
    Integer class-index targets are not supported by this interface.
    """

    if output.shape != target.shape:
        raise ValueError("Probability targets must match the score shape")

    if axis is None:
        axis = 1 if output.ndim > 1 else 0

    loss = -(target * log_softmax(output, axis=axis)).sum(
        axis=axis, keepdims=keepdims
    )
    return _reduce_loss(loss, reduction, keepdims=keepdims)
