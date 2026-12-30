"""Backend-independent differentiable activations and losses."""

from __future__ import annotations

from toydiff.core import Tensor
from toydiff.ops import apply, where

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


def relu(tensor: Tensor) -> Tensor:
    r"""Rectify values with a zero derivative at the origin.

    Parameters
    ----------
    tensor : Tensor
        Input scores or activation values.

    Returns
    -------
    Tensor
        Input-shaped activations with negative values replaced by zero.
        The derivative at zero is defined as zero.

    Notes
    -----
    .. math::

        y=\max(x,0),\qquad \bar x=G\,\mathbf{1}_{x>0}.

    Selection, rather than a maximum tie, preserves the zero convention.

    Examples
    --------
    >>> relu(Tensor([-1.0, 0.0, 2.0])).tolist()
    [0.0, 0.0, 2.0]
    """
    return where(tensor > 0, tensor, 0)


def sigmoid(tensor: Tensor) -> Tensor:
    r"""Evaluate :math:`(1+e^{-x})^{-1}`; see the shared sigmoid rule.

    Parameters
    ----------
    tensor : Tensor
        Input scores or activation values.

    Returns
    -------
    Tensor
        Probabilities between zero and one with the input shape. Finite
        extreme inputs use a stable evaluation.
    """
    return tensor.sigmoid()


def softmax(
    tensor: Tensor,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> Tensor:
    r"""Normalize scores along selected axes, retaining the input shape.

    Parameters
    ----------
    tensor : Tensor
        Input scores.
    axis : int or tuple of int, optional
        Normalization axes; all axes by default.
    keepdims : bool, optional
        Retained for compatibility; probabilities always match input shape.

    Returns
    -------
    Tensor
        Input-shaped probabilities summing to one over each selected
        normalization group for finite scores.

    Notes
    -----
    For the largest score m in each normalization group:

    .. math::

        p_i=\frac{e^{x_i-m}}{\sum_j e^{x_j-m}},\qquad
        \bar x_i=p_i\left(G_i-\sum_j G_jp_j\right).

    Subtracting m prevents overflow without changing probabilities. Native
    and composed executions share this derivative and shape convention.

    Empty inputs preserve their shape and have empty gradients. Float16
    inputs use float32 intermediates and return float16 probabilities or
    log probabilities.

    Examples
    --------
    >>> softmax(Tensor([[0.0, 0.0], [1.0, 1.0]]), axis=1).tolist()
    [[0.5, 0.5], [0.5, 0.5]]
    """
    return apply("softmax", tensor, axis=axis)


def log_softmax(
    tensor: Tensor,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> Tensor:
    r"""Compute stable log probabilities with the same axis rules as softmax.

    Parameters
    ----------
    tensor : Tensor
        Input scores or activation values.
    axis : int or tuple[int, ...] or None, optional
        Axes to reduce or normalize; None selects all axes.
    keepdims : bool, optional
        Retained for compatibility; the output always matches the input shape.

    Returns
    -------
    Tensor
        Input-shaped log probabilities evaluated from shifted scores;
        keepdims does not change the result shape.

    Notes
    -----
    .. math::

        \ell_i=x_i-m-\log\sum_j e^{x_j-m},\qquad
        \bar x_i=G_i-e^{\ell_i}\sum_j G_j.

    The expression does not take the logarithm of underflowed probabilities.

    Empty inputs preserve their shape and have empty gradients. Float16
    inputs use float32 intermediates and return float16 probabilities or
    log probabilities.

    Examples
    --------
    >>> values = log_softmax(Tensor([0.0, 0.0])).tolist()
    >>> [round(value, 6) for value in values]
    [-0.693147, -0.693147]
    """
    return apply("log_softmax", tensor, axis=axis)


def softmin(
    tensor: Tensor,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> Tensor:
    r"""Return :math:`\operatorname{softmax}(-x)` over the requested axes.

    Parameters
    ----------
    tensor : Tensor
        Input scores or activation values.
    axis : int or tuple[int, ...] or None, optional
        Axes to reduce or normalize; None selects all axes.
    keepdims : bool, optional
        Retained for compatibility; the output always matches the input shape.

    Returns
    -------
    Tensor
        Input-shaped probabilities obtained by applying softmax to
        negative scores; smaller scores receive larger probabilities.

    Notes
    -----
    Empty inputs preserve their shape and have empty gradients. Float16
    inputs use float32 intermediates and return float16 probabilities or
    log probabilities.

    Examples
    --------
    >>> softmin(Tensor([1.0, 1.0])).tolist()
    [0.5, 0.5]
    """
    return softmax(-tensor, axis=axis, keepdims=keepdims)


def tanh(tensor: Tensor) -> Tensor:
    r"""Return stable hyperbolic tangent, including saturated finite inputs.

    Parameters
    ----------
    tensor : Tensor
        Input scores or activation values.

    Returns
    -------
    Tensor
        Input-shaped hyperbolic tangents in [-1, 1], using the stable
        native kernel.

    Notes
    -----
    .. math::

        y=\tanh x,\qquad \bar x=G(1-y^2).

    Examples
    --------
    >>> tanh(Tensor([0.0])).tolist()
    [0.0]
    """
    return apply("tanh", tensor)


def _reduce_loss(
    loss: Tensor,
    reduction: str,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> Tensor:
    """Apply one supported reduction to elementwise loss values.

    Parameters
    ----------
    loss : Tensor
        Elementwise loss values to aggregate.
    reduction : str
        Loss aggregation: "mean" averages selected values; "sum" adds them.
    axis : int or tuple[int, ...] or None, optional
        Axes to reduce or normalize; None selects all axes.
    keepdims : bool, optional
        Keep reduced axes as dimensions of size one.

    Returns
    -------
    Tensor
        Mean or sum of the loss over the selected axes, retaining
        reduced dimensions when keepdims is true.

    Raises
    ------
    ValueError
        If reduction is neither "mean" nor "sum".
    """
    if reduction == "mean":
        return loss.mean(axis=axis, keepdims=keepdims)

    if reduction == "sum":
        return loss.sum(axis=axis, keepdims=keepdims)

    raise ValueError(f"Unsupported reduction: {reduction!r}")


def mse_loss(
    output: Tensor,
    target: Tensor,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
    reduction: str = "mean",
) -> Tensor:
    r"""Reduce squared prediction errors over the requested axes.

    Parameters
    ----------
    output : Tensor
        Predicted values.
    target : Tensor
        Target values with the prediction shape.
    axis : int or tuple[int, ...] or None, optional
        Axes to reduce or normalize; None selects all axes.
    keepdims : bool, optional
        Keep reduced axes as dimensions of size one.
    reduction : str, optional
        Loss aggregation: "mean" averages selected values; "sum" adds them.

    Returns
    -------
    Tensor
        Mean or sum of squared errors with the selected dimensions
        reduced. reduction="mean" averages selected scalar errors.

    Raises
    ------
    ValueError
        If reduction is unsupported or operand shapes cannot broadcast.

    Notes
    -----
    .. math::

        e_i=o_i-t_i,\quad L_i=e_i^2,\quad
        \frac{\partial L_i}{\partial o_i}=2e_i,\quad
        \frac{\partial L_i}{\partial t_i}=-2e_i.

    Mean reduction divides by the number of selected values; sum does not.

    Examples
    --------
    >>> mse_loss(Tensor([1.0, 3.0]), Tensor([0.0, 1.0])).tolist()
    2.5
    """
    return _reduce_loss((output - target) ** 2, reduction, axis, keepdims)


def mae_loss(
    output: Tensor,
    target: Tensor,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
    reduction: str = "mean",
) -> Tensor:
    r"""Reduce absolute prediction errors with zero derivative at zero error.

    Parameters
    ----------
    output : Tensor
        Predicted values.
    target : Tensor
        Target values with the prediction shape.
    axis : int or tuple[int, ...] or None, optional
        Axes to reduce or normalize; None selects all axes.
    keepdims : bool, optional
        Keep reduced axes as dimensions of size one.
    reduction : str, optional
        Loss aggregation: "mean" averages selected values; "sum" adds them.

    Returns
    -------
    Tensor
        Mean or sum of absolute errors with the selected dimensions
        reduced; zero errors have zero local derivative.

    Raises
    ------
    ValueError
        If reduction is unsupported or operand shapes cannot broadcast.

    Notes
    -----
    .. math::

        L_i=|o_i-t_i|,\qquad
        \frac{\partial L_i}{\partial o_i}=\operatorname{sign}(o_i-t_i).

    The target derivative has the opposite sign. Mean reduction also divides
    by the selected sample count.

    Examples
    --------
    >>> mae_loss(Tensor([1.0, 3.0]), Tensor([0.0, 1.0])).tolist()
    1.5
    """
    return _reduce_loss((output - target).abs(), reduction, axis, keepdims)


def cross_entropy_loss(
    output: Tensor,
    target: Tensor,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
    reduction: str = "mean",
) -> Tensor:
    r"""Compute cross entropy for probability targets matching the score shape.

    Parameters
    ----------
    output, target : Tensor
        Scores and class probabilities of identical shape.
    axis : int, optional
        Class dimension: one for batches, zero for an unbatched example.
    keepdims : bool, optional
        Retain reduced dimensions with size one.
    reduction : {'mean', 'sum'}, optional
        Reduction over examples and remaining spatial positions.

    Returns
    -------
    Tensor
        Mean or sum of per-example cross entropy after summing the
        class axis. With keepdims=False and no remaining dimensions,
        the result is scalar.

    Raises
    ------
    ValueError
        If output and target shapes differ or reduction is unsupported.

    Notes
    -----
    .. math::

        L=-\sum_c t_c\log\operatorname{softmax}(x)_c,\qquad
        \nabla_xL=p\sum_c t_c-t,\qquad
        \nabla_tL=-\log p.

    For normalized targets the score gradient simplifies to p-t. Integer
    class-index targets are not part of this interface.

    Examples
    --------
    >>> scores = Tensor([[0.0, 0.0]])
    >>> probabilities = Tensor([[1.0, 0.0]])
    >>> round(cross_entropy_loss(scores, probabilities).tolist(), 6)
    0.693147
    """
    if output.shape != target.shape:
        raise ValueError("Probability targets must match the score shape")

    if axis is None:
        axis = 1 if output.ndim > 1 else 0

    loss: Tensor = -(target * log_softmax(output, axis=axis)).sum(
        axis=axis, keepdims=keepdims
    )
    return _reduce_loss(loss, reduction, keepdims=keepdims)
