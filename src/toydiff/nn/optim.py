"""Optimizers with independent state for each registered parameter."""

from __future__ import annotations

from toydiff.core import Tensor
from toydiff.exceptions import GradientShapeError
from toydiff.nn.blocks import Module

__all__ = ["Optimizer", "SGD"]


class Optimizer:
    """Base class for optimizers operating on a module's parameters.

    Parameters
    ----------
    model : Module
        Module whose registered parameters are updated.
    lr : float
        Nonnegative learning rate.
    """

    def __init__(self, model: Module, lr: float) -> None:
        """Keep the model and validate a nonnegative learning rate.

        Parameters
        ----------
        model : Module
            Module whose registered parameters are updated.
        lr : float
            Nonnegative learning rate.
        """

        if not lr >= 0:
            raise ValueError("Learning rate must be nonnegative")

        self.model: Module = model
        self.lr: float = lr

    def step(self) -> None:
        """Require subclasses to implement a parameter update.

        Raises
        ------
        NotImplementedError
            Always for this base implementation; subclasses provide the
            operation.
        """
        raise NotImplementedError("Subclasses must implement step")

    def zero_grad(self, criterion: str = "none") -> None:
        """Clear gradients for every registered model parameter.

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
        """
        self.model.zero_grad(criterion)


class SGD(Optimizer):
    r"""Stochastic gradient descent with optional per-parameter momentum.

    Parameters
    ----------
    model : Module
        Model whose registered parameters should be updated.
    lr : float, optional
        Nonnegative learning rate.
    beta : float or None, optional
        Nonnegative momentum coefficient; None and zero disable momentum.

    Notes
    -----
    For each parameter independently, starting with a zero velocity:

    .. math::

        v_t=\beta v_{t-1}+g_t,\qquad
        \theta_t=\theta_{t-1}-\eta v_t.

    Here g_t is its gradient and eta is the learning rate. With no momentum,
    the direction is simply g_t. Parameters without gradients are unchanged.
    Optimizer buffers remain on their parameter's backend.
    """

    def __init__(
        self, model: Module, lr: float = 3e-4, beta: float | None = 0.9
    ) -> None:
        """Initialize independent momentum buffers for the model's parameters.

        Parameters
        ----------
        model : Module
            Module whose registered parameters are updated.
        lr : float, optional
            Nonnegative learning rate.
        beta : float or None, optional
            Nonnegative momentum coefficient; None and zero disable momentum.
        """
        super().__init__(model, lr)

        if beta is not None and not beta >= 0:
            raise ValueError("Momentum must be nonnegative")

        self.beta: float | None = beta
        self._momentum: dict[Tensor, Tensor] = {}

    def step(self) -> None:
        """Update parameters with gradients, retaining momentum between calls.

        Returns
        -------
        None
            Updates registered parameters that have gradients, and updates
            any optimizer state in place.

        Raises
        ------
        GradientShapeError
            If a gradient or existing momentum buffer has the wrong shape.
        ValueError
            If a gradient belongs to another backend.
        InplaceModificationError
            If a parameter cannot be written after backward.

        Notes
        -----
        Shapes, backend ownership, momentum dimensions, and writable state are
        checked for every parameter before any parameter or optimizer state is
        updated. Resizing a parameter with existing momentum requires a fresh
        optimizer; old momentum is never broadcast into the new shape.
        """

        for parameter in self.model.parameters():
            gradient = parameter.gradient

            if gradient is None:
                continue

            if gradient.shape != parameter.shape:
                raise GradientShapeError(
                    "Gradient shape does not match parameter"
                )

            if gradient.backend is not parameter.backend:
                raise ValueError("Gradient backend does not match parameter")

            parameter._check_writable()
            previous = self._momentum.get(parameter)

            if previous is not None and previous.shape != parameter.shape:
                raise GradientShapeError(
                    "Momentum shape changed; create a new optimizer"
                )

        for parameter in self.model.parameters():
            if parameter.gradient is None:
                continue

            gradient: Tensor = parameter.gradient

            direction: Tensor = gradient

            if self.beta is not None and self.beta != 0:
                previous = self._momentum.get(parameter)
                direction = (
                    gradient.detach()
                    if previous is None
                    else (self.beta * previous + gradient)
                )
                self._momentum[parameter] = direction

            parameter.assign(parameter.detach() - self.lr * direction)

    def __repr__(self) -> str:
        """Return the learning rate and momentum for inspection.

        Returns
        -------
        str
            Optimizer name, learning rate, and momentum setting.
        """
        return f"SGD(lr={self.lr}, beta={self.beta})"
