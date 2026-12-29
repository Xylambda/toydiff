"""Optimizers with independent state for each registered parameter."""

import numpy as np

from toydiff.exceptions import GradientShapeError

__all__ = ["Optimizer", "SGD"]


class Optimizer:
    """Base class for optimizers operating on a module's parameters."""

    def __init__(self, model, lr):
        """Keep the model and validate a nonnegative learning rate."""

        if not lr >= 0:
            raise ValueError("Learning rate must be nonnegative")

        self.model = model
        self.lr = lr

    def step(self):
        """Require subclasses to implement a parameter update."""
        raise NotImplementedError("Subclasses must implement step")

    def zero_grad(self, criterion="none"):
        """Clear gradients for every registered model parameter."""
        self.model.zero_grad(criterion)


class SGD(Optimizer):
    """Stochastic gradient descent with optional per-parameter momentum.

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
    For parameter theta and gradient g_t, momentum follows
    v_t = beta * v_(t-1) + g_t, starting from a zero buffer.
    The update is theta_t = theta_(t-1) - lr * v_t.
    Each parameter has its own persistent buffer. With beta=None or zero,
    the update reduces to ordinary gradient descent: theta -= lr * g_t.
    Parameters without gradients are left unchanged.
    """

    def __init__(self, model, lr=3e-4, beta=0.9):
        """Initialize independent momentum buffers for the model's parameters."""
        super().__init__(model, lr)

        if beta is not None and not beta >= 0:
            raise ValueError("Momentum must be nonnegative")

        self.beta = beta
        self._momentum = {}

    def step(self):
        """Update parameters with gradients, retaining momentum between calls."""

        for parameter in self.model.parameters():
            if parameter.gradient is None:
                continue

            gradient = parameter.gradient.numpy()

            if gradient.shape != parameter.shape:
                raise GradientShapeError(
                    "Gradient shape does not match parameter"
                )

            direction = gradient

            if self.beta is not None and self.beta != 0:
                previous = self._momentum.get(parameter)
                direction = (
                    gradient.copy()
                    if previous is None
                    else (self.beta * previous + gradient)
                )
                self._momentum[parameter] = direction

            parameter.value[...] -= np.asarray(
                self.lr * direction, dtype=parameter.dtype
            )

    def __repr__(self):
        """Return the learning rate and momentum for inspection."""
        return f"SGD(lr={self.lr}, beta={self.beta})"
