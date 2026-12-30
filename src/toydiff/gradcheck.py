"""Check derivatives by measuring small changes in function inputs."""

from itertools import product
from math import isclose, isfinite
from typing import Callable

from toydiff.core import Tensor
from toydiff.dtypes import DType
from toydiff.grad_mode import is_grad_enabled, no_grad
from toydiff.ops import zeros_like
from toydiff.utils import topological_sort


def gradcheck(
    function: Callable[..., Tensor],
    inputs: Tensor | tuple[Tensor, ...],
    *,
    eps: float = 1e-6,
    atol: float = 1e-5,
    rtol: float = 1e-3,
) -> bool:
    r"""Compare backward gradients with finite differences.

    Parameters
    ----------
    function : callable
        Deterministic function returning a nonempty float64 Tensor. It must
        not modify its inputs or depend on changing external state. Pass every
        tracked tensor as an explicit argument; fixed untracked constants may
        be captured.
    inputs : Tensor or tuple of Tensor
        Float64 inputs. Their values, flags, and existing gradients stay intact.
        The checker tracks separate copies, regardless of the original flags.
    eps : float, optional
        Positive finite step used on either side of each input value.
    atol, rtol : float, optional
        Finite, nonnegative absolute and relative comparison tolerances.

    Returns
    -------
    bool
        True if every input/output derivative agrees within tolerance.
        A mismatch returns False; it does not change the supplied inputs.

    Raises
    ------
    TypeError
        If inputs or outputs do not use float64 tensors.
    ValueError
        If recording is disabled, inputs are absent or nonfinite, tolerances
        are invalid, the result is empty or
        nonfinite, or the function modifies its inputs or changes output shape.

    Notes
    -----
    For each input value x and each output value f:

    .. math::

        f'(x)\approx\frac{f(x+\varepsilon)-f(x-\varepsilon)}{2\varepsilon}.

    Every output is checked separately, so opposite errors cannot cancel in a
    sum. The stored derivative matrix and repeated evaluations suit small
    examples, not entire training datasets. Avoid nondifferentiable points
    such as ReLU at zero. Random or stateful functions are not supported.

    Examples
    --------
    >>> from toydiff import Tensor
    >>> gradcheck(lambda x: x * x, Tensor([2.0], dtype="float64"))
    True
    """
    if not is_grad_enabled():
        raise ValueError("gradcheck needs gradient recording enabled")
    inputs = (inputs,) if isinstance(inputs, Tensor) else tuple(inputs)
    if not inputs:
        raise ValueError("gradcheck needs at least one input")
    if (
        not isfinite(eps)
        or eps <= 0
        or any(not isfinite(t) or t < 0 for t in (atol, rtol))
    ):
        raise ValueError(
            "gradcheck needs a positive step and nonnegative tolerances"
        )
    if any(
        not isinstance(t, Tensor) or t.dtype != DType.float64 for t in inputs
    ):
        raise TypeError("gradcheck inputs must be float64 Tensors")

    if any(not isfinite(v) for t in inputs for v in t.reshape((-1,)).tolist()):
        raise ValueError("gradcheck needs finite inputs")

    arguments = tuple(t.detach() for t in inputs)
    for tensor in arguments:
        tensor.track_gradient = True
    versions = tuple(t._version for t in arguments)
    result = function(*arguments)
    if tuple(t._version for t in arguments) != versions:
        raise ValueError("gradcheck function must not modify its inputs")
    if not isinstance(result, Tensor) or result.dtype != DType.float64:
        raise TypeError("gradcheck output must be a float64 Tensor")
    if not result.size or any(
        not isfinite(v) for v in result.reshape((-1,)).tolist()
    ):
        raise ValueError("gradcheck needs a nonempty, finite output")

    if any(
        node.is_leaf
        and node.track_gradient
        and all(node is not argument for argument in arguments)
        for node in topological_sort(result)
    ):
        raise ValueError("Pass every tracked tensor to gradcheck explicitly")

    jacobians: list[list[list[float]]] = [[] for _ in arguments]
    output = result.copy() if result.track_gradient else result
    for row in range(result.size):
        for tensor in arguments:
            tensor.zero_grad()
        if output.track_gradient:
            weights = zeros_like(result, dtype=result.dtype).reshape((-1,))
            weights[row] = 1
            output.backward(weights.reshape(result.shape))
        for matrix, tensor in zip(jacobians, arguments):
            matrix.append(
                tensor.gradient.reshape((-1,)).tolist()
                if tensor.gradient is not None
                else [0.0] * tensor.size
            )

    with no_grad():
        for argument, tensor in enumerate(arguments):
            for column, key in enumerate(
                product(*(range(n) for n in tensor.shape))
            ):
                values = []
                for step in (eps, -eps):
                    changed = tuple(t.detach() for t in arguments)
                    changed[argument][key] = Tensor(
                        float(tensor[key].tolist()) + step,
                        dtype=tensor.dtype,
                        backend=tensor.backend,
                    )
                    versions = tuple(t._version for t in changed)
                    evaluated = function(*changed)
                    if tuple(t._version for t in changed) != versions:
                        raise ValueError(
                            "gradcheck function must not modify its inputs"
                        )
                    if (
                        not isinstance(evaluated, Tensor)
                        or evaluated.dtype != DType.float64
                    ):
                        raise TypeError(
                            "gradcheck output must be a float64 Tensor"
                        )
                    if evaluated.shape != result.shape:
                        raise ValueError("gradcheck output shape changed")
                    values.append(evaluated.reshape((-1,)).tolist())
                for row, (positive, negative) in enumerate(zip(*values)):
                    numerical = (positive - negative) / (2 * eps)
                    analytical = jacobians[argument][row][column]
                    if not isfinite(numerical) or not isfinite(analytical):
                        return False
                    if not isclose(
                        numerical, analytical, rel_tol=rtol, abs_tol=atol
                    ):
                        return False
    return True
