"""Train the same small linear model with NumPy or PyTorch storage.

Run ``python examples/backend_example.py --backend numpy`` or select ``torch``.
toydiff computes the gradients in both cases.
"""

import argparse

import toydiff as tdf
from toydiff.nn.blocks import Linear
from toydiff.nn.functional import mse_loss
from toydiff.nn.optim import SGD


def train(backend: str = "numpy") -> float:
    """Fit a line using tensors and parameters on the selected backend.

    Parameters
    ----------
    backend : {'numpy', 'torch'}, optional
        Storage adapter used for data, parameters, and gradients.

    Returns
    -------
    float
        Mean squared error after training on the four input points.

    Notes
    -----
    The target relationship is :math:`y = 2x + 1`.
    """
    with tdf.use_backend(backend):
        inputs: tdf.Tensor = tdf.Tensor([[-1.0], [0.0], [1.0], [2.0]])
        targets: tdf.Tensor = 2 * inputs + 1
        model: Linear = Linear(1, 1, bias=True)
        assert model.bias is not None
        model.weights.assign([[0.0]])
        model.bias.assign([0.0])
        optimizer: SGD = SGD(model, lr=0.1, beta=0)

        for _ in range(200):
            optimizer.zero_grad()
            loss: tdf.Tensor = mse_loss(model(inputs), targets)
            loss.backward()
            optimizer.step()

        with tdf.no_grad():
            final_loss: float = float(
                mse_loss(model(inputs), targets).tolist()
            )
        print(
            f"Backend: {backend}; final mean squared error: {final_loss:.8f}"
        )
        print(f"Weight: {model.weights.tolist()}; bias: {model.bias.tolist()}")
        return final_loss


if __name__ == "__main__":
    parser: argparse.ArgumentParser = argparse.ArgumentParser(__doc__)
    parser.add_argument(
        "--backend", choices=("numpy", "torch"), default="numpy"
    )
    arguments: argparse.Namespace = parser.parse_args()
    train(arguments.backend)
