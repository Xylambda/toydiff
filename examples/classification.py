"""Teach a linear model to separate two groups of points."""

import argparse

import toydiff as tdf
from toydiff.nn.blocks import Linear
from toydiff.nn.functional import cross_entropy_loss, softmax
from toydiff.nn.optim import SGD


def train(backend: str = "numpy") -> tuple[list[int], float]:
    """Train on six points and report the chosen group for each one.

    Parameters
    ----------
    backend : {'numpy', 'torch'}, optional
        Library that stores arrays and performs numerical operations.

    Returns
    -------
    predictions : list of int
        Chosen class for each training point, in input order.
    loss : float
        Cross entropy measured after the last update.
    """
    with tdf.use_backend(backend):
        inputs = tdf.Tensor(
            [
                [-2.0, -1.0],
                [-1.0, -2.0],
                [-2.0, -2.0],
                [1.0, 2.0],
                [2.0, 1.0],
                [2.0, 2.0],
            ]
        )
        left = tdf.Tensor([1.0, 0.0])
        right = tdf.Tensor([0.0, 1.0])
        targets = tdf.stack((left, left, left, right, right, right))
        model = Linear(2, 2, bias=True)
        assert model.bias is not None
        model.weights.assign([[0.0, 0.0], [0.0, 0.0]])
        model.bias.assign([0.0, 0.0])
        optimizer = SGD(model, lr=0.1, beta=0)

        for _ in range(100):
            optimizer.zero_grad()
            loss = cross_entropy_loss(model(inputs), targets)
            loss.backward()
            optimizer.step()

        with tdf.no_grad():
            scores = model(inputs)
            probabilities = softmax(scores, axis=1)
            final_loss = float(cross_entropy_loss(scores, targets).tolist())
        predictions = [
            0 if row[0] >= row[1] else 1 for row in probabilities.tolist()
        ]
        print(f"Predicted groups: {predictions}")
        print(f"Final loss: {final_loss:.4f}")
        return predictions, final_loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend", choices=("numpy", "torch"), default="numpy"
    )
    train(parser.parse_args().backend)
