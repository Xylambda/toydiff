import numpy as np
import torch

import toydiff as tdf
from toydiff.testing import generate_input

RTOL = 1e-06


def test_subtract():
    # test 1d
    """Compare subtract values and gradients with PyTorch."""
    (t1, t1_torch), (t2, t2_torch) = generate_input((3,), n_tensors=2)
    out = tdf.subtract(t1, t2)
    out_torch = torch.subtract(t1_torch, t2_torch)

    # call backward
    out.backward()
    out_torch.backward(torch.ones_like(out_torch))

    # test forward
    np.testing.assert_allclose(
        out.numpy(), out_torch.detach().numpy(), rtol=RTOL
    )

    # test backward
    np.testing.assert_allclose(
        t1.gradient.numpy(), t1_torch.grad.numpy(), rtol=RTOL
    )

    np.testing.assert_allclose(
        t2.gradient.numpy(), t2_torch.grad.numpy(), rtol=RTOL
    )

    # -------------------------------------------------------------------------
    # test 2d
    t1, t1_torch = generate_input((3, 3))[0]
    t2, t2_torch = generate_input((3,), n_tensors=2)[0]
    out = tdf.subtract(t1, t2)
    out_torch = torch.subtract(t1_torch, t2_torch)

    # call backward
    out.backward()
    out_torch.backward(torch.ones_like(out_torch))

    # test forward
    np.testing.assert_allclose(
        out.numpy(), out_torch.detach().numpy(), rtol=RTOL
    )

    # test backward
    np.testing.assert_allclose(
        t1.gradient.numpy(), t1_torch.grad.numpy(), rtol=RTOL
    )

    np.testing.assert_allclose(
        t2.gradient.numpy(), t2_torch.grad.numpy(), rtol=RTOL
    )
