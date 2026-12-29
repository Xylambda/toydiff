"""Shared, repeatable random state for the test suite."""

import numpy as np
import pytest
import torch


@pytest.fixture(autouse=True)
def random_state():
    """Restore random state after giving each test the same starting seed.

    Yields
    ------
    None
        Control to the test with isolated NumPy and PyTorch random state.
    """
    numpy_state = np.random.get_state()
    with torch.random.fork_rng(devices=[]):
        np.random.seed(0)
        torch.manual_seed(0)
        yield
    np.random.set_state(numpy_state)
