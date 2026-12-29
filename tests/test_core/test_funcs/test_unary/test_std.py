"""Regression tests for the formerly untested standard deviation operation."""

import pytest
import torch

import toydiff as tdf
from tests.helpers import compare_operation


@pytest.mark.parametrize("ddof", [0, 1])
def test_std_vector_regression(ddof):
    """Compare vector standard deviation and its nonconstant gradient."""
    compare_operation(
        lambda x: tdf.std(x, ddof=ddof),
        lambda x: torch.std(x, correction=ddof),
        [[-2.0, 0.5, 1.0, 3.0]],
    )
