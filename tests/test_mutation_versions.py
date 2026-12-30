"""Write counters protect saved calculations without scanning their arrays."""

import pytest

import toydiff as tdf
from toydiff.exceptions import InplaceModificationError


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("write", ["assign", "index", "replace"])
def test_same_value_write_invalidates_saved_calculation(backend, write):
    """A write is detected even if the numerical value stays unchanged."""
    x = tdf.Tensor([2.0], backend=backend, track_gradient=True)
    result = (x * x).sum()
    if write == "assign":
        x.assign([2.0])
    elif write == "index":
        x[0] = 2.0
    else:
        x.value = [2.0]
    with pytest.raises(InplaceModificationError):
        result.backward()
    assert x.gradient is None


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_export_does_not_change_tensor_metadata(backend):
    """An exported array's edits cannot change tensor shape or dtype."""
    x = tdf.Tensor([2.0, 3.0], backend=backend, track_gradient=True)
    result = (x * x).sum()
    exported = x.numpy()
    exported[:] = 99
    exported.resize((1, 2))
    result.backward()
    assert x.shape == (2,)
    assert x.gradient.tolist() == [4.0, 6.0]
