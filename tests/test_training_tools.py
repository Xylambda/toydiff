"""Inference mode and independent numerical derivative checks."""

import pytest

import toydiff as tdf


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_no_grad_restores_nested_context(backend):
    """Recording stops temporarily; parameters and factory requests stay intact."""
    x = tdf.Tensor([2.0], backend=backend, track_gradient=True)
    assert tdf.is_grad_enabled()
    with tdf.no_grad():
        y = x * x
        assert not y.track_gradient and y.is_leaf and y.backward_fn is None
        assert x.track_gradient
        explicit = tdf.ones((1,), backend=backend, track_gradient=True)
        assert explicit.track_gradient
        with pytest.raises(RuntimeError):
            with tdf.no_grad():
                assert not tdf.is_grad_enabled()
                raise RuntimeError("example error")
        assert not tdf.is_grad_enabled()
    assert tdf.is_grad_enabled()
    (x * x).sum().backward()
    assert x.gradient.tolist() == [4.0]


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_gradcheck_preserves_original_inputs(backend):
    """Check every output derivative on copies, preserving input gradient state."""
    x = tdf.Tensor(
        [0.4, 1.2], dtype="float64", backend=backend, track_gradient=True
    )
    (x * x).sum().backward()
    gradient = x.gradient
    version = x._version
    assert tdf.gradcheck(lambda z: tdf.stack((z * z, -z)), x)
    assert x.tolist() == [0.4, 1.2]
    assert x._version == version and x.track_gradient
    assert x.gradient is gradient
    assert gradient.tolist() == [0.8, 2.4]


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_gradcheck_detects_errors_that_cancel_in_sum(backend):
    """Opposite derivative errors cannot cancel when outputs are checked alone."""
    x = tdf.Tensor([0.4, 1.2], dtype="float64", backend=backend)
    assert not tdf.gradcheck(
        lambda z: tdf.stack((z.detach() * z, -z.detach() * z)), x
    )
    assert not x.track_gradient and x.gradient is None


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_gradcheck_multiple_inputs_and_unused_values(backend):
    """Numerical checks handle scalar, empty, and unused input derivatives."""
    x = tdf.Tensor([0.4, 1.2], dtype="float64", backend=backend)
    y = tdf.Tensor(0.7, dtype="float64", backend=backend)
    empty = tdf.Tensor([], dtype="float64", backend=backend)
    assert tdf.gradcheck(lambda a, b: (a * b).sum(), (x, y))
    assert tdf.gradcheck(lambda a, b: a * a, (x, y))
    assert tdf.gradcheck(lambda a: a.sum(), empty)


@pytest.mark.parametrize(
    "options",
    [{"eps": 0}, {"eps": float("nan")}, {"atol": -1}, {"rtol": float("inf")}],
)
def test_gradcheck_rejects_bad_tolerances(options):
    """Invalid step sizes cannot produce meaningless derivative comparisons."""
    x = tdf.Tensor([1.0], dtype="float64")
    with pytest.raises(ValueError):
        tdf.gradcheck(lambda z: z * z, x, **options)


def test_gradcheck_rejects_bad_inputs_and_outputs():
    """Require float64 inputs, meaningful outputs, and a pure function."""
    with pytest.raises(TypeError):
        tdf.gradcheck(lambda z: z, tdf.Tensor([1.0]))
    with pytest.raises(ValueError):
        tdf.gradcheck(lambda: tdf.Tensor(1.0), ())
    x = tdf.Tensor([1.0], dtype="float64")
    with pytest.raises(TypeError):
        tdf.gradcheck(lambda z: 2.0, x)
    with pytest.raises(ValueError):
        tdf.gradcheck(lambda z: z[:0], x)
    with pytest.raises(ValueError):
        tdf.gradcheck(lambda z: z.assign([2.0]), x)
    assert x.tolist() == [1.0]


def test_gradcheck_rejects_disabled_recording_and_nonfinite_inputs():
    """An invalid checking setup must not be reported as a wrong derivative."""
    with tdf.no_grad():
        with pytest.raises(ValueError, match="recording"):
            tdf.gradcheck(lambda z: z * z, tdf.Tensor([1.0], dtype="float64"))
    with pytest.raises(ValueError, match="finite"):
        tdf.gradcheck(
            lambda z: z * 0, tdf.Tensor([float("nan")], dtype="float64")
        )


def test_gradcheck_rejects_hidden_tracked_input_without_changing_it():
    """An omitted parameter must not have its stored gradient overwritten."""
    x = tdf.Tensor([1.0], dtype="float64")
    hidden = tdf.Tensor([2.0], dtype="float64", track_gradient=True)
    (hidden * hidden).sum().backward()
    gradient = hidden.gradient
    with pytest.raises(ValueError, match="explicitly"):
        tdf.gradcheck(lambda z: z * hidden, x)
    assert hidden.gradient is gradient
    assert hidden.gradient.tolist() == [4.0]
