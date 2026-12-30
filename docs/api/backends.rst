Backends
********

A backend stores arrays and runs numerical functions. Choose one with
``use_backend``. Follow :doc:`../backend_tutorial` to build an implementation step by step.

.. automodule:: toydiff.backends
   :members: Backend, get_backend, register_backend, use_backend, REQUIRED_PRIMITIVES

NumPy
-----

.. autoclass:: toydiff.backends.numpy.NumPyBackend
   :members:

PyTorch
-------

.. autoclass:: toydiff.backends.torch.TorchBackend
   :members:
