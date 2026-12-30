Toydiff
*******

Tensors
-------

.. automodule:: toydiff.core
   :members: Tensor

Operations and derivatives
--------------------------

.. automodule:: toydiff.ops
   :members:

Neural networks
---------------

.. automodule:: toydiff.nn.functional
   :members:

.. automodule:: toydiff.nn.blocks
   :members: Module, Linear

.. automodule:: toydiff.nn.init
   :members:

.. automodule:: toydiff.nn.optim
   :members: Optimizer, SGD

Backend contracts
-----------------

.. automodule:: toydiff.backends
   :members: Backend, get_backend, register_backend, use_backend

Engine internals
----------------

These helpers explain how the engine uses shape metadata before it calls
numerical kernels. They are implementation details rather than stable public
APIs.

.. autofunction:: toydiff.ops._axes

.. autofunction:: toydiff.ops._inputs

.. autofunction:: toydiff.ops._broadcast_shape

.. autofunction:: toydiff.ops._sum_to_shape

.. autofunction:: toydiff.ops._restore

.. autofunction:: toydiff.execution.execute
