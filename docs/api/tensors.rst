Tensors
*******

A tensor stores numbers and, when requested, the history needed to calculate
their gradients. The usage guide has a complete first example.

.. autoclass:: toydiff.Tensor
   :members:
   :special-members: __bool__, __getitem__, __setitem__

Control gradient recording
--------------------------

.. automodule:: toydiff.grad_mode
   :members:
