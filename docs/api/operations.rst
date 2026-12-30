Array operations
****************

Operations work on tensors, arrays, and numbers. They combine compatible
shapes by repeating length-one dimensions. Most functions also have a
matching Tensor method, such as ``x.sum()``.

In the equations, G is the gradient arriving from the result. A barred
input is the contribution sent back to that input.

.. automodule:: toydiff.ops
   :members:
   :exclude-members: apply
