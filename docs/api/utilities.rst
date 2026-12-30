Utilities and errors
********************

Graph traversal
---------------

These helpers walk calculation history or support older array-based calls.
Graph drawing is a placeholder and raises NotImplementedError.

.. automodule:: toydiff.utils
   :members:

Comparison inputs
-----------------

The testing helper creates matching toydiff and PyTorch inputs.

.. automodule:: toydiff.testing
   :members:

Errors
------

.. automodule:: toydiff.exceptions
   :members:

Check a derivative numerically
------------------------------

.. autofunction:: toydiff.gradcheck.gradcheck
