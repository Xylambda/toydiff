Utilities and errors
********************

Graph traversal
---------------

``topological_sort`` visits each input before the results that depend on it.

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
