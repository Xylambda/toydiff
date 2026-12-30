Build a backend, step by step
*****************************

A tensor needs somewhere to keep its numbers. It also needs functions that
add, multiply, and rearrange those numbers. A *backend* supplies both.
toydiff remembers the calculation and finds its derivatives.

Here we will build a backend that uses Python lists. By the end, it will
calculate a mean of squares and its gradients without using NumPy for the
arithmetic. The complete file is :download:`list_backend.py
<../examples/list_backend.py>`.

1. Choose a small first goal
============================

Our example supports finite float64 scalars and vectors. It deliberately
rejects matrices and other number types. Start small: getting a few operations
right is more useful than silently accepting values you cannot handle.

The calculation we want is:

.. math::

   L = \frac{x_1^2+x_2^2}{2}.

At :math:`x=(2,3)`, the result is 6.5. Its derivatives are
:math:`\partial L/\partial x_i=x_i`, so backward should give ``[2, 3]``.

Before writing methods, separate the three jobs:

* Storage keeps numbers and their shapes.
* Numerical functions turn stored inputs into stored results.
* The engine remembers which calculations connect the tensors.

Only the first two jobs belong to a backend. It does not need its own
calculation history or training loop.

2. Decide how to store a number
===============================

``_Buffer`` holds a list and a shape. A scalar has shape ``()`` and one
stored value. A vector has shape ``(n,)`` and ``n`` values. An empty vector
has shape ``(0,)``; it is different from a scalar.

.. literalinclude:: ../examples/list_backend.py
   :language: python
   :pyobject: _Buffer

Try reading these three representations before moving on:

.. code-block:: text

   values=[2.0],      shape=()      one scalar
   values=[2.0,3.0],  shape=(2,)    a vector with two values
   values=[],         shape=(0,)    an empty vector

The shape tells an operation how to interpret the list. A backend for another
array library can use that library's arrays instead of this small container.
toydiff does not need access to the list itself.

The checks run when storage is created. Invalid shapes or nonfinite numbers
fail there, before an operation can produce a misleading answer.

3. Give toydiff access to the storage
=====================================

A backend is an ordinary object. It does not need to inherit from another
class. Registration checks that it provides the following methods:

.. list-table:: The storage interface
   :header-rows: 1
   :widths: 20 80

   * - Method
     - Job
   * - ``array``
     - Convert input values to storage of the requested dtype; honor copying.
   * - ``shape``, ``dtype``
     - Describe the stored values without converting them to another library.
   * - ``copy``
     - Return separate storage, so later writes cannot affect the original.
   * - ``assign``
     - Copy new values into existing storage of the same shape and dtype.
   * - ``to_list``
     - Export ordinary Python numbers or lists.
   * - ``to_numpy``
     - Support explicit NumPy conversion. This is the only method in this
       example that imports NumPy.
   * - ``lookup``
     - Return the function for a named operation, or ``None`` if it is absent.

For example, ``array`` handles both Python input and an existing buffer:

.. literalinclude:: ../examples/list_backend.py
   :language: python
   :pyobject: ListBackend.array

Why distinguish creation, copying, and assignment? Suppose two tensors start
with the same values. Changing one should not accidentally change the other.
``copy`` gives them separate storage. ``assign`` instead updates the storage
that already belongs to one tensor; it must not replace the tensor object.

At the public API, toydiff records writes and protects saved calculations.
The backend supplies the numerical write, while the engine updates its counter.

These method excerpts belong inside ``ListBackend``. Use the complete file
when running the tutorial; the excerpts are not separate programs.

The backend must not ask another library to record gradients. For example,
the included PyTorch backend runs its operations with PyTorch's autograd off.
toydiff keeps its own history.

4. Connect names to functions
=============================

When toydiff needs multiplication, it asks ``lookup("multiply")``. The
answer is a function, not the result of a calculation. toydiff then calls
that function with the stored arrays.

.. literalinclude:: ../examples/list_backend.py
   :language: python
   :pyobject: ListBackend.lookup

Follow one request in order:

1. The engine receives ``x * x`` and checks the tensor inputs.
2. It extracts their backend arrays.
3. The dispatcher asks for the function named ``multiply``.
4. The backend returns a callable. No multiplication has happened yet.
5. The dispatcher calls it with the arrays.
6. The engine wraps the result in a tensor and saves a derivative rule when
   gradients are requested.

The actual lookup also receives the dtype and operation options. A backend
can use them to choose an appropriate implementation.

``partial`` supplies the arithmetic rule in advance. The arrays arrive later.
The shared helper then applies that rule to each pair of numbers:

.. literalinclude:: ../examples/list_backend.py
   :language: python
   :pyobject: ListBackend._binary

A scalar can be repeated to match a vector. This is called broadcasting.
Two vectors of incompatible lengths raise an error instead.

5. Supply the operations backward will need
===========================================

Multiplication alone is not enough. Backward needs to create starting
gradients, multiply them, and add contributions that reach the same input.
For our calculation, the backend supplies ``add``, ``multiply``, ``divide``,
``sum``, ``full``, ``reshape``, and ``broadcast_to``.

There is no ``mean`` function in our lookup table. toydiff builds the mean
from a sum and division by the number of values. During backward it repeats
the scalar gradient across the vector and divides by that count.

.. literalinclude:: ../examples/list_backend.py
   :language: python
   :pyobject: ListBackend.sum

A missing operation is not permission to move data to another backend.
If neither a direct function nor a shared calculation exists, toydiff raises
``NotImplementedError``. A function that exists but fails also reports its
error; it does not trigger a second attempt elsewhere.

6. Register it and calculate
============================

From the repository root, run:

.. code-block:: bash

   source .venv/bin/activate
   python examples/list_backend.py

Here is the complete calculation from that file:

.. literalinclude:: ../examples/list_backend.py
   :language: python
   :pyobject: main

We explicitly request float64 because Python inputs otherwise default to
float32, which this small backend does not support. The context selects the
backend for new tensors. It restores the previous choice when it ends.

Expected output:

.. code-block:: text

   Backend: python-list
   Mean of squares: 6.5
   Gradients: [2.0, 3.0]

First, multiplication produces ``[4, 9]``. The mean adds those numbers and
divides by two. ``backward()`` then follows the same calculation in reverse.
We can follow backward in smaller steps:

1. ``backward()`` starts with a gradient of one at the scalar result.
2. The mean divides that gradient by two and repeats it for both values:
   ``[0.5, 0.5]``.
3. For the left input of ``x * x``, multiplication sends back
   ``[0.5, 0.5] * [2, 3] = [1, 1.5]``.
4. The right input receives the same contribution.
5. Both inputs are the same tensor, so the engine adds the two contributions:
   ``[2, 3]``.

A derivative rule returns a contribution. The engine decides which tensor
receives it and adds contributions from repeated uses. This distinction also
matters for optimized backend backward functions.

7. Extend one operation at a time
=================================

Next, choose a calculation you need, such as a matrix product. Add storage
support for its shapes, implement its forward functions, and identify the
functions its derivative rule uses. Compare values and gradients with a
trusted calculation before adding more operations.

Also check empty arrays, repeated inputs, copying, dtype handling, and invalid
shapes. A complete backend needs much more than this teaching example.
Use :doc:`api/backends` for the precise interface and :doc:`design` for the
engine's responsibilities. ``Tensor.numpy()`` returns a copy to protect saved
values; raw backend conversion methods can have different sharing rules.
