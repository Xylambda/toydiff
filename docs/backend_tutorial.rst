Build a backend, step by step
*****************************

A tensor needs somewhere to keep its numbers. It also needs functions that
add, multiply, and rearrange those numbers. A *backend* supplies both.
toydiff remembers the calculation and finds its derivatives.

Here we will build a backend that uses Python lists. By the end, it will
calculate a mean of squares and its gradients without using NumPy for the
arithmetic. The complete file is :download:`list_backend.py
<../examples/list_backend.py>`.

.. note::

   Steps 1–7 describe the code that runs today. The final section explains
   the proposed stricter contract and array-level backward design. That
   design is documented for review; it has not been implemented yet.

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
   * - ``equal``
     - Compare values, including the interface's NaN and signed-zero rules.
       This example rejects NaNs and distinguishes signed zeros.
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


Proposed design: required primitives and optional shortcuts
===========================================================

This section describes the next design, pending approval to change Python.
It is not a description of a feature already available in the package.

A *primitive* is a numerical operation that every complete backend must
provide directly. Shared formulas build other operations from these pieces.
For example, mean needs sum and division. A backend can provide a direct mean
as a shortcut, but it should work without that shortcut.

Step A: agree on the foundation
-------------------------------

The following is a practical first contract for the library we have today.
It keeps the operations that the current shared formulas ultimately need.
It is not a claim that no smaller mathematical foundation could exist.
Shrinking it further would require more shared formulas and checks that
those formulas preserve the current numerical behavior.

.. list-table:: Proposed required numerical functions
   :header-rows: 1
   :widths: 22 78

   * - Purpose
     - Required names
   * - Arithmetic
     - ``add``, ``multiply``, ``divide``, ``power``, ``negative``
   * - Functions of one value
     - ``absolute``, ``sign``, ``exp``, ``log``, ``sin``, ``cos``, ``tan``,
       ``tanh``
   * - Comparison and selection
     - ``equal``, ``greater``, ``greater_equal``, ``less``, ``less_equal``,
       ``where``, ``maximum``, ``minimum``
   * - Combining values
     - ``sum``, ``max``, ``min``, ``matmul``
   * - Rearranging arrays
     - ``reshape``, ``transpose``, ``broadcast_to``, ``concatenate``
   * - Reading and writing positions
     - ``slice``, ``setitem``, ``scatter_add``
   * - Creating arrays
     - ``full``, ``empty``, ``uniform``, ``normal``

These are requirements for a complete backend, not extra derivative methods
for each primitive. Shared backward formulas also use these same functions.
Random functions serve the public random API; they do not supply derivatives.

Storage methods from step 3 remain required too. Their behavior includes
copying, dtype conversion, and reporting shapes. A function's presence alone
cannot prove that it behaves correctly for every supported input.

``subtract``, ``mean``, ``std``, ``sigmoid``, ``softmax``, and ``log_softmax``
already have shared forward formulas. Direct implementations of those
operations would remain optional. Stack, squeeze, and unsqueeze can continue
using concatenate and reshape through the existing public API.

Step B: reject incomplete backends before use
---------------------------------------------

A backend should publish a mapping of its numerical names to callables.
The included backends already keep such a mapping as ``kernels``. The
proposed contract would make the required entries explicit.

When registering a backend, the engine would:

1. Check that every required storage method exists and is callable.
2. Check that every required primitive has a callable implementation.
3. Collect all missing or noncallable entries into one error.
4. Reject the backend without adding it to the registry if any entry fails.

For example, an adapter missing just ``scatter_add`` must fail even if the
first intended calculation is only addition. A possible diagnostic is:

.. code-block:: text

   TypeError: Backend 'example' is missing required primitive: scatter_add

The same validation must apply to built-in loading and backend objects passed
directly to a tensor or context. Otherwise those routes could bypass the
registration check. Missing optional shortcuts are not errors.

This check establishes that functions are available. It cannot detect a
function that accepts every input but always raises an error, or one that
calculates the wrong answer. Backend comparison tests must check behavior.
A backend must state which dtypes and input forms it supports; a callable is
not a promise to support every dtype.

The Python-list example above is intentionally incomplete. Under this new
contract, registration would reject it until all required entries were
implemented. It must not be granted a hidden exemption merely to keep the
demonstration running. Its scope and example will need updating during the
implementation, rather than weakening the contract.

Step C: run forward through one dispatcher
------------------------------------------

The engine still checks public tensor inputs, chooses their common dtype,
and records history. The dispatcher receives arrays and follows two routes:

.. code-block:: text

   Is there a backend function for this operation?
       yes -> call it
       no  -> call the shared formula using required primitives

For ``mean([4, 9])``, the shared route adds the two values and divides 13 by 2.
A backend's own mean may do that work in one library call instead. Both routes
must return the same kind of array and follow the same public rules.

A primitive has no missing-function fallback: registration has already
required its direct implementation. The shared formulas must reach required
primitives without a circular chain of formulas calling one another.

If a function exists but raises an error, report that error. Do not retry a
shared formula, silently move arrays, or switch libraries.

Step D: give backward the same choice
-------------------------------------

Backward would ask for an optional backend derivative function. If one is
absent, it would run the shared derivative formula on backend arrays.
These formulas would no longer construct temporary toydiff tensors.

A proposed derivative function receives:

* The position of the input whose contribution is requested.
* The saved input arrays and saved output array.
* The gradient arriving from the result.
* Operation options, such as axes, shape, or indexing choices.

It returns one array containing that input's gradient contribution, before
any final sum needed to undo broadcasting. It must not edit the saved arrays
or incoming gradient. A backend may optimize forward, backward, both, or
neither of the optional routes independently.

For tanh, let ``y`` be the saved result and ``g`` the arriving gradient:

.. math::

   \bar{x} = g(1-y^2).

The shared formula would multiply ``y`` by itself, subtract from one, and
multiply by ``g``. A dedicated backend backward function could calculate the
same expression with fewer calls and temporary arrays. Neither route asks
PyTorch or another library to record its own gradient history.

Step E: keep responsibility for the whole calculation in the engine
-------------------------------------------------------------------

Before running any derivative functions, the engine checks write counters.
After each contribution returns, it sums dimensions that forward repeated
through broadcasting and adds the result to the correct tensor's gradient.

The engine also controls which inputs need gradients, calculation order,
dtype rules, float16 working precision, repeated backward calls, and saved
history. It must keep the existing behavior for gradients on intermediate
tensors too. The new array-level route is an internal change, not a reason
to change those public rules.

Step F: prove both routes agree
-------------------------------

The existing high-level tests and forward/backward comparisons with PyTorch
must remain unchanged. They describe the behavior the refactor must preserve.

Additional contract tests would check rejection when any one required
function is missing or noncallable. They would also check direct backend
objects and built-in loading, not just named registration. Separate tests
would force shared and optimized routes and compare their answers, gradients,
errors, and handling of repeated inputs. Adding those tests requires explicit
user approval before any test files are edited.

One existing contract test needs a separate decision:
``test_missing_primitive_is_explicit`` currently removes ``matmul``, creates a
tensor, and expects the later multiplication to raise ``NotImplementedError``.
The proposed strict check would reject that incomplete adapter earlier, when
the tensor selects it. Updating that test would acknowledge an intentional
change to contract validation, not relax a numerical check. It remains
unchanged until its exact edit is approved.

Only after those checks pass should benchmarks decide whether the optional
shortcuts help. A faster implementation is useful only if it keeps the
calculation correct.
