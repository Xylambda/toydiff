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

Our example supports finite float64 scalars and vectors, plus boolean masks
for comparisons. It deliberately rejects matrices and other number types.
Every required primitive is present; matrix multiplication is limited to
a vector dot product because this example does not store matrices. Start small: getting a few operations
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
has shape ``(0,)``; it is different from a scalar. The ``kind`` field records
whether the values are float64 numbers or boolean choices.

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
class. Registration checks that it provides the following callable methods:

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

Numerical functions must return the backend's array storage type, even for
one number. A Python number or immutable library scalar is not enough: a
scalar tensor must still support assignment, copying, and export as an array.

For example, NumPy can return ``np.float32`` from a sum. Its adapter converts
that result to a zero-dimensional array with ``np.asarray``. An existing array
passes through without another copy:

.. literalinclude:: ../src/toydiff/backends/numpy.py
   :language: python
   :pyobject: _array_result

The engine can then wrap that array directly. It does not convert it again.
Public ``Tensor(...)`` construction still copies input values; this trusted
internal route is only for arrays the backend has already prepared. Backends
must also keep public operation results independently writable where the API
requires it, rather than returning an unsafe alias to an existing tensor.

The backend must not ask another library to record gradients. For example,
the included PyTorch backend runs its operations with PyTorch's autograd off.
toydiff keeps its own history.

4. Connect names to functions
=============================

The adapter also publishes a ``kernels`` mapping. Its keys are operation
names and its values are functions. It must include every required primitive.
The constructor registers those functions once:

.. literalinclude:: ../examples/list_backend.py
   :language: python
   :pyobject: ListBackend.__init__

Many functions share a small helper. For example, addition and multiplication
both repeat compatible inputs and visit pairs of numbers. The Python
``operator`` module supplies the arithmetic; we supply the storage handling.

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
Our example supplies all required primitives. This particular calculation uses ``add``, ``multiply``, ``divide``,
``sum``, ``full``, ``reshape``, and ``broadcast_to``.

There is no ``mean`` function in our lookup table. toydiff builds the mean
from a sum and division by the number of values. During backward it repeats
the scalar gradient across the vector and divides by that count.

.. literalinclude:: ../examples/list_backend.py
   :language: python
   :pyobject: ListBackend.sum

A missing required primitive now rejects registration, even if the first
calculation would not use it. Missing optional operations can use shared
formulas. Neither case is permission to move data to another backend.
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
shapes. A backend for general use needs more shape, dtype, and numerical support
than this teaching example.
Use :doc:`api/backends` for the precise interface and :doc:`design` for the
engine's responsibilities. ``Tensor.numpy()`` returns a copy to protect saved
values; raw backend conversion methods can have different sharing rules.


8. Check the complete primitive contract
========================================

The required set is available as
``toydiff.backends.REQUIRED_PRIMITIVES``. It contains these numerical names:

.. list-table:: Every entry must be callable
   :header-rows: 1
   :widths: 22 78

   * - Purpose
     - Required names
   * - Arithmetic
     - ``add``, ``multiply``, ``divide``, ``power``, ``negative``
   * - Functions of one value
     - ``absolute``, ``sign``, ``exp``, ``log``, ``sin``, ``cos``, ``tan``,
       ``tanh``
   * - Comparisons and selection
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

This is the foundation used by the current shared formulas. It is a practical
starting set rather than the smallest set mathematics could express. Random
functions support the public random API; they do not supply derivatives.

Try removing just one required entry from a fresh adapter:

.. code-block:: python

   from examples.list_backend import ListBackend
   import toydiff as tdf

   incomplete = ListBackend()
   del incomplete.kernels["matmul"]
   tdf.register_backend("incomplete", incomplete)

Registration raises ``TypeError`` mentioning ``matmul``. It does not add the
adapter to the registry. Assigning ``None`` to that entry fails too. If several
entries are missing, the error lists them together.

The same check applies when selecting a built-in backend, using a registered
name, or passing an adapter directly to a tensor or context. Direct objects
are not a way around the contract.

Presence is only the first check. Registration cannot prove that a function
calculates the right answer or supports every dtype. Each backend must state
its limits, and comparison tests must check its behavior. This example's
scalar/vector limits still apply even though every required name is present.

9. Follow the backward dispatcher
=================================

Forward and backward each look for an optional direct implementation. The
shared route always reaches required primitives. Backward formulas operate
on stored arrays, not temporary toydiff tensors.

Consider tanh. Let ``y`` be its saved output and ``g`` the arriving gradient:

.. math::

   \bar{x} = g(1-y^2).

Without a backend shortcut, the shared rule:

1. Multiplies ``y`` by itself.
2. Subtracts that result from one, using subtraction's shared formula if needed.
3. Multiplies by ``g``.
4. Returns the array contribution to the engine.

The engine then sums any dimensions repeated by broadcasting and adds the
contribution to the original input's gradient. Before any derivative runs,
it checks all saved write counters. Float16 calculations use float32 working
values where needed; contributions return to the receiving tensor's dtype.

Implementing a direct forward function does not require a direct backward
function. The two choices are independent. If a direct function raises an
error, that error is reported instead of silently retrying the shared route.

10. Add an optional backward shortcut
=====================================

A ``backward_kernels`` mapping is optional. Leave it out to use shared
formulas for every derivative. Add a function under an operation's name to
replace only that derivative.

For the list backend, a tanh shortcut can visit each output value once:

.. code-block:: python

   from examples.list_backend import ListBackend, _Buffer
   from toydiff.nn.functional import tanh
   import toydiff as tdf

   def tanh_backward(index, inputs, output, gradient, attributes):
       values = [
           g * (1 - y * y)
           for g, y in zip(gradient.values, output.values)
       ]
       return _Buffer(values, output.shape, output.kind)

   backend = ListBackend()
   backend.backward_kernels = {"tanh": tanh_backward}
   tdf.register_backend("python-list-fast", backend)

   with tdf.use_backend("python-list-fast"):
       x = tdf.Tensor([2.0, 3.0], dtype="float64", track_gradient=True)
       y = tanh(x)
       y.backward()
       print([round(v, 6) for v in x.gradient.tolist()])

Expected output:

.. code-block:: text

   [0.070651, 0.009866]

The function receives the requested input position, saved input arrays,
saved output, arriving gradient, and forward options. Tanh has only one
input, so ``index`` is zero. Its saved output is enough to find the derivative;
the saved input is available for other operations that need it.

Return one array contribution before the engine's final broadcast reduction.
Do not edit the input arrays, output, incoming gradient, or forward options.
Do not call another library's autograd. The engine keeps responsibility for
history, write checks, precision, intermediate gradients, and accumulation.

11. Understand the built-in shortcuts
=====================================

Both built-in backends provide direct implementations for all 32 logical
operations that have derivative rules. This does not mean every rule is one
compiled function. Some use a dedicated library kernel; others combine a few
array expressions without going through the shared dispatcher.

.. list-table:: What the built-in implementations do
   :header-rows: 1
   :widths: 25 75

   * - Operation family
     - Direct route
   * - Arithmetic and one-value functions
     - Use NumPy or PyTorch expressions. PyTorch supplies dedicated tanh and
       sigmoid backward kernels. Powers preserve the zero, negative, and NaN
       conventions checked against PyTorch.
   * - Sum and mean
     - Reshape the arriving gradient and repeat it using a view. Mean divides
       the smaller gradient before repeating it when the group is nonempty.
   * - Maximum, minimum, and standard deviation
     - Apply direct masks, sums, and arithmetic. Extreme-value ties share the
       gradient, and standard deviation retains its correction and zero rules.
   * - Matrix products
     - Exchange matrix axes using views, then call the library's matrix product.
       The engine still sums contributions from repeated batch dimensions.
   * - Shapes and indexing
     - Undo permutations and reshapes, select a joined input's gradient slice,
       or add indexed contributions. Repeated indices are counted each time.
   * - Probabilities and log probabilities
     - PyTorch uses a dedicated softmax backward kernel for one axis. Other
       cases use direct array expressions with the same axis conventions.

Why not always use a fused kernel? A fused log-softmax derivative changed
rounding near zero in the large float16 comparison. Keeping separate array
operations preserves that existing precision check. A shorter calculation
is useful only when its answer still meets the numerical contract.

Losses such as cross entropy remain composed from their existing operations.
Each constituent derivative now has a built-in direct route. There is no
separate fused cross-entropy node in the engine.

Backend authors do not need to implement any of these shortcuts. Leave
``backward_kernels`` absent or omit an entry to use the portable formula.
The test suite compares direct and shared routes with PyTorch, checks saved
arrays remain unchanged, and covers empty dimensions, mixed precision,
repeated inputs, and unusual axis selections.
