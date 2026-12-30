How toydiff works
*****************

toydiff separates two jobs: doing numerical work and remembering how to
find derivatives. A backend does the numerical work. toydiff remembers the
calculation and applies the derivative rules.

One operation
-------------

For ``y = x * x``, the engine:

1. Checks the input shapes and chooses a shared dtype.
2. Asks the backend to multiply the arrays.
3. Records the operation and its inputs if tracking is enabled.

``core.py`` defines tensors and runs backward. ``ops.py`` defines operations
and their derivatives. ``execution.py`` chooses a backend function or a
calculation made from simpler operations. ``backends/`` stores the
library-specific array code.

For a single Tensor input, the operation uses its backend and array directly
when the dtype already matches. Other inputs use the general conversion path.
Axis, option, and tracking checks remain shared between the two routes.

Backend results are wrapped directly too. Each backend must return its array
storage type, including for scalars. The NumPy adapter turns immutable scalar
results into writable zero-dimensional arrays. Public tensor construction
continues to copy input values.

The engine passes arrays to the backend without inspecting their elements.
This lets another array library replace NumPy without rewriting the
calculation history or derivative rules.

Backward, one step at a time
----------------------------

Consider :math:`y=x^2` and :math:`L=3y`. A small change in :math:`x` first
changes :math:`y`, which then changes :math:`L`. The chain rule connects them:

.. math::

   \frac{dL}{dx}=\frac{dL}{dy}\frac{dy}{dx}=3\cdot2x.

Backward starts at the result and walks toward the inputs. Each operation
multiplies the arriving gradient by its own derivative. If two paths reach
the same tensor, their contributions are added. toydiff does this without
building a matrix of every possible derivative.

Each tracked result stores one record, ``_Node``. It contains the input
tensors, write counters, and the operation name. The record
does not hold its output tensor; the output already holds the record.
This avoids a reference cycle.

Write counters are checked before backward changes any gradients.
Half-precision calculations use float32 intermediate values when needed,
then store results and gradients in the requested dtype.

Build from smaller operations
-----------------------------

A backend can provide a direct implementation or let toydiff combine
simpler operations. A mean, for example, is a sum divided by a count:

.. math::

   \operatorname{mean}(x)=\frac{\sum_i x_i}{N}.

Both routes use the same gradient rule. If a backend function exists but
fails, its error is shown. toydiff only chooses the simpler route when the
function is missing.

Repeating values and summing gradients
--------------------------------------

Arrays of different shapes can sometimes work together. Adding a vector
to each row of a matrix repeats the vector across rows. This is called
*broadcasting*.

Backward adds the contributions from all those rows back into one vector.
It must sum them, since every repeated use depended on the same input.
The helpers ``_broadcast_shape`` and ``sum_to_shape`` handle these two sides.

Add a backend
-------------

Implement :class:`toydiff.backends.Backend`, then register an instance with
``tdf.register_backend(name, instance)``. Inheriting from the class is optional;
it describes the methods an implementation must provide.

The backend creates and copies arrays, reports shape and dtype, updates
values, and looks up operation functions by name. ``lookup()`` returns a
function or None. Its functions do not record gradients; toydiff handles that.
Follow :doc:`backend_tutorial` for a working Python-list implementation.
The included NumPy and PyTorch backends show the full interface in use.

Registration requires callable storage methods and every name in
``REQUIRED_PRIMITIVES``. An adapter missing even one primitive is rejected
before storing tensor values. Registered names, built-in adapters, and direct
backend objects all pass through this check.

``backward.py`` calculates derivative contributions on backend arrays. It
looks for a function in the optional ``backward_kernels`` mapping, then uses a
shared formula when no shortcut exists. This avoids creating temporary
toydiff tensors inside derivative formulas. Forward and backward shortcuts
can be provided independently; neither invokes a backend library's autograd.
Both built-in adapters supply direct routes for all 32 logical derivatives.
Matrix and reduction derivatives use views where possible; returned views
are copied when the engine first stores a tensor's gradient. Shared formulas
remain available for other adapters and for comparison checks.

The engine checks write counters before backward begins. It also undoes
broadcasting, accumulates contributions, and preserves gradients on
intermediate tensors. Array-level formulas change the numerical route without
changing the public training API.

Current limits
--------------

Both included backends run on the CPU. toydiff calculates first derivatives,
not derivatives of gradients. Some dtype and indexing support depends on the
array library; PyTorch, for example, rejects negative-step slices.

Random seeds are local to each backend. The same seed need not produce the
same values across libraries. Most ordinary operations agree, but undefined
cases can differ: ``sign(NaN)`` is one example.

NumPy and SciPy remain the default package dependencies. The installed
PyTorch version also imports NumPy. The engine's code can still work with
another backend without importing those libraries.
