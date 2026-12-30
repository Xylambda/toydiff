Using toydiff
*************

Install and activate
--------------------

From the repository directory, prepare the development environment:

.. code-block:: bash

   uv sync --all-extras
   source .venv/bin/activate

This includes the tools for tests, documentation, and both backends.
For an application that only needs the NumPy backend, use ``pip install .``.

Values and shapes
-----------------

A ``Tensor`` holds numbers. Its shape describes how they are arranged.
A vector has one dimension; a matrix has two.

.. code-block:: python

   import toydiff as tdf

   x = tdf.Tensor([[1.0, 2.0], [3.0, 4.0]])
   print(x.shape)             # (2, 2)
   print((x + 1).tolist())    # [[2.0, 3.0], [4.0, 5.0]]
   print(x.mean(axis=0).tolist())  # [2.0, 3.0]

``axis=0`` combines the rows. ``axis=1`` combines the columns.
Leave out ``axis`` to combine all values. Use ``keepdims=True`` when you
want the combined dimension to remain, with length one.

Python values use float32 by default. Arrays keep their dtype, which is
the kind and precision of their numbers. Set ``dtype="float64"`` when you
need more precision.

``tdf.zeros_like(x)`` and the other ``*_like`` factories use the shape,
backend, and dtype of ``x``. Dividing two integer tensors gives float64.
Iterating over a tensor yields slices that keep their gradient history.

Operations accept the options in their signatures. For example, to sum
only positive values, choose them with ``where`` before reducing:

.. code-block:: python

   scores = tdf.Tensor([-2.0, 3.0], track_gradient=True)
   total = tdf.where(scores > 0, scores, 0).sum()
   total.backward()
   print(scores.gradient.tolist())  # [0.0, 1.0]

The negative score contributed zero, so changing it slightly leaves the
sum unchanged. For scaled addition, write ``x + 3 * scores`` so backward
also sees the factor of three.

Find a derivative
-----------------

A derivative tells us how a result changes when an input changes.
Enable tracking for the inputs you want to differentiate:

.. code-block:: python

   x = tdf.Tensor([2.0, 3.0], track_gradient=True)
   loss = (x * x).sum()
   loss.backward()
   print(x.gradient.tolist())  # [4.0, 6.0]

Here,

.. math::

   L=x_1^2+x_2^2,\qquad
   \frac{\partial L}{\partial x_i}=2x_i.

``backward()`` calculates these derivatives. Only floating-point tensors
can track gradients. Gradients add up across calls; ``x.zero_grad()`` clears
them. For a result with several values, ``backward()`` differentiates their
sum unless you supply a gradient of the same shape.

A tensor created directly is called a *leaf*. You can change its tracking
flag. For calculated tensors, the choice is fixed when the calculation runs.

Choose NumPy or PyTorch
-----------------------

A backend stores arrays and performs operations on them. Select one before
creating your tensors and model:

.. code-block:: python

   with tdf.use_backend("torch"):
       x = tdf.Tensor([2.0], track_gradient=True)
       (x * x).sum().backward()
       print(x.gradient.tolist())  # [4.0]

NumPy is the default. PyTorch needs the optional dependency, installed with
``pip install '.[torch]'``. toydiff calculates gradients on both backends.

The context affects new tensors. Existing tensors stay on their original
backend. Use ``x.to_backend("torch")`` to make a copy on another backend.
That copy has no gradient connection to the original calculation.

Train a line
------------

A model contains parameters that an optimizer can update. This example
fits the line :math:`y=2x+1`:

.. code-block:: python

   from toydiff.nn.blocks import Linear
   from toydiff.nn.functional import mse_loss
   from toydiff.nn.optim import SGD

   with tdf.use_backend("numpy"):
       inputs = tdf.Tensor([[-1.0], [0.0], [1.0], [2.0]])
       targets = 2 * inputs + 1
       model = Linear(1, 1, bias=True)
       optimizer = SGD(model, lr=0.1, beta=0)

       for _ in range(200):
           optimizer.zero_grad()
           loss = mse_loss(model(inputs), targets)
           loss.backward()
           optimizer.step()

       print(model.weights.tolist())  # close to [[2.0]]
       print(model.bias.tolist())     # close to [1.0]

Each step clears old gradients, measures the error, finds its derivatives,
and changes the parameters. ``lr`` controls the size of the change.
The runnable version is ``examples/backend_example.py``.

Read and edit values
--------------------

``tolist()`` returns ordinary Python values. ``numpy()`` and ``value`` return
separate NumPy arrays. Editing those arrays leaves the tensor unchanged.

Use ``assign(values)`` to update a tensor on either backend. The shape must
match. Integer storage rejects floating-point assignments to avoid truncation.
``detach()`` makes a separate copy with no gradient history. ``copy()`` makes
a separate copy that still passes gradients to the original.

Do not change values needed by a pending backward call. toydiff records write counters
to detect such edits and raises an error before adding any gradients.
