Finding a gradient, one step at a time
**************************************

Suppose we square two numbers and add the results. We know how to calculate
that answer. Now we want to know how much the answer would change if we
changed either number a little.

That is what a gradient tells us. Let's find one, then see why changing an
input halfway through the work can cause trouble.

1. Start with two numbers
-------------------------

Run the snippets on this page in order, in the same Python session.

.. code-block:: python

   import toydiff as tdf
   from toydiff.exceptions import InplaceModificationError

   x = tdf.Tensor([2.0, 3.0], track_gradient=True)

``track_gradient=True`` asks toydiff to remember calculations involving x.
It does not calculate a derivative yet. Turning tracking on later does not
change calculations that already ran.

2. Calculate a result
---------------------

.. code-block:: python

   squares = x * x
   loss = squares.sum()
   print(loss.tolist())  # 13.0

The squares are 4 and 9, so their sum is 13. Here ``loss`` is just a name
for the result we will differentiate. In a training example, it would measure
how far the model's answers are from the targets.

3. Ask how the result changes
-----------------------------

.. code-block:: python

   loss.backward()
   print(x.gradient.tolist())  # [4.0, 6.0]

Why 4 and 6? The derivative of a square is twice its input:

.. math::

   L=x_1^2+x_2^2,\qquad
   \frac{\partial L}{\partial x_1}=2x_1=4,\qquad
   \frac{\partial L}{\partial x_2}=2x_2=6.

For a very small change to the first number, the loss changes by about four
times as much. For the second number, it changes by about six times as much.

toydiff gets these answers by working back through the calculation. The sum
passes a gradient of one to each square. Each square then multiplies that
one by twice its input. ``x.gradient`` stores the answers.

4. Clear a gradient before starting fresh
-----------------------------------------

Gradients add up. If we call backward a second time on the same calculation,
we get another contribution of 4 and 6:

.. code-block:: python

   loss.backward()
   print(x.gradient.tolist())  # [8.0, 12.0]
   x.zero_grad()
   print(x.gradient is None)   # True

Adding contributions is useful when several calculations use the same
parameter. For a fresh training step, clear the old gradient first.

5. Change an exported copy
--------------------------

Sometimes you want to inspect values using NumPy. toydiff gives you a copy:

.. code-block:: python

   exported = x.numpy()
   exported[0] = 100.0
   print(x.tolist())  # [2.0, 3.0]

Only ``exported`` changed. The ``value`` getter also returns a copy.
To change the tensor itself, use ``assign`` or indexed assignment.

6. Change the tensor itself
---------------------------

This time, make a calculation and then change the numbers it used:

.. code-block:: python

   old_loss = (x * x).sum()
   x.assign([4.0, 5.0])

The old result describes 2 and 3. Our tensor now contains 4 and 5. toydiff
refuses to combine that old calculation with the changed tensor:

.. code-block:: python

   try:
       old_loss.backward()
   except InplaceModificationError:
       print("The inputs changed. Calculate the loss again.")

   print(x.gradient is None)  # True

Nothing was added to the gradients. Make a new calculation to continue:

.. code-block:: python

   new_loss = (x * x).sum()
   new_loss.backward()
   print(new_loss.tolist())    # 41.0
   print(x.gradient.tolist())  # [8.0, 10.0]

This is also the order to use during training: calculate the loss, find its
gradients, and then update the parameters. The next step calculates a new
loss from the updated parameters. The :doc:`regression` guide walks through
that process.

How does toydiff notice an edit?
--------------------------------

Each tensor has a small integer counter. It starts at zero and increases
when you use ``assign``, indexed assignment, or the ``value`` setter.
A calculation remembers the counters of the tensors it used.

Before backward changes any gradient, it checks those remembered numbers.
If a counter changed, backward stops. It compares integers rather than
reading every element of every saved array. A write still counts if you
assign the same numerical value again.

The saved arrays are references, not extra copies of all their values.
Public exports are separate copies so callers cannot change those saved
arrays unnoticed. Private storage and direct backend calls are outside this
supported editing interface.

When you only want a prediction
-------------------------------

A prediction does not always need derivatives. Use ``no_grad`` to avoid
remembering that calculation:

.. code-block:: python

   with tdf.no_grad():
       prediction = x * x
   print(prediction.tolist())          # [16.0, 25.0]
   print(prediction.track_gradient)    # False
   print(x.track_gradient)             # True

The setting is temporary. It leaves x unchanged and returns to the previous
setting when the block ends, even if an error occurs inside it. Explicitly
creating a new tensor with ``track_gradient=True`` still respects that request.

Checking a derivative another way
---------------------------------

We can also estimate a derivative by moving an input slightly in each
direction and comparing the answers. ``gradcheck`` compares those estimates
with backward's results:

.. code-block:: python

   precise_x = tdf.Tensor([2.0, 3.0], dtype="float64")
   print(tdf.gradcheck(lambda z: z * z, precise_x))  # True

Use float64 and a small, deterministic calculation. The checker works on
copies, leaving your values and gradients alone. It checks every output
separately. Avoid corners such as ReLU at zero, where a single derivative
does not exist.

toydiff currently calculates first derivatives. Backward itself does not
record a history for calculating derivatives of those gradients.

The same gradient rules apply with NumPy and PyTorch storage. Choose the
backend before creating your tensors, as shown in the :doc:`usage` guide.
