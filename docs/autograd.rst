How gradients and edits work
****************************

Forward remembers the calculation
---------------------------------

For ``y = x * x``, Toydiff keeps references to the input arrays and the
multiplication rule. Backward uses the chain rule:

.. math::

   y=x^2,\qquad \frac{dy}{dx}=2x.

When several paths reach one input, their gradients are added. Leaf gradients
also add up across backward calls; clear them before a fresh training step.

Follow a complete calculation
-----------------------------

Run this example from the repository's activated environment. It works with
both backends; change "numpy" to "torch" to try the other one.

.. code-block:: python

   import toydiff as tdf
   from toydiff.exceptions import InplaceModificationError

   with tdf.use_backend("numpy"):
       x = tdf.Tensor([2.0, 3.0], track_gradient=True)
       squares = x * x
       loss = squares.sum()
       print(loss.tolist())                # 13.0

       loss.backward()
       print(x.gradient.tolist())          # [4.0, 6.0]

       loss.backward()
       print(x.gradient.tolist())          # [8.0, 12.0]
       x.zero_grad()

       exported = x.numpy()
       exported[0] = 100.0
       print(x.tolist())                   # [2.0, 3.0]

       old_loss = (x * x).sum()
       x.assign([4.0, 5.0])
       try:
           old_loss.backward()
       except InplaceModificationError:
           print("Values changed; calculate a new loss.")
       print(x.gradient is None)           # True

       new_loss = (x * x).sum()
       new_loss.backward()
       print(new_loss.tolist())            # 41.0
       print(x.gradient.tolist())          # [8.0, 10.0]

For the first loss, each square contributes a derivative of :math:`2x`.
The sum sends a weight of one to each square. Calling backward again adds
the same contribution. Clearing the gradient gives us a fresh start.

Editing the exported NumPy copy changes nothing inside x. By contrast,
assign changes x and its write counter. The old loss then fails before any
gradient is filled. A new forward calculation uses the new values safely.

A small training loop
---------------------

An optimizer follows the same order: calculate, differentiate, then update.
Here we learn the single weight in :math:`y=wx` for the target :math:`y=2x`.

.. code-block:: python

   with tdf.use_backend("numpy"):
       weight = tdf.Tensor([0.0], track_gradient=True)
       inputs = tdf.Tensor([1.0, 2.0, 3.0])
       targets = 2 * inputs

       for _ in range(50):
           weight.zero_grad()
           loss = ((weight * inputs - targets) ** 2).mean()
           loss.backward()
           weight.assign(weight.detach() - 0.1 * weight.gradient)

       print(round(weight.tolist()[0], 4))  # 2.0

Each iteration builds a new loss after the weight update. The old loss
must not be reused, since its recorded weight counter is out of date.
``detach()`` makes the update independent of the earlier calculation.

Count writes instead of comparing arrays
----------------------------------------

Every tensor starts with a write counter of zero. Assigning values, indexed
assignment, or replacing ``value`` increases it. Each operation remembers
its inputs' counters. Before backward changes any gradients, it checks that
all remembered counters still match. If one differs, the calculation is stale
and backward raises an error.

This compares small integers rather than reading every array element. It
also lets saved calculations retain array references instead of full copies.
A write counts even when it restores the same numerical value.

Keep edits visible
------------------

``numpy()`` and the ``value`` getter return independent copies. Editing an
export cannot secretly change a tensor. To change it, use ``assign(values)``,
indexed assignment, or the ``value`` setter. Private storage and direct backend
calls are implementation details; modifying them bypasses these safeguards.

For training, call backward first, then update the weights. The next forward
calculation records their new counters. Do not reuse an old calculation after
changing its inputs.

Limits
------

Toydiff calculates first derivatives. It does not record backward itself for
higher derivatives. NumPy and PyTorch storage use the same gradient rules.
Only inputs marked for tracking during forward receive contributions.
