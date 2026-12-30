Regression: learn a straight line
*********************************

Regression predicts a number. Here we will predict y from x. We chose the
training data ourselves, so we know that the answer is :math:`y=2x+1`.
The model does not know that rule. Its job is to learn it from four examples.

1. Prepare the examples
-----------------------

Run these steps in order in one Python session.

.. code-block:: python

   import toydiff as tdf
   from toydiff.nn.blocks import Linear
   from toydiff.nn.functional import mse_loss
   from toydiff.nn.optim import SGD

   inputs = tdf.Tensor([[-1.0], [0.0], [1.0], [2.0]])
   targets = 2 * inputs + 1
   print(targets.tolist())  # [[-1.0], [1.0], [3.0], [5.0]]

Each row is one example. There is one input number and one target number
per row. We do not need input gradients: we are going to change the model's
parameters, not the training data.

2. Give the model two numbers to learn
--------------------------------------

A Linear layer with one input and one output calculates

.. math::

   \hat y=wx+b.

The hat on :math:`\hat y` marks a prediction. The unknown numbers are the
weight w and the bias b. For a repeatable starting point, set both to zero:

.. code-block:: python

   model = Linear(1, 1, bias=True)
   assert model.bias is not None
   model.weights.assign([[0.0]])
   model.bias.assign([0.0])
   print(model(inputs).tolist())  # [[0.0], [0.0], [0.0], [0.0]]

Those predictions are wrong, but they give us a starting point.

3. Measure the error
--------------------

Mean squared error squares each prediction error and averages the results:

.. math::

   L=\frac{1}{4}\sum_{i=1}^{4}(\hat y_i-y_i)^2.

.. code-block:: python

   loss = mse_loss(model(inputs), targets)
   print(loss.tolist())  # 9.0

A loss of zero would mean that all four predictions match their targets.
Now ask backward which way to change the two parameters:

.. code-block:: python

   loss.backward()
   print(model.weights.gradient.tolist())  # [[-7.0]]
   print(model.bias.gradient.tolist())     # [-4.0]

Both gradients are negative. Moving the parameters a little in the opposite
direction, toward positive values, will reduce this loss near our starting
point.

4. Take a small step
--------------------

SGD subtracts a fraction of each gradient from its parameter. ``lr`` is that
fraction, also called the learning rate. With lr=0.1, the first update takes
w from 0 to 0.7 and b from 0 to 0.4.

.. code-block:: python

   optimizer = SGD(model, lr=0.1, beta=0)
   optimizer.step()

We set beta to zero to leave momentum out of this first example.

5. Repeat with fresh predictions
--------------------------------

After an update, calculate a new loss. The previous loss used the previous
weights and must not be sent through backward again.

.. code-block:: python

   for _ in range(199):
       optimizer.zero_grad()
       loss = mse_loss(model(inputs), targets)
       loss.backward()
       optimizer.step()

   print(round(model.weights.tolist()[0][0], 4))  # 2.0
   print(round(model.bias.tolist()[0], 4))        # 1.0

We have now taken 200 steps, including the first one above. The learned line
is close to the rule that produced our data.

6. Use the learned line
-----------------------

.. code-block:: python

   with tdf.no_grad():
       prediction = model(tdf.Tensor([[3.0]]))
   print(round(prediction.tolist()[0][0], 4))  # 7.0

We did not need a gradient for that prediction, so no_grad avoided saving a
new calculation history.

Run the complete example
------------------------

:download:`Download the regression script <../examples/backend_example.py>`.
It follows the same 200-step training process.

.. code-block:: bash

   python examples/backend_example.py --backend numpy
   python examples/backend_example.py --backend torch
