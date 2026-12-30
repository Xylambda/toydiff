Classification: choose a group
******************************

Classification chooses a label rather than predicting a number. We will use
six points on a plane. Three belong to group 0, on the left; the other three
belong to group 1, on the right. Our model will learn to tell them apart.

This is a small example to make the training process visible. Evaluating a
real classifier also needs separate data that was not used for training.

1. Put each point in a row
--------------------------

Run the steps in one Python session.

.. code-block:: python

   import toydiff as tdf
   from toydiff.nn.blocks import Linear
   from toydiff.nn.functional import cross_entropy_loss, softmax
   from toydiff.nn.optim import SGD

   inputs = tdf.Tensor([
       [-2.0, -1.0], [-1.0, -2.0], [-2.0, -2.0],
       [ 1.0,  2.0], [ 2.0,  1.0], [ 2.0,  2.0],
   ])

The input shape is (6, 2): six examples, with two coordinates each.

2. Describe the correct groups
------------------------------

toydiff's cross entropy currently expects a probability for each class.
For a known group, put 1 in its position and 0 in the other position:

.. code-block:: python

   left = tdf.Tensor([1.0, 0.0])
   right = tdf.Tensor([0.0, 1.0])
   targets = tdf.stack((left, left, left, right, right, right))
   print(targets.shape)  # (6, 2)

``stack`` places these six vectors in separate rows. This format is often
called a one-hot target: exactly one class has probability one.
Integer class labels are not yet accepted by this loss.

3. Produce two scores for each point
------------------------------------

.. code-block:: python

   model = Linear(2, 2, bias=True)
   assert model.bias is not None
   model.weights.assign([[0.0, 0.0], [0.0, 0.0]])
   model.bias.assign([0.0, 0.0])

There are two inputs and two outputs. Each output is a score for one group.
Scores do not have to be probabilities. We start them equally, at zero,
so the model initially has no preference between the groups.

4. Measure how wrong those scores are
-------------------------------------

.. code-block:: python

   loss = cross_entropy_loss(model(inputs), targets)
   print(round(loss.tolist(), 4))  # 0.6931

Cross entropy first interprets the scores as probabilities. For each point,
it penalizes the model when it gives little probability to the correct group:

.. math::

   p_k=\frac{e^{s_k}}{\sum_j e^{s_j}},\qquad
   L=-\frac{1}{6}\sum_i\log p_{i,c_i}.

Here s is a score, p is a probability, and c is the correct group. Equal
scores give each of our two groups probability 0.5. That explains the
starting loss: :math:`-\log(0.5)\approx0.6931`.

Pass the scores directly to cross_entropy_loss. It already performs the
needed calculation; applying softmax first would change the problem.

5. Let the model learn
----------------------

.. code-block:: python

   optimizer = SGD(model, lr=0.1, beta=0)
   for _ in range(100):
       optimizer.zero_grad()
       loss = cross_entropy_loss(model(inputs), targets)
       loss.backward()
       optimizer.step()

Backward finds how the loss responds to each weight and bias. SGD changes
those parameters a little, then the next iteration measures a fresh loss.

6. Read the model's choices
---------------------------

For a prediction, turn the final scores into probabilities. ``axis=1`` keeps
each point's two class scores together when applying softmax.

.. code-block:: python

   with tdf.no_grad():
       scores = model(inputs)
       probabilities = softmax(scores, axis=1)

   predictions = [0 if row[0] >= row[1] else 1
                  for row in probabilities.tolist()]
   print(predictions)  # [0, 0, 0, 1, 1, 1]

We choose the group with the larger probability. All six choices now match
our targets. This shows that the model learned these examples; it does not
by itself tell us how well it will classify new data.

Run the complete example
------------------------

:download:`Download the classification script <../examples/classification.py>`.
Choose either backend:

.. code-block:: bash

   python examples/classification.py --backend numpy
   python examples/classification.py --backend torch
