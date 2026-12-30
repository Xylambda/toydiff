Compare speed with PyTorch
**************************

A timing tells us how long one calculation took on one machine. It does not
explain every workload. This guide compares ten functions, first without
gradients and then with a complete forward and backward calculation.

1. Prepare the tools
====================

From the repository root:

.. code-block:: bash

   uv sync --all-extras --inexact
   source .venv/bin/activate

For an installed package, the optional tools are available with
``pip install '.[profile]'``. Matplotlib is optional; ordinary library
use does not need it.

2. Start with a small run
=========================

.. code-block:: bash

   python examples/speed_test.py --sizes 16 64 --operations add mean

Each input is an ``n`` by ``n`` CPU array of float32 numbers. Both libraries
receive the same values. The script checks answers before it times them.
For training, it checks gradients too.

There are two measurements:

* **Forward:** calculate the result without recording gradients.
* **Training:** clear input gradients, calculate a new result with tracking,
  then run backward. This is not a measurement of backward alone.

Backward receives weights ranging from 0.3 to 1.3 across the output. Using
different weights checks more than summing every output with equal weight.
Scalar outputs receive the first weight, 0.3. Both libraries receive exactly
the same weights.

3. Understand the calculations
==============================

.. list-table:: Functions in ``--operations all``
   :header-rows: 1
   :widths: 20 80

   * - Name
     - Calculation
   * - ``add``
     - Add two arrays, value by value.
   * - ``multiply``
     - Multiply two arrays, value by value.
   * - ``matmul``
     - Multiply two square matrices.
   * - ``sum``
     - Add every input value to produce one number.
   * - ``mean``
     - Average every input value to produce one number.
   * - ``exp``
     - Calculate the exponential of each value.
   * - ``tanh``
     - Apply hyperbolic tangent to each value.
   * - ``sigmoid``
     - Turn each value into a number between zero and one.
   * - ``softmax``
     - Turn each row of scores into probabilities that sum to one.
   * - ``cross_entropy``
     - Compare each row of scores with target probabilities and average the
       losses. There are ``n`` examples and ``n`` possible classes. Targets
       are positive random values divided by their row sum.

The cross-entropy benchmark tracks both scores and probability targets.
That tests both derivative paths; a training task with fixed labels may do
less work. The default command still selects only ``add`` and ``matmul``.

4. Repeat the full comparison
=============================

These commands produced the reference files below:

.. code-block:: bash

   python examples/speed_test.py --operations all --sizes 16 64 256 512 \
       --min-run-time 0.2 --backend numpy \
       --csv assets/benchmark-numpy.csv --plot assets/benchmark-numpy.png
   python examples/speed_test.py --operations all --sizes 16 64 256 512 \
       --min-run-time 0.2 --backend torch \
       --csv assets/benchmark-torch.csv --plot assets/benchmark-torch.png

In the first run, toydiff uses NumPy storage. In the second, it uses PyTorch
storage. The reference calculation is direct PyTorch in both runs. toydiff
still calculates its own derivatives when its storage is PyTorch.

Input creation and correctness checks happen outside the timed section.
Allocating results, checking write counters, and garbage collection remain
inside. The timer warms up and repeats each calculation. The reported time
is the median; the CSV also records the interquartile range, the spread of
the middle half of measurements.

One thread is requested for each numerical library. Thread limits are
requests to their runtimes, not a guarantee about every system service.
The random seed is zero. A 0.2-second minimum applies to each library and
case, rather than to the whole command.

5. Read the results
===================

The ratio is toydiff time divided by direct PyTorch time. A ratio of 2 means
toydiff took twice as long. A ratio below 1 means it was faster in this run.
The plots use logarithmic time axes, so equal vertical distances represent
equal factors rather than equal numbers of milliseconds. Lower is faster.

NumPy storage
-------------

.. image:: ../assets/benchmark-numpy.png
   :alt: Ten operations over four sizes, using NumPy storage and direct PyTorch.

:download:`Download all NumPy-storage measurements <../assets/benchmark-numpy.csv>`.

PyTorch storage
---------------

.. image:: ../assets/benchmark-torch.png
   :alt: Ten operations over four sizes, using PyTorch storage and direct PyTorch.

:download:`Download all PyTorch-storage measurements <../assets/benchmark-torch.csv>`.

The following tables show the largest input. The plots and downloadable files
also cover the smaller sizes. All times are milliseconds.

.. include:: benchmark_results.inc

With NumPy storage at n=512, training ratios ranged from
0.48 for tanh to 2.44 for sigmoid.
With PyTorch storage at n=512, training ratios ranged from
1.06 for tanh to 2.08 for multiply.
These ratios describe this run on this machine, rather than a fixed cost for
the library. Smaller inputs still spend much of their time on Python work.

The forward path now reuses arrays whose dtype matches and wraps prepared
backend results directly. A single Tensor input also avoids general operand
conversion. The NumPy adapter prepares scalar results as writable arrays;
public tensor construction still copies its inputs.

The current run uses specialized backward implementations for all logical
operations on both built-in backends. These call array functions directly;
PyTorch also supplies dedicated tanh, sigmoid, and single-axis softmax backward
kernels. Shared formulas remain available for other backends. Cross entropy
still combines existing operations rather than using a separate fused node.

6. Find where time goes
=======================

A ratio alone cannot identify the cause. First, compare storage choices.
If toydiff is slower with PyTorch storage too, replacing NumPy cannot remove
all of that difference: both versions still pay for toydiff's Python calls,
shape checks, saved history, and gradient bookkeeping.

For small arrays, those fixed costs can dominate a short calculation. Larger
arrays spend more time on arithmetic. Matrix multiplication also depends on
the system's numerical libraries, so its result need not follow addition.

To inspect one case, use the profiler:

.. code-block:: bash

   python profiling/ops.py --backend numpy --operation softmax --size 512
   python profiling/ops.py --backend torch --operation cross_entropy --size 512

Start with functions that take the most cumulative time. Cumulative time
includes calls made inside a function; do not add nested rows together.
Profiling itself adds overhead, so use the benchmark for speed comparisons
and the profiler to decide where to look next. Rerun the same benchmark after
a change before deciding whether it helped.
