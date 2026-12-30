Reference machine
-----------------

Recorded on Darwin arm64, Python 3.12.13,
NumPy 2.6.0, and PyTorch 2.16.0. Measurements use
the working tree for this documentation update, with the settings above.
They are reference observations, not speed guarantees.

.. csv-table:: NumPy storage, n = 512
   :header: "Function", "Mode", "toydiff (ms)", "PyTorch (ms)", "Ratio"

   add,forward,0.0351,0.0373,0.94x
   add,training,0.1244,0.1000,1.24x
   multiply,forward,0.0342,0.0381,0.90x
   multiply,training,0.2095,0.1261,1.66x
   matmul,forward,0.2564,0.2527,1.01x
   matmul,training,1.4363,0.7925,1.81x
   sum,forward,0.0534,0.0172,3.11x
   sum,training,0.1180,0.0449,2.63x
   mean,forward,0.0550,0.0171,3.23x
   mean,training,0.1488,0.0452,3.30x
   exp,forward,0.5084,0.2593,1.96x
   exp,training,0.5877,0.3070,1.91x
   tanh,forward,0.3149,0.8642,0.36x
   tanh,training,0.8202,0.9149,0.90x
   sigmoid,forward,0.6870,0.2909,2.36x
   sigmoid,training,0.8993,0.3471,2.59x
   softmax,forward,0.6657,0.5070,1.31x
   softmax,training,1.0371,0.5278,1.96x
   cross_entropy,forward,0.8020,0.3983,2.01x
   cross_entropy,training,1.8639,0.8540,2.18x

.. csv-table:: PyTorch storage, n = 512
   :header: "Function", "Mode", "toydiff (ms)", "PyTorch (ms)", "Ratio"

   add,forward,0.0460,0.0373,1.23x
   add,training,0.1480,0.0959,1.54x
   multiply,forward,0.0473,0.0394,1.20x
   multiply,training,0.2459,0.1161,2.12x
   matmul,forward,0.2344,0.2524,0.93x
   matmul,training,1.0181,0.7902,1.29x
   sum,forward,0.0252,0.0156,1.61x
   sum,training,0.0980,0.0417,2.35x
   mean,forward,0.0265,0.0166,1.60x
   mean,training,0.1379,0.0441,3.13x
   exp,forward,0.2746,0.2735,1.00x
   exp,training,0.4021,0.3155,1.27x
   tanh,forward,0.8701,0.8644,1.01x
   tanh,training,2.9574,0.9173,3.22x
   sigmoid,forward,0.6003,0.2948,2.04x
   sigmoid,training,0.8715,0.3481,2.50x
   softmax,forward,0.3613,0.3936,0.92x
   softmax,training,0.5987,0.4989,1.20x
   cross_entropy,forward,0.4615,0.4000,1.15x
   cross_entropy,training,1.2784,0.8094,1.58x
