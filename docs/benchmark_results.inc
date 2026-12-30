Reference machine
-----------------

Recorded on Darwin arm64, Python 3.12.13,
NumPy 2.6.0, and PyTorch 2.16.0. Measurements use
the updated mutation checks and backward rules, with the settings above.
They are reference observations, not speed guarantees.

.. csv-table:: NumPy storage, n = 512
   :header: "Function", "Mode", "toydiff (ms)", "PyTorch (ms)", "Ratio"

   add,forward,0.0344,0.0311,1.11x
   add,training,0.1167,0.0992,1.18x
   multiply,forward,0.0418,0.0375,1.12x
   multiply,training,0.2075,0.1240,1.67x
   matmul,forward,0.2312,0.2275,1.02x
   matmul,training,1.2872,0.7910,1.63x
   sum,forward,0.0484,0.0155,3.12x
   sum,training,0.1024,0.0391,2.62x
   mean,forward,0.0503,0.0165,3.05x
   mean,training,0.1310,0.0419,3.12x
   exp,forward,0.4630,0.2483,1.86x
   exp,training,0.5544,0.2964,1.87x
   tanh,forward,0.3042,0.8095,0.38x
   tanh,training,0.7312,0.8464,0.86x
   sigmoid,forward,0.6466,0.2777,2.33x
   sigmoid,training,0.8394,0.3288,2.55x
   softmax,forward,0.6179,0.3792,1.63x
   softmax,training,0.8501,0.4805,1.77x
   cross_entropy,forward,0.7335,0.3758,1.95x
   cross_entropy,training,1.6415,0.7629,2.15x

.. csv-table:: PyTorch storage, n = 512
   :header: "Function", "Mode", "toydiff (ms)", "PyTorch (ms)", "Ratio"

   add,forward,0.0474,0.0386,1.23x
   add,training,0.1388,0.1001,1.39x
   multiply,forward,0.0468,0.0372,1.26x
   multiply,training,0.2300,0.1256,1.83x
   matmul,forward,0.2342,0.2517,0.93x
   matmul,training,0.9916,0.7954,1.25x
   sum,forward,0.0231,0.0154,1.50x
   sum,training,0.0929,0.0415,2.24x
   mean,forward,0.0281,0.0166,1.69x
   mean,training,0.1407,0.0432,3.26x
   exp,forward,0.2535,0.2483,1.02x
   exp,training,0.3622,0.2960,1.22x
   tanh,forward,0.8047,0.8003,1.01x
   tanh,training,2.7481,0.8477,3.24x
   sigmoid,forward,0.5525,0.2643,2.09x
   sigmoid,training,0.8174,0.3275,2.50x
   softmax,forward,0.3421,0.3653,0.94x
   softmax,training,0.5604,0.4780,1.17x
   cross_entropy,forward,0.4343,0.3713,1.17x
   cross_entropy,training,1.1473,0.7543,1.52x
