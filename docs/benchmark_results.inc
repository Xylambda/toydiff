Reference machine
-----------------

Recorded on Darwin arm64, Python 3.12.13,
NumPy 2.6.0, and PyTorch 2.16.0. Measurements use
the working tree with specialized backward routes for all 32 logical derivatives.
Settings match the commands above. These are observations, not speed guarantees.

.. csv-table:: NumPy storage, n = 512
   :header: "Function", "Mode", "toydiff (ms)", "PyTorch (ms)", "Ratio"

   add,forward,0.0424,0.0286,1.48x
   add,training,0.1146,0.0991,1.16x
   multiply,forward,0.0338,0.0375,0.90x
   multiply,training,0.1983,0.1069,1.85x
   matmul,forward,0.2322,0.2277,1.02x
   matmul,training,0.8803,0.7909,1.11x
   sum,forward,0.0482,0.0151,3.19x
   sum,training,0.0720,0.0398,1.81x
   mean,forward,0.0469,0.0153,3.07x
   mean,training,0.0765,0.0426,1.80x
   exp,forward,0.5276,0.2733,1.93x
   exp,training,0.5564,0.2974,1.87x
   tanh,forward,0.3050,0.8008,0.38x
   tanh,training,0.4180,0.8472,0.49x
   sigmoid,forward,0.6220,0.2687,2.32x
   sigmoid,training,0.7797,0.3277,2.38x
   softmax,forward,0.6210,0.3592,1.73x
   softmax,training,0.8316,0.4615,1.80x
   cross_entropy,forward,0.7376,0.3761,1.96x
   cross_entropy,training,1.5451,0.7574,2.04x

.. csv-table:: PyTorch storage, n = 512
   :header: "Function", "Mode", "toydiff (ms)", "PyTorch (ms)", "Ratio"

   add,forward,0.0443,0.0289,1.54x
   add,training,0.1298,0.0784,1.66x
   multiply,forward,0.0397,0.0336,1.18x
   multiply,training,0.2161,0.0980,2.20x
   matmul,forward,0.2336,0.2271,1.03x
   matmul,training,0.8204,0.7122,1.15x
   sum,forward,0.0230,0.0143,1.60x
   sum,training,0.0543,0.0428,1.27x
   mean,forward,0.0227,0.0152,1.49x
   mean,training,0.0572,0.0426,1.34x
   exp,forward,0.2433,0.2318,1.05x
   exp,training,0.3387,0.2821,1.20x
   tanh,forward,0.8071,0.8031,1.01x
   tanh,training,0.9118,0.8470,1.08x
   sigmoid,forward,0.2641,0.2591,1.02x
   sigmoid,training,0.3622,0.3051,1.19x
   softmax,forward,0.3619,0.3594,1.01x
   softmax,training,0.5181,0.4938,1.05x
   cross_entropy,forward,0.4895,0.3837,1.28x
   cross_entropy,training,0.9874,0.7666,1.29x
