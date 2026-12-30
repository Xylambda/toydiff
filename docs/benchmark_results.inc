Reference machine
-----------------

Recorded on Darwin arm64, Python 3.12.13,
NumPy 2.6.0, and PyTorch 2.16.0. Measurements use
the working tree with direct single-Tensor inputs, trusted result wrapping,
and specialized backward routes. Settings match the commands above.
These are observations, not speed guarantees.

.. csv-table:: NumPy storage, n = 512
   :header: "Function", "Mode", "toydiff (ms)", "PyTorch (ms)", "Ratio"

   add,forward,0.0372,0.0362,1.03x
   add,training,0.1049,0.0855,1.23x
   multiply,forward,0.0358,0.0297,1.21x
   multiply,training,0.1774,0.1257,1.41x
   matmul,forward,0.2322,0.2277,1.02x
   matmul,training,0.8148,0.7730,1.05x
   sum,forward,0.0471,0.0146,3.22x
   sum,training,0.0701,0.0398,1.76x
   mean,forward,0.0457,0.0152,3.01x
   mean,training,0.0739,0.0415,1.78x
   exp,forward,0.4534,0.2310,1.96x
   exp,training,0.5363,0.2806,1.91x
   tanh,forward,0.2931,0.8016,0.37x
   tanh,training,0.4077,0.8492,0.48x
   sigmoid,forward,0.6370,0.2694,2.36x
   sigmoid,training,0.7929,0.3243,2.44x
   softmax,forward,0.6189,0.3610,1.71x
   softmax,training,0.8261,0.4604,1.79x
   cross_entropy,forward,0.7293,0.3676,1.98x
   cross_entropy,training,1.5297,0.7630,2.00x

.. csv-table:: PyTorch storage, n = 512
   :header: "Function", "Mode", "toydiff (ms)", "PyTorch (ms)", "Ratio"

   add,forward,0.0410,0.0359,1.14x
   add,training,0.1316,0.0947,1.39x
   multiply,forward,0.0414,0.0268,1.54x
   multiply,training,0.2052,0.0989,2.08x
   matmul,forward,0.2313,0.2272,1.02x
   matmul,training,0.8150,0.7109,1.15x
   sum,forward,0.0194,0.0142,1.37x
   sum,training,0.0489,0.0398,1.23x
   mean,forward,0.0192,0.0151,1.27x
   mean,training,0.0508,0.0407,1.25x
   exp,forward,0.2337,0.2333,1.00x
   exp,training,0.3258,0.2740,1.19x
   tanh,forward,0.8020,0.7997,1.00x
   tanh,training,0.8472,0.8005,1.06x
   sigmoid,forward,0.2618,0.2592,1.01x
   sigmoid,training,0.3859,0.3158,1.22x
   softmax,forward,0.3557,0.3504,1.02x
   softmax,training,0.5061,0.4448,1.14x
   cross_entropy,forward,0.3891,0.3768,1.03x
   cross_entropy,training,0.9215,0.7451,1.24x
