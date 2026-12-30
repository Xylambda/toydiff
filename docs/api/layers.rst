Models and layers
*****************

A Module groups parameters. Linear applies a learned matrix and optional
bias to the last input dimension. Models can contain other modules;
parameter traversal returns each shared tensor once.

.. automodule:: toydiff.nn.blocks
   :members: Module, Linear
