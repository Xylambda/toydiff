"""Minimal Sphinx configuration for NumPy-style API and rendered mathematics."""

project = "Toydiff"
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
]
napoleon_google_docstring = False
