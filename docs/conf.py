"""Sphinx settings for the guide, API, and equations."""

project = "Toydiff"
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
]
napoleon_google_docstring = False

exclude_patterns = ["_build"]
autodoc_member_order = "bysource"
