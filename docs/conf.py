"""Sphinx settings for the guide, API, and equations."""

project = "toydiff"
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
]
napoleon_google_docstring = False

exclude_patterns = ["_build"]
autodoc_member_order = "bysource"

html_theme = "shibuya"
