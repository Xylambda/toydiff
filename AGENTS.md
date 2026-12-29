# Agent guide

Toydiff is a NumPy/SciPy automatic differentiation library with basic neural
network support. PyTorch provides independent reference values and gradients.

## Repository map

| Path | Purpose |
| --- | --- |
| `src/toydiff/core.py` | Tensors, differentiable operations, and backward passes |
| `src/toydiff/nn/` | Layers, losses, initialization, and optimizers |
| `src/toydiff/{random,utils,testing,exceptions}.py` | Supporting utilities |
| `tests/` | Core, neural network, and supporting functionality tests |
| `examples/`, `profiling/` | Examples, benchmarks, and performance tools |
| `pyproject.toml` | Packaging, dependencies, and tool configuration |
| `uv.lock`, `.python-version` | Locked dependencies and Python version |
| `CHANGELOG.md` | Release history and unreleased changes |

## Scope and communication

- Modify implementation code only when the user explicitly authorizes it.
  Stay within the requested task; preserve unrelated user edits.
- Create Markdown files only when explicitly requested. Report findings in
  chat and update existing documentation where appropriate.
- Update `CHANGELOG.md` for changes to behavior, public APIs, dependencies,
  or meaningful tests. Add entries under `Unreleased` until a release.
- Explain ideas in everyday language with the clarity of a science
  communicator such as Carl Sagan. Define necessary technical terms.
- Before development, run `uv sync --all-extras` if needed and activate
  the environment with `source .venv/bin/activate`.
- When an error is found, identify its root cause, inspect similar code,
  and validate bad inputs or state near their origin. Add a regression
  test. Fix the implementation when authorized; otherwise explain the
  error and propose a fix.

## Code and explanations

- Write idiomatic Python following clean code and PEP 8 principles.
- Prefer straightforward, readable code. Use more complex optimizations
  only when measured performance makes them necessary.
- Reuse suitable library functionality. Keep inheritance shallow and add
  subclasses only when they serve the existing design.
- Give each function one clear responsibility. Split long functions when
  doing so produces understandable, independently meaningful steps.
- Use NumPy-style docstrings for modules, classes, and functions. Include
  examples when they clarify usage.
- Document mathematical operations, layers, optimizers, and initializers
  in docstring `Notes` sections. Explain the forward formula, derivatives
  or update rule, symbols, axes/shapes, and important edge conventions.
  Keep each explanation beside the implementation that owns the concept;
  refer to it from wrappers instead of repeating it everywhere.
- Start comments with lowercase text. Explain intent or high-level choices;
  omit comments that merely repeat an obvious expression.

## Formatting and validation

- Separate independent logical steps with blank lines, especially adjacent
  control-flow blocks. Keep related assignments together and keep `elif`,
  `else`, `except`, and `finally` attached to their own statement.
- Keep comprehensions on one line when readable within 79 characters;
  otherwise use Black's normal multiline formatting.
- Format changed Python files with `black -l 79 <paths>` and check them
  with `ruff check <paths>`.
- Use pytest to test changed behavior. Cover realistic inputs, edge cases,
  and regressions; avoid tests that just repeat the implementation.
- Run affected tests first, then the full suite when shared behavior changes.
  Documentation-only edits need an accuracy and formatting review.
- For benchmarks, compare equivalent inputs, dtypes, devices, tracking,
  and thread settings. Warm up before timing, report repeated measurements,
  and state which preparation and computation steps are timed.
- Report completed checks, failures, and checks that could not be run.

## Commits and pull requests

- Commit and push when requested; do not merge without authorization.
- After pushing, provide the commit identifier, branch/merge link, and a
  ready-to-use pull request title and message in chat.
- Describe the full branch change relative to the target branch. Include
  the problem, resulting behavior, validation, and material limitations.
  Do not create a Markdown file just to hold the pull request message.
