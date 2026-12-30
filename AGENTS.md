# Agent guide

Toydiff is an eager CPU automatic differentiation library with pluggable
storage backends and basic neural networks. NumPy/SciPy is the default
backend; PyTorch also supplies independent reference values and gradients.

## Repository map

| Path | Purpose |
| --- | --- |
| `src/toydiff/core.py`, `ops.py` | Tensors, shared dispatch, and gradient rules |
| `src/toydiff/backends/`, `execution.py`, `dtypes.py` | Storage contract, kernels, fallbacks, and portable types |
| `src/toydiff/nn/` | Layers, losses, initialization, and optimizers |
| `src/toydiff/{random,utils,testing,exceptions}.py` | Supporting utilities |
| `tests/` | Core, neural network, and supporting functionality tests |
| `examples/`, `profiling/` | Examples, benchmarks, and performance tools |
| `pyproject.toml` | Packaging, dependencies, and tool configuration |
| `uv.lock`, `.python-version` | Locked dependencies and Python version |
| `CHANGELOG.md` | Release history and unreleased changes |
| `docs/` | Sphinx API reference with rendered mathematical equations |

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
  a `Parameters` section describing every argument except `self` and `cls`;
  describe results in `Returns` or generated items in `Yields`, including
  shape, dtype, ownership, and side effects where relevant. Explain decisions
  and edge cases beyond the opening summary, and add small runnable examples
  when they clarify usage. Add type annotations to signatures, stored state,
  and meaningful intermediate variables; keep native buffers opaque outside
  their adapter.
- Document mathematical operations, layers, optimizers, and initializers
  in docstring `Notes` sections using Sphinx/reStructuredText `.. math::`
  blocks and `:math:` roles. Use raw docstrings for LaTeX backslashes.
  Explain the forward formula, derivatives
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
- During internal migrations, keep existing tests unchanged unless a
  high-level API change requires an update. Use them to detect regressions.
- Keep array-library imports inside their backend adapters or explicit
  interoperability/testing helpers. Kernels must not record autograd.
- Report completed checks, failures, and checks that could not be run.

## Commits and pull requests

- Commit and push when requested; do not merge without authorization.
- Prefix commit titles with an uppercase tag followed by a colon, for
  example `ENH: add backend dispatch` or `DOC: explain benchmarks`.
  Use `ENH` for improvements, `BUG` for fixes, `DOC` for documentation,
  `TST` for tests, `DISC` for design discussions, and `WIP` for incomplete
  work. Choose the tag that best describes the commit's main purpose.
- After pushing, provide the commit identifier, branch/merge link, and a
  ready-to-use pull request title and message in chat.
- Write pull request messages as Markdown bullet points. Group them under
  short sections such as `Summary`, `Validation`, and `Limitations` when
  this improves readability; omit empty sections.
- Describe the full branch change relative to the target branch. Cover
  the problem, resulting behavior, validation, and material limitations.
  Do not create a Markdown file just to hold the pull request message.
