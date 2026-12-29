# Agent guide

Toydiff is a small automatic differentiation library built with NumPy and
SciPy, with basic neural network support and PyTorch reference tests.

## Repository map

| Path | Purpose |
| --- | --- |
| `src/toydiff/core.py` | Tensors, differentiable operations, and backward passes |
| `src/toydiff/nn/` | Layers, losses, initialization, and optimizers |
| `src/toydiff/{random,utils,testing,exceptions}.py` | Supporting utilities |
| `tests/test_core/`, `tests/test_nn/` | Operation, gradient, and neural network tests |
| `examples/`, `profiling/` | Usage examples and performance tools |
| `pyproject.toml` | Packaging, dependencies, and tool configuration |
| `uv.lock`, `.python-version` | Locked dependencies and local Python version |
| `CHANGELOG.md` | Release history and unreleased changes |

## Working together

- Change code only when the user explicitly requests it.
- Do not create Markdown files unless the user explicitly requests them.
  Report findings directly in chat.
- Update `CHANGELOG.md` whenever behavior, dependencies, public APIs, or
  meaningful tests change. Record work under `Unreleased` until released.
- Explain ideas in clear, everyday language, with the care and curiosity of
  a science communicator such as Carl Sagan. Avoid jargon.
- Set up dependencies with `uv sync --all-extras`, then activate the local
  environment with `source .venv/bin/activate` before making changes or
  running development commands.
- When an error is found, trace it to its root cause, look for similar
  errors, and move checks earlier in the workflow to prevent recurrence.
  Keep code fixes within the user's explicit authorization.

## Code and documentation

- Follow clean code principles and write idiomatic Python.
- Prefer readable, straightforward code. Use clever optimizations only
  when performance requires them.
- Use existing library functionality when it fits the task.
- Keep inheritance shallow and avoid unnecessary class extensions.
- Keep functions focused; split long functions into smaller, clear steps.
- Always use NumPy-style docstrings for modules, classes, and functions.
  Include examples when they help explain usage.
- Start comments with lowercase text: `# example`.
- Comment on intent and high-level decisions when useful. Avoid comments
  that merely repeat the code, such as `# sum a and b` above `c = a + b`.

## Formatting and validation

- Follow PEP8 conventions.
- Don't clutter code.
- Leave space between flow control primitives. Example:
  ```python
  # DONT
  if data.shape != parameter.shape:
      raise ValueError(f"Wrong shape for parameter {name!r}")
  if not np.can_cast(
      data.dtype, parameter.dtype, casting="same_kind"
  ):
      raise TypeError(f"Unsupported dtype for parameter {name!r}")
  ```
  Instead
  ```python
  # YES
  if data.shape != parameter.shape:
      raise ValueError(f"Wrong shape for parameter {name!r}")

  if not np.can_cast(
      data.dtype, parameter.dtype, casting="same_kind"
  ):
      raise TypeError(f"Unsupported dtype for parameter {name!r}")
  ```

- Avoid writing code like this:
  ```python
      axes = [a for a in
        some_list if x > 5]
  ```
  Use this instead when possible unless line-length is greater than 79
  ```python
      axes = [a for a in some_list if x > 5]
  ```
- Format changed Python files with `black -l 79 <paths>`.
- Check changed Python files with `ruff check <paths>`.
- Test changes with pytest. Run relevant tests first, then the full suite
  when the scope warrants it: `pytest -v tests/`.
- Add meaningful tests for behavior, edge cases, and regressions. Avoid
  trivial tests or tests that only mirror the implementation.
- For documentation-only changes, review accuracy and formatting; Python
  formatting, linting, and execution tests are unnecessary.
- Report checks performed and any checks that could not be run.
