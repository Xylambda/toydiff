# Changelog

Versions restart at **0.0.0**. Earlier Git tags belong to the previous
versioning history and are retained for reference.

## Unreleased

### Added

- Expanded the suite to 699 repeatable cases comparing library values and
  gradients with PyTorch, including a complete training loop. All cases
  pass, with 98.39% statement coverage and 97.13% branch coverage.
- Coverage for tensor behavior, broadcasting, reductions, neural network
  layers, losses, optimizers, initialization, and supporting utilities.
- Agent instructions to keep this changelog current and create Markdown
  files only when explicitly requested. Findings are reported in chat.
- A CPU benchmark for addition and matrix multiplication over configurable
  matrix sizes, with forward and complete forward/backward timings,
  correctness checks, warmups, medians, ratios, and optional CSV output.
- A benchmark command integration test checking every requested case and
  validating the exported measurements without fixed speed expectations.
- Mathematical notes beside operations, layers, losses, optimizers, and
  initializers, covering formulas, gradients, shapes, and edge conventions.

### Fixed

- Gradient tracking for constants and inactive branches, repeated backward
  accumulation, and derivatives of fixed powers at negative or zero bases.
- Detection of operands and outputs changed after forward evaluation,
  including changes through raw NumPy arrays.
- Axis-aware reductions, exact-tie gradients, standard deviation sample
  counts, and zero-variance gradients.
- Vector and batched matrix-product gradients, repeated-index slicing,
  column-major reshape, and negative transpose axes.
- Dtype preservation in operations, factories, gradients, and initializers;
  comparisons now return booleans and accept scalar operands.
- ReLU's derivative at zero, stable softmax/log-softmax/softmin/tanh,
  normalization axes, signed MAE gradients, and batched cross entropy.
- Independent persistent SGD momentum, missing-gradient handling, and
  validation of gradient shapes and optimizer settings.
- Differentiable tensor copying, validated atomic parameter loading,
  hierarchical parameter discovery, and shared-module traversal.
- Kaiming fan-in for convolution weights, test-input helper counts, and
  errors that were constructed without being raised.
- Legacy tests now request their required input count and compare matching
  dtypes without relaxing numerical tolerances.

### Changed

- NumPy inputs retain their dtype when `Tensor` has no explicit dtype;
  ordinary Python inputs and factory defaults use float32.
- Model state dictionaries use hierarchical names and independent tensor
  snapshots. Probability-target cross entropy defaults to class axis one
  for batches and axis zero for unbatched inputs.
- Clarified agent rules for authorization, mathematical explanations,
  whitespace, benchmark fairness, and pull request titles and messages.
- Applied source docstring, comment, and control-flow spacing conventions
  without changing library computation.

## 0.0.0 — 2026-12-29

### Changed

- Established a new version baseline for the existing library.
- Consolidated packaging, dependencies, and tool settings in
  `pyproject.toml`, with a uv lockfile and Python 3.12 environment.
- Replaced bundled Versioneer files with installed package metadata.
- Updated reshape for compatibility with current NumPy.

### Added

- Repository guidance in `AGENTS.md`.
