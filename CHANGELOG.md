# Changelog

Versions restart at **0.0.0**. Earlier Git tags belong to the previous
versioning history and are retained for reference.

## Unreleased

- Add a step-by-step Python-list backend tutorial and runnable example.
- Expand benchmarks to ten functions, with checked gradients, CSV results,
  complete plots, and a guide to repeating and interpreting measurements.
- Simplify reference docstrings and use lowercase toydiff in prose and labels.

### Added

- Shibuya as an optional documentation dependency and the Sphinx theme.
  Agent instructions require rebuilding HTML after documentation changes.

- A task-local no_grad context, an independent float64 numerical gradient
  checker, and differentiable stack, concatenate, squeeze, and unsqueeze.
- Step-by-step autograd, regression, and classification guides, plus a small
  runnable classifier. Writing rules now require concrete, patient explanations
  and varied sentence and paragraph structure.

- A complete autograd walkthrough and training example, plus an explicit
  approval requirement before any test changes.

- Optional Matplotlib benchmark plots for both storage backends, plus profiling
  of matching toydiff and direct PyTorch training loops.

- A short usage guide, a design guide, and separate Sphinx API pages. Build
  their HTML in `docs/_build/html/`, which Git ignores.
- `unref` in the development environment, with a check documented in the
  README and agent guide. Its public-method exceptions are limited to Tensor.
- 319 additional audit cases, bringing the suite to 1,018 tests, covering
  multi-backend regressions for empty normalization, low precision,
  dtype promotion, indexing, gradient lifecycle, and optimizer preflight.
- Complete result and yield descriptions for public APIs and internal helpers,
  with explanations of shape rules, ownership, mutation, and gradient flow,
  plus executable docstring examples.
- A runnable backend training example, explicit backend settings in README
  examples, complete function parameter descriptions, and type annotations
  for function signatures, tensor state, and numerical intermediates.
- A portable dtype/storage contract, lazy backend selection, and independent
  NumPy and PyTorch CPU adapters. The engine owns derivatives on both.
- Shared native-or-composed dispatch for mean, standard deviation, sigmoid,
  softmax, and log-softmax, with one gradient rule per logical operation.
- Sphinx API configuration with rendered `.. math::` equations and inline
  math, plus README benchmark results and backend usage/contracts.

- Expanded the suite to 699 repeatable cases comparing library values and
  gradients with PyTorch, including a complete training loop. All cases
  pass. They remain unchanged during the backend migration.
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

- Float16 reductions and normalization use float32 working values, preserving
  float16 results and gradients without overflowing large sample counts.
- Empty softmax/log-softmax groups, exhausted standard-deviation divisors,
  zero-base exponent gradients, and NaN extrema follow explicit conventions.
- Boolean/numerical scalar promotion, Tensor mask and repeated indexing,
  reversed and non-native-endian host arrays, and integer index assignment.
- Automatic reshape-order gradients retain the original forward memory layout.
- Non-leaf tracking changes and ambiguous tensor truth values are rejected;
  leaf tracking choices are captured when graph edges are created.
- Backward validates mutations, including signed zeros, before accumulating
  any gradients; replacing shape or dtype clears incompatible stored gradients.
- SGD validates all gradients, storage ownership, and momentum shapes before
  updating any parameters or optimizer state.
- Integer and boolean gradient tracking is rejected before differentiation.
  Legacy value replacement reads dtype/shape from actual storage.
- Shape errors and empty-reduction validation are consistent across adapters.
- Mutable index and permutation arguments are captured for backward, so
  later caller edits cannot change the forward calculation's derivative.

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

- Mutation checks compare write counters instead of scanning saved arrays.
  NumPy exports return independent copies; use assign or indexing to edit.

- Shortened the README and docstrings, keeping parameters, results, math,
  and examples while replacing dense internal language.
- Reused the normal operation path for `where`, simplified backward and SGD
  loops, and removed a duplicate gradient helper and unused backend setup.
- Removed unused model training state and redundant exception constructors;
  exceptions use Python's standard message handling.
- Replaced the operation inheritance hierarchy in normal execution with one
  application path and one acyclic gradient record. Existing operation
  inspection entry points remain thin compatibility adapters.
- Moved numerical storage, kernels, random generation, and NumPy/SciPy
  imports out of the engine, layers, optimizers, and initializers.
- Tensor dtype metadata uses portable string enums; repr reports metadata
  without forcing a host data export. Existing NumPy dtype inputs and legacy
  factory defaults remain accepted.
- Added explicit factory backend contexts and backend transfers. Transfers
  create independent leaves; mixed-backend arithmetic never transfers data
  silently. First-order eager CPU execution remains the supported model.
- Copying a Tensor without an explicit backend preserves its storage owner,
  even inside another factory context. Indexed writes now reject floating
  values into integer storage, consistently with `assign()`.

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
