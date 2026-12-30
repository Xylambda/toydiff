# Changelog

Versions restart at **0.0.0**. Earlier Git tags belong to the previous
versioning history and are retained for reference.

## Unreleased

- Reuse backend arrays when their dtype matches and wrap prepared results
  directly, avoiding repeated internal conversions. Public tensor construction
  still copies inputs; NumPy scalar results become writable arrays in the adapter.
- Use a common direct path for single-Tensor operations while preserving axis,
  option, dtype, tracking, and mutation checks.
- Add 142 approved forward-path cases without modifying existing tests.

- Add specialized NumPy and PyTorch backward implementations for all 32 logical
  derivative rules, including reductions, matrix products, normalization,
  shape changes, and indexing. Preserve the shared formulas for other backends.
- Extend the approved dispatch comparisons by 250 cases; preserve existing
  high-level tests and numerical tolerances.
- Fix NaN propagation in power exponent gradients on native and shared routes.
  Avoid reciprocal overflow in the shared logarithm derivative.
- Keep log-softmax's direct array formula to preserve float16 cancellation
  accuracy instead of selecting the fused backward kernel.

- Require every backend primitive at registration and selection, reporting all
  missing or noncallable functions before tensor values are stored.
- Calculate shared derivatives on backend arrays and allow optional native
  backward functions. Keep mutation checks and gradient accumulation in the engine.
- Use native PyTorch mean, sigmoid, single-axis softmax/log-softmax, and
  tanh/sigmoid derivatives; replace generic squaring in shared derivative rules.
- Add 175 approved contract and backward-dispatch cases; retain the existing
  high-level and numerical comparison tests unchanged. Update one existing
  contract test to expect earlier rejection.
- Expand the standalone Python-list adapter to provide all required primitives
  for its documented scalar/vector scope, and explain both dispatch routes.

### Added

- NumPy/SciPy and optional PyTorch CPU backends, explicit transfers, and
  support for custom backends. Both built-in backends use toydiff derivatives.
- `no_grad`, numerical `gradcheck`, `stack`, `concatenate`, `squeeze`, and
  `unsqueeze`. Tensor iteration now yields differentiable slices.
- Guides for automatic differentiation, model training, and a Python-list
  backend. The benchmark guide compares ten operations with direct PyTorch.
- Regression coverage for gradient safety, numerical precision, parameter
  replacement, transfers, and backend consistency.

### Fixed

- Backward checks writes before changing gradients. Failed indexed writes
  leave the original values and calculation history intact.
- Mixed-dtype power gradients use the forward calculation's precision.
  Integer division returns float64 on both backends. Assigning Python floats
  to float64 tensors preserves their precision.
- Replacing a linear layer's weight or bias updates its registered parameters.
  `weight` and `weights` name the same matrix.
- Mean and standard deviation fallbacks accept integer axes. The comparison
  helper accepts vector lengths and scalar shapes.
- Corrected broadcast, matrix, indexing, reduction, and normalization
  derivatives, repeated backward calls, and SGD momentum handling.

### Changed

- Import operations from `toydiff` or `toydiff.ops`. Public operations reject
  unsupported backend options such as `out`, masked sums, and scaled addition.
- `Tensor` manages its own graph metadata. Pass `track_gradient` by keyword.
  The `*_like` factories inherit the source dtype by default.
- Removed the old operation adapters, `draw_graph`, `gradient_collapse`,
  the backend snapshot comparison method, and the unused `keepdims` option
  on softmax, log-softmax, and softmin. Use `assign` or indexing to edit a
  tensor; `numpy()` and `value` return independent copies.
- The docs and profile extras install PyTorch. Removed unused profiling
  dependencies, historical profiles, and the duplicate regression notebook.
- Backward reuses validated tensors and computes concatenation offsets once.
  Transfers between built-in backends avoid converting arrays to Python lists.
  Updated the benchmark tables, plots, and underlying measurements.

## 0.0.0 — 2026-12-29

### Changed

- Established a new version baseline for the existing library.
- Consolidated packaging, dependencies, and tool settings in
  `pyproject.toml`, with a uv lockfile and Python 3.12 environment.
- Replaced bundled Versioneer files with installed package metadata.
- Updated reshape for compatibility with current NumPy.

### Added

- Repository guidance in `AGENTS.md`.
