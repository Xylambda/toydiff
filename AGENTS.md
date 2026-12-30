# Agent guide

toydiff is a small CPU library for arrays, derivatives, and neural networks.
NumPy/SciPy is the default backend; PyTorch is optional.

## Repository map

| Path | Purpose |
| --- | --- |
| `src/toydiff/core.py` | Tensors and backward |
| `src/toydiff/ops.py` | Operations and derivative rules |
| `src/toydiff/{execution,backward,dtypes}.py` | Backend calls, array derivatives, and number types |
| `src/toydiff/backends/` | NumPy and PyTorch array code |
| `src/toydiff/nn/` | Layers, losses, initialization, and optimizers |
| `src/toydiff/{random,utils,testing,exceptions}.py` | Supporting code |
| `tests/`, `examples/`, `profiling/` | Checks, examples, and timing tools |
| `pyproject.toml`, `uv.lock` | Project settings and dependencies |
| `docs/` | Sphinx usage guide, design guide, and API pages |
| `docs/_build/html/` | Generated HTML; ignored by Git |
| `CHANGELOG.md` | Unreleased changes and release history |

## Scope and language

- Change implementation code only when the user asks. Preserve unrelated edits.
- Create Markdown files only when requested. Put reports in chat.
- Update the changelog for meaningful code, API, dependency, or test changes.
- Write the project name as `toydiff` in prose and labels. Keep public Python
  identifiers unchanged.
- Write short sentences with familiar words. Explain necessary technical terms.
  Teach with small examples. Keep internal details out of the README; explain
  them in the design guide. Avoid repeated caveats and dense lists.
- Explain ideas step by step, starting with what the reader already knows.
  Introduce one new idea at a time; explain an example's result before adding
  the next step. Use a patient science-teaching voice, like Carl Sagan.
- Prefer concrete subjects and plain verbs. Avoid compressed technical
  phrasing, slogans, and language intended to sound impressive. Define terms
  before using them. Vary sentence and paragraph length to suit the thought;
  do not force every paragraph into the same template.
- Break tutorials into short runnable steps with expected results. Keep full
  runnable examples alongside them. Read the prose aloud before finishing.
- Activate the local environment: `source .venv/bin/activate`.
  Install missing dependencies with `uv sync --all-extras --inexact`.

## Code and documentation

- Keep the smallest clear implementation. Remove unused code, duplicate paths,
  needless state, and unnecessary layers. Less code is better; do not hide
  complexity in code generation or clever expressions to reduce line counts.
- Use idiomatic Python and suitable library functions. Keep inheritance shallow.
- Give functions one job. Split long functions when the pieces have clear roles.
- Add types to signatures, stored state, and useful intermediate values.
- Use NumPy-style docstrings. Describe parameters, returns or yields, and
  relevant errors. Keep explanations short; include examples where helpful.
- Explain math with `.. math::` and `:math:` in raw docstrings. Define symbols
  and important shape or edge rules. Put each explanation beside its owner;
  wrappers should refer to it rather than repeat it.
- Start comments with lowercase text. Explain intent, not obvious expressions.
- Keep array-library imports inside backends or explicit conversion/test helpers.
  Backend functions must leave gradient calculation to toydiff.

## Checks

- Format with `black -l 79 <paths>` and run `ruff check <paths>`.
- Run `unref check`. Review each finding before deleting code. Public methods
  can have callers outside this repo; keep any needed exceptions narrow.
- Before adding, editing, removing, or relaxing any test, report the exact
  tests, proposed changes, and reasons. Wait for explicit user approval.
  "Notify me" means approval is required; sending an update is not approval.
  General implementation or commit instructions do not grant test approval.
- Use pytest for approved behavior and regression checks. Avoid tests that
  repeat code.
- When a bug appears, find its cause, check for similar cases, and catch invalid
  inputs early. Add a useful regression test and fix the code when authorized.
- Keep existing tests unchanged during internal refactors unless the public API
  changes. Run affected tests, then the full suite for shared code changes.
- Always rebuild HTML after documentation, theme, or documented API changes:
  `sphinx-build -W -b html docs docs/_build/html`. Use the Shibuya theme.
  Check that examples run and equations render. Never commit generated HTML.
- After implementation or profiling changes, rerun benchmarks and update the
  benchmark guide, plots, and reference settings; keep the README link current. Keep Matplotlib optional.
- Compare equivalent inputs, dtypes, devices, tracking, and thread settings in
  benchmarks. Warm up, repeat measurements, and explain what is timed.
- Report completed checks, failures, and checks that could not run.

## Commits and pull requests

- Commit and push when asked. Do not merge without permission.
- Prefix titles with a tag: `ENH:`, `BUG:`, `DOC:`, `TST:`, `DISC:`, or `WIP:`.
- Use bullet points in PR messages, grouped under short sections when useful.
  Describe the full branch change, checks, and important limits.
- After pushing, give the commit ID, review link, PR title, and a ready-to-use
  message in chat. Do not create a Markdown file just for the PR message.
