# Changelog

Notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- `examples/quickstart.py`: runs the pipeline on synthetic records, offline.
- `tests/test_examples.py`: checks that the example runs and prints output.
- `docs/METHODS.md`: methods note covering formulas, constants, assumptions
  and known failure modes.
- `CHANGELOG.md`.
- A "More" section in the README linking to the three files above.

## [0.1.0] - 2026-12-20

Initial release.

### Added

- `pwsrisk.data`: download, caching and parsing of public water system
  records from EPA ECHO.
- `pwsrisk.features`: eleven model inputs from quarters 1 to 8 of the
  compliance history and a target from quarters 9 to 12.
- `pwsrisk.model`: logistic regression with exact additive explanations, a
  gradient boosting benchmark, two rule-based baselines, and leave-one-state-out
  evaluation.
- `pwsrisk` command line interface with `evaluate`, `explain` and `rank`.
- `experiments/run_all.py`, with its output in `results/evaluation.json` and
  `docs/figures/evaluation.png`.
- Offline test suite and a GitHub Actions workflow that runs it.
