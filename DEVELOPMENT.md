# Development Guide

This guide covers the setup and the workflows for working on HMLC.

## Prerequisites

- Python 3.11 to 3.14
- Git

## Setup

```bash
git clone https://github.com/julianschelb/hmlc.git
cd hmlc
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install && pre-commit install --hook-type commit-msg
```

## Tests

```bash
poe test          # the fast tests: no downloads, a few seconds
poe test-slow     # CPU smoke tests with tiny models from the Hugging Face Hub
poe test-cov      # the fast tests with a coverage report
pytest -m gpu     # tests with the real models on a GPU; never run in CI
```

Tests are marked `slow` (tiny models, CPU) or `gpu` (real models). The default run leaves both out.

Three test modules keep the documentation true: `tests/test_docs.py` executes the code blocks of
the README and the guides and compares the output they show, `tests/test_examples.py` compiles
every example script and runs the offline ones, and `tests/test_public_api.py` checks that the
exported names, the catalogue and the API pages agree.

### Parity with the Research Evaluator

`tests/fixtures/tiny/expected_metrics.json` holds the output of the research evaluator on the
fixture predictions, and `tests/test_metrics_parity.py` checks HMLC against it. After a change of
the fixture, regenerate it from a checkout of the research repository, which the script only reads:

```bash
python tests/fixtures/make_parity_fixture.py --hmc /path/to/hierarchical-multilabel-classification
```

With `HMLC_HMC_PATH` set to that checkout, the tests also run the research evaluator itself on
random predictions.

## Lint, Format and Types

```bash
poe lint          # ruff check
poe format        # ruff format
poe format-check  # ruff format --check
poe typecheck     # mypy
```

Ruff is pinned to the version that CI and pre-commit use, so the format check agrees everywhere.
The code conventions are in `AGENTS.md`.

## Documentation

```bash
poe docs          # live preview at http://127.0.0.1:8000
poe docs-build    # strict build into site/
```

## Continuous Integration

`.github/workflows/ci.yml` runs on every push and pull request to `main`:

| Job | Description |
|---|---|
| **Lint & Format** | ruff check and format check |
| **Type Check** | mypy on Python 3.12 |
| **Test** | pytest on Python 3.11 to 3.14, without the `slow` and `gpu` tests |
| **Slow Tests** | the `slow` tests on Python 3.12, with the Hugging Face cache kept between runs |
| **Docs Build** | `mkdocs build --strict` |
| **Package Build** | build the sdist and wheel, and check them with twine |

After all jobs pass on `main`, **Deploy Docs** publishes the documentation to the `gh-pages` branch.

## Releases

Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/), which
[python-semantic-release](https://python-semantic-release.readthedocs.io/) reads:

| Prefix | Example | Version bump |
|---|---|---|
| `fix:` | `fix: keep the largest score of a duplicate node` | patch |
| `feat:` | `feat: add the hierarchical GLiClass` | minor |
| `feat!:` or `BREAKING CHANGE:` | `feat!: rename Corpus.split` | minor below 1.0.0, major after |
| `docs:`, `test:`, `refactor:`, `ci:`, `chore:` | `docs: explain the bands` | none |

### Publish HMLC

Preview the next version locally with `semantic-release version --print`.
In GitHub, open [Release](https://github.com/julianschelb/hmlc/actions/workflows/release.yml),
select **Run workflow** and choose `main`. This runs CI again without deploying the documentation.
If the tests pass and the commits warrant a version change, semantic-release updates
`pyproject.toml`, `src/hmlc/_version.py` and `CHANGELOG.md`, creates a tag and publishes
a GitHub release. Check the version and the two distributions before approving the
`pypi` deployment in the same run. Declining the upload leaves the GitHub release in place.

Only the upload job can request a PyPI identity. The trusted publisher of the PyPI project
[`hmlc`](https://pypi.org/project/hmlc/) uses repository `julianschelb/hmlc`, workflow
`release.yml` and environment `pypi`. Restrict that environment to the `main` branch and require
the repository owner's review. GitHub supplies its own workflow token. No personal token or
PyPI secret is needed.

Leave `RELEASE_ENABLED` unset for manual releases. Setting it to `true` also enables releases
after a successful CI run for a push to `main`. The PyPI review still applies.

## Quick Reference

| Task | Command |
|---|---|
| Run tests | `poe test` |
| Slow tests | `poe test-slow` |
| Lint | `poe lint` |
| Format | `poe format` |
| Type check | `poe typecheck` |
| All pre-commit hooks | `pre-commit run --all-files` |
| Serve docs | `poe docs` |
| Build docs | `poe docs-build` |
| Preview next version | `semantic-release version --print` |

## Local verification

Run `poe lint`, `poe format-check`, `poe typecheck`, `poe test` and `poe docs-build`.
Use `poe test-slow` for cached real CPU models and optional backends.
Set `HF_HUB_OFFLINE=1` before those tests if the checkpoints are already present.
Run `python -m build` and `twine check dist/*`, then test the wheel in a separate environment
from outside the checkout. Run `examples/offline.py` with networking disabled.
Keep optional service and GPU checks separate from synthetic tests.
