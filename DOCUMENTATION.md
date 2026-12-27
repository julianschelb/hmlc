# Documentation Guide

The documentation uses [MkDocs](https://www.mkdocs.org/) with the
[Material theme](https://squidfunk.github.io/mkdocs-material/) and
[mkdocstrings](https://mkdocstrings.github.io/) for the API reference.

## Quick Commands

```bash
poe docs          # serve locally at http://127.0.0.1:8000
poe docs-build    # strict build into site/
```

## Pages

The guides follow the tasks of a reader, in this order.

| File | Content |
|---|---|
| `docs/index.md` | Home: the problem, the install line, a first example, and where to go next |
| `docs/getting-started.md` | Start offline: classify one sentence and read every part of the result |
| `docs/data-format.md` | Use your own data: the smallest taxonomy and document files, and the errors |
| `docs/growing-taxonomies.md` | Add nodes to the taxonomy of a trained model |
| `docs/choosing-a-method.md` | Choose and train a model: five routes and the list of methods |
| `docs/results.md` | Read the results: predictions, candidates, exports, saving and loading |
| `docs/decisions.md` | Inspect a decision: why a node was assigned or missed |
| `docs/evaluation.md` | The metrics, by hand and with the package, and paired comparisons |
| `docs/calibration.md` | Acceptance policies: which predictions may be released unseen |
| `docs/extensions.md` | Where each step lives, and how to replace one part |
| `docs/methods/` | One page per method family |
| `docs/examples.md` | The example scripts |
| `docs/cli.md` | The command line |
| `docs/api/` | The API reference, generated from the docstrings |
| `docs/migration.md` | What changed between versions |
| `docs/development.md` | Includes `DEVELOPMENT.md` |

## Code in the Pages

The code blocks of the README and the guides are executed by `tests/test_docs.py`, in page order
and in one namespace per page. Three rules follow from that.

- A block must run offline, on the example dataset. A block that needs model weights or a GPU
  carries the comment `<!-- not run: reason -->` on the line before it.
- A `text` block right after a `python` block, with only blank lines between, is the output of
  that block. The test compares it with the real output, so paste what the code prints.
- Include code from an example script with a snippet line, such as
  `--8<-- "examples/extensions.py:scorer"`, instead of copying it.

Add a new guide to `PAGES` in `tests/test_docs.py` and to the navigation in `mkdocs.yml`.

## API Reference

The pages in `docs/api/` hold `::: hmlc.module.Name` directives; mkdocstrings fills them from
the Google-style docstrings. To document a new public name, give it a docstring, add a
directive, and say in one sentence above it what it is for. A test checks that every name
exported by `hmlc` appears on an API page.

## Writing

Plain English, short sentences, no dashes as punctuation. Explain a term where it first
appears. Name the metric and the unit with every number, for example "40.2% hF1".

## Publishing

CI deploys the documentation to the `gh-pages` branch after every green run on `main`.
