# API reference

Every name on these pages is generated from the docstrings of the code. The names of the first
five pages are importable from `hmlc` directly, such as `hmlc.Taxonomy` or `hmlc.evaluate`.
The parts for research live in submodules.

| Page | Module | What it holds |
|---|---|---|
| [Taxonomy and data](data.md) | `hmlc.taxonomy`, `hmlc.corpus`, `hmlc.documents`, `hmlc.datasets` | `Taxonomy`, `load_taxonomy`, `Node`, `ROOT`, `Document`, `LabelledDocument`, `Corpus`, `Dataset`, `load_dataset`, `load_example` |
| [Predictions](predictions.md) | `hmlc.predictions` | `Predictions`, `Prediction`, `Candidate` |
| [Methods](methods.md) | `hmlc.methods` | `Classifier`, `Config`, `Runtime`, every method with its config, and `load`, the earlier name of `load_model` for a saved model |
| [Evaluation](evaluation.md) | `hmlc.evaluation` | `evaluate`, `tune_threshold`, `compare`, `Report`, `Comparison`, `ComparisonTable` |
| [Registry](registry.md) | `hmlc.registry`, `hmlc.catalogue` | `load_model`, `list_methods`, `get_method`, `recommended`, `RECOMMENDED`, `MethodInfo`, and the earlier name `create` |
| [Errors](errors.md) | `hmlc.errors` | `HMLCError`, its subclasses and `HMLCWarning` |
| [Research components](components.md) | `hmlc.inputs`, `hmlc.augmentation`, `hmlc.training`, `hmlc.inference`, `hmlc.explainability`, `hmlc.calibration` | Input conversion, augmentation, the parts of the hierarchical GLiClass, traces, explanations and acceptance policies |

The guides show these names in use: [Start offline](../getting-started.md),
[Use your own data](../data-format.md), [Read the results](../results.md) and
[Training and extensions](../extensions.md).
