# HMLC

**Hierarchical multilabel text classification in Python: inference, fine-tuning and explanation.**

HMLC assigns documents to the nodes of a taxonomy.
A document can receive labels from several branches, and every label includes its ancestors.
A study of jazz in American poetry, for example, belongs under both *Music* and *Literature*.

The package covers three tasks with one interface:

- **Inference.** Classify documents with a pretrained model or with a model you trained.
  A pretrained hierarchical GLiClass needs no training documents.
- **Fine-tuning.** Train a model on your own taxonomy and labelled documents, tune its threshold
  and evaluate it.
- **Explanation.** See why a node was assigned or missed: the decisions along its path and the
  sentences that moved its score.

Twenty methods share this interface.
The recommended one, the hierarchical GLiClass, also scores nodes with few or no training
documents, because it reads the names of the nodes.

| Step | Call |
|---|---|
| Load a model: a method by its name, or a model you saved | `hmlc.load_model("hierarchical-gliclass", taxonomy)`, `hmlc.load_model("my-model/")` |
| Fine-tune it on labelled documents | `model.finetune(train, dev=dev)` |
| Or, without training documents, tune only its threshold | `model.tune_threshold(dev)` |
| Predict | `model.predict(texts)` |
| Explain a decision | `model.explain(text, node="AMJ")` |
| Evaluate | `model.evaluate(test)` |
| Save | `model.save("my-model/")` |

## Install

HMLC needs Python 3.11 to 3.14.

```bash
python -m pip install hmlc
```

Two groups of methods need an extra: `pip install "hmlc[lexical]"` for Annif and
`pip install "hmlc[llm]"` for the LLM methods.

## A first classification

The name matcher runs offline on the example taxonomy that ships with HMLC.

```python
import hmlc

data = hmlc.load_example()
model = hmlc.load_model("name-match", data.taxonomy)
model.tune_threshold(data.dev)

text = "How jazz shaped American poetry"
prediction = model.predict(text)[0]
for candidate in prediction.top(2):
    print(candidate.node, candidate.path)
print(prediction.labels)
```

```text
ALP Arts > Literature > Poetry
AMJ Arts > Music > Jazz
('A', 'AL', 'AM', 'ALP', 'AMJ')
```

[Start offline](getting-started.md) explains every line of this output.

## What do you want to do? <a id="next-steps"></a>

| I want to | Read |
|---|---|
| classify a document without downloads and understand the result | [Start offline](getting-started.md) |
| bring my own taxonomy and documents | [Use your own data](data-format.md), then [Growing taxonomies](growing-taxonomies.md) |
| pick a method and train it | [Choose and train a model](choosing-a-method.md), [The hierarchical GLiClass](methods/hierarchical-gliclass.md) |
| read, export, save and reload predictions | [Read the results](results.md) |
| see why a label was assigned or missed | [Inspect a decision](decisions.md) |
| measure and compare methods | [Evaluation](evaluation.md), [Acceptance policies](calibration.md) |
| replace a part of the classifier | [Training and extensions](extensions.md) |
| look up a class, a setting or a command | [API reference](api/index.md), [CLI reference](cli.md) |
| update from Shelver or an earlier version | [Migration](migration.md) |

## Licence and citation

HMLC is released under the MIT licence. It accompanies the paper *Multilabel Hierarchical
Classification for Taxonomy Population*. The out-of-process methods run original research code
under its own licence, which [their page](methods/external.md) lists.
