# HMLC

[![CI](https://github.com/julianschelb/hmlc/actions/workflows/ci.yml/badge.svg)](https://github.com/julianschelb/hmlc/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-julianschelb.github.io%2Fhmlc-blue)](https://julianschelb.github.io/hmlc/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/julianschelb/hmlc/blob/main/LICENSE)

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

## Quick start

Install from [PyPI](https://pypi.org/project/hmlc/) with Python 3.11 to 3.14.

```bash
python -m pip install hmlc
```

Try the built-in name matcher on the example taxonomy. It runs offline, without model weights.

```python
import hmlc

data = hmlc.load_example()
model = hmlc.create("name-match", data.taxonomy)
model.tune(data.dev)

text = "How jazz shaped American poetry"
prediction = model.predict(text)[0]
for candidate in prediction.top(2):
    print(candidate.node, candidate.path)
print(prediction.labels)
print(model.explain(text, node="AMJ"))
```

```text
ALP Arts > Literature > Poetry
AMJ Arts > Music > Jazz
('A', 'AL', 'AM', 'ALP', 'AMJ')
AMJ (Arts > Music > Jazz) assigned, score 1, threshold 0.0001.
Each name match scores 1 before training.
Predicted labels A, AL, AM, ALP, AMJ.
[4, 8) 'jazz'
```

Two candidates give five labels: each brings its ancestors, and both paths start at *Arts*.
The last line shows the characters that matched *Jazz*.
A score of 1 records that a name matched. It does not measure certainty.

## Hierarchical GLiClass

GLiClass scores the children of each node as it walks down the taxonomy.
You can predict with pretrained weights or fine-tune the model on labelled documents.
This example runs on a CPU and downloads the Edge weights on first use unless already cached.

<!-- not run: downloads the Edge weights -->
```python
model = hmlc.HierarchicalGLiClass(data.taxonomy, model="edge", device="cpu", epochs=1)
model.fit(data.train, dev=data.dev)
print(hmlc.evaluate(model, data.test))
```

The optional methods need extras: `pip install "hmlc[lexical]"` for Annif and
`pip install "hmlc[llm]"` for the LLM methods.

## Where next

[Start offline](https://julianschelb.github.io/hmlc/getting-started/) ·
[Use your own data](https://julianschelb.github.io/hmlc/data-format/) ·
[Choose a method](https://julianschelb.github.io/hmlc/choosing-a-method/) ·
[Run the examples](https://julianschelb.github.io/hmlc/examples/) ·
[Command line](https://julianschelb.github.io/hmlc/cli/)
