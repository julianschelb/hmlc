# HMLC

[![CI](https://github.com/julianschelb/shelver/actions/workflows/ci.yml/badge.svg)](https://github.com/julianschelb/shelver/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-julianschelb.github.io%2Fshelver-blue)](https://julianschelb.github.io/shelver/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/julianschelb/shelver/blob/main/LICENSE)

**Hierarchical multilabel text classification in Python.**

A study of jazz in American poetry belongs under both *Music* and *Literature*.
HMLC assigns labels from several branches of a taxonomy and includes their ancestors.

## Quick start

Install from GitHub with Python 3.11 to 3.14.

```bash
python -m pip install git+https://github.com/julianschelb/shelver.git
```

Try the built-in name matcher on the example taxonomy. It runs offline.

```python
import hmlc

data = hmlc.load_example()
model = hmlc.create("name-match", data.taxonomy)
model.tune(data.dev)

text = "How jazz shaped American poetry"
prediction = model.predict(text)[0]
for candidate in prediction.top(2):
    print(candidate.node, candidate.path)
```

```text
ALP Arts > Literature > Poetry
AMJ Arts > Music > Jazz
```

`prediction.labels` contains all five nodes. To see which words matched *Jazz*,
run `print(model.explain(text, node="AMJ"))`.

## Hierarchical GLiClass

GLiClass scores the children of each node as it walks down the taxonomy.
You can predict with pretrained weights or fine-tune the model on labelled documents.
This example runs on a CPU and downloads the Edge weights on first use unless already cached.

```python
model = hmlc.HierarchicalGLiClass(data.taxonomy, model="edge", device="cpu", epochs=1)
model.fit(data.train, dev=data.dev)
print(hmlc.evaluate(model, data.test))
```

[Use your own data](https://github.com/julianschelb/shelver/blob/main/docs/data-format.md) ·
[Choose a method](https://github.com/julianschelb/shelver/blob/main/docs/choosing-a-method.md) ·
[Run the examples](https://github.com/julianschelb/shelver/tree/main/examples) ·
[Command line](https://github.com/julianschelb/shelver/blob/main/docs/cli.md)
