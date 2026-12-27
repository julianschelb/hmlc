<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/julianschelb/shelver/main/docs/assets/logo-dark.png">
    <img src="https://raw.githubusercontent.com/julianschelb/shelver/main/docs/assets/logo.png" alt="Shelver: a taxonomy tree from a root node to its leaves" width="180">
  </picture>
</p>

# Shelver

Shelver assigns several labels to a document in a tree of categories.
Try the bundled 15-node taxonomy with a simple name matcher.
Once installed, this example runs offline without weights, tokens or a GPU.

```python
import shelver

data = shelver.load_example()
model = shelver.create("name-match", data.taxonomy)
text = "Quantum physics describes how light interacts with matter."
result = model.predict([text])[0]
print(result.top(3))
print(model.explain(text, node="SPQ"))
```

The two candidates are `SP` (Physics) and `SPQ` (Quantum physics).
Both names occur in the text, so both score 1.
The matcher adds `S` (Science) as an ancestor.
The explanation prints the matched characters in the original text.

```text
SPQ (Science > Physics > Quantum physics) assigned, score 1, threshold 0.5.
Each name match scores 1 before training.
Predicted labels S, SP, SPQ.
[0, 15) 'Quantum physics'
```

The warning means the initial threshold of 0.5 has never been tuned.
A score of 1 here records a name match. It does not measure certainty.
Tune the threshold on development documents and allow an empty candidate list.

```python
model.tune(data.dev)
assert model.predict("No match here.")[0].top(3) == []
```

## Installation

From a checkout with Python 3.11 to 3.14, run `python -m pip install .`.
For an installed wheel, start with [the offline script](examples/offline.py).
The `lexical` and `llm` extras enable the optional local backends.

## Hierarchical GLiClass

The [real model tutorial](docs/getting-started.md) trains a small CPU model.
It needs cached weights or a first download. Use a fresh model directory.
The synthetic splits demonstrate the API. They cannot establish classification quality.

```python
import shelver

data = shelver.load_example()
model = shelver.HierarchicalGLiClass(
    data.taxonomy, preset="paper-full-v1", model="edge", epochs=1,
    device="cpu", progress=False,
)
doc = data.dev[0]
print(model.predict(doc)[0].top(3))  # pretrained weights
model.fit(data.train, dev=data.dev)
print(shelver.evaluate(model, data.test))
model.save("my-model/")

restored = shelver.load("my-model/", device="cpu", progress=False)
result = restored.predict([doc], trace=True)[0]
print(result.top(3))
print(restored.explain(doc, node="SPA", method="sentence", prediction=result))
```

The recommendation now resolves to `paper-full-v1`. Specify that name to pin the recipe.
The [migration guide](docs/migration.md) covers existing models and the earlier recommendation.
See [decision traces and evidence](docs/decisions.md) for what happens when the walk skips a branch.

## A Closer Look

```python
from shelver import Corpus, HierarchicalGLiClass, Hydra, Taxonomy, evaluate

taxonomy = Taxonomy.from_tsv("taxonomy.tsv")
train = Corpus.from_jsonl("train.jsonl", taxonomy=taxonomy)
dev = Corpus.from_jsonl("dev.jsonl", taxonomy=taxonomy)
test = Corpus.from_jsonl("test.jsonl", taxonomy=taxonomy)

# Training: one call; the decision threshold and the walk settings are tuned on dev
model = HierarchicalGLiClass(taxonomy).fit(train, dev=dev)

# Prediction: rich result objects
predictions = model.predict(["A study of the gaps between consecutive primes.", "..."])
predictions[0].labels        # the predicted nodes, ancestors included
predictions[0].top(5)        # candidates for a reviewer
predictions.to_frame()       # pandas: one row per document and node

# Evaluation: one function, a readable report
report = evaluate(model, test)
print(report)                # hP, hR, hF1, macro F1, per level, per training-frequency band
baseline = Hydra(taxonomy).fit(train, dev=dev)
print(report.compare(evaluate(baseline, test)))   # paired bootstrap with 95% intervals

# Saving, loading, and a taxonomy that grows
model.save("my-model/")
model = HierarchicalGLiClass.load("my-model/")
model.taxonomy.add_node("11B99", parent="11B", name="Prime gaps, other")   # scored without retraining
```

## Choosing a Method

| Your situation | Start with | Why |
|---|---|---|
| No labelled documents | `HierarchicalGLiClass` without training, or `ZeroShotGLiClass` | They recognise nodes by their names. Label about 200 documents to tune the threshold. |
| A few hundred labelled documents | `HierarchicalGLiClass` | One model covers nodes with many, few and no training documents. |
| Tens of thousands of labelled documents | `HierarchicalGLiClass` or `Hydra` | Compare a shared label scorer and fixed level heads. |
| No GPU | `Annif` or `EmbeddingSimilarity` | Annif trains on a CPU; the embedding method needs no training. |
| Nodes are added after training | `HierarchicalGLiClass` or a zero-shot method | Trained classifiers with one output per node cannot score a new node. |

`shelver methods` on the command line, or `shelver.list_methods()` in Python, lists every method
with its data needs, its GPU needs and the extra it requires. The
[documentation](https://julianschelb.github.io/shelver/) explains each method and the paper's
findings.

## Examples

[Compare a model with a named reference](examples/compare.py), inspect a paired interval and add
a node after reloading. [Replace a scorer or decoder](examples/extensions.py) and try explicit
training augmentation. The [method guide](docs/choosing-a-method.md) lists all 20 entries.

## Command-Line Interface

```bash
shelver methods
shelver train hierarchical-gliclass --data my-data/ --out my-model/
shelver predict my-model/ new_documents.jsonl --out predictions.jsonl.gz
shelver explain my-model/ "Light from distant stars" --node SPA --method sentence
shelver evaluate my-model/ my-data/test.jsonl
shelver external setup hill          # the environment of an out-of-process method
```

## Data Format

A dataset folder holds `taxonomy.tsv` (columns `node`, `parent`, `level`, `name`; `parent` is `ROOT` for the
top level) and `train.jsonl`, `dev.jsonl` and `test.jsonl` with one document per line:
`{"id": "...", "text": "...", "labels": ["11", "11B", "11B05"]}`. Labels include every ancestor of a node.
Plain Python lists and pandas DataFrames work as well.

## Citation

The paper is under review. A citation entry follows on publication.

## License

MIT
