# Evaluation

HMLC evaluates the way the paper does: one threshold tuned on development documents, then
hierarchical F1 and macro F1 on test documents. This page computes the metrics by hand once,
evaluates a model, and compares two methods on the same documents.

## The metrics, by hand <a id="the-metrics"></a>

Take two documents. The first is about quantum physics and the prediction stops one level
early. The second is about music and the prediction names literature instead.

```python
import hmlc

data = hmlc.load_example()
gold = hmlc.Corpus.from_records(
    [
        {"id": "a", "text": "...", "labels": ["S", "SP", "SPQ"]},
        {"id": "b", "text": "...", "labels": ["A", "AM"]},
    ],
    taxonomy=data.taxonomy,
)
predictions = hmlc.Predictions(
    ["a", "b"], [{"SP": 0.9}, {"AL": 0.8}], taxonomy=data.taxonomy, threshold=0.5
)
report = hmlc.evaluate(predictions, gold)
print(predictions.labels)
print(round(report.h_precision, 4), round(report.h_recall, 4), round(report.hf1, 4))
```

```text
[('S', 'SP'), ('A', 'AL')]
0.75 0.6 0.6667
```

Both sides are compared after ancestors are added, as pairs of a document and a node. Document
`a` has two correct pairs (`S`, `SP`) and misses one (`SPQ`). Document `b` has one correct pair
(`A`), one wrong pair (`AL`) and misses one (`AM`). Over both documents that is 3 correct, 1
wrong and 2 missed pairs.

- **Hierarchical precision (hP)** is 3 / (3 + 1) = 75%.
- **Hierarchical recall (hR)** is 3 / (3 + 2) = 60%.
- **Hierarchical F1 (hF1)** is their harmonic mean, 66.7%. It is the main metric. Frequent nodes
  near the top of the taxonomy dominate it, because they occur in many pairs.
- **Macro F1** is the mean F1 over all nodes that occur in the gold labels. It gives a rare, deep
  node the same weight as a frequent one. The report also gives it per level.
- **Inconsistency** is the share of documents whose prediction contained a node without its
  parent before ancestors were added.

A `Report` stores the metrics as proportions between 0 and 1. Printing it shows percentages.

## Evaluate a model <a id="the-threshold"></a> <a id="training-frequency-bands"></a>

```python
model = hmlc.load_model("name-match", data.taxonomy).finetune(data.train, dev=data.dev)
report = hmlc.evaluate(model, data.test)
print(report)
```

```text
Report: NameMatch on 8 documents, threshold 0.0001 (tuned on dev), scores in %

               hP     hR    hF1   macro F1
overall     100.0   28.0   43.8       25.6

macro F1 per level
  level 1      54.3   (2 nodes)
  level 2      30.0   (5 nodes)
  level 3      14.3   (7 nodes)

F1 per training-frequency band
  0 documents     66.7   (precision 100.0, recall 50.0, AP 50.0; 2 gold pairs)
  1 to 9          45.5   (precision 100.0, recall 29.4, AP 29.4; 17 gold pairs)
  10 to 99        28.6   (precision 100.0, recall 16.7, AP 16.7; 6 gold pairs)

inconsistency 25.0%, 0.9 predicted nodes per document, 75.0% of documents without a prediction
```

The model was tuned on the development documents by `finetune`, and the report says so in its first
line. The name matcher is precise and finds little: every label it assigns is right
(hP 100%), and it finds 28% of the gold pairs (hR). It gives no prediction at all for 75% of the
eight test documents.

**The threshold.** A method gives every node a score, and one threshold turns scores into
labels. `finetune` and `tune_threshold` choose it on the development documents for the best hF1, from a fixed
grid: 0.01 to 0.99 in steps of 0.01, and a few smaller values for methods whose scores are not
probabilities. A node whose score equals the threshold is predicted.

**Training-frequency bands.** A fine-tuned model knows how many training documents each node has.
The report then scores the nodes in four groups: no training document, 1 to 9, 10 to 99, and
100 or more. The first band shows whether a method finds nodes it was never trained on. Each
band has a precision, a recall and an F1 at the threshold, and an average precision (AP) that
needs no threshold.

```python
print(round(report.bands["0"].recall, 2), report.bands["0"].gold)
```

```text
0.5 2
```

## Compare two methods <a id="comparing-methods"></a>

Compare methods on the same test documents, each tuned on the same development documents.

```python
prior = hmlc.load_model("label-prior", data.taxonomy).finetune(data.train, dev=data.dev)
other = hmlc.evaluate(prior, data.test)
difference = report.compare(other, resamples=1000, seed=13)
print(difference)
```

```text
NameMatch minus LabelPrior on 8 documents
paired bootstrap over documents, 1,000 resamples, 95% intervals, in points

                       difference   interval
hF1                          -0.1   [-47.2, +34.7]
macro F1                     +5.7   [-30.3, +19.3]
band 0 documents            +66.7   [+0.0, +100.0]
band 1 to 9                 +10.4   [-37.9, +42.1]
band 10 to 99               -57.1   [-93.3, -4.5]
```

`compare` runs a paired bootstrap: it draws the test documents again and again with
replacement and recomputes both reports on every draw. The interval describes how the
difference varies with the choice of test documents. It does not describe how it varies between
training runs, seeds or draws of training data. With eight synthetic documents the interval is
wide, and the example establishes nothing about either method.

Two reports can be paired only if they cover the same documents with the same gold labels and
the same ordered taxonomy. `compare` checks this and raises an error otherwise.
The band rows also need the same training counts in both reports. If the counts differ, or one
report has none, `compare` warns and leaves the band rows out.

`hmlc.compare` does the same for several methods at once, fine-tunes those that are not ready
yet, and prints one table.

```python
methods = {"name match": model, "label prior": prior}
print(hmlc.compare(methods, data.test, train=data.train, baseline="label prior"))
```

```text
8 documents, scores in %; arrows: the 95% interval of the paired bootstrap against label prior excludes 0 (no correction for multiple comparisons)

method            hP     hR      hF1   macro F1
name match     100.0   28.0   43.8       25.6
label prior     33.3   64.0   43.8       19.9
```

An arrow after an hF1 or a macro F1 marks a method whose 95% interval against the baseline
excludes 0: ↑ for a larger score, ↓ for a smaller one. Here no interval excludes 0, so the table
has no arrow. A comparison on a single document never draws one.

## Evaluate prediction files

Predictions of any tool can be evaluated, as long as they are in the
[prediction format](data-format.md#prediction-files). Tune the threshold on the development
predictions and apply it to the test predictions.

```python
model.predict(data.dev).to_jsonl("predictions_dev.jsonl.gz")
model.predict(data.test).to_jsonl("predictions.jsonl.gz")

dev_predictions = hmlc.Predictions.read_jsonl("predictions_dev.jsonl.gz", data.taxonomy)
threshold, dev_hf1 = hmlc.tune_threshold(dev_predictions, data.dev)
test_predictions = hmlc.Predictions.read_jsonl(
    "predictions.jsonl.gz", data.taxonomy, threshold=threshold
)
print(threshold, round(100 * dev_hf1, 1))
print(round(100 * hmlc.evaluate(test_predictions, data.test).hf1, 1))
```

```text
0.0001 22.2
43.8
```

Predictions from a file know no training documents, so their report has no bands. Pass the
training documents as `train=` to get them. `train` takes the same forms as in `finetune`, or a
mapping from node id to a count.

```python
banded = hmlc.evaluate(test_predictions, data.test, train=data.train)
print({band: scores.gold for band, scores in banded.bands.items()})
```

```text
{'0': 2, '1-9': 17, '10-99': 6}
```

`tune_threshold` and `finetune` warn when no threshold gives a single correct prediction on the
development documents (dev hF1 0%). The threshold is then arbitrary. The usual cause is that the
ids of the predictions or the labels do not match the documents.

The command line does the same: `hmlc evaluate predictions.jsonl.gz test.jsonl --taxonomy
taxonomy.tsv --dev-predictions predictions_dev.jsonl.gz --dev-gold dev.jsonl`.

## Keep the splits apart <a id="paired-development-estimates"></a>

- Train on the training documents only.
- Choose everything else on the development documents: the threshold, the settings of a walk,
  the decoder, and which method you report.
- Evaluate on the test documents once, at the end.

A corpus read by `load_dataset` knows its split, and HMLC refuses to tune on test documents.
It cannot check documents you load another way.

To estimate a model on the development documents without tuning and testing on the same
documents, cross-fit: `cross_fit` splits them into two folds and evaluates each fold with the
settings chosen on the other. It works for the hierarchical, the zero-shot and the flat
GLiClass. Their weights stay as they are.

<!-- not run: needs a GLiClass model -->
```python
from hmlc.evaluation import cross_fit

held = cross_fit(model, data.dev)
print(held.settings)
print(held.report)
```

`report.to_dict()` exports every number, and its `provenance` entry records the split, the
settings and digests of the inputs.
