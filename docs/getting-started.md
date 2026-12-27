# Start offline <a id="getting-started"></a>

This page classifies one sentence with the name matcher and reads every part of the result.
Nothing is downloaded: the name matcher needs no model weights, and the example taxonomy ships
with HMLC. The same steps work for every other method.

## Install

```bash
python -m pip install hmlc
```

HMLC needs Python 3.11 to 3.14. The installation brings PyTorch along, which the trained methods
use. To install from a checkout, replace `hmlc` with `.`.

## The example taxonomy

A taxonomy is a tree of nodes. Each node has an id and a name.

```python
import hmlc

data = hmlc.load_example()
taxonomy = data.taxonomy
print(taxonomy)


def show(node="ROOT", depth=0):
    for child in taxonomy.children(node):
        print("  " * depth + f"{child}  {taxonomy.name(child)}")
        show(child, depth + 1)


show()
```

```text
Taxonomy(15 nodes, 3 levels: 2 / 5 / 8)
S  Science
  SM  Mathematics
    SMN  Number theory
    SMG  Geometry
  SP  Physics
    SPQ  Quantum physics
    SPA  Astrophysics
  SB  Biology
    SBG  Genetics
A  Arts
  AM  Music
    AMJ  Jazz
  AL  Literature
    ALP  Poetry
    ALN  Novels
```

The example also holds 14 training documents, 8 development documents and 8 test documents.
They are short and synthetic. They show how the package works and say nothing about the quality
of a method.

## Classify a document

```python
model = hmlc.load_model("name-match", taxonomy)
model.tune_threshold(data.dev)

text = "How jazz shaped American poetry"
prediction = model.predict(text)[0]
print(prediction)
```

```text
Prediction('1', 5 labels at threshold 0.0001)
  + 1.00  ALP  Arts > Literature > Poetry
  + 1.00  AMJ  Arts > Music > Jazz
```

`hmlc.load_model` loads a method by its name, for the taxonomy you give it. `tune_threshold`
chooses the decision threshold on the development documents. `predict` accepts one text or many
and always returns one prediction per document, so `[0]` takes the first.

## Candidates, decisions and labels

A prediction answers three different questions.

```python
for candidate in prediction.top(2):
    print(candidate.node, candidate.path, candidate.score, candidate.status)
print("reached the threshold:", prediction.assigned_labels)
print("labels:", prediction.labels)
```

```text
ALP Arts > Literature > Poetry 1.0 assigned
AMJ Arts > Music > Jazz 1.0 assigned
reached the threshold: ('ALP', 'AMJ')
labels: ('A', 'AL', 'AM', 'ALP', 'AMJ')
```

- **Candidates** are the nodes the method kept, best first: those with a positive score, up to
  the cap on retained nodes. `top(2)` returns the two best.
  A candidate can lie below the threshold. Its status is then `candidate`.
- **Decisions** compare each score with the threshold. `assigned_labels` holds the nodes whose own
  score reaches it. Their status is `assigned`.
- **Labels** add every ancestor of those nodes. Labels in a taxonomy are *ancestor-closed*:
  a document about jazz is also about music and about the arts.

The two candidates give five labels. *Poetry* brings *Literature* and *Arts*. *Jazz* brings
*Music* and *Arts*. Both paths share *Arts*, so three plus three minus one is five.

## What a score of 1 means

```python
print(model.explain(text, node="AMJ"))
```

```text
AMJ (Arts > Music > Jazz) assigned, score 1, threshold 0.0001.
Each name match scores 1 before training.
Predicted labels A, AL, AM, ALP, AMJ.
[4, 8) 'jazz'
```

The last line gives the matched characters: `text[4:8]` is `'jazz'`. The name matcher looks for
the names of the nodes in the text, and before training every match scores 1. The score records
that a name occurred. It does not measure certainty: a text about parking near a jazz club would
score 1 as well. After `finetune` on labelled documents, a match scores the smoothed share of
training documents with that name that carry the node. A score is a method's own measure, and only the
tuned threshold turns it into a decision.

## No match, and an untuned threshold

A document without any node name gets no candidates and no labels.

```python
empty = model.predict("No match here.")[0]
print(empty.top(3), empty.labels)
```

```text
[] ()
```

A model that was never tuned uses the default threshold of its method and says so once.

```python
import warnings

untuned = hmlc.load_model("name-match", taxonomy)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    untuned.predict(text)
print(caught[0].message)
```

```text
NameMatch uses its default threshold 0.5, which is not tuned. Tune it with model.tune_threshold(dev) on about 200 labelled documents.
```

## Input that cannot be read

HMLC checks the input before any model runs, and the error says what to change.

```python
try:
    model.predict([{"text": 5}])
except hmlc.CorpusError as error:
    print(error)
print(model.predict([{"id": "doc-1", "text": "Jazz."}])["doc-1"].labels)
```

```text
record 1: the 'text' field is not a string.
('A', 'AM', 'AMJ')
```

Every error that HMLC raises on purpose is an `HMLCError` and also the built-in error that fits,
here a `ValueError`. A list of records needs a `text` string per record. An `id` is optional, and
a prediction can then be looked up by it.

## A second check: overlapping names

```python
text = "Quantum physics describes how light interacts with matter."
prediction = model.predict(text)[0]
print(prediction)
print(prediction.labels)
print(model.explain(text, node="SP"))
```

```text
Prediction('1', 3 labels at threshold 0.0001)
  + 1.00  SP   Science > Physics
  + 1.00  SPQ  Science > Physics > Quantum physics
('S', 'SP', 'SPQ')
SP (Science > Physics) assigned, score 1, threshold 0.0001.
Each name match scores 1 before training.
Predicted labels S, SP, SPQ.
[8, 15) 'physics'
```

Two names match here, and one lies inside the other: *Quantum physics* covers `text[0:15]` and
*Physics* covers `text[8:15]`. Both nodes are candidates. Ancestor closure adds *Science*, which
the text never names.

## Next steps

- <a id="bring-your-own-documents"></a>[Use your own data](data-format.md): the smallest
  taxonomy and document files.
- <a id="standard-training-and-a-reference"></a>[Choose and train a model](choosing-a-method.md):
  from the name matcher to the hierarchical GLiClass.
- <a id="a-real-saved-model"></a>[Read the results](results.md): export, save and reload
  predictions and models.
- [Inspect a decision](decisions.md): why a node was assigned or missed.
