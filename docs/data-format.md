# Use your own data <a id="data-format"></a>

HMLC needs two things from you: a taxonomy and documents. This page builds the smallest valid
files, loads them, and shows the errors you are most likely to meet. The files are those of the
research code of the paper, so its datasets load unchanged. Python lists and pandas DataFrames
work as well.

## The smallest dataset

A dataset is a folder with `taxonomy.tsv` and any of `train.jsonl`, `dev.jsonl` and `test.jsonl`.
The block below writes one, so that you can run this page as it is.

```python
from pathlib import Path

folder = Path("my-data")
folder.mkdir(exist_ok=True)
(folder / "taxonomy.tsv").write_text(
    "node\tparent\tname\n"
    "S\tROOT\tScience\n"
    "SP\tS\tPhysics\n"
    "A\tROOT\tArts\n"
)
(folder / "train.jsonl").write_text(
    '{"id": "t1", "text": "Light and matter.", "labels": ["S", "SP"]}\n'
    '{"id": "t2", "text": "A history of painting.", "labels": ["A"]}\n'
)
(folder / "dev.jsonl").write_text(
    '{"id": "d1", "text": "The physics of sound.", "labels": ["S", "SP"]}\n'
)
(folder / "test.jsonl").write_text(
    '{"id": "e1", "text": "Physics and painting.", "labels": ["S", "SP", "A"]}\n'
)
```

```python
import hmlc

data = hmlc.load_dataset("my-data")
print(data.taxonomy)
print(data.train)
print(data.train["t1"])
```

```text
Taxonomy(3 nodes, 2 levels: 2 / 1)
Corpus(2 labelled documents, 1.5 labels per document, 3 of 3 nodes seen)
LabelledDocument(id='t1', text='Light and matter.', labels={'S', 'SP'})
```

`load_dataset` checks every split against the taxonomy while it reads. A split that is missing
is `None`. Files may be gzip-compressed (`train.jsonl.gz`).

## The taxonomy file <a id="taxonomy-taxonomytsv"></a>

`taxonomy.tsv` is tab-separated, with a header and one row per node.

| Column | Meaning |
|---|---|
| `node` | The id of the node. It must be unique. `ROOT` is reserved. |
| `parent` | The id of the parent, or `ROOT` for a node of the top level. |
| `level` | Optional. 1 for the top level. A given level must match the tree. |
| `name` | Optional. The name a method reads. A node without a name uses its id. |

`hmlc.load_taxonomy("taxonomy.tsv")` reads the file on its own, and `hmlc.load_dataset` reads
it together with the documents of a folder.

A taxonomy is a tree: every node has exactly one parent, and the order of the rows is the order
in which a walk scores the children of a node. Give nodes readable names. The methods that work
without training documents know a node only by its name and its path.

Taxonomies can also come from code.

```python
from hmlc import Taxonomy

print(Taxonomy.from_edges([("S", "SP")], names={"S": "Science", "SP": "Physics"}))
print(Taxonomy.from_paths(["Science > Physics", "Arts"]).nodes)
```

```text
Taxonomy(2 nodes, 2 levels: 1 / 1)
('Science', 'Science > Physics', 'Arts')
```

`Taxonomy.from_frame(frame, node="node", parent="parent", name="name")` reads a DataFrame.

## The document files <a id="documents-trainjsonl-devjsonl-testjsonl"></a>

Each line is one JSON object with a `text`, an `id` and, for labelled documents, `labels`.

- **Stable ids.** Give every document an id of your own. Without one, a document gets its line
  number, and a paired comparison of two methods then depends on the order of a file.
- **Ancestor-closed labels.** `labels` lists every node of the document with all its ancestors,
  without `ROOT`. A document may end at an inner node, and it may lie on several paths.
- **Splits.** Train on `train`. Tune the threshold and other settings on `dev`. Evaluate once
  on `test`.

If your labels hold only the most specific nodes, let HMLC add the ancestors.

```python
from hmlc import Corpus

try:
    Corpus.from_records([{"id": "x", "text": "Optics.", "labels": ["SP"]}], taxonomy=data.taxonomy)
except hmlc.LabelError as error:
    print(error)
records = [{"id": "x", "text": "Optics.", "labels": ["SP"]}]
print(Corpus.from_records(records, taxonomy=data.taxonomy, add_ancestors=True)["x"])
```

```text
document 'x' has the label 'SP' without its parent 'S'. Labels must include every ancestor of a node. Pass add_ancestors=True to add them.
LabelledDocument(id='x', text='Optics.', labels={'S', 'SP'})
```

`load_dataset(folder, add_ancestors=True)` and `Corpus.from_jsonl(path, add_ancestors=True)` do
the same for files. A DataFrame loads with
`Corpus.from_frame(frame, text="abstract", labels="subjects", id="doi", taxonomy=taxonomy)`.

Some collections are labelled only down to a certain level. Mark such a training document with
`"observed_depth": 1`: its labels are complete down to that level and unknown below it. Only the
hierarchical GLiClass trains on such documents, and it then needs a separate, fully labelled
development set.

## A text or a path?

Every method accepts the same inputs: one text, a list of texts, a list of records, a DataFrame,
a `Document`, a `Corpus` or the path of a JSONL file.

```python
model = hmlc.load_model("name-match", data.taxonomy).finetune(data.train, dev=data.dev)
print(model.predict("A lecture on physics.")[0].labels)
print(model.predict("my-data/test.jsonl").ids)
print(model.predict(hmlc.Document("q1", "physics.jsonl")).ids)
```

```text
('S', 'SP')
('e1',)
('q1',)
```

A string that ends in `.jsonl` or `.jsonl.gz` names a file. Any other string is one text. To
classify a text that happens to end that way, wrap it in a `Document`.

An empty text is a text like any other. No method warns about it, and a model that reads label
texts can still assign it a node, from the label texts alone. Remove empty documents before you
predict.

## Splits are kept apart

A corpus that `load_dataset` read remembers its split. HMLC refuses to tune on test documents
and to train on development documents.

```python
try:
    model.tune_threshold(data.test)
except hmlc.CorpusError as error:
    print(error)
```

```text
Keep evaluation data separate from the development set.
```

A corpus that you build yourself has no known split, so this check cannot protect it. Keep your
own splits disjoint.

## Errors you may meet

Messages name the file, the line and the document, and say what to do.

```python
problems = {
    "unknown.jsonl": '{"id": "u1", "text": "x", "labels": ["SPX"]}\n',
    "twice.jsonl": '{"id": "u1", "text": "x"}\n{"id": "u1", "text": "y"}\n',
    "broken.jsonl": '{"id": "u1", "text": "x"}\nnot json\n',
}
for name, content in problems.items():
    Path(name).write_text(content)
    try:
        Corpus.from_jsonl(name, taxonomy=data.taxonomy)
    except hmlc.HMLCError as error:
        print(f"{type(error).__name__}: {error}")
```

```text
UnknownNodeError: document 'u1' (unknown.jsonl, line 1) has the label 'SPX', which is not in the taxonomy. Did you mean 'SP'?
CorpusError: document 'u1' (twice.jsonl, line 2): the id is used twice (also by document number 1). Every document needs a unique id.
CorpusError: broken.jsonl, line 2: not valid JSON (Expecting value). Write one JSON object per line.
```

## Prediction files <a id="predictions-predictionsjsonlgz"></a>

`predictions.jsonl.gz` holds one line per document with the scores of its best nodes, highest
first. Scores lie between 0 and 1, and a list is cut to the best 200 nodes.

```python
predictions = model.predict(data.test)
predictions.to_jsonl("predictions.jsonl.gz", labels=True)
print(predictions.to_records(labels=True))
restored = hmlc.Predictions.read_jsonl(
    "predictions.jsonl.gz", data.taxonomy, threshold=model.threshold
)
print(restored[0].labels == predictions[0].labels)
```

```text
[{'id': 'e1', 'scores': [['SP', 1.0]], 'labels': ['S', 'SP']}]
True
```

The file holds scores and, with `labels=True`, the labels. It holds no text and no threshold,
so pass the threshold when you read it back. [Read the results](results.md) covers the other
exports.

## A saved model

`model.save("my-model/")` writes a folder with `hmlc.json` (the method, its settings, the
threshold and the training documents per node), `taxonomy.tsv`, and the weights of a method that
has any. `hmlc.load_model("my-model/")` reads it back. Folders written under the old name Shelver still
load.

## Next step

A taxonomy rarely stays as it is. [Growing taxonomies](growing-taxonomies.md) adds a node to a
trained model and scores it without retraining.
