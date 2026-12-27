# Getting started

Install from a checkout using Python 3.11 to 3.14.
For a wheel, replace `.` with the path to the wheel.
Installation needs the dependencies, including Torch. A local wheelhouse can supply them offline.

```bash
python -m pip install .
```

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

## A real saved model

Use a fresh destination. Saving to an existing Shelver model folder replaces that model.
This CPU tutorial overrides the size and number of epochs to keep the run short.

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

The constructor is lazy. The first prediction loads Edge from the Hugging Face cache or
downloads the pinned revision. Calling `fit` first would load the same starting weights.
The saved folder contains the trained weights, tokenizer, taxonomy, resolved config and threshold.
Keep it intact. `load` reads metadata first and loads the weights locally on first use.
For offline runs, cache any separate encoders first and set `HF_HUB_OFFLINE=1` before starting Python.
An unfitted model folder can still require the original backbone.

The Edge run in `examples/real_model.py` took about 11 seconds on one CPU setup
with cached weights, two threads, fp32 and one epoch, including import, evaluation and reload.
Runtime depends on hardware and input length. The 14 training documents and two splits of eight
documents are synthetic and establish no model quality.
`SPA` (Astrophysics) has no training documents.
A low score is different from an unvisited branch.
The latter gets a blocking decision and a clearly marked counterfactual for sentence evidence.

## Standard training and a reference

Use the versioned recipe for reproducibility. It defaults to Large.
The matched zero-shot start is the same constructor used before calling `fit`.
For path-only labels, use `shelver.create("zero-shot-gliclass", data.taxonomy)`.
For a trained reference, change the registry name to `"label-prior"` and call `fit`.

```python
model = shelver.HierarchicalGLiClass(data.taxonomy, preset="paper-full-v1")
model.fit(data.train, dev=data.dev)
print(shelver.evaluate(model, data.test))
model.save("full-model/")
restored = shelver.load("full-model/")
```

## Bring your own documents

```python
data = shelver.load_dataset("my-data/")
model = shelver.create("label-prior", data.taxonomy).fit(data.train, dev=data.dev)
batch = model.predict([{"id": "article", "text": "Energy levels in atoms."}])
print(batch["article"].top(3))
```

Use a [dataset folder](data-format.md) or pass a corpus, one document, a mapping,
a pandas frame or a homogeneous sequence to the same API.
Single-line strings ending in `.jsonl` or `.jsonl.gz` and path objects name files.
Other strings represent one document. Use `Document("id", text)` to force literal text.
IDs are strings. Text lists and records without IDs count from `"1"`.
Frames without the ID column use the index. Supply explicit stable IDs for comparisons.
Empty batches and duplicate IDs raise errors. Empty text can have no candidates.
`predict` always returns `Predictions` in input order. Integer or ID lookup returns
one `Prediction` and slicing returns another batch.
