# Read the results

Every method returns the same objects. This page reads them one by one, exports them, and saves
and reloads a model. It uses the name matcher, so it runs offline.

```python
import hmlc

data = hmlc.load_example()
model = hmlc.load_model("name-match", data.taxonomy).finetune(data.train, dev=data.dev)
predictions = model.predict(data.test)
print(model)
print(predictions)
```

```text
NameMatch(fitted on 14 documents; threshold 0.0001 tuned on 8 dev documents)
Predictions(8 documents, threshold 0.0001, 0.9 labels per document)
```

## One document: `Prediction`

`predictions` holds one `Prediction` per document, in the order of the input. Look one up by
position or by document id. Document `e07` reads "Physics and music meet in the study of
vibrating strings."

```python
prediction = predictions["e07"]
print(prediction)
print("scores:", dict(prediction.scores))
print("labels:", prediction.labels)
print("consistent:", prediction.is_consistent)
```

```text
Prediction('e07', 4 labels at threshold 0.0001)
  + 1.00  AM  Arts > Music
  + 1.00  SP  Science > Physics
scores: {'AM': 1.0, 'SP': 1.0}
labels: ('A', 'S', 'AM', 'SP')
consistent: False
```

- `scores` maps the retained nodes to their scores, best first. A method keeps at most 200
  nodes per document.
- `labels` are the nodes at or above the threshold with all their ancestors.
- `is_consistent` tells whether the nodes at or above the threshold already contained their
  ancestors. The name matcher scores each name on its own, so it often returns a node without
  its parent, and closure adds the parent.

A node that is missing from `scores` was not retained. It may never have been scored, or it may
have scored too low. The scores alone cannot tell these cases apart.
[Inspect a decision](decisions.md) can.

## One suggestion: `Candidate`

`top(k)` returns the best `k` retained nodes as candidates, for example to show a reviewer.

```python
for candidate in prediction.top(3):
    print(candidate.node, candidate.name, candidate.level, round(candidate.score, 3), candidate.status)
```

```text
AM Music 2 1.0 assigned
SP Physics 2 1.0 assigned
```

The status is `assigned` for a node whose own score reaches the threshold, `ancestor` for a node
that is a label only because a descendant is, and `candidate` for a node below the threshold.
`candidate.raw_score` differs from `candidate.score` only for a method that divides the scores
of a document by its best score.

## Many documents: `Predictions`

```python
frame = predictions.to_frame(predicted_only=True)
print(frame[frame["id"] == "e07"].to_string(index=False))
```

```text
 id node    name  level              path  score  predicted
e07   AM   Music      2      Arts > Music    1.0       True
e07   SP Physics      2 Science > Physics    1.0       True
e07    A    Arts      1              Arts    0.0       True
e07    S Science      1           Science    0.0       True
```

| Export | Content |
|---|---|
| `predictions.to_frame()` | A pandas DataFrame with one row per document and node |
| `predictions.to_records()` | Plain dicts with the scores, for JSON |
| `predictions.to_jsonl(path)` | The prediction file of the [data format](data-format.md) |
| `prediction.to_dict()` | One document with its candidates, their status and its labels |
| `predictions.with_threshold(0.5)` | The same scores with another threshold |

No export contains the text of a document.

## Save, reload, verify

```python
model.save("my-model")
restored = hmlc.load_model("my-model")
print(restored)
print(restored.predict_scores(data.test) == model.predict_scores(data.test))
```

```text
NameMatch(fitted on 14 documents; threshold 0.0001 tuned on 8 dev documents)
True
```

A saved model is a folder. It holds the method, its settings, the threshold, the taxonomy and,
for a trained model, the weights. `save` replaces the folder of a saved model as a whole, with
everything in it, so keep your own files elsewhere. It refuses a file, any other folder that is
not empty, and the current folder.

Compare the scores of the reloaded model with the original once, as above. For a model with
weights, allow a difference below 0.00001 on a CPU. Only load folders you trust: a folder holds
model weights, and the checks of `load_model` detect a changed or mixed-up folder but do not prove
where it came from.

## A first report

```python
print(hmlc.evaluate(model, data.test))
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

The report prints percentages. [Evaluation](evaluation.md) explains every number and compares
methods. The eight test documents of the example are far too few to rank anything.
