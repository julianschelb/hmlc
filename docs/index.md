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

## Next steps

- [Train a real model](getting-started.md) and inspect an unselected node.
- [Choose a method](choosing-a-method.md) and check its requirements.
- [Inspect predictions](decisions.md) and measure the effects of text changes.
- [Compare methods](evaluation.md), [audit predictions](calibration.md) or [extend the classifier](extensions.md).
- Read the [migration notes](migration.md) before updating an existing model.
