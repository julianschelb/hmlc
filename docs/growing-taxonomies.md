# Growing taxonomies

A classification grows: new subjects, new patent groups, new categories. HMLC lets you add a
node to the taxonomy of a model that is already trained.

## Add a node

```python
import hmlc

data = hmlc.load_example()
model = hmlc.load_model("name-match", data.taxonomy).finetune(data.train, dev=data.dev)

text = "A lecture on cosmology and the early universe."
print(model.predict(text)[0].labels)

model.taxonomy.add_node("SPC", parent="SP", name="Cosmology")
print(model.predict(text)[0].labels)
```

```text
()
('S', 'SP', 'SPC')
```

The new node is scored at once, without retraining, because the name matcher reads the names of
the nodes. So do the hierarchical GLiClass, the zero-shot methods and the LLM methods.

A method with one trained output per node cannot score a node it was not trained with. It says
so once and gives the node no score.

```python
import warnings

fresh = hmlc.load_example()
prior = hmlc.load_model("label-prior", fresh.taxonomy).finetune(fresh.train, dev=fresh.dev)
prior.taxonomy.add_node("SPC", parent="SP", name="Cosmology")
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    scores = prior.predict(text)[0].scores
print("SPC" in scores)
print(caught[0].message)
```

```text
False
LabelPrior cannot score the 1 node(s) added after training (SPC); they score 0. Methods that read node names can: `hmlc methods` lists them under 'new nodes'.
```

`hmlc.list_methods()` and `hmlc methods` show in the column *new nodes* which methods can score
a node that was added later.

Three things to know:

- A model keeps the taxonomy object you gave it, and `add_node` changes that object. Every
  model built on the same object sees the new node, and so do the members of a combination
  that were built on it. Pass `taxonomy.copy()` to keep models apart.
- A saved model stores its taxonomy with the added nodes. After `hmlc.load_model`, add further
  nodes with `model.taxonomy.add_node`. Do not edit `taxonomy.tsv` in the folder: `load_model`
  refuses a folder whose taxonomy changed.
- For the hierarchical GLiClass, a new child changes the label text of its parent, which lists
  its children. Predict again after adding nodes, and tune again when you have development
  documents for them.

## Measure it before you rely on it <a id="simulating-new-nodes"></a>

To see how well a method finds nodes it never saw, hide them during training and test with
the full taxonomy.

```python
hidden = ["AMJ"]
train = fresh.train.without_labels(hidden)
dev = fresh.dev.without_labels(hidden)

model = hmlc.load_model("name-match", fresh.taxonomy.without(hidden)).finetune(train, dev=dev)
model.taxonomy.add_node("AMJ", parent="AM", name="Jazz")
print(model.predict("A jazz trio recorded the album in a single afternoon.")[0].labels)
```

```text
('A', 'AM', 'AMJ')
```

`taxonomy.without(nodes)` removes the nodes and everything below them, and
`corpus.without_labels(nodes)` removes them from the labels. With a real dataset, evaluate the
result with `hmlc.evaluate(model, test, train=train)` and read the band of nodes without
training documents.
