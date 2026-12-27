# Growing Taxonomies

A classification grows: new subjects, new patent groups, new categories. HMLC lets you add a node
to the taxonomy of a trained model.

```python
model = hmlc.load("my-model/")
model.taxonomy.add_node("SPC", parent="SP", name="Cosmology")
model.predict(["The expansion of the early universe."])
```

Methods that read node names score the new node at once, without retraining: the hierarchical
GLiClass, the zero-shot methods, the LLM methods and the name match. Methods with one trained output
per node (`FlatBert`, `ConditionalBert`, `Hydra`, `Annif`, `LabelPrior`) score it 0 and warn once.
`hmlc methods` lists which methods can.

A saved model stores its taxonomy, including the added nodes.

## Simulating New Nodes

To measure how well a method finds nodes it never saw, hide them in training:

```python
hidden = ["SPA", "AMJ"]
model = HierarchicalGLiClass(taxonomy.without(hidden))
model.fit(train.without_labels(hidden), dev=dev.without_labels(hidden))
model.taxonomy = taxonomy                      # test with the full taxonomy
report = hmlc.evaluate(model, test, train=train)
```
