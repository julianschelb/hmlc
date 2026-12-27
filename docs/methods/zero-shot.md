# Zero-Shot Methods

Zero-shot methods read the names of the nodes and need no training documents. Labelled documents
still help: about 200 of them tune the threshold.

```python
from shelver import EmbeddingSimilarity, ZeroShotGLiClass

model = ZeroShotGLiClass(taxonomy).tune(dev)
model = EmbeddingSimilarity(taxonomy).tune(dev)
```

## ZeroShotGLiClass

GLiClass walks down the taxonomy and decides at every node which children apply, with the path of
each child as its label text. A node scores the product of the decisions along its path. It is the
hierarchical GLiClass without training.

## EmbeddingSimilarity

Documents and the paths of the nodes are encoded with bge-m3. A node scores its cosine similarity to
the document, passed up the taxonomy, so that a parent scores at least as high as its best
descendant.

## Comparison scope

For a matched starting point, predict with `HierarchicalGLiClass` before training. It uses the same descriptions as the trained model. The path-only variant changes the label text.
