# Zero-shot methods

Zero-shot methods read the names of the nodes and need no training documents. Labelled documents
still help: about 200 of them tune the threshold.

```python
from hmlc import EmbeddingSimilarity, ZeroShotGLiClass

model = ZeroShotGLiClass(taxonomy).tune_threshold(dev)
model = EmbeddingSimilarity(taxonomy).tune_threshold(dev)
```

## ZeroShotGLiClass

GLiClass walks down the taxonomy and decides at every node which children apply, with the path of
each child as its label text. A node scores the product of the decisions along its path. It is the
walk of the hierarchical GLiClass without training, with the paths alone as label texts.

## EmbeddingSimilarity

Documents and the paths of the nodes are encoded with bge-m3. A node scores its cosine similarity to
the document, passed up the taxonomy, so that a parent scores at least as high as its best
descendant.

## Before tuning

Tune a zero-shot method before you use its labels. The threshold a method starts with is a
placeholder, and for `EmbeddingSimilarity` it accepts almost every node: untuned, a node scores
`(cosine + 1) / 2`, which is above 0.5 for every node with a positive cosine.

A model other than bge-m3 needs its own revision:
`EmbeddingSimilarity(taxonomy, model="intfloat/multilingual-e5-small", revision=None)`.

## Comparing <a id="comparison-scope"></a>

To see what training adds, predict with `HierarchicalGLiClass` before `finetune`: it uses the label
texts of the trained model. `ZeroShotGLiClass` uses the paths alone, so it also changes the
label text.
