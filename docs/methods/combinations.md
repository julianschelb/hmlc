# Combinations

```python
from hmlc import Fusion, Hybrid, Hydra, HierarchicalGLiClass, LLMTraversal, NameMatch

hybrid = Hybrid(taxonomy, trained=Hydra(taxonomy), zero_shot=LLMTraversal(taxonomy))
hybrid.finetune(train, dev=dev)
fusion = Fusion(taxonomy, members=[HierarchicalGLiClass(taxonomy), NameMatch(taxonomy)])
fusion.finetune(train, dev=dev)
```

- **`Hybrid`** takes the trained method's score for nodes with enough training documents and the
  zero-shot method's score for the rest. The number of training documents a node needs
  (`min_train_docs`, tau in the paper) and the zero-shot threshold are tuned on the development
  documents.
- **`Fusion`** fits a gradient-boosted model over the scores of several methods and the name match,
  monotone in every score, on the development documents.

## What to know <a id="comparison-scope"></a>

- Members may be fine-tuned already. The combination fine-tunes those that are not.
- `tune_threshold` on a combination does more than choose a threshold: `Hybrid` chooses which
  member scores which node, and `Fusion` learns its rule.
- `Fusion` learns its rule on the development documents. Members that were tuned on the same
  documents have seen them, so give the fusion development documents of its own.
- A combination scores a node added later only as far as its members do. Build the members on
  the taxonomy object of the combination, as above, so `model.taxonomy.add_node` reaches all of
  them. A member built on another taxonomy object keeps it. After `hmlc.load_model`, the members with
  an equal taxonomy share the object of the combination again.
- Compare a combination with its best single member on the same documents.
