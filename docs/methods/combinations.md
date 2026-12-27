# Combinations

```python
from shelver import Fusion, Hybrid, Hydra, HierarchicalGLiClass, LLMTraversal, NameMatch

hybrid = Hybrid(taxonomy, trained=Hydra(taxonomy), zero_shot=LLMTraversal(taxonomy))
hybrid.fit(train, dev=dev)
fusion = Fusion(taxonomy, members=[HierarchicalGLiClass(taxonomy), NameMatch(taxonomy)])
fusion.fit(train, dev=dev)
```

- **`Hybrid`** takes the trained method's score for nodes with enough training documents and the
  zero-shot method's score for the rest. The number of training documents a node needs
  (`min_train_docs`, tau in the paper) and the zero-shot threshold are tuned on the development
  documents.
- **`Fusion`** fits a gradient-boosted model over the scores of several methods and the name match,
  monotone in every score, on the development documents.

## Comparison scope

Use pre-fitted members with their own tuning split. Set aside disjoint documents to fit the fusion rule. Check the coverage of each member before adding nodes.
