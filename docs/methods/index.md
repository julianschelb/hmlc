# Methods

Every method in HMLC has the same interface: `fit`, `tune`, `predict`, `predict_scores`,
`explain`, `evaluate`, `save` and `load`. Each one has a config whose fields are its settings,
and every field is also a keyword of the constructor.

```python
import hmlc

data = hmlc.load_example()
model = hmlc.LabelPrior(data.taxonomy, seed=3)   # settings as keywords
model.fit(data.train, dev=data.dev)              # train, then tune the threshold on dev
model.tune(data.dev)                             # tune again, for example on new documents
print(model)
```

| Family | Methods | Page |
|---|---|---|
| GLiClass | `HierarchicalGLiClass`, `FlatGLiClass`, `HierarchicalGLiClassEnsemble` | [The hierarchical GLiClass](hierarchical-gliclass.md) |
| Zero-shot | `ZeroShotGLiClass`, `EmbeddingSimilarity` | [Zero-shot methods](zero-shot.md) |
| LLMs | `LLMTraversal`, `LLMRetrievalTraversal`, `LLMAgent` | [LLM methods](llm.md) |
| Trained baselines | `FlatBert`, `ConditionalBert`, `Hydra`, `LabelPrior` | [Trained baselines](trained.md) |
| Lexical | `NameMatch`, `Annif` | [Lexical methods](lexical.md) |
| Combinations | `Hybrid`, `Fusion` | [Combinations](combinations.md) |
| Out of process | `MatchXML`, `UniDEC`, `HiLL`, `Radar` | [Own environments](external.md) |

[Choose and train a model](../choosing-a-method.md) says which method suits which situation.
