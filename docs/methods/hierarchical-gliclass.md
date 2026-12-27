# Hierarchical GLiClass

One model scores a document against sibling labels, starting at the implicit root.
The model sees the name of each candidate, so it can consider a node without any examples.
Start with the [CPU tutorial](../getting-started.md).
The versioned recipe uses GLiClass alone. It never prompts an LLM.

## Decisions and training

The main recipe starts from the pinned English Large checkpoint.
Use `language="multi"` for the multilingual family and specify a revision for a custom Hub ID.
A label contains its full path. Inner nodes append up to 20 words of child names in ID order.
A pass holds at most 32 candidates and 1,024 tokens including the document.
The chunker reserves 256 document tokens when partitioning static labels.
The same scorer handles every level. The [trace](../decisions.md) records the actual visible prefix.

During training each document contributes the root decision, the children of gold inner nodes
and up to two sampled wrong parents. Binary cross-entropy excludes padding.
`mask_loss=True` omits nodes without any positive training documents from this loss.
`mask_parents=True` omits unsupported parents from the wrong-branch draw.
These switches are independent. Set each explicitly when matching a particular split.
An observed ancestor alone cannot justify negative targets below its observation depth.

The full recipe uses all sampled items. It trains for three epochs up to 2,000 documents
and one above that size. The default AdamW peak rate is 0.00001.
Choose a rate on development data for the target language and training size.
A small multilingual pilot cannot determine a full-data setting.
`model.budget["plans"]` and `model.history` show sampled and retained items, documents,
microbatches and optimiser updates. See [training controls](../extensions.md).

## Decoding the same weights

A child scores its parent's path score times its local sigmoid.
At each expanded node the walk visits at most `k` children whose products reach `t`.
Ties break by node ID. Unvisited nodes have no observed local probability.
Bottom-up flow first raises each parent to at least a fraction of its best raised child
in the loose walk. Replay then computes path products. Each decoder tunes the expansion
threshold, child limit, optional per-document normalisation and final threshold on development data.

```python
from shelver.evaluation import cross_fit

# Start from an already trained top-down model. Keep a separate calibration set if needed.
top_down = cross_fit(model, data.dev)
model.tune(data.dev, bottom_up=(0.6, 0.8, 1.0))
flow = cross_fit(model, data.dev)
print(flow.report.compare(top_down.report, seed=13))
```

This comparison fixes the weights. Every held document uses settings chosen on the other fold.
Specify the deployment decoder in advance. Keep final evaluation separate.
A natural zero-support node has no positive training record in the draw.
A withheld node is deliberately excluded. A new node is inserted after fitting.
All three can compete when the walk reaches their parent.
Adding a child can change its parent's description. Recompute the trace and review tuning.

## Presets and controls

| Choice | What changes |
|---|---|
| `paper-full-v1`, current `recommended` | Static descriptions, both masks, uncapped training, top-down products |
| `paper-full-v1-bottom-up` | Same training, flow weights 0.6, 0.8 and 1 for tuning |
| `matched-zero-shot` | Same static setup. Predict or tune without training |
| `matched-names` | Use the node name alone in training and prediction |
| `paper`, `default`, `paper-bottom-up` | Historical unmasked settings and a 400,000 item cap above 2,000 documents |
| `legacy-recommended`, `relevance-2-bottom-up` | Historical two-level relevance descriptions and flow |
| `relevance-1`, `relevance-2` | Select descendants by document similarity. Compare against fixed and random orders |
| `relevance-1-bottom-up`, `relevance-2-entry-points`, `relevance-2-direct` | Flow, extra decisions along retrieved paths, or direct scores on retrieved nodes |
| `random-walks` | Random descriptions, five walks averaged |
| `rank-loss`, `logit-adjustment` | Retrain with pairwise sibling comparisons or a conditional prior offset |
| `zero-shot` | Path labels without child descriptions |

Use `decoder="relative"` or `decoder="expected_hf1"` for alternative replays.
`HierarchicalGLiClass.ensemble([m1, m2]).tune(dev)` averages path scores over fitted members.
An unfitted model loads its backbone at the first call that needs scores.
Large has about 439 million parameters. Base and Edge have about 187 million and 32 million.
Relevance, entry points and direct retrieval also need the dense encoder.
A GPU helps on large corpora. The small CPU tutorial runs with Edge.

## Matched flat GLiClass

`shelver.FlatGLiClass(taxonomy, preset="rich")` uses the same descriptions as the main walk.
Its default `"names"` pairs with `matched-names`. The existing `"flat"` method is FlatBert.
Flat GLiClass trains on every chunk containing a positive node.
For each document it takes as many passes as the corresponding hierarchical draw.
With R slots left and N negative chunks, the probability of including a particular negative
chunk is min(1, R/N) for N greater than zero. Shuffled cycles fill remaining slots.
With no negative chunks it repeats positives. An impossible positive budget raises an error.
Every chunk is scored during prediction before the output cap. There is no walk.
The model thresholds independent sigmoids and adds ancestors afterwards.
This is an experimental control. Equal pass counts can still have different token costs.
