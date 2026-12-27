# The hierarchical GLiClass <a id="hierarchical-gliclass"></a>

GLiClass is a model that reads a document together with a list of label texts and returns one
score per label. The hierarchical GLiClass keeps that model and uses it to walk down the
taxonomy: at each node it asks which children apply. One model serves every level, and because
it reads the names of the nodes, it can score a node that has no training documents at all.
The method uses GLiClass alone. It never prompts an LLM.

This page follows one document through a prediction and one training document through an
update. Both parts run offline with a small stand-in for the model, so the numbers are easy to
check by hand. The last part trains the real model.

## One document through the walk

The stand-in scores a label by the words it shares with the document: 0.9 if the name of the
node shares a word, 0.6 if one of the listed children does, and 0.02 otherwise. It is a toy
rule with the interface of the real model.

```python
import re

import hmlc

--8<-- "examples/extensions.py:scorer"

data = hmlc.load_example()
taxonomy = data.taxonomy
model = hmlc.HierarchicalGLiClass(taxonomy, scorer=WordScorer(), progress=False)
model.tune_threshold(data.dev)
```

**Label texts.** The model never sees a node id. It sees a label text: the path of the node and,
for an inner node, the names of its children. A decision near the top therefore sees what lies
below it.

```python
from hmlc.methods.hierarchical_gliclass.label_texts import LabelTexts

texts = LabelTexts(taxonomy, "static")
for node in ("S", "SP", "SPQ"):
    print(node, "->", texts.text("any document", node))
```

```text
S -> Science (Biology; Mathematics; Physics)
SP -> Science > Physics (Astrophysics; Quantum physics)
SPQ -> Science > Physics > Quantum physics
```

**The walk.** The walk starts at the root and scores its children in one pass. The score of a
child among its siblings is its *decision*. The *path score* of a node is the product of the
decisions along its path, so a node never scores above its parent. A child is expanded, which
means its own children are scored, if its path score reaches the expand threshold and it is
among the best few children of its parent.

```python
text = "Quantum physics"
prediction = model.predict(text, threshold=0.3, trace=True)[0]
print(prediction)
```

```text
Prediction('1', 3 labels at threshold 0.3)
  + 0.60  S    Science
  + 0.54  SP   Science > Physics
  + 0.49  SPQ  Science > Physics > Quantum physics
    0.02  A    Arts
    0.01  SB   Science > Biology
```

*Science* scores 0.6, because its label text lists *Physics*. *Physics* scores 0.9 among the
children of *Science*, which gives the path score 0.6 × 0.9 = 0.54. *Quantum physics* scores 0.9
among the children of *Physics*: 0.54 × 0.9 = 0.486. The three nodes reach the threshold of 0.3
and become the labels.

**Why a node is not predicted.** The trace records every decision, so an explanation can tell
three cases apart.

```python
decision = model.explain(text, node="SPQ", prediction=prediction)
print(decision.why_not("SPA").reason)
print(decision.why_not("AMJ").reason)
```

```text
Path products, expansion at 0.05, at most 3 children. Below the decision threshold.
Path products, expansion at 0.05, at most 3 children. Blocked at A (below expansion threshold 0.05). Branch never visited.
```

*Astrophysics* was scored and lies below the threshold. *Jazz* was never scored: the walk stopped
at *Arts*, whose path score of 0.02 lies below the expand threshold of 0.05. A node that was
never scored is not evidence against it. [Inspect a decision](../decisions.md) reads these
records in full.

**Tuning.** `tune_threshold` walks the development documents once with the loosest setting and records
every decision. It then replays the walk for every combination of expand threshold and child
limit, with and without dividing the scores of a document by its best score, and keeps the
combination and the decision threshold with the best hF1 on the development documents.

```python
print(model.settings)
```

```text
{'expand_threshold': 0.05, 'max_children': 3, 'bottom_up': 0.0, 'per_doc_norm': False, 'threshold': 0.0001, 'dev_hf1': 0.4, 'passes_per_doc': 1.0}
```

The toy rule separates the example documents poorly, so tuning settles on a very low decision
threshold. That is why the prediction above passed `threshold=0.3` by hand.

## One training document through an update <a id="decisions-and-training"></a>

Training teaches the model the decisions of the walk. A training *item* pairs a document with
the children of one node. A document gives one item for the root, one for each of its gold nodes
that has children, and up to two for wrong branches: inner nodes next to its path that are not
gold. The last kind teaches the model to reject every child of a wrong branch.

```python
import random

from hmlc.methods.hierarchical_gliclass.items import build_items
from hmlc.methods.hierarchical_gliclass.tree import ChunkTree

tree = ChunkTree(taxonomy, texts, label_tokens=lambda label: len(label.split()), label_budget=1000)
gold = list(data.train.gold().values())
items = build_items(gold, tree, 2, random.Random(1), mask_loss=True, mask_parents=True)

print(data.train[0].id, sorted(data.train[0].labels))
for document, children, _, targets in items:
    if document == 0:
        print(children, targets)
```

```text
t01 ['S', 'SM', 'SMN']
['S', 'A'] [1.0, 0.0]
['SM', 'SP', 'SB'] [1.0, 0.0, 0.0]
['SMN', 'SMG'] [1.0, 0.0]
['SPQ', 'SPA'] [0.0, None]
['SBG'] [0.0]
```

The first three items follow the gold path of the document: *Science* among the top level,
*Mathematics* among the children of *Science*, *Number theory* among the children of
*Mathematics*. The last two are the wrong branches *Physics* and *Biology*, where every target
is 0. *Astrophysics* has no target at all (`None`): no training document carries it, and with
`mask_loss` the model is not taught to reject a node it has never seen. It still scores that
node at prediction.

**The loss.** The items of a batch become three tensors of the shape (items, widest group of
children): the targets, a mask that is 0 on padding and on children without a target, and an
optional adjustment of the logits. The loss is the binary cross-entropy over the unmasked
children.

```python
from hmlc.methods.hierarchical_gliclass.training import batch_tensors

first_two = [item for item in items if item[0] == 0][:2]
targets, mask, _ = batch_tensors(first_two, 3, model.config, None, "cpu")
print(targets.tolist())
print(mask.tolist())
```

```text
[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
[[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]]
```

**The update.** Batches are grouped into optimiser steps. With 4 items per batch and 2 batches
per step, 9 items give two steps. Each batch is weighted by its share of its group, so the last,
short group still updates once with the mean over its real items.

```python
from hmlc.training import batches

for first, last, weight, completes_update in batches(9, batch_size=4, accum=2):
    print(f"items {first} to {last - 1}: weight {weight}, update {completes_update}")
```

```text
items 0 to 3: weight 0.5, update False
items 4 to 7: weight 0.5, update True
items 8 to 8: weight 1.0, update True
```

After the last batch of a group, the gradient is clipped to norm 1, AdamW takes a step, and the
learning rate moves along its schedule: a linear warmup over the first 6% of all steps, times a
linear decay to 0.

**The budget.** Before training starts, the items of every epoch are drawn once to count the
steps. The model keeps the plan and the record of each epoch.

```python
from hmlc.methods.hierarchical_gliclass.training import epoch_budget

budget = epoch_budget(model.config, gold, tree, rng=random.Random(1))
print({key: budget[key] for key in ("epochs", "items_per_epoch", "steps")})
```

```text
{'epochs': 3, 'items_per_epoch': 72, 'steps': 27}
```

After a real `finetune`, the same numbers are in `model.budget`, and `model.history` holds one record
per epoch with its training loss.

## Fine-tune the real model

<!-- not run: downloads the Edge weights -->
```python
model = hmlc.load_model("hierarchical-gliclass", taxonomy, model="edge", device="cpu", epochs=1)
model.finetune(data.train, dev=data.dev)
print(model.evaluate(data.test))
model.save("my-model/")
```

| Question | Answer |
|---|---|
| Which weights? | `model="large"` (the default, about 439 million parameters), `"base"` (187 million) or `"edge"` (32 million), each at a pinned revision. `language="multi"` selects the multilingual family. |
| When are they downloaded? | At the first call that needs scores: `finetune`, `tune_threshold` or `predict`. The constructor loads nothing. Later runs use the Hugging Face cache. Set `HF_HUB_OFFLINE=1` to forbid downloads. |
| Which hardware? | Edge trains on a CPU for a tutorial. Large needs a GPU for real data. `device="auto"` uses a GPU if there is one. |
| How long does it train? | 3 epochs up to 2,000 training documents and 1 above, unless you set `epochs`. |
| What changes the budget? | `epochs`, `batch_size`, `grad_accum`, `negatives` (wrong branches per document) and `max_items` (a cap on the items of an epoch above `small_data` documents; 0 means no cap). |
| What does a model start from? | `HierarchicalGLiClass(taxonomy)` uses the preset `recommended`, which is `paper-full-v1`. Name a versioned preset to keep a study fixed. |
| What if training stops? | A fit that fails or is interrupted while it trains leaves a model that cannot predict or be saved. Build a new model, or pass `checkpoint="run.pt"` to write a restart point after every update and `resume=True` to continue. See [Training and extensions](../extensions.md). |

Without training documents, `model.tune_threshold(dev)` tunes the pretrained model, which then works as
a zero-shot classifier with the same label texts.

Choose the learning rate on development data for your language and training size. The default
peak rate of AdamW is 0.00001.

## Decoding the same weights

Decoding turns recorded decisions into node scores. It needs no retraining, so you can compare
decoders on one trained model.

- **Top-down products** are the default: the path scores described above. Ties are broken by
  node id.
- **The bottom-up flow** first raises a parent to at least a fraction of its best child, from the
  deepest level up, and then computes the path scores. A strong signal deep in the tree can so
  reopen a branch that a weak decision near the top would have closed. Tune it with
  `model.tune_threshold(dev, bottom_up=(0.6, 0.8, 1.0))`.
- `decoder="relative"` raises a child that scores close to its best sibling, and
  `decoder="expected_hf1"` picks the set of nodes with the best expected hF1 per document.

Compare two decoders on documents that neither was tuned on:

<!-- not run: needs a trained model -->
```python
from hmlc.evaluation import cross_fit

top_down = cross_fit(model, data.dev)
model.tune_threshold(data.dev, bottom_up=(0.6, 0.8, 1.0))
flow = cross_fit(model, data.dev)
print(flow.report.compare(top_down.report, seed=13))
```

`cross_fit` splits the development documents into two folds and evaluates each fold with the
settings chosen on the other. Decide which decoder you will use before you look at the test
documents.

## Presets <a id="presets-and-controls"></a>

A preset is a named group of settings. `HierarchicalGLiClass(taxonomy, preset="...")` starts from
one, and keywords change single settings.

| Preset | What it sets |
|---|---|
| `paper-full-v1`, also `recommended` | Children in the label texts, both masks, no item cap, top-down products |
| `paper-full-v1-bottom-up` | The same training, with the bottom-up weights 0.6, 0.8 and 1 offered to tuning |
| `matched-zero-shot` | The same label texts, for prediction or tuning without training |
| `matched-names` | The bare node name as label text, in training and prediction |
| `paper`, `default`, `paper-bottom-up` | The earlier settings: no masks and a cap of 400,000 items above 2,000 documents |
| `legacy-recommended`, `relevance-2-bottom-up` | The earlier recommendation: children and grandchildren chosen by similarity to the document, with the bottom-up flow |
| `relevance-1`, `relevance-2` | Descendants chosen by similarity to the document |
| `relevance-1-bottom-up`, `relevance-2-entry-points`, `relevance-2-direct` | With the flow, with extra decisions along retrieved paths, or with direct scores on retrieved nodes |
| `random-walks` | Children in random order, five walks averaged |
| `rank-loss`, `logit-adjustment` | Training with a pairwise loss among siblings, or with a prior added to the logits |
| `zero-shot` | Paths without children as label texts |

The presets with relevance, entry points or direct scores also load a dense encoder (bge-m3).
`HierarchicalGLiClass.ensemble([first, second]).tune_threshold(dev)` averages the path scores of several
trained models.

Three kinds of nodes have no training documents, and all three can be scored once the walk
reaches their parent: a node that happens to have none in the training documents, a node that
was hidden on purpose, and a node that was added after training. Adding a child changes the
label text of its parent, so predict again and review the tuning after you add nodes.

## The matched flat control <a id="matched-flat-gliclass"></a>

`hmlc.FlatGLiClass(taxonomy)` answers one question: what does the walk add? It trains the same
model on the same documents with the same number of passes per document, and scores every node
directly, without a walk and without path products. The preset `names` uses bare node names and
pairs with `matched-names`; the preset `rich` uses the label texts of the walk and pairs with
`paper-full-v1`. It is a control for experiments. The method `flat` is another one: a BERT
encoder with one output per node.
