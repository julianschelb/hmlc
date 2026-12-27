# Training and extensions

The hierarchical GLiClass is built from parts with small interfaces. You can replace one part
and keep the rest: the walk, the tuning, the traces, saving and evaluation stay the same, and
the classifier is not copied. This page first shows where each step lives, then replaces the
parts one by one. Everything on this page runs offline.

## A path through the implementation

All modules are under `hmlc.methods.hierarchical_gliclass` unless a full name is given.

| Step | Where | What it does |
|---|---|---|
| Label texts | `label_texts.LabelTexts` | The text the model reads for a node: its path and the names of its children |
| Chunks | `tree.ChunkTree` | Which children of a node are scored together in one pass |
| Training items | `items.build_items` | The decisions a training document teaches |
| Loss | `losses.bce` | Binary cross-entropy over the children of an item |
| Training loop | `training.train` | Epochs, batches, optimiser steps and restart points |
| Walk | `walk.walk` | Scores children level by level and records every decision |
| Replay | `walk.replay` | Path scores for one setting from recorded decisions |
| Decoders | `decoding` | Other rules from decisions to scores, and the normalisation |
| Tuning | `tuning.tune` | The best setting and threshold on development documents |
| Trace | `inspection.record` | The edges of a walk, for explanations |
| The method | `model.HierarchicalGLiClass` | Puts the parts together behind `finetune`, `tune_threshold` and `predict` |
| Shared interface | `hmlc.methods.base.Classifier` | Inputs, hold-out, thresholds, saving and loading for every method |

A prediction runs `Classifier.predict`, then the walk, the replay with the tuned setting, and
the threshold. A fine-tuning run goes through `Classifier.finetune`, then `training.train`, then
`tune_threshold`.

## Replace one part <a id="replace-one-component"></a>

The parts below are passed to the constructor of `HierarchicalGLiClass`.

| Argument | Replaces | Interface |
|---|---|---|
| `scorer=` | The decision model | An object with `score(passes)`, `cut_texts(texts)`, `label_tokens(text)`, `max_length`, `label_budget` and `model` |
| `decode=` | The rule from decisions to scores | A function of the tree, the decisions of one document and the setting |
| `sampler=` | The draw of training items | A function of the gold labels, the tree, the config and a random generator |
| `loss=` | The training loss | A function of logits, targets and mask |
| `encoder=` | The dense encoder of the relevance presets | An object with `encode(texts)` |

An explainer is passed to `explain(method=...)`, and an augmentation changes the training
documents before `finetune`.

### A scorer

A scorer returns one score between 0 and 1 for every label of every pass. This one has no
weights. It scores a label by the words it shares with the document.

```python
import re

import hmlc

--8<-- "examples/extensions.py:scorer"

data = hmlc.load_example()
model = hmlc.HierarchicalGLiClass(data.taxonomy, scorer=WordScorer(), progress=False)
model.tune_threshold(data.dev)
text = "Quantum physics"
prediction = model.predict(text, threshold=0.3, trace=True)[0]
print(prediction.labels)
```

```text
('S', 'SP', 'SPQ')
```

To train with a scorer of your own, it must also offer `logits(texts, labels)` with gradients, a
`device`, a trainable `model` and `save(folder)`. `hmlc.backbones.gliclass.GLiClassScorer` is the
built-in one.

### A decoder

A decoder turns the recorded decisions of one document into node scores. This one follows only
the best child of every node.

```python
from hmlc.inference import replay

--8<-- "examples/extensions.py:decoder"

narrow = hmlc.HierarchicalGLiClass(
    data.taxonomy, scorer=WordScorer(), decode=decode, progress=False
)
narrow.tune_threshold(data.dev)
both = "Physics and biology"
print(len(model.predict(both)[0].scores), "nodes scored,", len(narrow.predict(both)[0].scores), "with the decoder")
```

```text
8 nodes scored, 6 with the decoder
```

A model with a custom decoder cannot be saved, because a function is not stored in a model
folder. The built-in decoders are settings: `decoder="relative"` and `decoder="expected_hf1"`.

### An explainer

An explainer returns evidence of your own for one node, as spans of the original text.

```python
from hmlc.explainability import Evidence, Span

--8<-- "examples/extensions.py:explainer"

explanation = model.explain(text, node="SPQ", prediction=prediction, method=literal)
print(explanation.evidence.method, explanation.spans)
```

```text
literal (Span(start=0, end=15, effect=1.0),)
```

The decision, the edges and the rendering of the explanation stay the same.

### A sampler and a loss

A sampler returns the training items of an epoch. It must draw only from the random generator
it is given, so that a run can be planned and repeated. This one leaves out the wrong branches.

```python
import random

from hmlc.methods.hierarchical_gliclass.items import build_items
from hmlc.methods.hierarchical_gliclass.label_texts import LabelTexts
from hmlc.methods.hierarchical_gliclass.tree import ChunkTree

--8<-- "examples/extensions.py:sampler"

trainable = hmlc.HierarchicalGLiClass(data.taxonomy, sampler=sample)
tree = ChunkTree(data.taxonomy, LabelTexts(data.taxonomy, "static"), lambda label: len(label.split()), 1000)
gold = list(data.train.gold().values())
print(len(sample(gold, tree, trainable.config, random.Random(1))), "items without wrong branches")
print(len(build_items(gold, tree, 2, random.Random(1))), "items with two per document")
```

```text
44 items without wrong branches
72 items with two per document
```

An item is a tuple of the document index, the children scored together, their label tokens and
their targets. A loss is a function `(logits, targets, mask) -> loss`;
`hmlc.methods.hierarchical_gliclass.losses` holds the built-in ones.

A run with a custom sampler or loss cannot write restart points, and documents with partial
labels need the built-in sampler.

### An augmentation <a id="augment-a-training-split"></a>

`augment` builds a new training corpus from the original and your additions. It keeps a record
of every addition, and it refuses documents that also appear in a held-out split.

```python
from hmlc.augmentation import Addition, augment

addition = Addition(hmlc.LabelledDocument("u", "A new theory of light.", {"S"}), origin="top")
held_out = [data.dev, data.test]
plan = augment(data.train, [addition], held_out=held_out, dry_run=True)
print(plan.before, "nodes with training documents before,", plan.after, "after")

view = augment(data.train, [addition], held_out=held_out)
control = augment(data.train, duplicate=view.added, seed=13)
print(len(data.train), len(view.corpus), len(control.corpus))
print(view.records[0].origin, view.records[0].rejection, view.corpus["u"].observed_depth)
```

```text
13 nodes with training documents before, 13 after
14 15 15
top None 1
```

- `origin="top"` marks labels that are complete on the first level only. The document is
  trained with `observed_depth=1`, so nothing below level 1 counts as a negative.
- `origin="pseudo"` marks labels predicted by a model. Name the model as `producer`, its
  `revision` and a `confidence`; additions below `minimum` are rejected.
- `origin="synthetic"` marks generated texts. Name the generator as `producer`. A text
  generated from the true labels of a document must carry `privileged=True` and is rejected
  unless you allow it.
- `duplicate=n` draws `n` original documents again. Compare an augmentation with this control
  of equal size, since more training steps alone can change a result.

Pass every held-out split, and a `groups` mapping from document ids to a shared source, such as
editions of one work. Exact text checks cannot find paraphrases. Train with
`model.finetune(view.corpus, dev=data.dev)`: an augmented corpus needs a separate development set,
and only the hierarchical GLiClass trains on documents with an observed depth. HMLC generates
nothing itself.

## Restart points <a id="training-state"></a>

<!-- not run: downloads the model weights -->
```python
options = dict(preset="paper-full-v1", seed=13, checkpoint="run.pt")
model = hmlc.HierarchicalGLiClass(data.taxonomy, **options)
model.finetune(data.train, dev=data.dev)
# After an interruption: the same options with resume=True.
```

With `checkpoint=`, training writes a restart point after every optimiser step: the weights,
the optimiser, the schedule, the counters and the random streams. Each one replaces the last.
The file is about three times the size of the weights, because the optimiser keeps two values
per weight, so plan for the time each write takes with a large model. `resume=True` continues
a run with the same ordered documents, settings, scorer and device, and refuses any other
before training starts. A finished model is saved separately with `model.save`.

A training run that fails, runs out of memory or is interrupted leaves a model that refuses to
predict and to be saved. Its weights are those of the broken run, and a second `finetune` on
the same model would continue from them. Resume the run from its restart point, or build a new
model and fine-tune that. A run that is interrupted later, while it tunes the threshold,
leaves a trained model without tuned settings: call `tune_threshold` on it.

To start from earlier training, fine-tune and save a hierarchical GLiClass on another
taxonomy, then pass the `model/` subfolder of the saved folder as `model=` to `load_model`. The
encoder and the tokenizer transfer. The thresholds and the nodes do not: fine-tune again.

A subclass of a method overrides `finetune` and `tune_threshold`. An override of the earlier
names `fit` and `tune` is not called by HMLC, and defining one warns.

## Experimental parts <a id="experimental-contextual-messages"></a>

`hmlc.experimental` holds parts that may change or go without notice. `message_model` builds a
hierarchical GLiClass with a small adapter that passes a state from the parent decision to the
decisions below it (`arm="parent"`), and a control without that state (`arm="local"`). Compare
both on the same documents, seed and budget. The evidence for a gain is mixed.
