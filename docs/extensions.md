# Training and extensions

## Augment a training split

```python
import shelver
from shelver.augmentation import Addition, augment

data = shelver.load_example()
item = Addition(shelver.LabelledDocument("u", "A new theory of light.", {"S"}), origin="top")
held = [data.dev, data.test]
preview = augment(data.train, [item], held_out=held, dry_run=True)
print(preview.before, preview.after, preview.rejected)
view = augment(data.train, [item], held_out=held)
control = augment(data.train, duplicate=view.added, seed=13)
print(view.records)
```

`before` and `after` count nodes with positive support. `added` counts accepted additions.
Inspect the records for parent ID, group, origin, source split, transformation, seed, confidence,
producer, revision and rejection. A dry run keeps the original corpus.
Pass every held-out split and a `groups` mapping from document IDs to shared sources.
Use stable IDs and group related versions before splitting. Exact text checks cannot identify paraphrases.

Train with `model.fit(view.corpus, dev=data.dev)`.
Top-level labels are complete at level one only. Deeper labels remain unknown.
Only hierarchical GLiClass with its built-in sampler supports this training view.
For `origin="pseudo"` supply the frozen teacher as `producer` and its `revision`,
a confidence and an explicit acceptance minimum. For `origin="synthetic"` provide the generator
and any available revision. Flag examples conditioned on privileged gold labels as `privileged=True`.
They require explicit opt-in. Generation and teacher inference are outside the library.
Measure against equal-volume duplication on the same draw. Synthetic results can go either way.

## Training state

```python
options = dict(preset="paper-full-v1", seed=13, checkpoint="run.pt")
model = shelver.HierarchicalGLiClass(data.taxonomy, **options)
model.fit(data.train, dev=data.dev)
# After an interruption, construct a new model with the same options and resume=True.
```

The trainer plans each epoch with a copy of the actual random stream.
An optional `max_items` cap above `small_data` keeps at least one sampled item per document
or raises an error. Zero disables it. The final partial update weights each microbatch by
its item count in that group. Gradient clipping, optimiser and schedule each advance once.
Nonfinite loss, out-of-memory errors and interruption stop the fit.
Restart files are optional and can be large. Each completed update replaces the previous snapshot.
Resume uses the same ordered data, settings, scorer type, device and plan.
The snapshot holds model and optimiser state, schedule, counters and random streams.
Use built-in sampling and losses for restart. Save the finished model separately.

To initialise from compatible prior training, fit and save a GLiClass model on a permitted
source taxonomy. Pass the resulting local `model/` subfolder as the new constructor's `model`
argument. Fit and tune afresh on the target taxonomy. Keep source and evaluation documents apart.
The encoder and tokenizer transfer. The old thresholds and class inventory stay behind.

## Replace one component

The example uses a deterministic word-overlap scorer to demonstrate the protocol.
It has no trainable weights. Keep the built-in backbone for the sampler example.
A custom training scorer must implement differentiable `logits` and expose a trainable module.
A decoder receives the tree, local decisions and one candidate setting.
A custom explainer receives original text, target and traced prediction.
Returning signed spans with source offsets allows the same rendering and export.
Use `augment` or your own transformation before calling `fit`.
Custom decoders cannot be serialised.

```python
--8<-- "examples/extensions.py"
```

## Experimental contextual messages

```python
from shelver.experimental import message_model

parent = message_model(data.taxonomy, arm="parent", model="edge", seed=13)
local = message_model(data.taxonomy, arm="local", model="edge", seed=13)
```

Both models start with zero residuals and leave root decisions unchanged.
Both compute a detached extra sibling competition during training.
The parent variant uses the contextual embedding of the parent from that competition.
The local control uses the current document state. During inference the walk caches the actual
visited parent by document and node. These models require static descriptions.
Use the same data, optimiser, seed and decoding to compare them.
Small CPU checks establish the mechanics. The evidence for a quality gain is mixed.
