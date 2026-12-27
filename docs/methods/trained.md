# Trained baselines

These methods train a BERT encoder with one output per node. They need labelled documents and learn
the frequent nodes well, but cannot score a node that had no training document or was added later.

```python
from hmlc import ConditionalBert, FlatBert, Hydra, LabelPrior

model = Hydra(taxonomy).finetune(train, dev=dev)
```

- **`FlatBert`** has one sigmoid per node; it is the reference of the paper's experiments.
- **`ConditionalBert`** predicts the probability of each node given its parent, as a sigmoid or,
  for single-path taxonomies, as a softmax over siblings with logit adjustment. The score of a node
  is the product along its path, so predictions are consistent.
- **`Hydra`** shares one encoder across one multilabel head per taxonomy level.
- **`LabelPrior`** ignores the text and gives every document the share of training documents of each
  node. It shows the score reachable without reading the document.

Training keeps the epoch with the best dev hF1 and stops early when it no longer improves. The epoch
cap follows the paper's runs: about 400,000 training examples in 10 to 20 epochs, and at least
32,000 examples, which means more epochs below 1,600 training documents (64 for 500). Set
`epochs` to choose the cap yourself.

## Comparing <a id="comparison-scope"></a>

Train the three encoders on the same split. To separate the effect of the encoder from the
effect of scoring siblings together, add the
[matched flat control](hierarchical-gliclass.md#the-matched-flat-control) of the hierarchical
GLiClass.

The encoder must be bidirectional, such as `bert-base-uncased`, and `max_length` must not
exceed the positions the encoder has.
