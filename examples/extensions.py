"""Replace one part of the hierarchical GLiClass at a time, offline.

1. A scorer: a stand-in decision model that scores labels by shared words.
2. A decoder: turn recorded decisions into node scores with a rule of your own.
3. An explainer: return evidence of your own for one node.
4. A sampler: change which training items a document gives.
5. An augmentation: add a document with top-level labels and build a control of equal size.

Every part is passed to the constructor; the classifier itself is not copied. The scorer here has
no weights, so the script needs no download. Its scores are a toy rule, not a model.

Usage:
    python examples/extensions.py
"""

import re

import hmlc
from hmlc.augmentation import Addition, augment
from hmlc.explainability import Evidence, Span
from hmlc.inference import replay
from hmlc.methods.hierarchical_gliclass.items import build_items

data = hmlc.load_example()


# --8<-- [start:scorer]
def words(text):
    return set(re.findall(r"[a-z]+", text.lower()))


class WordScorer:
    """A stand-in for GLiClass: a label scores by the words it shares with the document.

    A label whose own name shares a word scores 0.9, one whose listed children do scores 0.6,
    and any other 0.02.
    """

    max_length = label_budget = 1024

    @property
    def model(self):
        return self  # the walk switches the model to evaluation mode

    def eval(self):
        return self

    def label_tokens(self, label):
        return len(label.split())

    def cut_texts(self, texts):
        return list(texts), [len(text.split()) for text in texts]

    def score(self, passes):
        rows = []
        for text, _, labels, _ in passes:
            row = []
            for label in labels:
                name, _, children = label.split(" > ")[-1].partition(" (")
                if words(text) & words(name):
                    row.append(0.9)
                elif words(text) & words(children):
                    row.append(0.6)
                else:
                    row.append(0.02)
            rows.append(row)
        return rows


# --8<-- [end:scorer]


# --8<-- [start:decoder]
def decode(tree, decisions, setting):
    """Follow only the best child of every node, with the tuned expand threshold."""
    return replay(tree, decisions, setting["expand_threshold"], 1)


# --8<-- [end:decoder]


# --8<-- [start:explainer]
def literal(text, node, prediction):
    """Mark the name of the node where the text spells it out. This makes no causal claim."""
    name = prediction.taxonomy.name(node)
    start = text.find(name)
    spans = () if start < 0 else (Span(start, start + len(name), 1.0),)
    return Evidence("literal", spans, units="name match")


# --8<-- [end:explainer]


# --8<-- [start:sampler]
def sample(gold, tree, config, rng):
    """The built-in items without wrong branches, keeping the configured loss mask."""
    return build_items(gold, tree, 0, rng, mask_loss=config.mask_loss)


# --8<-- [end:sampler]


def classify(**options):
    model = hmlc.HierarchicalGLiClass(data.taxonomy, scorer=WordScorer(), **options)
    return model.tune_threshold(data.dev)


# 1. The scorer replaces the decision model; the walk, the tuning and the trace stay the same.
text = "Quantum physics"
model = classify()
prediction = model.predict(text, threshold=0.3, trace=True)[0]
print(prediction)

# 2. A decoder replaces the rule that turns decisions into scores.
both = "Physics and biology"
wide = model.predict(both, threshold=0.3)[0]
narrow = classify(decode=decode).predict(both, threshold=0.3)[0]
print(len(wide.scores), "scored nodes with the built-in rule,", len(narrow.scores), "with this one")

# 3. An explainer replaces the evidence of an explanation.
print(model.explain(text, node="SPQ", prediction=prediction, method=literal))

# 4. A sampler replaces the draw of training items. The constructor stays lazy: fine-tuning
#    this model needs a trainable scorer, such as the built-in GLiClass.
trainable = hmlc.HierarchicalGLiClass(data.taxonomy, sampler=sample)

# 5. An augmentation adds documents before training, with a control of equal size.
top = Addition(hmlc.LabelledDocument("u", "A new theory of light.", {"S"}), origin="top")
view = augment(data.train, [top], held_out=[data.dev, data.test])
control = augment(data.train, duplicate=view.added, seed=13)
assert len(view.corpus) == len(control.corpus) == len(data.train) + 1
print(view.records[0].origin, "->", view.corpus["u"].observed_depth)
