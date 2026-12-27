"""Replace each strategy separately using the bundled taxonomy and no downloads."""

import shelver
from shelver.augmentation import Addition, augment
from shelver.explainability import Evidence, Span
from shelver.inference import replay
from shelver.methods.hierarchical_gliclass.items import build_items

data = shelver.load_example()
top = Addition(shelver.LabelledDocument("u", "A new theory of light.", {"S"}), origin="top")
view = augment(data.train, [top], held_out=[data.dev, data.test])
control = augment(data.train, duplicate=view.added, seed=13)
assert len(view.corpus) == len(control.corpus)


class WordScorer:
    """An inference-only lexical stand-in. The output is a rule score."""

    max_length = label_budget = 1024

    @property
    def model(self):
        return self

    def eval(self):
        return self

    def label_tokens(self, label):
        return len(label.split())

    def cut_texts(self, texts):
        return list(texts), [len(t.split()) for t in texts]

    def score(self, passes):
        return [
            [float(bool(set(t.lower().split()) & set(n.lower().split()))) for n in names]
            for t, _, names, _ in passes
        ]


def decode(tree, decisions, setting):
    """Expand at most one child, keeping the tuned path cutoff."""
    return replay(tree, decisions, setting["expand_threshold"], 1)


def sample(gold, tree, config, rng):
    """Remove wrong-parent sampling while retaining the configured loss mask."""
    return build_items(gold, tree, 0, rng, mask_loss=config.mask_loss)


def literal(text, node, prediction):
    """Locate a literal name. This diagnostic makes no causal claim."""
    name = prediction.taxonomy.name(node)
    start = text.find(name)
    spans = () if start < 0 else (Span(start, start + len(name), 1.0),)
    return Evidence("literal", spans, units="name match")


def classify(**options):
    return shelver.HierarchicalGLiClass(data.taxonomy, scorer=WordScorer(), **options).tune(
        data.dev
    )


text = "Quantum physics"
model = classify()
p = model.predict(text, trace=True)[0]
print(model.explain(text, node="SPQ", prediction=p, method=literal))
print(classify(decode=decode).predict(text)[0])
# Construction stays lazy. Fit this one on fully labelled data with a trainable scorer.
trainable = shelver.HierarchicalGLiClass(data.taxonomy, sampler=sample)
