# calibration/walk.py
"""Choose a raw confidence function on held-out documents before auditing another pool.

Every child visited by the permissive walk contributes a pair, including scored zeros.
Replaying all visited edges without additional pruning gives a common candidate inventory
across bottom-up weights. The classifier's tuned labels and thresholds are unaffected.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from hmlc.calibration.policy import AcceptancePolicy, Audit, Judge
from hmlc.corpus import Corpus
from hmlc.errors import ConfigError
from hmlc.inference import Trace
from hmlc.predictions import Predictions
from hmlc.preprocessing import as_corpus

if TYPE_CHECKING:
    from hmlc.methods.hierarchical_gliclass import HierarchicalGLiClass


def _scores(
    model: HierarchicalGLiClass, corpus: Corpus, weights: tuple[float, ...]
) -> list[Predictions]:
    from hmlc.methods.hierarchical_gliclass.tree import ChunkTree
    from hmlc.methods.hierarchical_gliclass.walk import replay

    decisions = model.decisions(corpus)
    tree = ChunkTree(model.taxonomy)
    return [
        Predictions(
            corpus.ids,
            [replay(tree, d, 0, len(model.taxonomy), w) for d in decisions],
            taxonomy=model.taxonomy,
        )
        for w in weights
    ]


def _risk(predictions: Predictions, gold: dict[str, frozenset[str]]) -> int:
    """Sum cumulative errors over coverage, with the same denominator for every setting."""
    pairs = [
        (p.scores[node], node not in gold[p.id]) for p in predictions for node in sorted(p.scores)
    ]
    pairs.sort(key=lambda pair: -pair[0])
    return sum(len(pairs) - rank for rank, (_, wrong) in enumerate(pairs) if wrong)


@dataclass(frozen=True)
class WalkCalibration:
    """Design-selected bottom-up weight and policy bound to one fitted scorer.

    Attributes:
        weight: The bottom-up weight chosen on the calibration documents, among 0, 0.6, 0.8
            and 1; the smallest wins a tie.
        policy: The acceptance policy fitted on the path scores under that weight.
    """

    weight: float
    policy: AcceptancePolicy
    _model: HierarchicalGLiClass = field(repr=False)
    _identity: tuple[object, ...] = field(repr=False)

    @classmethod
    def fit(cls, model: HierarchicalGLiClass, design: Corpus, **options: Any) -> WalkCalibration:
        """Fit using only calibration labels and training frequencies."""
        if (
            model.info.name != "hierarchical-gliclass"
            or model.label_counts is None
            or model.config.walks != 1
            or model.config.direct
            or model.config.entry_points
        ):
            raise ConfigError("Choose a single fitted hierarchical walk without extra views.")
        design = as_corpus(design, taxonomy=model.taxonomy, labelled=True, what="calibration set")
        weights = (0.0, 0.6, 0.8, 1.0)
        alternatives = _scores(model, design, weights)
        gold = design.gold()
        best = min(range(len(weights)), key=lambda i: _risk(alternatives[i], gold))
        policy = AcceptancePolicy.fit(
            alternatives[best], design, counts=model.label_counts, **options
        )
        return cls(weights[best], policy, model, Trace.key(model))

    def apply(self, pool: Corpus, *, judge: Judge | None = None) -> Audit:
        """Apply the frozen policy without reading labels from the uninspected pool."""
        if Trace.key(self._model) != self._identity:
            raise ConfigError("The classifier has changed. Refit calibration on disjoint data.")
        return self.policy.apply(_scores(self._model, pool, (self.weight,))[0], judge=judge)
