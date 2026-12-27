# evaluation/folds.py
"""Alternate held-out development positions with complete search on the opposite fold.

The weights are fixed. Every walk setting, normalisation choice and threshold is chosen again
on the other half. Pool binary predictions in original document order before counting metrics.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from shelver.errors import ConfigError, CorpusError
from shelver.predictions import Predictions
from shelver.preprocessing import as_corpus

if TYPE_CHECKING:
    from shelver.evaluation.report import Report
    from shelver.methods.base import Classifier


@dataclass(frozen=True)
class CrossFit:
    """Pooled held-out decisions, report and settings indexed by held position modulo two."""

    predictions: Predictions
    report: Report
    settings: tuple[dict[str, Any], ...]


def cross_fit(model: Classifier, dev: Any) -> CrossFit:
    """Estimate a fixed GLiClass model on disjoint halves without retuning the caller."""
    from shelver.evaluation.evaluate import evaluate

    if model.info.name not in {"hierarchical-gliclass", "zero-shot-gliclass", "flat-gliclass"}:
        raise ConfigError("Cross-fitting requires a single GLiClass scorer with fixed weights.")
    corpus = as_corpus(dev, taxonomy=model.taxonomy, labelled=True, what="development set")
    if len(corpus) < 2:
        raise CorpusError("Give at least two development documents for cross-fitting.")
    rows = {}
    settings = []
    for fold in (0, 1):
        split = copy.copy(model)
        split.settings = {}
        split.threshold_tuned = False
        split.tune(corpus[1 - fold :: 2])
        settings.append(dict(split.settings))
        for p in split.predict(corpus[fold::2]):
            rows[p.id] = dict.fromkeys(p.raw_labels, 1.0)
    binary = Predictions(
        corpus.ids, [rows[i] for i in corpus.ids], taxonomy=model.taxonomy, threshold=0.5
    )
    return CrossFit(binary, evaluate(binary, corpus, train=model.label_counts), tuple(settings))
