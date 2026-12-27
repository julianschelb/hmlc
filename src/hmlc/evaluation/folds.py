# evaluation/folds.py
"""Alternate held-out development positions with complete search on the opposite fold.

The weights are fixed. Every walk setting, normalisation choice and threshold is chosen again
on the other half. Pool binary predictions in original document order before counting metrics.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from hmlc.errors import ConfigError, CorpusError
from hmlc.predictions import Predictions
from hmlc.preprocessing import as_corpus

if TYPE_CHECKING:
    from hmlc.evaluation.report import Report
    from hmlc.methods.base import Classifier


@dataclass(frozen=True)
class CrossFit:
    """Pooled held-out decisions, report and settings indexed by held position modulo two.

    Attributes:
        predictions: The labels of every development document, decided with the settings of the
            fold it was held out of. The scores are 1 for a label, so the threshold of 0.5 is
            a placeholder.
        report: The evaluation of these decisions. Its average precision ranks nothing and has
            no meaning.
        settings: The settings chosen for each of the two held-out folds; documents at even
            positions form fold 0 and those at odd positions fold 1.
    """

    predictions: Predictions
    report: Report
    settings: tuple[dict[str, Any], ...]


def cross_fit(model: Classifier, dev: Any) -> CrossFit:
    """Estimate a fixed GLiClass model on disjoint halves without retuning the caller.

    The documents are split into two folds by position, without a seed. Each fold is decided
    with the walk settings and the threshold tuned on the other fold, so no document is
    evaluated with settings it helped to choose. The model itself keeps its settings.

    Args:
        model: A hierarchical, zero-shot or flat GLiClass model with fixed weights.
        dev: At least two labelled development documents.

    Returns:
        The pooled decisions, their report and the settings of both folds.

    Raises:
        ConfigError: For another method.
        CorpusError: For fewer than two documents, or documents of a test split.
    """
    from hmlc.evaluation.evaluate import evaluate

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
        split.tune_threshold(corpus[1 - fold :: 2])
        settings.append(dict(split.settings))
        for p in split.predict(corpus[fold::2]):
            rows[p.id] = dict.fromkeys(p.assigned_labels, 1.0)
    binary = Predictions(
        corpus.ids, [rows[i] for i in corpus.ids], taxonomy=model.taxonomy, threshold=0.5
    )
    return CrossFit(binary, evaluate(binary, corpus, train=model.label_counts), tuple(settings))
