# evaluation/evaluate.py
"""The evaluation functions: ``evaluate``, ``tune_threshold`` and ``compare``.

Example:
    ```python
    import hmlc

    data = hmlc.load_example()
    model = hmlc.LabelPrior(data.taxonomy).finetune(data.train, dev=data.dev)
    report = hmlc.evaluate(model, data.test)
    print(report)                      # hP, hR, hF1, macro F1, per level, per band
    ```
"""

from __future__ import annotations

import hashlib
import json
import numbers
import platform
import sys
import time
import warnings
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from hmlc._version import __version__
from hmlc.corpus import Corpus
from hmlc.errors import ConfigError, HMLCWarning, InputError, NotFittedError, did_you_mean
from hmlc.evaluation import metrics
from hmlc.evaluation.bands import band_scores
from hmlc.evaluation.report import ComparisonTable, Report
from hmlc.evaluation.thresholds import best_threshold, propagate
from hmlc.inputs import as_corpus
from hmlc.predictions import Predictions
from hmlc.taxonomy import Taxonomy

# =============================================================================
# Evaluate
# =============================================================================


def evaluate(
    source: Any,
    test: Any,
    *,
    train: Any = None,
    threshold: float | None = None,
    bands: bool = True,
) -> Report:
    """Evaluate a model or its predictions on labelled documents.

    Args:
        source: A model (it predicts the documents and uses its own threshold) or
            ``Predictions``.
        test: The labelled documents, in any form that ``as_corpus`` accepts.
        train: The training documents, in any form that ``as_corpus`` accepts, or a mapping
            of node to its number of training documents. They define the training-frequency
            bands. A fine-tuned model knows its counts already.
        threshold: A threshold that overrides the model's or the predictions'.
        bands: Compute the scores per band when training counts are known.

    Returns:
        The report.

    Raises:
        NotFittedError: If neither the predictions nor the call give a threshold.
        InputError: If ``source`` is neither a model nor ``Predictions``.
        EmptyCorpusError: Without test documents.
        LabelError: For a test document without labels.
    """
    started = time.perf_counter()
    if isinstance(source, Predictions):
        predictions = source
        taxonomy = source.taxonomy
        name = "predictions"
        counts = None
        if threshold is None and source.threshold is None:
            raise NotFittedError(
                "these predictions have no threshold. Pass threshold=..., or tune one on dev "
                "predictions with hmlc.tune_threshold(dev_predictions, dev)."
            )
        chosen = threshold if threshold is not None else source.threshold
        threshold_source = "given" if threshold is not None else "of the predictions"
        test_corpus = as_corpus(test, taxonomy=taxonomy, labelled=True, what="test set")
    elif hasattr(source, "predict") and hasattr(source, "taxonomy"):
        taxonomy = source.taxonomy
        name = type(source).__name__
        counts = getattr(source, "label_counts", None)
        test_corpus = as_corpus(test, taxonomy=taxonomy, labelled=True, what="test set")
        predictions = source.predict(test_corpus)
        chosen = threshold if threshold is not None else source.threshold
        if threshold is not None:
            threshold_source = "given"
        elif getattr(source, "threshold_tuned", False):
            threshold_source = "tuned on dev"
        else:
            threshold_source = "default, not tuned"
    else:
        raise InputError(
            f"evaluate takes a model or Predictions, not an object of type {type(source).__name__}."
        )
    if train is not None:
        counts = training_counts(train, taxonomy)
    if chosen is None:
        raise NotFittedError(f"{name} has no threshold; pass threshold=... or tune one first.")
    report = _report(
        predictions, test_corpus, float(chosen), threshold_source, name, counts if bands else None
    )
    digests = {d.id: hashlib.sha256(d.text.encode()).hexdigest() for d in test_corpus}
    provenance: dict[str, Any] = {
        "hmlc": __version__,
        "python": platform.python_version(),
        "versions": {
            key: str(sys.modules[key].__version__)
            for key in ("numpy", "torch", "transformers", "gliclass", "scipy", "sklearn", "pandas")
            if key in sys.modules and hasattr(sys.modules[key], "__version__")
        },
        "prediction_ids": hashlib.sha256(json.dumps(sorted(predictions.ids)).encode()).hexdigest(),
        "split": test_corpus.source_split,
        "documents": hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest(),
        "order": hashlib.sha256(json.dumps(test_corpus.ids).encode()).hexdigest(),
        "taxonomy": taxonomy.fingerprint,
        "seconds": time.perf_counter() - started,
    }
    if hasattr(source, "config"):
        provenance.update(config=source.config.to_dict(), settings=dict(source.settings))
    return replace(report, provenance=provenance)


def _report(
    predictions: Predictions,
    test: Corpus,
    threshold: float,
    threshold_source: str,
    name: str,
    counts: Mapping[str, int] | None,
) -> Report:
    taxonomy = predictions.taxonomy
    parent, level = taxonomy.parent_map(), taxonomy.level_map()
    gold = {i: set(labels) for i, labels in test.gold().items()}
    preds = {p.id: list(p.scores.items()) for p in predictions}
    m = metrics.evaluate(preds, gold, parent, level, threshold)
    _, closed = metrics.predicted_sets(preds, threshold, parent, gold)
    band = None
    if counts is not None:
        band = band_scores(
            [(propagate(preds.get(i, ()), parent), g) for i, g in gold.items()], threshold, counts
        )
    return Report(
        name=name,
        n_docs=len(gold),
        threshold=threshold,
        threshold_source=threshold_source,
        hf1=m["hf1"],
        h_precision=m["h_precision"],
        h_recall=m["h_recall"],
        macro_f1=m["macro_f1"],
        macro_f1_per_level={int(k): v for k, v in m["macro_f1_per_level"].items()},
        nodes_per_level={int(k): v for k, v in m["nodes_per_level_test"].items()},
        inconsistency=m["inconsistency"],
        avg_predicted_nodes=m["avg_predicted_nodes"],
        docs_without_prediction=m["docs_without_prediction"],
        per_node={n: (v[0], v[1], v[2]) for n, v in m["per_node_tp_fp_fn"].items()},
        bands=band,
        taxonomy=taxonomy,
        train_counts=dict(counts) if counts is not None else None,
        documents=tuple((i, frozenset(closed[i]), frozenset(g)) for i, g in gold.items()),
    )


def training_counts(train: Any, taxonomy: Taxonomy) -> Counter[str]:
    """Training documents per node, from a mapping of counts or from documents in any form.

    A mapping whose values are all whole numbers is read as counts. Anything else is read as
    documents, so a path, a list of records or a DataFrame work as they do for ``finetune``.
    """
    if isinstance(train, Corpus):
        return train.label_counts()
    if isinstance(train, Mapping) and all(_is_count(v) for v in train.values()):
        return Counter({str(node): int(count) for node, count in train.items()})
    documents = as_corpus(train, taxonomy=taxonomy, labelled=True, what="training set")
    return documents.label_counts()


def _is_count(value: Any) -> bool:
    """Whether a value is a whole number, of Python or of numpy, and no boolean."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


# =============================================================================
# Threshold
# =============================================================================


def tune_threshold(predictions: Predictions, dev: Any) -> tuple[float, float]:
    """The threshold of the research grid with the best hF1 on labelled documents.

    This is the protocol of the paper: tune one threshold on the development predictions and apply
    it to the test predictions.

    Example:
        ```python
        threshold, dev_hf1 = hmlc.tune_threshold(dev_predictions, dev)
        report = hmlc.evaluate(test_predictions.with_threshold(threshold), test)
        ```

    A node is predicted if its score is at least the threshold. If no threshold gives a correct
    prediction, the lowest threshold of the grid is returned with an hF1 of 0 and a warning,
    since that usually means that the ids of the predictions and the documents do not match.

    Args:
        predictions: The predictions of the development documents.
        dev: The labelled development documents, in any accepted form.

    Returns:
        The threshold and the hF1 it reaches.

    Raises:
        InputError: If ``predictions`` are no ``Predictions``. A model tunes its own threshold
            with ``model.tune_threshold(dev)``.
        CorpusError: For documents that ``load_dataset`` read as a test split.
    """
    if not isinstance(predictions, Predictions):
        advice = (
            " For a model, call model.tune_threshold(dev)."
            if hasattr(predictions, "predict")
            else ""
        )
        raise InputError(
            "hmlc.tune_threshold takes the predictions of the development documents, not an "
            f"object of type {type(predictions).__name__}.{advice}"
        )
    taxonomy = predictions.taxonomy
    dev_corpus = as_corpus(dev, taxonomy=taxonomy, labelled=True, what="development set")
    preds = {p.id: p.scores.items() for p in predictions}
    threshold, dev_hf1 = best_threshold(preds, dev_corpus.gold(), taxonomy.parent_map())
    if dev_hf1 == 0:
        warnings.warn(
            f"no correct prediction on the {len(dev_corpus):,} development "
            f"document{'' if len(dev_corpus) == 1 else 's'} (dev hF1 0), so the threshold "
            f"{threshold:.3g} is arbitrary. Check that the ids of the "
            "predictions match the documents.",
            HMLCWarning,
            stacklevel=2,
        )
    return threshold, dev_hf1


# =============================================================================
# Compare
# =============================================================================


def compare(
    methods: Sequence[Any] | Mapping[str, Any],
    test: Any,
    *,
    train: Any = None,
    dev: Any = None,
    baseline: int | str = 0,
    resamples: int = 1000,
    seed: int = 13,
) -> ComparisonTable:
    """Fine-tune, evaluate and compare several methods in one table.

    Methods that are not ready yet are fine-tuned on ``train`` and ``dev`` (zero-shot methods
    are tuned on ``dev``); ready models and ``Predictions`` are used as they are. Every method is
    compared with the baseline by a paired bootstrap.

    Args:
        methods: Models or predictions, or a mapping of names to them.
        test: The labelled documents to evaluate on.
        train: The training documents, for methods that are not fitted yet and for the bands.
            A mapping of node to its number of training documents sets the bands only.
        dev: The development documents.
        baseline: The position or name of the baseline.
        resamples: Bootstrap resamples.
        seed: The seed of the bootstrap.

    Raises:
        ConfigError: For a baseline that is not one of the methods.

    Example:
        ```python
        table = hmlc.compare([LabelPrior(taxonomy), other_model], test, train=train, dev=dev)
        print(table)
        ```
    """
    items = list(methods.items()) if isinstance(methods, Mapping) else _named(methods)
    names = tuple(n for n, _ in items)
    if isinstance(baseline, str):
        if baseline not in names:
            raise ConfigError(
                f"the baseline {baseline!r} is not one of the methods."
                f"{did_you_mean(baseline, names)} The methods are: {', '.join(names)}."
            )
        base = names.index(baseline)
    elif not 0 <= baseline < len(names):
        raise ConfigError(f"the baseline {baseline} is not a position among {len(names)} methods.")
    else:
        base = baseline
    for name, method in items:
        if not isinstance(method, Predictions) and not hasattr(method, "predict"):
            raise InputError(
                f"compare takes a model or Predictions per method; {name!r} is an object of "
                f"type {type(method).__name__}."
            )
    # Every input is read once, so that a file or a one-time iterable serves every method and
    # all reports share their bands.
    taxonomy = items[0][1].taxonomy if items else None
    test_corpus = as_corpus(test, taxonomy=taxonomy, labelled=True, what="test set")
    counts = None
    if train is not None and taxonomy is not None:
        is_counts = isinstance(train, Mapping) and all(_is_count(v) for v in train.values())
        if not is_counts:
            train = as_corpus(train, taxonomy=taxonomy, labelled=True, what="training set")
        counts = training_counts(train, taxonomy)
    if dev is not None and taxonomy is not None:
        dev = as_corpus(dev, taxonomy=taxonomy, labelled=True, what="development set")
    reports = []
    for _, method in items:
        if not isinstance(method, Predictions) and not getattr(method, "is_fitted", True):
            method.finetune(train, dev)
        reports.append(evaluate(method, test_corpus, train=counts))
    comparisons = {
        name: report.compare(reports[base], resamples=resamples, seed=seed)
        for k, (name, report) in enumerate(zip(names, reports))
        if k != base
    }
    return ComparisonTable(names, tuple(reports), base, comparisons)


def _named(methods: Sequence[Any]) -> list[tuple[str, Any]]:
    seen: Counter[str] = Counter()
    out = []
    for method in methods:
        name = "predictions" if isinstance(method, Predictions) else type(method).__name__
        seen[name] += 1
        out.append((name if seen[name] == 1 else f"{name} #{seen[name]}", method))
    return out
