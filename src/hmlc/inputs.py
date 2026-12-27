# inputs.py
"""The one layer that turns every accepted input into a ``Corpus``.

``finetune``, ``tune_threshold``, ``predict`` and ``evaluate`` accept a string, a list of strings, a list of dicts,
a pandas DataFrame, the path of a JSONL file, a ``Document``, or a
``Corpus``. ``as_corpus`` converts them all, so that method code only ever
sees a corpus, and it checks labels against the model's taxonomy before any model is loaded.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from hmlc.corpus import Corpus
from hmlc.documents import Document, LabelledDocument
from hmlc.errors import CorpusError, EmptyCorpusError, InputError, LabelError
from hmlc.taxonomy import Taxonomy

JSONL_SUFFIXES = (".jsonl", ".jsonl.gz")
FITTED_ON = ("training set", "development set", "calibration set")
"""The inputs that settings are fitted on; documents of a known test split are refused there."""

# =============================================================================
# Conversion
# =============================================================================


def as_corpus(
    data: Any,
    *,
    taxonomy: Taxonomy | None = None,
    labelled: bool = False,
    add_ancestors: bool = False,
    what: str = "input",
) -> Corpus:
    """Convert any accepted input to a corpus.

    A string is read as a file if it ends in ``.jsonl`` or ``.jsonl.gz``, and as a text otherwise.

    Args:
        data: The input.
        taxonomy: The taxonomy to check labels against (a corpus checked against another taxonomy
            is checked again).
        labelled: Require labels on every document.
        add_ancestors: Add missing ancestors to the labels instead of raising.
        what: The name of the input in messages. ``"training set"``, ``"development set"``
            and ``"calibration set"`` also switch on the split check: a corpus that
            ``load_dataset`` read as a test split is refused, and a development corpus is
            refused as training set.

    Raises:
        EmptyCorpusError: If there are no documents.
        LabelError: If ``labelled`` is true and a document has no labels, or has partial
            labels outside a training set.
        CorpusError: For a file that does not exist, or a corpus of a split that must stay
            out of this input.
        InputError: If the input has an unsupported type (a ``TypeError``).
    """
    corpus = _convert(data, taxonomy, add_ancestors)
    if taxonomy is not None and corpus.taxonomy is not taxonomy and _has_labels(corpus):
        corpus = corpus.with_taxonomy(taxonomy, add_ancestors=add_ancestors)
    _check_split(corpus, what)
    if len(corpus) == 0:
        raise EmptyCorpusError(f"the {what} is empty.")
    if labelled and not corpus.is_labelled:
        missing = next(d.id for d in corpus if not isinstance(d, LabelledDocument))
        raise LabelError(
            f"the {what} needs labelled documents, but document {missing!r} has no labels. Give "
            "each document a 'labels' list of node ids."
        )
    if (
        labelled
        and what != "training set"
        and any(getattr(d, "observed_depth", None) is not None for d in corpus)
    ):
        raise LabelError(f"Use fully observed labels for the {what}.")
    return corpus


def _check_split(corpus: Corpus, what: str) -> None:
    """Refuse a corpus of a known split where using it would leak.

    A corpus read by ``load_dataset`` knows its split (``Corpus.source_split``). Test documents
    must not fit settings, and development or calibration documents must not train. A corpus
    built another way has no known split and passes.
    """
    split = corpus.source_split
    if what in FITTED_ON and split in {"test", "evaluation"}:
        raise CorpusError(f"Keep evaluation data separate from the {what}.")
    if what == "training set" and split in {"dev", "calibration"}:
        raise CorpusError("Keep development and calibration documents out of training.")


def _convert(data: Any, taxonomy: Taxonomy | None, add_ancestors: bool) -> Corpus:
    if isinstance(data, Corpus):
        return data
    if isinstance(data, Document):
        return Corpus([data], taxonomy=taxonomy, add_ancestors=add_ancestors)
    if isinstance(data, os.PathLike) or (isinstance(data, str) and _looks_like_path(data)):
        path = Path(data)
        if not path.exists():
            raise CorpusError(f"{path} does not exist.")
        return Corpus.from_jsonl(path, taxonomy=taxonomy, add_ancestors=add_ancestors)
    if isinstance(data, str):
        return Corpus.from_texts([data])
    if _is_frame(data):
        return Corpus.from_frame(data, taxonomy=taxonomy, add_ancestors=add_ancestors)
    if isinstance(data, Mapping):
        return Corpus.from_records([data], taxonomy=taxonomy, add_ancestors=add_ancestors)
    if isinstance(data, Iterable):
        items = list(data)
        if all(isinstance(x, str) for x in items):
            return Corpus.from_texts(items)
        if all(isinstance(x, Document) for x in items):
            return Corpus(items, taxonomy=taxonomy, add_ancestors=add_ancestors)
        if all(isinstance(x, Mapping) for x in items):
            return Corpus.from_records(items, taxonomy=taxonomy, add_ancestors=add_ancestors)
        kinds = sorted({type(x).__name__ for x in items})
        raise InputError(
            f"a list of inputs must hold only strings, only dicts or only Documents; found {kinds}."
        )
    raise InputError(
        f"cannot read documents from an object of type {type(data).__name__}. Pass a string, a "
        "list of strings or "
        "dicts, a pandas DataFrame, a JSONL path, a Document or a Corpus."
    )


def _looks_like_path(text: str) -> bool:
    return "\n" not in text and text.endswith(JSONL_SUFFIXES)


def _is_frame(data: Any) -> bool:
    return type(data).__module__.startswith("pandas") and hasattr(data, "columns")


def _has_labels(corpus: Corpus) -> bool:
    return any(isinstance(d, LabelledDocument) for d in corpus)
