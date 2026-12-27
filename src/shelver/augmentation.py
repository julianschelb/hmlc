# augmentation.py
"""Prepare a separate training view and an audit trail without calling a generator.

Pass all held-out splits and any known document groups. Inputs must belong to training or
an independent unlabelled pool. The report retains IDs and provenance, never text. Only
explicit duplication may repeat a document. The control samples originals with replacement.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal

from shelver.corpus import Corpus
from shelver.documents import LabelledDocument
from shelver.errors import ConfigError, CorpusError, LabelError, TaxonomyError
from shelver.preprocessing import as_corpus, check_splits


@dataclass(frozen=True)
class Addition:
    """An imported labelled document with explicit provenance.

    Top-level labels cover the first level only. Pseudo-labels must come from a named
    frozen teacher. Mark examples generated from privileged true label sets explicitly.
    """

    doc: LabelledDocument
    origin: Literal["top", "pseudo", "synthetic"]
    producer: str | None = None
    revision: str | None = None
    parent_id: str | None = None
    source_split: str = "train"
    confidence: float | None = None
    privileged: bool = False
    transformation: str = "import"


@dataclass(frozen=True)
class Record:
    """One addition or rejection, including its label source and sampling policy."""

    id: str
    parent_id: str | None
    group: str
    origin: str
    source_split: str
    producer: str | None
    revision: str | None
    transformation: str
    privileged: bool
    confidence: float | None
    minimum: float | None
    seed: int
    rejection: str | None


@dataclass(frozen=True)
class Augmentation:
    """A new training corpus and projected coverage, including dry runs."""

    corpus: Corpus
    records: tuple[Record, ...]
    before: int
    after: int
    dry_run: bool

    @property
    def rejected(self) -> tuple[Record, ...]:
        """Rows excluded from the training view and their reasons."""
        return tuple(r for r in self.records if r.rejection)

    @property
    def added(self) -> int:
        """Number of accepted rows in the plan."""
        return len(self.records) - len(self.rejected)


def _problem(row: Addition, minimum: float, allow_privileged: bool) -> str | None:
    if row.origin not in {"top", "pseudo", "synthetic"}:
        return "unknown label source"
    if row.source_split not in {"train", "unlabelled"}:
        return "held-out or unknown source"
    if row.privileged and not allow_privileged:
        return "privileged labels"
    if not row.doc.text.strip() or not row.doc.labels:
        return "missing text or labels"
    if row.origin == "pseudo":
        if not row.producer or not row.revision:
            return "missing frozen teacher or revision"
        if row.confidence is None or not minimum <= row.confidence <= 1:
            return "teacher confidence outside policy"
    if row.origin == "synthetic" and not row.producer:
        return "missing generator"
    return None


def _normal(text: str) -> str:
    return " ".join(text.casefold().split())


def augment(
    train: Corpus,
    additions: Sequence[Addition] = (),
    *,
    duplicate: int = 0,
    seed: int = 1,
    minimum: float = 0.9,
    held_out: Sequence[Corpus] = (),
    groups: Mapping[str, str] | None = None,
    allow_privileged: bool = False,
    dry_run: bool = False,
) -> Augmentation:
    """Validate training additions and sample a seeded volume control.

    Args:
        train: Original labelled corpus with a taxonomy.
        additions: Offline imports with their label source.
        duplicate: Additional draws from the originals with replacement.
        seed: Local seed independent of model training.
        minimum: Minimum accepted confidence of the named frozen teacher.
        held_out: Development, calibration and evaluation records to exclude.
        groups: Document ID to group, such as a work shared by several editions.
        allow_privileged: Include true-label-conditioned examples in an explicit diagnostic.
        dry_run: Return the originals with projected counts and decisions.
    """
    if duplicate < 0 or not 0 <= minimum <= 1:
        raise ConfigError("Use nonnegative duplication and a confidence between zero and one.")
    tax = train.taxonomy
    if tax is None:
        raise CorpusError("Attach a taxonomy before augmenting.")
    train = as_corpus(train, taxonomy=tax, labelled=True, what="training set")
    group = groups or {}
    ids = set(train.ids)
    texts = {_normal(t) for t in train.texts}
    blocked = {d.id for c in held_out for d in c}
    excluded = {group.get(i, i) for i in blocked}
    if any(group.get(i, i) in excluded for i in ids):
        raise CorpusError(
            "A training group appears in a held-out split. Split related documents together."
        )
    for c in held_out:
        check_splits(train=train, held_out=c)
        texts.update(_normal(t) for t in c.texts)
    documents = list(train)
    records = []
    for row in additions:
        doc = row.doc
        parent = row.parent_id or doc.id
        family = group.get(parent, parent)
        reason = _problem(row, minimum, allow_privileged)
        if doc.id in ids or _normal(doc.text) in texts:
            reason = "duplicate ID or text"
        if doc.id in blocked or family in excluded or group.get(doc.id, doc.id) in excluded:
            reason = "held-out document or group"
        if row.parent_id and row.parent_id not in train.ids and row.source_split == "train":
            reason = "unknown training parent"
        if row.origin == "top":
            doc = replace(doc, observed_depth=1)
        if reason is None:
            try:
                Corpus([doc], taxonomy=tax)
            except (LabelError, TaxonomyError) as error:
                reason = str(error)
        records.append(
            Record(
                doc.id,
                row.parent_id,
                family,
                row.origin,
                row.source_split,
                row.producer,
                row.revision,
                row.transformation,
                row.privileged,
                row.confidence,
                minimum if row.origin == "pseudo" else None,
                seed,
                reason,
            )
        )
        if reason is None:
            ids.add(doc.id)
            texts.add(_normal(doc.text))
            documents.append(doc)
    rng = random.Random(seed)
    for i in range(duplicate):
        original = rng.choice(train)
        new_id = f"{original.id}.copy-{seed}-{i}"
        if new_id in ids | blocked or group.get(new_id, new_id) in excluded:
            raise CorpusError(
                f"Duplicate ID {new_id!r} in volume control. Choose a different seed."
            )
        ids.add(new_id)
        documents.append(replace(original, id=new_id))
        records.append(
            Record(
                new_id,
                original.id,
                group.get(original.id, original.id),
                "original",
                "train",
                None,
                None,
                "duplicate",
                False,
                None,
                None,
                seed,
                None,
            )
        )
    result = Corpus(documents, taxonomy=tax, source_split="augmented")
    return Augmentation(
        train if dry_run else result,
        tuple(records),
        len(train.label_counts()),
        len(result.label_counts()),
        dry_run,
    )
