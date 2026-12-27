# augmentation.py
"""Prepare a separate training view and an audit trail without calling a generator.

Pass all held-out splits and any known document groups. Inputs must belong to training or
an independent unlabelled pool. The report retains IDs and provenance, never text. Only
explicit duplication may repeat a document. The control samples originals with replacement.

``augment`` reads in three steps. It first collects what must stay out of training: the ids,
texts and groups of the held-out splits. It then decides every addition on its own
(``_rejection``, then the label check against the taxonomy) and records the decision. Last it
draws the duplicates of the volume control. The original corpus is never changed; the result is
a new corpus marked as ``"augmented"``, which ``finetune`` accepts only with a separate development
set.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal

from hmlc.corpus import Corpus
from hmlc.documents import LabelledDocument
from hmlc.errors import ConfigError, CorpusError, LabelError, TaxonomyError
from hmlc.preprocessing import as_corpus, check_splits


@dataclass(frozen=True)
class Addition:
    """An imported labelled document with explicit provenance.

    Top-level labels cover the first level only. Pseudo-labels must come from a named
    frozen teacher. Mark examples generated from privileged true label sets explicitly.

    Attributes:
        doc: The document with its labels.
        origin: Where the labels come from: ``"top"`` (known for level 1 only; the document is
            trained with ``observed_depth=1``), ``"pseudo"`` (predicted by a teacher model) or
            ``"synthetic"`` (a generated text).
        producer: The teacher or generator; required for ``"pseudo"`` and ``"synthetic"``.
        revision: The frozen revision of the teacher; required for ``"pseudo"``.
        parent_id: The training document this one derives from, if any.
        source_split: ``"train"`` or ``"unlabelled"``; anything else is rejected.
        confidence: The teacher's confidence in [0, 1]; required for ``"pseudo"``.
        privileged: Whether the text was generated from the true labels of a document.
        transformation: A free name of what was done, kept in the record.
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
    """One addition or rejection, including its label source and sampling policy.

    The fields repeat those of the ``Addition``. ``group`` is the group of the parent document
    (its id without a group), ``minimum`` the confidence required of a pseudo-label, ``seed``
    the seed of the plan, and ``rejection`` the reason an addition stays out, or ``None``.
    """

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
    """A new training corpus and projected coverage, including dry runs.

    Attributes:
        corpus: The training view; the unchanged originals for a dry run.
        records: One record per addition and per duplicate, accepted or not.
        before: The nodes with at least one training document in the originals.
        after: The same count in the training view, also for a dry run.
        dry_run: Whether ``corpus`` holds the originals only.
    """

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
    """What is wrong with an addition by itself, or ``None``."""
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
    """A text without case and spacing differences, to find copies."""
    return " ".join(text.casefold().split())


@dataclass(frozen=True)
class _Exclusions:
    """What must stay out of the training view, and what is in it already."""

    train_ids: tuple[str, ...]
    """The ids of the original training documents."""
    ids: set[str]
    """The ids in the training view so far."""
    texts: set[str]
    """The normalised texts of the training view and of the held-out splits."""
    blocked: set[str]
    """The ids of the held-out documents."""
    excluded: set[str]
    """The groups of the held-out documents."""
    group: Mapping[str, str]
    """Document id to group; a document without a group is its own."""

    def family(self, row: Addition) -> str:
        """The group of an addition: that of its parent document, or of itself."""
        parent = row.parent_id or row.doc.id
        return self.group.get(parent, parent)

    def rejection(self, row: Addition, minimum: float, allow_privileged: bool) -> str | None:
        """Why an addition cannot join the training view, or ``None``.

        The rules are checked in turn and a later one replaces an earlier reason: a problem of
        the addition itself, then a duplicate id or text, then a held-out document or group, then
        a parent that is not a training document.
        """
        doc = row.doc
        reason = _problem(row, minimum, allow_privileged)
        if doc.id in self.ids or _normal(doc.text) in self.texts:
            reason = "duplicate ID or text"
        if (
            doc.id in self.blocked
            or self.family(row) in self.excluded
            or self.group.get(doc.id, doc.id) in self.excluded
        ):
            reason = "held-out document or group"
        if row.parent_id and row.parent_id not in self.train_ids and row.source_split == "train":
            reason = "unknown training parent"
        return reason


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

    Returns:
        The training view with one record per decision.

    Raises:
        ConfigError: For a negative ``duplicate`` or a ``minimum`` outside [0, 1].
        CorpusError: For a corpus without a taxonomy, a training document or group that also
            appears in a held-out split, or a duplicate id in the volume control.
    """
    if duplicate < 0 or not 0 <= minimum <= 1:
        raise ConfigError("Use nonnegative duplication and a confidence between zero and one.")
    tax = train.taxonomy
    if tax is None:
        raise CorpusError("Attach a taxonomy before augmenting.")
    train = as_corpus(train, taxonomy=tax, labelled=True, what="training set")

    # 1. What must stay out: the held-out documents, their texts and their groups.
    group = groups or {}
    blocked = {d.id for c in held_out for d in c}
    seen = _Exclusions(
        train_ids=train.ids,
        ids=set(train.ids),
        texts={_normal(t) for t in train.texts},
        blocked=blocked,
        excluded={group.get(i, i) for i in blocked},
        group=group,
    )
    if any(group.get(i, i) in seen.excluded for i in seen.ids):
        raise CorpusError(
            "A training group appears in a held-out split. Split related documents together."
        )
    for c in held_out:
        check_splits(train=train, held_out=c)
        seen.texts.update(_normal(t) for t in c.texts)

    # 2. Every addition is decided on its own and recorded, accepted or not.
    documents = list(train)
    records = []
    for row in additions:
        doc = row.doc
        reason = seen.rejection(row, minimum, allow_privileged)
        if row.origin == "top":
            doc = replace(doc, observed_depth=1)
        if reason is None:
            try:
                Corpus([doc], taxonomy=tax)
            except (LabelError, TaxonomyError) as error:
                reason = str(error)
        records.append(
            Record(
                id=doc.id,
                parent_id=row.parent_id,
                group=seen.family(row),
                origin=row.origin,
                source_split=row.source_split,
                producer=row.producer,
                revision=row.revision,
                transformation=row.transformation,
                privileged=row.privileged,
                confidence=row.confidence,
                minimum=minimum if row.origin == "pseudo" else None,
                seed=seed,
                rejection=reason,
            )
        )
        if reason is None:
            seen.ids.add(doc.id)
            seen.texts.add(_normal(doc.text))
            documents.append(doc)

    # 3. The volume control: originals drawn again with replacement, under new ids.
    rng = random.Random(seed)
    for i in range(duplicate):
        original = rng.choice(train)
        new_id = f"{original.id}.copy-{seed}-{i}"
        if new_id in seen.ids | blocked or group.get(new_id, new_id) in seen.excluded:
            raise CorpusError(
                f"Duplicate ID {new_id!r} in volume control. Choose a different seed."
            )
        seen.ids.add(new_id)
        documents.append(replace(original, id=new_id))
        records.append(
            Record(
                id=new_id,
                parent_id=original.id,
                group=group.get(original.id, original.id),
                origin="original",
                source_split="train",
                producer=None,
                revision=None,
                transformation="duplicate",
                privileged=False,
                confidence=None,
                minimum=None,
                seed=seed,
                rejection=None,
            )
        )
    result = Corpus(documents, taxonomy=tax, source_split="augmented")
    return Augmentation(
        corpus=train if dry_run else result,
        records=tuple(records),
        before=len(train.label_counts()),
        after=len(result.label_counts()),
        dry_run=dry_run,
    )
