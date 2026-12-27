# inference/trace.py
"""Immutable evidence from one call to predict.

Only an explicit trace keeps the per-edge scores. Input hashes bind a trace to a document without
retaining its text. A trace belongs to one live model generation and one decision rule.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

from shelver.documents import Document
from shelver.errors import ConfigError

if TYPE_CHECKING:
    from shelver.methods.base import Classifier
    from shelver.predictions import Prediction


@dataclass(frozen=True)
class Edge:
    """One scored child, including the actual sibling chunk and the replayed path product."""

    node: str
    parent: str
    chunk: tuple[str, ...]
    labels: tuple[str, ...]
    local: float
    rank: int
    raised: float
    product: float | None
    pruning: str
    visible_end: int
    walk: int = 0


@dataclass(frozen=True)
class Decision:
    """Optional details from a scoring batch, before per-document normalisation."""

    raw: tuple[tuple[str, float], ...] = ()
    edges: tuple[Edge, ...] = ()
    rule: str = ""
    matches: tuple[tuple[str, int, int], ...] = ()
    direct: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True)
class Trace:
    """In-memory decision details bound to a specific scored input."""

    identity: tuple[object, ...]
    input_hash: str
    threshold: float
    top: int
    scores: tuple[tuple[str, float], ...]
    decision: Decision

    @staticmethod
    def key(model: Classifier) -> tuple[object, ...]:
        """Identify the fitted weights, taxonomy, score target and decoder settings."""
        return (
            model._generation,
            model.taxonomy.fingerprint,
            model.config,
            model.threshold,
            repr(model.settings),
            id(getattr(model, "_scorer", None)),
            id(getattr(model, "_decoder", None)),
            tuple(Trace.key(m) for m in getattr(model, "members", ())),
        )

    @staticmethod
    def digest(doc: Document) -> str:
        """Hash text separately from the explicit document ID."""
        return hashlib.sha256(doc.text.encode()).hexdigest()

    def validate(self, model: Classifier, doc: Document, prediction: Prediction) -> None:
        """Refuse mismatched or rethresholded predictions before using any details."""
        if (
            self.identity != self.key(model)
            or prediction.id != doc.id
            or self.input_hash != self.digest(doc)
            or prediction.threshold != self.threshold
            or prediction.taxonomy.fingerprint != model.taxonomy.fingerprint
            or self.scores != tuple(prediction.scores.items())
            or (self.decision.raw and dict(self.decision.raw) != prediction.raw_scores)
        ):
            raise ConfigError(
                "Prediction does not match this model, input or settings. Predict again with trace=True."
            )
