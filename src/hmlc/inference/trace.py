# inference/trace.py
"""Immutable evidence from one call to predict.

Only an explicit trace keeps the per-edge scores. Input hashes bind a trace to a document without
retaining its text. A trace belongs to one live model generation and one decision rule.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

from hmlc.documents import Document
from hmlc.errors import ConfigError

if TYPE_CHECKING:
    from hmlc.methods.base import Classifier
    from hmlc.predictions import Prediction


@dataclass(frozen=True)
class Edge:
    """One scored child, including the actual sibling chunk and the replayed path product.

    Attributes:
        node: The child that was scored.
        parent: Its parent, whose children were scored together.
        chunk: The siblings in the same pass, in the order the model read them.
        labels: Their label texts, in the same order.
        local: The decision score of the node among these siblings, between 0 and 1. It is the
            model's output for one pass and no probability of the final assignment.
        rank: The rank of the node among the scored children of its parent, 1 for the best.
        raised: The decision after the decoder's changes (the bottom-up flow, or the relative
            decoder); equal to ``local`` if nothing raised it.
        product: The path score: the product of the raised decisions from the top level down
            to the node. ``None`` if the tuned walk did not reach the node.
        pruning: What the walk did with the node: ``"expanded"``, ``"leaf"``, or why its
            children were not scored.
        visible_end: The number of characters of the text that the pass could read.
        walk: The index of the walk, for several walks with random children.
    """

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
    """Optional details from a scoring batch, before per-document normalisation.

    Attributes:
        raw: The retained nodes with their scores before a per-document normalisation.
        edges: One edge per child that a walk scored; empty for methods without a walk.
        rule: The decision rule in words.
        matches: For the name matcher, the node and the character span of every match.
        direct: The direct scores of a flat pass, if the method made one.
    """

    raw: tuple[tuple[str, float], ...] = ()
    edges: tuple[Edge, ...] = ()
    rule: str = ""
    matches: tuple[tuple[str, int, int], ...] = ()
    direct: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True)
class Trace:
    """In-memory decision details bound to a specific scored input.

    Attributes:
        identity: What the model was when it scored: its weights, taxonomy, config, threshold
            and tuned settings. A trace is refused once any of them changed.
        input_hash: A digest of the text, so that the trace holds no text.
        threshold: The threshold of the prediction.
        top: The cap on retained nodes.
        scores: The retained scores, as the prediction holds them.
        decision: The details of the decision.
    """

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
        """Refuse mismatched or rethresholded predictions before using any details.

        Raises:
            ConfigError: If the prediction belongs to another document or text, if the model, its
                settings or its taxonomy changed since, or if the prediction was changed.
        """
        if prediction.id != doc.id:
            raise ConfigError(
                f"Prediction does not match this input: it belongs to document {prediction.id!r} "
                f"and the input has the id {doc.id!r}. Pass the document with its id."
            )
        if self.input_hash != self.digest(doc):
            raise ConfigError(
                f"Prediction does not match this input: it was made for another text of "
                f"document {doc.id!r}. Predict this text again with trace=True."
            )
        if (
            self.identity != self.key(model)
            or prediction.taxonomy.fingerprint != model.taxonomy.fingerprint
        ):
            raise ConfigError(
                "Prediction does not match this model: the model, its settings or its taxonomy "
                "changed since the prediction was made. Predict again with trace=True."
            )
        if (
            prediction.threshold != self.threshold
            or self.scores != tuple(prediction.scores.items())
            or (self.decision.raw and dict(self.decision.raw) != prediction.raw_scores)
        ):
            raise ConfigError(
                "Prediction does not match its trace: its threshold or scores were changed "
                "after it was made. Predict again with trace=True."
            )
