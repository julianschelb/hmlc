# explainability/decision.py
"""Read the actual threshold, path and first blocking decision from a prediction.

A missing candidate may have been pruned before any pass reached it. Keep this distinct from
an observed zero and from a scored candidate removed by the output cap.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from hmlc.documents import Document
from hmlc.errors import ConfigError, CorpusError
from hmlc.explainability.result import Evidence, Explainer, Explanation, Span
from hmlc.inference import Decision, Edge
from hmlc.inputs import JSONL_SUFFIXES
from hmlc.predictions import Prediction
from hmlc.preprocessing import as_corpus

if TYPE_CHECKING:
    from hmlc.methods.base import Classifier


def explain(
    model: Classifier,
    doc: Any,
    *,
    node: str,
    method: str | Explainer = "decision",
    prediction: Prediction | None = None,
    seed: int = 1,
    perturbations: int = 64,
) -> Explanation:
    """Explain one target using a single prediction and optional bounded rescoring.

    The decision itself is read from the trace of the prediction and costs no model call. The
    other methods add an estimate of which parts of the text moved one local score.

    Args:
        model: The classifier that made, or will make, the prediction.
        doc: One document, in any accepted form.
        node: The node to explain, assigned or not.
        method: ``"decision"``, a local evidence method of the classifier (``"sentence"``,
            ``"occlusion"``, ``"lime"``) or a callable of text, node and prediction.
        prediction: A prediction of this document made with ``trace=True``; predicted here if
            not given. A bare text takes the document id of the prediction given with it.
        seed: The seed of the local fit.
        perturbations: The number of text variants of the local fit.

    Returns:
        The status of the node, the reason, the edges along its path and the evidence.

    Raises:
        CorpusError: For more than one document.
        UnknownNodeError: For a node that is not in the taxonomy.
        ConfigError: For a method the classifier does not offer, a prediction without a trace
            or from another model, document or threshold, or evidence outside the visible text.
    """
    if isinstance(doc, str) and prediction is not None and not doc.endswith(JSONL_SUFFIXES):
        # A bare text has no id of its own. Its prediction says which document it is, and the
        # trace still refuses the prediction of another text.
        doc = Document(prediction.id, doc)
    corpus = as_corpus(doc, taxonomy=model.taxonomy)
    if len(corpus) != 1:
        raise CorpusError("Explain one document at a time.")
    model.taxonomy.path(node)
    if isinstance(method, str) and method not in model.info.explanations:
        raise ConfigError(
            f"{model.info.name} cannot explain with {method!r}. Choose from {model.info.explanations}."
        )
    document = corpus[0]
    p = prediction if prediction is not None else model.predict(corpus, trace=True)[0]
    trace = p.trace
    if trace is None:
        raise ConfigError("Prediction has no trace. Use predict(..., trace=True).")
    detail = trace.decision

    def inspect(target: str) -> Explanation:
        trace.validate(model, document, p)
        path = p.taxonomy.path(target)
        status = _status(p, target)
        edges = tuple(e for n in path for e in detail.edges if e.node == n)
        matches = tuple(Span(a, b, 1.0) for n, a, b in detail.matches if n == target)
        return Explanation(
            node=target,
            path=p.taxonomy.path_text(target),
            status=status,
            labels=p.labels,
            score=p.scores.get(target),
            threshold=trace.threshold,
            reason=_reason(model, p, detail, target, status, edges, matches),
            edges=edges,
            evidence=Evidence("decision", matches),
            text=document.text,
            _alternative=inspect,
        )

    result = inspect(node)
    if method == "decision":
        return result
    if callable(method):
        ev = method(document.text, node, p)
    else:
        ev = model._evidence(document, node, p, method, seed, perturbations)
    _check_spans(ev, document.text)
    return replace(result, evidence=ev)


# =============================================================================
# The reason of a decision
# =============================================================================


def _status(prediction: Prediction, node: str) -> str:
    """``"assigned"`` for a node at or above the threshold, ``"ancestor"`` for one that only
    ancestor closure added, ``"unselected"`` otherwise."""
    if node in prediction.assigned_labels:
        return "assigned"
    if node in prediction.labels:
        return "ancestor"
    return "unselected"


def _reason(
    model: Classifier,
    prediction: Prediction,
    detail: Decision,
    target: str,
    status: str,
    edges: tuple[Edge, ...],
    matches: tuple[Span, ...],
) -> str:
    """The sentences that say how the status of ``target`` came about.

    They start from the decision rule of the method, add what a direct score contributed, and
    end with the cause of the status: ancestor closure, the threshold, or the first decision
    that kept the walk from reaching the node.
    """
    reason = detail.rule
    if detail.direct:
        reason += _direct_score_note(detail, target, edges)
    if model.info.name == "name-match" and hasattr(model, "match_rule"):
        # The name matcher states its own rule: the name that matched, or that none did.
        reason = model.match_rule(target) if matches else "No match for this name."
    if status == "ancestor":
        reason += " Added by ancestor closure."
    elif status == "unselected":
        reason += _why_unselected(model, prediction, detail, target, edges, matches)
    return reason.strip()


def _direct_score_note(detail: Decision, target: str, edges: tuple[Edge, ...]) -> str:
    """What the flat pass of the direct score contributed to ``target``."""
    direct_scores = dict(detail.direct)
    if target in direct_scores:
        note = f" Retrieved direct score {direct_scores[target]:.5g}."
    else:
        note = " No direct pass for this node."
    note += " Keep the larger of the path and weighted direct scores, then raise ancestors to their best child."
    if not any(edge.node == target for edge in edges):
        note += " The walk never visited this node."
    return note


def _why_unselected(
    model: Classifier,
    prediction: Prediction,
    detail: Decision,
    target: str,
    edges: tuple[Edge, ...],
    matches: tuple[Span, ...],
) -> str:
    """Why ``target`` is not predicted, as precisely as the trace allows.

    A retained score lies below the threshold. Without one, a walk either stopped at an ancestor
    (the first edge on the path that was not expanded), never reached the branch, or scored the
    node and lost it to the cap or the zero filter. These three are kept apart, since a node
    that was never scored is no evidence against it.
    """
    if target in prediction.scores:
        return " Below the decision threshold."
    if detail.edges:
        note = ""
        block = next((e for e in edges if e.node != target and e.pruning != "expanded"), None)
        if block:
            note += f" Blocked at {block.node} ({block.pruning})."
        if not detail.direct and not any(e.node == target for e in edges):
            note += " Branch never visited."
        elif not block:
            note += " Scored but omitted by the score cap or zero filter."
        return note
    if model.info.name != "name-match" or matches:
        return " Outside the retained scores."
    return ""


def _check_spans(evidence: Evidence, text: str) -> None:
    """Refuse evidence whose spans leave the visible text or carry effects that are no numbers."""
    limit = len(text) if evidence.visible_end is None else evidence.visible_end
    if not 0 <= limit <= len(text) or any(
        not 0 <= s.start < s.end <= limit or not math.isfinite(s.effect) for s in evidence.spans
    ):
        raise ConfigError("Evidence exceeds the visible text. Check the original offsets.")
