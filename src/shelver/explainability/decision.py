# explainability/decision.py
"""Read the actual threshold, path and first blocking decision from a prediction.

A missing candidate may have been pruned before any pass reached it. Keep this distinct from
an observed zero and from a scored candidate removed by the output cap.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from shelver.errors import ConfigError, CorpusError
from shelver.explainability.result import Evidence, Explainer, Explanation, Span
from shelver.predictions import Prediction
from shelver.preprocessing import as_corpus

if TYPE_CHECKING:
    from shelver.methods.base import Classifier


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
    """Explain one target using a single prediction and optional bounded rescoring."""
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
        status = (
            "assigned"
            if target in p.raw_labels
            else "ancestor"
            if target in p.labels
            else "unselected"
        )
        edges = tuple(e for n in path for e in detail.edges if e.node == n)
        matches = tuple(Span(a, b, 1.0) for n, a, b in detail.matches if n == target)
        reason = detail.rule
        if detail.direct:
            direct_scores = dict(detail.direct)
            if target in direct_scores:
                reason += f" Retrieved direct score {direct_scores[target]:.5g}."
            else:
                reason += " No direct pass for this node."
            reason += " Keep the larger of the path and weighted direct scores, then raise ancestors to their best child."
            if not any(edge.node == target for edge in edges):
                reason += " The walk never visited this node."

        if model.info.name == "name-match" and hasattr(model, "match_rule"):
            reason = model.match_rule(target) if matches else "No match for this name."
        if status == "ancestor":
            reason += " Added by ancestor closure."
        elif status == "unselected":
            if target in p.scores:
                reason += " Below the decision threshold."
            elif detail.edges:
                block = next(
                    (e for e in edges if e.node != target and e.pruning != "expanded"), None
                )
                if block:
                    reason += f" Blocked at {block.node} ({block.pruning})."
                if not detail.direct and not any(e.node == target for e in edges):
                    reason += " Branch never visited."
                elif not block:
                    reason += " Scored but omitted by the score cap or zero filter."
            elif model.info.name != "name-match" or matches:
                reason += " Outside the retained scores."
        return Explanation(
            target,
            p.taxonomy.path_text(target),
            status,
            p.labels,
            p.scores.get(target),
            trace.threshold,
            reason.strip(),
            edges,
            Evidence("decision", matches),
            document.text,
            inspect,
        )

    result = inspect(node)
    if method == "decision":
        return result
    if callable(method):
        ev = method(document.text, node, p)
    else:
        ev = model._evidence(document, node, p, method, seed, perturbations)
    limit = len(document.text) if ev.visible_end is None else ev.visible_end
    if not 0 <= limit <= len(document.text) or any(
        not 0 <= s.start < s.end <= limit or not math.isfinite(s.effect) for s in ev.spans
    ):
        raise ConfigError("Evidence exceeds the visible text. Check the original offsets.")
    return replace(result, evidence=ev)
