# explainability/result.py
"""Results for exact decisions and estimated text effects.

The decision uses the classifier's threshold. Signed effects refer to one local score and
cannot be read as changes to the final probability of an assignment.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from html import escape
from typing import Any

from hmlc.inference import Edge
from hmlc.predictions import Prediction


@dataclass(frozen=True)
class Span:
    """A half-open interval of the original text with a signed effect.

    Attributes:
        start: The first character of the span.
        end: The character after its last.
        effect: The estimated change of the local score that the span causes, in the units of
            the evidence (``Evidence.units``). For a name match it is 1.
    """

    start: int
    end: int
    effect: float


@dataclass(frozen=True)
class Evidence:
    """The target score and the cost and diagnostics of its estimation.

    Attributes:
        method: ``"decision"``, ``"sentence"``, ``"occlusion"``, ``"lime"`` or a custom name.
        spans: The parts of the text with their effects, in reading order.
        units: What an effect measures. The built-in methods measure the logit of the node in
            one pass among its siblings, not the final score of the node.
        passes: The model passes the estimate cost.
        seed: The seed of the local fit, for ``"lime"``.
        perturbations: The number of text variants scored.
        r2: The weighted fit of the local linear model, for ``"lime"``.
        stable: Whether the estimate can be trusted: ``False`` for a local fit of low rank or
            without variance, and for a text without sentences.
        counterfactual: Whether the walk never scored the node, so that the estimate forced a
            decision the prediction did not make.
        visible_end: The number of characters the model could read; spans end before it.
        chunk: The siblings scored together with the node.
        labels: Their label texts.
    """

    method: str
    spans: tuple[Span, ...] = ()
    units: str = "local logit"
    passes: int = 0
    seed: int | None = None
    perturbations: int = 0
    r2: float | None = None
    stable: bool = True
    counterfactual: bool = False
    visible_end: int | None = None
    chunk: tuple[str, ...] = ()
    labels: tuple[str, ...] = ()


Explainer = Callable[[str, str, Prediction], Evidence]
"""A function of original text, target node and traced prediction."""


@dataclass(frozen=True, repr=False)
class Explanation:
    """One exact decision with an optional estimate of the evidence for its local score.

    Attributes:
        node: The node that is explained.
        path: The names along its path.
        status: ``"assigned"`` (its score reaches the threshold), ``"ancestor"`` (predicted only
            because a descendant is) or ``"unselected"``.
        labels: All predicted labels of the document.
        score: The retained score of the node, as the threshold sees it; ``None`` if the
            prediction did not retain the node.
        threshold: The decision threshold of the prediction.
        reason: The rule and the cause of the status, in words.
        edges: The scored edges along the path of the node, from the top level down.
        evidence: The matches of a name, or the estimated effects of parts of the text.
        text: The document text, for rendering; it is not exported.
    """

    node: str
    path: str
    status: str
    labels: tuple[str, ...]
    score: float | None
    threshold: float
    reason: str
    edges: tuple[Edge, ...]
    evidence: Evidence
    text: str = field(repr=False)
    _alternative: Callable[[str], Explanation] = field(repr=False, compare=False)

    @property
    def spans(self) -> tuple[Span, ...]:
        """Offsets in the original document, in reading order."""
        return self.evidence.spans

    def why_not(self, node: str) -> Explanation:
        """Inspect another node in the same prediction without another model call."""
        return self._alternative(node)

    def to_dict(self) -> dict[str, Any]:
        """Export the decision and offsets without the input text."""
        return {
            "node": self.node,
            "path": self.path,
            "status": self.status,
            "labels": self.labels,
            "score": self.score,
            "threshold": self.threshold,
            "reason": self.reason,
            "edges": [asdict(e) for e in self.edges],
            "evidence": asdict(self.evidence),
        }

    def to_html(self) -> str:
        """Render positive evidence only, escaping the document and preserving whitespace."""
        parts = []
        end = 0
        for span in self.spans:
            if span.effect > 0 and span.end > end:
                parts.append(escape(self.text[end : span.start]))
                parts.append(
                    "<mark>" + escape(self.text[max(end, span.start) : span.end]) + "</mark>"
                )
                end = span.end
        parts.append(escape(self.text[end:]))
        return '<div style="white-space:pre-wrap">' + "".join(parts) + "</div>"

    def __repr__(self) -> str:
        score = "no retained score" if self.score is None else f"score {self.score:.5g}"
        lines = [
            f"{self.node} ({self.path}) {self.status}, {score}, threshold {self.threshold:.5g}.",
            self.reason,
            "Predicted labels " + (", ".join(self.labels) or "(none)") + ".",
        ]
        for edge in self.edges:
            product = "pruned" if edge.product is None else f"product {edge.product:.5g}"
            change = f", raised to {edge.raised:.5g}" if edge.raised != edge.local else ""
            cut = (
                f", visible text [0, {edge.visible_end})"
                if edge.visible_end < len(self.text)
                else ""
            )
            lines.append(
                f"Chunk {', '.join(edge.chunk)}. Label {edge.labels[edge.chunk.index(edge.node)]!r}."
            )
            lines.append(
                f"{edge.parent} > {edge.node}  local {edge.local:.5g}{change}, rank {edge.rank}, {product}, {edge.pruning}{cut}."
            )
        ev = self.evidence
        if ev.method != "decision":
            forced = "counterfactual " if ev.counterfactual else ""
            lines.append(
                f"{ev.method} estimates the {forced}{ev.units} effect in {ev.passes} passes."
            )
            if ev.method == "lime":
                lines.append(
                    f"Seed {ev.seed}, {ev.perturbations} combinations, R² {ev.r2}, stable {ev.stable}."
                )
            if not any(s.effect > 0 for s in ev.spans):
                lines.append("No positive evidence.")
        for span in self.spans[:5]:
            effect = "" if ev.method == "decision" else f"{span.effect:+.4g} "
            lines.append(f"{effect}[{span.start}, {span.end}) {self.text[span.start : span.end]!r}")
        return "\n".join(lines)
