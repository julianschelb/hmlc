# explainability/checks.py
"""Check positive highlights against their complement and a reproducible position control.

The local column always sees the recorded label texts. End-to-end predictions rerun the
classifier, including routing, with the original ID, output cap and threshold. Both use the
same visible prefix. A control may overlap a highlight or coincide with it on a short text.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from hmlc.documents import Document
from hmlc.errors import ConfigError
from hmlc.predictions import Prediction

if TYPE_CHECKING:
    from hmlc.methods.hierarchical_gliclass.walker import GLiClassWalker


@dataclass(frozen=True)
class Probe:
    """One intervention, with half-open offsets, local logit and final classification.

    Attributes:
        name: The version of the text: ``"visible"``, ``"only"`` (the highlights alone),
            ``"without"``, ``"random"`` (a control span) or ``"without_random"``.
        offsets: The parts of the original text that this version keeps.
        logit: The local logit of the node for this version, among the recorded siblings.
        score: The final score of the node when the whole classifier reads this version;
            ``None`` if it retains no score.
        labels: The labels the classifier then predicts.
    """

    name: str
    offsets: tuple[tuple[int, int], ...]
    logit: float
    score: float | None
    labels: tuple[str, ...]


def _complement(ranges: tuple[tuple[int, int], ...], length: int) -> tuple[tuple[int, int], ...]:
    starts = [0, *(b for _, b in ranges)]
    ends = [*(a for a, _ in ranges), length]
    return tuple((a, b) for a, b in zip(starts, ends) if a < b)


def check_evidence(
    model: GLiClassWalker,
    doc: Any,
    *,
    node: str,
    prediction: Prediction,
    method: str = "sentence",
    seed: int = 1,
) -> tuple[Probe, ...]:
    """Rescore five views of one trace with a local GLiClass explanation.

    The random control samples nonoverlapping character spans with the same lengths and start
    quartiles, preserving the order of the highlights. A missing positive highlight yields an
    empty highlights view. Compare the returned offsets to detect uninformative controls.

    Args:
        model: The live classifier that produced the trace.
        doc: The same single input.
        node: Target of the local logit and the final score.
        prediction: The result of calling ``predict(..., trace=True)``.
        method: A built-in local evidence method.
        seed: Seed for the control and for LIME.
    """
    from hmlc.methods.hierarchical_gliclass.inspection import local_logits

    result = model.explain(doc, node=node, method=method, prediction=prediction, seed=seed)
    ev, trace = result.evidence, prediction.trace
    if not ev.chunk or ev.visible_end is None or trace is None:
        raise ConfigError("Choose sentence, occlusion or lime with a traced GLiClass decision.")
    n = ev.visible_end
    chosen = tuple((s.start, s.end) for s in ev.spans if s.effect > 0)
    rng = random.Random(seed)
    control = []
    prev = 0
    width = max(1, (n + 3) // 4)
    for i, (a, b) in enumerate(chosen):
        upper = chosen[i + 1][0] if i + 1 < len(chosen) else n
        left = a // width * width
        start = rng.randint(max(prev, left), min(left + width - 1, upper - (b - a)))
        prev = start + b - a
        control.append((start, prev))
    views = {
        "visible": ((0, n),) if n else (),
        "only": chosen,
        "without": _complement(chosen, n),
        "random": tuple(control),
        "without_random": _complement(tuple(control), n),
    }
    texts = ["".join(result.text[a:b] for a, b in ranges) for ranges in views.values()]
    logits = local_logits(model.scorer, texts, ev.labels, ev.chunk.index(node))
    rows = []
    for (name, offsets), text, logit in zip(views.items(), texts, logits, strict=True):
        p = model.predict(Document(prediction.id, text), top=trace.top, threshold=trace.threshold)[
            0
        ]
        rows.append(Probe(name, offsets, logit, p.scores.get(node), p.labels))
    return tuple(rows)
