# predictions.py
"""Predictions: node scores per document, a threshold, and the labels they give.

Every method returns ``Predictions``, one ``Prediction`` per document. A prediction keeps
the scores of the best nodes (200 by default, as in the research format) and the threshold of the
model. Its ``labels`` are the nodes whose score reaches the threshold, with their
ancestors added, which is how the evaluation of the paper reads a prediction. ``Prediction.top``
gives the best candidates for a reviewer.

A prediction holds only the nodes it retained. A node that is missing from ``scores`` was never
visited, scored 0 or fell below the cap of ``top`` nodes; the scores alone cannot tell these
apart. ``model.predict(docs, trace=True)`` records what a method visited, and
``model.explain(doc, node=...)`` reads it.

Example:
    ```python
    import hmlc

    data = hmlc.load_example()
    model = hmlc.load_model("name-match", data.taxonomy)
    model.tune_threshold(data.dev)
    predictions = model.predict(["How jazz shaped American poetry"])
    predictions[0].labels      # ('A', 'AL', 'AM', 'ALP', 'AMJ')
    predictions[0].top(2)      # the two best candidates, with names, paths and status
    predictions.to_jsonl("predictions.jsonl.gz")   # the research format
    ```
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, overload

from hmlc.errors import CorpusError, NotFittedError, UnknownDocumentError, did_you_mean
from hmlc.inference import Trace
from hmlc.io import read_jsonl, write_jsonl
from hmlc.taxonomy import Taxonomy

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

TOP_NODES = 200
"""Nodes kept per document by default, as in the research prediction format."""


def top_scores(scores: Mapping[str, float], top: int | None = TOP_NODES) -> dict[str, float]:
    """The ``top`` best nodes of a document (all for ``None``), best first; ties by node id.

    Among equal scores at the cap, the nodes with the smaller ids are kept. ``top_columns``
    keeps the earlier columns instead; the two rules differ on purpose.
    """
    return dict(sorted(scores.items(), key=_by_score)[:top])


def top_columns(matrix: np.ndarray, nodes: Sequence[str], top: int) -> list[dict[str, float]]:
    """The ``top`` best columns of every row of a score matrix as node scores, best first.

    Ties keep the order of the columns, as the stable sort of the research code. With the
    columns in the order of the taxonomy, equal scores at the cap keep the nodes that come first
    in the taxonomy, where ``top_scores`` would keep the smaller ids.
    """
    import numpy as np

    k = min(top, matrix.shape[1])
    return [
        {nodes[i]: float(row[i]) for i in np.argsort(-row, kind="stable")[:k]} for row in matrix
    ]


# =============================================================================
# Candidate
# =============================================================================


@dataclass(frozen=True)
class Candidate:
    """A node proposed for a document, as a reviewer sees it.

    Attributes:
        node: The node id.
        name: The node name.
        path: The names along the path, such as ``'Science > Physics > Astrophysics'``.
        level: The level of the node.
        score: The score of the node for the document, between 0 and 1.
        selected: Whether the node is among the predicted labels; ``None`` without a threshold.
        threshold: The decision threshold of the prediction, if it has one.
        status: ``"assigned"`` if the node's own score reaches the threshold, ``"ancestor"`` if
            the node is predicted only because a descendant is, and ``"candidate"`` otherwise.
        raw_score: The score before a per-document normalisation. It equals ``score`` for a
            method that does not normalise.
    """

    node: str
    name: str
    path: str
    level: int
    score: float
    selected: bool | None = None
    threshold: float | None = None
    status: str = "candidate"
    raw_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Export the candidate, including its decision status."""
        return asdict(self)

    def __repr__(self) -> str:
        return (
            f"Candidate({self.node!r}, {self.path!r}, level={self.level}, "
            f"score={self.score:.4g}, raw={self.raw_score}, {self.status}, threshold={self.threshold})"
        )


# =============================================================================
# Prediction
# =============================================================================


@dataclass(frozen=True, repr=False)
class Prediction:
    """The scores of one document and the labels they give at a threshold.

    Attributes:
        id: The document id.
        scores: Node to score for the retained nodes, best first, ties by node id. A node
            that is missing was not retained; it counts as 0 for the labels.
        threshold: The decision threshold, or ``None`` if none is known yet.
        taxonomy: The taxonomy the nodes belong to.
        trace: The details of the decision, for a prediction made with ``trace=True``.
        raw_scores: The scores before a per-document normalisation; the same as ``scores`` for
            a method that does not normalise.
    """

    id: str
    scores: Mapping[str, float]
    threshold: float | None
    taxonomy: Taxonomy = field(compare=False)
    trace: Trace | None = field(default=None, compare=False)
    raw_scores: Mapping[str, float] | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        ordered = sorted(((str(n), float(s)) for n, s in self.scores.items()), key=_by_score)
        if not math.isfinite(sum(score for _, score in ordered)):
            # A sum that is no finite number hides a score that is none (or an overflow).
            for node, score in ordered:
                if not math.isfinite(score):
                    raise CorpusError(
                        f"document {self.id!r}: node {node!r} has the score {score!r}. Scores "
                        "must be finite numbers; check what the model returns for this document."
                    )
        object.__setattr__(self, "scores", MappingProxyType(dict(ordered)))

        raw = self.scores if self.raw_scores is None else MappingProxyType(dict(self.raw_scores))
        object.__setattr__(self, "raw_scores", raw)

    def to_dict(self) -> dict[str, Any]:
        """Export scores and decisions without text, model state or traces."""
        return {
            "id": self.id,
            "threshold": self.threshold,
            "scores": dict(self.scores),
            "candidates": [c.to_dict() for c in self.top(None)],
            "labels": list(self.labels) if self.threshold is not None else None,
            "raw_labels": list(self.assigned_labels) if self.threshold is not None else None,
        }

    @property
    def assigned_labels(self) -> tuple[str, ...]:
        """The nodes whose own score reaches the threshold, before their ancestors are added.

        These are the candidates with the status ``"assigned"``. ``labels`` adds their ancestors.
        """
        threshold = self._threshold()
        return tuple(n for n, s in self.scores.items() if s >= threshold and n in self.taxonomy)

    @property
    def raw_labels(self) -> tuple[str, ...]:
        """The earlier name of ``assigned_labels``."""
        return self.assigned_labels

    @property
    def labels(self) -> tuple[str, ...]:
        """The predicted nodes: those at or above the threshold, with all their ancestors.

        Ordered by level, then by score, best first.
        """
        closed = self.taxonomy.close(self.assigned_labels)
        return tuple(
            sorted(closed, key=lambda n: (self.taxonomy.level(n), -self.scores.get(n, 0.0), n))
        )

    @property
    def is_consistent(self) -> bool:
        """Whether the nodes at or above the threshold already contain all their parents."""
        return self.taxonomy.is_closed(self.assigned_labels)

    def top(self, k: int | None = 5) -> list[Candidate]:
        """The ``k`` best candidates (all for ``None``), best first.

        Nodes that are no longer in the taxonomy are skipped.
        """
        tax = self.taxonomy
        if k is not None and k <= 0:
            return []
        has_threshold = self.threshold is not None
        labels = set(self.labels) if has_threshold else set()
        assigned = set(self.assigned_labels) if has_threshold else set()
        raw_scores = self.raw_scores or {}
        out = []
        for node, score in self.scores.items():
            if node not in tax:
                continue
            if node in assigned:
                status = "assigned"
            elif node in labels:
                status = "ancestor"
            else:
                status = "candidate"
            out.append(
                Candidate(
                    node=node,
                    name=tax.name(node),
                    path=tax.path_text(node),
                    level=tax.level(node),
                    score=score,
                    selected=node in labels if has_threshold else None,
                    threshold=self.threshold,
                    status=status,
                    raw_score=raw_scores.get(node, score),
                )
            )
            if k is not None and len(out) >= k:
                break
        return out

    def with_threshold(self, threshold: float | None) -> Prediction:
        """The same scores with another threshold.

        The copy has no trace: a trace belongs to the threshold it was recorded with.
        """
        return Prediction(
            self.id, self.scores, threshold, self.taxonomy, raw_scores=self.raw_scores
        )

    def __repr__(self) -> str:
        if self.threshold is None:
            head = f"Prediction({self.id!r}, no threshold)"
            labels: set[str] = set()
        else:
            labels = set(self.labels)
            head = (
                f"Prediction({self.id!r}, {len(labels)} labels at threshold {self.threshold:.3g})"
            )
        rows = self.top(max(5, len(labels)))
        width = max((len(c.node) for c in rows), default=0)
        lines = [head]
        for c in rows:
            mark = "+" if c.node in labels else " "
            lines.append(f"  {mark} {c.score:.2f}  {c.node:<{width}}  {c.path}")
        return "\n".join(lines)

    def _threshold(self) -> float:
        if self.threshold is None:
            raise NotFittedError(
                f"the prediction for {self.id!r} has no threshold. Tune one with model.tune_threshold(dev) "
                "or hmlc.tune_threshold, or set one with with_threshold(0.5)."
            )
        return self.threshold


# =============================================================================
# Predictions
# =============================================================================


class Predictions(Sequence[Prediction]):
    """The predictions for a collection of documents, with one shared threshold.

    Index by position or by document id. Export with ``to_frame``, ``to_records`` and
    ``to_jsonl``; read research prediction files with ``read_jsonl``.

    Args:
        ids: The document ids.
        scores: One mapping of node to score per document.
        taxonomy: The taxonomy of the nodes; the predictions keep a copy of it.
        threshold: The decision threshold, if known.
        traces: One trace per document, or ``None`` without traces.
        raw: The scores of every document before a per-document normalisation, or ``None``.

    Raises:
        CorpusError: If ids and score rows differ in number, a score is no finite number, or
            two documents share an id.
    """

    def __init__(
        self,
        ids: Iterable[str],
        scores: Iterable[Mapping[str, float]],
        *,
        taxonomy: Taxonomy,
        threshold: float | None = None,
        traces: Sequence[Trace | None] | None = None,
        raw: Sequence[Mapping[str, float] | None] | None = None,
    ):
        taxonomy = taxonomy.copy()
        try:
            items = [
                Prediction(
                    str(i),
                    s,
                    threshold,
                    taxonomy,
                    traces[j] if traces else None,
                    raw[j] if raw else None,
                )
                for j, (i, s) in enumerate(zip(ids, scores, strict=True))
            ]
        except CorpusError:
            raise
        except (ValueError, IndexError) as error:
            raise CorpusError("Check that each document has one valid score row.") from error
        self._items: tuple[Prediction, ...] = tuple(items)
        self._index: dict[str, int] = {}
        for k, p in enumerate(items):
            if p.id in self._index:
                raise CorpusError(f"document {p.id!r} has two predictions. Keep one per document.")
            self._index[p.id] = k
        self._taxonomy = taxonomy
        self._threshold = threshold

    # ---------- Sequence ----------

    def __len__(self) -> int:
        return len(self._items)

    @overload
    def __getitem__(self, key: int | str) -> Prediction: ...

    @overload
    def __getitem__(self, key: slice) -> Predictions: ...

    def __getitem__(self, key: int | str | slice) -> Prediction | Predictions:
        if isinstance(key, slice):
            part = self._items[key]
            return Predictions(
                [p.id for p in part],
                [p.scores for p in part],
                taxonomy=self._taxonomy,
                threshold=self._threshold,
                traces=[p.trace for p in part],
                raw=[p.raw_scores for p in part],
            )
        if isinstance(key, str):
            if key not in self._index:
                raise UnknownDocumentError(
                    f"no prediction for document {key!r}.{did_you_mean(key, self._index)}"
                )
            return self._items[self._index[key]]
        return self._items[key]

    def __iter__(self) -> Iterator[Prediction]:
        return iter(self._items)

    def __contains__(self, item: object) -> bool:
        if isinstance(item, Prediction):
            return item.id in self._index
        return item in self._index

    # ---------- Properties ----------

    @property
    def ids(self) -> tuple[str, ...]:
        """The document ids, in order."""
        return tuple(self._index)

    @property
    def threshold(self) -> float | None:
        """The shared decision threshold."""
        return self._threshold

    @property
    def taxonomy(self) -> Taxonomy:
        """The taxonomy of the nodes."""
        return self._taxonomy

    @property
    def labels(self) -> list[tuple[str, ...]]:
        """The predicted nodes of every document, ancestors included."""
        return [p.labels for p in self._items]

    def with_threshold(self, threshold: float | None) -> Predictions:
        """The same scores with another threshold, without the traces."""
        return Predictions(
            self.ids,
            [p.scores for p in self._items],
            taxonomy=self._taxonomy,
            threshold=threshold,
            raw=[p.raw_scores for p in self._items],
        )

    # ---------- Export ----------

    def to_frame(self, *, top: int | None = None, predicted_only: bool = False) -> pd.DataFrame:
        """A pandas DataFrame with one row per document and node.

        The columns are ``id, node, name, level, path, score`` and, with a threshold, ``predicted``
        (in the ancestor-closed labels). The rows of a document are its ``top`` best nodes (all
        for ``None``), then its predicted nodes outside them, such as ancestors added by closure,
        which may score 0.

        Args:
            top: Keep the best ``top`` nodes per document, besides the predicted ones.
            predicted_only: Keep only the predicted nodes.

        Raises:
            NotFittedError: For ``predicted_only`` without a threshold.
        """
        import pandas as pd

        if predicted_only and self._threshold is None:
            raise NotFittedError(
                "predicted_only needs a threshold. Set one with with_threshold(0.5), or tune one "
                "with hmlc.tune_threshold."
            )
        tax = self._taxonomy
        about: dict[str, tuple[str, int, str]] = {}  # node: name, level, path; computed once

        def describe(n: str) -> tuple[str, int, str]:
            if n not in about:
                about[n] = (tax.name(n), tax.level(n), tax.path_text(n))
            return about[n]

        columns: dict[str, list[Any]] = {
            k: [] for k in ("id", "node", "name", "level", "path", "score", "predicted")
        }
        for p in self._items:
            labels = set(p.labels) if self._threshold is not None else set()
            nodes = [n for n in p.scores if n in tax][:top]
            nodes += sorted(labels - set(nodes), key=lambda n: (describe(n)[1], n))
            for n in nodes:
                if predicted_only and n not in labels:
                    continue
                name, level, path = describe(n)
                columns["id"].append(p.id)
                columns["node"].append(n)
                columns["name"].append(name)
                columns["level"].append(level)
                columns["path"].append(path)
                columns["score"].append(p.scores.get(n, 0.0))
                columns["predicted"].append(n in labels)
        if self._threshold is None:
            del columns["predicted"]
        return pd.DataFrame(columns)

    def to_records(
        self, *, top: int | None = TOP_NODES, labels: bool = False
    ) -> list[dict[str, Any]]:
        """Records of the research format: ``{"id", "scores": [[node, score], ...]}``.

        Scores of 0 are left out, and the best ``top`` nodes are kept (all for ``None``), as in
        ``docs/FORMAT.md`` of the research repository.

        Args:
            top: The most nodes per document.
            labels: Also add the predicted labels under ``"labels"``; readers of the research
                format ignore the extra key.
        """
        out = []
        for p in self._items:
            items = [[n, s] for n, s in p.scores.items() if s > 0][:top]
            record: dict[str, Any] = {"id": p.id, "scores": items}
            if labels and self._threshold is not None:
                record["labels"] = list(p.labels)
            out.append(record)
        return out

    def to_jsonl(
        self, path: str | Path, *, top: int | None = TOP_NODES, labels: bool = False
    ) -> None:
        """Write the research prediction format, for example ``predictions.jsonl.gz``."""
        write_jsonl(path, self.to_records(top=top, labels=labels))

    @classmethod
    def read_jsonl(
        cls, path: str | Path, taxonomy: Taxonomy, *, threshold: float | None = None
    ) -> Predictions:
        """Read a prediction file of the research format.

        A node listed twice for a document keeps its largest score, which gives the same
        thresholded sets as ``hmc/evaluate.py``.

        Raises:
            CorpusError: For a record without ``id`` or ``scores``, or with a score that is no
                finite number; the message names the line.
        """
        ids, scores = [], []
        for number, record in read_jsonl(path):
            if not isinstance(record, Mapping) or "id" not in record or "scores" not in record:
                raise CorpusError(
                    f"{path}, line {number}: expected a record with 'id' and 'scores', such as "
                    '{"id": "1", "scores": [["A", 0.9], ["A1", 0.7]]}.'
                )
            best: dict[str, float] = {}
            for node, value in record["scores"]:
                node = str(node)
                try:
                    score = float(value)
                except (TypeError, ValueError):
                    score = math.nan
                if not math.isfinite(score):
                    raise CorpusError(
                        f"{path}, line {number}: document {str(record['id'])!r} has the score "
                        f"{value!r} for node {node!r}. Scores must be finite numbers."
                    )
                if score > best.get(node, float("-inf")):
                    best[node] = score
            ids.append(str(record["id"]))
            scores.append(best)
        return cls(ids, scores, taxonomy=taxonomy, threshold=threshold)

    # ---------- Protocols ----------

    def __repr__(self) -> str:
        n = len(self)
        docs = f"{n:,} document" + ("" if n == 1 else "s")
        if self._threshold is None:
            return f"Predictions({docs}, no threshold)"
        per_doc = sum(len(p.labels) for p in self._items) / n if n else 0.0
        return (
            f"Predictions({docs}, threshold {self._threshold:.3g}, "
            f"{per_doc:.1f} labels per document)"
        )


def _by_score(item: tuple[str, float]) -> tuple[float, str]:
    return (-item[1], item[0])
