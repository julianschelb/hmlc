# calibration/policy.py
"""Fit thresholds on calibration documents and inspect a disjoint pool of candidate pairs.

Release decisions apply to the uninspected pairs of a group only. They are never closed over
ancestors. Evaluating a completed audit is separate from selecting or judging any pair.

A pair is one document with one candidate node. Pairs are grouped by the training frequency of
their node (the four bands of ``hmlc.evaluation.bands``), and each group is decided on its own:

- The three sparse bands (fewer than 100 training documents) get a score cut from the design
  set (``_cut``). In the pool, a uniform sample of the pairs above the cut is judged, an exact
  bound on the errors among the rest follows (``errors_upper``), and the rest is released only
  if the bound meets the target of the policy.
- The frequent band uses a fixed sequence of cuts and a test on the design documents
  (``frequent_cut``); nothing is inspected there.

Every number is a statement about a group of pairs. None is a probability for a single pair or
a guarantee for a single document.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from types import MappingProxyType

import numpy as np

from hmlc.calibration.bounds import GRID, Counts, errors_upper, frequent_cut
from hmlc.corpus import Corpus
from hmlc.errors import ConfigError, CorpusError
from hmlc.evaluation.bands import band_of
from hmlc.predictions import Predictions
from hmlc.preprocessing import as_corpus

Pair = tuple[str, str]
"""A document id and a candidate node."""
Judge = Callable[[str, str], bool]
"""A judgement of one pair: whether the node applies to the document."""

MIN_DESIGN_PAIRS = 10
"""The fewest design pairs above a score for it to become the cut of a sparse band."""
DESIGN_PRECISION = {"audit80": Fraction(90, 100), "probation": Fraction(85, 100)}
"""The precision a sparse cut must reach on the design pairs, per policy."""
RELEASE_TENTHS = {"audit80": 8, "probation": 9}
"""The lower bound on the precision of the uninspected pairs that releases them, in tenths."""
PROBATION_SAMPLE = 10
"""Pairs judged per node under ``"probation"``; a node needs more candidates than this."""
PROBATION_ERRORS = 1
"""The most wrong pairs in that sample for the node to stay in the audit."""
FREQUENT_TARGET = 0.9
"""The precision that the test of the frequent band checks; reported as its bound."""


@dataclass(frozen=True)
class AuditReport:
    """Pooled precision, recall against every gold pair and retention, all on the unit scale.

    Attributes:
        precision: The share of released pairs that are gold; ``None`` if nothing was released.
        recall: The released gold pairs divided by all gold pairs of the pool, including the
            pairs that were never candidates.
        retention: The released pairs divided by all candidate pairs.
        accepted: The number of released pairs.
        inspected: The number of judged pairs.
        abstained: The number of candidate pairs neither released nor judged.
        gold: The number of gold pairs of the pool.
    """

    precision: float | None
    recall: float | None
    retention: float | None
    accepted: int
    inspected: int
    abstained: int
    gold: int


@dataclass(frozen=True)
class Audit:
    """A fixed release decision with per-band lower bounds and explicit review workload.

    Attributes:
        accepted: The released pairs; none of them was judged.
        inspected: The judged pairs. They are not released, whatever the judgement.
        abstained: The remaining candidate pairs.
        lower: Per band, the lower bound on the precision of its uninspected pairs above the
            cut (three sparse bands), then the tested target of the frequent band. ``None``
            where no check was possible.
        cuts: The score cut of each of the four bands, ``None`` for a band without one.
        confidence: One minus the tail probability of each band's bound.
        ids: The document ids of the pool, in order.
        fingerprint: The fingerprint of the taxonomy.
    """

    accepted: tuple[Pair, ...]
    inspected: tuple[Pair, ...]
    abstained: tuple[Pair, ...]
    lower: tuple[float | None, ...]
    cuts: tuple[float | None, ...]
    confidence: float
    ids: tuple[str, ...]
    fingerprint: str

    def evaluate(self, gold: Corpus) -> AuditReport:
        """Measure only after the release decision is fixed, using all gold as denominator."""
        if (
            gold.ids != self.ids
            or gold.taxonomy is None
            or gold.taxonomy.fingerprint != self.fingerprint
        ):
            raise CorpusError("Use the same ordered pool and taxonomy for the audit.")
        truth = as_corpus(gold, labelled=True, what="audit evaluation").gold()
        correct = sum(n in truth[i] for i, n in self.accepted)
        gold_pairs = sum(map(len, truth.values()))
        accepted = len(self.accepted)
        candidates = accepted + len(self.inspected) + len(self.abstained)
        return AuditReport(
            precision=correct / accepted if accepted else None,
            recall=correct / gold_pairs if gold_pairs else None,
            retention=accepted / candidates if candidates else None,
            accepted=accepted,
            inspected=len(self.inspected),
            abstained=len(self.abstained),
            gold=gold_pairs,
        )


def _groups(rows: Predictions, counts: Mapping[str, int]) -> list[dict[Pair, float]]:
    """The candidate pairs with their raw scores, split into the four training-frequency bands."""
    groups: list[dict[Pair, float]] = [{} for _ in range(4)]
    for p in rows:
        for node, score in (p.raw_scores or p.scores).items():
            if node not in rows.taxonomy or not 0 <= score <= 1:
                raise ConfigError(
                    "Check node membership and finite raw scores between zero and one."
                )
            groups[band_of(counts.get(node, 0))][p.id, node] = score
    return groups


def _counts(ids: tuple[str, ...], scores: dict[Pair, float]) -> Counts:
    """Per document (row) and cut of ``GRID`` (column), the pairs with a score at or above it."""
    positions = {i: j for j, i in enumerate(ids)}
    hist = np.zeros((len(ids), len(GRID) + 1), dtype=np.int64)
    for (doc, _), score in scores.items():
        hist[positions[doc], np.searchsorted(-GRID, -score)] += 1
    return hist[:, :-1].cumsum(axis=1)


def _cut(
    rows: dict[Pair, float], truth: Mapping[str, frozenset[str]], target: Fraction
) -> float | None:
    """The lowest score whose design pairs at or above it reach the target precision.

    The pairs are read from the best score down. A score is a candidate cut only at the end of
    its block of equal scores, so that a cut never splits a tie, and only once at least
    ``MIN_DESIGN_PAIRS`` pairs lie above it. The comparison ``correct / k >= target`` is made in
    whole numbers. ``None`` means that no score qualifies and the band stays with a human.
    """
    ordered = sorted(rows, key=rows.__getitem__, reverse=True)
    chosen = None
    correct = 0
    for k, (i, n) in enumerate(ordered, 1):
        correct += n in truth[i]
        if k < len(ordered) and rows[ordered[k]] == rows[i, n]:
            continue
        if k >= MIN_DESIGN_PAIRS and correct * target.denominator >= target.numerator * k:
            chosen = rows[i, n]
    return chosen


# =============================================================================
# Acceptance policy
# =============================================================================


@dataclass(frozen=True)
class AcceptancePolicy:
    """Thresholds for a fixed raw scorer and design counts for the frequent-label test.

    Attributes:
        cuts: The score cut of each sparse band; ``None`` where the band stays with a human.
        counts: The training documents per node, which assign a pair to its band.
        design_ids: The ids of the design documents, which a pool must not contain.
        fingerprint: The fingerprint of the taxonomy.
        policy: ``"human"``, ``"audit80"`` or ``"probation"``.
        inspect: The most pairs judged per sparse band.
        seed: The seed of the samples.
        delta: The one-sided tail probability of each band's bound.
    """

    cuts: tuple[float | None, ...]
    counts: Mapping[str, int]
    design_ids: frozenset[str]
    fingerprint: str
    policy: str
    inspect: int
    seed: int
    delta: float
    _accepted: Counts = field(repr=False, compare=False)
    _wrong: Counts = field(repr=False, compare=False)

    @classmethod
    def fit(
        cls,
        design: Predictions,
        gold: Corpus,
        *,
        counts: Mapping[str, int],
        policy: str = "audit80",
        inspect: int = 200,
        seed: int = 1,
        delta: float = 0.025,
    ) -> AcceptancePolicy:
        """Choose sparse cuts using complete tie blocks and at least ten design pairs.

        Args:
            design: Raw score candidates on held-out calibration documents.
            gold: Fully labelled calibration documents in the same order.
            counts: Training frequency of each node.
            policy: Sparse-group policy, one of human, audit80 or probation.
            inspect: Maximum uniform audit sample per sparse group.
            seed: Seed for the uniform samples without replacement.
            delta: One-sided tail probability per band.

        Raises:
            ConfigError: For an unknown policy, ``inspect`` below 1, ``delta`` outside (0, 1),
                or a score outside [0, 1].
            CorpusError: If ``gold`` and ``design`` differ in their ordered ids or taxonomy.
        """
        if policy not in {"human", "audit80", "probation"} or inspect < 1 or not 0 < delta < 1:
            raise ConfigError(
                "Check policy, positive sample size and tail probability: policy must be human, "
                f"audit80 or probation, inspect at least 1 and delta between 0 and 1, not "
                f"{policy!r}, {inspect} and {delta}."
            )
        if (
            gold.ids != design.ids
            or gold.taxonomy is None
            or gold.taxonomy.fingerprint != design.taxonomy.fingerprint
        ):
            raise CorpusError("Pair calibration scores with the same ordered IDs and taxonomy.")
        truth = as_corpus(gold, labelled=True, what="calibration set").gold()
        groups = _groups(design, counts)
        cuts = tuple(
            _cut(group, truth, DESIGN_PRECISION[policy]) if policy != "human" else None
            for group in groups[:3]
        )
        frequent = groups[3]
        wrong = {(i, n): s for (i, n), s in frequent.items() if n not in truth[i]}
        return cls(
            cuts=cuts,
            counts=MappingProxyType(dict(counts)),
            design_ids=frozenset(gold.ids),
            fingerprint=design.taxonomy.fingerprint,
            policy=policy,
            inspect=inspect,
            seed=seed,
            delta=delta,
            _accepted=_counts(design.ids, frequent),
            _wrong=_counts(design.ids, wrong),
        )

    def apply(self, pool: Predictions, *, judge: Judge | None = None) -> Audit:
        """Inspect a uniform sample and release only qualifying uninspected pairs.

        The callback receives only the ID and node to inspect. Supply a real judgement
        for each sampled pair. No gold from the rest of the pool enters the decision.

        Args:
            pool: The candidates of documents that are not in the design set.
            judge: Returns whether a node applies to a document. Needed as soon as a sparse
                band has candidates above its cut.

        Returns:
            The released, judged and remaining pairs with the bounds of each band.

        Raises:
            CorpusError: For a pool that shares documents with the design set, or has another
                taxonomy.
            ConfigError: Without ``judge`` where a sample is due, or for a judgement that is
                not ``True`` or ``False``.
        """
        if self.design_ids.intersection(pool.ids) or pool.taxonomy.fingerprint != self.fingerprint:
            raise CorpusError("Use a disjoint pool with the same taxonomy as the design set.")
        groups = _groups(pool, self.counts)
        rng = np.random.default_rng(self.seed)
        released: list[Pair] = []
        inspected: list[Pair] = []
        bounds: list[float | None] = []

        def sample(rows: list[Pair], size: int) -> tuple[list[Pair], int]:
            """Judge a uniform sample; returns the pairs not judged and the errors found."""
            if judge is None:
                raise ConfigError("Supply judge(document_id, node) for the sparse audit.")
            indices = set(rng.choice(len(rows), size, replace=False).tolist())
            errors = 0
            remaining = []
            for j, pair in enumerate(rows):
                if j in indices:
                    value = judge(*pair)
                    if not isinstance(value, (bool, np.bool_)):
                        raise ConfigError("Return True or False for every inspected pair.")
                    errors += int(not value)
                    inspected.append(pair)
                else:
                    remaining.append(pair)
            return remaining, errors

        # The sparse bands: judge a sample above the cut, bound the errors of the rest.
        for group, cut in zip(groups[:3], self.cuts):
            candidates = [pair for pair, s in group.items() if cut is not None and s >= cut]
            if self.policy == "probation":
                # First a small sample per node; a node with too many errors, or with too few
                # candidates to sample, leaves the audit.
                by_node: dict[str, list[Pair]] = {}
                for pair in candidates:
                    by_node.setdefault(pair[1], []).append(pair)
                candidates = []
                for node in sorted(by_node):
                    if len(by_node[node]) > PROBATION_SAMPLE:
                        rest, errors = sample(by_node[node], PROBATION_SAMPLE)
                        if errors <= PROBATION_ERRORS:
                            candidates.extend(rest)
            size = len(candidates)
            sampled = min(size, self.inspect)
            if not sampled:
                bounds.append(None)
                continue
            rest, errors = sample(candidates, sampled)
            # With confidence 1 - delta, at most this many of the pairs not judged are wrong.
            wrong_rest = errors_upper(size, sampled, errors, self.delta) - errors
            bounds.append(1 - wrong_rest / len(rest) if rest else None)
            # Release if the bound on the precision of the rest reaches the target, which is
            # wrong_rest / len(rest) <= 1 - tenths / 10, compared in whole numbers.
            tenths = RELEASE_TENTHS.get(self.policy, RELEASE_TENTHS["audit80"])
            if rest and 10 * wrong_rest <= (10 - tenths) * len(rest):
                released.extend(rest)
        # The frequent band: the loosest cut of the fixed sequence that passes the design test.
        frequent = frequent_cut(
            self._accepted, self._wrong, _counts(pool.ids, groups[3]), self.delta
        )
        if frequent is not None:
            released.extend(pair for pair, s in groups[3].items() if s >= frequent)
        bounds.append(FREQUENT_TARGET if frequent is not None else None)
        done = set(released) | set(inspected)
        abstained = tuple(pair for group in groups for pair in group if pair not in done)
        return Audit(
            accepted=tuple(released),
            inspected=tuple(inspected),
            abstained=abstained,
            lower=tuple(bounds),
            cuts=(*self.cuts, frequent),
            confidence=1 - self.delta,
            ids=pool.ids,
            fingerprint=self.fingerprint,
        )
