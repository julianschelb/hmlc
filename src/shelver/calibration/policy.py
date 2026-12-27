# calibration/policy.py
"""Fit thresholds on calibration documents and inspect a disjoint pool of candidate pairs.

Release decisions apply to the uninspected pairs of a group only. They are never closed over
ancestors. Evaluating a completed audit is separate from selecting or judging any pair.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from types import MappingProxyType

import numpy as np

from shelver.calibration.bounds import GRID, Counts, errors_upper, frequent_cut
from shelver.corpus import Corpus
from shelver.errors import ConfigError, CorpusError
from shelver.evaluation.bands import band_of
from shelver.predictions import Predictions
from shelver.preprocessing import as_corpus

Pair = tuple[str, str]
Judge = Callable[[str, str], bool]


@dataclass(frozen=True)
class AuditReport:
    """Pooled precision, recall against every gold pair and retention, all on the unit scale."""

    precision: float | None
    recall: float | None
    retention: float | None
    accepted: int
    inspected: int
    abstained: int
    gold: int


@dataclass(frozen=True)
class Audit:
    """A fixed release decision with per-band lower bounds and explicit review workload."""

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
        total = sum(map(len, truth.values()))
        n = len(self.accepted)
        pool = n + len(self.inspected) + len(self.abstained)
        return AuditReport(
            correct / n if n else None,
            correct / total if total else None,
            n / pool if pool else None,
            n,
            len(self.inspected),
            len(self.abstained),
            total,
        )


def _groups(rows: Predictions, counts: Mapping[str, int]) -> list[dict[Pair, float]]:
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
    positions = {i: j for j, i in enumerate(ids)}
    hist = np.zeros((len(ids), len(GRID) + 1), dtype=np.int64)
    for (doc, _), score in scores.items():
        hist[positions[doc], np.searchsorted(-GRID, -score)] += 1
    return hist[:, :-1].cumsum(axis=1)


def _cut(
    rows: dict[Pair, float], truth: Mapping[str, frozenset[str]], target: Fraction
) -> float | None:
    ordered = sorted(rows, key=rows.__getitem__, reverse=True)
    chosen = None
    correct = 0
    for k, (i, n) in enumerate(ordered, 1):
        correct += n in truth[i]
        if k < len(ordered) and rows[ordered[k]] == rows[i, n]:
            continue
        if k >= 10 and correct * target.denominator >= target.numerator * k:
            chosen = rows[i, n]
    return chosen


# =============================================================================
# Acceptance policy
# =============================================================================


@dataclass(frozen=True)
class AcceptancePolicy:
    """Thresholds for a fixed raw scorer and design counts for the frequent-label test."""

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
        """
        if policy not in {"human", "audit80", "probation"} or inspect < 1 or not 0 < delta < 1:
            raise ConfigError("Check policy, positive sample size and tail probability.")
        if (
            gold.ids != design.ids
            or gold.taxonomy is None
            or gold.taxonomy.fingerprint != design.taxonomy.fingerprint
        ):
            raise CorpusError("Pair calibration scores with the same ordered IDs and taxonomy.")
        truth = as_corpus(gold, labelled=True, what="calibration set").gold()
        groups = _groups(design, counts)
        target = Fraction(85 if policy == "probation" else 90, 100)
        cuts = tuple(
            _cut(group, truth, target) if policy != "human" else None for group in groups[:3]
        )
        frequent = groups[3]
        wrong = {(i, n): s for (i, n), s in frequent.items() if n not in truth[i]}
        return cls(
            cuts,
            MappingProxyType(dict(counts)),
            frozenset(gold.ids),
            design.taxonomy.fingerprint,
            policy,
            inspect,
            seed,
            delta,
            _counts(design.ids, frequent),
            _counts(design.ids, wrong),
        )

    def apply(self, pool: Predictions, *, judge: Judge | None = None) -> Audit:
        """Inspect a uniform sample and release only qualifying uninspected pairs.

        The callback receives only the ID and node to inspect. Supply a real judgement
        for each sampled pair. No gold from the rest of the pool enters the decision.
        """
        if self.design_ids.intersection(pool.ids) or pool.taxonomy.fingerprint != self.fingerprint:
            raise CorpusError("Use a disjoint pool with the same taxonomy as the design set.")
        groups = _groups(pool, self.counts)
        rng = np.random.default_rng(self.seed)
        released: list[Pair] = []
        inspected: list[Pair] = []
        bounds: list[float | None] = []

        def sample(rows: list[Pair], size: int) -> tuple[list[Pair], int]:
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

        for group, cut in zip(groups[:3], self.cuts):
            candidates = [pair for pair, s in group.items() if cut is not None and s >= cut]
            if self.policy == "probation":
                by_node: dict[str, list[Pair]] = {}
                for pair in candidates:
                    by_node.setdefault(pair[1], []).append(pair)
                candidates = []
                for node in sorted(by_node):
                    if len(by_node[node]) > 10:
                        rest, errors = sample(by_node[node], 10)
                        if errors <= 1:
                            candidates.extend(rest)
            size = len(candidates)
            m = min(size, self.inspect)
            if not m:
                bounds.append(None)
                continue
            rest, errors = sample(candidates, m)
            upper = errors_upper(size, m, errors, self.delta) - errors
            bounds.append(1 - upper / len(rest) if rest else None)
            target = 9 if self.policy == "probation" else 8
            if rest and 10 * upper <= (10 - target) * len(rest):
                released.extend(rest)
        frequent = frequent_cut(
            self._accepted, self._wrong, _counts(pool.ids, groups[3]), self.delta
        )
        if frequent is not None:
            released.extend(pair for pair, s in groups[3].items() if s >= frequent)
        bounds.append(0.9 if frequent is not None else None)
        done = set(released) | set(inspected)
        abstained = tuple(pair for group in groups for pair in group if pair not in done)
        return Audit(
            tuple(released),
            tuple(inspected),
            abstained,
            tuple(bounds),
            (*self.cuts, frequent),
            1 - self.delta,
            pool.ids,
            self.fingerprint,
        )
