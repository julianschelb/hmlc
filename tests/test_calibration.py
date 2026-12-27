"""Check exact tail inversion and decisions about uninspected pairs independently."""

from math import comb

import pytest

import shelver
from shelver.calibration import AcceptancePolicy, errors_upper


def test_exact_bound():
    for n in range(1, 10):
        for m in range(n + 1):
            for k in range(m + 1):

                def tail(errors):
                    return sum(
                        comb(errors, i) * comb(n - errors, m - i) for i in range(k + 1)
                    ) / comb(n, m)

                assert errors_upper(n, m, k, 0.1) == max(i for i in range(n + 1) if tail(i) > 0.1)


def sample(taxonomy, n, prefix):
    docs = shelver.Corpus(
        [shelver.LabelledDocument(f"{prefix}{i}", str(i), {"S", "SP"}) for i in range(n)],
        taxonomy=taxonomy,
    )
    return shelver.Predictions(docs.ids, [{"S": 0.95} for d in docs], taxonomy=taxonomy), docs


@pytest.mark.parametrize("size,correct,accepted", [(5, True, 0), (100, False, 0), (100, True, 60)])
def test_audit(taxonomy, size, correct, accepted):
    design, gold = sample(taxonomy, 20, "d")
    pool, test = sample(taxonomy, size, "p")
    rule = AcceptancePolicy.fit(design, gold, counts={}, inspect=40)
    seen = []

    def judge(i, n):
        seen.append((i, n))
        return correct

    audit = rule.apply(pool, judge=judge)
    assert len(set(seen)) == len(seen) == min(40, size)
    assert not set(seen).intersection(audit.accepted)
    assert len(audit.accepted) == accepted
    report = audit.evaluate(test)
    assert report.precision == (1 if accepted else None)
    assert report.recall == accepted / (2 * size)
    assert report.retention == accepted / size
    with pytest.raises(shelver.CorpusError):
        rule.apply(design, judge=judge)


def test_tied_cut_and_empty_group(taxonomy):
    design, gold = sample(taxonomy, 12, "d")
    wrong = shelver.Corpus(
        [
            *gold[:10],
            shelver.LabelledDocument("d10", "10", {"A"}),
            shelver.LabelledDocument("d11", "11", {"A"}),
        ],
        taxonomy=taxonomy,
    )
    rule = AcceptancePolicy.fit(design, wrong, counts={})
    assert rule.cuts[0] is None
    result = rule.apply(sample(taxonomy, 50, "p")[0], judge=lambda *_: True)
    assert not result.accepted and not result.inspected


def test_frequent_sequence(taxonomy):
    design, gold = sample(taxonomy, 500, "d")
    rule = AcceptancePolicy.fit(design, gold, counts={"S": 100})
    result = rule.apply(sample(taxonomy, 200, "p")[0])
    assert len(result.accepted) == 200 and not result.inspected


def test_probation_and_review(taxonomy):
    design, gold = sample(taxonomy, 30, "d")
    pool, _ = sample(taxonomy, 120, "p")
    rule = AcceptancePolicy.fit(design, gold, counts={}, policy="probation", inspect=60)
    with pytest.raises(shelver.ConfigError):
        rule.apply(pool)
    with pytest.raises(shelver.ConfigError):
        rule.apply(pool, judge=lambda i, n: None)
    failed = rule.apply(pool, judge=lambda i, n: False)
    assert len(failed.inspected) == 10 and not failed.accepted
    accepted = rule.apply(pool, judge=lambda i, n: True)
    assert len(accepted.inspected) == 70 and len(accepted.accepted) == 50
    assert accepted.lower[0] >= 0.9 and not accepted.abstained


def test_walk_policy(data):
    from fakes import FakeScorer
    from shelver.calibration import WalkCalibration

    model = shelver.HierarchicalGLiClass(data.taxonomy, scorer=FakeScorer())
    model.tune(data.dev[:2])
    model.label_counts = data.train.label_counts()
    with pytest.raises(shelver.CorpusError):
        WalkCalibration.fit(model, data.test)
    rule = WalkCalibration.fit(model, data.dev[2:], policy="human")
    assert rule.weight in (0, 0.6, 0.8, 1)
    audit = rule.apply(data.test)
    assert not audit.accepted and audit.evaluate(data.test).precision is None
    assert len(audit.abstained) == sum(len(row) for row in model.decisions(data.test))
    model.tune(data.dev[:2])
    with pytest.raises(shelver.ConfigError):
        rule.apply(data.test)
