"""Check fold separation and report identity independently of threshold tuning."""

import pytest

import shelver
from fakes import FakeScorer
from shelver.evaluation import cross_fit


def test_search_on_opposite_fold(data):
    model = shelver.HierarchicalGLiClass(data.taxonomy, scorer=FakeScorer())
    result = cross_fit(model, data.dev)
    assert not model.threshold_tuned and result.predictions.ids == data.dev.ids
    for fold in (0, 1):
        other = shelver.HierarchicalGLiClass(data.taxonomy, scorer=FakeScorer()).tune(
            data.dev[1 - fold :: 2]
        )
        assert result.settings[fold] == other.settings
        assert result.predictions[fold::2].labels == other.predict(data.dev[fold::2]).labels
    with pytest.raises(shelver.CorpusError):
        cross_fit(model, data.test)


def test_paired_versions(data):
    m = shelver.NameMatch(data.taxonomy).tune(data.dev)
    report = m.evaluate(data.test)
    rows = data.test.to_records()
    rows[0]["text"] = "Changed text."
    with pytest.raises(shelver.CorpusError):
        report.compare(m.evaluate(rows))
    data.taxonomy.add_node("SPC", "SP", "Cosmology")
    with pytest.raises(shelver.CorpusError):
        report.compare(m.evaluate(data.test))


def test_cover_counts(taxonomy):
    gold = shelver.Corpus.from_records(
        [dict(id="1", text="t", labels=["S", "SP"]), dict(id="2", text="u", labels=["A"])],
        taxonomy=taxonomy,
    )
    p = shelver.Predictions(gold.ids, [{"SP": 0.9}, {"S": 0.8}], taxonomy=taxonomy, threshold=0.5)
    r = shelver.evaluate(p, gold)
    assert (
        r.hf1 == pytest.approx(2 / 3)
        and r.h_precision == pytest.approx(2 / 3)
        and r.h_recall == pytest.approx(2 / 3)
    )
    assert r.macro_f1 == pytest.approx((2 / 3 + 1 + 0) / 3)
    assert r.nodes_per_level == {1: 2, 2: 1}


def test_partial_prediction_file(data):
    m = shelver.NameMatch(data.taxonomy).tune(data.dev)
    p = m.predict(data.test)
    with pytest.raises(shelver.CorpusError, match="prediction"):
        shelver.evaluate(p, data.test).compare(shelver.evaluate(p[:-1], data.test))
