"""Local interventions and replay must stay bound to the scored input."""

import math

import pytest

import hmlc
from fakes import FakeScorer
from hmlc.explainability import check_evidence
from hmlc.explainability.effects import estimate
from hmlc.preprocessing import sentences


def walker(data, scorer=None, **kwargs):
    return hmlc.HierarchicalGLiClass(data.taxonomy, scorer=scorer or FakeScorer(), **kwargs)


def test_a_traced_prediction_is_reused_and_refused_once_the_model_changes(data):
    model = walker(data, expand_thresholds=(0.9,))
    doc = "Unrelated."
    with pytest.warns(hmlc.HMLCWarning):
        p = model.predict(doc, trace=True, threshold=0.25)[0]
    calls = model.scorer.calls
    e = model.explain(doc, node="SPA", prediction=p)
    assert e.threshold == 0.25 and e.score is None and len(e.edges) == 1
    assert "Blocked at S" in str(e) and "never visited" in str(e)
    assert e.why_not("SPQ").status == "unselected" and calls == model.scorer.calls
    ev = model.explain(doc, node="SPA", prediction=p, method="sentence").evidence
    assert ev.counterfactual and ev.chunk == ("SPQ", "SPA") and ev.passes == 2
    with pytest.raises(hmlc.ConfigError, match="trace"):
        model.explain(doc, node="S", prediction=model.predict(doc)[0])
    with pytest.raises(hmlc.ConfigError, match="match"):
        walker(data).explain(doc, node="S", prediction=p)
    model.settings["bottom_up"] = 0.8
    with pytest.raises(hmlc.ConfigError, match="match"):
        e.why_not("S")


def test_the_product_of_the_last_edge_is_the_score(data):
    model = walker(data, expand_thresholds=(0.001,), bottom_up=(1.0,))
    with pytest.warns(hmlc.HMLCWarning):
        e = model.explain("quantum", node="SPQ")
    assert [a.node for a in e.edges] == ["S", "SP", "SPQ"]
    assert e.edges[0].raised > e.edges[0].local
    assert e.edges[-1].product == pytest.approx(math.prod(a.raised for a in e.edges))
    assert e.edges[-1].product == e.score


def test_sentence_effects_agree_with_their_controls(data):
    model = walker(data, expand_thresholds=(0.001,))
    doc = "irrelevant. Quantum physics. unrelated. Quantum physics."
    with pytest.warns(hmlc.HMLCWarning):
        p = model.predict(doc, trace=True)[0]

    def est(m):
        return model.explain(doc, node="SPQ", method=m, prediction=p).evidence

    assert est("sentence").spans[1].effect > 0
    assert est("occlusion").spans[1].effect == 0
    assert est("lime") == est("lime") and est("lime").passes == 64
    rows = check_evidence(model, doc, node="SPQ", prediction=p)
    assert rows == check_evidence(model, doc, node="SPQ", prediction=p)
    assert rows[0].score == p.scores["SPQ"] and rows[0].logit == rows[1].logit > rows[2].logit
    for (a, b), (c, d) in zip(rows[1].offsets, rows[3].offsets, strict=True):
        assert b - a == d - c and a // 14 == c // 14


def test_evidence_stays_inside_the_visible_text(data):
    class Short(FakeScorer):
        def visible_end(self, text, labels):
            return min(8, len(text))

    with pytest.warns(hmlc.HMLCWarning):
        e = walker(data, Short()).explain("short.  quantum physics", node="SPQ", method="sentence")
    assert e.evidence.visible_end == 8 and e.spans[0].end <= 8
    assert "No positive" in str(e) and "<mark>" not in e.to_html()


def test_offsets_and_diagnostics():
    text = "A. a.  好。好！مرحبا؟"
    assert [text[a:b] for a, b in sentences(text)] == ["A. ", "a.  ", "好。", "好！", "مرحبا؟"]

    def score(rows):
        return [-len(t) for t in rows]

    assert estimate("", "sentence", score).spans == ()
    assert not estimate("abc", "lime", score).stable
    assert not estimate("abc. de.", "lime", score).stable
    assert estimate("abc. de. fg.", "lime", score).stable
    assert all(s.effect < 0 for s in estimate(text, "occlusion", score).spans)


@pytest.mark.parametrize("value", [math.nan, 1.1])
def test_a_scorer_row_outside_zero_to_one_is_refused(data, value):
    class Broken(FakeScorer):
        def score(self, items):
            return [[value] * len(names) for _, _, names, _ in items]

    with pytest.warns(hmlc.HMLCWarning), pytest.raises(hmlc.ConfigError):
        walker(data, Broken()).predict("Any.")


def test_normalized_and_rethresholded(data):
    from dataclasses import replace

    model = walker(data, per_doc_norm=(True,)).tune(data.dev)
    p = model.predict(data.dev, trace=True)[0]
    assert p.top()[0].score == 1.0 and p.top()[0].raw_score < 1
    assert model.explain(data.dev[0], node="S", prediction=p).threshold == model.threshold
    with pytest.raises(hmlc.ConfigError):
        model.explain(data.dev[0], node="S", prediction=replace(p, raw_scores={}))
    with pytest.raises(hmlc.ConfigError):
        model.explain(data.dev[0], node="S", prediction=p.with_threshold(0.7))


def test_scored_zero_saturation_and_tie(data):
    from hmlc.methods.hierarchical_gliclass.decoding import top_list

    assert top_list({"Z": 0.2, "A": 0.2}, 1) == [("A", 0.2)]

    class Zero(FakeScorer):
        def score(self, items):
            return [[0.0] * len(names) for _, _, names, _ in items]

    model = walker(data, Zero())
    with pytest.warns(hmlc.HMLCWarning):
        e = model.explain("test", node="S")
    assert "Scored" in e.reason and e.edges[0].local == 0
    with pytest.raises(hmlc.ConfigError, match="saturated"):
        model.explain("test", node="S", method="sentence")


def test_direct_view_and_cap(data):
    from fakes import FakeEncoder

    model = walker(data, encoder=FakeEncoder(), direct=15, expand_thresholds=(0.99,))
    with pytest.warns(hmlc.HMLCWarning):
        p = model.predict("Astrophysics", trace=True, top=2)[0]
    assert len(p.scores) == 2 and len(p.trace.decision.direct) == 15
    why = model.explain("Astrophysics", node="SPA", prediction=p)
    assert "Retrieved direct score" in why.reason and "never visited" in why.reason


def test_embedding_scale(data):
    from fakes import FakeEncoder

    model = hmlc.EmbeddingSimilarity(data.taxonomy, encoder=FakeEncoder())
    with pytest.warns(hmlc.HMLCWarning):
        p = model.predict("light", trace=True)[0]
    for c in p.top():
        assert c.score == pytest.approx((c.raw_score + 1) / 2, abs=1e-6)
    assert "cosine" in model.explain("light", node="S", prediction=p).reason
