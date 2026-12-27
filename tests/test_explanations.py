"""Public journeys, including sparse predictions and trace identity."""

import json

import pytest

import hmlc


def test_the_name_matcher_from_prediction_to_explanation(data):
    model = hmlc.NameMatch(data.taxonomy)
    text = "<b>İ Quantum physics & quantum physics</b>"
    with pytest.warns(hmlc.HMLCWarning):
        batch = model.predict([text], trace=True)
    p = batch[0]
    assert p.top(0) == []
    assert p.top()[0].selected and p.top()[0].threshold == 0.5
    e = model.explain(text, node="SPQ", prediction=p)
    assert [text[s.start : s.end] for s in e.spans] == ["Quantum physics", "quantum physics"]
    assert e.why_not("S").status == "ancestor"
    assert "no match" in str(e.why_not("SPA")).lower()
    assert "<b>" not in e.to_html() and "&lt;b&gt;" in e.to_html()
    assert text not in json.dumps(p.to_dict())
    assert json.dumps(e.to_dict()) and batch[:1][0].trace == p.trace
    with pytest.raises(hmlc.HMLCError):
        model.explain("different", node="SPQ", prediction=p)
    with pytest.raises(hmlc.HMLCError):
        model.explain([text, text], node="S")
    with pytest.raises(hmlc.UnknownNodeError):
        model.explain(text, node="ZZZ")
    with pytest.raises(hmlc.HMLCError):
        model.explain(text, node="S", method="sentence")
    data.taxonomy.add_node("SPC", "SP", "Cosmology")
    with pytest.raises(hmlc.HMLCError):
        model.explain(text, node="SPQ", prediction=p)


def test_a_text_of_a_list_is_explained_with_its_own_prediction(data):
    # A bare text has no id of its own; its traced prediction says which document it is.
    model = hmlc.NameMatch(data.taxonomy).tune(data.dev)
    texts = ["Quantum physics of light.", "How jazz shaped American poetry"]
    predictions = model.predict(texts, trace=True)
    explanation = model.explain(texts[1], node="AMJ", prediction=predictions[1])
    assert explanation.status == "assigned" and texts[1][4:8] == "jazz"
    with pytest.raises(hmlc.ConfigError, match="another text"):
        model.explain(texts[0], node="AMJ", prediction=predictions[1])
