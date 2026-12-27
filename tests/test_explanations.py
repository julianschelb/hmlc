"""Public journeys, including sparse predictions and trace identity."""

import json
import runpy
from pathlib import Path

import pytest

import shelver


def test_offline_example():
    runpy.run_path(str(Path(__file__).parents[1] / "examples/offline.py"))


def test_lexical(data):
    model = shelver.NameMatch(data.taxonomy)
    text = "<b>İ Quantum physics & quantum physics</b>"
    with pytest.warns(shelver.ShelverWarning):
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
    with pytest.raises(shelver.ShelverError):
        model.explain("different", node="SPQ", prediction=p)
    with pytest.raises(shelver.ShelverError):
        model.explain([text, text], node="S")
    with pytest.raises(shelver.UnknownNodeError):
        model.explain(text, node="ZZZ")
    with pytest.raises(shelver.ShelverError):
        model.explain(text, node="S", method="sentence")
    data.taxonomy.add_node("SPC", "SP", "Cosmology")
    with pytest.raises(shelver.ShelverError):
        model.explain(text, node="SPQ", prediction=p)
