"""Check every public spelling and its declared capabilities without fetching a model."""

import json
import runpy
from pathlib import Path

import pytest

import shelver
from fakes import FakeScorer
from shelver.cli import main
from shelver.registry import method_info


@pytest.mark.parametrize("info", list(shelver.list_methods()), ids=lambda info: info.name)
def test_all_spellings(info, taxonomy):
    for name in {info.name, info.cls, info.cls.lower(), info.name.replace("-", "_"), *info.aliases}:
        assert method_info(name) is info
        assert shelver.get_method(name) is info.load()
        model = shelver.create(name, taxonomy)
        assert model.info is info and "decision" in info.explanations
        if info.requires_training:
            with pytest.raises(shelver.ShelverError):
                model.predict("text")
        if "lime" not in info.explanations:
            with pytest.raises(shelver.ConfigError):
                model.explain("text", node="S", method="lime")
    if info.implementation == "external":
        assert info.setup_required() in (None, "shelver external setup " + info.name)


@pytest.mark.parametrize("name", ["llm-traversal", "llm-rag", "llm-agent", "embedding-similarity"])
def test_injected_backends(name, data, tmp_path):
    from fakes import FakeEncoder, FakeLLM

    options = {}
    if name != "llm-traversal":
        options["encoder"] = FakeEncoder()
    if name.startswith("llm"):
        options["backend"] = FakeLLM()
    m = shelver.create(name, data.taxonomy, progress=False, **options)
    m.fit(data.train if m.trains else None, dev=data.dev)
    saved = m.save(tmp_path / "saved")
    restored = shelver.load(saved, progress=False)
    if "encoder" in options:
        restored._encoder = FakeEncoder()
    if "backend" in options:
        restored._backend = FakeLLM()
    predictions = restored.predict(data.dev, trace=True)
    assert (
        restored.explain(data.dev[0], node="S", prediction=predictions[0]).labels
        == predictions[0].labels
    )
    assert m.evaluate(data.dev).hf1 == shelver.evaluate(predictions, data.dev).hf1


def test_dependencies(monkeypatch):
    import importlib.util

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    for info in shelver.list_methods():
        if info.extras and info.implementation != "external":
            assert info.extras[0] in info.setup_required()
    assert "torch" in method_info("hgli").setup_required()
    assert method_info("name-match").setup_required() is None


def test_explain_cli(data, tmp_path, capsys):
    path = shelver.NameMatch(data.taxonomy).tune(data.dev).save(tmp_path / "m")
    assert main(["explain", str(path), "Quantum physics", "--node", "SPQ", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "assigned" and report["evidence"]["spans"][0]["end"] == 15


def test_saved_identity(data, tmp_path):
    model = shelver.HierarchicalGLiClass(data.taxonomy, scorer=FakeScorer()).tune(data.dev)
    path = model.save(tmp_path / "m")
    with pytest.raises(shelver.ConfigError, match="custom scorer"):
        shelver.load(path).predict(data.dev)
    assert shelver.load(path, scorer=FakeScorer()).predict_scores(data.dev) == model.predict_scores(
        data.dev
    )
    state = path / "shelver.json"
    values = json.loads(state.read_text())
    values["config"]["revision"] = "different"
    state.write_text(json.dumps(values))
    with pytest.raises(shelver.ModelFolderError, match="configuration"):
        shelver.load(path)
    values["format"] = 1
    del values["config"]["label_words"]
    state.write_text(json.dumps(values))
    with pytest.raises(shelver.ModelFolderError, match="legacy"):
        shelver.load(path)


@pytest.mark.parametrize("script", ["compare", "extensions"])
def test_example(script):
    runpy.run_path(str(Path(__file__).parents[1] / f"examples/{script}.py"))
