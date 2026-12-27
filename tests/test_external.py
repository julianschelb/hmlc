"""Tests of the out-of-process methods with a fake driver: environments, the train and predict
commands, the files they exchange, and persistence."""

import json
import sys
import textwrap

import pytest

import hmlc
from hmlc import ExternalMethodError, HiLL, MatchXML, UniDEC
from hmlc.methods.external import environments as environment

FAKE_DRIVER = textwrap.dedent(
    """
    import argparse, gzip, json, os, shutil
    p = argparse.ArgumentParser()
    p.add_argument("command"); p.add_argument("--method"); p.add_argument("--code-dir"); p.add_argument("--model-dir")
    p.add_argument("--data"); p.add_argument("--encoder"); p.add_argument("--epochs"); p.add_argument("--patience")
    p.add_argument("--seed"); p.add_argument("--option", action="append", default=[]); p.add_argument("--input")
    p.add_argument("--output"); p.add_argument("--batch-size")
    a = p.parse_args()
    os.makedirs(a.model_dir, exist_ok=True)
    def score(path, out):
        names = {}
        for line in open(os.path.join(a.model_dir, "taxonomy.tsv")).read().splitlines()[1:]:
            node, _, _, name = line.split("\\t")
            names[node] = name.lower()
        with gzip.open(out, "wt") as f:
            for line in open(path):
                r = json.loads(line)
                s = [[n, 0.9] for n, name in names.items() if name in r["text"].lower()]
                f.write(json.dumps({"id": r["id"], "scores": s}) + "\\n")
    if a.command == "train":
        shutil.copy(os.path.join(a.data, "taxonomy.tsv"), os.path.join(a.model_dir, "taxonomy.tsv"))
        json.dump(vars(a), open(os.path.join(a.model_dir, "args.json"), "w"))
        score(os.path.join(a.data, "dev.jsonl"), os.path.join(a.model_dir, "predictions_dev.jsonl.gz"))
    else:
        score(a.input, a.output)
    """
)


@pytest.fixture
def fake_env(tmp_path, monkeypatch):
    monkeypatch.setenv("HMLC_EXTERNAL_HOME", str(tmp_path / "home"))
    driver = tmp_path / "driver.py"
    driver.write_text(FAKE_DRIVER)
    monkeypatch.setattr(
        "hmlc.methods.external.base.driver_command",
        lambda env, *args: [env.python, str(driver), *args],
    )
    code = tmp_path / "code"
    code.mkdir()
    for method in ("hill", "unidec", "matchxml", "radar"):
        environment.register(method, code, sys.executable)
    return tmp_path


def test_missing_environment_says_how_to_set_it_up(tmp_path, monkeypatch, data):
    monkeypatch.setenv("HMLC_EXTERNAL_HOME", str(tmp_path))
    with pytest.raises(ExternalMethodError, match="hmlc external setup hill"):
        environment.environment("hill")
    assert environment.status()["radar"] == "not set up"


def test_fit_predict_save_load(fake_env, data, tmp_path):
    model = HiLL(data.taxonomy, epochs=2, progress=False).fit(data.train, dev=data.dev)
    args = json.loads((model.model_dir / "model" / "args.json").read_text())
    assert (
        args["epochs"] == "2"
        and args["encoder"] == "bert-base-uncased"
        and args["method"] == "hill"
    )
    assert model.threshold_tuned
    scores = model.predict_scores(["Some poetry about jazz."])[0]
    assert set(scores) == {"ALP", "AMJ"}
    model.save(tmp_path / "saved")
    loaded = hmlc.load(tmp_path / "saved")
    assert loaded.predict_scores(["Some poetry about jazz."]) == [scores]


@pytest.mark.parametrize("name", ["hill", "matchxml", "unidec", "radar"])
def test_wrapped_contract(name, fake_env, data, tmp_path):
    model = hmlc.create(name, data.taxonomy, epochs=1, progress=False)
    assert model.info.setup_required() is None
    model.fit(data.train, dev=data.dev)
    path = model.save(tmp_path / "external")
    other = hmlc.load(path, progress=False)
    result = other.predict(data.dev, trace=True)
    assert model.evaluate(data.dev).hf1 == hmlc.evaluate(result, data.dev).hf1
    assert other.explain(data.dev[0], node="S", prediction=result[0]).labels == result[0].labels


def test_the_temporary_model_folder_goes_with_the_model(fake_env, data):
    import gc

    model = HiLL(data.taxonomy, epochs=1, progress=False).fit(data.train, dev=data.dev)
    folder = model.model_dir
    assert folder is not None and folder.exists()
    del model
    gc.collect()
    assert not folder.exists()


def test_options_of_the_paper_runs(fake_env, data):
    unidec = UniDEC(data.taxonomy, epochs=1, progress=False).fit(data.train, dev=data.dev)
    args = json.loads((unidec.model_dir / "model" / "args.json").read_text())
    assert args["option"] == ["cl_start=999"]
    matchxml = MatchXML(data.taxonomy, epochs=1, tree="learned", progress=False).fit(
        data.train, dev=data.dev
    )
    args = json.loads((matchxml.model_dir / "model" / "args.json").read_text())
    assert args["option"] == ["tree=learned"]


def test_driver_failure_shows_the_log(fake_env, data, monkeypatch):
    monkeypatch.setattr(
        "hmlc.methods.external.base.driver_command",
        lambda env, *args: [env.python, "-c", "import sys; print('boom'); sys.exit(3)"],
    )
    with pytest.raises(ExternalMethodError, match="exit 3"):
        HiLL(data.taxonomy, epochs=1).fit(data.train, dev=data.dev)


def test_cli_status(capsys, tmp_path, monkeypatch):
    monkeypatch.setenv("HMLC_EXTERNAL_HOME", str(tmp_path))
    from hmlc.cli import main

    assert main(["external", "status"]) == 0
    assert "hill      not set up" in capsys.readouterr().out


def test_tune_scores_documents_that_only_share_their_ids_with_the_fit(fake_env, data, tmp_path):
    # Files often number their documents per split, so other documents can carry the same ids.
    model = HiLL(data.taxonomy, epochs=1, progress=False).fit(data.train, dev=data.dev)
    model.save(tmp_path / "saved")
    other = hmlc.Corpus(
        [
            hmlc.LabelledDocument(dev.id, test.text, test.labels)
            for dev, test in zip(data.dev, data.test)
        ],
        taxonomy=data.taxonomy,
    )
    fitted = model.tune(other).settings
    reloaded = hmlc.load(tmp_path / "saved", progress=False).tune(other).settings
    assert fitted == reloaded


def test_a_saved_radar_model_finds_its_label_files_in_its_own_folder():
    # The driver stores the paths of the training run, which is a temporary folder. A saved
    # model must read the copies beside its weights instead.
    import importlib.util
    import inspect

    path = environment.DRIVERS / "hmlc_driver.py"
    spec = importlib.util.spec_from_file_location("hmlc_driver_under_test", path)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    stored = "/tmp/hmlc-radar-gone/model/topics.json"
    assert driver.beside_model("/saved/model", stored) == "/saved/model/topics.json"
    source = inspect.getsource(driver.radar_predict)
    assert 'ck["label_file"], ck["hiera_file"]' not in source and "beside_model" in source
