"""The verbs of the main API: load a model, fine-tune it, tune its threshold, predict, explain.

The earlier names (``create``, ``load``, ``fit``, ``tune``, ``raw_labels``, ``hmlc train``) stay
as aliases, and these tests hold both to the same results.
"""

import warnings

import pytest

import hmlc
from hmlc.cli import main
from hmlc.errors import ConfigError, HMLCWarning, MethodNotAvailableError, ModelFolderError

# =============================================================================
# load_model
# =============================================================================


def test_load_model_builds_a_method_on_a_taxonomy(data):
    model = hmlc.load_model("name-match", data.taxonomy)
    assert isinstance(model, hmlc.NameMatch)
    assert model.taxonomy is data.taxonomy


def test_load_model_passes_settings_to_the_method(data):
    assert hmlc.load_model("label-prior", data.taxonomy, seed=3).config.seed == 3
    assert hmlc.load_model("label-prior", taxonomy=data.taxonomy).config.seed == 1


def test_load_model_reads_a_saved_model_from_its_folder(data, tmp_path):
    model = hmlc.load_model("label-prior", data.taxonomy).finetune(data.train, dev=data.dev)
    model.save(tmp_path / "prior")
    for folder in (tmp_path / "prior", str(tmp_path / "prior")):
        loaded = hmlc.load_model(folder)
        assert isinstance(loaded, hmlc.LabelPrior)
        assert loaded.predict_scores(data.test) == model.predict_scores(data.test)


def test_load_model_says_that_a_method_needs_a_taxonomy():
    with pytest.raises(ConfigError, match=r"load_model\('name-match', taxonomy\)"):
        hmlc.load_model("name-match")


def test_load_model_says_that_a_saved_model_brings_its_taxonomy(data, tmp_path):
    hmlc.load_model("label-prior", data.taxonomy).finetune(data.train, dev=data.dev).save(
        tmp_path / "prior"
    )
    with pytest.raises(ConfigError, match="brings its own taxonomy"):
        hmlc.load_model(tmp_path / "prior", data.taxonomy)


def test_load_model_names_what_it_did_not_find(data, tmp_path):
    with pytest.raises(MethodNotAvailableError, match="name-match"):
        hmlc.load_model("name-mach", data.taxonomy)
    with pytest.raises(ModelFolderError, match="no-such-folder"):
        hmlc.load_model(tmp_path / "no-such-folder")
    with pytest.raises(ModelFolderError, match="hmlc methods"):
        hmlc.load_model("name-mach")


def test_create_and_load_are_the_earlier_names_of_load_model(data, tmp_path):
    model = hmlc.create("label-prior", data.taxonomy).fit(data.train, dev=data.dev)
    model.save(tmp_path / "prior")
    assert hmlc.load(tmp_path / "prior").predict_scores(data.test) == model.predict_scores(
        data.test
    )


def test_load_taxonomy_reads_the_file_a_taxonomy_writes(data, tmp_path):
    data.taxonomy.to_tsv(tmp_path / "taxonomy.tsv")
    assert hmlc.load_taxonomy(tmp_path / "taxonomy.tsv").fingerprint == data.taxonomy.fingerprint


# =============================================================================
# finetune and tune_threshold
# =============================================================================


def test_finetune_trains_and_tunes_like_fit(data):
    new = hmlc.LabelPrior(data.taxonomy).finetune(data.train, dev=data.dev)
    old = hmlc.LabelPrior(data.taxonomy).fit(data.train, dev=data.dev)
    assert new.is_fitted and new.threshold_tuned
    assert (new.threshold, new.settings) == (old.threshold, old.settings)
    assert new.predict_scores(data.test) == old.predict_scores(data.test)


def test_finetune_returns_the_model_and_takes_the_arguments_of_fit(data):
    model = hmlc.NameMatch(data.taxonomy)
    assert model.finetune(data.train, data.dev, callbacks=()) is model


def test_tune_threshold_chooses_like_tune(data):
    new = hmlc.NameMatch(data.taxonomy).tune_threshold(data.dev)
    old = hmlc.NameMatch(data.taxonomy).tune(data.dev)
    assert new.threshold_tuned
    assert (new.threshold, new.settings) == (old.threshold, old.settings)


def test_the_warning_before_tuning_names_tune_threshold(data):
    model = hmlc.load_model("name-match", data.taxonomy)
    with pytest.warns(HMLCWarning, match=r"model\.tune_threshold\(dev\)"):
        model.predict("Quantum physics")


def test_a_prediction_without_threshold_names_tune_threshold(data):
    predictions = hmlc.Predictions(["1"], [{"S": 0.9}], taxonomy=data.taxonomy)
    with pytest.raises(hmlc.HMLCError, match="tune_threshold"):
        _ = predictions[0].labels


# =============================================================================
# Predictions
# =============================================================================


def test_assigned_labels_are_the_labels_before_their_ancestors(data):
    model = hmlc.load_model("name-match", data.taxonomy).tune_threshold(data.dev)
    prediction = model.predict("How jazz shaped American poetry")[0]
    assert prediction.assigned_labels == ("ALP", "AMJ")
    assert prediction.assigned_labels == prediction.raw_labels
    assert prediction.labels == ("A", "AL", "AM", "ALP", "AMJ")
    assert prediction.to_dict()["raw_labels"] == ["ALP", "AMJ"]


# =============================================================================
# Command line
# =============================================================================


@pytest.mark.parametrize("command", ["finetune", "train"])
def test_the_command_line_finetunes_under_both_names(command, example_dir, tmp_path, capsys):
    model = tmp_path / "prior"
    assert (
        main(["-q", command, "label-prior", "--data", str(example_dir), "--out", str(model)]) == 0
    )
    assert (model / "hmlc.json").exists()
    assert "LabelPrior(" in capsys.readouterr().out


def test_the_help_of_the_command_line_shows_finetune(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    assert "hmlc finetune label-prior" in capsys.readouterr().out


def test_no_name_of_the_main_api_warns(data):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = hmlc.create("label-prior", data.taxonomy).fit(data.train, dev=data.dev)
        model.tune(data.dev)
        hmlc.load_model("label-prior", data.taxonomy).finetune(data.train, dev=data.dev)


def test_a_damaged_metadata_file_is_named(data, tmp_path):
    hmlc.load_model("label-prior", data.taxonomy).finetune(data.train, dev=data.dev).save(
        tmp_path / "prior"
    )
    (tmp_path / "prior" / "hmlc.json").write_text("{not json")
    with pytest.raises(ModelFolderError, match="hmlc.json"):
        hmlc.load_model(tmp_path / "prior")


def test_an_unknown_family_is_refused_with_the_families():
    with pytest.raises(ConfigError, match="zero-shot"):
        hmlc.list_methods(family="nope")
    assert len(hmlc.list_methods(family="zero-shot")) > 0
