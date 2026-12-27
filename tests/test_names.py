"""The verbs of the main API: load a model, fine-tune it, tune its threshold, predict, explain.

The earlier names (``create``, ``load``, ``fit``, ``tune``, ``raw_labels``, ``hmlc train``) stay
as aliases, and these tests hold both to the same results.
"""

import warnings

import pytest

import hmlc
from hmlc.cli import main
from hmlc.errors import (
    ConfigError,
    HMLCWarning,
    InputError,
    MethodNotAvailableError,
    ModelFolderError,
    TaxonomyError,
)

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


# =============================================================================
# Names that could mislead
# =============================================================================


def test_a_research_name_of_a_variant_says_that_it_selects_the_method_only(data):
    with pytest.warns(HMLCWarning, match="default settings"):
        model = hmlc.load_model("hgli_edge", data.taxonomy)
    assert isinstance(model, hmlc.HierarchicalGLiClass)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        hmlc.load_model("hgli", data.taxonomy)
        hmlc.load_model("prior", data.taxonomy)
        hmlc.load_model("LabelPrior", data.taxonomy)


def test_load_model_refuses_settings_for_a_saved_model(data, tmp_path):
    hmlc.load_model("label-prior", data.taxonomy).finetune(data.train, dev=data.dev).save(
        tmp_path / "prior-model"
    )
    with pytest.raises(ConfigError, match="keeps its settings"):
        hmlc.load_model(tmp_path / "prior-model", seed=3)
    assert hmlc.load_model(tmp_path / "prior-model", device="cpu", progress=False).is_fitted


def test_load_model_says_when_a_name_is_a_method_and_a_saved_folder(data, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    hmlc.load_model("label-prior", data.taxonomy).finetune(data.train, dev=data.dev).save("prior")
    with pytest.warns(HMLCWarning, match="also the folder of a saved model"):
        fresh = hmlc.load_model("prior", data.taxonomy)
    assert not fresh.is_fitted
    assert hmlc.load_model("prior").is_fitted


@pytest.mark.parametrize("wrong", [None, 3, b"name-match", hmlc.NameMatch])
def test_load_model_refuses_what_is_neither_a_name_nor_a_path(wrong, data):
    with pytest.raises(ConfigError, match="name of a method"):
        hmlc.load_model(wrong, data.taxonomy)


def test_load_model_reads_a_folder_under_the_home_folder(data, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    hmlc.load_model("label-prior", data.taxonomy).finetune(data.train, dev=data.dev).save(
        tmp_path / "prior-model"
    )
    assert hmlc.load_model("~/prior-model").is_fitted


def test_a_subclass_that_overrides_an_earlier_name_is_told_to_rename_it():
    with pytest.warns(HMLCWarning, match="Rename the method to tune_threshold"):

        class Earlier(hmlc.NameMatch):
            def tune(self, dev, **overrides):
                return super().tune(dev, **overrides)

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        class Current(hmlc.NameMatch):
            def tune_threshold(self, dev, **overrides):
                return super().tune_threshold(dev, **overrides)

    assert Earlier and Current


def test_the_function_tune_threshold_says_what_to_call_for_a_model(data):
    model = hmlc.load_model("name-match", data.taxonomy)
    with pytest.raises(InputError, match=r"model\.tune_threshold\(dev\)"):
        hmlc.tune_threshold(model, data.dev)


def test_load_taxonomy_names_a_folder_and_a_file_in_another_encoding(tmp_path):
    with pytest.raises(TaxonomyError, match="is a folder"):
        hmlc.load_taxonomy(tmp_path)
    other = tmp_path / "taxonomy.tsv"
    other.write_bytes("node\tparent\tname\nA\tROOT\tÄrzte\n".encode("latin-1"))
    with pytest.raises(TaxonomyError, match="UTF-8"):
        hmlc.load_taxonomy(other)
