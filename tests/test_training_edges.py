"""Callbacks, members, devices and encoders fail early and do not leak state between runs.

Each test reproduces a case that once went wrong without a clear message: an early-stopping
callback that remembered the previous model, a stray file in a saved combination, a device that
does not exist, and an encoder asked for with the revision of another model.
"""

import pytest

import hmlc
from hmlc.callbacks import EarlyStopping, PrintMetrics, check_callbacks
from hmlc.config import Runtime
from hmlc.errors import ConfigError, HMLCWarning, NotFittedError
from hmlc.methods.members import fit_members


def test_early_stopping_starts_afresh_for_every_training_run():
    stop = EarlyStopping(patience=2)
    first = [
        stop.on_epoch_end(None, epoch, {"dev_hf1": v}) for epoch, v in enumerate([0.5, 0.7, 0.8], 1)
    ]
    # The second model is worse than the first but improves in every epoch.
    second = [
        stop.on_epoch_end(None, epoch, {"dev_hf1": v}) for epoch, v in enumerate([0.1, 0.2, 0.3], 1)
    ]
    assert not any(first) and not any(second)


def test_early_stopping_still_stops_a_run_that_does_not_improve():
    stop = EarlyStopping(patience=2)
    answers = [
        stop.on_epoch_end(None, epoch, {"dev_hf1": v}) for epoch, v in enumerate([0.5, 0.4, 0.3], 1)
    ]
    assert answers == [None, False, True]


class Member:
    def __init__(self, uses_callbacks):
        self.uses_callbacks, self.is_fitted, self.received = uses_callbacks, False, None

    def finetune(self, train, dev, callbacks=()):
        self.received = tuple(callbacks)


def test_only_members_that_train_in_epochs_receive_the_callbacks():
    epochs, rule = Member(True), Member(False)
    callback = PrintMetrics()
    fit_members([epochs, rule], "train", "dev", callbacks=[callback])
    assert epochs.received == (callback,) and rule.received == ()


def test_callbacks_are_checked_before_training(data):
    model = hmlc.LabelPrior(data.taxonomy)
    for wrong in ([print], PrintMetrics(), ["early"]):
        with pytest.raises(ConfigError, match="on_epoch_end"):
            model.fit(data.train, dev=data.dev, callbacks=wrong)
        assert model.trained_on is None
    check_callbacks([PrintMetrics(), EarlyStopping()])


def test_a_stray_file_does_not_break_a_saved_combination(data, tmp_path):
    hybrid = hmlc.Hybrid(
        data.taxonomy,
        trained=hmlc.LabelPrior(data.taxonomy),
        zero_shot=hmlc.NameMatch(data.taxonomy),
    ).fit(data.train, dev=data.dev)
    hybrid.save(tmp_path / "hybrid")
    (tmp_path / "hybrid" / "members" / ".DS_Store").write_bytes(b"\x00")
    restored = hmlc.load(tmp_path / "hybrid")
    assert restored.predict_scores(data.test) == hybrid.predict_scores(data.test)


def test_a_device_that_does_not_exist_is_refused(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    for device in ("cuda", "cuda:1", "mps"):
        with pytest.raises(ConfigError, match=f"device '{device}'.*'auto' or 'cpu'"):
            Runtime(device=device).resolved_device()
    assert Runtime(device="auto").resolved_device() == "cpu"
    assert Runtime(device="cpu").resolved_device() == "cpu"


def test_another_encoder_with_the_revision_of_bge_m3_is_refused():
    from hmlc.backbones.embedder import BGE_M3, check_revision

    with pytest.raises(ConfigError, match="revision=None"):
        check_revision("intfloat/multilingual-e5-small", BGE_M3[1])
    check_revision(*BGE_M3)
    check_revision("intfloat/multilingual-e5-small", None)
    check_revision("intfloat/multilingual-e5-small", "abc123")


def test_a_local_encoder_folder_keeps_the_default_revision(tmp_path):
    from hmlc.backbones.embedder import BGE_M3, check_revision

    check_revision(str(tmp_path), BGE_M3[1])


def test_the_reading_limit_follows_the_tokenizer():
    from hmlc.backbones.embedder import reading_limit

    assert reading_limit(8192, 512) == 512
    assert reading_limit(256, 512) == 256
    assert reading_limit(8192, int(1e30)) == 8192


class FailsSecondTime(hmlc.LabelPrior):
    def _train(self, train, dev, callbacks):
        if self.trained_on is not None:
            raise RuntimeError("out of disk")
        super()._train(train, dev, callbacks)


def test_a_failed_second_fit_blocks_the_model_and_says_what_to_do(data, tmp_path):
    model = FailsSecondTime(data.taxonomy).fit(data.train, dev=data.dev)
    with pytest.raises(RuntimeError, match="out of disk"):
        model.fit(data.train, dev=data.dev)
    with pytest.raises(NotFittedError, match="Build a new model"):
        model.predict(data.test)
    with pytest.raises(NotFittedError):
        model.save(tmp_path / "broken")
    model._train = lambda *args: None  # a later fit that succeeds makes the model usable again
    assert len(model.fit(data.train, dev=data.dev).predict(data.test)) == len(data.test)


@pytest.mark.parametrize(
    "setting",
    [
        {"lr": 0},
        {"lr": -1e-5},
        {"warmup": 5},
        {"warmup": -1},
        {"weight_decay": -1},
        {"dropout": 1.5},
        {"hidden": 0},
    ],
)
def test_encoder_settings_are_checked_at_construction(taxonomy, setting):
    with pytest.raises(ConfigError, match=next(iter(setting))):
        hmlc.FlatBert(taxonomy, **setting)


def test_tuning_warns_once_per_call_not_per_member(data):
    hybrid = hmlc.Hybrid(
        data.taxonomy,
        trained=hmlc.LabelPrior(data.taxonomy),
        zero_shot=hmlc.NameMatch(data.taxonomy),
    )
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", HMLCWarning)
        hybrid.fit(data.train, dev=data.dev, callbacks=[])


def test_a_broken_optional_package_is_not_reported_as_missing(tmp_path, monkeypatch):
    from hmlc.errors import MissingExtraError
    from hmlc.utils.extras import require

    (tmp_path / "half_installed.py").write_text("import a_dependency_that_is_missing\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(MissingExtraError, match="could not import half_installed"):
        require("half_installed", extra="llm", method="The test")
    with pytest.raises(MissingExtraError, match="is not installed"):
        require("not_installed_at_all", extra="llm", method="The test")


@pytest.mark.filterwarnings("ignore:LabelPrior cannot score")
@pytest.mark.parametrize("kind", ["hybrid", "fusion"])
def test_a_loaded_combination_scores_a_node_added_to_its_taxonomy(kind, tmp_path):
    def build():
        data = hmlc.load_example()
        members = dict(
            trained=hmlc.LabelPrior(data.taxonomy), zero_shot=hmlc.NameMatch(data.taxonomy)
        )
        if kind == "hybrid":
            model = hmlc.Hybrid(data.taxonomy, **members)
        else:
            model = hmlc.Fusion(data.taxonomy, members=list(members.values()), min_samples_leaf=1)
        return model.fit(data.train, dev=data.dev)

    text = "Cosmology of the early universe."
    in_memory = build()
    in_memory.save(tmp_path / kind)
    in_memory.taxonomy.add_node("SPC", parent="SP", name="Cosmology")
    expected = in_memory.predict_scores(text)[0].get("SPC")

    loaded = hmlc.load(tmp_path / kind)
    assert all(member.taxonomy is loaded.taxonomy for member in loaded.members)
    loaded.taxonomy.add_node("SPC", parent="SP", name="Cosmology")
    assert expected is not None and loaded.predict_scores(text)[0].get("SPC") == expected


# ---------- A fit that fails, is refused, or is used while it runs ----------


def gliclass(data, **settings):
    from test_full_recipe import TrainScorer

    settings.setdefault("progress", False)
    return hmlc.HierarchicalGLiClass(data.taxonomy, scorer=TrainScorer(), epochs=1, **settings)


def test_a_refused_fit_leaves_a_fitted_model_as_it_was(data, tmp_path):
    # The checkpoint of a finished run still exists, so running fit again is refused. Nothing
    # was trained, and the model must stay usable.
    model = gliclass(data, checkpoint=tmp_path / "run.pt").fit(data.train, dev=data.dev)
    before, history = model.predict_scores(data.test), list(model.history)
    with pytest.raises(ConfigError, match="run.pt.*resume=True"):
        model.fit(data.train, dev=data.dev)
    assert model.predict_scores(data.test) == before and model.history == history


def test_a_model_cannot_be_saved_while_it_trains(data, tmp_path):
    class SaveEveryEpoch:
        def on_epoch_end(self, model, epoch, logs):
            model.save(tmp_path / f"epoch-{epoch}")

    with pytest.raises(NotFittedError, match="while it trains"):
        gliclass(data).fit(data.train, dev=data.dev, callbacks=[SaveEveryEpoch()])
    assert not (tmp_path / "epoch-1").exists()


def test_a_new_training_forgets_the_tuning_of_the_old_weights(data):
    model = gliclass(data).fit(data.train, dev=data.dev)
    assert model.threshold_tuned

    def interrupted(dev):
        raise KeyboardInterrupt

    model._tune = interrupted
    with pytest.raises(KeyboardInterrupt):
        model.fit(data.train, dev=data.dev)
    assert not model.threshold_tuned and model.settings == {} and model.tuned_on is None


def test_checkpoint_errors_name_the_file(data, tmp_path):
    path = tmp_path / "none.pt"
    with pytest.raises(ConfigError, match="none.pt"):
        gliclass(data, checkpoint=path, resume=True).fit(data.train, dev=data.dev)
    gliclass(data, checkpoint=path, seed=1).fit(data.train, dev=data.dev)
    with pytest.raises(ConfigError, match="none.pt.*data or settings"):
        gliclass(data, checkpoint=path, resume=True, seed=2).fit(data.train, dev=data.dev)


# ---------- Members and their taxonomies ----------


def test_building_a_combination_leaves_the_taxonomy_of_a_member_alone(data):
    # A member built on a copy stays on that copy; only loading joins the taxonomies.
    own = data.taxonomy.copy()
    member = hmlc.NameMatch(own)
    hmlc.Hybrid(data.taxonomy, trained=hmlc.LabelPrior(data.taxonomy), zero_shot=member)
    assert member.taxonomy is own


def test_the_name_matcher_follows_a_taxonomy_it_is_given_later(data):
    first = data.taxonomy.copy()
    model = hmlc.NameMatch(first).tune(data.dev)
    first.add_node("SX", parent="S", name="Xenology")
    model.predict("Xenology.")  # builds the matcher for the first taxonomy, at version 1
    grown = data.taxonomy.copy()
    grown.add_node("SPC", parent="SP", name="Cosmology")  # another object, also at version 1
    model.taxonomy = grown
    assert "SPC" in model.predict_scores("Cosmology.")[0]


@pytest.mark.filterwarnings("ignore:LabelPrior cannot score")
def test_a_loaded_combination_of_a_combination_shares_one_taxonomy(tmp_path):
    data = hmlc.load_example()
    inner = hmlc.Hybrid(
        data.taxonomy,
        trained=hmlc.LabelPrior(data.taxonomy),
        zero_shot=hmlc.NameMatch(data.taxonomy),
    )
    outer = hmlc.Fusion(
        data.taxonomy, members=[inner, hmlc.NameMatch(data.taxonomy)], min_samples_leaf=1
    ).fit(data.train, dev=data.dev)
    outer.save(tmp_path / "nested")
    loaded = hmlc.load(tmp_path / "nested")
    nested = [m for member in loaded.members for m in getattr(member, "members", [])]
    assert nested and all(m.taxonomy is loaded.taxonomy for m in nested)
