"""Callbacks, members, devices and encoders fail early and do not leak state between runs.

Each test reproduces a case that once went wrong without a clear message: an early-stopping
callback that remembered the previous model, a stray file in a saved combination, a device that
does not exist, and an encoder asked for with the revision of another model.
"""

import pytest

import hmlc
from hmlc.callbacks import EarlyStopping, PrintMetrics, check_callbacks
from hmlc.errors import ConfigError, NotFittedError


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


def test_callbacks_are_checked_before_training(data):
    model = hmlc.LabelPrior(data.taxonomy)
    for wrong in ([print], PrintMetrics(), ["early"]):
        with pytest.raises(ConfigError, match="on_epoch_end"):
            model.fit(data.train, dev=data.dev, callbacks=wrong)
        assert model.trained_on is None
    check_callbacks([PrintMetrics(), EarlyStopping()])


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
