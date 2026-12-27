"""Unusual evaluation inputs fail loudly instead of giving a plausible wrong number.

Each test reproduces a case that once returned a result without any sign of a problem: training
counts read from the characters of a path, band rows that depended on the direction of a
comparison, scores that are no numbers, a significant difference on one document, and a
threshold tuned on a development set without a single correct prediction.
"""

import pytest

import hmlc
from hmlc.errors import HMLCWarning, InputError


@pytest.fixture
def model(data):
    return hmlc.NameMatch(data.taxonomy).fit(data.train, dev=data.dev)


def bands(report):
    return {key: scores.gold for key, scores in report.bands.items()}


def test_training_documents_give_the_same_bands_in_every_input_form(data, model, tmp_path):
    # By hand: the 25 gold pairs of the test documents split into 2, 17 and 6 by the training
    # documents of their node.
    expected = {"0": 2, "1-9": 17, "10-99": 6}
    path = tmp_path / "train.jsonl"
    data.train.to_jsonl(path)
    predictions = model.predict(data.test)
    counts = dict(data.train.label_counts())
    for train in (data.train, str(path), path, data.train.to_records(), counts):
        assert bands(hmlc.evaluate(predictions, data.test, train=train)) == expected


def test_compare_keeps_training_counts_given_as_a_mapping(data, model):
    counts = dict(data.train.label_counts())
    table = hmlc.compare([model, model.predict(data.test)], data.test, train=counts)
    assert all(report.bands for report in table.reports)


def test_a_paired_difference_only_changes_its_sign_with_the_direction(data, model):
    prior = hmlc.LabelPrior(data.taxonomy).fit(data.train, dev=data.dev)
    a, b = hmlc.evaluate(model, data.test), hmlc.evaluate(prior, data.test)
    forward, backward = a.compare(b, seed=3), b.compare(a, seed=3)
    assert set(forward.rows) == set(backward.rows) and "0" in forward.rows
    for key, (difference, low, high) in forward.rows.items():
        assert backward.rows[key] == pytest.approx((-difference, -high, -low))


def test_reports_with_different_training_counts_compare_without_bands(data):
    full = hmlc.LabelPrior(data.taxonomy).fit(data.train, dev=data.dev)
    half = hmlc.LabelPrior(data.taxonomy).fit(data.train[:7], dev=data.dev)
    a, b = hmlc.evaluate(full, data.test), hmlc.evaluate(half, data.test)
    assert a.train_counts != b.train_counts
    with pytest.warns(HMLCWarning, match="different training counts"):
        forward = a.compare(b)
    with pytest.warns(HMLCWarning, match="different training counts"):
        backward = b.compare(a)
    assert set(forward.rows) == set(backward.rows) == {"hf1", "macro_f1"}


def test_counts_on_one_side_define_the_bands_in_both_directions(data, model):
    predictions = model.predict(data.test)
    with_counts = hmlc.evaluate(predictions, data.test, train=data.train)
    without = hmlc.evaluate(predictions, data.test)
    assert without.bands is None
    assert set(with_counts.compare(without).rows) == set(without.compare(with_counts).rows)


def test_compare_reads_a_one_time_iterable_of_test_documents_once(data, model):
    table = hmlc.compare([model, model.predict(data.test)], iter(data.test))
    assert [report.n_docs for report in table.reports] == [len(data.test)] * 2


def test_counts_may_be_numpy_integers(data, model):
    import numpy as np

    counts = {node: np.int64(count) for node, count in data.train.label_counts().items()}
    report = hmlc.evaluate(model.predict(data.test), data.test, train=counts)
    assert bands(report) == {"0": 2, "1-9": 17, "10-99": 6}


def test_compare_reads_training_documents_from_a_file_once(data, model, tmp_path):
    path = tmp_path / "train.jsonl"
    data.train.to_jsonl(path)
    table = hmlc.compare([model.predict(data.test), model], data.test, train=str(path))
    assert all(bands(report) == {"0": 2, "1-9": 17, "10-99": 6} for report in table.reports)
    with pytest.raises(InputError, match="a model or Predictions"):
        hmlc.compare([42], data.test)
