"""Unusual evaluation inputs fail loudly instead of giving a plausible wrong number.

Each test reproduces a case that once returned a result without any sign of a problem: training
counts read from the characters of a path, band rows that depended on the direction of a
comparison, scores that are no numbers, a significant difference on one document, and a
threshold tuned on a development set without a single correct prediction.
"""

import math

import pytest

import hmlc
from hmlc.errors import ConfigError, CorpusError, HMLCWarning, InputError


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


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_a_score_that_is_no_finite_number_is_refused(taxonomy, bad):
    with pytest.raises(CorpusError, match="document 'd1'.*'SP'"):
        hmlc.Predictions(["d1"], [{"S": 0.5, "SP": bad}], taxonomy=taxonomy)


def test_a_difference_on_one_document_is_not_significant(data, model):
    prior = hmlc.LabelPrior(data.taxonomy).fit(data.train, dev=data.dev)
    one = data.test[6:7]
    comparison = hmlc.evaluate(model, one).compare(hmlc.evaluate(prior, one))
    difference, low, high = comparison.rows["hf1"]
    assert difference != 0 and low == high
    assert not comparison.significant("hf1")
    table = hmlc.compare({"match": model, "prior": prior}, one, baseline="prior")
    assert "↑" not in str(table) and "↓" not in str(table)


def test_tuning_without_a_correct_prediction_warns(data):
    model = hmlc.NameMatch(data.taxonomy)
    nothing_matches = hmlc.Corpus.from_records(
        [{"id": "x", "text": "No node name occurs here.", "labels": ["S"]}], taxonomy=data.taxonomy
    )
    with pytest.warns(HMLCWarning, match="no correct prediction on the 1 development document "):
        model.tune(nothing_matches)
    predictions = hmlc.Predictions(["other"], [{"S": 0.9}], taxonomy=data.taxonomy)
    with pytest.warns(HMLCWarning, match="no correct prediction on the 1 development document "):
        assert hmlc.tune_threshold(predictions, nothing_matches)[1] == 0.0


def test_wrong_arguments_raise_errors_of_hmlc(data, model):
    report = hmlc.evaluate(model, data.test)
    with pytest.raises(ConfigError, match="resamples"):
        report.compare(report, resamples=0)
    with pytest.raises(ConfigError, match="confidence"):
        report.compare(report, confidence=1.5)
    with pytest.raises(InputError, match="a model or Predictions"):
        hmlc.evaluate(42, data.test)
    with pytest.raises(InputError, match="Report"):
        report.compare("not a report")


def test_compare_reads_a_one_time_iterable_of_test_documents_once(data, model):
    table = hmlc.compare([model, model.predict(data.test)], iter(data.test))
    assert [report.n_docs for report in table.reports] == [len(data.test)] * 2


def test_the_printed_report_states_its_unit(data, model):
    report = hmlc.evaluate(model, data.test)
    assert "%" in str(report).splitlines()[0]
    assert math.isclose(report.hf1, 0.4375) and " 43.8" in str(report)
    one = hmlc.evaluate(model, data.test[:1])
    assert "on 1 document," in str(one)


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


def test_a_constant_difference_on_many_documents_is_marked(taxonomy):
    # Every document is right for one method and wrong for the other: each resample gives the
    # same difference, so the interval has no width and still excludes 0.
    gold = hmlc.Corpus.from_records(
        [{"id": str(i), "text": "x", "labels": ["S"]} for i in range(20)], taxonomy=taxonomy
    )
    right = hmlc.Predictions(gold.ids, [{"S": 1.0}] * 20, taxonomy=taxonomy, threshold=0.5)
    wrong = hmlc.Predictions(gold.ids, [{"A": 1.0}] * 20, taxonomy=taxonomy, threshold=0.5)
    comparison = hmlc.evaluate(right, gold).compare(hmlc.evaluate(wrong, gold))
    assert comparison.rows["hf1"] == (1.0, 1.0, 1.0) and comparison.significant("hf1")


@pytest.mark.parametrize("score", ["NaN", "-Infinity", "null", '"high"'])
def test_a_prediction_file_with_a_score_that_is_no_number_is_refused(taxonomy, tmp_path, score):
    path = tmp_path / "p.jsonl"
    first = '{"id": "d1", "scores": [["S", 0.5]]}'
    second = '{"id": "d2", "scores": [["SP", ' + score + "]]}"
    path.write_text(first + "\n" + second + "\n")
    with pytest.raises(CorpusError, match="line 2.*'SP'"):
        hmlc.Predictions.read_jsonl(path, taxonomy)
