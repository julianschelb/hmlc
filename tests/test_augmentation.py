"""Check contamination and unknown descendants before the model sees any inputs."""

import pytest

import shelver
from shelver.augmentation import Addition, augment
from shelver.methods.hierarchical_gliclass.items import build_items


def test_separate_sources_and_control(data):
    import random

    from shelver.methods.hierarchical_gliclass.label_texts import LabelTexts
    from shelver.methods.hierarchical_gliclass.tree import ChunkTree

    top = Addition(shelver.LabelledDocument("u", "Stars emit light.", {"S"}), origin="top")
    pseudo = Addition(
        shelver.LabelledDocument("p", "A rhyming verse.", {"A", "AL"}),
        origin="pseudo",
        producer="teacher",
        revision="r1",
        confidence=0.6,
    )
    privileged = Addition(
        shelver.LabelledDocument("g", "Rhymes and poems.", {"A", "AL", "ALP"}),
        origin="synthetic",
        producer="writer",
        revision="v1",
        privileged=True,
    )
    inputs = [top, pseudo, privileged]
    out = augment(data.train, inputs, held_out=[data.dev, data.test])
    assert len(out.corpus) == 15 and len(data.train) == 14
    assert out.corpus["u"].observed_depth == 1
    assert len(out.rejected) == 2 and out.added == 1
    control = augment(data.train, duplicate=out.added)
    assert len(control.corpus) == len(out.corpus) and control.records[0].parent_id
    assert control == augment(data.train, duplicate=out.added)
    assert augment(data.train, inputs, dry_run=True).added == 1
    assert (
        shelver.Corpus.from_records(out.corpus.to_records(), taxonomy=data.taxonomy)[
            "u"
        ].observed_depth
        == 1
    )
    tree = ChunkTree(data.taxonomy, LabelTexts(data.taxonomy, "static"), lambda _: 1, 100)
    rows = build_items([frozenset({"S"})], tree, 2, random.Random(1), depths=[1])
    assert len(rows) == 1 and rows[0][1] == ["S", "A"]
    with pytest.raises(shelver.LabelError):
        shelver.LabelPrior(data.taxonomy).fit(out.corpus, dev=data.dev)


def test_separation(data):
    for source in (data.dev, data.test):
        with pytest.raises(shelver.CorpusError):
            augment(source)
    with pytest.raises(shelver.CorpusError):
        shelver.NameMatch(data.taxonomy).tune(data.test[:2])
    sample = Addition(data.dev[0], origin="synthetic", producer="x")
    assert augment(data.train, [sample], held_out=[data.dev]).rejected
    with pytest.raises(shelver.CorpusError):
        augment(
            data.train,
            held_out=[data.dev],
            groups={data.train[0].id: "book", data.dev[0].id: "book"},
        )
