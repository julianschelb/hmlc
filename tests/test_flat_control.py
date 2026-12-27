"""Check the matched control against the actual hierarchical sampler and exhaustive scores."""

import random
from collections import Counter

import pytest

import shelver
from fakes import FakeScorer
from shelver.methods.hierarchical_gliclass.items import build_items


@pytest.mark.parametrize("preset", ["names", "rich"])
def test_flat_control(data, preset):
    from shelver.methods.hierarchical_gliclass.flat import flat_items

    scorer = FakeScorer()
    flat = shelver.create(
        "flat-gliclass", data.taxonomy, preset=preset, scorer=scorer, chunk_size=4
    )
    _, tree, labels = flat._structures()
    assert labels.static["SPQ"] == (
        "Quantum physics" if preset == "names" else data.taxonomy.path_text("SPQ")
    )
    gold = data.train.labels
    for seed in range(4):
        expected = build_items(
            gold, tree, 2, random.Random(seed), mask_parents=True, mask_loss=True
        )
        sampled = flat_items(gold, tree, flat.config, random.Random(seed))
        assert Counter(x[0] for x in sampled) == Counter(x[0] for x in expected)
        for j, g in enumerate(gold):
            positives = {
                n
                for i, chunk, _, targets in sampled
                if i == j
                for n, t in zip(chunk, targets)
                if t == 1
            }
            assert positives == g
    flat.tune(data.dev)
    p = flat.predict(data.dev[:1], trace=True)[0]
    assert set(p.scores) == set(data.taxonomy.nodes)
    assert not flat.explain(data.dev[0], node="SPA", prediction=p).edges
    assert flat.explain(data.dev[0], node="SPA", method="sentence", prediction=p).evidence.chunk
