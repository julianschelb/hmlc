"""Numerical checks of actual samples, partial groups and restart points."""

import random

import pytest

import shelver
from fakes import FakeScorer
from shelver.methods.hierarchical_gliclass import items, label_texts, training
from shelver.methods.hierarchical_gliclass.tree import ChunkTree


def test_full_policy(data):
    model = shelver.recommended(data.taxonomy)
    c = model.config
    assert c == shelver.HierarchicalGLiClass(data.taxonomy, preset="paper-full-v1").config
    assert c.mask_loss and c.mask_parents and c.max_items == 0
    assert c.bottom_up == (0.0,) and c.label_children == "static" and c.label_words == 20
    tree = ChunkTree(
        data.taxonomy, label_texts.LabelTexts(data.taxonomy, "static"), lambda _: 1, 100
    )
    gold = [frozenset({"S", "SP", "SPQ"})]
    batches = items.build_items(gold, tree, 2, random.Random(1), mask_loss=True, mask_parents=True)
    assert [row[1] for row in batches] == [["S", "A"], ["SM", "SP", "SB"], ["SPQ", "SPA"]]
    assert batches[-1][-1] == [1, None]
    _, mask, _ = training.batch_tensors([batches[-1]], 2, c, None, "cpu")
    assert mask.tolist() == [[1, 0]]
    assert len(items.build_items(gold, tree, 2, random.Random(1), mask_loss=True)) == 5


@pytest.mark.parametrize("count", [1, 4, 5, 8, 9, 13])
def test_gradient_matches_actual_items(count):
    import torch

    from shelver.training import batches

    weight = torch.tensor(2.0, requires_grad=True)
    observed = []
    for a, b, scale, update in batches(count, batch_size=4, accum=2):
        x = torch.arange(a + 1, b + 1, dtype=torch.float)
        ((weight * x).mean() * scale).backward()
        if update:
            observed.append(weight.grad.item())
            weight.grad = None
    assert observed == pytest.approx([(a + 1 + min(count, a + 8)) / 2 for a in range(0, count, 8)])


class TrainScorer(FakeScorer):
    def __init__(self, fail=None):
        import torch

        super().__init__()
        self.model = torch.nn.Sequential(torch.nn.Dropout(0.25), torch.nn.Linear(1, 1))
        self.model[1].weight.data.fill_(0.4)
        self.model[1].bias.data.zero_()
        self.fail = fail
        self.step = 0

    def logits(self, texts, labels):
        import torch

        self.step += 1
        if self.step == self.fail:
            raise KeyboardInterrupt
        x = torch.tensor([[len(t) / 100] for t in texts])
        return self.model(x).expand(len(texts), max(map(len, labels)))


def test_resume(data, tmp_path):
    import torch

    path = tmp_path / "restart.pt"

    def fit(*, fail=None, resume=False, seed=5, checkpoint=None):
        return shelver.HierarchicalGLiClass(
            data.taxonomy,
            scorer=TrainScorer(fail),
            epochs=2,
            seed=seed,
            checkpoint=checkpoint,
            resume=resume,
            progress=False,
            batch_size=5,
        ).fit(data.train, dev=data.dev)

    uninterrupted = fit()
    with pytest.raises(KeyboardInterrupt):
        fit(fail=4, checkpoint=path)
    with pytest.raises(shelver.ConfigError, match="match"):
        fit(resume=True, seed=6, checkpoint=path)
    resumed = fit(resume=True, checkpoint=path)
    for a, b in zip(uninterrupted.scorer.model.parameters(), resumed.scorer.model.parameters()):
        assert torch.equal(a, b)
    assert sum(r["steps"] for r in resumed.history) == resumed.budget["steps"]
    for row in resumed.history:
        assert row["documents"] == len(data.train)
        assert row["steps"] == (row["items"] + 9) // 10
        assert row["batches"] == (row["items"] + 4) // 5


def test_variable_items_and_cap(data):
    def sampler(gold, tree, config, rng):
        rows = items.build_items(gold, tree, config.negatives, rng)
        return rows + rows[: rng.randint(1, 12)]

    def fit(cap):
        return shelver.HierarchicalGLiClass(
            data.taxonomy,
            scorer=TrainScorer(),
            sampler=sampler,
            seed=13,
            epochs=3,
            batch_size=4,
            grad_accum=2,
            max_items=cap,
            small_data=1,
            progress=False,
        ).fit(data.train, dev=data.dev)

    model = fit(0)
    lengths = [epoch["items"] for epoch in model.history]
    assert len(set(lengths)) > 1 and lengths == [p["sampled"] for p in model.budget["plans"]]
    bounded = fit(14)
    assert bounded.budget["cap"] == 14
    assert all(r["documents"] == r["items"] == 14 for r in bounded.history)
    with pytest.raises(shelver.ConfigError, match="cap"):
        fit(13)


@pytest.mark.parametrize("failure", ["oom", "nan"])
def test_failed_update(data, failure, tmp_path):
    import torch

    class Broken(TrainScorer):
        def logits(self, texts, labels):
            out = super().logits(texts, labels)
            if self.step == 4:
                if failure == "oom":
                    raise torch.OutOfMemoryError("test")
                return out * float("nan")
            return out

    m = shelver.HierarchicalGLiClass(
        data.taxonomy, scorer=Broken(), batch_size=2, grad_accum=2, epochs=1, progress=False
    )
    with pytest.raises(torch.OutOfMemoryError if failure == "oom" else shelver.ConfigError):
        m.fit(data.train, dev=data.dev)
    with pytest.raises(shelver.NotFittedError):
        m.predict(data.dev)
    with pytest.raises(shelver.NotFittedError):
        m.save(tmp_path / "broken")


def test_unknown_loss():
    import torch

    from shelver.methods.hierarchical_gliclass.losses import bce

    x = torch.tensor([[2.0, 1.0]], requires_grad=True)
    mask = torch.zeros_like(x)
    value = bce(x, mask, mask)
    value.backward()
    assert value.item() == 0 and not x.grad.count_nonzero()


def test_training_stream_preserved(data, tmp_path):
    state = random.getstate()
    path = tmp_path / "checkpoint"
    for resume in (False, True):
        shelver.HierarchicalGLiClass(
            data.taxonomy,
            scorer=TrainScorer(),
            epochs=1,
            progress=False,
            checkpoint=path,
            resume=resume,
        ).fit(data.train, dev=data.dev)
        assert random.getstate() == state
        random.random()
        state = random.getstate()
