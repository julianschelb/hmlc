"""Numerical checks of actual samples, partial groups and restart points."""

import random

import pytest

import hmlc
from fakes import FakeScorer
from hmlc.methods.hierarchical_gliclass import items, label_texts, training
from hmlc.methods.hierarchical_gliclass.tree import ChunkTree


def test_the_recommended_preset_is_the_full_recipe(data):
    c = hmlc.recommended(data.taxonomy).config
    assert c == hmlc.HierarchicalGLiClass(data.taxonomy, preset="paper-full-v1").config
    assert c.mask_loss and c.mask_parents and c.max_items == 0
    assert c.bottom_up == (0.0,) and c.label_children == "static" and c.label_words == 20


def test_the_masks_give_unsupported_nodes_no_target_and_no_wrong_branch(data):
    tree = ChunkTree(
        data.taxonomy, label_texts.LabelTexts(data.taxonomy, "static"), lambda _: 1, 100
    )
    # One training document: every node outside its labels has no training document.
    gold = [frozenset({"S", "SP", "SPQ"})]
    masked = items.build_items(gold, tree, 2, random.Random(1), mask_loss=True, mask_parents=True)
    assert [chunk for _, chunk, _, _ in masked] == [["S", "A"], ["SM", "SP", "SB"], ["SPQ", "SPA"]]
    assert masked[-1][-1] == [1, None]  # SPA is unsupported, so it has no target
    config = hmlc.recommended(data.taxonomy).config
    _, mask, _ = training.batch_tensors([masked[-1]], 2, config, None, "cpu")
    assert mask.tolist() == [[1, 0]]
    # Without mask_parents, the unsupported inner nodes SM and SB are drawn as wrong branches.
    assert len(items.build_items(gold, tree, 2, random.Random(1), mask_loss=True)) == 5


@pytest.mark.parametrize("count", [1, 4, 5, 8, 9, 13])
def test_a_group_gradient_is_the_mean_over_its_real_items(count):
    import torch

    from hmlc.training import batches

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


def test_a_resumed_run_ends_with_the_weights_of_an_uninterrupted_one(data, tmp_path):
    import torch

    path = tmp_path / "restart.pt"

    def fit(*, fail=None, resume=False, seed=5, checkpoint=None):
        return hmlc.HierarchicalGLiClass(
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
    with pytest.raises(hmlc.ConfigError, match="match"):
        fit(resume=True, seed=6, checkpoint=path)
    resumed = fit(resume=True, checkpoint=path)
    for a, b in zip(uninterrupted.scorer.model.parameters(), resumed.scorer.model.parameters()):
        assert torch.equal(a, b)
    assert sum(r["steps"] for r in resumed.history) == resumed.budget["steps"]
    for row in resumed.history:
        assert row["documents"] == len(data.train)
        assert row["steps"] == (row["items"] + 9) // 10
        assert row["batches"] == (row["items"] + 4) // 5


def test_epochs_of_different_length_are_planned_and_a_cap_keeps_every_document(data):
    def sampler(gold, tree, config, rng):
        rows = items.build_items(gold, tree, config.negatives, rng)
        return rows + rows[: rng.randint(1, 12)]

    def fit(cap):
        return hmlc.HierarchicalGLiClass(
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
    with pytest.raises(hmlc.ConfigError, match="cap"):
        fit(13)


@pytest.mark.parametrize("failure", ["oom", "nan"])
def test_a_failed_update_leaves_a_model_that_cannot_predict_or_be_saved(data, failure, tmp_path):
    import torch

    class Broken(TrainScorer):
        def logits(self, texts, labels):
            out = super().logits(texts, labels)
            if self.step == 4:
                if failure == "oom":
                    raise torch.OutOfMemoryError("test")
                return out * float("nan")
            return out

    m = hmlc.HierarchicalGLiClass(
        data.taxonomy, scorer=Broken(), batch_size=2, grad_accum=2, epochs=1, progress=False
    )
    with pytest.raises(torch.OutOfMemoryError if failure == "oom" else hmlc.ConfigError):
        m.fit(data.train, dev=data.dev)
    with pytest.raises(hmlc.NotFittedError):
        m.predict(data.dev)
    with pytest.raises(hmlc.NotFittedError):
        m.save(tmp_path / "broken")


def test_a_fully_masked_batch_has_no_loss_and_no_gradient():
    import torch

    from hmlc.methods.hierarchical_gliclass.losses import bce

    x = torch.tensor([[2.0, 1.0]], requires_grad=True)
    mask = torch.zeros_like(x)
    value = bce(x, mask, mask)
    value.backward()
    assert value.item() == 0 and not x.grad.count_nonzero()


def test_training_leaves_the_random_stream_of_the_caller_untouched(data, tmp_path):
    state = random.getstate()
    path = tmp_path / "checkpoint"
    for resume in (False, True):
        hmlc.HierarchicalGLiClass(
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
