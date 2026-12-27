"""Check both sides of the message comparison, including real encoder states."""

import pytest

import hmlc
from hmlc.experimental import message_model
from hmlc.experimental.messages import _layers, residual


def test_message(data):
    import torch

    with pytest.raises(hmlc.ConfigError):
        message_model(data.taxonomy, arm="parent", label_children="random")
    layers = _layers(4)
    depth = torch.tensor([1, 2])
    labels = torch.randn((2, 3, 4), requires_grad=True)
    source = torch.randn((2, 4), requires_grad=True)
    before = residual(layers, labels, source, depth)
    assert before.shape == (2, 3) and not before.count_nonzero()
    layers["output"].weight.data.fill_(0.1)
    after = residual(layers, labels, source, depth)
    assert not after[0].count_nonzero() and after[1].count_nonzero()
    after.sum().backward()
    assert labels.grad.count_nonzero() and source.grad is None


@pytest.mark.slow
@pytest.mark.parametrize("arm", ["local", "parent", "flat"])
def test_adapter_roundtrip(data, tmp_path, arm):
    options = dict(model="edge", device="cpu", progress=False, epochs=1, batch_size=4)

    def make():
        if arm == "flat":
            return hmlc.FlatGLiClass(data.taxonomy, **options)
        return message_model(data.taxonomy, arm=arm, **options)

    m = make()
    if arm != "flat":
        reference = hmlc.HierarchicalGLiClass(data.taxonomy, **options)
        for a, b in zip(m.decisions(data.dev[:2]), reference.decisions(data.dev[:2]), strict=True):
            assert a == pytest.approx(b, abs=1e-5)
    m.fit(data.train[:4], dev=data.dev[:3])
    if arm != "flat":
        assert m.scorer.adapter["output"].weight.count_nonzero()
    before = m.predict(data.dev[:2], trace=True)
    assert m.explain(data.dev[0], node="SPA", prediction=before[0]).node == "SPA"
    m.save(tmp_path / "m")
    restored = hmlc.load(tmp_path / "m", device="cpu", progress=False)
    for p, q in zip(before, restored.predict(data.dev[:2]), strict=True):
        assert p.scores == pytest.approx(q.scores, abs=1e-5)
    if arm == "flat":
        assert (
            m.explain(
                data.dev[0], node="SPA", method="sentence", prediction=before[0]
            ).evidence.passes
            >= 2
        )
    else:
        with pytest.raises(hmlc.ConfigError):
            m.explain(data.dev[0], node="SPA", method="sentence", prediction=before[0])


@pytest.mark.slow
def test_backbone_transfer_and_ensemble(data, tmp_path):
    options = dict(device="cpu", progress=False)
    m = hmlc.HierarchicalGLiClass(data.taxonomy, model="edge", epochs=1, **options)
    m.fit(data.train[:4], dev=data.dev[:2])
    saved = m.save(tmp_path / "source")
    initial = hmlc.HierarchicalGLiClass(data.taxonomy, model=str(saved / "model"), **options)
    assert not initial.is_fitted
    assert initial.decisions(data.dev[:1])[0] == pytest.approx(
        m.decisions(data.dev[:1])[0], abs=1e-5
    )
    members = [m, hmlc.load(saved, **options)]
    ensemble = hmlc.HierarchicalGLiClass.ensemble(members, **options).tune(data.dev[:3])
    path = ensemble.save(tmp_path / "pair")
    other = hmlc.load(path, **options)
    assert other.predict_scores(data.dev[:1])[0] == pytest.approx(
        ensemble.predict_scores(data.dev[:1])[0], abs=1e-5
    )
    other.taxonomy.add_node("SPC", "SP", "Cosmology")
    assert all("SPC" in member.taxonomy for member in other.members)
    (saved / "model" / "tokenizer_config.json").write_text("{}")
    with pytest.raises(hmlc.ModelFolderError, match="tokenizer"):
        hmlc.load(saved)
