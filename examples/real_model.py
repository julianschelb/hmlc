"""Exercise a short CPU fit with real Edge weights and a new local model folder."""

from tempfile import TemporaryDirectory

import shelver

data = shelver.load_example()
model = shelver.HierarchicalGLiClass(
    data.taxonomy, preset="paper-full-v1", model="edge", epochs=1, device="cpu", progress=False
)
doc = data.dev[0]
print("Before training", model.predict(doc)[0].top(3))
model.fit(data.train, dev=data.dev)
print(shelver.evaluate(model, data.test))
with TemporaryDirectory() as folder:
    model.save(folder)
    restored = shelver.load(folder, device="cpu", progress=False)
    result = restored.predict([doc], trace=True)[0]
    print(result.top(3))
    explanation = restored.explain(doc, node="SPA", method="sentence", prediction=result)
    print(explanation)
    assert result.labels == model.predict(doc)[0].labels
    assert explanation.node == "SPA"
