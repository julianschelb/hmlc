"""Train the hierarchical GLiClass on a CPU, save it, load it and explain a decision.

1. Predict with the pretrained Edge weights, before any training.
2. Fine-tune for one epoch on the example documents and evaluate on the test documents.
3. Save the model to a new folder, load it and check that it predicts the same labels.
4. Explain why a node was not assigned, with the effect of each sentence.

The first run downloads the Edge weights (about 130 MB) from the Hugging Face Hub. Later runs
use the cache and take a few seconds on a laptop CPU.

Usage:
    python examples/real_model.py
"""

from tempfile import TemporaryDirectory

import hmlc

data = hmlc.load_example()
model = hmlc.HierarchicalGLiClass(
    data.taxonomy, preset="paper-full-v1", model="edge", epochs=1, device="cpu", progress=False
)
doc = data.dev[0]
print("Before training", model.predict(doc)[0].top(3))
model.finetune(data.train, dev=data.dev)
print(hmlc.evaluate(model, data.test))
with TemporaryDirectory() as folder:
    model.save(folder)
    restored = hmlc.load_model(folder, device="cpu", progress=False)
    result = restored.predict([doc], trace=True)[0]
    print(result.top(3))
    explanation = restored.explain(doc, node="SPA", method="sentence", prediction=result)
    print(explanation)
    assert result.labels == model.predict(doc)[0].labels
    assert explanation.node == "SPA"
