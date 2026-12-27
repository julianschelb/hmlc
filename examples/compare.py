"""Compare two methods on the same documents, then save, reload and grow the taxonomy.

1. Fine-tune the name matcher and the label prior on the example dataset.
2. Evaluate both on the test documents and pair the reports with a bootstrap.
3. Save the model, load it again and check that it gives the same scores.
4. Add a node to the taxonomy of the loaded model and score it without retraining.

Everything runs offline.

Usage:
    python examples/compare.py
"""

from tempfile import TemporaryDirectory

import hmlc

# 1. Two methods, each trained on train and tuned on dev.
data = hmlc.load_example()
model = hmlc.load_model("name-match", data.taxonomy).finetune(data.train, dev=data.dev)
reference = hmlc.load_model("label-prior", data.taxonomy).finetune(data.train, dev=data.dev)

# 2. A paired comparison on the test documents. The intervals are in points of hF1 and macro F1.
scores = model.evaluate(data.test)
prior = reference.evaluate(data.test)
paired = scores.compare(prior, resamples=1000, seed=13)
print(paired)
print("hF1 difference and interval, as proportions:", paired["hf1"])

with TemporaryDirectory() as folder:
    # 3. A saved model gives the same scores after loading.
    model.save(folder)
    restored = hmlc.load_model(folder)
    assert restored.predict_scores(data.test) == model.predict_scores(data.test)

    # 4. A node added after training is scored at once, because the matcher reads its name.
    restored.taxonomy.add_node("SPC", parent="SP", name="Cosmology")
    print(restored.explain("Cosmology", node="SPC"))
    assert "SPC" in restored.predict("Cosmology")[0].scores
