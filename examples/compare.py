"""Compare two rules on the same documents, then grow a reloaded taxonomy."""

from tempfile import TemporaryDirectory

import shelver

data = shelver.load_example()
model = shelver.create("name-match", data.taxonomy).fit(data.train, dev=data.dev)
reference = shelver.create("label-prior", data.taxonomy).fit(data.train, dev=data.dev)
scores = model.evaluate(data.test)
prior = reference.evaluate(data.test)
print("Name matching minus label prior")
paired = scores.compare(prior, resamples=1000, seed=13)
print(paired)
print("hF1 difference and interval, proportions", paired["hf1"])

with TemporaryDirectory() as folder:
    model.save(folder)
    restored = shelver.load(folder)
    assert restored.predict_scores(data.test) == model.predict_scores(data.test)
    restored.taxonomy.add_node("SPC", parent="SP", name="Cosmology")
    print(restored.explain("Cosmology", node="SPC"))
    assert "SPC" in restored.predict("Cosmology")[0].scores
