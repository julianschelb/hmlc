"""Classify and inspect a document without weights or a network connection."""

import shelver

data = shelver.load_example()
model = shelver.create("name-match", data.taxonomy)
text = "Quantum physics describes how light interacts with matter."
result = model.predict([text])[0]
print(result.top(3))
print(model.explain(text, node="SPQ"))
assert result.labels == ("S", "SP", "SPQ")
assert model.predict("No match here.")[0].top(3) == []
model.tune(data.dev)
print("Development threshold", model.threshold)
