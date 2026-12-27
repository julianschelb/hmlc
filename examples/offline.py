"""Classify a document offline and read the result, with the name matcher.

1. Load the example taxonomy and tune the threshold on the development documents.
2. Classify a sentence that belongs to two branches of the taxonomy.
3. Read the candidates, the labels and the explanation of one decision.
4. Check a document without any match, and one with overlapping names.

The name matcher needs no model weights and no network connection.

Usage:
    python examples/offline.py
"""

import hmlc

# 1. The example data: 15 nodes on 3 levels, with a few short documents per split.
data = hmlc.load_example()
model = hmlc.load_model("name-match", data.taxonomy)
model.tune_threshold(data.dev)
print("threshold tuned on the development documents:", model.threshold)

# 2. A sentence about jazz and poetry belongs under Music and under Literature.
text = "How jazz shaped American poetry"
prediction = model.predict(text)[0]

# 3. Two candidates give five labels: each brings its ancestors, and both paths start at Arts.
for candidate in prediction.top(2):
    print(candidate.node, candidate.path)
print(prediction.labels)
assert prediction.labels == ("A", "AL", "AM", "ALP", "AMJ")
print(model.explain(text, node="AMJ"))  # the last line gives the matched characters

# 4. No match gives no candidates. Overlapping names both match, and closure adds Science.
assert model.predict("No match here.")[0].top(3) == []
physics = model.predict("Quantum physics describes how light interacts with matter.")[0]
assert physics.assigned_labels == ("SP", "SPQ") and physics.labels == ("S", "SP", "SPQ")
print(physics)
