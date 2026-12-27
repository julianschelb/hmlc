# Inspect a decision

`model.explain(document, node=...)` answers one question about one document: why was this node
assigned, or why not? The answer is read from the prediction itself. It is exact, and it costs no
further model call. On request, an explanation also estimates which parts of the text moved a
score. That part is an estimate and is marked as one.

## A decision of the name matcher

```python
import hmlc

data = hmlc.load_example()
model = hmlc.load_model("name-match", data.taxonomy)
model.tune_threshold(data.dev)

text = "How jazz shaped American poetry"
decision = model.explain(text, node="AMJ")
print(decision)
```

```text
AMJ (Arts > Music > Jazz) assigned, score 1, threshold 0.0001.
Each name match scores 1 before training.
Predicted labels A, AL, AM, ALP, AMJ.
[4, 8) 'jazz'
```

The first line gives the status of the node, its score and the threshold. The second gives the
rule of the method. The last gives the evidence: here the characters that matched the name.

| Status | Meaning |
|---|---|
| `assigned` | The node's own score reaches the threshold. |
| `ancestor` | The node is a label only because a node below it is. |
| `unselected` | The node is not a label. |

`why_not` asks about another node of the same prediction, without a new model call.

```python
print(decision.why_not("AM").reason)
print(decision.why_not("SPQ").reason)
```

```text
No match for this name. Added by ancestor closure.
No match for this name.
```

## A decision of a walk <a id="what-the-classifier-did"></a>

A method that walks down the taxonomy records every child it scored. The examples below use the
stand-in scorer of [the hierarchical GLiClass page](methods/hierarchical-gliclass.md), so they
run offline. The real model gives other numbers and the same kind of record.

```python
import re

--8<-- "examples/extensions.py:scorer"

walker = hmlc.HierarchicalGLiClass(data.taxonomy, scorer=WordScorer(), progress=False)
walker.tune_threshold(data.dev)

text = "The weather was fine. Quantum physics explains the laser. We had lunch."
prediction = walker.predict(text, threshold=0.3, trace=True)[0]
decision = walker.explain(text, node="SPQ", prediction=prediction)
print(decision)
```

```text
SPQ (Science > Physics > Quantum physics) assigned, score 0.486, threshold 0.3.
Path products, expansion at 0.05, at most 3 children.
Predicted labels S, SP, SPQ.
Chunk S, A. Label 'Science (Biology; Mathematics; Physics)'.
ROOT > S  local 0.6, rank 1, product 0.6, expanded.
Chunk SM, SP, SB. Label 'Science > Physics (Astrophysics; Quantum physics)'.
S > SP  local 0.9, rank 1, product 0.54, expanded.
Chunk SPQ, SPA. Label 'Science > Physics > Quantum physics'.
SP > SPQ  local 0.9, rank 1, product 0.486, leaf.
```

`trace=True` keeps the record of the walk with the prediction. Without a prediction, `explain`
makes one traced prediction itself. To explain one text of a batch, pass that text with its
prediction: `walker.explain(texts[3], node="SPQ", prediction=predictions[3])`. Each pair of
lines is one *edge*: a child that was scored together with its siblings.

| Field of an edge | Meaning |
|---|---|
| `chunk` and `labels` | The siblings scored in one pass, and the label texts the model read |
| `local` | The decision: the score of the node among these siblings |
| `raised` | The decision after the decoder changed it, for example by the bottom-up flow |
| `product` | The path score: the product of the decisions from the top level down |
| `rank` | The rank among the scored children of the parent |
| `pruning` | What the walk did next: `expanded`, `leaf`, or why it went no further |

The local score is the output of one pass. It is not the probability that the label is
correct. The decision compares the score of the node with the threshold. Here the score is the
product. Tuning can also choose to divide the products of a document by its largest one
(`per_doc_norm`), and the other decoders change the score further. `prediction.raw_scores`
holds the scores before that division.

```python
normed = hmlc.HierarchicalGLiClass(
    data.taxonomy, scorer=WordScorer(), progress=False, per_doc_norm=(True,)
)
normed.tune_threshold(data.dev)
candidate = normed.predict(text, threshold=0.85, trace=True)[0].top(3)[-1]
print(candidate.node, round(candidate.raw_score, 3), round(candidate.score, 2), candidate.status)
```

```text
SPQ 0.486 0.81 candidate
```

The product of SPQ is 0.486 as before. The largest product of this document is 0.6, so the
score is 0.81, and that score lies below the threshold of 0.85.

**Three ways to miss a label.** A node that is not predicted was scored and lies below the
threshold, or the walk never reached it, or it was scored and then dropped by the cap on
retained nodes. The reason says which.

```python
print(decision.why_not("SPA").reason)
print(decision.why_not("AMJ").reason)
```

```text
Path products, expansion at 0.05, at most 3 children. Below the decision threshold.
Path products, expansion at 0.05, at most 3 children. Blocked at A (below expansion threshold 0.05). Branch never visited.
```

A branch that was never visited has no score. It is not evidence against the node. This is the
difference between a missing score and a score of 0: `prediction.scores.get(node, 0.0)` returns 0
in both cases, and only the trace tells them apart.

A trace belongs to one prediction. If the model, its settings, the threshold, the taxonomy or
the text change, `explain` refuses the old prediction. Predict again.

## Which part of the text mattered <a id="signed-local-effects"></a>

For the GLiClass methods, three methods estimate the effect of each sentence on the local score
of one node.

```python
evidence = walker.explain(text, node="SPQ", method="sentence", prediction=prediction).evidence
for span in evidence.spans:
    print(f"{span.effect:+.2f}", repr(text[span.start : span.end]))
print(evidence.units, "|", evidence.passes, "passes")
```

```text
+0.00 'The weather was fine. '
+6.09 'Quantum physics explains the laser. '
+0.00 'We had lunch.'
local logit | 4 passes
```

| Method | The effect of a sentence | Cost for n sentences |
|---|---|---|
| `sentence` | The score of the sentence alone minus the score of an empty text | n + 1 passes |
| `occlusion` | The score of the text minus the score without the sentence | n + 1 passes |
| `lime` | The coefficient of the sentence in a linear fit over random subsets | 64 passes by default, 2 to 512 |

Read these numbers with care.

- They refer to one decision among siblings, in logit units. They do not say how the final
  score or the label would change.
- A sentence can be enough on its own and still change little when removed, if another sentence
  says the same.
- For `lime`, check `evidence.stable` and `evidence.r2` first. A fit of low rank or with constant
  scores explains nothing.
- For a node the walk never scored, the estimate forces a decision that the prediction did not
  make. `evidence.counterfactual` is then `True`.
- A text may have at most 512 sentences. Several walks, a custom decoder and the message
  adapters support `method="decision"` only.

`check_evidence` tests the highlighted sentences against controls. It scores five versions of
the text: all of it, the highlights alone, everything but the highlights, a random span of the
same length, and everything but that span.

```python
from hmlc.explainability import check_evidence

for probe in check_evidence(walker, text, node="SPQ", prediction=prediction, seed=13):
    print(probe.name, probe.offsets, round(probe.logit, 2), probe.labels)
```

```text
visible ((0, 71),) 2.2 ('S', 'SP', 'SPQ')
only ((22, 58),) 2.2 ('S', 'SP', 'SPQ')
without ((0, 22), (58, 71)) -3.89 ()
random ((26, 62),) 2.2 ('S', 'SP', 'SPQ')
without_random ((0, 26), (62, 71)) -3.89 ()
```

Here the highlight alone keeps the labels, and the text without it loses them. In this short
text the random span overlaps the highlight, so it is no real control: compare the offsets
before you read the result. An effect of editing the text, a rating by a reader and the marks of
a human annotator answer different questions.

## Export

```python
record = decision.to_dict()
print(sorted(record))
print(walker.explain(text, node="SPQ", method="sentence", prediction=prediction).to_html())
```

```text
['edges', 'evidence', 'labels', 'node', 'path', 'reason', 'score', 'status', 'threshold']
<div style="white-space:pre-wrap">The weather was fine. <mark>Quantum physics explains the laser. </mark>We had lunch.</div>
```

`to_dict` holds the decision, the edges and the offsets of the evidence, without the text.
`to_html` marks the positive evidence in the escaped text, so the result contains the text.

## Other methods

Every method explains with `method="decision"`: the rule in words, the threshold and ancestor
closure. For methods without a walk this is all that is recorded. An explanation never describes
hidden states of a network or the reasoning of an LLM.
