# Inspect a decision

```python
import shelver

data = shelver.load_example()
model = shelver.NameMatch(data.taxonomy).tune(data.dev)
text = "Quantum physics describes light."
batch = model.predict(text, trace=True)
prediction = batch[0]
decision = model.explain(text, node="SPQ", prediction=prediction)
print(decision)
print(decision.why_not("SPA"))
print(batch.to_frame())
```

`top(k)` lists retained candidates, including suggestions below the threshold.
`raw_labels` passed the threshold on their own. `labels` also includes ancestors.
`raw_score` precedes optional document normalisation for the GLiClass methods.
Dividing by the highest score gives the highest candidate a score of 1 even on weak documents.
The decision uses `score` and the attached threshold. A missing sparse score can be looked up
with `prediction.scores.get(node, 0.0)`. Absence alone cannot establish that a node was scored.

Use `prediction.to_dict()` or `decision.to_dict()` for structured JSON.
`batch.to_jsonl(path)` preserves the existing sparse evaluation format.
Ordinary exports omit input text and traces. An explanation keeps its input in memory for
offsets and escaped `to_html()` output. Rendered HTML and terminal excerpts contain text.

## What the classifier did

`trace=True` retains the per-document decisions needed for inspection.
Pass the original document with its ID, especially for a batch.
Changing input, model, taxonomy, threshold or settings can invalidate a trace.
Without a prediction, `explain` makes one traced prediction.
`why_not` reads the same record without another classifier call. The default score cap is 200 nodes per document.

Name matching gives literal offsets and the smoothed reliability when fitted.
GLiClass records each visited child, its sibling chunk and label texts, rank, local sigmoid,
raised score, path product, visible text boundary and pruning action in `decision.edges`.
A loose walk can score a child later excluded by replay. A missing branch has no observed logit.
For flat and other comparators the default explanation reports the final rule, threshold
and ancestor closure. It makes no claim about hidden states or LLM reasoning.

## Signed local effects

After the [Edge tutorial](getting-started.md), try the following calls.

```python
from shelver.explainability import check_evidence

e = restored.explain(doc, node="SPA", method="sentence", prediction=result)
print(e.evidence)
for probe in check_evidence(restored, doc, node="SPA", prediction=result, seed=13):
    print(probe)
```

All three estimates fix the label column, sibling order, prompt and visible prefix.
They explain the local logit. Thresholding and ancestor closure come later.
A forced decision on an unvisited branch is counterfactual.
For a single walk or flat GLiClass, each method batches its rescoring requests.

| Method | Effect | Cost for n visible sentences |
|---|---|---|
| `sentence` (M3) | Sentence alone minus empty input | n + 1 passes |
| `occlusion` (M1) | Full prefix minus prefix without the sentence | n + 1 passes |
| `lime` | Ridge coefficient on sentence presence in random subsets | 64 passes by default, configurable from 2 to 512 |

A sentence can suffice alone and contribute little when removed if another sentence repeats it.
The splitter preserves original half-open Unicode offsets and trailing whitespace.
Only positive spans get highlighted. Empty text has no spans.
A one-sentence surrogate uses the whole versus empty contrast.
Check `stable` and weighted `r2` before interpreting the seeded surrogate.
Constant outputs and rank-deficient designs cannot establish a stable fit.
More than 512 visible sentences require a shorter input.
Multiple walks, message adapters and arbitrary decoders support decision summaries only.

`check_evidence` estimates the highlights, then runs five local probes and five full classifications.
It compares the visible text, highlights alone, their complement, and a random control with its
complement. The control preserves span lengths, order and starting quartile. It may overlap the
highlights. Check the returned offsets, especially for short documents.
A full classification can follow a different route. Sensitivity to editing, a model reader's
rating and a human's evidence marks answer different questions. None establishes the others.
