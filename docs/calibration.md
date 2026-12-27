# Acceptance policies <a id="accept-or-abstain"></a>

A threshold answers "which labels does the classifier predict?". An acceptance policy answers
a different question: "which predictions may be released without a person looking at them?".
It works on pairs of a document and a candidate node. It releases a group of pairs only if a
judged sample of the group supports it, and it abstains on the rest.

A policy gives a statement about a group of pairs. It gives no probability for a single pair
and no guarantee for a single document.

## A worked audit

The example below makes up 20 calibration documents and a pool of 100 documents. In both, the
classifier proposes *Science* with a score of 0.95, and the proposal is always right.

```python
import hmlc
from hmlc.calibration import AcceptancePolicy

taxonomy = hmlc.load_example().taxonomy


def make(count, prefix):
    documents = hmlc.Corpus(
        [hmlc.LabelledDocument(f"{prefix}{i}", f"text {i}", {"S", "SP"}) for i in range(count)],
        taxonomy=taxonomy,
    )
    scores = [{"S": 0.95} for _ in documents]
    return hmlc.Predictions(documents.ids, scores, taxonomy=taxonomy), documents


design, design_gold = make(20, "design-")
pool, pool_gold = make(100, "pool-")

policy = AcceptancePolicy.fit(design, design_gold, counts={}, policy="audit80", inspect=40)
print(policy.cuts)
```

```text
(0.95, None, None)
```

`fit` reads the calibration documents with their gold labels and looks for a score cut per
group of nodes. `counts` holds the training documents per node. Here it is empty, so *Science*
falls into the group of nodes without training documents, and that group gets the cut 0.95.

```python
truth = pool_gold.gold()
judged = []


def judge(document_id, node):
    judged.append((document_id, node))
    return node in truth[document_id]  # in real use, a person answers


audit = policy.apply(pool, judge=judge)
print(len(audit.inspected), "judged,", len(audit.accepted), "released,", len(audit.abstained), "left")
print("lower bound on the precision of the released pairs:", round(audit.lower[0], 3))
```

```text
40 judged, 60 released, 0 left
lower bound on the precision of the released pairs: 0.9
```

`apply` draws 40 of the 100 candidate pairs at random and asks `judge` about each. All 40 are
right. From this sample, an exact bound says how many of the other 60 pairs can be wrong at
most, at the stated confidence. The bound on their precision is above the target of 80%, so the
60 pairs are released. The 40 judged pairs are not released by the policy: a person has already
decided them.

```python
print(audit.evaluate(pool_gold))
```

```text
AuditReport(precision=1.0, recall=0.3, retention=0.6, accepted=60, inspected=40, abstained=0, gold=200)
```

`evaluate` measures a finished audit against gold labels: the precision of the released pairs,
their recall against all gold pairs of the pool, and the share of candidates that were
released. All three are proportions between 0 and 1. The pool has 200 gold pairs (*Science* and
*Physics* for each document) and 60 were released, so the recall is 0.3.

## How a policy decides

Pairs are grouped by the training documents of their node, with the bands of the
[evaluation](evaluation.md): none, 1 to 9, 10 to 99, and 100 or more.

**The three sparse groups.**

1. On the calibration documents, `fit` looks for the lowest score at which the pairs above it
   reach a target precision. A cut needs at least ten pairs above it and never splits pairs with
   equal scores. Without such a score the group has no cut and stays with people.
2. In the pool, `apply` judges a uniform sample of the pairs above the cut, at most `inspect`
   pairs (200 by default).
3. From the errors in the sample it computes an upper bound on the errors among the pairs that
   were not judged. The bound is exact for a sample drawn without replacement from a fixed
   pool. If the bound meets the target, those pairs are released.

| Policy | Target on the calibration pairs | What releases the rest of the pool |
|---|---|---|
| `human` | none | Nothing. Every sparse pair stays with people. |
| `audit80` | 90% precision | A lower bound of 80% on the precision of the pairs not judged |
| `probation` | 85% precision | First, ten pairs per node, drawn at random, are judged. A node with ten or fewer candidates, or with more than one error, drops out. Then a lower bound of 90% |

**The frequent group** (100 or more training documents) is tested on the calibration documents
alone, with a fixed sequence of 140 cuts and a target precision of 90%. Nothing is judged in
the pool.

`audit.lower` holds the bound of each sparse group and the tested target of the frequent group,
and `None` where no check was possible. `audit.confidence` is 1 minus `delta`, the one-sided
error probability of each group (0.025 by default).

## What the bounds assume <a id="sampling-assumptions"></a>

- The sample is drawn uniformly from the pairs above the cut, and the judgements are right.
- The model, its settings and the way candidates are built are the same for the calibration
  documents and the pool. A changed model needs a new policy.
- The calibration documents, the pool, and the documents used for training and tuning are
  disjoint. `apply` refuses a pool that shares documents with the calibration set.
- One audit is planned and run once. Repeating it until it passes voids the bound.
- For the frequent group: the calibration documents are independent and represent the pool.

A bound holds for a group as a whole. It never says that a particular document is right.

## The walk of the hierarchical GLiClass

For the hierarchical GLiClass, `WalkCalibration` builds the candidates from every node the walk
scored and chooses the bottom-up weight on the calibration documents.

<!-- not run: needs a trained GLiClass model -->
```python
from hmlc.calibration import WalkCalibration

calibration = WalkCalibration.fit(model, calibration_documents, policy="audit80", seed=13)
audit = calibration.apply(pool_documents, judge=review)
```

`review(document_id, node)` returns `True` or `False`. Keep the documents for training, tuning,
calibration, review and evaluation apart.
