# Accept or abstain

The classifier's threshold, a normalised score, a probability estimate and a release decision
answer different questions. This policy accepts or abstains on candidate pairs.
It does not estimate a calibrated probability for each pair.

```python
import shelver
from shelver.calibration import AcceptancePolicy

data = shelver.load_example()
model = shelver.NameMatch(data.taxonomy).fit(data.train, dev=data.dev[:4])
design = data.dev[4:]
policy = AcceptancePolicy.fit(
    model.predict(design), design, counts=data.train.label_counts(), policy="human"
)
audit = policy.apply(model.predict(data.test))
print(audit.evaluate(data.test))
```

The small synthetic example deliberately abstains.
For the main walk use `WalkCalibration.fit(model, design, policy="audit80", seed=13)`.
It chooses the bottom-up weight by cumulative ranking errors on calibration labels
and retains all visited raw path scores. Use `calibration.apply(pool, judge=review)`
with a callable `review(document_id, node)` returning a Boolean judgement.
Keep training, tuning, calibration, review and evaluation records separate.
Changing the model requires fitting a new policy. The generic policy expects the same frozen
scorer and candidate construction in both calls. A sparse prediction file can omit candidates.

## Sampling assumptions

The three sparse bands contain nodes with zero, 1 to 9, or 10 to 99 training documents.
A design cutoff needs at least ten pairs and includes whole ties.
`human` withholds the sparse groups. `audit80` seeks 90% design precision and checks an 80%
lower bound on the remaining pool. `probation` uses 85% on design and checks ten pairs per
eligible node, retaining nodes with at most one error for a subsequent 90% pool check.

Within each resulting fixed band, draw up to 200 pairs uniformly without replacement.
Invert the hypergeometric lower tail for total errors and subtract observed errors before
dividing by the uninspected count. Inspected pairs are excluded from release.
Complete inspection leaves no pairs to accept.
The one-sided tail probability defaults to 0.025 per band. The bounds depend on uniform
sampling, fixed eligibility, reliable judgements and a single planned audit.
They give no per-document guarantee.

For 100 or more training documents per node the separate rule uses a fixed sequence of
140 cutoffs. A document-level betting test checks excess errors above the 10% allowance,
starting at the expected design volume of 150 pairs and stopping at the first failure.
It assumes representative independent calibration documents and a stable deployment distribution.
Its 90% target is a tested criterion, distinct from a measured finite-pool fraction.

`audit.lower` reports the band bounds or tested target, with `None` for an unavailable check.
`audit.evaluate(gold)` measures pooled precision among released pairs, recall against **all**
gold pairs, retention among all submitted candidates, inspected sample size, accepted count
and abstentions. Fractions use the unit scale. Precision is undefined when nothing is released.
No extra ancestors are silently released.
