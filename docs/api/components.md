# Research components

The parts behind the guides, for readers who want to replace or reuse one.
[Training and extensions](../extensions.md) shows them in use.

## Inputs and training

Input conversion, sentence offsets, augmentation, and the pieces of the training loop of the
hierarchical GLiClass.

::: hmlc.preprocessing.as_corpus

::: hmlc.preprocessing.sentences

::: hmlc.augmentation.Addition

::: hmlc.augmentation.augment

::: hmlc.augmentation.Augmentation

::: hmlc.augmentation.Record

::: hmlc.training.batches

::: hmlc.training.restart.Restart

::: hmlc.methods.hierarchical_gliclass.items.build_items

::: hmlc.methods.hierarchical_gliclass.training.epoch_budget

::: hmlc.experimental.message_model

## Prediction and explanation

The scorer interface, the replay of a walk, the records a traced prediction keeps, and the
explanation built from them.

::: hmlc.methods.hierarchical_gliclass.walk.Scorer

::: hmlc.methods.hierarchical_gliclass.walk.replay

::: hmlc.inference.trace.Trace

::: hmlc.inference.trace.Edge

::: hmlc.inference.trace.Decision

::: hmlc.explainability.decision.explain

::: hmlc.explainability.result.Explanation

::: hmlc.explainability.result.Evidence

::: hmlc.explainability.result.Span

::: hmlc.explainability.checks.check_evidence

::: hmlc.explainability.checks.Probe

## Evaluation and calibration

Cross-fitted estimates on development documents, and the acceptance policies.

::: hmlc.evaluation.folds.cross_fit

::: hmlc.evaluation.folds.CrossFit

::: hmlc.calibration.walk.WalkCalibration

::: hmlc.calibration.policy.AcceptancePolicy

::: hmlc.calibration.policy.Audit

::: hmlc.calibration.policy.AuditReport

::: hmlc.calibration.bounds.errors_upper
