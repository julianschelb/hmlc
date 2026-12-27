# Evaluation

`evaluate` scores a model or its predictions against gold labels and returns a `Report`.
[Evaluation](../evaluation.md) explains the metrics with a worked example.

::: hmlc.evaluation.evaluate.evaluate

::: hmlc.evaluation.evaluate.tune_threshold

::: hmlc.evaluation.evaluate.compare

## Results

::: hmlc.evaluation.report.Report

::: hmlc.evaluation.report.Comparison

::: hmlc.evaluation.report.ComparisonTable

::: hmlc.evaluation.bands.BandScores

## The port of the research evaluator

These two modules repeat the arithmetic of the evaluator of the paper's code on plain dicts. A
test compares them with its recorded output.

::: hmlc.evaluation.metrics
    options:
      heading_level: 3

::: hmlc.evaluation.thresholds
    options:
      heading_level: 3
