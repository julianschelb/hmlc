# Predictions

Every method returns `Predictions`: one `Prediction` per document, whose best nodes are
`Candidate` objects. [Read the results](../results.md) walks through them.

::: hmlc.predictions.Predictions

::: hmlc.predictions.Prediction

::: hmlc.predictions.Candidate

## Helpers

Two functions cut a score table to its best nodes. They break ties differently on purpose.

::: hmlc.predictions.top_scores

::: hmlc.predictions.top_columns
