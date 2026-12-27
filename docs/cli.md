# CLI Reference

The `hmlc` command trains, predicts and evaluates without writing Python.

## `hmlc methods`

Lists every method with its family, kind, GPU needs, whether it scores nodes added after training,
and the extra it needs.

```bash
hmlc methods
hmlc methods --available
hmlc methods --family zero-shot
```

## `hmlc train`

Trains a method, or tunes a zero-shot method, and saves the model.

```bash
hmlc train label-prior --data my-data/ --out prior/
hmlc train label-prior --taxonomy taxonomy.tsv --train train.jsonl --dev dev.jsonl --out prior/
hmlc train label-prior --data my-data/ --out prior/ --set seed=3
```

`--set NAME=VALUE` changes a setting and can be repeated; values are read as JSON, so lists and
numbers work. `--preset` picks a named preset of the method.

## `hmlc explain`

Pass one literal text and a node from the saved model's taxonomy.
The default `decision` reports the assignment and threshold.
For single-walk GLiClass use `--method sentence`, `occlusion` or `lime` to rescore text.
Use `--seed` for the surrogate and `--json` for a structured export without document text.

```bash
hmlc explain my-model/ "Galaxies emit light." --node SPA --method sentence --device cpu
```

## `hmlc predict`

Scores documents with a saved model and writes the [prediction format](data-format.md).

```bash
hmlc predict prior/ new.jsonl --out predictions.jsonl.gz
hmlc predict prior/ new.jsonl --out predictions.jsonl.gz --threshold 0.4 --top 50
```

## `hmlc evaluate`

Evaluates a saved model, or a prediction file, on labelled documents.

```bash
hmlc evaluate prior/ my-data/test.jsonl
hmlc evaluate predictions.jsonl.gz test.jsonl --taxonomy taxonomy.tsv \
    --dev-predictions predictions_dev.jsonl.gz --dev-gold dev.jsonl
hmlc evaluate prior/ my-data/test.jsonl --json
```

A prediction file needs a threshold: `--threshold`, or development predictions and labels to tune
one, which is the protocol of the paper. `--train` adds the scores per training-frequency band, and
`--json` prints the metrics under the keys of the research `metrics.json`.

## `hmlc external`

Sets up the environments of the four methods that run out of process: MatchXML, UniDEC, HiLL and
RADAr (see [Own Environments](methods/external.md)).

```bash
hmlc external setup hill
hmlc external setup matchxml --python-version 3.8
hmlc external register hill --code-dir ~/src/HILL --python ~/envs/hill/bin/python
hmlc external status
```

`setup` clones the original code at the commit of the paper's runs, applies our patches and installs
the pinned versions. `register` records an existing checkout and Python. `status` shows which
environments are ready.
