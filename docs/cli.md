# CLI reference

The `hmlc` command fine-tunes, predicts, explains and evaluates without writing Python.

```bash
hmlc --help            # the commands, with examples
hmlc --version
hmlc finetune --help   # the options of one command
```

Results go to standard output, and progress and errors to standard error. The exit code is 0 on
success and 2 for a wrong command line, a file that is missing or cannot be written, and an
error that HMLC reports. Any other error ends with a traceback and exit code 1. `-q` before the
command prints results only.

## `hmlc methods`

Lists every method with its family, kind, GPU needs, whether it scores nodes added after training,
and the extra it needs.

```bash
hmlc methods
hmlc methods --available
hmlc methods --family zero-shot
```

An unknown family is an error, and the message lists the families.

## `hmlc finetune`

Fine-tunes a method on labelled documents, or tunes the threshold of a method that needs no
training, and saves the model. `hmlc train` is the earlier name of this command and still works.

```bash
hmlc finetune label-prior --data my-data/ --out my-model/
hmlc finetune label-prior --taxonomy taxonomy.tsv --train train.jsonl --dev dev.jsonl --out my-model/
hmlc finetune label-prior --data my-data/ --out my-model/ --set seed=3
```

`--set NAME=VALUE` changes a setting and can be repeated; values are read as JSON, so lists and
numbers work. `--preset` picks a named preset of the method.

The output folder is checked before training starts. It must be new, empty, or the folder of a
saved model, which is then replaced as a whole. A file, another folder with content, the
current folder and a place without write permission are refused.

## `hmlc predict`

Scores documents with a saved model and writes the [prediction format](data-format.md).

```bash
hmlc predict my-model/ new.jsonl --out predictions.jsonl.gz
hmlc predict my-model/ new.jsonl --out predictions.jsonl.gz --threshold 0.4 --top 50
```

## `hmlc explain`

Explains one decision: pass one text and a node of the saved model's taxonomy. The default
method `decision` reports the status of the node, the rule and the threshold. For a GLiClass
model with a single walk, `--method sentence`, `occlusion` or `lime` estimate the effect of
each sentence. `--seed` sets the seed of `lime`, and `--json` prints the result without the
text. [Inspect a decision](decisions.md) explains the output.

```bash
hmlc explain my-model/ "Galaxies emit light." --node SPA --method sentence --device cpu
```

## `hmlc evaluate`

Evaluates a saved model, or a prediction file, on labelled documents.

```bash
hmlc evaluate my-model/ my-data/test.jsonl
hmlc evaluate predictions.jsonl.gz test.jsonl --taxonomy taxonomy.tsv \
    --dev-predictions predictions_dev.jsonl.gz --dev-gold dev.jsonl
hmlc evaluate my-model/ my-data/test.jsonl --json
```

The file with the labelled documents is read as JSON lines whatever its name. A prediction file
needs a threshold: `--threshold`, or development predictions and labels to tune
one, which is the protocol of the paper. `--train` adds the scores per training-frequency band, and
`--json` prints the metrics under the keys of the research `metrics.json`.

## `hmlc external`

Sets up the environments of the four methods that run out of process: MatchXML, UniDEC, HiLL and
RADAr (see [Own environments](methods/external.md)).

```bash
hmlc external setup hill
hmlc external setup matchxml --python-version 3.8
hmlc external register hill --code-dir ~/src/HILL --python ~/envs/hill/bin/python
hmlc external status
```

`setup` clones the original code at the commit of the paper's runs, applies our patches and installs
the pinned versions. `register` records an existing checkout and Python. `status` shows which
environments are ready.
