# Methods in their own environment

Four methods of the paper are large research codebases with old dependencies: MatchXML, UniDEC,
HiLL and RADAr. HMLC runs each of them out of process, in a Python environment of its own, behind
the same interface as every other method.

```python
from hmlc import HiLL

model = HiLL(taxonomy).finetune(train, dev=dev)
predictions = model.predict(["A study of the gaps between consecutive primes."])
model.save("hill-model/")
```

All four need a GPU in practice. They train a BERT encoder for many epochs, and HiLL needed 18.5 GPU
hours on PubMed.

## Setting up an environment

HMLC does not ship the original code. `hmlc external setup` clones the original repository at
the commit of the paper's runs, applies our patches and installs the versions of the paper's runs in
a new virtual environment:

```bash
hmlc external setup hill
hmlc external status
```

Setup uses [uv](https://docs.astral.sh/uv/) when it is installed, since uv also installs the Python
version that a method needs. Without uv, that Python version must be on the PATH (for example
`python3.10` for HiLL). The environments live in `~/.cache/hmlc/external/`. The environment
variable `HMLC_EXTERNAL_HOME` moves them.

If you already have a checkout and an environment, register them instead:

```bash
hmlc external register hill --code-dir ~/src/HILL --python ~/envs/hill/bin/python
```

The checkout must be at the pinned commit, with our patches applied. Without an environment, `finetune`
raises an `ExternalMethodError` that names the setup command.

| Method | Original code | Commit | Python | Licence |
|---|---|---|---|---|
| MatchXML | https://github.com/huiyegit/MatchXML | `9a61512` | 3.8 | none given |
| UniDEC | https://github.com/the-catalyst/UniDEC | `e763851` | 3.11 | MIT in the README, no licence file |
| HiLL | https://github.com/Rooooyy/HILL | `85e90ff` | 3.10 | MIT |
| RADAr | https://github.com/yousef-younes/RADAr | `5cb2b78` | 3.12 | none given |

Check the licence of the original code before you use a method in your work.

## How it works

`finetune` writes the taxonomy, the training documents and the development documents in the
[data format](../data-format.md) to a temporary folder. It then runs our driver in the method's
environment. The driver trains the method, saves the model and
scores the development documents. HMLC tunes the threshold on these scores. `predict` runs the
driver again: it loads the saved model and scores the new documents. Data passes only through files,
so each environment may use its own Python and library versions.

`save` copies the trained model into the model folder, so a saved HiLL model holds the BERT weights
and the structure encoder. The output of the training run is kept as `driver.log` in that folder.
The output of a prediction run is shown only when it fails. HiLL, RADAr and UniDEC keep the epoch
with the best dev hF1. MatchXML trains a fixed number of steps and ignores `patience`.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `encoder` | `bert-base-uncased` | The encoder. The paper used `deepset/gbert-base` for GermEval. |
| `epochs` | the paper's rule | The epoch cap: about 400,000 training examples, between 10 and 20 epochs. |
| `patience` | the paper's rule | Epochs without a new best dev hF1 before training stops. |
| `options` | `()` | More options of the driver, as `"name=value"`. |

The batch size of prediction is a runtime choice, as for every method:
`HiLL(taxonomy, inference_batch_size=64)`. RADAr scores with its own batch size and ignores it.

`MatchXML` has one more setting, `tree`. With `"taxonomy"`, the default, it trains along the
taxonomy; with `"learned"`, along a label tree that it learns by clustering. `UniDEC` runs without
in-batch clustering, as in the paper's runs.

```python
from hmlc import MatchXML

model = MatchXML(taxonomy, tree="learned", encoder="deepset/gbert-base").finetune(train, dev=dev)
```

The `device` argument picks the GPU: `HiLL(taxonomy, device="cuda:1")` runs the driver on the second
GPU only, and `device="cpu"` hides every GPU from it.

## Comparison scope

Check each upstream licence and register a working, pinned environment. The adapter tests use a small process that implements the file protocol. They cannot establish that an upstream installation works.
