# Examples

The scripts in the [`examples/`](https://github.com/julianschelb/hmlc/tree/main/examples) folder
of the repository run on the example dataset that ships with HMLC. Each one starts with the
steps it takes. The tests of the package run the offline ones and compile the others.

| Script | What it shows | Needs |
|---|---|---|
| `offline.py` | Classify a sentence, read candidates and labels, explain a decision | nothing |
| `compare.py` | Compare two methods with a paired interval, save, reload, add a node | nothing |
| `evaluate_dev.py` | Evaluate prediction files: tune on dev, apply to test | nothing |
| `extensions.py` | Replace the scorer, decoder, explainer, sampler; augment the training documents | nothing |
| `real_model.py` | Train the hierarchical GLiClass on a CPU, save, load, explain | the Edge weights (about 130 MB) |
| `new_nodes.py` | Add a node to a trained hierarchical GLiClass and score it | the Edge weights |
| `zero_shot.py` | Tune zero-shot GLiClass on development documents, without training | GLiClass weights |
| `train_500.py` | Train on up to 500 documents and compare with the label prior | GLiClass weights |

```bash
python examples/offline.py
python examples/train_500.py my-data/ --model large --device cuda
```

The scripts that need weights download them from the Hugging Face Hub on first use.

## The first example

```python
--8<-- "examples/offline.py"
```

## Compare two methods offline

```python
--8<-- "examples/compare.py"
```
