# Examples

The scripts in the `examples/` folder of the repository run on the example dataset that ships with
Shelver, or on a dataset folder of your own.

| Script | What it shows |
|---|---|
| `offline.py` | Find and explain a name without a network connection |
| `real_model.py` | Train, save and reload Edge, then explain an alternative |
| `compare.py` | Compare against a label prior with a paired interval and add a node |
| `extensions.py` | Supply a sampler, scorer, decoder, augmentation or explainer |
| `train_500.py` | Train the hierarchical GLiClass on up to 500 documents and evaluate it |
| `zero_shot.py` | Tune zero-shot GLiClass on development documents, without training |
| `evaluate_dev.py` | Evaluate prediction files with the protocol of the paper |
| `new_nodes.py` | Add a node to the taxonomy of a trained model and score it |

```bash
python examples/train_500.py                     # the example dataset, the small model on a CPU
python examples/train_500.py my-data/ --model large
```

## Compare two methods offline

```python
--8<-- "examples/compare.py"
```
