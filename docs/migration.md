# Migration

## Names of the main steps <a id="names"></a>

Since 0.2.0 the main steps have names that say what they do. The earlier names keep working,
give the same results and do not warn. The guides use the new names.

| Before | Now |
|---|---|
| `hmlc.create("name-match", taxonomy)` | `hmlc.load_model("name-match", taxonomy)` |
| `hmlc.load("my-model/")` | `hmlc.load_model("my-model/")` |
| `model.fit(train, dev=dev)` | `model.finetune(train, dev=dev)` |
| `model.tune(dev)` | `model.tune_threshold(dev)` |
| `prediction.raw_labels` | `prediction.assigned_labels` |
| `Taxonomy.from_tsv("taxonomy.tsv")` | also `hmlc.load_taxonomy("taxonomy.tsv")` |
| the command `hmlc train` | the command `hmlc finetune` |

`finetune` trains a method on labelled documents and then tunes its threshold. `tune_threshold`
only chooses the threshold and the inference settings. It changes no weights of a model; a
combination learns how to combine its members in this step. Exported predictions keep the key
`raw_labels`.

A subclass overrides `finetune` and `tune_threshold`. An override of `fit` or `tune` is not
called by HMLC any more, and defining one warns.

## From Shelver to HMLC <a id="package-name"></a>

The package was called Shelver before its first release, 0.1.0. Only the names changed.

| Before | Now |
|---|---|
| `import shelver` | `import hmlc` |
| `from shelver.evaluation import evaluate` | `from hmlc.evaluation import evaluate` |
| the command `shelver` | the command `hmlc` |
| `ShelverError`, `ShelverWarning` | `HMLCError`, `HMLCWarning` |
| `shelver.json` in a model folder | `hmlc.json` (old folders still load) |
| `SHELVER_EXTERNAL_HOME` | `HMLC_EXTERNAL_HOME` (the old variable works while the new one is unset) |

`import shelver` and the `shelver` command still work and warn that they are deprecated.
Submodules cannot be imported under the old name: `import shelver.evaluation` fails.

Environments of the out-of-process methods that were set up before the rename are in
`~/.cache/shelver/external/`. Move that folder to `~/.cache/hmlc/external/`, or set
`HMLC_EXTERNAL_HOME` to it.

`hmlc.load_model` reads existing folders with `shelver.json`. New saves write `hmlc.json`.
Save to a new folder to keep a copy for older installations.
Set `HMLC_EXTERNAL_HOME` to your previous external environment directory to reuse it.
The previous `SHELVER_EXTERNAL_HOME` setting still works when the new one is unset.

## Recommendation

`hmlc.recommended(taxonomy)` and `HierarchicalGLiClass(taxonomy)` now use
`paper-full-v1`. The previous `relevance-2-bottom-up` remains available by that name
and as `legacy-recommended`. Choose a versioned preset to keep a study fixed.
The old `paper` and explicit `HGLiClassConfig()` retain the historical training switches.
The corrected trainer applies to every preset, so no preset reproduces a run of the
research code that left out the last, shorter update of an epoch.

## Observable corrections

| Change | Consequence |
|---|---|
| Epoch planning uses the actual seed, draws and shuffle | Variable-length epochs have their own optimiser counts. Uncapped runs retain all items |
| A cap on the training examples keeps every document | Each document gives at least one example. A cap below the number of documents raises an error. A capped run can draw other chunks than before |
| Partial groups update once with actual item weights | Final short batches contribute to training. A failed fit stops and cannot be saved |
| Loss and wrong-parent masks are separate | Unsupported nodes can compete at inference. Partial records need an explicit observed depth |
| GLiClass score caps break ties by ID | A tie crossing the cap can retain a different candidate. `top(0)` returns an empty list |
| Known evaluation splits cannot fit settings | `finetune` and `tune_threshold` (earlier `fit` and `tune`) and `hmlc.tune_threshold` refuse a corpus that `load_dataset` read as the test split. Documents passed as a path, as records or as a new `Corpus` carry no split and are not checked |
| Paired reports check ordered taxonomy, input versions and gold | Re-evaluate on matching documents before computing a paired interval |

## Folders and exports

The function `hmlc.inputs.as_corpus` is also available from `hmlc.preprocessing`.
The walk that the three GLiClass methods share is in `hmlc.methods.hierarchical_gliclass`.
Prediction file and frame formats remain compatible. Use `to_dict()` to include candidate status.
A prediction carries its trace only when you ask for it with `trace=True`.
A trace is kept in memory and is not written to a prediction file.

The reader accepts format 1 folders with resolved configurations, keeping their threshold,
settings, class order, checkpoint and revision. It never substitutes the current recommendation.
A legacy folder lacks the new fingerprint, so use an intact original.
New format 2 folders bind ordered node IDs, paths, names, configuration, vocabularies and
local tokenizer metadata to the saved state. This consistency check does not authenticate
weights. Only load trusted models. Restore a complete folder on a mismatch.
Add nodes through `model.taxonomy.add_node` after loading.

A trained GLiClass folder includes its tokenizer and weights. A custom decision scorer or
relevance encoder requires its matching object when loaded with `scorer=` or `encoder=`.
Callables such as training losses are not stored as executable code.
Epoch restart files are separate from inference folders.
Member models and external environments have their own dependencies.
LLM retrieval and fitted indexes can contain sensitive training material.

## After 0.1.1

These changes correct results that were wrong without any sign of it, or make an error clearer.

| Change | Consequence |
|---|---|
| `evaluate(..., train=...)` and `compare(..., train=...)` read training documents in every input form | A path given as a string or a DataFrame as `train` gave bands as if no node had training documents. A `Path` or a list of records raised a `TypeError`. The bands are now those of the documents |
| A comparison needs the same training counts on both sides | Two reports with different counts compare without band rows and warn. Evaluate both with the same `train=...` to compare bands |
| Scores must be finite numbers | `Predictions` and `Predictions.read_jsonl` refuse a score that is no number or infinite and name the document and the node. Before, a prediction file with such a score lost it without a word |
| A difference on a single document is never marked | One document gives an interval of zero width, which says nothing about other documents. The arrow and `Comparison.significant` need at least two paired documents |
| Tuning without any correct prediction warns | The threshold is then arbitrary; this usually means that ids or labels do not match |
| The printed report names its unit | The first line of a report and of a comparison table says "scores in %" |
| A device that the machine does not have is refused | `device="cuda"` without CUDA raises a `ConfigError`. GLiClass on `device="mps"` runs on the CPU and says so |
| A loaded `Hybrid` or `Fusion` shares its taxonomy with its members | A node added after loading reaches every member, also the members of a member, as it did before saving |
| A saved RADAr model reads its label files from its own folder | A model saved by 0.1.0 or 0.1.1 can predict in a new session without being saved again |
| A saved Annif model holds no training texts | The two training corpus files are left out of the folder. Prediction is unchanged |
| `EarlyStopping` starts afresh for every training run | One callback object can serve several models and the members of a combination |
| The LLM engine can be named as a keyword | `LLMTraversal(taxonomy, backend="transformers")` sets the engine. Before, it failed at the first prediction |
| Retrieval leaves out only the query itself | A training document that merely shares an automatic id with the query stays among its neighbours |
| `hmlc finetune` and `save` check the target first | A file, a folder with other content, the current folder or a place without write permission is refused before training and before anything is written |
| A taxonomy table must give each node one parent | `Taxonomy.from_frame` refuses a node that appears with two different parents. Before, the last row won |
| `top` must be at least 1 | `predict(..., top=0)` and a negative value raise a `ConfigError`. Before, a negative value dropped the last nodes without a word |
| A fit that is refused leaves the model as it was | A restart point that does not fit the run, or a wrong callback, is refused before training starts. A fitted model stays usable |
| A new fit forgets the old tuning | After training, the threshold and the tuned settings of an earlier fit are cleared, so a model never predicts with a threshold tuned for other weights |
| A model cannot be saved while it trains | `model.save()` inside a callback raises a `NotFittedError`. Before, it wrote a folder without the trained weights. Use `checkpoint=` for restart points |
| `explain` accepts a text of a batch with its prediction | `model.explain(texts[3], node="SPQ", prediction=predictions[3])` works for a prediction with a trace. Before, only the first text of a list passed the check |
| Messages name the file | Errors about a restart point, a model folder or a trace name the path and say what differs |
| `hmlc methods --family` and `list_methods(family=...)` refuse an unknown family | The message lists the families. Before, the table was empty |
| `hmlc evaluate` reads the labelled documents from a file of any name | A file that did not end in `.jsonl` was read as one text |
| A damaged `hmlc.json` raises a `ModelFolderError` | The message names the file. Before, the error came from the JSON reader |
| A research name of a variant warns | `hgli_edge`, `mistral`, `matchxml_learned` and seven more select the method with its default settings, as before, and now say so. Pass the settings of the variant as keywords |
| `hmlc finetune` asks for the documents it needs | A method that learns from documents needs `--train` or `--data`, and every method needs documents to tune on. Before, a run without documents saved an untuned model |
| A taxonomy file in another encoding, or a folder in its place, raises a `TaxonomyError` | The message names the file. Before, the error came from the file system |
