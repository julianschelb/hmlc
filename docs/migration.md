# Migration

## Package name

Shelver is now HMLC. Use `import hmlc` in Python and `hmlc` on the command line.
Update submodule imports such as `from hmlc.evaluation import evaluate`.
The old top-level import and command are deprecated.
Use `HMLCError` and `HMLCWarning` for the base exception and warning.

`hmlc.load` reads existing folders with `shelver.json`. New saves write `hmlc.json`.
Save to a new folder to keep a copy for older installations.
Set `HMLC_EXTERNAL_HOME` to your previous external environment directory to reuse it.
The previous `SHELVER_EXTERNAL_HOME` setting still works when the new one is unset.

## Recommendation

`hmlc.recommended(taxonomy)` and `HierarchicalGLiClass(taxonomy)` now use
`paper-full-v1`. The previous `relevance-2-bottom-up` remains available by that name
and as `legacy-recommended`. Choose a versioned preset to keep a study fixed.
The old `paper` and explicit `HGLiClassConfig()` retain the historical training switches.
The corrected trainer applies to every preset. These presets cannot reproduce an omitted update.

## Observable corrections

| Change | Consequence |
|---|---|
| Epoch planning uses the actual seed, draws and shuffle | Variable-length epochs have their own optimiser counts. Uncapped runs retain all items |
| Capped draws reserve document coverage | A cap below the document count raises an error. Bounded runs can sample different chunks |
| Partial groups update once with actual item weights | Final short batches contribute to training. A failed fit stops and cannot be saved |
| Loss and wrong-parent masks are separate | Unsupported nodes can compete at inference. Partial records need an explicit observed depth |
| GLiClass score caps break ties by ID | A tie crossing the cap can retain a different candidate. `top(0)` returns an empty list |
| Known evaluation splits cannot fit settings | Supply disjoint labelled training and development data. Preserve split provenance when importing files |
| Paired reports check ordered taxonomy, input versions and gold | Re-evaluate on matching documents before computing a paired interval |

## Folders and exports

The function `hmlc.inputs.as_corpus` is also available
from `hmlc.preprocessing`. The shared walk still lives with hierarchical GLiClass.
Prediction file and frame formats remain compatible. Use `to_dict()` to include candidate status.
Trace reuse is opt-in and in memory only.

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
