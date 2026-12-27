# Choosing a Method

The right method depends on how many labelled documents you have, on the size of your taxonomy, on
whether you have a GPU, and on whether nodes will be added later.

| Your situation | Start with | Why |
|---|---|---|
| No labelled documents | `HierarchicalGLiClass` without training, or `ZeroShotGLiClass` | They recognise nodes by their names. Label about 200 documents to tune the threshold. |
| A few hundred labelled documents | `HierarchicalGLiClass` | One model covers nodes with many, few and no training documents. |
| Tens of thousands of labelled documents | `HierarchicalGLiClass` or `Hydra` | Compare a shared scorer with fixed level heads. |
| No GPU | `Annif` or `EmbeddingSimilarity` | Annif trains on a CPU; the embedding method needs no training. |
| Nodes are added after training | `HierarchicalGLiClass` or a zero-shot method | Trained classifiers with one output per node cannot score a new node. |

## Catalogue and local setup

Use `shelver.list_methods()` to list the implemented entries.
`shelver.get_method(name)` returns the class. `shelver.create(name, taxonomy)` constructs it.
The class name, its lowercase form and the registry name with underscores are also accepted.
Aliases identify classes. Specify the preset, language, size and model revision separately.
All entries support prediction, threshold tuning, evaluation, folder persistence and decision
summaries. The GLiClass rows marked **local** also support signed text effects on single
ordinary passes. Use [the family guides](methods/index.md) for variants.

```python
import shelver

for method in shelver.list_methods():
    print(method.name, method.explanations, method.setup_required())
```

`available` means implemented. `setup_required()` checks local imports or registered
driver paths. A missing dependency names an extra or setup command.
A clear check cannot guarantee weight availability, accelerator memory, or compatibility
with an external installation. Combinations depend on their members.
GPU requirements refer to the normal backbones. A tiny local test model can need less memory.

| Registry name | Other aliases | Training | New nodes | GPU | Extra or environment | Explanation |
|---|---|---|---|---|---|---|
| `hierarchical-gliclass` | `hgli`, `hgli_bu`, `hgli_new`, `hgli_base`, `hgli_edge` | trained or zero-shot | yes | recommended | core | decision + local |
| `flat-gliclass` | none | trained or zero-shot | yes | recommended | core | decision + local |
| `hierarchical-gliclass-ensemble` | none | members | yes | recommended | core | decision |
| `zero-shot-gliclass` | `gliclass`, `gliclass_base`, `gliclass_edge` | zero-shot | yes | recommended | core | decision + local |
| `embedding-similarity` | `emb` | zero-shot | yes | recommended | core | decision |
| `llm-traversal` | `qwen`, `mistral` | zero-shot | yes | required | llm | decision |
| `llm-rag` | `qwen_rag` | few-shot | yes | required | llm | decision |
| `llm-agent` | `qwen_agent` | few-shot | yes | required | llm | decision |
| `flat` | none | trained | no | recommended | core | decision |
| `conditional` | `cond` | trained | no | recommended | core | decision |
| `hydra` | `hydra_base`, `hydra_large` | trained | no | recommended | core | decision |
| `label-prior` | `prior` | trained | no | no | core | decision |
| `name-match` | none | trained or zero-shot | yes | no | core | decision |
| `annif` | none | trained | no | no | lexical | decision |
| `hybrid` | none | members | members | recommended | core | decision |
| `fusion` | none | members | members | recommended | core | decision |
| `matchxml` | `matchxml_learned` | trained | no | required | own environment | decision |
| `unidec` | none | trained | no | required | own environment | decision |
| `hill` | none | trained | no | required | own environment | decision |
| `radar` | none | trained | no | required | own environment | decision |

## Rules and comparisons

The comparison column suggests a control for the same split. It gives no ranking.
The final column lists test modules without the `test_` prefix.
`test_boundaries` checks all canonical names and aliases. The external tests use a synthetic driver.

| Class | Intended rule | Compare with | Saved state | Tests |
|---|---|---|---|---|
| `HierarchicalGLiClass` | GLiClass fine-tuned on the decisions of a top-down walk through the taxonomy. | Flat GLiClass | Encoder when fitted | hierarchical_gliclass, full_recipe, evidence, slow_gliclass |
| `FlatGLiClass` | Independent GLiClass scores across all label chunks with matched training exposure. | Hierarchical GLiClass | Encoder when fitted | flat_control, adapters |
| `HierarchicalGLiClassEnsemble` | Several hierarchical GLiClass models whose path scores are averaged. | Single fit | Members | hierarchical_gliclass |
| `ZeroShotGLiClass` | GLiClass walks down the taxonomy and decides which children of a node apply. | Matched zero-shot | Backbone reference | hierarchical_gliclass, slow_gliclass |
| `EmbeddingSimilarity` | Path cosine similarity raised to the strongest descendant and mapped to [0, 1]. | Zero-shot GLiClass | Node vectors | hierarchical_gliclass, slow_gliclass |
| `LLMTraversal` | An open LLM chooses children and combines their scores by path products. | Name match | Engine settings | llm, slow_llm |
| `LLMRetrievalTraversal` | LLM path products with retrieved training documents and node descriptions. | LLM traversal | Retrieval index | llm, slow_llm |
| `LLMAgent` | An LLM agent scores submitted nodes and their ancestors at one. | LLM retrieval | Retrieval index | llm, slow_llm |
| `FlatBert` | A BERT encoder with one sigmoid output per node. | Flat GLiClass | Encoder and head | encoder_methods |
| `ConditionalBert` | A BERT encoder multiplies conditional probabilities along each node’s path. | Flat BERT | Encoder and head | encoder_methods |
| `Hydra` | One shared encoder with an independent sigmoid head per taxonomy level. | Flat BERT | Encoder and heads | encoder_methods |
| `LabelPrior` | Every document gets the same score per node: its share of the training documents. | Name match | Counts | label_prior |
| `NameMatch` | Finds the names of the nodes in the text. | Prior | Match statistics | explanations, lexical_combination |
| `Annif` | Annif's tree-based linear Omikuji, alone or averaged with its lexical MLLM. | Name match | Index | lexical_combination |
| `Hybrid` | A trained method for nodes with enough examples, a zero-shot one for the rest. | Both members | Members | lexical_combination |
| `Fusion` | A monotone boosted-tree model over the scores of several methods, fitted on dev. | Best single member | Members and gate | lexical_combination |
| `MatchXML` | A transformer trained along a label tree, with the taxonomy (or a learned tree). | Flat BERT | Driver files | external |
| `UniDEC` | A dual encoder and a classifier trained jointly; the taxonomy enters by name. | Flat BERT | Driver files | external |
| `HiLL` | A structure encoder of the taxonomy, aligned with the text contrastively. | HYDRA | Driver files | external |
| `Radar` | A light transformer decoder that writes the label set level by level. | HYDRA | Driver files | external |

## Research options

| Question | Option or boundary |
|---|---|
| What changes when the walk is removed? | Compare matched names and rich labels with `flat-gliclass`. Score all chunks before the output cap |
| Does scoring children help? | Compare static paths, static children, random order and relevance. An advantage over random order alone cannot settle the static comparison |
| Does a parent state add information? | Compare the experimental parent and local adapters on the same fit budget. Keep HYDRA as a separate level-wise baseline |
| Does an explicit structure help? | A structural approximation failed its shuffled control. A separate graph comparison is unverified. Revisit only with a matched candidate set and trained control |
| Does a change need retraining? | Ranking, adjustment, masks, different starting weights and added supervision do. Flow, relative decoding and expected hF1 can reuse weights |
| Can new examples help? | Compare top-level or approved offline additions with equal-volume duplication. Privileged true-label generation is a diagnostic only |
| What about additional routing or correction? | Learned correction, graph routing, pseudo-label completion and verifier cascades need independent matched evidence. No automatic release or hidden generation |
| Can I audit a release? | Use [finite-pool acceptance](calibration.md) on a separate calibration design and review pool. A class threshold alone is insufficient |

See [migration](migration.md) for the versioned recipe, [extensions](extensions.md) for training
and [evaluation](evaluation.md) for matched reports.
