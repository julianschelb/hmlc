# Choose and train a model <a id="choosing-a-method"></a>

Start with the hierarchical GLiClass. One model covers nodes with many, few and no training
documents, and it keeps working when the taxonomy grows. The other methods are there for
comparison and for special situations. This page gives the routes from a first offline try to
a trained model, and then the full list of methods.

## Five routes

| Route | When | What it needs |
|---|---|---|
| The name matcher | A first try, a baseline, or a transparent rule | Nothing: no weights, no GPU, no training |
| Pretrained GLiClass | No labelled documents for training | The model weights; about 200 labelled documents to tune the threshold |
| Fine-tuned GLiClass | A few hundred labelled documents or more | The weights; a GPU for real data |
| The reference preset | Results that must stay comparable over time | The same, with a named preset |
| A matched comparison | You want to know what a part of the method adds | A second model trained on the same documents |

### The name matcher

```python
import hmlc

data = hmlc.load_example()
model = hmlc.load_model("name-match", data.taxonomy)
model.tune_threshold(data.dev)
print(model.predict("How jazz shaped American poetry")[0].labels)
```

```text
('A', 'AL', 'AM', 'ALP', 'AMJ')
```

[Start offline](getting-started.md) explains this result.

### Pretrained GLiClass

Without training documents, the hierarchical GLiClass uses the pretrained weights and recognises
nodes by their names. `tune_threshold` chooses the settings of the walk and the threshold on
development documents. It does not change the weights.

<!-- not run: downloads the Edge weights -->
```python
model = hmlc.load_model("hierarchical-gliclass", data.taxonomy, model="edge", device="cpu")
model.tune_threshold(data.dev)
print(model.predict("How jazz shaped American poetry")[0])
```

### Fine-tuned GLiClass

`finetune` trains on the training documents and then tunes the threshold on the development
documents.

<!-- not run: downloads the Edge weights -->
```python
model = hmlc.load_model(
    "hierarchical-gliclass", data.taxonomy, model="edge", device="cpu", epochs=1
)
model.finetune(data.train, dev=data.dev)
print(model.evaluate(data.test))
model.save("my-model/")

model = hmlc.load_model("my-model/")
```

On the example dataset this runs on a CPU in well under a minute once the weights are cached.
For real data, use `model="large"` on a GPU and leave `epochs` unset.
[The hierarchical GLiClass](methods/hierarchical-gliclass.md) follows a document and a training
step through the method.

### The reference preset

`hmlc.load_model("hierarchical-gliclass", taxonomy)` and `hmlc.recommended(taxonomy)` use the
preset `recommended`, which may point to other settings in a later version. Name a versioned
preset to keep a study fixed.

```python
model = hmlc.load_model("hierarchical-gliclass", data.taxonomy, preset="paper-full-v1")
print(model.config.model, model.config.max_items, model.config.mask_loss)
print(model.config == hmlc.recommended(data.taxonomy).config)
```

```text
large 0 True
True
```

`load_model` with a method name downloads nothing. The weights are loaded at the first
`finetune`, `tune_threshold` or `predict`.

### A matched comparison <a id="research-options"></a>

To learn what a part of the method adds, change that part alone and keep the documents, the
seed and the budget.

| Question | Compare the hierarchical GLiClass with |
|---|---|
| What does the walk add? | `FlatGLiClass`, the same model trained with the same number of passes and scored without a walk |
| What does training add? | The same constructor before `finetune`, tuned on the same development documents |
| What do the children in the label texts add? | The preset `matched-names` |
| Does it beat a simple reference? | `label-prior` and `name-match` |

Evaluate both on the same test documents and pair the reports, as
[Evaluation](evaluation.md) shows.

## What a method needs <a id="catalogue-and-local-setup"></a>

- **Downloads.** The GLiClass methods, the BERT baselines, the embedding method and the LLM
  methods load weights from the Hugging Face Hub at first use and keep them in its cache. Set
  `HF_HUB_OFFLINE=1` to forbid downloads once the cache is filled. The name matcher and the
  label prior download nothing. Annif needs the NLTK tokenizer data `punkt_tab` and fetches it
  at first use, whatever `HF_HUB_OFFLINE` says. Install it beforehand for offline work:
  `python -m nltk.downloader punkt_tab`.
- **Extras.** `pip install "hmlc[lexical]"` adds Annif. `pip install "hmlc[llm]"` adds the
  engines of the LLM methods; vLLM installs on Linux only.
- **Hardware.** `device="auto"` uses a GPU if there is one. The LLM methods and the four
  out-of-process methods need a GPU in practice. The others run on a CPU, slowly for large data.
- **Own environments.** MatchXML, UniDEC, HiLL and RADAr run original research code in an
  environment of their own. `hmlc external setup NAME` builds it.

`setup_required()` reports what is missing on this machine, without loading any weights. It
returns `None` when nothing is missing, and otherwise the extra to install or the command to
run, such as `hmlc external setup hill`. For a combination it asks you to check the members.

```python
for method in hmlc.list_methods()[:2]:
    print(method.name, "->", method.setup_required())
```

```text
hierarchical-gliclass -> None
flat-gliclass -> None
```

## All methods <a id="rules-and-comparisons"></a>

```python
print(hmlc.list_methods())
```

```text
method                          family       kind                  GPU          new nodes  extra            status
------------------------------  -----------  --------------------  -----------  ---------  ---------------  ---------
hierarchical-gliclass *         ours         trained or zero-shot  recommended  yes        -                available
flat-gliclass                   flat         trained or zero-shot  recommended  yes        -                available
hierarchical-gliclass-ensemble  ours         combination           recommended  yes        -                available
zero-shot-gliclass              zero-shot    zero-shot             recommended  yes        -                available
embedding-similarity            zero-shot    zero-shot             recommended  yes        -                available
llm-traversal                   llm          zero-shot             required     yes        llm              available
llm-rag                         llm          few-shot              required     yes        llm              available
llm-agent                       llm          few-shot              required     yes        llm              available
flat                            flat         trained               recommended  no         -                available
conditional                     flat         trained               recommended  no         -                available
hydra                           level-wise   trained               recommended  no         -                available
label-prior                     baseline     trained               no           no         -                available
name-match                      lexical      trained or zero-shot  no           yes        -                available
annif                           lexical      trained               no           no         lexical          available
hybrid                          combination  combination           recommended  yes        -                available
fusion                          combination  combination           recommended  yes        -                available
matchxml                        xmc          trained               required     no         own environment  available
unidec                          xmc          trained               required     no         own environment  available
hill                            structure    trained               required     no         own environment  available
radar                           generative   trained               required     no         own environment  available

* recommended, settings may change
```

- **family** groups related methods; `ours` is the family of the paper's own method.
- **kind** says whether a method trains (`trained`), works without training documents
  (`zero-shot`), uses training documents as examples without training (`few-shot`), or combines
  other methods.
- **new nodes** says whether the method scores a node that was added after training.
- **extra** names the extra to install, or `own environment`.

A method is loaded by its registry name, `hmlc.load_model("hydra", taxonomy)`, or built from
its class, `hmlc.Hydra(taxonomy)`. The class name and the research names of the paper's code,
such as `hgli` or `qwen_rag`, work as registry names too. A research name that stands for a
variant, such as `hgli_edge` or `mistral`, selects the method with its default settings and
warns. Pass the settings of the variant as keywords.

| Family | Methods | Page |
|---|---|---|
| GLiClass | `hierarchical-gliclass`, `flat-gliclass`, `hierarchical-gliclass-ensemble` | [The hierarchical GLiClass](methods/hierarchical-gliclass.md) |
| Zero-shot | `zero-shot-gliclass`, `embedding-similarity` | [Zero-shot methods](methods/zero-shot.md) |
| LLM | `llm-traversal`, `llm-rag`, `llm-agent` | [LLM methods](methods/llm.md) |
| Trained baselines | `flat`, `conditional`, `hydra`, `label-prior` | [Trained baselines](methods/trained.md) |
| Lexical | `name-match`, `annif` | [Lexical methods](methods/lexical.md) |
| Combinations | `hybrid`, `fusion` | [Combinations](methods/combinations.md) |
| Out of process | `matchxml`, `unidec`, `hill`, `radar` | [Own environments](methods/external.md) |

## Which method for which situation

| Your situation | Start with | Why |
|---|---|---|
| No labelled documents | `hierarchical-gliclass` without training | It recognises nodes by their names. Label about 200 documents to tune the threshold. |
| A few hundred labelled documents | `hierarchical-gliclass` | One model covers nodes with many, few and no training documents. |
| Tens of thousands of labelled documents | `hierarchical-gliclass`, compared with `hydra` | A trained baseline with one output per node becomes competitive on frequent nodes. |
| No GPU | `name-match`, `annif` or `embedding-similarity` | The first two run on a CPU. The embedding method needs no training. |
| Nodes are added after training | `hierarchical-gliclass` or a zero-shot method | A method with one output per node cannot score a new node. |
| You must be able to explain every label | `name-match` | Every label goes back to characters in the text. |

Every method supports `finetune` or `tune_threshold`, `predict`, `explain` with
`method="decision"`, `evaluate` and `save`, and `hmlc.load_model` loads it again. The estimated effects of sentences
([Inspect a decision](decisions.md)) exist for `hierarchical-gliclass`, `zero-shot-gliclass`
and `flat-gliclass` with a single walk.
