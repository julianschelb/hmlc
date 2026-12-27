# Lexical methods

Lexical methods work on the words of a text. They run on a CPU and load no model weights.

## NameMatch

`NameMatch` finds the names of the nodes in the text. A name is matched in lower case, and
also in the variants a classification typically uses: parts split at ";", "&", "/", "and",
"or", "und" and "oder", and inverted names such as "Neoplasms, Glandular". Text in parentheses
is dropped from a name. Variants with fewer than four letters are ignored. Only digits and
Latin letters, with the accents of western European languages, are matched, so a name in
another script never matches.

```python
import hmlc

data = hmlc.load_example()
model = hmlc.NameMatch(data.taxonomy)
model.tune_threshold(data.dev)
text = "Quantum physics describes how light interacts with matter."
print(dict(model.predict(text)[0].scores))
print(model.explain(text, node="SPQ").spans)
```

```text
{'SP': 1.0, 'SPQ': 1.0}
(Span(start=0, end=15, effect=1.0),)
```

Without training documents, every match scores 1. With them, `finetune` counts how often a
name meant its node. A match then scores the share of training documents containing the name
that carry the node, smoothed towards the share over all names.

```python
trained = hmlc.NameMatch(data.taxonomy).finetune(data.train, dev=data.dev)
print(trained.stats)
print(trained.explain("A history of science.", node="S").reason)
```

```text
{'S': [1, 1]}
Smoothed reliability (1 + 2 × 1) / (1 + 2).
```

`stats` holds, per node, the training documents whose text contains its name and how many of
them carry the node. Use the name matcher as a transparent rule and as a reference for other
methods: every label goes back to characters in the text.

## Annif

`Annif` wraps [Annif](https://annif.org/), a toolkit for subject indexing. It needs the extra:

```bash
python -m pip install "hmlc[lexical]"
```

<!-- not run: needs the lexical extra -->
```python
model = hmlc.Annif(data.taxonomy).finetune(data.train, dev=data.dev)
```

Annif tokenizes with NLTK and fetches its tokenizer data `punkt_tab` at first use if it is
missing. Install it beforehand for offline work: `python -m nltk.downloader punkt_tab`.

It trains Omikuji, a tree-based linear classifier, alone or averaged with the lexical backend
MLLM, and the development documents choose between the two. It needs training documents and
cannot score a node that was added later.

## Comparing <a id="comparison-scope"></a>

Compare both with the label prior on the same documents. A method that does not beat the name
matcher on nodes without training documents has learned little about them.
