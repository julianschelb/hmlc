# Lexical Methods

```python
from shelver import Annif, NameMatch

model = NameMatch(taxonomy).fit(train, dev=dev)
model = Annif(taxonomy).fit(train, dev=dev)        # pip install ".[lexical]"
```

- **`NameMatch`** finds the names of the nodes in the text, with variants such as inverted names
  ("Neoplasms, Glandular"). With training documents, a match scores how often the name meant the
  node in training; without them, every match scores 1.
- **`Annif`** trains on a CPU. Its tree-based linear classifier Omikuji works alone or averaged with
  its lexical backend MLLM; the development set chooses between the two.

## Comparison scope

Use name matching for a transparent rule and Annif when a fitted lexical index is appropriate. Compare both against a prior on the same documents.
