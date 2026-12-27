# LLM methods

An open instruction-tuned language model walks down the taxonomy. At every node, it sees the
document and a numbered list of the children and answers with the numbers that apply. A grammar lets
it answer only with valid numbers, so it cannot leave the taxonomy. The probability of an answer
item is the decision score of the child, and a node scores the product along its path.

```python
from hmlc import LLMAgent, LLMRetrievalTraversal, LLMTraversal

model = LLMTraversal(taxonomy).tune_threshold(dev)                   # Qwen3-30B-A3B, zero-shot
model = LLMTraversal(taxonomy, model="mistral").tune_threshold(dev)  # Mistral-Small-3.2-24B
model = LLMRetrievalTraversal(taxonomy).finetune(train, dev=dev)     # with retrieved examples
model = LLMAgent(taxonomy).finetune(train, dev=dev)                  # with tools
```

- **`LLMTraversal`** is zero-shot.
- **`LLMRetrievalTraversal`** shows the five most similar training documents with their labels in
  every prompt, and a one-sentence description of every option, which the model writes once from
  the node's name, path and training documents.
- **`LLMAgent`** explores the taxonomy with tools: it lists children, reads descriptions, searches
  node names and retrieves examples, then submits its nodes. It needs a Qwen3 model.

`finetune` changes no weights of the language model here. For the two methods with retrieval it
stores the training documents as examples and tunes the threshold.

## Engines

```bash
python -m pip install "hmlc[llm]"
```

The LLM methods run on [vLLM](https://docs.vllm.ai/) on a GPU. vLLM installs on Linux only. On
other systems, and for small models on a CPU, they run on transformers:

```python
model = LLMTraversal(taxonomy, backend="transformers", model="qwen-small")
```

`backend="auto"`, the default, uses vLLM on a GPU when it is installed and transformers
otherwise.

## What to know <a id="comparison-scope"></a>

- Only an LLM method loads a language model. No other method of HMLC calls one.
- The saved folder of `LLMRetrievalTraversal` and `LLMAgent` holds the training documents they
  retrieve from, and their prompts show them. Keep such a folder as private as the documents.
- Try a small model first: `model="qwen-small"` checks the grammar and the prompts in minutes.
