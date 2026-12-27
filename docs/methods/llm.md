# LLM Methods

An open instruction-tuned language model walks down the taxonomy. At every node, it sees the
document and a numbered list of the children and answers with the numbers that apply. A grammar lets
it answer only with valid numbers, so it cannot leave the taxonomy. The probability of an answer
item is the decision score of the child, and a node scores the product along its path.

```python
from shelver import LLMAgent, LLMRetrievalTraversal, LLMTraversal

model = LLMTraversal(taxonomy).tune(dev)                       # Qwen3-30B-A3B, zero-shot
model = LLMTraversal(taxonomy, model="mistral").tune(dev)      # Mistral-Small-3.2-24B
model = LLMRetrievalTraversal(taxonomy).fit(train, dev=dev)    # with retrieved examples
model = LLMAgent(taxonomy).fit(train, dev=dev)                 # with tools
```

- **`LLMTraversal`** is zero-shot.
- **`LLMRetrievalTraversal`** shows the five most similar training documents with their labels in
  every prompt, and a one-sentence description of every option, which the model writes once from
  the node's name, path and training documents.
- **`LLMAgent`** explores the taxonomy with tools: it lists children, reads descriptions, searches
  node names and retrieves examples, then submits its nodes. It needs a Qwen3 model.

The LLM methods run on vLLM (`pip install ".[llm]"`, a GPU) or on transformers for small
models and the CPU (`backend="transformers"`, `model="qwen-small"`).

## Comparison scope

Only the explicitly selected LLM family loads a generation engine. Retrieval indexes and prompts can contain training text. Keep saved folders private. Test grammar support with a small local model before using a larger checkpoint.
