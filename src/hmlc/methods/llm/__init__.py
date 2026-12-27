# methods/llm/__init__.py
"""LLM methods: an open language model walks the taxonomy, with or without training examples.

Exports:

- ``LLMTraversal``, ``LLMConfig``: the zero-shot walk (Qwen3-30B-A3B or Mistral-Small-3.2);
- ``LLMRetrievalTraversal``, ``RAGConfig``: the walk with retrieved training documents and node
  descriptions in every prompt;
- ``LLMAgent``, ``AgentConfig``: an agent that explores the taxonomy with tools;
- ``VLLMBackend``, ``TransformersBackend``, ``LLMBackend``: the engines and what they provide.

The vLLM engine needs ``pip install "hmlc[llm]"``.
"""

from hmlc.methods.llm.agent import AgentConfig, LLMAgent
from hmlc.methods.llm.backends import LLMBackend, VLLMBackend
from hmlc.methods.llm.rag import LLMRetrievalTraversal, RAGConfig
from hmlc.methods.llm.transformers_backend import TransformersBackend
from hmlc.methods.llm.traversal import LLMConfig, LLMTraversal

__all__ = [
    "AgentConfig",
    "LLMAgent",
    "LLMBackend",
    "LLMConfig",
    "LLMRetrievalTraversal",
    "LLMTraversal",
    "RAGConfig",
    "TransformersBackend",
    "VLLMBackend",
]
