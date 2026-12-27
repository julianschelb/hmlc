# methods/__init__.py
"""The methods, organised by family; every one implements ``Classifier``.

Exports:

- ``Classifier``, ``load``: the shared interface;
- ``LabelPrior``, ``LabelPriorConfig``: the label prior baseline;
- ``HierarchicalGLiClass``, ``HGLiClassConfig``, ``HierarchicalGLiClassEnsemble``: the method of
  the paper;
- ``ZeroShotGLiClass``, ``ZeroShotGLiClassConfig``, ``EmbeddingSimilarity``, ``EmbeddingConfig``:
  zero-shot methods;
- ``FlatBert``, ``ConditionalBert``, ``Hydra`` and their configs: the trained baselines;
- ``LLMTraversal``, ``LLMRetrievalTraversal``, ``LLMAgent`` and their configs: the LLM methods;
- ``NameMatch``, ``Annif`` and their configs: lexical methods;
- ``Hybrid``, ``Fusion`` and their configs: combinations;
- ``HiLL``, ``Radar``, ``UniDEC``, ``MatchXML``, ``ExternalConfig``, ``MatchXMLConfig``: out of
  process, in environments of their own.

A method's family is imported when one of its names is first used, so that importing HMLC does
not import every method and its dependencies.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from hmlc.methods.base import Classifier, load

FAMILIES: dict[str, tuple[str, ...]] = {
    "baselines": ("LabelPrior", "LabelPriorConfig"),
    "combination": ("Fusion", "FusionConfig", "Hybrid", "HybridConfig"),
    "external": ("ExternalConfig", "HiLL", "MatchXML", "MatchXMLConfig", "Radar", "UniDEC"),
    "flat": ("ConditionalBert", "ConditionalConfig", "FlatBert", "FlatConfig"),
    "hierarchical_gliclass": (
        "FlatGLiClass",
        "HGLiClassConfig",
        "HierarchicalGLiClass",
        "HierarchicalGLiClassEnsemble",
    ),
    "levelwise": ("Hydra", "HydraConfig"),
    "lexical": ("Annif", "AnnifConfig", "NameMatch", "NameMatchConfig"),
    "llm": (
        "AgentConfig",
        "LLMAgent",
        "LLMConfig",
        "LLMRetrievalTraversal",
        "LLMTraversal",
        "RAGConfig",
    ),
    "zeroshot": (
        "EmbeddingConfig",
        "EmbeddingSimilarity",
        "ZeroShotGLiClass",
        "ZeroShotGLiClassConfig",
    ),
}
"""The exported names of every family subpackage."""

EXPORTS = {name: family for family, names in FAMILIES.items() for name in names}


def __getattr__(name: str) -> Any:
    family = EXPORTS.get(name)
    if family is None:
        if name in FAMILIES:  # a family subpackage, such as hmlc.methods.external
            return importlib.import_module(f"{__name__}.{name}")
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f"{__name__}.{family}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)


if TYPE_CHECKING:
    from hmlc.methods.baselines import LabelPrior, LabelPriorConfig
    from hmlc.methods.combination import Fusion, FusionConfig, Hybrid, HybridConfig
    from hmlc.methods.external import (
        ExternalConfig,
        HiLL,
        MatchXML,
        MatchXMLConfig,
        Radar,
        UniDEC,
    )
    from hmlc.methods.flat import ConditionalBert, ConditionalConfig, FlatBert, FlatConfig
    from hmlc.methods.hierarchical_gliclass import (
        FlatGLiClass,
        HGLiClassConfig,
        HierarchicalGLiClass,
        HierarchicalGLiClassEnsemble,
    )
    from hmlc.methods.levelwise import Hydra, HydraConfig
    from hmlc.methods.lexical import Annif, AnnifConfig, NameMatch, NameMatchConfig
    from hmlc.methods.llm import (
        AgentConfig,
        LLMAgent,
        LLMConfig,
        LLMRetrievalTraversal,
        LLMTraversal,
        RAGConfig,
    )
    from hmlc.methods.zeroshot import (
        EmbeddingConfig,
        EmbeddingSimilarity,
        ZeroShotGLiClass,
        ZeroShotGLiClassConfig,
    )

__all__ = [
    "Classifier",
    "load",
    "AgentConfig",
    "Annif",
    "AnnifConfig",
    "ConditionalBert",
    "ConditionalConfig",
    "EmbeddingConfig",
    "EmbeddingSimilarity",
    "ExternalConfig",
    "FlatBert",
    "FlatConfig",
    "Fusion",
    "FusionConfig",
    "FlatGLiClass",
    "HGLiClassConfig",
    "HiLL",
    "HierarchicalGLiClass",
    "HierarchicalGLiClassEnsemble",
    "Hybrid",
    "HybridConfig",
    "Hydra",
    "HydraConfig",
    "LLMAgent",
    "LLMConfig",
    "LLMRetrievalTraversal",
    "LLMTraversal",
    "LabelPrior",
    "LabelPriorConfig",
    "MatchXML",
    "MatchXMLConfig",
    "NameMatch",
    "NameMatchConfig",
    "RAGConfig",
    "Radar",
    "UniDEC",
    "ZeroShotGLiClass",
    "ZeroShotGLiClassConfig",
]

assert set(__all__) == {"Classifier", "load", *EXPORTS}, "__all__ and FAMILIES disagree"
