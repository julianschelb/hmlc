# __init__.py
"""HMLC: assign documents to the nodes of a taxonomy.

HMLC bundles the methods of the paper *Multilabel Hierarchical Classification for Taxonomy
Population* behind one API. Every method is loaded, fine-tuned, used, explained, evaluated and
saved in the same way.

```python
import hmlc

data = hmlc.load_example()
model = hmlc.load_model("label-prior", data.taxonomy)
model.finetune(data.train, dev=data.dev)
predictions = model.predict(["Black holes bend the light of the stars behind them."])
print(predictions[0].top(3))
print(hmlc.evaluate(model, data.test))
model.save("my-model/")
model = hmlc.load_model("my-model/")
```

Exports:

- Data: ``Taxonomy``, ``Node``, ``ROOT``, ``load_taxonomy``, ``Document``, ``LabelledDocument``,
  ``Corpus``, ``Dataset``, ``load_dataset``, ``load_example``;
- Predictions: ``Prediction``, ``Predictions``, ``Candidate``, ``Explanation``;
- Methods: ``Classifier``, ``FlatGLiClass``, ``HierarchicalGLiClass``, ``HierarchicalGLiClassEnsemble``,
  ``ZeroShotGLiClass``, ``EmbeddingSimilarity``, ``FlatBert``, ``ConditionalBert``, ``Hydra``,
  ``LLMTraversal``, ``LLMRetrievalTraversal``, ``LLMAgent``, ``NameMatch``, ``Annif``,
  ``Hybrid``, ``Fusion``, ``HiLL``, ``Radar``, ``UniDEC``, ``MatchXML``, ``LabelPrior``, each with
  its config, and ``Config``, ``Runtime``. A method is imported on first use;
- Registry: ``load_model``, ``list_methods``, ``get_method``, ``MethodInfo``, ``recommended``,
  ``RECOMMENDED``, and the earlier names ``create`` and ``load``;
- Evaluation: ``evaluate``, ``tune_threshold``, ``compare``, ``Report``, ``Comparison``,
  ``ComparisonTable``;
- Errors: ``HMLCError`` and its subclasses, ``HMLCWarning``.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from hmlc._version import __version__
from hmlc.catalogue import MethodInfo
from hmlc.config import Config, Runtime
from hmlc.corpus import Corpus
from hmlc.datasets import Dataset, load_dataset, load_example
from hmlc.documents import Document, LabelledDocument
from hmlc.errors import (
    ConfigError,
    CorpusError,
    EmptyCorpusError,
    ExternalMethodError,
    HMLCError,
    HMLCWarning,
    LabelError,
    MethodNotAvailableError,
    MissingExtraError,
    ModelFolderError,
    NotFittedError,
    TaxonomyError,
    UnknownDocumentError,
    UnknownNodeError,
)
from hmlc.evaluation import (
    Comparison,
    ComparisonTable,
    Report,
    compare,
    evaluate,
    tune_threshold,
)
from hmlc.explainability import Explanation
from hmlc.methods import EXPORTS as _METHOD_EXPORTS
from hmlc.methods import Classifier, load
from hmlc.predictions import Candidate, Prediction, Predictions
from hmlc.recommended import RECOMMENDED
from hmlc.registry import create, get_method, load_model, recommended
from hmlc.registry import methods as list_methods
from hmlc.taxonomy import ROOT, Node, Taxonomy, load_taxonomy

logging.getLogger("hmlc").addHandler(logging.NullHandler())


def __getattr__(name: str) -> Any:
    if name in _METHOD_EXPORTS:
        import hmlc.methods

        value = getattr(hmlc.methods, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'hmlc' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)


if TYPE_CHECKING:
    from hmlc.methods import (
        AgentConfig,
        Annif,
        AnnifConfig,
        ConditionalBert,
        ConditionalConfig,
        EmbeddingConfig,
        EmbeddingSimilarity,
        ExternalConfig,
        FlatBert,
        FlatConfig,
        FlatGLiClass,
        Fusion,
        FusionConfig,
        HGLiClassConfig,
        HierarchicalGLiClass,
        HierarchicalGLiClassEnsemble,
        HiLL,
        Hybrid,
        HybridConfig,
        Hydra,
        HydraConfig,
        LabelPrior,
        LabelPriorConfig,
        LLMAgent,
        LLMConfig,
        LLMRetrievalTraversal,
        LLMTraversal,
        MatchXML,
        MatchXMLConfig,
        NameMatch,
        NameMatchConfig,
        Radar,
        RAGConfig,
        UniDEC,
        ZeroShotGLiClass,
        ZeroShotGLiClassConfig,
    )

__all__ = [
    "RECOMMENDED",
    "ROOT",
    "Candidate",
    "Classifier",
    "Comparison",
    "ComparisonTable",
    "Config",
    "ConfigError",
    "Corpus",
    "CorpusError",
    "Dataset",
    "Document",
    "EmptyCorpusError",
    "Explanation",
    "ExternalMethodError",
    "LabelError",
    "LabelledDocument",
    "MethodInfo",
    "MethodNotAvailableError",
    "MissingExtraError",
    "ModelFolderError",
    "Node",
    "NotFittedError",
    "Prediction",
    "Predictions",
    "Report",
    "Runtime",
    "HMLCError",
    "HMLCWarning",
    "Taxonomy",
    "TaxonomyError",
    "UnknownDocumentError",
    "UnknownNodeError",
    "__version__",
    "compare",
    "create",
    "evaluate",
    "get_method",
    "list_methods",
    "load",
    "load_dataset",
    "load_example",
    "load_model",
    "load_taxonomy",
    "recommended",
    "tune_threshold",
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
