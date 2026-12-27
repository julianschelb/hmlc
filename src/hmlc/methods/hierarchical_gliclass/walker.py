# methods/hierarchical_gliclass/walker.py
"""What the GLiClass methods share: the backbone, the walk and the structures it needs.

``GLiClassWalker`` loads the decision model on first use and keeps the chunk tree and the label texts
of the taxonomy, rebuilt when the taxonomy grows. The hierarchical GLiClass adds training, the
children in the label texts and the extra views; zero-shot GLiClass walks with the paths as label
texts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from hmlc.config import Config
from hmlc.documents import Document
from hmlc.errors import ConfigError
from hmlc.explainability import Evidence
from hmlc.inference import Decision
from hmlc.methods.base import Classifier
from hmlc.methods.hierarchical_gliclass.label_texts import LabelTexts
from hmlc.methods.hierarchical_gliclass.tree import ChunkTree
from hmlc.methods.hierarchical_gliclass.walk import Decisions, Scorer, decide
from hmlc.predictions import Prediction
from hmlc.taxonomy import Taxonomy

SCORER_BATCH = 32
"""Passes per forward batch of GLiClass, as in the research code; ``inference_batch_size`` changes it."""

# =============================================================================
# WalkConfig
# =============================================================================


@dataclass(frozen=True, kw_only=True)
class WalkConfig(Config):
    """Settings every GLiClass method has: the backbone, the walk and its tuning grid."""

    # ---------- Backbone ----------

    model: str = "large"
    """GLiClass v3.0 size (``"large"``, ``"base"``, ``"edge"``) or a Hub id of a uni-encoder."""
    language: str = "en"
    """``"en"``, or ``"multi"`` for the multilingual GLiClass family (German and others)."""
    revision: str | None = None
    """The model revision; ``None`` pins the revision of the paper's runs for the three sizes."""
    max_length: int = 1024
    """Tokens per pass, label texts and document together."""
    min_text_tokens: int = 256
    """Document tokens every pass keeps; sets how many label tokens fit into one pass."""
    chunk_size: int = 32
    """The most children scored in one pass; a node with more children takes several passes."""

    # ---------- Walk and tuning ----------

    expand_thresholds: tuple[float, ...] = (0.05, 0.1, 0.2, 0.3)
    """The grid of path scores at which a node is expanded."""
    max_children: tuple[int, ...] = (3, 5)
    """The grid of the most children expanded per node."""
    per_doc_norm: tuple[bool, ...] = (False, True)
    """Whether the scores of a document are divided by its best score; both are tried."""
    dev_max: int | None = 1000
    """The most development documents used for tuning; ``None`` uses all."""

    def validate(self) -> None:
        """Check the tuning grids and the chunk size."""
        super().validate()
        name = type(self).__name__
        if not (self.expand_thresholds and self.max_children and self.per_doc_norm):
            raise ConfigError(f"{name}: every tuning grid needs a value.")
        if any(not 0 <= t <= 1 for t in self.expand_thresholds) or min(self.max_children) < 1:
            raise ConfigError(
                f"{name}: expand_thresholds must lie in [0, 1] and max_children must be at "
                f"least 1, not {self.expand_thresholds} and {self.max_children}."
            )
        if self.chunk_size < 1:
            raise ConfigError(f"{name}: chunk_size must be at least 1, not {self.chunk_size}.")


# =============================================================================
# GLiClassWalker
# =============================================================================


class GLiClassWalker(Classifier):
    """Base class of the methods that walk down the taxonomy with GLiClass decisions.

    Args:
        taxonomy: The taxonomy.
        config: The method's config.
        scorer: A decision model to use instead of loading GLiClass (for tests and research).
        **kwargs: A ``preset``, runtime choices and settings, as for every ``Classifier``.
    """

    config_class: ClassVar[type[Config]] = WalkConfig
    config: WalkConfig

    def __init__(
        self,
        taxonomy: Taxonomy,
        config: WalkConfig | None = None,
        *,
        scorer: Scorer | None = None,
        **kwargs: Any,
    ):
        super().__init__(taxonomy, config, **kwargs)
        self._scorer = scorer
        self._requires_scorer = scorer is not None
        self._weights: Path | None = None
        self._structures_cache: tuple[tuple[Any, ...], ChunkTree, LabelTexts] | None = None

    @property
    def scorer(self) -> Any:
        """The decision model, loaded on first use."""
        if self._scorer is None:
            if self._requires_scorer:
                raise ConfigError(
                    "This model needs its custom scorer. Pass it when loading: hmlc.load_model(folder, scorer=...)."
                )
            from hmlc.backbones.gliclass import GLiClassScorer, resolve_gliclass

            c = self.config
            if self._weights is not None:
                repo, revision = str(self._weights), None
            else:
                repo, revision = resolve_gliclass(c.model, c.language, c.revision)
            backbone = GLiClassScorer(
                repo,
                revision,
                device=self.runtime.resolved_device(),
                precision=self.runtime.precision_for("bf16"),
                batch_size=self.runtime.batch_size_for(SCORER_BATCH),
                max_length=c.max_length,
                min_text_tokens=c.min_text_tokens,
            )
            arm = getattr(c, "message", None)
            if arm:
                import torch

                from hmlc.experimental.messages import MessageScorer

                with torch.random.fork_rng(devices=[]):
                    torch.set_rng_state(torch.Generator().manual_seed(c.seed).get_state())
                    self._scorer = MessageScorer(backbone, arm, self._weights)
            else:
                self._scorer = backbone
        return self._scorer

    def _state(self) -> dict[str, Any]:
        return {"custom_scorer": self._requires_scorer}

    def _set_state(self, state: Mapping[str, Any]) -> None:
        self._requires_scorer = self._requires_scorer or bool(state.get("custom_scorer"))

    # ---------- Structures ----------

    def _label_texts(self) -> LabelTexts:
        """The label texts of the taxonomy; the paths alone, unless a subclass adds more."""
        return LabelTexts(self.taxonomy, "none")

    def _structures_key(self) -> tuple[Any, ...]:
        """What the structures depend on: the taxonomy's growth, and what subclasses add."""
        return (
            id(self.taxonomy),
            self.taxonomy.version,
            len(self.taxonomy),
            self.config,
            id(self.scorer),
        )

    def _structures(self) -> tuple[Any, ChunkTree, LabelTexts]:
        """The scorer, the chunk tree and the label texts, rebuilt when their key changes."""
        key = self._structures_key()
        if self._structures_cache is None or self._structures_cache[0] != key:
            labels = self._label_texts()
            scorer = self.scorer
            tree = ChunkTree(
                self.taxonomy,
                labels,
                scorer.label_tokens,
                scorer.label_budget,
                self.config.chunk_size,
            )
            self._structures_cache = (key, tree, labels)
        _, tree, labels = self._structures_cache
        return self.scorer, tree, labels

    def _walk(
        self,
        labels: LabelTexts,
        keys: Sequence[str],
        texts: Sequence[str],
        t: float,
        k: int,
        walk_index: int | None = None,
    ) -> tuple[list[Decisions], float]:
        """The decisions of one walk for every document, and the mean passes per document."""
        scorer, tree, _ = self._structures()
        scorer.model.eval()
        return decide(scorer, tree, labels, keys, texts, t, k, walk_index=walk_index)

    def _untuned_walk(self) -> tuple[float, int]:
        """The expand threshold and the child limit of a walk before tuning.

        The threshold is 0.1 if the grid offers it and the smallest value of the grid otherwise;
        the child limit is the largest of its grid.
        """
        grid = sorted(self.config.expand_thresholds)
        return (0.1 if 0.1 in grid else grid[0]), max(self.config.max_children)

    # ---------- Explanations ----------

    def _decision(
        self,
        doc: Document,
        labels: LabelTexts,
        walks: list[Decisions],
        setting: Mapping[str, Any],
        items: list[tuple[str, float]],
    ) -> Decision:
        from hmlc.methods.hierarchical_gliclass.inspection import record

        scorer, tree, _ = self._structures()
        return record(scorer, tree, doc, labels, walks, setting, items)

    def _evidence(
        self,
        doc: Document,
        node: str,
        prediction: Prediction,
        method: str,
        seed: int,
        perturbations: int,
    ) -> Evidence:
        from hmlc.methods.hierarchical_gliclass.inspection import evidence

        scorer, tree, labels = self._structures()
        if getattr(self.config, "message", None):
            raise ConfigError(
                "Message adapters require a visited contextual parent. Choose method='decision'."
            )
        if prediction.trace is None or not prediction.trace.decision.edges:
            raise ConfigError("This decoder has no local decision trace. Choose method='decision'.")
        if getattr(self.config, "walks", 1) > 1:
            raise ConfigError("For local evidence choose a single walk.")
        edges = [e for e in prediction.trace.decision.edges if e.node == node]
        if not edges and labels.mode == "relevance":
            labels = self._document_labels([doc.id], [doc.text])
        return evidence(scorer, tree, doc, labels, node, edges, method, seed, perturbations)

    def _document_labels(self, keys: Sequence[str], texts: Sequence[str]) -> LabelTexts:
        """Use fixed path descriptions unless the method supplies document-specific views."""
        return self._structures()[2]
