# methods/hierarchical_gliclass/ensemble.py
"""Several hierarchical GLiClass models whose path scores are averaged (pilot variant K2).

Every member walks with its own weights and label texts; the ensemble averages their path scores
under each setting, then tunes the walk settings and the threshold on the averages, as one
hierarchical GLiClass tunes on its own scores.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from hmlc.corpus import Corpus
from hmlc.errors import ConfigError
from hmlc.methods.hierarchical_gliclass.config import HGLiClassConfig
from hmlc.methods.hierarchical_gliclass.label_texts import LabelTexts
from hmlc.methods.hierarchical_gliclass.model import HierarchicalGLiClass, Views
from hmlc.methods.hierarchical_gliclass.tree import ChunkTree
from hmlc.methods.hierarchical_gliclass.tuning import setting_grid
from hmlc.methods.hierarchical_gliclass.walk import Decisions
from hmlc.methods.members import fit_members, load_members, save_members
from hmlc.registry import method_info
from hmlc.taxonomy import Taxonomy

# =============================================================================
# HierarchicalGLiClassEnsemble
# =============================================================================


class HierarchicalGLiClassEnsemble(HierarchicalGLiClass):
    """Several hierarchical GLiClass models whose path scores are averaged (pilot variant K2).

    The members keep their own weights and label texts; the ensemble tunes the walk settings and
    the threshold on the averaged scores. Build one with ``HierarchicalGLiClass.ensemble`` or
    ``HierarchicalGLiClassEnsemble(taxonomy, members=[...])``.

    Args:
        taxonomy: The taxonomy.
        config: The settings of the walk and its tuning; the members keep their own.
        members: The models to average.
        **kwargs: Runtime choices and settings, as for every ``Classifier``.
    """

    info = method_info("hierarchical-gliclass-ensemble")
    accepts_partial_labels = False

    def __init__(
        self,
        taxonomy: Taxonomy,
        config: HGLiClassConfig | None = None,
        *,
        members: Sequence[HierarchicalGLiClass] = (),
        **kwargs: Any,
    ):
        super().__init__(taxonomy, config, **kwargs)
        self.members = list(members)
        self._validate_members()

    def _validate_members(self) -> None:
        for member in self.members:
            if (
                member.info.name != "hierarchical-gliclass"
                or member.taxonomy.fingerprint != self.taxonomy.fingerprint
            ):
                raise ConfigError(
                    "Use hierarchical GLiClass members with the same ordered taxonomy."
                )

    def _first_member(self) -> HierarchicalGLiClass:
        if not self.members:
            raise ConfigError("the ensemble has no members. Pass members=[...] with fitted models.")
        return self.members[0]

    @property
    def scorer(self) -> Any:
        """The decision model of the first member (for the research helpers)."""
        return self._first_member().scorer

    @property
    def encoder(self) -> Any:
        """The dense encoder of the first member."""
        return self._first_member().encoder

    def _structures(self) -> tuple[Any, ChunkTree, LabelTexts]:
        return self._first_member()._structures()

    def _document_labels(self, keys: Sequence[str], texts: Sequence[str]) -> LabelTexts:
        return self._first_member()._document_labels(keys, texts)

    def _views(
        self,
        keys: Sequence[str],
        texts: Sequence[str],
        setting: Mapping[str, Any] | None = None,
        *,
        capture: list[LabelTexts] | None = None,
    ) -> Views:
        self._validate_members()
        walks: list[list[Decisions]] = []
        passes_per_doc = 0.0
        for member in self.members:
            member_walks, _, member_passes = member._views(keys, texts)
            walks.extend(member_walks)
            passes_per_doc += member_passes
        return walks, None, passes_per_doc

    def _setting_grid(self) -> Iterator[dict[str, Any]]:
        c = self.config
        return setting_grid(
            c.expand_thresholds, c.max_children, c.bottom_up, bottom_up_innermost=True
        )

    def _walks_directly(self, setting: Mapping[str, Any]) -> bool:
        return False

    def _train(self, train_set: Corpus, dev: Corpus | None, callbacks: Sequence[Any]) -> None:
        fit_members(self.members, train_set, dev, callbacks=callbacks)

    def _state(self) -> dict[str, Any]:
        return {}

    def _set_state(self, state: Mapping[str, Any]) -> None:
        pass

    def _save_state(self, folder: Path) -> None:
        save_members(self.members, folder)

    def _load_state(self, folder: Path) -> None:
        self.members = load_members(folder, self.runtime)
        self._validate_members()
        for member in self.members:
            member.taxonomy = self.taxonomy
