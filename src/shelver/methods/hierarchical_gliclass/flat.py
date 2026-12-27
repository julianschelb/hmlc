# methods/hierarchical_gliclass/flat.py
"""A flat control with the same encoder, optimiser and per-document training exposure.

Draw the hierarchical items only to determine each document's pass budget. A separate random
stream chooses negative chunks without changing the next epoch's exposure. Every chunk that
contains a positive label appears. Given N negative chunks and R remaining slots, a negative
chunk has inclusion probability min(1, R/N). Repeat shuffled cycles if necessary. With no
negative chunks, repeat the positives. At prediction every chunk is scored exactly once.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

from shelver.corpus import Corpus
from shelver.documents import Document
from shelver.errors import ConfigError
from shelver.explainability import Evidence
from shelver.explainability.effects import estimate
from shelver.inference import Decision
from shelver.methods.hierarchical_gliclass.config import PRESETS, HGLiClassConfig
from shelver.methods.hierarchical_gliclass.decoding import per_doc_norm, top_list
from shelver.methods.hierarchical_gliclass.inspection import local_logits, visible_end
from shelver.methods.hierarchical_gliclass.items import Item, build_items
from shelver.methods.hierarchical_gliclass.model import HierarchicalGLiClass
from shelver.methods.hierarchical_gliclass.tree import ChunkTree
from shelver.methods.hierarchical_gliclass.tuning import tune
from shelver.predictions import Prediction
from shelver.preprocessing import as_corpus
from shelver.registry import method_info
from shelver.taxonomy import Taxonomy


def flat_items(
    gold_sets: Sequence[frozenset[str]],
    tree: ChunkTree,
    config: HGLiClassConfig,
    rng: random.Random,
) -> list[Item]:
    """Cover every positive label within the matched pass budget of each document."""
    groups = tree.partition(list(tree.label))
    index = {n: i for i, g in enumerate(groups) for n in g}
    supported = {n for gold in gold_sets for n in gold}
    budget = Counter(
        row[0]
        for row in build_items(
            gold_sets, tree, config.negatives, rng, mask_parents=config.mask_parents
        )
    )
    stream = random.Random()
    stream.setstate(rng.getstate())
    items = []
    for j, gold in enumerate(gold_sets):
        chosen = sorted({index[n] for n in gold})
        if len(chosen) > budget[j]:
            raise ConfigError(
                f"Document {j + 1} needs more positive chunks than matched passes. Increase chunk_size or negatives."
            )
        candidates = sorted(set(range(len(groups))) - set(chosen)) or chosen.copy()
        if not candidates and budget[j]:
            raise ConfigError("Provide at least one candidate label for flat training.")
        while len(chosen) < budget[j]:
            stream.shuffle(candidates)
            chosen.extend(candidates[: budget[j] - len(chosen)])
        for i in chosen:
            chunk = groups[i]
            targets = [
                None if config.mask_loss and n not in supported else float(n in gold) for n in chunk
            ]
            items.append((j, chunk, sum(tree.label_token_counts[n] for n in chunk), targets))
    return items


# =============================================================================
# Flat GLiClass
# =============================================================================


class FlatGLiClass(HierarchicalGLiClass):
    """Compare native names with rich path descriptions under exhaustive flat scoring.

    Use ``preset="names"`` or ``preset="rich"``. Sibling competition and path products are
    absent. The usual ancestor closure is applied after thresholding.
    """

    info = method_info("flat-gliclass")
    presets = {"names": PRESETS["matched-names"], "rich": PRESETS["paper-full-v1"]}
    default_preset = "names"
    tunable: ClassVar[frozenset[str]] = frozenset({"per_doc_norm", "dev_max"})

    def __init__(self, taxonomy: Taxonomy, config: HGLiClassConfig | None = None, **kwargs: Any):
        kwargs.setdefault("sampler", flat_items)
        super().__init__(taxonomy, config, **kwargs)
        c = self.config
        if (
            c.message is not None
            or c.needs_embeddings
            or c.decoder != "walk"
            or c.bottom_up != (0.0,)
            or c.max_items
            or c.label_children not in {"names", "static"}
            or self._decoder is not None
        ):
            raise ConfigError(
                "Flat GLiClass requires uncapped training and fixed names or rich labels without walk extensions."
            )

    def _all(self, corpus: Corpus) -> list[dict[str, float]]:
        scorer, tree, _ = self._structures()
        scorer.model.eval()
        chunks = tree.partition(list(tree.label))
        tokens = [sum(tree.label_token_counts[n] for n in group) for group in chunks]
        names = [[tree.label[n] for n in group] for group in chunks]
        texts, lengths = scorer.cut_texts(corpus.texts)
        rows = []
        for text, size in zip(texts, lengths):
            values = scorer.score([(text, size, g, t) for g, t in zip(names, tokens)])
            if len(values) != len(chunks) or any(
                len(row) != len(chunk) or not all(0 <= v <= 1 for v in row)
                for row, chunk in zip(values, chunks)
            ):
                raise ConfigError("Invalid flat scores. Return one finite probability per label.")
            rows.append(
                {
                    n: p
                    for chunk, row in zip(chunks, values, strict=True)
                    for n, p in zip(chunk, row, strict=True)
                }
            )
        return rows

    def _tune(self, dev: Corpus) -> Mapping[str, Any]:
        rows = self._all(dev)
        best = tune(
            dev.ids,
            dev.gold(),
            self.taxonomy.parent_map(),
            lambda i, s: rows[i],
            [{}],
            per_doc=self.config.per_doc_norm,
        )
        return {**best.setting, "dev_hf1": best.dev_hf1}

    def _predict_rows(
        self, corpus: Corpus, *, top: int, trace: bool
    ) -> tuple[list[dict[str, float]], list[Decision]]:
        norm = self.settings.get("per_doc_norm", False)
        raw = [top_list(row, top) for row in self._all(corpus)]
        rule = "Independent sigmoid per label, every chunk scored."
        if norm:
            rule += " Divided by the largest document score."
        return (
            [dict(per_doc_norm(row) if norm else row) for row in raw],
            [Decision(tuple(row), rule=rule) for row in raw] if trace or norm else [],
        )

    def decisions(self, docs: Any, *, teacher_forced: bool = False) -> list[dict[str, float]]:
        """Return all independent scores before capping or normalisation."""
        self._check_trained()
        if teacher_forced:
            raise ConfigError("Flat scoring has no teacher-forced walk. Omit teacher_forced.")
        return self._all(as_corpus(docs, taxonomy=self.taxonomy))

    def _evidence(
        self,
        doc: Document,
        node: str,
        prediction: Prediction,
        method: str,
        seed: int,
        perturbations: int,
    ) -> Evidence:
        scorer, tree, _ = self._structures()
        chunk = next(tuple(group) for group in tree.partition(list(tree.label)) if node in group)
        names = tuple(tree.label[n] for n in chunk)
        text = scorer.cut_texts([doc.text])[0][0]
        end = visible_end(scorer, text, names)
        return estimate(
            text[:end],
            method,
            lambda batch: local_logits(scorer, batch, names, chunk.index(node)),
            seed=seed,
            perturbations=perturbations,
            chunk=chunk,
            labels=names,
        )
