# methods/hierarchical_gliclass/items.py
"""The training items: one per (document, node, chunk of the node's children).

The nodes of a document are the root, every gold node with children, and up to ``negatives`` inner
children of these nodes that are not gold, drawn at random. The last kind teaches the model to
reject all children of a wrong branch. The targets mark the children that are gold. A port of
``build_items`` of ``hmc/methods/hgli/hgli.py``; gold nodes are visited in id order, where the
research code iterated a set, so that a seed gives the same items in every process.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence

from shelver.methods.hierarchical_gliclass.config import HGLiClassConfig
from shelver.methods.hierarchical_gliclass.tree import ChunkTree
from shelver.taxonomy import ROOT

Item = tuple[int, list[str], int, list[float | None]]
"""(document index, chunk of children, label tokens of the chunk, targets)."""

# =============================================================================
# Items
# =============================================================================


Sampler = Callable[
    [Sequence[frozenset[str]], ChunkTree, HGLiClassConfig, random.Random], list[Item]
]
"""A deterministic draw before shuffling, using only the supplied random stream."""


def build_items(
    gold_sets: Sequence[frozenset[str]],
    tree: ChunkTree,
    negatives: int,
    rng: random.Random,
    *,
    mask_loss: bool = False,
    mask_parents: bool = False,
    depths: Sequence[int | None] = (),
) -> list[Item]:
    """All items of one epoch, in document order."""
    supported = {n for gold in gold_sets for n in gold}
    items: list[Item] = []
    for di, gold in enumerate(gold_sets):
        expand = [ROOT] + [n for n in sorted(gold) if n in tree.children]
        wrong = [
            c
            for n in expand
            for c in tree.children[n]
            if c not in gold and c in tree.children and (not mask_parents or c in supported)
        ]
        rng.shuffle(wrong)
        for node in expand + wrong[:negatives]:
            depth = depths[di] if depths else None
            if depth is not None and node != ROOT and tree.level[node] >= depth:
                continue
            for chunk, tokens in zip(tree.chunks[node], tree.chunk_tokens[node]):
                items.append(
                    (
                        di,
                        chunk,
                        tokens,
                        [
                            None if mask_loss and c not in supported else float(c in gold)
                            for c in chunk
                        ],
                    )
                )
    return items
