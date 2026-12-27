# methods/hierarchical_gliclass/inspection.py
"""Read the decisions of a completed walk and score evidence in one fixed sibling group.

A bottom-up decoder can see children in the loose walk that the final replay did not expand.
Keep their original scores and omit their decoded products. A missing edge is never filled with
a zero. Evidence requested on that edge explicitly forces one counterfactual decision.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from shelver.documents import Document
from shelver.errors import ConfigError
from shelver.explainability import Evidence
from shelver.explainability.effects import estimate
from shelver.inference import Decision, Edge
from shelver.methods.hierarchical_gliclass.decoding import raise_siblings
from shelver.methods.hierarchical_gliclass.label_texts import LabelTexts
from shelver.methods.hierarchical_gliclass.tree import ChunkTree
from shelver.methods.hierarchical_gliclass.walk import Decisions, lift, replay


def visible_end(scorer: Any, text: str, labels: Sequence[str]) -> int:
    """Find the last exposed source character for the exact label order and tokenizer."""
    if hasattr(scorer, "visible_end"):
        return int(scorer.visible_end(text, labels))
    return len(text)


def record(
    scorer: Any,
    tree: ChunkTree,
    doc: Document,
    labels: LabelTexts,
    walks: list[Decisions],
    setting: Mapping[str, Any],
    items: list[tuple[str, float]],
) -> Decision:
    """Annotate already scored edges with the decoder's actual cutoffs."""
    text = scorer.cut_texts([doc.text])[0][0]
    t, k, lam = setting["expand_threshold"], setting["max_children"], setting["bottom_up"]
    edges = []
    for index, local in enumerate(walks):
        adjusted = raise_siblings(tree, local, setting["rho"]) if "rho" in setting else local
        raised = lift(tree, adjusted, lam)
        products = replay(tree, raised, t, k)
        for parent in dict.fromkeys(tree.parent[n] for n in local):
            children = [c for c in tree.children[parent] if c in local]
            ranked = sorted(children, key=lambda c: (-products.get(c, raised[c]), c))
            ranks = {c: r for r, c in enumerate(ranked, 1)}
            for group in tree.chunks[parent]:
                if not any(n in local for n in group):
                    continue
                names = tuple(
                    labels.text(doc.id, n, walk=index if len(walks) > 1 else None) for n in group
                )
                end = visible_end(scorer, text, names)
                for n in group:
                    if n not in local:
                        continue
                    if n not in products:
                        action = "outside replay"
                    elif n not in tree.children:
                        action = "leaf"
                    elif products[n] < t:
                        action = f"below expansion threshold {t:g}"
                    elif ranks[n] > k:
                        action = f"outside top {k}"
                    elif not any(c in local for c in tree.children[n]):
                        action = "children unavailable in recorded walk"
                    else:
                        action = "expanded"
                    edges.append(
                        Edge(
                            n,
                            parent,
                            tuple(group),
                            names,
                            local[n],
                            ranks[n],
                            raised[n],
                            products.get(n),
                            action,
                            end,
                            index,
                        )
                    )
    rule = f"Path products, expansion at {t:g}, at most {k} children."
    if lam:
        rule += f" Bottom-up weight {lam:g}."
    if "alpha" in setting:
        rule += f" Expected hF1 decoding with exponent {setting['alpha']:g}."
    if "rho" in setting:
        rule += f" Relative sibling cutoff {setting['rho']:g}."
    if "beta" in setting:
        rule += f" Direct scores with weight {setting['beta']:g}."
    if len(walks) > 1:
        rule += f" Average of {len(walks)} walks."
    if setting["per_doc_norm"]:
        rule += " Divided by the largest document score."
    return Decision(tuple(items), tuple(edges), rule)


def local_logits(scorer: Any, texts: list[str], names: tuple[str, ...], column: int) -> list[float]:
    """Score one fixed column in bounded batches, using logits directly when available."""
    values: list[float] = []
    scorer.model.eval()
    size = min(32, getattr(scorer, "batch_size", 32))
    for start in range(0, len(texts), size):
        batch = texts[start : start + size]
        if hasattr(scorer, "logits"):
            import torch

            with torch.inference_mode():
                values.extend(scorer.logits(batch, [names] * len(batch))[:, column].tolist())
        else:
            cut, lengths = scorer.cut_texts(batch)
            cost = sum(scorer.label_tokens(x) for x in names)
            rows = scorer.score([(t, n, names, cost) for t, n in zip(cut, lengths)])
            for row in rows:
                p = row[column]
                if not 0 < p < 1:
                    raise ConfigError(
                        "A saturated probability has no finite logit. Supply a scorer with logits()."
                    )
                values.append(math.log(p) - math.log1p(-p))
    if len(values) != len(texts) or not all(map(math.isfinite, values)):
        raise ConfigError("Invalid local logits. Check the scorer and the target column.")
    return values


def evidence(
    scorer: Any,
    tree: ChunkTree,
    doc: Document,
    labels: LabelTexts,
    node: str,
    edges: list[Edge],
    method: str,
    seed: int,
    perturbations: int,
) -> Evidence:
    """Fix the target, siblings, template and visible prefix before any perturbations."""
    text = scorer.cut_texts([doc.text])[0][0]
    if edges:
        edge = edges[0]
        chunk, names, end = edge.chunk, edge.labels, edge.visible_end
    else:
        chunk = next(tuple(g) for g in tree.chunks[tree.parent[node]] if node in g)
        names = tuple(labels.text(doc.id, n) for n in chunk)
        end = visible_end(scorer, text, names)
    return estimate(
        text[:end],
        method,
        lambda batch: local_logits(scorer, batch, names, chunk.index(node)),
        seed=seed,
        perturbations=perturbations,
        counterfactual=not edges,
        chunk=chunk,
        labels=names,
    )
