# experimental/messages.py
"""Two matched residuals for hierarchical GLiClass with static label descriptions.

A parent state comes from its own original sibling competition. During training both arms
pay for that detached additional pass. At inference one block of a walk owns its own cache,
keyed by document and node ID. No state survives to the next walk. The local arm replaces
the source by the detached document representation from the current pass. Both adapters
leave level one unchanged, and the zero initial projection preserves the original logits.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from shelver.backbones.gliclass import Pass
from shelver.errors import ConfigError
from shelver.methods.hierarchical_gliclass.tree import ChunkTree
from shelver.taxonomy import ROOT

Cache = dict[tuple[str, str], Any]


def _layers(width: int) -> Any:
    from torch import nn

    layers: Any = nn.ModuleDict(
        {
            "context": nn.Linear(width, 64),
            "query": nn.Linear(width, 64),
            "depth": nn.Embedding(32, 64),
            "gate": nn.Linear(128, 64),
            "output": nn.Linear(64, 1, bias=False),
        }
    )
    nn.init.zeros_(layers["output"].weight)
    return layers


def residual(layers: Any, labels: Any, context: Any, levels: Any) -> Any:
    """Gate one depth-aware message per label. Only the query has a gradient to the encoder."""
    import torch

    query = layers["query"](labels)
    message = layers["context"](context.detach()) + layers["depth"](levels)
    source = message.unsqueeze(1).expand_as(query)
    gate = layers["gate"](torch.cat((query, source), dim=-1)).sigmoid()
    delta = layers["output"](gate * (query + source).tanh()).squeeze(-1)
    return delta * (levels > 1).unsqueeze(1)


class MessageScorer:
    """A trainable decision scorer requiring explicit node IDs, including on prediction."""

    def __init__(self, backbone: Any, arm: str, folder: Path | None = None):
        import torch

        if arm not in {"parent", "local"}:
            raise ConfigError("Choose the parent or local adapter.")
        self.base = backbone
        self.arm = arm
        self.device = backbone.device
        self.precision = backbone.precision
        self.label_budget = backbone.label_budget
        self.max_length = backbone.max_length
        self.cut_texts = backbone.cut_texts
        self.visible_end = backbone.visible_end
        self.label_tokens = backbone.label_tokens
        self.adapter = _layers(backbone.model.model.config.hidden_size).to(self.device)
        self.model = torch.nn.ModuleList([backbone.model, self.adapter])
        if folder:
            self.adapter.load_state_dict(
                torch.load(folder / "message.pt", map_location=self.device, weights_only=True)
            )
        self.passes = 0

    def _encode(self, tree: ChunkTree, texts: list[str], groups: list[list[str]]) -> Any:
        names = [[tree.label[n] for n in group] for group in groups]
        inputs = self.base.pipe.prepare_inputs(texts, names, same_labels=False)
        self.passes += len(groups)
        return self.base.model(
            **inputs,
            max_num_classes=max(map(len, groups)),
            output_class_embeddings=True,
            output_text_embeddings=True,
        )

    def chunk_logits(
        self,
        tree: ChunkTree,
        keys: list[str],
        texts: list[str],
        groups: list[list[str]],
        cache: Cache | None = None,
    ) -> Any:
        """Use an additional detached competition for training or reuse the visited parent."""
        import torch

        levels = [tree.level[group[0]] for group in groups]
        if max(levels) >= 32:
            raise ConfigError("Message adapters support at most 31 levels.")
        parents = [tree.parent[group[0]] for group in groups]
        active = [i for i, node in enumerate(parents) if node != ROOT]
        with self.base.autocast():
            output = self._encode(tree, texts, groups)
            width = max(map(len, groups))
            queries = output.class_embeddings[:, :width].float()
            local = output.text_embeddings.detach().float()
            if local.ndim == 3:
                local = local.mean(dim=1)
            context = torch.zeros_like(local)
            if cache is None and active:
                previous = [
                    next(g for g in tree.chunks[tree.parent[parents[i]]] if parents[i] in g)
                    for i in active
                ]
                with torch.no_grad():
                    earlier = self._encode(tree, [texts[i] for i in active], previous)
                    for j, i in enumerate(active):
                        context[i] = earlier.class_embeddings[j, previous[j].index(parents[i])]
            if cache is not None:
                for i in active:
                    context[i] = cache[keys[i], parents[i]]
                for i, group in enumerate(groups):
                    for j, node in enumerate(group):
                        if node in tree.children:
                            cache[keys[i], node] = queries[i, j].detach().clone()
            depth = torch.tensor(levels, device=self.device)
            delta = residual(
                self.adapter, queries, local if self.arm == "local" else context, depth
            )
            return output.logits[:, :width].float() + delta.float()

    def score_chunks(
        self,
        tree: ChunkTree,
        keys: Sequence[str],
        batch: Sequence[Pass],
        owners: list[tuple[int, list[str]]],
        cache: Cache,
    ) -> list[list[float]]:
        """Evaluate a frontier in bounded batches without changing the order of its chunks."""
        import torch

        rows: list[list[float]] = []
        size = self.base.batch_size
        with torch.inference_mode():
            for a in range(0, len(batch), size):
                block = owners[a : a + size]
                groups = [g for _, g in block]
                logits = self.chunk_logits(
                    tree,
                    [keys[j] for j, _ in block],
                    [p[0] for p in batch[a : a + size]],
                    groups,
                    cache,
                )
                rows.extend(row[: len(g)] for row, g in zip(logits.sigmoid().tolist(), groups))
        return rows

    def score(self, passes: Sequence[Pass]) -> list[list[float]]:
        """Refuse context-free passes, including unsupported perturbations."""
        raise ConfigError("Message adapters need an ordered walk. Use decision explanations only.")

    def save(self, folder: Path) -> None:
        """Save the residual parameters next to the encoder."""
        import torch

        self.base.save(folder)
        torch.save(self.adapter.state_dict(), folder / "message.pt")
