# methods/hierarchical_gliclass/training.py
"""The training loop: AdamW over all parameters, warmup and linear decay, accumulation, clipping.

A port of ``train_model`` of ``hmc/methods/hgli/pilot.py`` with the item cap of
``hmc/methods/hgli/hgli.py``:

- 3 epochs up to 2,000 training documents. Above this the original cap was 400,000 items.
  The full recipe includes all items and sizes the schedule from the actual shuffled draws.
- the items of an epoch are built and shuffled with the method's random generator, which also
  draws the random children of a batch, in the order of the research code;
- the scorer's autocast precision (bf16 on a GPU); a batch that runs out of memory stops the fit explicitly.
  Resume only at an update that completed before the failure.
- the last epoch's model is kept.

The loss is a callable ``(logits, targets, mask) -> loss`` (``losses.py``).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from shelver.errors import ConfigError
from shelver.methods.hierarchical_gliclass.config import HGLiClassConfig
from shelver.methods.hierarchical_gliclass.items import Item, Sampler, build_items
from shelver.methods.hierarchical_gliclass.label_texts import LabelTexts
from shelver.methods.hierarchical_gliclass.losses import Loss, bce, bce_with_rank
from shelver.methods.hierarchical_gliclass.tree import ChunkTree
from shelver.training import Restart, batches
from shelver.utils.logging import progress

logger = logging.getLogger("shelver")

# =============================================================================
# Training
# =============================================================================


SMALL_DATA_EPOCHS = 3
"""Epochs up to ``small_data`` training documents when ``epochs`` is not set."""
LARGE_DATA_EPOCHS = 1
"""Epochs above ``small_data`` training documents when ``epochs`` is not set."""


def default_loss(config: HGLiClassConfig) -> Loss:
    """Binary cross-entropy, plus the rank loss when ``rank_weight`` is set."""
    return bce_with_rank(config.rank_weight) if config.rank_weight else bce


def _sample(
    config: HGLiClassConfig,
    gold: Sequence[frozenset[str]],
    tree: ChunkTree,
    rng: random.Random,
    depths: Sequence[int | None],
    sampler: Sampler | None,
) -> tuple[list[Item], dict[str, int]]:
    if sampler:
        items = sampler(gold, tree, config, rng)
    else:
        items = build_items(
            gold,
            tree,
            config.negatives,
            rng,
            mask_loss=config.mask_loss,
            mask_parents=config.mask_parents,
            depths=depths,
        )
    sampled = len(items)
    rng.shuffle(items)
    limit = config.max_items if len(gold) > config.small_data else 0
    if limit and limit < len(items):
        # Keep the first shuffled occurrence of each document. Fill spare slots in draw order.
        first: dict[int, int] = {}
        for index, row in enumerate(items):
            first.setdefault(row[0], index)
        required = set(first.values())
        spare = limit - len(required)
        if spare < 0:
            raise ConfigError(
                "Item cap left documents out. Increase max_items or use zero for all items."
            )
        kept = []
        for index, row in enumerate(items):
            if index in required:
                kept.append(row)
            elif spare:
                kept.append(row)
                spare -= 1
        items = kept
    documents = {row[0] for row in items}
    if not items or documents != set(range(len(gold))):
        raise ConfigError(
            "Sampler or item cap left documents out. Increase max_items or use zero for all items."
        )
    n = len(items)
    return items, dict(
        sampled=sampled,
        items=n,
        documents=len(documents),
        batches=math.ceil(n / config.batch_size),
        steps=math.ceil(n / (config.batch_size * config.grad_accum)),
    )


def epoch_budget(
    config: HGLiClassConfig,
    gold_sets: Sequence[frozenset[str]],
    tree: ChunkTree,
    *,
    depths: Sequence[int | None] = (),
    sampler: Sampler | None = None,
    rng: random.Random | None = None,
    labels: LabelTexts | None = None,
    keys: Sequence[str] = (),
) -> dict[str, Any]:
    """Preview each shuffled epoch on a clone of the actual generator, including random labels."""
    epochs = config.epochs or (
        SMALL_DATA_EPOCHS if len(gold_sets) <= config.small_data else LARGE_DATA_EPOCHS
    )
    stream = random.Random(config.seed)
    if rng is not None:
        stream.setstate(rng.getstate())
    plans = []
    for epoch in range(epochs):
        items, counts = _sample(config, gold_sets, tree, stream, depths, sampler)
        plans.append(counts)
        if config.label_children == "random" and epoch + 1 < epochs:
            if labels is None:
                raise ConfigError("Random descriptions need labels and keys to plan later epochs.")
            for j, chunk, _, _ in items:
                for n in chunk:
                    labels.text(keys[j], n, rng=stream)
        del items
    return dict(
        epochs=epochs,
        items_per_epoch=plans[0]["items"],
        steps=sum(p["steps"] for p in plans),
        plans=plans,
        cap=config.max_items if len(gold_sets) > config.small_data else 0,
    )


def batch_tensors(
    batch: Sequence[Item],
    n_labels: int,
    config: HGLiClassConfig,
    prior: Mapping[str, float] | None,
    device: Any,
) -> tuple[Any, Any, Any]:
    """The targets, the mask of real labels and the logit adjustment of a batch of items."""
    import torch

    targets = torch.zeros(len(batch), n_labels, device=device)
    mask = torch.zeros(len(batch), n_labels, device=device)
    adjustment = torch.zeros(len(batch), n_labels, device=device)
    for j, (_, chunk, _, item_targets) in enumerate(batch):
        targets[j, : len(item_targets)] = torch.tensor(
            [x or 0.0 for x in item_targets], device=device
        )
        mask[j, : len(item_targets)] = torch.tensor(
            [x is not None for x in item_targets], device=device
        )
        if config.logit_adjustment and prior is not None:
            adjustment[j, : len(chunk)] = torch.tensor(
                [config.logit_adjustment * prior[c] for c in chunk], device=device
            )
    return targets, mask, adjustment


def train(
    scorer: Any,
    tree: ChunkTree,
    labels: LabelTexts,
    gold_sets: Sequence[frozenset[str]],
    texts: Sequence[str],
    keys: Sequence[str],
    config: HGLiClassConfig,
    rng: random.Random,
    *,
    prior: Mapping[str, float] | None = None,
    loss: Loss | None = None,
    sampler: Sampler | None = None,
    depths: Sequence[int | None] = (),
    checkpoint: Path | None = None,
    resume: bool = False,
    show_progress: bool = True,
    on_epoch_end: Callable[[int, dict[str, Any]], bool | None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fine-tune the decision model on the decisions of the walk.

    Args:
        scorer: The ``GLiClassScorer`` whose model is trained.
        tree: The chunks of the walk.
        labels: The label texts of the training documents.
        gold_sets: The gold labels of the training documents.
        texts: Their texts.
        keys: Their ids (the keys of the label texts).
        config: The settings.
        rng: The random generator of items and random children.
        depths: Last observed level per document. Deeper decisions have no targets.
        sampler: A deterministic alternative item draw.
        checkpoint: Path for atomic snapshots after complete optimiser updates.
        resume: Restore the last update for these data and settings.
        prior: log prior(node | parent), for the logit adjustment.
        loss: The loss; ``default_loss(config)`` if not given.
        show_progress: Show a progress bar per epoch.
        on_epoch_end: Called with the epoch and its record; returning ``True`` stops training.

    Returns:
        One record per epoch, and the budget (epochs, items per epoch, steps).
    """
    import torch

    loss_fn = loss or default_loss(config)
    model = scorer.model
    budget = epoch_budget(
        config, gold_sets, tree, depths=depths, sampler=sampler, rng=rng, labels=labels, keys=keys
    )
    epochs, steps = budget["epochs"], budget["steps"]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=config.lr, weight_decay=config.weight_decay)
    warmup_steps = max(1, config.warmup * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup_steps) * max(0.0, 1 - s / steps)
    )
    cut, _ = scorer.cut_texts(texts)
    restart = None
    state: dict[str, Any] = {}
    if sampler and any(d is not None for d in depths):
        raise ConfigError("Use the built-in sampler for partially observed labels.")
    if checkpoint:
        from shelver.methods.hierarchical_gliclass.flat import flat_items

        if sampler not in (None, flat_items) or loss:
            raise ConfigError("Resume requires reproducible built-in sampling and loss settings.")
        if checkpoint.exists() and not resume:
            raise ConfigError("Checkpoint exists. Use resume=True or choose a new file.")
        spec = [
            config.to_dict(),
            "flat" if sampler else "walk",
            labels.taxonomy.fingerprint,
            tree.chunks,
            depths,
            budget,
            type(scorer).__qualname__,
            str(scorer.device),
            getattr(scorer, "precision", None),
        ]
        digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode())
        for key, text, gold in zip(keys, texts, gold_sets, strict=True):
            digest.update(json.dumps([key, text, sorted(gold)]).encode())
        restart = Restart(checkpoint, digest.hexdigest())
        if resume:
            state = restart.restore(model, opt, sched)
            rng.setstate(state["epoch_rng"])
    history: list[dict[str, Any]] = state.get("history", [])
    for epoch in range(len(history) + 1, epochs + 1):
        model.train()
        epoch_rng = rng.getstate()
        items, planned = _sample(config, gold_sets, tree, rng, depths, sampler)
        if planned != budget["plans"][epoch - 1]:
            raise ConfigError(
                "Sample changed between planning and training. Use only the supplied random stream."
            )
        start = state.get("offset", 0)
        if state:
            rng.setstate(state["sampler_rng"])
        total = state.get("total", 0.0)
        count = state.get("count", 0)
        updates = state.get("updates", 0)
        started = time.monotonic()
        opt.zero_grad(set_to_none=True)
        groups = batches(
            len(items), batch_size=config.batch_size, accum=config.grad_accum, start=start
        )
        for a, b, weight, update in progress(
            groups, enabled=show_progress, desc=f"epoch {epoch}", total=planned["batches"] - count
        ):
            batch = items[a:b]
            batch_texts = [cut[j] for j, _, _, _ in batch]
            names = [[labels.text(keys[j], c, rng=rng) for c in chunk] for j, chunk, _, _ in batch]
            targets, mask, adjustment = batch_tensors(
                batch, max(map(len, names)), config, prior, scorer.device
            )
            if config.message:
                logits = scorer.chunk_logits(
                    tree, [keys[row[0]] for row in batch], batch_texts, [row[1] for row in batch]
                )
            else:
                logits = scorer.logits(batch_texts, names)
            logits = logits + adjustment
            value = loss_fn(logits, targets, mask)
            if not torch.isfinite(value):
                raise ConfigError(
                    f"Nonfinite loss in epoch {epoch}, item {a}. Check data and learning rate."
                )
            (weight * value).backward()
            total += float(value.detach()) * (b - a)
            count += 1
            if update:
                torch.nn.utils.clip_grad_norm_(
                    params, config.max_grad_norm, error_if_nonfinite=True
                )
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                updates += 1
                if restart:
                    restart.save(
                        model,
                        opt,
                        sched,
                        history=history,
                        epoch_rng=epoch_rng,
                        sampler_rng=rng.getstate(),
                        offset=b,
                        total=total,
                        count=count,
                        updates=updates,
                    )
        state = {}
        if (count, updates) != (planned["batches"], planned["steps"]):
            raise ConfigError("Incomplete epoch. Resume from a complete optimiser update.")
        record: dict[str, Any] = {
            **planned,
            "epoch": epoch,
            "train_loss": total / len(items),
            "batches": count,
            "steps": updates,
            "oom_batches": 0,
            "seconds": round(time.monotonic() - started, 3),
        }
        stop = on_epoch_end(epoch, record) if on_epoch_end else None
        history.append(record)
        logger.info("epoch %d: %s", epoch, record)
        if stop:
            break
    model.eval()
    return history, budget
