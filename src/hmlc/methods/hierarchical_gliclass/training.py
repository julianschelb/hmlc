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

``train`` reads in the order of a run:

1. ``epoch_budget`` previews the items of every epoch, which fixes the number of optimiser steps
   and with it the schedule.
2. ``_optimiser`` builds AdamW and the schedule; ``_restart_point`` opens the checkpoint, if any.
3. Per epoch, ``_sample`` draws and shuffles the items. ``hmlc.training.batches`` groups them
   into optimiser steps, and a short last group still updates once, weighted by its real size.
4. Per batch, ``_Step.loss`` builds the label texts, the targets and the logits; per group,
   ``_Step.update`` clips, steps and clears the gradient, and the restart point is saved.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hmlc.errors import ConfigError
from hmlc.methods.hierarchical_gliclass.config import HGLiClassConfig
from hmlc.methods.hierarchical_gliclass.items import Item, Sampler, build_items
from hmlc.methods.hierarchical_gliclass.label_texts import LabelTexts
from hmlc.methods.hierarchical_gliclass.losses import Loss, bce, bce_with_rank
from hmlc.methods.hierarchical_gliclass.tree import ChunkTree
from hmlc.training import Restart, batches
from hmlc.utils.logging import progress

logger = logging.getLogger("hmlc")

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
    """Draw the items of one epoch, shuffle them and apply the item cap.

    Returns:
        The items in training order, and their counts: ``sampled`` (before the cap), ``items``,
        ``documents``, ``batches`` and ``steps`` (optimiser updates).

    Raises:
        ConfigError: If the sampler or the cap leaves a document without an item.
    """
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
        items = _cap(items, limit)
    documents = {doc for doc, _, _, _ in items}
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


def _cap(items: list[Item], limit: int) -> list[Item]:
    """Cut shuffled items to ``limit`` without losing a document.

    The first shuffled item of every document is kept. The spare slots go to the other items in
    draw order.

    Raises:
        ConfigError: If ``limit`` is below the number of documents.
    """
    first: dict[int, int] = {}
    for index, (doc, _, _, _) in enumerate(items):
        first.setdefault(doc, index)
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
    return kept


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
    """Preview each shuffled epoch on a clone of the actual generator, including random labels.

    The preview consumes a copy of ``rng``, so training later draws the same items. With random
    children it also replays the label draws of every epoch but the last, since they move the
    stream that the next epoch samples from.

    Returns:
        ``epochs``, ``items_per_epoch`` (of the first epoch), ``steps`` (optimiser updates of the
        whole run), ``plans`` (the counts of every epoch, as ``_sample`` returns them) and
        ``cap`` (the item cap in force, 0 for none).

    Raises:
        ConfigError: If a document is left without an item, or random children are planned
            without ``labels``.
    """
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
            for doc, chunk, _, _ in items:
                for child in chunk:
                    labels.text(keys[doc], child, rng=stream)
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
    """The targets, the loss mask and the logit adjustment of a batch of items.

    All three have the shape (items, ``n_labels``), where ``n_labels`` is the widest chunk of the
    batch and row ``i`` belongs to item ``i``. The mask is 1 where a child has a target and 0 on
    the padding and on children without one (unsupported nodes with ``mask_loss``, or levels
    below a document's observed depth).
    """
    import torch

    targets = torch.zeros(len(batch), n_labels, device=device)
    mask = torch.zeros(len(batch), n_labels, device=device)
    adjustment = torch.zeros(len(batch), n_labels, device=device)
    for row, (_, chunk, _, item_targets) in enumerate(batch):
        targets[row, : len(item_targets)] = torch.tensor(
            [x or 0.0 for x in item_targets], device=device
        )
        mask[row, : len(item_targets)] = torch.tensor(
            [x is not None for x in item_targets], device=device
        )
        if config.logit_adjustment and prior is not None:
            adjustment[row, : len(chunk)] = torch.tensor(
                [config.logit_adjustment * prior[c] for c in chunk], device=device
            )
    return targets, mask, adjustment


# =============================================================================
# The steps of a run
# =============================================================================


def _optimiser(model: Any, config: HGLiClassConfig, steps: int) -> tuple[list[Any], Any, Any]:
    """AdamW over all trainable parameters, and the schedule of its learning rate.

    At step ``s`` the rate is ``lr * min(1, (s + 1) / warmup_steps) * max(0, 1 - s / steps)``: a
    linear warmup times a linear decay to 0. The decay runs from the first step, as in the
    research code, so with a warmup the peak stays slightly below ``lr``. ``warmup_steps`` is
    ``warmup * steps`` and at least 1, so a run of few steps has no warmup and starts at ``lr``.

    Returns:
        The parameters, the optimiser and the scheduler.
    """
    import torch

    params = [p for p in model.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(params, lr=config.lr, weight_decay=config.weight_decay)
    warmup_steps = max(1, config.warmup * steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda s: min(1.0, (s + 1) / warmup_steps) * max(0.0, 1 - s / steps)
    )
    return params, optimiser, scheduler


def _run_identity(
    scorer: Any,
    tree: ChunkTree,
    labels: LabelTexts,
    config: HGLiClassConfig,
    budget: Mapping[str, Any],
    gold_sets: Sequence[frozenset[str]],
    texts: Sequence[str],
    keys: Sequence[str],
    depths: Sequence[int | None],
    sampler: Sampler | None,
) -> str:
    """A digest of everything a restart must share with the run that wrote the checkpoint.

    These are the settings, the kind of sampler, the ordered taxonomy, the chunks, the observed
    depths, the planned items of every epoch, the scorer with its device and precision, and
    every document with its id, text and labels in order.
    """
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
    return digest.hexdigest()


def check_restart(
    checkpoint: Path | None, resume: bool, sampler: Sampler | None, loss: Loss | None
) -> None:
    """Refuse a run whose restart point cannot be written or read, before any training.

    Raises:
        ConfigError: For a custom sampler or loss together with a checkpoint, since a restart
            cannot reproduce their draws; for a checkpoint file that exists when ``resume`` is
            not set; and for ``resume`` without a file to resume from.
    """
    if not checkpoint:
        return
    from hmlc.methods.hierarchical_gliclass.flat import flat_items

    if sampler not in (None, flat_items) or loss:
        custom = "sampler" if sampler not in (None, flat_items) else "loss"
        raise ConfigError(
            f"Resume requires reproducible built-in sampling and loss settings: a run with a "
            f"custom {custom} cannot write the restart point {checkpoint}. Leave checkpoint out."
        )
    if checkpoint.exists() and not resume:
        raise ConfigError(
            f"Checkpoint exists: {checkpoint} holds the restart point of an earlier run. Use "
            "resume=True to continue that run, or choose a new file."
        )


def _restart_point(
    checkpoint: Path | None,
    resume: bool,
    sampler: Sampler | None,
    loss: Loss | None,
    identity: Callable[[], str],
) -> Restart | None:
    """The restart point of this run, or ``None`` without a checkpoint file.

    Raises:
        ConfigError: As ``check_restart``.
    """
    check_restart(checkpoint, resume, sampler, loss)
    if not checkpoint:
        return None
    return Restart(checkpoint, identity())


@dataclass(frozen=True)
class _Step:
    """What a batch and an optimiser update need, fixed for the whole run."""

    scorer: Any
    tree: ChunkTree
    labels: LabelTexts
    keys: Sequence[str]
    texts: Sequence[str]
    """The training texts, cut to what a pass can read."""
    config: HGLiClassConfig
    prior: Mapping[str, float] | None
    loss_fn: Loss
    params: list[Any]
    optimiser: Any
    scheduler: Any

    def loss(self, batch: Sequence[Item], rng: random.Random) -> Any:
        """The loss of one batch of items, with gradients.

        The logits have the shape (items, widest chunk), like the targets and the mask of
        ``batch_tensors``. Random children are drawn here, batch by batch, from the stream
        that drew the items.
        """
        docs = [doc for doc, _, _, _ in batch]
        chunks = [chunk for _, chunk, _, _ in batch]
        texts = [self.texts[doc] for doc in docs]
        names = [
            [self.labels.text(self.keys[doc], child, rng=rng) for child in chunk]
            for doc, chunk in zip(docs, chunks)
        ]
        targets, mask, adjustment = batch_tensors(
            batch, max(map(len, names)), self.config, self.prior, self.scorer.device
        )
        if self.config.message:
            logits = self.scorer.chunk_logits(
                self.tree, [self.keys[doc] for doc in docs], texts, chunks
            )
        else:
            logits = self.scorer.logits(texts, names)
        return self.loss_fn(logits + adjustment, targets, mask)

    def update(self) -> None:
        """Clip the accumulated gradient, step the optimiser and the schedule, clear the gradient."""
        import torch

        torch.nn.utils.clip_grad_norm_(
            self.params, self.config.max_grad_norm, error_if_nonfinite=True
        )
        self.optimiser.step()
        self.scheduler.step()
        self.optimiser.zero_grad(set_to_none=True)


@dataclass
class _Progress:
    """Where an epoch stands; a restart point stores these numbers after every update."""

    offset: int = 0
    """The first item not yet trained on."""
    loss_sum: float = 0.0
    """The sum over the items trained on of their batch's mean loss."""
    batches: int = 0
    updates: int = 0

    @classmethod
    def of(cls, restored: Mapping[str, Any]) -> _Progress:
        """The progress a restart point stored; the start of an epoch without one."""
        return cls(
            restored.get("offset", 0),
            restored.get("total", 0.0),
            restored.get("count", 0),
            restored.get("updates", 0),
        )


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
    params, optimiser, scheduler = _optimiser(model, config, budget["steps"])
    cut, _ = scorer.cut_texts(texts)
    if sampler and any(d is not None for d in depths):
        raise ConfigError("Use the built-in sampler for partially observed labels.")
    restart = _restart_point(
        checkpoint,
        resume,
        sampler,
        loss,
        lambda: _run_identity(
            scorer, tree, labels, config, budget, gold_sets, texts, keys, depths, sampler
        ),
    )
    # What an interrupted run stored: its finished epochs, and where its open epoch stands.
    restored: dict[str, Any] = {}
    if restart and resume:
        restored = restart.restore(model, optimiser, scheduler)
        rng.setstate(restored["epoch_rng"])
    step = _Step(
        scorer, tree, labels, keys, cut, config, prior, loss_fn, params, optimiser, scheduler
    )
    history: list[dict[str, Any]] = restored.get("history", [])
    for epoch in range(len(history) + 1, budget["epochs"] + 1):
        model.train()
        epoch_rng = rng.getstate()
        items, planned = _sample(config, gold_sets, tree, rng, depths, sampler)
        if planned != budget["plans"][epoch - 1]:
            raise ConfigError(
                "Sample changed between planning and training. Use only the supplied random stream."
            )
        # A resumed epoch draws the same items again, then continues behind the last update.
        done = _Progress.of(restored)
        if restored:
            rng.setstate(restored["sampler_rng"])
        restored = {}
        started = time.monotonic()
        optimiser.zero_grad(set_to_none=True)
        groups = batches(
            len(items), batch_size=config.batch_size, accum=config.grad_accum, start=done.offset
        )
        for first, last, weight, completes_update in progress(
            groups,
            enabled=show_progress,
            desc=f"epoch {epoch}",
            total=planned["batches"] - done.batches,
        ):
            value = step.loss(items[first:last], rng)
            if not torch.isfinite(value):
                raise ConfigError(
                    f"Nonfinite loss in epoch {epoch}, item {first}. Check data and learning rate."
                )
            # The weight is the batch's share of its group, so a group's gradient is the mean
            # over its items, also for a short last group.
            (weight * value).backward()
            done.loss_sum += float(value.detach()) * (last - first)
            done.batches += 1
            if completes_update:
                step.update()
                done.updates += 1
                if restart:
                    restart.save(
                        model,
                        optimiser,
                        scheduler,
                        history=history,
                        epoch_rng=epoch_rng,
                        sampler_rng=rng.getstate(),
                        offset=last,
                        total=done.loss_sum,
                        count=done.batches,
                        updates=done.updates,
                    )
        if (done.batches, done.updates) != (planned["batches"], planned["steps"]):
            raise ConfigError("Incomplete epoch. Resume from a complete optimiser update.")
        record: dict[str, Any] = {
            **planned,
            "epoch": epoch,
            "train_loss": done.loss_sum / len(items),
            "batches": done.batches,
            "steps": done.updates,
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
