# callbacks.py
"""Callbacks: code that runs after every training epoch.

A callback has ``on_epoch_end(model, epoch, logs)``; ``logs`` holds the epoch's record (training
loss, seconds and, when the method evaluates every epoch, the dev hF1). Returning ``True`` stops
training.

Example:
    ```python
    from hmlc.callbacks import EarlyStopping, PrintMetrics

    model.finetune(train, dev=dev, callbacks=[PrintMetrics(), EarlyStopping(patience=3)])
    ```
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from hmlc.errors import ConfigError

# =============================================================================
# Callbacks
# =============================================================================


def notify(callbacks: Sequence[Any], model: Any, epoch: int, logs: dict[str, Any]) -> bool:
    """Call every callback after an epoch; whether any of them asks to stop.

    Every callback runs, even after one has asked to stop, so that each sees every epoch.
    """
    stops = [bool(cb.on_epoch_end(model, epoch, logs)) for cb in callbacks]
    return any(stops)


def check_callbacks(callbacks: Any) -> None:
    """Refuse callbacks that training could not call, before any training starts.

    Raises:
        ConfigError: If ``callbacks`` is no list, or an item has no ``on_epoch_end``.
    """
    if isinstance(callbacks, (str, bytes)) or not isinstance(callbacks, Sequence):
        raise ConfigError(
            "callbacks must be a list of objects with on_epoch_end(model, epoch, logs), such as "
            f"[EarlyStopping()], not an object of type {type(callbacks).__name__}."
        )
    for position, callback in enumerate(callbacks):
        if not callable(getattr(callback, "on_epoch_end", None)):
            raise ConfigError(
                f"the callback at position {position} is an object of type "
                f"{type(callback).__name__} without on_epoch_end(model, epoch, logs). Pass "
                "objects such as EarlyStopping()."
            )


class Callback:
    """Base class; override ``on_epoch_end``."""

    def on_epoch_end(self, model: Any, epoch: int, logs: dict[str, Any]) -> bool | None:
        """Called after every epoch; return ``True`` to stop training."""
        return None


class PrintMetrics(Callback):
    """Print the record of every epoch."""

    def on_epoch_end(self, model: Any, epoch: int, logs: dict[str, Any]) -> bool | None:
        """Print the epoch's record; never stops training."""
        shown = ", ".join(
            f"{k} {100 * v:.1f}"
            if k.endswith("hf1")
            else f"{k} {v:.4g}"
            if isinstance(v, float)
            else f"{k} {v}"
            for k, v in logs.items()
            if k != "epoch"
        )
        print(f"{type(model).__name__} epoch {epoch}: {shown}")
        return None


class EarlyStopping(Callback):
    """Stop when a metric has not improved for ``patience`` epochs.

    One object can serve several models: the count starts afresh with the first epoch of every
    training run. A run that is resumed from a restart point does not carry the count over, so
    it can stop at another epoch than the uninterrupted run.

    Args:
        patience: Epochs without improvement before stopping.
        metric: The key in the epoch's record; larger is better.
    """

    def __init__(self, patience: int = 3, metric: str = "dev_hf1"):
        self.patience, self.metric = patience, metric
        self.best = float("-inf")
        self.bad = 0

    def on_epoch_end(self, model: Any, epoch: int, logs: dict[str, Any]) -> bool | None:
        """Stop when the metric has not improved for ``patience`` epochs."""
        if epoch == 1:
            # A new training run: forget the best value of the model trained before.
            self.best, self.bad = float("-inf"), 0
        value = logs.get(self.metric)
        if value is None:
            return None
        if value > self.best:
            self.best, self.bad = value, 0
            return None
        self.bad += 1
        return self.bad >= self.patience
