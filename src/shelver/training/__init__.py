# training/__init__.py
"""Public training tools for reproducible updates.

Exports ``batches``, ``Restart``, ``Callback`` and ``EarlyStopping``. A sampler consumes
only its supplied random stream. The trainer regenerates the same shuffled epoch on restart.
"""

from __future__ import annotations

from collections.abc import Iterator

from shelver.callbacks import Callback, EarlyStopping
from shelver.errors import ConfigError
from shelver.training.restart import Restart


def batches(
    count: int, *, batch_size: int, accum: int, start: int = 0
) -> Iterator[tuple[int, int, float, bool]]:
    """Yield item bounds, weight and whether the microbatch finishes an update.

    Each microbatch mean contributes its share of the actual group size. For five items in
    two batches of four and one this gives weights 4/5 and 1/5. A restart is valid only on a
    complete update boundary.
    """
    group = batch_size * accum
    if (
        min(count, batch_size, accum) < 1
        or not 0 <= start <= count
        or (start != count and start % group)
    ):
        raise ConfigError("Check positive batch dimensions and restart at a complete update.")
    for first in range(start, count, group):
        end = min(first + group, count)
        for left in range(first, end, batch_size):
            right = min(left + batch_size, end)
            yield left, right, (right - left) / (end - first), right == end


__all__ = ["Callback", "EarlyStopping", "batches", "Restart"]
