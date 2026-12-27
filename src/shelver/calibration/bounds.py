# calibration/bounds.py
"""One-sided precision bounds for a fixed pool and a frequent-label threshold sequence.

For a simple random sample without replacement, invert the exact hypergeometric lower tail.
The unknown total errors increase monotonically as the tail shrinks. For frequent labels use
a separate document-level test of the mean excess errors, allowing dependence within a document.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
from numpy.typing import NDArray

from shelver.errors import ConfigError


def errors_upper(size: int, inspected: int, errors: int, delta: float = 0.025) -> int:
    """Upper bound on total errors at confidence 1 minus delta, including observed errors."""
    from scipy.stats import hypergeom

    if not 0 <= errors <= inspected <= size or not 0 < delta < 1:
        raise ConfigError("Check pool size, sample size, error count and tail probability.")
    low, high = errors, size - inspected + errors
    while low < high:
        mid = (low + high + 1) // 2
        tail = float(hypergeom.cdf(errors, size, mid, inspected))
        above = tail > delta
        if math.isclose(tail, delta, rel_tol=1e-10):
            # A floating-point CDF can land on the wrong side of an exact tie.
            ratio = Fraction(str(delta))
            ways = sum(
                math.comb(mid, j) * math.comb(size - mid, inspected - j) for j in range(errors + 1)
            )
            above = ways * ratio.denominator > ratio.numerator * math.comb(size, inspected)
        if above:
            low = mid
        else:
            high = mid - 1
    return low


GRID = 1 / (1 + np.exp(-np.linspace(math.log(0.02 / 0.98), math.log(0.9995 / 0.0005), 140)))[::-1]
"""Frequent-label cutoffs from strict to loose, equally spaced on the logit scale."""

Counts = NDArray[np.int64]


def frequent_cut(accepted: Counts, wrong: Counts, pool: Counts, delta: float) -> float | None:
    """Stop at the first failed test after an expected 150 design pairs.

    The inputs are per-document counts at each cutoff. Scale excess errors to the unit
    interval using the largest number of candidates from any one document. Each stake
    depends only on earlier observations in the fixed design order.
    """
    if not pool.size or not accepted.size:
        return None
    n = len(accepted)
    possible = np.flatnonzero(pool.sum(0) * n >= 150 * len(pool))
    if not len(possible):
        return None
    scale = np.maximum(1, np.maximum(accepted.max(0), pool.max(0)))
    rate = 1 - 0.90
    null = rate / (1 + rate)
    values = (wrong - rate * accepted + rate * scale) / ((1 + rate) * scale)
    count = np.arange(2, n + 2)[:, None]
    running = (values.cumsum(0) + 0.5) / count
    variance = (((values - running) ** 2).cumsum(0) + 0.25) / count
    previous = np.vstack([np.full(len(GRID), 0.25), variance[:-1]])
    boundary = math.log(1 / delta)
    stake = np.minimum(np.sqrt(2 * boundary / (n * previous)), 0.9 / (1 - null))
    log_capital = np.log1p(stake * (null - values)).cumsum(0)
    passed = (accepted.sum(0) > 0) & (log_capital.max(0) >= boundary)
    cutoff = None
    for j in range(int(possible[0]), len(GRID)):
        if not passed[j]:
            break
        cutoff = float(GRID[j])
    return cutoff
