# explainability/effects.py
"""Compare sentence sufficiency, removal and local linear effects in the same score units.

The local fit draws subset sizes uniformly. Its cosine kernel weights examples close to the
full document more heavily. Unit ridge regularisation leaves the intercept unpenalised.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from shelver.errors import ConfigError
from shelver.explainability.result import Evidence, Span
from shelver.preprocessing import sentences

Score = Callable[[list[str]], list[float]]


def estimate(
    text: str, method: str, score: Score, *, seed: int = 1, perturbations: int = 64, **context: Any
) -> Evidence:
    """Estimate signed effects on a visible prefix with at most 513 local passes."""
    offsets = sentences(text)
    n = len(offsets)
    if n > 512 or (method == "lime" and not 2 <= perturbations <= 512):
        raise ConfigError("Use at most 512 visible sentences and 2 to 512 combinations.")
    parts = [text[a:b] for a, b in offsets]
    r2 = None
    stable = True
    if not n:
        return Evidence(method, visible_end=len(text), stable=False, **context)
    if method == "lime" and n > 1:
        values, r2, stable = _lime(parts, score, seed, perturbations)
        passes = perturbations
    elif method == "occlusion":
        logits = score([text] + [text[:a] + text[b:] for a, b in offsets])
        values = [logits[0] - x for x in logits[1:]]
        passes = n + 1
    else:
        logits = score(["", *parts])
        values = [x - logits[0] for x in logits[1:]]
        passes = n + 1
        stable = method != "lime"
    spans = tuple(Span(a, b, float(v)) for (a, b), v in zip(offsets, values, strict=True))
    return Evidence(
        method,
        spans,
        passes=passes,
        seed=seed if method == "lime" else None,
        perturbations=passes if method == "lime" else n,
        r2=r2,
        stable=stable,
        visible_end=len(text),
        **context,
    )


def _lime(
    parts: list[str], score: Score, seed: int, count: int
) -> tuple[list[float], float | None, bool]:
    n = len(parts)
    rng = np.random.default_rng(seed)
    masks = np.zeros((count, n))
    for row in masks:
        row[rng.choice(n, int(rng.integers(1, n)), replace=False)] = 1
    logits = np.asarray(score(["".join(p for p, m in zip(parts, row) if m) for row in masks]))
    distance = 100 * (1 - np.sqrt(masks.mean(1)))
    weights = np.exp(-0.5 * (distance / 25) ** 2)
    design = np.column_stack((np.ones(count), masks))
    penalty = np.eye(n + 1)
    penalty[0, 0] = 0
    weighted = design.T * weights
    coef = np.linalg.solve(weighted @ design + penalty, weighted @ logits)
    variance = float(weights @ (logits - np.average(logits, weights=weights)) ** 2)
    residual = float(weights @ (logits - design @ coef) ** 2)
    r2 = 1 - residual / variance if variance > 1e-12 else None
    stable = r2 is not None and np.linalg.matrix_rank(design) == n + 1
    return coef[1:].tolist(), r2, bool(stable)
