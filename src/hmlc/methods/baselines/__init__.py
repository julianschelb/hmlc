# methods/baselines/__init__.py
"""Baselines that set the floor every method must clear.

Exports:

- ``LabelPrior``, ``LabelPriorConfig``: the same score per node for every document.
"""

from hmlc.methods.baselines.label_prior import LabelPrior, LabelPriorConfig

__all__ = ["LabelPrior", "LabelPriorConfig"]
