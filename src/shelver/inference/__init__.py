# inference/__init__.py
"""Public inference records and the shared walk strategies.

Exports ``Trace``, ``Edge``, ``Decision`` and, on demand, the family's ``Scorer``,
``walk``, ``select`` and ``replay``. The family and its optional backbones stay lazy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from shelver.inference.trace import Decision, Edge, Trace

if TYPE_CHECKING:
    from shelver.methods.hierarchical_gliclass.walk import Scorer, replay, select, walk


def __getattr__(name: str) -> Any:
    if name in {"Scorer", "walk", "select", "replay"}:
        from importlib import import_module

        return getattr(import_module("shelver.methods.hierarchical_gliclass.walk"), name)
    raise AttributeError(name)


__all__ = ["Decision", "Edge", "Trace", "Scorer", "replay", "select", "walk"]
