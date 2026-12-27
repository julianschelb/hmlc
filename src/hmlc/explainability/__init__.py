# explainability/__init__.py
"""Inspect a prediction with ``explain`` and render its ``Explanation``.

Use ``check_evidence`` to compare ``Probe`` results. A custom ``Explainer`` adds signed ``Evidence`` over visible ``Span`` objects.
"""

from __future__ import annotations

from hmlc.explainability.checks import Probe, check_evidence
from hmlc.explainability.decision import explain
from hmlc.explainability.result import Evidence, Explainer, Explanation, Span

__all__ = ["Probe", "check_evidence", "Evidence", "Explainer", "Explanation", "Span", "explain"]
