# __init__.py
"""Deprecated top-level import and command for users migrating to HMLC."""

from __future__ import annotations

import warnings
from typing import Any

import hmlc

warnings.warn("Use 'import hmlc' in place of 'import shelver'.", DeprecationWarning, stacklevel=2)

ShelverError = hmlc.HMLCError
ShelverWarning = hmlc.HMLCWarning
__all__ = [*hmlc.__all__, "ShelverError", "ShelverWarning"]


def __getattr__(name: str) -> Any:
    """Forward public names without loading the model families at startup."""
    return getattr(hmlc, name)


def main() -> int:
    """Keep the former command usable during migration."""
    import sys

    from hmlc.cli import main as run

    print("The shelver command is deprecated. Use hmlc instead.", file=sys.stderr)
    return run()
