# utils/extras.py
"""Imports of optional dependencies, with an error that names the extra to install."""

from __future__ import annotations

import importlib
from types import ModuleType

from hmlc.errors import MissingExtraError

# =============================================================================
# Extras
# =============================================================================


def require(module: str, *, extra: str, method: str) -> ModuleType:
    """Import an optional module, or raise an error that says how to install it.

    Args:
        module: The module to import, such as ``"vllm"``.
        extra: The extra of HMLC that installs it, such as ``"llm"``.
        method: The method that needs it, for the message.

    Raises:
        MissingExtraError: If the module is not installed, or is installed and cannot be
            imported.
    """
    try:
        return importlib.import_module(module)
    except ImportError as error:
        missing = getattr(error, "name", None) or module
        if missing.split(".")[0] != module.split(".")[0]:
            # The module is there, and something it imports is not.
            raise MissingExtraError(
                f"{method} could not import {module}: {error}. The package is installed but "
                f'incomplete. Reinstall it with: pip install --force-reinstall "hmlc[{extra}]"'
            ) from error
        raise MissingExtraError(
            f"{method} needs the {extra!r} extra ({module} is not installed). Install it with: "
            f'pip install "hmlc[{extra}]"'
        ) from error
