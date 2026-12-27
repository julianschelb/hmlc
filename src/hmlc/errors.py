# errors.py
"""Errors that say what went wrong and what to do about it.

Every error HMLC raises on purpose is a ``HMLCError``. Each subclass also derives from the
built-in exception that fits it (``ValueError``, ``KeyError``, ``ImportError``, ...), so code that
catches the built-in keeps working. Messages name the document, file, line or node concerned and end
with what to do.
"""

from __future__ import annotations

import difflib
from collections.abc import Iterable

# =============================================================================
# Errors
# =============================================================================


class HMLCError(Exception):
    """Base class of every error that HMLC raises on purpose."""


class TaxonomyError(HMLCError, ValueError):
    """The taxonomy is not a valid tree: a missing parent, a cycle, a wrong level, a duplicate."""


class UnknownNodeError(TaxonomyError, KeyError):
    """A node id that is not in the taxonomy."""

    def __str__(self) -> str:
        # KeyError quotes its message; show it as written.
        return str(self.args[0]) if self.args else ""


class LabelError(HMLCError, ValueError):
    """Labels that break the rules: not ancestor-closed, or missing where they are needed."""


class InputError(HMLCError, TypeError):
    """An unsupported document type or malformed input."""


class CorpusError(HMLCError, ValueError):
    """A corpus that cannot be read or used: a bad line, a duplicate id, a missing field."""


class EmptyCorpusError(CorpusError):
    """A corpus without documents where documents are needed."""


class UnknownDocumentError(CorpusError, KeyError):
    """A document id that is not in a corpus or in a set of predictions."""

    def __str__(self) -> str:
        # KeyError quotes its message; show it as written.
        return str(self.args[0]) if self.args else ""


class ConfigError(HMLCError, ValueError):
    """An unknown or invalid setting of a method's config."""


class NotFittedError(HMLCError, RuntimeError):
    """A method used before the step it needs: predicting before training, or a threshold that
    was never tuned."""


class ModelFolderError(HMLCError, ValueError):
    """A folder that holds no saved model, the model of another method, or other files."""


class MissingExtraError(HMLCError, ImportError):
    """An optional dependency that is not installed; the message names the extra."""


class ExternalMethodError(HMLCError, RuntimeError):
    """An out-of-process method whose environment is missing or whose driver failed."""


class MethodNotAvailableError(HMLCError, LookupError):
    """A method that is unknown, or planned but not part of this version."""


class HMLCWarning(UserWarning):
    """Warnings of HMLC: untuned thresholds, nodes a model cannot score, and similar."""


# =============================================================================
# Helpers
# =============================================================================


def did_you_mean(word: str, options: Iterable[str], *, n: int = 3) -> str:
    """Return " Did you mean 'x'?" for the closest options, or an empty string.

    Example:
        ```python
        did_you_mean("11B5", ["11B05", "11B13"])   # " Did you mean '11B05'?"
        ```
    """
    matches = difflib.get_close_matches(word, list(options), n=n, cutoff=0.6)
    if not matches:
        return ""
    quoted = [repr(m) for m in matches]
    text = quoted[0] if len(quoted) == 1 else ", ".join(quoted[:-1]) + " or " + quoted[-1]
    return f" Did you mean {text}?"
