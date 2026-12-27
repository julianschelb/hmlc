# preprocessing.py
"""Prepare documents while keeping offsets into the original Unicode string.

Exports ``as_corpus``, ``sentences``, ``lower_offsets`` and ``check_splits``.
Each sentence includes its trailing whitespace so that concatenation recovers the visible text.
"""

from __future__ import annotations

import re

from shelver.corpus import Corpus
from shelver.errors import CorpusError
from shelver.inputs import as_corpus

__all__ = ["as_corpus", "sentences", "lower_offsets", "check_splits"]


def sentences(text: str) -> tuple[tuple[int, int], ...]:
    """Return half-open sentence offsets, including lowercase and unspaced continuations."""
    ends = [0]
    for match in re.finditer(r"""(?:[.!?…]+(?=\s|$|["')»”])|[。！？؟।]+|\n+)["')»”]*\s*""", text):
        if text[ends[-1] : match.end()].strip():
            ends.append(match.end())
    if text[ends[-1] :].strip():
        ends.append(len(text))
    return tuple(zip(ends, ends[1:]))


def lower_offsets(text: str) -> list[int]:
    """Map lowercase character positions to source indices when case conversion expands a letter."""
    return [i for i, char in enumerate(text) for _ in char.lower()]


def check_splits(**splits: Corpus) -> None:
    """Reject repeated IDs or identical texts across named corpora before fitting a rule."""
    seen: dict[tuple[str, str], str] = {}
    for split, corpus in splits.items():
        for doc in corpus:
            for key in (("id", doc.id), ("text", " ".join(doc.text.split()).casefold())):
                other = seen.setdefault(key, split)
                if other != split:
                    raise CorpusError(
                        f"Document {doc.id!r} shares {key[0]} across {other} and {split}. Separate the splits first."
                    )
