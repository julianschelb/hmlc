# taxonomy/__init__.py
"""The taxonomy: a tree of named nodes.

Exports:

- ``Taxonomy``: the tree, its queries, closure and growth;
- ``load_taxonomy``: read a taxonomy from its TSV file;
- ``Node``: one node;
- ``ROOT``: the id of the implicit root;
- ``TSV_HEADER``: the columns of the research TSV format.

``hmlc.taxonomy.readers`` turns files, edges, DataFrames and paths into the mappings a taxonomy
is built from.
"""

from pathlib import Path

from hmlc.taxonomy.readers import TSV_HEADER
from hmlc.taxonomy.tree import Node, Taxonomy
from hmlc.taxonomy.validation import ROOT


def load_taxonomy(path: str | Path) -> Taxonomy:
    """Read a taxonomy from its TSV file: ``taxonomy = hmlc.load_taxonomy("taxonomy.tsv")``.

    The file has one row per node with the columns ``node`` and ``parent`` and, optionally,
    ``level`` and ``name``; see ``Taxonomy.from_tsv``. A taxonomy from a DataFrame, edges or
    paths is built with ``Taxonomy.from_frame``, ``from_edges`` or ``from_paths``.

    Raises:
        TaxonomyError: For a folder, a file that is no UTF-8 text, or content that is no valid
            taxonomy; the message names the file and the line.
        FileNotFoundError: If the file does not exist.
    """
    return Taxonomy.from_tsv(path)


__all__ = ["ROOT", "TSV_HEADER", "Node", "Taxonomy", "load_taxonomy"]
