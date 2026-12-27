# taxonomy/__init__.py
"""The taxonomy: a tree of named nodes.

Exports:

- ``Taxonomy``: the tree, its queries, closure and growth;
- ``Node``: one node;
- ``ROOT``: the id of the implicit root;
- ``TSV_HEADER``: the columns of the research TSV format.

``hmlc.taxonomy.readers`` turns files, edges, DataFrames and paths into the mappings a taxonomy
is built from.
"""

from hmlc.taxonomy.readers import TSV_HEADER
from hmlc.taxonomy.tree import Node, Taxonomy
from hmlc.taxonomy.validation import ROOT

__all__ = ["ROOT", "TSV_HEADER", "Node", "Taxonomy"]
