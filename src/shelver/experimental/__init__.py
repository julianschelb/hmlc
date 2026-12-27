# experimental/__init__.py
"""Opt-in research components outside the stable catalogue.

Use ``message_model`` for a matched pair of local and parent contexts. The imported module
does not load weights or select a device. These variants have no established advantage.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from shelver.methods.hierarchical_gliclass import HierarchicalGLiClass
    from shelver.taxonomy import Taxonomy


def message_model(
    taxonomy: Taxonomy, *, arm: Literal["parent", "local"], **kwargs: Any
) -> HierarchicalGLiClass:
    """Construct a hierarchical classifier with one of two matched residual adapters.

    Args:
        taxonomy: The shared tree.
        arm: Use the previous decision's parent embedding or the current document embedding.
        **kwargs: Ordinary hierarchical classifier settings, including the seed and model.
    """
    from shelver.methods.hierarchical_gliclass import HierarchicalGLiClass

    return HierarchicalGLiClass(taxonomy, message=arm, **kwargs)


__all__ = ["message_model"]
