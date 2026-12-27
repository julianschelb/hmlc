# methods/members.py
"""The member models of a combination: fitting, saving and loading them.

The combinations (``Hybrid``, ``Fusion``) and the ensemble of the hierarchical GLiClass hold other
models as members. A member is saved into ``members/<position>/`` of the combination's folder and
loaded with the combination's runtime choices.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from hmlc.config import Runtime
from hmlc.taxonomy import Taxonomy

# =============================================================================
# Members
# =============================================================================


def fit_members(
    members: Sequence[Any], train: Any, dev: Any, *, callbacks: Sequence[Any] = ()
) -> None:
    """Fine-tune every member that is not ready yet (zero-shot members are tuned on ``dev``).

    The callbacks go to the members that train in epochs. The others would only warn that they
    do not call them.
    """
    for member in members:
        if not member.is_fitted:
            member.finetune(train, dev, callbacks=callbacks if member.uses_callbacks else ())


def save_members(members: Sequence[Any], folder: Path) -> None:
    """Save every member into ``members/<position>/`` of ``folder``."""
    for i, member in enumerate(members):
        member.save(folder / "members" / str(i))


def share_taxonomy(members: Sequence[Any], taxonomy: Taxonomy) -> None:
    """Give loaded members the taxonomy object of their combination.

    A member is loaded with a taxonomy of its own, read from its own folder. A node added to the
    combination's taxonomy must reach every member, so a member whose taxonomy has the same
    nodes, order and names takes the shared object, and so do the members of a member. A member
    with another taxonomy keeps its own. Members passed to a constructor are never rebound:
    they belong to the caller.
    """
    for member in members:
        if member.taxonomy is not taxonomy and member.taxonomy.fingerprint == taxonomy.fingerprint:
            member.taxonomy = taxonomy
        share_taxonomy(getattr(member, "members", ()), taxonomy)


def load_members(folder: Path, runtime: Runtime, taxonomy: Taxonomy | None = None) -> list[Any]:
    """The members ``save_members`` wrote, in their order, with the given runtime choices.

    With ``taxonomy``, the members share that object afterwards (see ``share_taxonomy``).
    """
    # Imported here: the base class module saves and loads through this package.
    from hmlc.methods.base import load

    root = folder / "members"
    if not root.exists():
        return []
    # Only the numbered folders are members; a file that a file manager left behind is not.
    paths = sorted(
        (p for p in root.iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name)
    )
    members = [load(p, **asdict(runtime)) for p in paths]
    if taxonomy is not None:
        share_taxonomy(members, taxonomy)
    return members
