# methods/persistence.py
"""The saved model folder: writing it, and building a model from it.

A folder holds:

- ``hmlc.json``: the HMLC version, the method, the config, the threshold, the tuned settings,
  the training documents per node, the training history and the method's small state;
- ``taxonomy.tsv``: the taxonomy, including nodes added after training;
- what the method's ``_save_state`` writes, such as the weights in ``model/``.

A model is written to a new folder next to the target, which replaces the target only when it is
complete; ``hmlc.json`` is written last, as the mark of a complete folder. The folder of a saved
model is replaced as a whole, with everything in it, also files that were added to it by hand.
Any other folder that is not empty is refused, so that saving never replaces a folder that is
not a saved model.

Two formats are read. Format 2 (``hmlc.json``) binds the ordered taxonomy, the config and the
tokenizer files to the saved state with two digests (``taxonomy_fingerprint`` and
``identity``), and a folder that fails either check is refused. Format 1 is the format before
these digests, in ``hmlc.json`` or, from before the rename of the package, ``shelver.json``; it
loads with its own resolved config and never takes the current recommendation. The digests detect
a folder that was changed or mixed up. They do not authenticate weights, so only load folders you
trust.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import uuid
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hmlc._version import __version__
from hmlc.errors import ModelFolderError
from hmlc.io import read_json, write_json
from hmlc.taxonomy import Taxonomy

if TYPE_CHECKING:
    from hmlc.methods.base import Classifier

FORMAT_VERSION = 2
"""The format this version writes."""
LEGACY_FORMAT = 1
"""The format without digests, which is still read."""
STATE_FILE = "hmlc.json"
LEGACY_STATE_FILE = "shelver.json"
"""The metadata file of folders saved before the package was renamed."""
REQUIRED_KEYS = ("method", "threshold", "threshold_tuned", "settings", "config")
LEGACY_GLICLASS_KEYS = frozenset(
    {
        "model",
        "language",
        "revision",
        "label_children",
        "label_depth",
        "label_words",
        "bottom_up",
    }
)
"""Settings a format 1 hierarchical GLiClass must name, since their defaults changed later."""


def model_metadata(folder: Path) -> Path:
    """Find the current metadata or the original file in a pre-rename model folder."""
    current = folder / STATE_FILE
    legacy = folder / LEGACY_STATE_FILE
    if not current.exists() and legacy.is_file() and (folder / "taxonomy.tsv").is_file():
        return legacy
    return current


# =============================================================================
# Saving
# =============================================================================


def _identity(folder: Path, state: dict[str, Any]) -> str:
    """Bind the resolved state and tokenizer files to the class order, without reading weights."""
    fields = {k: v for k, v in state.items() if k != "identity"}
    digest = hashlib.sha256(json.dumps(fields, sort_keys=True, ensure_ascii=False).encode())
    vocabulary = folder / "node_vectors.json"
    if vocabulary.is_file():
        digest.update(vocabulary.read_bytes())
    for directory in ("model", "encoder"):
        for path in sorted((folder / directory).glob("*")):
            if path.is_file() and path.suffix in {".json", ".txt", ".model", ".vocab"}:
                digest.update(path.name.encode())
                digest.update(path.read_bytes())
    return digest.hexdigest()


def check_target(path: str | Path) -> Path:
    """Refuse a folder that a model must not be saved into, before any work is done.

    Returns:
        The folder.

    Raises:
        ModelFolderError: For a file, a folder that is not empty and holds no saved model, the
            current folder or one above it, or a place where no folder can be created.
    """
    folder = Path(path)
    target, here = folder.resolve(), Path.cwd().resolve()
    if target == here or target in here.parents:
        raise ModelFolderError(
            f"{folder} is the current folder or lies above it. Saving replaces its target as a "
            "whole, so give the model a folder of its own, such as my-model/."
        )
    if folder.exists() and not folder.is_dir():
        raise ModelFolderError(f"{folder} is a file. Save the model into a folder.")
    if folder.is_dir() and any(folder.iterdir()) and not model_metadata(folder).is_file():
        raise ModelFolderError(
            f"{folder} is not empty and holds no saved model. Save into a new or empty folder, "
            "or into the folder of a saved model to replace it."
        )
    parent = next(p for p in (target.parent, *target.parent.parents) if p.exists())
    if not os.access(parent, os.W_OK | os.X_OK):
        raise ModelFolderError(
            f"{folder} cannot be written: there is no permission to create a folder in "
            f"{parent}. Choose another place."
        )
    return folder


def save(model: Classifier, path: str | Path) -> Path:
    """Write a model to a folder; see ``Classifier.save``."""
    folder = check_target(path)
    folder.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{folder.name}-saving-", dir=folder.parent))
    try:
        model.taxonomy.to_tsv(staging / "taxonomy.tsv")
        model._save_state(staging)
        state = _state(model)
        state["identity"] = _identity(staging, state)
        write_json(staging / STATE_FILE, state)
        if folder.exists():
            old = folder.with_name(f".{folder.name}-old-{uuid.uuid4().hex[:8]}")
            folder.rename(old)
            try:
                staging.rename(folder)
            except BaseException:
                old.rename(folder)
                raise
            shutil.rmtree(old, ignore_errors=True)
        else:
            staging.rename(folder)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return folder


def _state(model: Classifier) -> dict[str, Any]:
    counts = model.label_counts
    known = model._known_nodes
    return {
        "format": FORMAT_VERSION,
        "taxonomy_fingerprint": model.taxonomy.fingerprint,
        "hmlc_version": __version__,
        "method": model.info.name,
        "preset": model.preset,
        "config": model.config.to_dict(),
        "threshold": model.threshold,
        "threshold_tuned": model.threshold_tuned,
        "settings": model.settings,
        "label_counts": dict(counts) if counts is not None else None,
        "trained_on": model.trained_on,
        "tuned_on": model.tuned_on,
        "known_nodes": sorted(known) if known is not None else None,
        "history": model.history,
        "state": model._state(),
    }


# =============================================================================
# Loading
# =============================================================================


def load(cls: type[Classifier], path: str | Path, **runtime: Any) -> Classifier:
    """Build a model from a saved folder; see ``Classifier.load``.

    The folder is checked before any model is built: the metadata and its format, the method,
    the taxonomy against its fingerprint, the config, and the digest over the state and the
    tokenizer files.
    """
    from hmlc.methods.base import Classifier
    from hmlc.registry import get_method

    folder = Path(path)
    state = _read_state(folder)
    method = get_method(state["method"])
    if cls is not Classifier and not issubclass(method, cls):
        raise ModelFolderError(
            f"{folder} holds a {method.__name__} model, not a {cls.__name__}. Load it with "
            f"{method.__name__}.load or hmlc.load_model."
        )
    taxonomy = _read_taxonomy(folder, state)
    _check_config_and_identity(folder, state)
    config = method.config_class.from_dict(state["config"])
    model = method(taxonomy, config=config, **_custom_parts(folder, state, runtime))
    _restore(model, state)
    model._load_state(folder)
    return model


def _read_state(folder: Path) -> dict[str, Any]:
    """The metadata of a saved model, with its format and required entries checked."""
    state_file = model_metadata(folder)
    if not state_file.exists():
        raise ModelFolderError(
            f"{folder} holds no saved model (no {STATE_FILE}). Pass the folder given to model.save."
        )
    try:
        state = read_json(state_file)
    except ValueError as error:  # no JSON, or no UTF-8
        raise ModelFolderError(
            f"{state_file} cannot be read ({error}). Restore the complete saved folder."
        ) from error
    if not isinstance(state, dict) or state.get("format") not in (LEGACY_FORMAT, FORMAT_VERSION):
        found = state.get("format") if isinstance(state, dict) else type(state).__name__
        raise ModelFolderError(
            f"{state_file} has the unknown model format {found!r}. Load the folder with the "
            "HMLC version that saved it."
        )
    if any(key not in state for key in REQUIRED_KEYS) or not (folder / "taxonomy.tsv").is_file():
        missing = [key for key in REQUIRED_KEYS if key not in state]
        what = f"the entries {', '.join(missing)}" if missing else "its taxonomy.tsv"
        raise ModelFolderError(
            f"{folder} misses model metadata or its taxonomy ({what}). Restore the complete "
            "saved folder."
        )
    return state


def _read_taxonomy(folder: Path, state: dict[str, Any]) -> Taxonomy:
    """The saved taxonomy; a format 2 folder must hold the taxonomy the model was saved with."""
    taxonomy = Taxonomy.from_tsv(folder / "taxonomy.tsv")
    if (
        state["format"] == FORMAT_VERSION
        and state.get("taxonomy_fingerprint") != taxonomy.fingerprint
    ):
        raise ModelFolderError(
            f"The taxonomy in {folder} is not the one the model was saved with: its nodes, "
            "their order, parents or names changed. Restore the original folder, then add "
            "nodes with model.taxonomy.add_node."
        )
    return taxonomy


def _check_config_and_identity(folder: Path, state: dict[str, Any]) -> None:
    """Refuse a folder whose config is missing or ambiguous, or whose files were changed."""
    if not isinstance(state["config"], dict):
        raise ModelFolderError(
            f"{folder} has no resolved configuration. Restore the original saved model."
        )
    legacy_gliclass = (
        state["format"] == LEGACY_FORMAT and "hierarchical-gliclass" in state["method"]
    )
    if legacy_gliclass and not LEGACY_GLICLASS_KEYS.issubset(state["config"]):
        unnamed = ", ".join(sorted(LEGACY_GLICLASS_KEYS - set(state["config"])))
        raise ModelFolderError(
            f"{folder} is a legacy folder with an ambiguous recipe: its configuration does not "
            f"name {unnamed}. Restore the original resolved configuration."
        )
    if state["format"] == FORMAT_VERSION and state.get("identity") != _identity(folder, state):
        raise ModelFolderError(
            f"The saved configuration, class order or tokenizer files of {folder} changed "
            "after saving. Restore the complete model folder."
        )


def _custom_parts(folder: Path, state: dict[str, Any], runtime: dict[str, Any]) -> dict[str, Any]:
    """The runtime choices, with a custom scorer or encoder only for a model saved with one."""
    for key in ("scorer", "encoder"):
        if runtime.get(key) is None:
            runtime.pop(key, None)
        elif not state.get("state", {}).get("custom_" + key):
            raise ModelFolderError(
                f"{folder} was saved without a custom {key}. Omit {key}=... when loading."
            )
    return runtime


def _restore(model: Classifier, state: dict[str, Any]) -> None:
    """Give a new model the threshold, the tuned settings and the training record of the saved one."""
    model.preset = state.get("preset")
    model.threshold = float(state["threshold"])
    model.threshold_tuned = bool(state["threshold_tuned"])
    model.settings = dict(state["settings"])
    counts = state.get("label_counts")
    model.label_counts = Counter(counts) if counts is not None else None
    model.trained_on = state.get("trained_on")
    model.tuned_on = state.get("tuned_on")
    known = state.get("known_nodes")
    model._known_nodes = frozenset(known) if known is not None else None
    model.history = list(state.get("history") or [])
    model._set_state(dict(state.get("state") or {}))
