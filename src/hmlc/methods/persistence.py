# methods/persistence.py
"""The saved model folder: writing it, and building a model from it.

A folder holds:

- ``hmlc.json``: the HMLC version, the method, the config, the threshold, the tuned settings,
  the training documents per node, the training history and the method's small state;
- ``taxonomy.tsv``: the taxonomy, including nodes added after training;
- what the method's ``_save_state`` writes, such as the weights in ``model/``.

A model is written to a new folder next to the target, which replaces the target only when it is
complete; ``hmlc.json`` is written last, as the mark of a complete folder. The folder of a saved
model can be overwritten; any other folder that is not empty is refused, so that saving never
deletes files HMLC did not write.
"""

from __future__ import annotations

import hashlib
import json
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
STATE_FILE = "hmlc.json"


def model_metadata(folder: Path) -> Path:
    """Find the current metadata or the original file in a pre-rename model folder."""
    current = folder / STATE_FILE
    legacy = folder / "shelver.json"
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


def save(model: Classifier, path: str | Path) -> Path:
    """Write a model to a folder; see ``Classifier.save``."""
    folder = Path(path)
    if folder.exists() and not folder.is_dir():
        raise ModelFolderError(f"{folder} is a file. Save the model into a folder.")
    if folder.is_dir() and any(folder.iterdir()) and not model_metadata(folder).is_file():
        raise ModelFolderError(
            f"{folder} is not empty and holds no saved model. Save into a new or empty folder, "
            "or into the folder of a saved model to replace it."
        )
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
    """Build a model from a saved folder; see ``Classifier.load``."""
    from hmlc.methods.base import Classifier
    from hmlc.registry import get_method

    folder = Path(path)
    state_file = model_metadata(folder)
    if not state_file.exists():
        raise ModelFolderError(
            f"{folder} holds no saved model (no {STATE_FILE}). Pass the folder given to model.save."
        )
    state = read_json(state_file)
    if not isinstance(state, dict) or state.get("format") not in (1, FORMAT_VERSION):
        raise ModelFolderError("Unknown model format. Load with the version that saved it.")
    if (
        any(
            key not in state
            for key in ("method", "threshold", "threshold_tuned", "settings", "config")
        )
        or not (folder / "taxonomy.tsv").is_file()
    ):
        raise ModelFolderError(
            "Missing model metadata or taxonomy. Restore the complete saved folder."
        )
    method = get_method(state["method"])
    if cls is not Classifier and not issubclass(method, cls):
        raise ModelFolderError(
            f"{folder} holds a {method.__name__} model, not a {cls.__name__}. Load it with "
            f"{method.__name__}.load or hmlc.load."
        )
    taxonomy = Taxonomy.from_tsv(folder / "taxonomy.tsv")
    if (
        state["format"] == FORMAT_VERSION
        and state.get("taxonomy_fingerprint") != taxonomy.fingerprint
    ):
        raise ModelFolderError(
            "Taxonomy or class order changed. Restore the original folder, then use add_node."
        )
    if "config" not in state or not isinstance(state["config"], dict):
        raise ModelFolderError("Missing resolved configuration. Restore the original saved model.")
    if state["format"] == 1 and "hierarchical-gliclass" in state["method"]:
        required = {
            "model",
            "language",
            "revision",
            "label_children",
            "label_depth",
            "label_words",
            "bottom_up",
        }
        if not required.issubset(state["config"]):
            raise ModelFolderError(
                "Ambiguous legacy recipe. Restore the original resolved configuration."
            )
    if state["format"] == FORMAT_VERSION and state.get("identity") != _identity(folder, state):
        raise ModelFolderError(
            "Saved configuration, class order or tokenizer changed. Restore the complete model folder."
        )
    config = method.config_class.from_dict(state["config"])
    for key in ("scorer", "encoder"):
        if runtime.get(key) is None:
            runtime.pop(key, None)
        elif not state.get("state", {}).get("custom_" + key):
            raise ModelFolderError(f"This folder does not need a custom {key}. Omit the override.")
    model = method(taxonomy, config=config, **runtime)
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
    model._load_state(folder)
    return model
