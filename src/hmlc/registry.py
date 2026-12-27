# registry.py
"""The registry of methods: what each one needs, and where its class lives.

``hmlc.catalogue`` describes every method of the paper. Classes are imported only when a method
is asked for, so that ``import hmlc`` stays fast and does not import ``torch`` or an optional
extra. Research names of the methods (``hgli``, ``cond``, ``qwen_rag``, ...) work as aliases.

Example:
    ```python
    import hmlc

    print(hmlc.list_methods())                        # the table, as `hmlc methods` prints it
    model = hmlc.load_model("label-prior", taxonomy)  # a method, by its name
    model = hmlc.load_model("my-model/")              # a saved model, by its folder
    Hydra = hmlc.get_method("hydra")                  # the class of a method
    ```
"""

from __future__ import annotations

import functools
import os
import warnings
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, overload

from hmlc.catalogue import CATALOGUE, MethodInfo
from hmlc.errors import (
    ConfigError,
    HMLCWarning,
    MethodNotAvailableError,
    ModelFolderError,
    did_you_mean,
)
from hmlc.recommended import RECOMMENDED

if TYPE_CHECKING:
    import pandas as pd

    from hmlc.methods.base import Classifier
    from hmlc.taxonomy import Taxonomy

VARIANT_NAMES = frozenset(
    {
        "hgli_bu",
        "hgli_new",
        "hgli_base",
        "hgli_edge",
        "gliclass_base",
        "gliclass_edge",
        "mistral",
        "hydra_base",
        "hydra_large",
        "matchxml_learned",
    }
)
"""Research names of variants of a method. They select the method, not the settings of the variant."""
LOAD_OPTIONS = ("device", "precision", "inference_batch_size", "scorer", "encoder", "progress")
"""What can be chosen when a saved model is loaded; everything else is stored in its folder."""

# =============================================================================
# Lookup
# =============================================================================


@functools.cache
def _aliases() -> dict[str, MethodInfo]:
    return {
        key: m
        for m in CATALOGUE
        for key in (m.name, m.cls, m.cls.lower(), *m.aliases, m.name.replace("-", "_"))
    }


def method_info(name: str) -> MethodInfo:
    """The entry of a method, by registry name, class name or research name.

    Raises:
        MethodNotAvailableError: For an unknown name.
    """
    aliases = _aliases()
    if name in aliases:
        return aliases[name]
    names = [m.name for m in CATALOGUE]
    raise MethodNotAvailableError(
        f"unknown method {name!r}.{did_you_mean(name, names)} `hmlc methods` lists them all."
    )


def get_method(name: str) -> type[Classifier]:
    """The class of a method, imported on first use.

    A research name of a variant, such as ``hgli_edge``, selects the method with its default
    settings and warns, because the name promises the variant.

    Raises:
        MethodNotAvailableError: For an unknown or planned method.
    """
    info = method_info(name)
    if name in VARIANT_NAMES:
        warnings.warn(
            f"{name!r} is the research name of a variant of {info.name}. It selects the method "
            "with its default settings, not the variant. Pass the settings of the variant as "
            f"keywords to hmlc.load_model({info.name!r}, taxonomy, ...).",
            HMLCWarning,
            stacklevel=3,
        )
    return info.load()


def load_model(
    name_or_path: str | Path, taxonomy: Taxonomy | str | Path | None = None, **settings: Any
) -> Classifier:
    """Load a model: a method by its name, or a saved model by its folder.

    ```python
    model = hmlc.load_model("hierarchical-gliclass", taxonomy)  # a method, for your taxonomy
    model = hmlc.load_model("my-model/")                        # a model you saved
    ```

    A method needs the taxonomy it works on. Pretrained weights are downloaded when the model
    first needs them, not here. A saved model brings its taxonomy, its settings and its
    threshold. With a taxonomy the first argument is read as a method, without one as a folder.

    Args:
        name_or_path: The name of a method, as ``hmlc.list_methods()`` shows it, or the folder
            that ``model.save`` wrote.
        taxonomy: The taxonomy of a method, or the path of its file. Leave it out for a saved
            model.
        **settings: For a method, its settings and runtime choices, such as ``model="edge"`` or
            ``device="cpu"``. For a saved model, the runtime choices of ``Classifier.load``.

    Returns:
        The model.

    Raises:
        ConfigError: For a method without a taxonomy, a saved model with a taxonomy or with
            settings, or a first argument that is neither a name nor a path.
        MethodNotAvailableError: For an unknown method.
        ModelFolderError: For a folder that holds no saved model.
    """
    from hmlc.methods.persistence import model_metadata

    if not isinstance(name_or_path, (str, os.PathLike)):
        raise ConfigError(
            "load_model takes the name of a method or the folder of a saved model, not an "
            f"object of type {type(name_or_path).__name__}."
        )
    name = str(name_or_path)
    path = Path(name_or_path).expanduser()
    is_method = name in _aliases()
    is_saved = path.is_dir() and model_metadata(path).is_file()
    if taxonomy is not None:
        if is_saved and not is_method:
            raise ConfigError(
                f"{path} is a saved model, which brings its own taxonomy. Load it with "
                f"hmlc.load_model({name!r}), without a taxonomy."
            )
        if is_saved:
            warnings.warn(
                f"{name!r} is a method and also the folder of a saved model here. A taxonomy was "
                f"given, so this is a new {method_info(name).cls}. To load the saved model, call "
                f"hmlc.load_model({name!r}) without a taxonomy.",
                HMLCWarning,
                stacklevel=2,
            )
        return create(name, taxonomy, **settings)
    if is_method and not is_saved:
        raise ConfigError(
            f"{name!r} is a method and needs the taxonomy it works on: "
            f"hmlc.load_model({name!r}, taxonomy). A saved model is loaded by its folder alone."
        )
    if not path.exists():
        names = [m.name for m in CATALOGUE]
        raise ModelFolderError(
            f"{name} is neither the folder of a saved model nor a method."
            f"{did_you_mean(name, names)} A method also needs its taxonomy: "
            "hmlc.load_model(name, taxonomy). `hmlc methods` lists the methods."
        )
    unknown = sorted(set(settings) - set(LOAD_OPTIONS))
    if unknown:
        raise ConfigError(
            f"A saved model keeps its settings, so {', '.join(unknown)} cannot be given to "
            f"load_model({name!r}). Only {', '.join(LOAD_OPTIONS)} can be chosen when loading."
        )
    from hmlc.methods.base import load

    return load(path, **settings)


def create(name: str, taxonomy: Taxonomy | str | Path, **kwargs: Any) -> Classifier:
    """A new model of a method; the earlier name of ``load_model(name, taxonomy)``."""
    return get_method(name)(taxonomy, **kwargs)


def recommended(taxonomy: Taxonomy | str | Path, **kwargs: Any) -> Classifier:
    """A new model of the recommended method (``RECOMMENDED``) with its recommended preset.

    Args:
        taxonomy: The taxonomy.
        **kwargs: Settings and runtime choices, as for the method's class.
    """
    kwargs.setdefault("preset", RECOMMENDED.preset)
    return get_method(RECOMMENDED.method)(taxonomy, **kwargs)


def methods(*, available_only: bool = False, family: str | None = None) -> MethodTable:
    """The methods of the catalogue, as a table that prints itself.

    Args:
        available_only: Leave out planned methods.
        family: Keep one family, such as ``"zero-shot"``.

    Raises:
        ConfigError: For a family that no method belongs to.
    """
    families = sorted({m.family for m in CATALOGUE})
    if family is not None and family not in families:
        raise ConfigError(
            f"unknown family {family!r}.{did_you_mean(family, families)} "
            f"The families are {', '.join(families)}."
        )
    rows = [
        m
        for m in CATALOGUE
        if (not available_only or m.status == "available")
        and (family is None or m.family == family)
    ]
    return MethodTable(rows)


# =============================================================================
# MethodTable
# =============================================================================


class MethodTable(Sequence[MethodInfo]):
    """A list of ``MethodInfo`` that prints as a table and converts to pandas."""

    def __init__(self, rows: Sequence[MethodInfo]):
        self._rows = tuple(rows)

    def __len__(self) -> int:
        return len(self._rows)

    @overload
    def __getitem__(self, key: int) -> MethodInfo: ...

    @overload
    def __getitem__(self, key: slice) -> MethodTable: ...

    def __getitem__(self, key: int | slice) -> MethodInfo | MethodTable:
        if isinstance(key, slice):
            return MethodTable(self._rows[key])
        return self._rows[key]

    def __iter__(self) -> Iterator[MethodInfo]:
        return iter(self._rows)

    def to_frame(self) -> pd.DataFrame:
        """One row per method with every field of ``MethodInfo``."""
        import pandas as pd

        return pd.DataFrame(
            [{**m.__dict__, "recommended": m.name == RECOMMENDED.method} for m in self._rows]
        )

    def __repr__(self) -> str:
        header = ("method", "family", "kind", "GPU", "new nodes", "extra", "status")
        rows = [
            (
                m.name + (" *" if m.name == RECOMMENDED.method else ""),
                m.family,
                m.kind,
                m.gpu,
                "yes" if m.new_nodes else "no",
                ", ".join(m.extras)
                or ("own environment" if m.implementation == "external" else "-"),
                m.status,
            )
            for m in self._rows
        ]
        widths = [max(len(r[k]) for r in [header, *rows]) for k in range(len(header))]
        lines = ["  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in [header, *rows]]
        lines.insert(1, "  ".join("-" * w for w in widths))
        lines.append("")
        lines.append(f"* {RECOMMENDED.note}")
        return "\n".join(lines)
