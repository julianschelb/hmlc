# methods/levelwise/__init__.py
"""Level-wise classifiers: one shared encoder and one head per taxonomy level.

Exports:

- ``Hydra``, ``HydraConfig``: HYDRA (Karl and Scherp 2025).
"""

from hmlc.methods.levelwise.hydra import Hydra, HydraConfig

__all__ = ["Hydra", "HydraConfig"]
