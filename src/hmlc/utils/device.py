# utils/device.py
"""The device and the precision a model runs with.

``torch`` is imported only when a choice is made, so that ``import hmlc`` stays fast.
"""

from __future__ import annotations

from typing import Any

from hmlc.errors import ConfigError

# =============================================================================
# Device and precision
# =============================================================================


def resolve_device(device: str = "auto") -> str:
    """The device for ``"auto"``: the first GPU if there is one, else the CPU.

    Apple's ``"mps"`` is used only when asked for, since not every model runs well on it.

    Raises:
        ConfigError: For a CUDA or MPS device that this machine does not have.
    """
    if device == "cpu":
        return device
    import torch

    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    missing = (device.startswith("cuda") and not torch.cuda.is_available()) or (
        device == "mps" and not torch.backends.mps.is_available()
    )
    if missing:
        kind = "CUDA" if device.startswith("cuda") else "MPS"
        raise ConfigError(
            f"device {device!r} was requested, but torch finds no {kind} device on this "
            "machine. Use device='auto' or 'cpu'."
        )
    return device


def torch_dtype(precision: str) -> Any:
    """The torch dtype of a precision name: ``"bf16"``, ``"fp16"`` or ``"fp32"``."""
    import torch

    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]


def autocast(device: str, precision: str) -> Any:
    """Mixed precision for a block of inference or training code; nothing for ``"fp32"``."""
    import torch

    kind = device.split(":")[0]
    return torch.autocast(kind, dtype=torch_dtype(precision), enabled=precision != "fp32")
