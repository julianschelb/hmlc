# training/restart.py
"""Atomic restart points for a deterministic training stream.

A checkpoint belongs to a run identified by a digest of the ordered input, taxonomy, resolved
settings and sampling plan. It stores no raw documents. Only publish after both optimiser and
scheduler have advanced. A failure during the following group leaves the restart point intact.
"""

from __future__ import annotations

import os
import random
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from shelver.errors import ConfigError


@contextmanager
def preserve_random_state() -> Iterator[None]:
    """Isolate a resumed Python random stream from the calling application."""
    previous = random.getstate()
    try:
        yield
    finally:
        random.setstate(previous)


@dataclass(frozen=True)
class Restart:
    """Save and restore all state at an optimiser boundary for a matching run."""

    path: Path
    identity: str

    def save(self, model: Any, optimizer: Any, scheduler: Any, **progress: Any) -> None:
        """Write to a sibling file and replace the old snapshot atomically."""
        import torch

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self.path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                torch.save(
                    dict(
                        identity=self.identity,
                        model=model.state_dict(),
                        optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(),
                        torch_rng=torch.get_rng_state(),
                        python_rng=random.getstate(),
                        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                        progress=progress,
                    ),
                    stream,
                )
                stream.flush()
                os.fsync(stream.fileno())
                temporary.replace(self.path)
            finally:
                temporary.unlink(missing_ok=True)

    def restore(self, model: Any, optimizer: Any, scheduler: Any) -> dict[str, Any]:
        """Restore weights, optimiser, schedule, random streams and training counters."""
        import torch

        if not self.path.is_file():
            raise ConfigError("Missing checkpoint. Choose a completed update to resume.")
        state = torch.load(self.path, map_location="cpu", weights_only=True)
        if state.get("identity") != self.identity:
            raise ConfigError("Checkpoint does not match the data or settings. Start a new run.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["torch_rng"])
        random.setstate(state["python_rng"])
        if state["cuda"]:
            torch.cuda.set_rng_state_all(state["cuda"])
        return dict(state["progress"])
