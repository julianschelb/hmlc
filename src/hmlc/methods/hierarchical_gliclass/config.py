# methods/hierarchical_gliclass/config.py
"""The settings of the hierarchical GLiClass and its presets.

The dataclass defaults retain the original capped recipe (``hmc/methods/hgli/hgli.py``). Every variant
of the architecture pilot (``hmc/methods/hgli/pilot.py``, ``explore/i31_decode.py``) is a setting:

| Pilot variant | Setting |
|---|---|
| static children, 20 words (the main runs) | ``label_children="static", label_depth=1, label_words=20`` |
| A1, A2: children chosen by relevance | ``label_children="relevance"``, with ``label_depth=2, label_words=40`` for A2 |
| A0, K1: random children, walks averaged | ``label_children="random", walks=5`` |
| C: rank loss | ``rank_weight=1.0`` |
| D: logit adjustment | ``logit_adjustment=0.5`` or ``1.0`` |
| bottom-up flow | ``bottom_up=(0.6, 0.8, 1.0)`` |
| H+: entry points | ``entry_points=20`` |
| J: direct score | ``direct=48`` |
| E, G: decoders | ``decoder="relative"`` or ``"expected_hf1"`` |
| K2: model ensemble | ``HierarchicalGLiClass.ensemble([...])`` |

The backbone, the walk and the tuning grid are the settings of ``WalkConfig``, which zero-shot
GLiClass shares. The classifier selects the uncapped, masked ``paper-full-v1`` preset by default.
Constructing the config explicitly retains the historical defaults.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from hmlc.backbones.embedder import BGE_M3
from hmlc.errors import ConfigError
from hmlc.methods.hierarchical_gliclass.walker import WalkConfig

BOTTOM_UP = (0.6, 0.8, 1.0)
"""The grid of the bottom-up weight lambda in the paper."""

# =============================================================================
# Config
# =============================================================================


@dataclass(frozen=True, kw_only=True)
class HGLiClassConfig(WalkConfig):
    """Settings of the hierarchical GLiClass. The dataclass preserves the original recipe."""

    # ---------- Label texts ----------

    label_children: str = "static"
    """What follows the path of an inner node in its label text: ``"none"``, ``"static"`` (the
    children in id order), ``"relevance"`` (the descendants most similar to the document) or
    ``"random"`` (a random order per document and walk). ``"names"`` uses the bare node name
    instead of the path, for the matched flat control."""
    label_depth: int = 1
    """Descendants listed in a label text: 1 for children, 2 for children and grandchildren."""
    label_words: int = 20
    """The most words of descendant names in a label text."""
    embedder: str = BGE_M3[0]
    """The encoder for relevance, entry points and the direct score."""
    embedder_revision: str | None = BGE_M3[1]
    """Its revision."""
    embedder_max_tokens: int = 512
    """Document tokens the encoder reads."""

    # ---------- Training ----------

    lr: float = 1e-5
    """Peak learning rate of AdamW, for all parameters."""
    weight_decay: float = 0.01
    """Weight decay of AdamW."""
    batch_size: int = 4
    """Training items per batch."""
    grad_accum: int = 2
    """Batches per optimiser step."""
    warmup: float = 0.06
    """Share of the steps with a linear warmup. The rate decays linearly to 0 from the first step,
    as in the research code, so the warmup reaches about ``(1 - warmup) * lr``."""
    max_grad_norm: float = 1.0
    """Gradient clipping."""
    epochs: int | None = None
    """Training epochs; ``None`` gives 3 epochs up to ``small_data`` training documents and 1
    above."""
    small_data: int = 2000
    """Up to this many training documents, every item is used in every epoch; above it, an epoch
    has at most ``max_items`` items."""
    message: str | None = None
    """Experimental: ``"parent"`` or ``"local"`` adds a small trained adapter to the decision
    model (``hmlc.experimental.messages``). Both need ``label_children="static"`` and no
    relevance, entry points or direct score."""
    mask_loss: bool = False
    """Leave children without any training document out of the loss. They get no target, so the
    model is not taught to reject them, and they are still scored at inference."""
    mask_parents: bool = False
    """Draw wrong branches only among inner nodes that have training documents."""
    max_items: int = 400_000
    """The most items of an epoch above ``small_data`` documents; 0 keeps every item."""
    negatives: int = 2
    """Wrong branches per document: inner children of gold nodes that are not gold, drawn at random."""
    rank_weight: float = 0.0
    """Weight of a pairwise loss that ranks gold children above their siblings (pilot variant C)."""
    logit_adjustment: float = 0.0
    """tau of the logit adjustment in training, logit + tau * log prior(node | parent) (variant D)."""
    eval_every_epoch: bool = False
    """Log the dev hF1 after every epoch (costs one development walk per epoch; the model is
    always the last epoch's)."""

    # ---------- Extra views and decoders ----------

    bottom_up: tuple[float, ...] = (0.0,)
    """The grid of the bottom-up weight lambda; ``(0.0,)`` switches the flow off."""
    entry_points: int = 0
    """Entry points of the walk: the nodes of level 2 and deeper most similar to the document
    have their ancestors' children scored as well (variant H+; the pilot used 20)."""
    direct: int = 0
    """Nodes scored directly in one flat pass, by similarity to the document (variant J; the pilot
    used 48)."""
    direct_weights: tuple[float, ...] = (0.5, 0.8, 1.0)
    """The grid of the weight beta of the direct score."""
    walks: int = 1
    """Walks with random children averaged (variant K1); needs ``label_children="random"``."""
    decoder: str = "walk"
    """``"walk"``, ``"relative"`` (a child near the best sibling is raised to it; E) or
    ``"expected_hf1"`` (the node set with the best expected hF1; G)."""
    decoder_grid: tuple[float, ...] = ()
    """The grid of rho (relative) or alpha (expected_hf1); empty gives the pilot's grid."""

    def validate(self) -> None:
        """Check the label texts, the decoder, the walks, the grids and the epochs."""
        super().validate()
        checks = [
            (
                self.message is None
                or (
                    self.message in {"parent", "local"}
                    and self.label_children == "static"
                    and not self.needs_embeddings
                ),
                f"message must be None, 'parent' or 'local', with label_children='static' and "
                f"without relevance, entry_points and direct, not {self.message!r}",
            ),
            (
                min(self.batch_size, self.grad_accum) > 0 and self.max_items >= 0,
                "batch_size and grad_accum must be positive and max_items must not be "
                f"negative, not {self.batch_size}, {self.grad_accum} and {self.max_items}",
            ),
            (
                self.lr > 0 and self.max_grad_norm > 0 and 0 <= self.warmup <= 1,
                "lr and max_grad_norm must be above 0 and warmup between 0 and 1, not "
                f"{self.lr}, {self.max_grad_norm} and {self.warmup}",
            ),
            (
                self.label_children in ("names", "none", "static", "relevance", "random"),
                "label_children must be names, none, static, relevance or random, not "
                f"{self.label_children!r}",
            ),
            (self.label_depth in (1, 2), f"label_depth must be 1 or 2, not {self.label_depth}"),
            (
                self.decoder in ("walk", "relative", "expected_hf1"),
                f"decoder must be walk, relative or expected_hf1, not {self.decoder!r}",
            ),
            (
                self.walks <= 1 or self.label_children == "random",
                "walks > 1 needs label_children='random'",
            ),
            (
                self.label_words >= 0 and self.negatives >= 0 and self.walks >= 1,
                "label_words and negatives must not be negative and walks must be at least 1",
            ),
            (bool(self.bottom_up), "the bottom_up grid needs a value"),
            (bool(self.direct_weights), "the direct_weights grid needs a value"),
            (
                not (self.direct and self.decoder != "walk"),
                "the direct score works with decoder='walk' only",
            ),
            (
                self.epochs is None or self.epochs >= 1,
                f"epochs must be None or at least 1, not {self.epochs}",
            ),
        ]
        for ok, message in checks:
            if not ok:
                raise ConfigError(f"HGLiClassConfig: {message}.")

    @property
    def needs_embeddings(self) -> bool:
        """Whether the dense encoder is needed (relevance, entry points or the direct score)."""
        return self.label_children == "relevance" or self.entry_points > 0 or self.direct > 0

    @property
    def decoder_values(self) -> tuple[float, ...]:
        """The grid of the decoder's parameter: ``decoder_grid``, or the pilot's grid."""
        if self.decoder_grid:
            return self.decoder_grid
        return {"walk": (), "relative": (0.5, 0.7, 0.9), "expected_hf1": (0.5, 1.0, 2.0)}[
            self.decoder
        ]


# =============================================================================
# Presets
# =============================================================================

_A2 = {"label_children": "relevance", "label_depth": 2, "label_words": 40}

PRESETS: dict[str, dict[str, Any]] = {
    "default": {},
    "paper": {},
    "paper-full-v1": {"max_items": 0, "mask_loss": True, "mask_parents": True},
    "paper-full-v1-bottom-up": {
        "max_items": 0,
        "mask_loss": True,
        "mask_parents": True,
        "bottom_up": BOTTOM_UP,
    },
    "matched-names": {
        "label_children": "names",
        "max_items": 0,
        "mask_loss": True,
        "mask_parents": True,
    },
    "matched-zero-shot": {"max_items": 0, "mask_loss": True, "mask_parents": True},
    "legacy-recommended": {**_A2, "bottom_up": BOTTOM_UP},
    "paper-bottom-up": {"bottom_up": BOTTOM_UP},
    "relevance-1": {"label_children": "relevance", "label_depth": 1, "label_words": 20},
    "relevance-1-bottom-up": {
        "label_children": "relevance",
        "label_depth": 1,
        "label_words": 20,
        "bottom_up": BOTTOM_UP,
    },
    "relevance-2": dict(_A2),
    "relevance-2-bottom-up": {**_A2, "bottom_up": BOTTOM_UP},
    "relevance-2-direct": {**_A2, "direct": 48},
    "relevance-2-entry-points": {**_A2, "entry_points": 20, "bottom_up": BOTTOM_UP},
    "random-walks": {"label_children": "random", "walks": 5, "bottom_up": (0.0, *BOTTOM_UP)},
    "rank-loss": {"rank_weight": 1.0},
    "logit-adjustment": {"logit_adjustment": 0.5},
    "zero-shot": {"label_children": "none"},
}
"""Named settings: the paper's main runs and the variants of the architecture pilot."""

RECOMMENDED_PRESET = "paper-full-v1"
"""The variant behind the preset ``"recommended"`` with static child names and top-down decoding. The earlier A2 choice remains available as "legacy-recommended". ``hmlc.recommended(taxonomy)`` uses this preset."""

PRESETS["recommended"] = dict(PRESETS[RECOMMENDED_PRESET])
