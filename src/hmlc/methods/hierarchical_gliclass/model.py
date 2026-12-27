# methods/hierarchical_gliclass/model.py
"""The hierarchical GLiClass: GLiClass fine-tuned on the decisions of a top-down walk.

GLiClass encodes a document together with a list of label texts in one pass and returns one
probability per label. The hierarchical GLiClass keeps its architecture and trains it on the
decisions of a walk through the taxonomy, so that one model scores nodes with many, few and no
training documents:

- **Label texts:** the path of a node; an inner node lists names of its descendants
  (``label_texts.py``).
- **Training:** an item pairs a document with the children of one node; binary cross-entropy over
  the children (``items.py``, ``losses.py``, ``training.py``).
- **Inference:** the walk; a node scores the product of the decisions along its path, optionally
  after a bottom-up flow of evidence (``walk.py``, ``decoding.py``, ``extensions.py``).
- **Tuning:** the walk settings and the threshold on development documents, by replay
  (``tuning.py``).

Example:
    ```python
    from hmlc import HierarchicalGLiClass, load_example

    data = load_example()
    model = HierarchicalGLiClass(data.taxonomy, model="edge").finetune(data.train, dev=data.dev)
    print(model.predict(["Black holes bend the light of the stars behind them."])[0])
    ```
"""

from __future__ import annotations

import logging
import random
import shutil
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from hmlc.backbones.embedder import NodeVectors
from hmlc.callbacks import notify
from hmlc.corpus import Corpus
from hmlc.errors import ConfigError, ModelFolderError, NotFittedError
from hmlc.inference import Decision
from hmlc.methods.hierarchical_gliclass.config import PRESETS, HGLiClassConfig
from hmlc.methods.hierarchical_gliclass.decoding import (
    average,
    combine_direct,
    expected_hf1,
    per_doc_norm,
    relative,
    top_list,
)
from hmlc.methods.hierarchical_gliclass.extensions import (
    children_decisions,
    direct_scores,
    entry_decisions,
    teacher_forced_nodes,
)
from hmlc.methods.hierarchical_gliclass.items import Sampler
from hmlc.methods.hierarchical_gliclass.label_texts import LabelTexts
from hmlc.methods.hierarchical_gliclass.losses import Loss, prior_logits
from hmlc.methods.hierarchical_gliclass.training import check_restart, train
from hmlc.methods.hierarchical_gliclass.tree import ChunkTree
from hmlc.methods.hierarchical_gliclass.tuning import setting_grid, tune
from hmlc.methods.hierarchical_gliclass.walk import Decisions, Scorer, replay
from hmlc.methods.hierarchical_gliclass.walker import GLiClassWalker
from hmlc.registry import method_info
from hmlc.taxonomy import Taxonomy

if TYPE_CHECKING:
    from hmlc.methods.hierarchical_gliclass.ensemble import HierarchicalGLiClassEnsemble

logger = logging.getLogger("hmlc")

ENCODER_BATCH = 16
"""Documents per batch of the dense encoder, as in the research caches."""
ENCODER_BATCH_TOKENS = 16384
"""Tokens per batch of the dense encoder."""

Views = tuple[list[list[Decisions]], list[dict[str, float]] | None, float]
"""Per walk the decisions of every document, the direct scores if any, and passes per document."""

# =============================================================================
# HierarchicalGLiClass
# =============================================================================


class HierarchicalGLiClass(GLiClassWalker):
    """GLiClass fine-tuned on the walk through the taxonomy; the recommended method.

    Without training documents, ``finetune(dev=dev)`` tunes the pretrained model as a zero-shot
    classifier with children-aware label texts.

    Args:
        taxonomy: The taxonomy.
        config: An ``HGLiClassConfig``; by default the ``"recommended"`` preset.
        scorer: A decision model to use instead of loading GLiClass (for tests and research).
        encoder: A dense encoder to use instead of loading bge-m3.
        loss: A training loss ``(logits, targets, mask) -> loss``.
        sampler: A deterministic function of gold labels, tree, config and the supplied random stream.
        checkpoint: Optional restart file written at each completed optimiser update.
        resume: Restore a matching interrupted run from the checkpoint.
        decode: Optional function of tree, decisions and inference setting returning node scores.
        **kwargs: A ``preset``, runtime choices and settings, as for every ``Classifier``.
    """

    info = method_info("hierarchical-gliclass")
    config_class = HGLiClassConfig
    presets = PRESETS
    default_preset = "recommended"
    tunable: ClassVar[frozenset[str]] = frozenset(
        {
            "expand_thresholds",
            "max_children",
            "per_doc_norm",
            "bottom_up",
            "entry_points",
            "direct",
            "direct_weights",
            "walks",
            "decoder",
            "decoder_grid",
            "dev_max",
        }
    )
    summary_fields: ClassVar[tuple[str, ...]] = (
        "model",
        "label_children",
        "label_depth",
        "bottom_up",
    )
    uses_callbacks = True
    accepts_partial_labels = True
    config: HGLiClassConfig

    def __init__(
        self,
        taxonomy: Taxonomy,
        config: HGLiClassConfig | None = None,
        *,
        scorer: Scorer | None = None,
        encoder: Any = None,
        loss: Loss | None = None,
        sampler: Sampler | None = None,
        checkpoint: str | Path | None = None,
        resume: bool = False,
        decode: Callable[[ChunkTree, Decisions, Mapping[str, Any]], dict[str, float]] | None = None,
        **kwargs: Any,
    ):
        super().__init__(taxonomy, config, scorer=scorer, **kwargs)
        if self.config.message and scorer is not None:
            raise ConfigError("Message adapters require the built-in GLiClass backbone.")
        if sampler is not None and not callable(sampler):
            raise ConfigError("Pass a callable training sampler.")
        self._encoder = encoder
        self._requires_encoder = encoder is not None
        self._sampler = sampler
        self._checkpoint = Path(checkpoint) if checkpoint else None
        self._resume = resume
        if resume and not checkpoint:
            raise ConfigError("Pass checkpoint=... to resume training.")
        self._loss = loss
        self._decoder = decode
        self._trained = False
        self._training = False
        self._node_vectors = NodeVectors()
        self.budget: dict[str, Any] = {}

    # ---------- Backbones ----------

    @property
    def encoder(self) -> Any:
        """The dense encoder for relevance, entry points and the direct score, loaded on first use."""
        if self._encoder is None:
            if self._requires_encoder:
                raise ConfigError(
                    "This model needs its custom encoder. Pass it when loading: hmlc.load_model(folder, encoder=...)."
                )
            from hmlc.backbones.embedder import DenseEncoder

            c = self.config
            self._encoder = DenseEncoder(
                c.embedder,
                c.embedder_revision,
                device=self.runtime.resolved_device(),
                precision=self.runtime.precision_for("fp16"),
                batch_size=ENCODER_BATCH,
                max_tokens=c.embedder_max_tokens,
                max_batch_tokens=ENCODER_BATCH_TOKENS,
            )
        return self._encoder

    def _label_texts(self) -> LabelTexts:
        c = self.config
        labels = LabelTexts(self.taxonomy, c.label_children, c.label_depth, c.label_words)
        if c.needs_embeddings:
            labels.set_node_vectors(
                self.taxonomy.nodes, self._node_vectors.matrix(self.taxonomy, self.encoder)
            )
        return labels

    def _structures_key(self) -> tuple[Any, ...]:
        return (*super()._structures_key(), self.config.needs_embeddings)

    def _document_labels(self, keys: Sequence[str], texts: Sequence[str]) -> LabelTexts:
        """The label texts for these documents, with their similarities to the nodes if needed."""
        _, _, labels = self._structures()
        if not self.config.needs_embeddings:
            return labels
        return labels.for_documents(keys, self.encoder.encode(texts))

    # ---------- Views and decoding ----------

    def _views(
        self,
        keys: Sequence[str],
        texts: Sequence[str],
        setting: Mapping[str, Any] | None = None,
        *,
        capture: list[LabelTexts] | None = None,
    ) -> Views:
        """The decisions of the walks and the extra views; the loosest walk unless ``setting``.

        Args:
            keys: The document ids.
            texts: Their texts.
            setting: Walk with this expand threshold and child limit. ``None`` walks with the
                loosest values of the grids, whose decisions every stricter setting can replay.
            capture: A list that receives the label texts the walk used, for a trace.

        Returns:
            Per walk the decisions of every document, the direct scores if the config asks for
            them, and the passes per document of the first walk.
        """
        scorer, tree, _ = self._structures()
        c = self.config
        labels = self._document_labels(keys, texts)
        if capture is not None:
            capture.append(labels)
        if setting is None:
            t, k = min(c.expand_thresholds), max(c.max_children)
        else:
            t, k = setting["expand_threshold"], setting["max_children"]
        walks = []
        passes_per_doc = 0.0
        for r in range(c.walks):
            decisions, passes = self._walk(
                labels, keys, texts, t, k, walk_index=r if c.walks > 1 else None
            )
            passes_per_doc = passes_per_doc or passes  # the first walk's count, as the pilot
            if c.entry_points:
                decisions, _ = entry_decisions(
                    scorer, tree, labels, keys, texts, decisions, c.entry_points
                )
            walks.append(decisions)
        direct = direct_scores(scorer, tree, labels, keys, texts, c.direct) if c.direct else None
        return walks, direct, passes_per_doc

    def _decode(
        self,
        tree: ChunkTree,
        walks: Sequence[Sequence[Decisions]],
        direct: Sequence[Mapping[str, float]] | None,
        j: int,
        setting: Mapping[str, Any],
    ) -> dict[str, float]:
        """The node scores of document ``j`` under a setting."""
        c = self.config
        t, k, lam = setting["expand_threshold"], setting["max_children"], setting["bottom_up"]
        per_walk = []
        for decisions in walks:
            if self._decoder is not None:
                per_walk.append(self._decoder(tree, decisions[j], setting))
            elif c.decoder == "relative":
                per_walk.append(relative(tree, decisions[j], t, k, lam, setting["rho"]))
            elif c.decoder == "expected_hf1":
                per_walk.append(expected_hf1(tree, decisions[j], t, k, lam, setting["alpha"]))
            else:
                per_walk.append(replay(tree, decisions[j], t, k, lam))
        scores = per_walk[0] if len(per_walk) == 1 else average(per_walk)
        if direct is not None:
            scores = combine_direct(tree, scores, direct[j], setting["beta"])
        return scores

    def _setting_grid(self) -> Iterator[dict[str, Any]]:
        c = self.config
        if c.direct:
            return setting_grid(
                c.expand_thresholds, c.max_children, c.bottom_up, ("beta", c.direct_weights)
            )
        if c.decoder != "walk":
            name = "rho" if c.decoder == "relative" else "alpha"
            return setting_grid(
                c.expand_thresholds,
                c.max_children,
                c.bottom_up,
                (name, c.decoder_values),
                bottom_up_innermost=True,
            )
        return setting_grid(c.expand_thresholds, c.max_children, c.bottom_up)

    def _default_setting(self) -> dict[str, Any]:
        """The setting before tuning: 0.1 as expand threshold if offered, the largest child limit,
        and the first value of every other grid."""
        c = self.config
        expand_threshold, max_children = self._untuned_walk()
        setting: dict[str, Any] = {
            "expand_threshold": expand_threshold,
            "max_children": max_children,
            "bottom_up": c.bottom_up[0],
            "per_doc_norm": False,
        }
        if c.direct:
            setting["beta"] = c.direct_weights[0]
        elif c.decoder != "walk":
            setting["rho" if c.decoder == "relative" else "alpha"] = c.decoder_values[0]
        return setting

    def _walks_directly(self, setting: Mapping[str, Any]) -> bool:
        """Whether a walk with the tuned (t, k) gives the same scores as replaying the loosest walk."""
        c = self.config
        return (
            self._decoder is None
            and not setting["bottom_up"]
            and c.decoder == "walk"
            and c.walks == 1
            and not c.entry_points
            and not c.direct
        )

    # ---------- Hooks ----------

    def _tune(self, dev: Corpus) -> Mapping[str, Any]:
        _, tree, _ = self._structures()
        walks, direct, passes_per_doc = self._views(dev.ids, dev.texts)
        tuned = tune(
            dev.ids,
            dev.gold(),
            tree.parent,
            lambda j, s: self._decode(tree, walks, direct, j, s),
            self._setting_grid(),
            per_doc=self.config.per_doc_norm,
        )
        return {
            **tuned.setting,
            "dev_hf1": tuned.dev_hf1,
            "passes_per_doc": round(passes_per_doc, 2),
        }

    def _score(self, corpus: Corpus, *, top: int) -> list[dict[str, float]]:
        return self._predict_rows(corpus, top=top, trace=False)[0]

    def _predict_rows(
        self, corpus: Corpus, *, top: int, trace: bool
    ) -> tuple[list[dict[str, float]], list[Decision]]:
        setting = self.settings if self.threshold_tuned else self._default_setting()
        _, tree, _ = self._structures()
        capture: list[LabelTexts] = []
        walks, direct, _ = self._views(
            corpus.ids,
            corpus.texts,
            setting if self._walks_directly(setting) else None,
            capture=capture if trace else None,
        )
        scores = []
        details = []
        for j in range(len(corpus)):
            # The best nodes by path score; a per-document normalisation rescales them after.
            raw = top_list(self._decode(tree, walks, direct, j, setting), top)
            scores.append(dict(per_doc_norm(raw) if setting["per_doc_norm"] else raw))
            if trace and capture and self._decoder is None:
                # The full record: every scored edge with the label texts the walk used.
                detail = self._decision(corpus[j], capture[0], [w[j] for w in walks], setting, raw)
                if direct is not None:
                    detail = replace(detail, direct=tuple(direct[j].items()))
                details.append(detail)
            elif trace or setting["per_doc_norm"]:
                # No edges to record (a custom decoder, an ensemble or no trace); the scores
                # before normalisation are kept, since candidates show them as raw scores.
                rule = "Custom decoder." if self._decoder else self.info.summary
                details.append(Decision(tuple(raw), rule=rule))
        return scores, details

    def _before_training(self) -> None:
        check_restart(self._checkpoint, self._resume, self._sampler, self._loss)

    def _train(self, train_set: Corpus, dev: Corpus | None, callbacks: Sequence[Any]) -> None:
        self._training = True
        try:
            self._train_decisions(train_set, dev, callbacks)
        finally:
            self._training = False
        self._trained = True

    def _train_decisions(
        self, train_set: Corpus, dev: Corpus | None, callbacks: Sequence[Any]
    ) -> None:
        """Fine-tune the decision model, with the seeding of the research code."""
        import torch

        c = self.config
        devices = range(torch.cuda.device_count()) if torch.cuda.is_available() else []
        # The caller's random state is restored afterwards; inside, the seeding follows the
        # research code.
        from hmlc.training.restart import preserve_random_state

        with preserve_random_state(), torch.random.fork_rng(devices=devices):
            torch.manual_seed(c.seed)
            rng = random.Random(c.seed)
            scorer = self.scorer  # loaded right after the seed, as in the research code
            with torch.random.fork_rng(devices=devices):  # loading bge-m3 must not shift it
                _, tree, _ = self._structures()
                labels = self._document_labels(train_set.ids, train_set.texts)
            gold = list(train_set.gold().values())
            prior = prior_logits(tree.parent, gold) if c.logit_adjustment else None

            def on_epoch_end(epoch: int, record: dict[str, Any]) -> bool:
                if c.eval_every_epoch and dev is not None:
                    record["dev_hf1"] = self._tune(dev)["dev_hf1"]
                    scorer.model.train()
                return notify(callbacks, self, epoch, record)

            self.history, self.budget = train(
                scorer,
                tree,
                labels,
                gold,
                train_set.texts,
                train_set.ids,
                c,
                rng,
                prior=prior,
                depths=tuple(getattr(d, "observed_depth", None) for d in train_set),
                sampler=self._sampler,
                checkpoint=self._checkpoint,
                resume=self._resume,
                loss=self._loss,
                show_progress=self.runtime.progress,
                on_epoch_end=on_epoch_end,
            )

    # ---------- Research helpers ----------

    def decisions(self, docs: Any, *, teacher_forced: bool = False) -> list[Decisions]:
        """The decisions of the loosest walk, or the teacher-forced decisions among the children of
        the root and of every gold node (which needs labelled documents)."""
        from hmlc.inputs import as_corpus

        corpus = as_corpus(docs, taxonomy=self.taxonomy, labelled=teacher_forced)
        self._check_trained()
        if teacher_forced and self.config.message:
            raise ConfigError(
                "Message adapters need the actual visited parent. Use an ordinary walk."
            )
        if not teacher_forced:
            return self._views(corpus.ids, corpus.texts)[0][0]
        scorer, tree, _ = self._structures()
        labels = self._document_labels(corpus.ids, corpus.texts)
        wanted = [teacher_forced_nodes(tree, gold) for gold in corpus.gold().values()]
        return children_decisions(scorer, tree, labels, corpus.ids, corpus.texts, wanted)

    @classmethod
    def ensemble(
        cls, models: Sequence[HierarchicalGLiClass], **kwargs: Any
    ) -> HierarchicalGLiClassEnsemble:
        """Average the path scores of several models (pilot variant K2); tune it with ``tune_threshold(dev)``.

        Raises:
            ConfigError: Without models.
        """
        # Imported here: the ensemble module builds on this one.
        from hmlc.methods.hierarchical_gliclass.ensemble import HierarchicalGLiClassEnsemble

        if not models:
            raise ConfigError("an ensemble needs at least one model.")
        return HierarchicalGLiClassEnsemble(
            models[0].taxonomy, models[0].config, members=models, **kwargs
        )

    # ---------- Persistence ----------

    def _state(self) -> dict[str, Any]:
        return {
            **super()._state(),
            "custom_encoder": self._requires_encoder,
            "trained": self._trained,
            "budget": self.budget,
        }

    def _set_state(self, state: Mapping[str, Any]) -> None:
        super()._set_state(state)
        self._requires_encoder = self._requires_encoder or bool(state.get("custom_encoder"))
        self._trained = bool(state.get("trained"))
        self.budget = dict(state.get("budget") or {})

    def _save_state(self, folder: Path) -> None:
        if self._training:
            raise NotFittedError(
                "A model cannot be saved while it trains: the folder would hold no trained "
                "weights. Save it after finetune, or pass checkpoint=... for restart points."
            )
        if self._decoder is not None:
            raise ConfigError(
                "Custom decoders cannot be saved. Save a model with a built-in decoder."
            )
        if self._trained:
            if self._requires_scorer and not hasattr(self._scorer, "save"):
                raise ConfigError(
                    "A trained custom scorer must implement save(folder) with compatible weights."
                )
            if self._scorer is None and self._weights is not None:
                shutil.copytree(self._weights, folder / "model")  # not loaded: copy the files
            else:
                self.scorer.save(folder / "model")
        self._node_vectors.save(folder)

    def _load_state(self, folder: Path) -> None:
        if self._trained:
            # An absolute path: the weights load on first use, wherever the process is then.
            self._weights = folder.resolve() / "model"
            if self.config.message and not (self._weights / "message.pt").is_file():
                raise ModelFolderError(
                    "Missing message adapter. Restore the complete model folder."
                )
            if not (self._weights / "config.json").is_file() or not any(
                p.is_file()
                for pat in ("*.safetensors", "pytorch_model*.bin")
                for p in self._weights.glob(pat)
            ):
                raise ModelFolderError(
                    "Missing trained GLiClass weights. Restore the complete model folder."
                )
        self._node_vectors = NodeVectors.load(folder)
