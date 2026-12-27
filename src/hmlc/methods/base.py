# methods/base.py
"""The interface every method shares: finetune, tune_threshold, predict, explain, evaluate, save.

A method subclasses ``Classifier`` and implements a few hooks: ``_score`` (node scores for
documents), and for trained methods ``_train``; ``_tune`` when it tunes more than the threshold;
``_state`` and ``_set_state`` for small state kept in ``hmlc.json``; ``_save_state`` and
``_load_state`` for files, such as weights. The base class does everything else the same way for
every method: converting and validating inputs, holding out a development set, tuning the
threshold, building ``Predictions``, warning about untuned thresholds and about nodes a model
cannot score, and the saved model folder (``hmlc.methods.persistence``).

The life of a model, in the order of the sections of ``Classifier``:

1. **Construction** resolves the config from a preset and keyword settings.
2. **Training:** ``finetune`` converts the inputs, holds out a development set if none is given,
   trains (``_train``) and then calls ``tune_threshold``, which chooses the inference settings and the
   threshold on the development set (``_tune``).
3. **Prediction:** ``predict`` scores documents (``_score``) and attaches the threshold;
   ``explain`` reads one decision from a prediction; ``evaluate`` compares with gold labels.
4. **Persistence:** ``save`` writes a folder and ``load`` builds the model from it.
"""

from __future__ import annotations

import logging
import warnings
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Self

from hmlc.callbacks import check_callbacks
from hmlc.catalogue import MethodInfo
from hmlc.config import Config, Precision, Runtime, check_names, resolve_config
from hmlc.corpus import Corpus
from hmlc.errors import ConfigError, CorpusError, HMLCWarning, LabelError, NotFittedError
from hmlc.evaluation.evaluate import evaluate
from hmlc.evaluation.thresholds import best_threshold
from hmlc.inference import Decision, Trace
from hmlc.methods import persistence
from hmlc.predictions import TOP_NODES, Prediction, Predictions, top_scores
from hmlc.preprocessing import as_corpus
from hmlc.taxonomy import Taxonomy

if TYPE_CHECKING:
    from hmlc.documents import Document
    from hmlc.evaluation.report import Report
    from hmlc.explainability import Evidence, Explainer, Explanation

logger = logging.getLogger("hmlc")

DEV_FRACTION = 0.1
"""The share of the training documents held out as development set when none is given."""
DEV_MAX = 1000
"""The most training documents held out as development set."""
MIN_DOCS_FOR_SPLIT = 20
"""The fewest training documents from which a development set is held out."""

# =============================================================================
# Classifier
# =============================================================================


class Classifier(ABC):
    """Base class of every method.

    A subclass must implement ``_score`` (node scores for documents). A method that learns from
    training documents also implements ``_train``. Optional hooks: ``_tune`` for inference
    settings beyond the threshold, ``_state`` and ``_set_state`` for small state in
    ``hmlc.json``, ``_save_state`` and ``_load_state`` for files such as weights, and
    ``_evidence`` for local explanations. Everything else is the same for every method.

    Args:
        taxonomy: The taxonomy whose nodes the method assigns, or the path of a ``taxonomy.tsv``.
        config: A complete config of the method's config class.
        preset: A named preset of the method; ``None`` uses the method's default preset.
        device: ``"auto"``, ``"cpu"``, ``"cuda"``, ``"cuda:1"`` or ``"mps"``.
        precision: ``"auto"``, ``"bf16"``, ``"fp16"`` or ``"fp32"``.
        inference_batch_size: Documents per batch when scoring, or ``"auto"``.
        progress: Show progress bars.
        **overrides: Settings of the config, as keyword shortcuts.

    Attributes:
        taxonomy: The taxonomy.
        config: The settings.
        preset: The name of the preset the config came from; ``None`` for a config passed in.
        runtime: The device, precision, inference batch size and progress choice.
        threshold: The decision threshold: tuned on dev, or the method's default before tuning.
        threshold_tuned: Whether the threshold was tuned.
        settings: The tuned inference settings, with the threshold and the dev hF1.
        label_counts: Training documents per node, after ``finetune`` with training documents.
        trained_on: The number of training documents, if trained.
        tuned_on: The number of development documents of the last tuning.
        history: One dict per epoch of the last training.

    Raises:
        ConfigError: For an unknown preset or setting, a config of the wrong class, or both a
            config and a preset.
    """

    info: ClassVar[MethodInfo]
    config_class: ClassVar[type[Config]] = Config
    presets: ClassVar[Mapping[str, Mapping[str, Any]]] = {"default": {}}
    default_preset: ClassVar[str] = "default"
    tunable: ClassVar[frozenset[str]] = frozenset()
    default_threshold: ClassVar[float] = 0.5
    summary_fields: ClassVar[tuple[str, ...]] = ()
    uses_callbacks: ClassVar[bool] = False
    """Whether training calls the callbacks of ``finetune`` (or passes them to the members)."""
    accepts_partial_labels: ClassVar[bool] = False
    """Whether training accepts documents labelled only down to an ``observed_depth``."""

    def __init__(
        self,
        taxonomy: Taxonomy | str | Path,
        config: Config | None = None,
        *,
        preset: str | None = None,
        device: str = "auto",
        precision: Precision = "auto",
        inference_batch_size: Any = "auto",
        progress: bool = True,
        **overrides: Any,
    ):
        if isinstance(taxonomy, (str, Path)):
            taxonomy = Taxonomy.from_tsv(taxonomy)
        if not isinstance(taxonomy, Taxonomy):
            raise TypeError(
                f"{type(self).__name__} needs a Taxonomy or the path of a taxonomy.tsv as its "
                f"first argument, not a {type(taxonomy).__name__}."
            )
        self.taxonomy = taxonomy
        if config is None:
            preset = self.default_preset if preset is None else preset
        self.config = resolve_config(self.config_class, config, self.presets, preset, overrides)
        self.preset = preset
        self.runtime = Runtime(device, precision, inference_batch_size, progress)
        self.threshold: float = self.default_threshold
        self.threshold_tuned = False
        self.settings: dict[str, Any] = {}
        self.label_counts: Counter[str] | None = None
        self.trained_on: int | None = None
        self.tuned_on: int | None = None
        self.history: list[dict[str, Any]] = []
        self._known_nodes: frozenset[str] | None = None
        self._generation = object()
        self._warned: set[str] = set()
        self._failed_fit = False

    # ---------- State ----------

    @property
    def is_fitted(self) -> bool:
        """Whether the model was trained or tuned."""
        return self.trained_on is not None or self.threshold_tuned

    @property
    def trains(self) -> bool:
        """Whether ``finetune`` passes training documents to the method (see ``MethodInfo.trains``)."""
        return self.info.trains

    @property
    def requires_training(self) -> bool:
        """Whether the method cannot predict before it is trained."""
        return self.info.requires_training

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for earlier, name in (("fit", "finetune"), ("tune", "tune_threshold")):
            if earlier in cls.__dict__ and name not in cls.__dict__:
                warnings.warn(
                    f"{cls.__name__} overrides {earlier}, the earlier name of {name}. HMLC "
                    f"calls {name}, so the override is not used. Rename the method to {name}.",
                    HMLCWarning,
                    stacklevel=2,
                )

    # ---------- Training ----------

    def finetune(
        self, train: Any = None, dev: Any = None, *, callbacks: Sequence[Any] = ()
    ) -> Self:
        """Fine-tune the model on labelled documents and tune its threshold on development documents.

        A method with pretrained weights continues from them. A method without them, such as the
        label prior, learns from the training documents alone. ``fit`` is the earlier name of
        this method.

        1. The inputs are converted and checked against the taxonomy.
        2. Without ``dev``, a method that uses training documents holds out 10% of them (at most
           1,000, drawn with the config's seed); a zero-shot method tunes on the training
           documents, which it does not learn from.
        3. A method that uses training documents trains; the training documents per node are
           stored for the frequency bands of a report.
        4. ``tune_threshold`` chooses the inference settings and the threshold on ``dev``.

        Args:
            train: Labelled training documents, in any accepted form.
            dev: Labelled development documents.
            callbacks: Objects with ``on_epoch_end(model, epoch, logs)``, such as early stopping;
                the methods that train an encoder call them.

        Returns:
            The model itself.

        Raises:
            LabelError: Without training documents for a method that needs them.
            CorpusError: For inputs that cannot be read, or too few documents to hold out a
                development set.
            ConfigError: For callbacks that are no list of objects with ``on_epoch_end``.

        A model that was trained before continues from its current weights; build a new model
        to train from the start. If training fails or is interrupted, the model refuses to
        predict and to be saved, because its weights are then in an unknown state.
        """
        check_callbacks(callbacks)
        train_corpus, dev_corpus = self._fit_corpora(train, dev)
        if callbacks and not self.uses_callbacks:
            warnings.warn(
                f"{type(self).__name__} trains without epochs and does not call the callbacks "
                "of finetune.",
                HMLCWarning,
                stacklevel=2,
            )
        if train_corpus is not None and self.trains:
            self._before_training()
            self._run_training(train_corpus, dev_corpus, callbacks)
        if train_corpus is not None:
            self.label_counts = train_corpus.label_counts()
        if dev_corpus is not None:
            self.tune_threshold(dev_corpus)
        return self

    def fit(self, train: Any = None, dev: Any = None, *, callbacks: Sequence[Any] = ()) -> Self:
        """The earlier name of ``finetune``."""
        return self.finetune(train, dev, callbacks=callbacks)

    def _fit_corpora(self, train: Any, dev: Any) -> tuple[Corpus | None, Corpus | None]:
        """The training and development documents of a fit, converted and checked.

        Without ``dev``, a method that uses training documents holds some of them out, and a
        zero-shot method tunes on the training documents.
        """
        name = type(self).__name__
        train_corpus = (
            as_corpus(train, taxonomy=self.taxonomy, labelled=True, what="training set")
            if train is not None
            else None
        )
        if (
            train_corpus is not None
            and not (self.accepts_partial_labels and dev is not None)
            and any(getattr(doc, "observed_depth", None) is not None for doc in train_corpus)
        ):
            raise LabelError(
                "Partial labels require hierarchical-gliclass and a separate, fully labelled dev set."
            )
        if train_corpus is None and self.requires_training:
            raise LabelError(
                f"{name} learns from labelled documents: pass finetune(train, dev=...)."
            )
        if dev is not None:
            dev_corpus: Corpus | None = as_corpus(
                dev, taxonomy=self.taxonomy, labelled=True, what="development set"
            )
        elif train_corpus is not None and self.trains:
            if train_corpus.source_split == "augmented":
                raise CorpusError("Split before augmentation. Pass a separate dev set.")
            train_corpus, dev_corpus = self._hold_out(train_corpus)
        else:
            dev_corpus = train_corpus
        if (
            train_corpus is not None
            and train_corpus.source_split == "augmented"
            and dev_corpus is not None
        ):
            from hmlc.preprocessing import check_splits

            check_splits(train=train_corpus, dev=dev_corpus)
        return train_corpus, dev_corpus

    def _run_training(self, train: Corpus, dev: Corpus | None, callbacks: Sequence[Any]) -> None:
        """Train and record the result; a fit that fails leaves the model marked as failed."""
        self._generation = object()
        self.history = []
        try:
            self._train(train, dev, callbacks)
        except BaseException:
            self._failed_fit = True
            raise
        self._failed_fit = False
        self.trained_on = len(train)
        self._known_nodes = frozenset(self.taxonomy.nodes)
        # The threshold and the settings were tuned for the weights before this training.
        self.threshold, self.threshold_tuned = self.default_threshold, False
        self.settings, self.tuned_on = {}, None

    def _hold_out(self, train: Corpus) -> tuple[Corpus, Corpus]:
        """Split a development set off the training documents, with the config's seed."""
        if len(train) < MIN_DOCS_FOR_SPLIT:
            raise CorpusError(
                f"{len(train)} training documents are too few to hold out a development set. "
                "Pass dev=... with labelled documents."
            )
        rest, dev = train.split(DEV_FRACTION, seed=self.config.seed, max_size=DEV_MAX)
        logger.info(
            "%s: no development set given; holding out %d of %d training documents (seed %d)",
            type(self).__name__,
            len(dev),
            len(train),
            self.config.seed,
        )
        return rest, dev

    def tune_threshold(self, dev: Any, **overrides: Any) -> Self:
        """Choose the decision threshold and the inference settings on development documents.

        The weights of a model do not change. A combination (``Hybrid``, ``Fusion``) learns
        how to combine its members in this step. ``finetune`` calls this after training, so
        call it yourself only for a model you use without training, or to tune again on other
        documents. ``tune`` is the earlier name of this method.

        A method with a ``dev_max`` setting tunes on the first ``dev_max`` documents. If tuning
        fails, the model keeps its config, settings and threshold.

        Args:
            dev: Labelled development documents.
            **overrides: Inference settings to change first, such as ``bottom_up=(0.6, 0.8, 1.0)``.

        Returns:
            The model itself.

        Raises:
            ConfigError: For a setting that is unknown or cannot change after training.
            NotFittedError: For a method that needs training and is not trained.
        """
        config = self.config
        if overrides:
            check_names(self.config_class, overrides)
            fixed = sorted(set(overrides) - self.tunable)
            if fixed:
                allowed = ", ".join(sorted(self.tunable)) or "none"
                raise ConfigError(
                    f"{', '.join(fixed)} cannot change after training. The settings that "
                    f"tune_threshold can change: {allowed}."
                )
            config = config.replace(**overrides)
        self._check_trained()
        dev_corpus = as_corpus(dev, taxonomy=self.taxonomy, labelled=True, what="development set")
        limit = getattr(config, "dev_max", None)
        if limit is not None:
            dev_corpus = dev_corpus[:limit]
        previous, self.config = self.config, config
        try:
            settings = dict(self._tune(dev_corpus))
        except BaseException:
            self.config = previous
            raise
        self._generation = object()
        self.settings = settings
        self.threshold = float(settings["threshold"])
        self.threshold_tuned = True
        self.tuned_on = len(dev_corpus)
        if settings.get("dev_hf1") == 0:
            warnings.warn(
                f"{type(self).__name__}: no correct prediction on the "
                f"{_documents(len(dev_corpus), 'development ')} (dev hF1 0), so the threshold "
                f"{self.threshold:.3g} is "
                "arbitrary. Check that the documents and labels fit this taxonomy and model.",
                HMLCWarning,
                stacklevel=2,
            )
        logger.info(
            "%s: dev hF1 %.1f at threshold %.3g on %d documents",
            type(self).__name__,
            100 * settings.get("dev_hf1", float("nan")),
            self.threshold,
            len(dev_corpus),
        )
        return self

    def tune(self, dev: Any, **overrides: Any) -> Self:
        """The earlier name of ``tune_threshold``."""
        return self.tune_threshold(dev, **overrides)

    # ---------- Prediction ----------

    def predict(
        self,
        docs: Any,
        *,
        threshold: float | None = None,
        top: int = TOP_NODES,
        trace: bool = False,
    ) -> Predictions:
        """Score documents and attach the threshold.

        A prediction keeps the ``top`` best nodes of a document. A node that is missing from
        its scores was not retained: it was never visited, scored 0 or fell below the cap. Only a
        prediction made with ``trace=True`` records which nodes the method visited.

        Args:
            docs: The documents, in any accepted form.
            threshold: A threshold instead of the model's.
            top: The most nodes kept per document.
            trace: Keep decision details for use with explain.

        Returns:
            One prediction per document.

        Raises:
            NotFittedError: For a method that needs training and is not trained.
        """
        _check_top(top)
        corpus = self._prepare_input(docs)
        cut = self.threshold if threshold is None else threshold
        scores, details = self._predict_rows(corpus, top=top, trace=trace)
        traces = None
        if trace:
            key = Trace.key(self)
            traces = [
                Trace(
                    key, Trace.digest(doc), cut, top, tuple(top_scores(row, None).items()), detail
                )
                for doc, row, detail in zip(corpus, scores, details, strict=True)
            ]
        # A method that rescales the scores of a document reports the scores before that step.
        raw_scores = [dict(d.raw) if d.raw else None for d in details] or None
        return Predictions(
            corpus.ids,
            scores,
            taxonomy=self.taxonomy,
            threshold=cut,
            traces=traces,
            raw=raw_scores,
        )

    def _predict_rows(
        self, corpus: Corpus, *, top: int, trace: bool
    ) -> tuple[list[dict[str, float]], list[Decision]]:
        """The scores of every document and, if recorded, the details of each decision.

        The default scores with ``_score`` and, for a trace, describes the decision rule in
        words. A method overrides this to record more: the edges of a walk, the matches of a
        name, or the scores before a per-document normalisation (``Decision.raw``).

        Returns:
            One score dict per document, and one ``Decision`` per document. The second list is
            empty when nothing was recorded.
        """
        scores = self._score(corpus, top=top)
        if not trace:
            return scores, []
        rule = self.info.summary + " Apply the threshold to retained scores, then add ancestors."
        if self.settings:
            details = {
                k: v
                for k, v in self.settings.items()
                if isinstance(v, (str, float, int, bool)) and k not in {"dev_hf1", "threshold"}
            }
            if details:
                rule += " " + ", ".join(f"{key}={value}" for key, value in details.items()) + "."
        return scores, [Decision(rule=rule) for _ in corpus]

    def explain(
        self,
        doc: Any,
        *,
        node: str,
        method: str | Explainer = "decision",
        prediction: Prediction | None = None,
        seed: int = 1,
        perturbations: int = 64,
    ) -> Explanation:
        """Explain one decision, optionally reusing a prediction made with trace=True.

        ``"decision"`` reads the recorded decision and costs no model call beyond the
        prediction. The other methods estimate which parts of the text moved one local score,
        with further model passes.

        Args:
            doc: One text or document.
            node: Node to inspect, even if the classifier did not assign it.
            method: Decision, sentence, occlusion, lime or a custom evidence callable.
            prediction: The traced prediction for the same document and model.
            seed: Seed for the local surrogate.
            perturbations: Number of combinations in its design.

        Returns:
            The status of the node, the reason and, for the other methods, the evidence.

        Raises:
            CorpusError: For more than one document.
            UnknownNodeError: For a node that is not in the taxonomy.
            ConfigError: For a method this classifier does not support, or a prediction that
                does not belong to this model, document and threshold.
        """
        from hmlc.explainability import explain

        return explain(
            self,
            doc,
            node=node,
            method=method,
            prediction=prediction,
            seed=seed,
            perturbations=perturbations,
        )

    def _evidence(
        self,
        doc: Document,
        node: str,
        prediction: Prediction,
        method: str,
        seed: int,
        perturbations: int,
    ) -> Evidence:
        raise ConfigError(f"{self.info.name} has no local evidence scorer. Use method='decision'.")

    def predict_scores(self, docs: Any, *, top: int = TOP_NODES) -> list[dict[str, float]]:
        """The node scores of documents as plain dicts: node to score per document, best first.

        These are the scores the threshold applies to, after any per-document normalisation.
        This is the low-level interface for research code, such as fusing the scores of several
        methods; ``predict`` gives the rich result objects. Ties keep the order of the node ids,
        so the order is the same in every process.

        Raises:
            NotFittedError: For a method that needs training and is not trained.
        """
        _check_top(top)
        corpus = self._prepare_input(docs)
        return [top_scores(s, top) for s in self._score(corpus, top=top)]

    def evaluate(self, test: Any, **kwargs: Any) -> Report:
        """Evaluate on labelled documents; the same as ``hmlc.evaluate(model, test)``."""
        return evaluate(self, test, **kwargs)

    # ---------- Hooks ----------

    def _before_training(self) -> None:  # noqa: B027 (optional hook)
        """Refuse a fit that cannot start, before anything of the model is touched.

        An error raised here leaves a fitted model as it was. An error raised by ``_train``
        marks the model as failed, since its weights may have changed.
        """

    def _train(self, train: Corpus, dev: Corpus | None, callbacks: Sequence[Any]) -> None:
        """Learn from the training documents; trained methods implement this."""
        raise NotImplementedError(f"{type(self).__name__} does not train.")

    @abstractmethod
    def _score(self, corpus: Corpus, *, top: int) -> list[dict[str, float]]:
        """Node scores in [0, 1] for every document, best ``top`` nodes at least."""

    def _tune(self, dev: Corpus) -> Mapping[str, Any]:
        """Tune on development documents; the default tunes the threshold only.

        Returns:
            The settings, with at least ``threshold`` and ``dev_hf1``.
        """
        return self._threshold_for(dev, self._score(dev, top=TOP_NODES))

    def _state(self) -> dict[str, Any]:
        """Small state to keep in ``hmlc.json``, as plain JSON values."""
        return {}

    def _set_state(self, state: Mapping[str, Any]) -> None:  # noqa: B027 (optional hook)
        """Restore what ``_state`` returned."""

    def _save_state(self, folder: Path) -> None:  # noqa: B027 (optional hook)
        """Write the files the method needs beyond ``hmlc.json`` and ``taxonomy.tsv``."""

    def _load_state(self, folder: Path) -> None:  # noqa: B027 (optional hook)
        """Read what ``_save_state`` wrote."""

    # ---------- Helpers for methods ----------

    def _threshold_for(
        self, dev: Corpus, scores: Sequence[Mapping[str, float]]
    ) -> dict[str, float]:
        """The threshold of the research grid with the best hF1 on ``dev``, and that hF1."""
        preds = {i: s.items() for i, s in zip(dev.ids, scores)}
        threshold, dev_hf1 = best_threshold(preds, dev.gold(), self.taxonomy.parent_map())
        return {"threshold": threshold, "dev_hf1": dev_hf1}

    # ---------- Persistence ----------

    def save(self, path: str | Path) -> Path:
        """Save the model to a folder.

        The folder is created, or replaced as a whole if it holds a saved model, including
        files that were added to it by hand. ``hmlc.json`` is written last, so a folder with it
        is complete.

        Returns:
            The folder.

        Raises:
            ModelFolderError: If the folder holds other files and no saved model, is the current
                folder, or cannot be written.
            NotFittedError: If the last fit of the model failed.
        """
        if self._failed_fit:
            raise NotFittedError(
                "A model whose last training run failed or was interrupted cannot be saved. "
                "Build a new model and fine-tune it, or load a completed model."
            )
        return persistence.save(self, path)

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        device: str = "auto",
        precision: Precision = "auto",
        inference_batch_size: Any = "auto",
        scorer: Any = None,
        encoder: Any = None,
        progress: bool = True,
    ) -> Self:
        """Load a model saved with ``save``, with new runtime choices.

        Called on ``Classifier`` itself (or through ``hmlc.load``), it loads any method. Large
        weights load from the folder on first use, so keep the folder while the model is in use.

        Args:
            path: The folder given to ``save``.
            device: Where the model runs, as for the constructor.
            precision: Its precision, as for the constructor.
            inference_batch_size: Documents per batch when scoring, or ``"auto"``.
            scorer: The custom decision model of a model that was saved with one.
            encoder: The custom dense encoder of a model that was saved with one.
            progress: Show progress bars.

        Returns:
            The model, with its threshold, tuned settings and training record.

        Raises:
            ModelFolderError: If the folder holds no saved model, or another method than this
                class.
        """
        model = persistence.load(
            cls,
            path,
            device=device,
            precision=precision,
            inference_batch_size=inference_batch_size,
            scorer=scorer,
            encoder=encoder,
            progress=progress,
        )
        return model  # type: ignore[return-value]

    # ---------- Checks and warnings ----------

    def _check_trained(self) -> None:
        if self._failed_fit:
            raise NotFittedError(
                "The last training run of this model failed or was interrupted, so its weights "
                "are in an unknown state. Build a new model and fine-tune it, load a completed "
                "model, or resume a hierarchical GLiClass from its checkpoint with resume=True."
            )
        if self.requires_training and self.trained_on is None:
            raise NotFittedError(
                f"{type(self).__name__} is not trained yet: call finetune(train, dev=...) first."
            )

    def _prepare_input(self, docs: Any) -> Corpus:
        self._check_trained()
        corpus = as_corpus(docs, taxonomy=self.taxonomy, what="input")
        self._warn_before_predict()
        return corpus

    def _warn_before_predict(self) -> None:
        name = type(self).__name__
        if not self.threshold_tuned and "threshold" not in self._warned:
            self._warned.add("threshold")
            warnings.warn(
                f"{name} uses its default threshold {self.threshold:.3g}, which is not tuned. "
                "Tune it with model.tune_threshold(dev) on about 200 labelled documents.",
                HMLCWarning,
                stacklevel=4,
            )
        if self.info.new_nodes or self._known_nodes is None:
            return
        added = [n for n in self.taxonomy.nodes if n not in self._known_nodes]
        key = f"new:{len(added)}"
        if added and key not in self._warned:
            self._warned.add(key)
            shown = ", ".join(added[:5]) + (", ..." if len(added) > 5 else "")
            warnings.warn(
                f"{name} cannot score the {len(added)} node(s) added after training ({shown}); "
                "they score 0. Methods that read node names can: `hmlc methods` lists them "
                "under 'new nodes'.",
                HMLCWarning,
                stacklevel=4,
            )

    def __repr__(self) -> str:
        fields = ", ".join(f"{k}={getattr(self.config, k)!r}" for k in self.summary_fields)
        if self.trained_on is not None:
            state = f"fitted on {_documents(self.trained_on)}"
        else:
            state = "not trained" if self.trains else ""
        if self.threshold_tuned:
            tuned = f"threshold {self.threshold:.3g} tuned on {_documents(self.tuned_on, 'dev ')}"
        else:
            tuned = f"threshold {self.threshold:.3g} (default, not tuned)"
        parts = "; ".join(p for p in (fields, state, tuned) if p)
        return f"{type(self).__name__}({parts})"


def _check_top(top: int) -> None:
    if not isinstance(top, int) or top < 1:
        raise ConfigError(f"top must be at least 1, not {top!r}: it is the most nodes kept.")


def _documents(count: int | None, kind: str = "") -> str:
    """A count of documents in words: ``"1 dev document"``, ``"8 dev documents"``."""
    return f"{count or 0:,} {kind}document" + ("" if count == 1 else "s")


# =============================================================================
# Loading
# =============================================================================


def load(
    path: str | Path,
    *,
    device: str = "auto",
    precision: Precision = "auto",
    inference_batch_size: Any = "auto",
    scorer: Any = None,
    encoder: Any = None,
    progress: bool = True,
) -> Classifier:
    """Load any saved model from its folder; ``hmlc.load_model("my-model/")`` does the same.

    The arguments are those of ``Classifier.load``. Only load folders you trust: a folder holds
    model weights.
    """
    return Classifier.load(
        path,
        device=device,
        precision=precision,
        inference_batch_size=inference_batch_size,
        scorer=scorer,
        encoder=encoder,
        progress=progress,
    )
