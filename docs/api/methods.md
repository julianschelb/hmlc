# Methods

Every method is a `Classifier` with a config dataclass. Each field of the config is a setting
and also a keyword of the constructor. [Choose and train a model](../choosing-a-method.md) says
which method suits which situation.

## Interface

`Classifier` is the interface of every method, `Config` the base of every config, and `Runtime`
holds the choices that do not change what a model learns. The verbs of a model are `finetune`,
`tune_threshold`, `predict`, `explain`, `evaluate` and `save`. `fit` and `tune` are the earlier
names of the first two.

::: hmlc.methods.base.Classifier

::: hmlc.config.Config

::: hmlc.config.Runtime

::: hmlc.methods.base.load

## The hierarchical GLiClass

The recommended method, its matched flat control and the ensemble of several fine-tuned models.

::: hmlc.methods.hierarchical_gliclass.model.HierarchicalGLiClass

::: hmlc.methods.hierarchical_gliclass.flat.FlatGLiClass

::: hmlc.methods.hierarchical_gliclass.config.HGLiClassConfig

::: hmlc.methods.hierarchical_gliclass.ensemble.HierarchicalGLiClassEnsemble

::: hmlc.methods.hierarchical_gliclass.walker.WalkConfig

## Zero-shot

Methods that read node names and need no training.

::: hmlc.methods.hierarchical_gliclass.zero_shot.ZeroShotGLiClass

::: hmlc.methods.hierarchical_gliclass.zero_shot.ZeroShotGLiClassConfig

::: hmlc.methods.zeroshot.embedding.EmbeddingSimilarity

::: hmlc.methods.zeroshot.embedding.EmbeddingConfig

## LLMs

An instruction-tuned language model walks the taxonomy. These methods need the `llm` extra.

::: hmlc.methods.llm.traversal.LLMTraversal

::: hmlc.methods.llm.traversal.LLMConfig

::: hmlc.methods.llm.engine.LLMEngineConfig

::: hmlc.methods.llm.rag.LLMRetrievalTraversal

::: hmlc.methods.llm.rag.RAGConfig

::: hmlc.methods.llm.rag.RetrievalConfig

::: hmlc.methods.llm.agent.LLMAgent

::: hmlc.methods.llm.agent.AgentConfig

## Trained baselines

BERT encoders with one output per node, and the label prior. The three encoder configs share
`EncoderConfig`.

::: hmlc.methods.flat.flat.FlatBert

::: hmlc.methods.flat.flat.FlatConfig

::: hmlc.methods.flat.conditional.ConditionalBert

::: hmlc.methods.flat.conditional.ConditionalConfig

::: hmlc.methods.levelwise.hydra.Hydra

::: hmlc.methods.levelwise.hydra.HydraConfig

::: hmlc.methods.encoder.EncoderConfig

::: hmlc.methods.baselines.label_prior.LabelPrior

::: hmlc.methods.baselines.label_prior.LabelPriorConfig

## Lexical

Methods that work on the words of a text. `Annif` needs the `lexical` extra.

::: hmlc.methods.lexical.name_match.NameMatch

::: hmlc.methods.lexical.name_match.NameMatchConfig

::: hmlc.methods.lexical.annif.Annif

::: hmlc.methods.lexical.annif.AnnifConfig

## Combinations

Methods built from other methods, passed as `trained=`, `zero_shot=` or `members=`.

::: hmlc.methods.combination.hybrid.Hybrid

::: hmlc.methods.combination.hybrid.HybridConfig

::: hmlc.methods.combination.fusion.Fusion

::: hmlc.methods.combination.fusion.FusionConfig

## Own environments

Four methods run original research code out of process. The three functions at the end manage
their environments, as `hmlc external` does on the command line.

::: hmlc.methods.external.methods.HiLL

::: hmlc.methods.external.methods.Radar

::: hmlc.methods.external.methods.UniDEC

::: hmlc.methods.external.methods.MatchXML

::: hmlc.methods.external.base.ExternalConfig

::: hmlc.methods.external.methods.MatchXMLConfig

::: hmlc.methods.external.environments.setup

::: hmlc.methods.external.environments.register

::: hmlc.methods.external.environments.status

## Callbacks

Objects passed to `finetune(callbacks=[...])`. The methods that train in epochs call them after
every epoch.

::: hmlc.callbacks
