# cli.py
"""The command-line tool of HMLC.

The commands are ``hmlc methods``, ``finetune``, ``predict``, ``explain``, ``evaluate`` and
``external``; ``train`` is the earlier name of ``finetune``. Results go to standard output and errors to standard error. The exit code is 0 on
success and 2 for a wrong command line, a file that is missing or cannot be written, and an
error HMLC raises on purpose.

Examples:
    ```bash
    hmlc methods
    hmlc finetune label-prior --data my-data/ --out my-model/
    hmlc predict my-model/ new.jsonl --out predictions.jsonl.gz
    hmlc evaluate my-model/ my-data/test.jsonl
    hmlc evaluate predictions.jsonl.gz test.jsonl --taxonomy taxonomy.tsv \\
        --dev-predictions predictions_dev.jsonl.gz --dev-gold dev.jsonl
    hmlc external setup hill
    ```
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from hmlc._version import __version__
from hmlc.errors import HMLCError
from hmlc.methods.external.environments import SPECS
from hmlc.predictions import TOP_NODES

EXAMPLES = """examples:
  hmlc methods
  hmlc finetune label-prior --data my-data/ --out my-model/
  hmlc predict my-model/ new.jsonl --out predictions.jsonl.gz
  hmlc evaluate my-model/ my-data/test.jsonl
  hmlc explain my-model/ "A text about jazz." --node AMJ

Run "hmlc COMMAND --help" for the options of a command.
"""


class UsageError(HMLCError, ValueError):
    """A command line that misses an argument or combines arguments that do not fit."""


# =============================================================================
# Commands
# =============================================================================


def _methods(args: argparse.Namespace) -> int:
    from hmlc.registry import methods

    print(methods(available_only=args.available, family=args.family))
    return 0


def _finetune(args: argparse.Namespace) -> int:
    from hmlc.corpus import Corpus
    from hmlc.datasets import load_dataset
    from hmlc.methods.persistence import check_target
    from hmlc.registry import get_method
    from hmlc.taxonomy import Taxonomy

    # The output folder is checked first: a refused folder must not cost a training run.
    check_target(args.out)
    taxonomy, train, dev = None, None, None
    if args.data:
        data = load_dataset(args.data)
        taxonomy, train, dev = data.taxonomy, data.train, data.dev
    if args.taxonomy:
        taxonomy = Taxonomy.from_tsv(args.taxonomy)
    if taxonomy is None:
        raise UsageError("give the taxonomy: --data FOLDER or --taxonomy taxonomy.tsv.")
    if args.train:
        train = Corpus.from_jsonl(args.train, taxonomy=taxonomy)
    if args.dev:
        dev = Corpus.from_jsonl(args.dev, taxonomy=taxonomy)
    cls = get_method(args.method)
    overrides = dict(_setting(s) for s in args.set)
    model = cls(taxonomy, preset=args.preset, device=args.device, **overrides)
    if train is None and model.requires_training:
        raise UsageError(
            f"{args.method} learns from labelled documents: give them with --train FILE or "
            "--data FOLDER."
        )
    if train is None and dev is None:
        raise UsageError(
            "give labelled documents: --data FOLDER, or --dev FILE to tune the threshold of a "
            "method that needs no training."
        )
    model.finetune(train, dev)
    folder = model.save(args.out)
    print(model)
    print(f"saved to {folder}")
    return 0


def _predict(args: argparse.Namespace) -> int:
    from hmlc.corpus import Corpus
    from hmlc.methods.base import load

    _check_writable(args.out)  # before the model runs, not after
    model = load(args.model, device=args.device)
    docs = Corpus.from_jsonl(args.input)
    predictions = model.predict(docs, threshold=args.threshold, top=args.top)
    Path(args.out).resolve().parent.mkdir(parents=True, exist_ok=True)
    predictions.to_jsonl(args.out, top=args.top, labels=True)
    print(f"{predictions!r}, written to {args.out}")
    return 0


def _explain(args: argparse.Namespace) -> int:
    from hmlc.methods.base import load

    model = load(args.model, device=args.device, progress=False)
    from hmlc.documents import Document

    explanation = model.explain(
        Document("1", args.text), node=args.node, method=args.method, seed=args.seed
    )
    print(json.dumps(explanation.to_dict(), ensure_ascii=False) if args.json else explanation)
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    from hmlc.corpus import Corpus
    from hmlc.evaluation import evaluate, tune_threshold
    from hmlc.methods.base import load
    from hmlc.methods.persistence import model_metadata
    from hmlc.predictions import Predictions
    from hmlc.taxonomy import Taxonomy

    source = Path(args.source)
    train = None
    extra: dict[str, Any] = {}
    if model_metadata(source).is_file():
        model = load(source, device=args.device)
        if args.train:
            train = Corpus.from_jsonl(args.train, taxonomy=model.taxonomy)
        gold = Corpus.from_jsonl(args.gold, taxonomy=model.taxonomy)
        report = evaluate(model, gold, train=train, threshold=args.threshold)
    else:
        taxonomy_file = (
            Path(args.taxonomy) if args.taxonomy else Path(args.gold).parent / "taxonomy.tsv"
        )
        if not taxonomy_file.exists():
            raise UsageError(f"no taxonomy at {taxonomy_file}; pass --taxonomy taxonomy.tsv.")
        taxonomy = Taxonomy.from_tsv(taxonomy_file)
        predictions = Predictions.read_jsonl(source, taxonomy)
        threshold = args.threshold
        if threshold is None:
            if not (args.dev_predictions and args.dev_gold):
                raise UsageError(
                    "a prediction file needs a threshold: pass --threshold, or --dev-predictions "
                    "and --dev-gold to tune one on the development set (the paper's protocol)."
                )
            dev_predictions = Predictions.read_jsonl(args.dev_predictions, taxonomy)
            dev = Corpus.from_jsonl(args.dev_gold, taxonomy=taxonomy)
            threshold, dev_hf1 = tune_threshold(dev_predictions, dev)
            extra = {"dev_hf1": dev_hf1, "dev_docs": len(dev)}
        if args.train:
            train = Corpus.from_jsonl(args.train, taxonomy=taxonomy)
        gold = Corpus.from_jsonl(args.gold, taxonomy=taxonomy)
        report = evaluate(predictions, gold, train=train, threshold=threshold)
    if args.json:
        print(json.dumps({**report.to_dict(), **extra}))
    else:
        if extra:
            print(
                f"threshold tuned on {extra['dev_docs']:,} dev documents "
                f"(dev hF1 {100 * extra['dev_hf1']:.1f})"
            )
        print(report)
    return 0


def _external(args: argparse.Namespace) -> int:
    from hmlc.methods.external import environments as environment

    if args.action == "status":
        for name, state in environment.status().items():
            print(f"{name:10}{state}")
        return 0
    if not args.method:
        raise UsageError(f"name the method: hmlc external {args.action} hill")
    if args.action == "register":
        if not (args.code_dir and args.python):
            raise UsageError("register needs --code-dir and --python.")
        env = environment.register(args.method, args.code_dir, args.python)
    else:
        print(f"setting up {args.method}: cloning, patching and installing (this takes a while)")
        env = environment.setup(args.method, python=args.python_version)
    print(f"{args.method}: {env.code_dir} with {env.python}")
    return 0


# =============================================================================
# Parser
# =============================================================================


def build_parser() -> argparse.ArgumentParser:
    """The argument parser of the ``hmlc`` command."""
    parser = argparse.ArgumentParser(
        prog="hmlc",
        description=(
            "Hierarchical multilabel text classification: fine-tune a model on a taxonomy, "
            "predict, explain and evaluate."
        ),
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"hmlc {__version__}")
    parser.add_argument(
        "-q", "--quiet", action="store_true", help="only print results (before the command)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("methods", help="list the methods with their data and GPU needs")
    p.add_argument("--available", action="store_true", help="only methods of this version")
    p.add_argument("--family", help="only one family, such as zero-shot")
    p.set_defaults(func=_methods)

    p = sub.add_parser(
        "finetune",
        aliases=["train"],
        help="fine-tune a method, or tune one that needs no training, and save the model",
        description=(
            "Fine-tune a method on labelled documents and save the model. A method that needs "
            "no training only has its threshold tuned on the development documents."
        ),
    )
    p.add_argument("method", help="a registry name, such as hierarchical-gliclass")
    p.add_argument("--data", help="a dataset folder with taxonomy.tsv, train.jsonl, dev.jsonl")
    p.add_argument("--taxonomy", help="taxonomy.tsv (instead of --data, or to override it)")
    p.add_argument("--train", help="training documents (JSONL)")
    p.add_argument("--dev", help="development documents (JSONL)")
    p.add_argument("--out", required=True, help="the folder to save the model to")
    p.add_argument("--preset", help="a preset of the method (default: its default preset)")
    p.add_argument(
        "--set", action="append", default=[], metavar="NAME=VALUE", help="a setting; repeatable"
    )
    p.add_argument("--device", default="auto")
    p.set_defaults(func=_finetune)

    p = sub.add_parser("predict", help="score documents with a saved model")
    p.add_argument("model", help="the folder of a saved model")
    p.add_argument("input", help="documents (JSONL with id and text)")
    p.add_argument("--out", required=True, help="the prediction file, such as predictions.jsonl.gz")
    p.add_argument("--threshold", type=float, help="a threshold instead of the model's")
    p.add_argument("--top", type=_positive, default=TOP_NODES, help="nodes kept per document")
    p.add_argument("--device", default="auto")
    p.set_defaults(func=_predict)

    p = sub.add_parser("explain", help="inspect one decision with a saved model")
    p.add_argument("model", help="the folder of a saved model")
    p.add_argument("text", help="one document as text")
    p.add_argument("--node", required=True, help="target node ID")
    p.add_argument(
        "--method", default="decision", choices=("decision", "sentence", "occlusion", "lime")
    )
    p.add_argument("--seed", type=int, default=1, help="seed for LIME")
    p.add_argument(
        "--json", action="store_true", help="export offsets and scores without the document"
    )
    p.add_argument("--device", default="auto")
    p.set_defaults(func=_explain)

    p = sub.add_parser("evaluate", help="evaluate a saved model or a prediction file")
    p.add_argument("source", help="a saved model folder or a prediction file")
    p.add_argument("gold", help="labelled documents (JSONL)")
    p.add_argument("--taxonomy", help="taxonomy.tsv for a prediction file")
    p.add_argument("--threshold", type=float, help="the decision threshold")
    p.add_argument("--dev-predictions", help="development predictions, to tune the threshold")
    p.add_argument("--dev-gold", help="labelled development documents, to tune the threshold")
    p.add_argument("--train", help="training documents, for the frequency bands")
    p.add_argument("--json", action="store_true", help="print the metrics as JSON")
    p.add_argument("--device", default="auto")
    p.set_defaults(func=_evaluate)

    p = sub.add_parser("external", help="environments of the out-of-process methods")
    p.add_argument("action", choices=["setup", "register", "status"])
    p.add_argument("method", nargs="?", choices=sorted(SPECS))
    p.add_argument(
        "--code-dir", help="register: a checkout of the original code at the pinned commit"
    )
    p.add_argument("--python", help="register: the Python of an existing environment")
    p.add_argument(
        "--python-version", help="setup: a Python version instead of that of the paper's runs"
    )
    p.set_defaults(func=_external)
    return parser


def _check_writable(path: str) -> None:
    """Refuse an output file whose folder cannot be created or written."""
    target = Path(path).resolve()
    if target.is_dir():
        raise UsageError(f"{path} is a folder. Give --out the name of a file.")
    parent = next(p for p in (target.parent, *target.parent.parents) if p.exists())
    if not os.access(parent, os.W_OK | os.X_OK):
        raise UsageError(f"{path} cannot be written: there is no permission to write in {parent}.")


def _positive(text: str) -> int:
    """A whole number of at least 1, for argparse."""
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected a whole number of at least 1, not {text!r}")
    return value


def _setting(text: str) -> tuple[str, Any]:
    if "=" not in text:
        raise UsageError(f"--set takes NAME=VALUE, not {text!r}.")
    name, raw = text.split("=", 1)
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        value = raw
    return name.strip(), tuple(value) if isinstance(value, list) else value


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; returns the exit code."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO, format="%(message)s")
    try:
        return int(args.func(args))
    except (HMLCError, OSError) as error:
        # A file that is missing or cannot be written is the user's to fix, like a wrong
        # argument, so it gets a line and not a traceback.
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
