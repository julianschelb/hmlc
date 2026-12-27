"""Train the hierarchical GLiClass on 500 documents and compare it with the label prior.

1. Load a dataset folder, or the example dataset, and draw the training documents.
2. Train the recommended method and tune it on the development documents.
3. Train the label prior on the same documents as a reference.
4. Evaluate both on the test documents and print the paired comparison.

The first run downloads the weights of the chosen GLiClass size.

Usage:
    python examples/train_500.py                      # the example dataset, the small model
    python examples/train_500.py my-data/ --model large --device cuda
"""

import argparse

import hmlc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", help="a dataset folder; default: the example dataset")
    ap.add_argument("--model", default="edge", help="GLiClass size: edge, base or large")
    ap.add_argument("--size", type=int, default=500, help="training documents")
    ap.add_argument("--seed", type=int, default=13, help="the draw of the training documents")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    data = hmlc.load_dataset(a.folder) if a.folder else hmlc.load_example()
    train = data.train.sample(min(a.size, len(data.train)), seed=a.seed)
    model = hmlc.recommended(data.taxonomy, model=a.model, device=a.device)
    model.finetune(train, dev=data.dev)
    print(model)

    prior = hmlc.LabelPrior(data.taxonomy).finetune(train, dev=data.dev)
    methods = {"hierarchical GLiClass": model, "label prior": prior}
    print(hmlc.compare(methods, data.test, train=train, baseline=1))


if __name__ == "__main__":
    main()
