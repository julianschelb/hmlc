"""Classify without training: zero-shot GLiClass, tuned on development documents.

1. Load a dataset folder, or the example dataset.
2. Tune the walk and the threshold of the pretrained model on the development documents.
3. Evaluate on the test documents and classify one new text.

The first run downloads the weights of the chosen GLiClass size.

Usage:
    python examples/zero_shot.py
    python examples/zero_shot.py my-data/ --preset default --device cuda
"""

import argparse

import hmlc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", help="a dataset folder; default: the example dataset")
    ap.add_argument("--preset", default="edge", help="default (large), base or edge")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    data = hmlc.load_dataset(a.folder) if a.folder else hmlc.load_example()
    model = hmlc.load_model("zero-shot-gliclass", data.taxonomy, preset=a.preset, device=a.device)
    model.tune_threshold(data.dev)
    print(model, model.settings)
    print(hmlc.evaluate(model, data.test, train=data.train))
    print(model.predict(["Black holes bend the light of the stars behind them."])[0])


if __name__ == "__main__":
    main()
