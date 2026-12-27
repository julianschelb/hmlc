"""Zero-shot GLiClass: no training, only development documents to tune the walk and the threshold.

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
    model = hmlc.ZeroShotGLiClass(data.taxonomy, preset=a.preset, device=a.device).tune(data.dev)
    print(model, model.settings)
    print(hmlc.evaluate(model, data.test, train=data.train))
    print(model.predict(["Black holes bend the light of the stars behind them."])[0])


if __name__ == "__main__":
    main()
