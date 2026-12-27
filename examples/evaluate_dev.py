"""Evaluate prediction files with the protocol of the paper.

1. Write the predictions of a model for the development and the test documents to files.
2. Tune one threshold on the development predictions.
3. Apply it to the test predictions and print the report.

The files are in the prediction format of the data guide, so predictions of other tools can be
evaluated the same way. Everything runs offline.

Usage:
    python examples/evaluate_dev.py
"""

import tempfile
from pathlib import Path

import hmlc


def main() -> None:
    data = hmlc.load_example()
    model = hmlc.NameMatch(data.taxonomy).finetune(data.train, dev=data.dev)
    with tempfile.TemporaryDirectory() as tmp:
        dev_file, test_file = (
            Path(tmp) / "predictions_dev.jsonl.gz",
            Path(tmp) / "predictions.jsonl.gz",
        )
        model.predict(data.dev).to_jsonl(dev_file)
        model.predict(data.test).to_jsonl(test_file)

        dev_predictions = hmlc.Predictions.read_jsonl(dev_file, data.taxonomy)
        threshold, dev_hf1 = hmlc.tune_threshold(dev_predictions, data.dev)
        print(f"threshold {threshold} (dev hF1 {100 * dev_hf1:.1f})")
        test_predictions = hmlc.Predictions.read_jsonl(
            test_file, data.taxonomy, threshold=threshold
        )
        print(hmlc.evaluate(test_predictions, data.test, train=data.train))


if __name__ == "__main__":
    main()
