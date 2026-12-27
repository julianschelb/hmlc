"""Add a node to the taxonomy of a trained model and score it without retraining.

1. Train the hierarchical GLiClass for one epoch on the example documents.
2. Save it, load it and add the node Cosmology under Physics.
3. Classify a text about cosmology and read the score of the new node.

The first run downloads the Edge weights from the Hugging Face Hub.

Usage:
    python examples/new_nodes.py
"""

import tempfile

import hmlc


def main() -> None:
    data = hmlc.load_example()
    model = hmlc.HierarchicalGLiClass(data.taxonomy, preset="paper", model="edge", epochs=1)
    model.finetune(data.train, dev=data.dev)
    with tempfile.TemporaryDirectory() as tmp:
        model.save(tmp)
        model = hmlc.load_model(tmp)  # the weights load from the folder on first use
        model.taxonomy.add_node("SPC", parent="SP", name="Cosmology")
        prediction = model.predict(
            ["The expansion of the early universe and the cosmic background."]
        )[0]
    print(prediction)
    print("score of the new node:", prediction.scores.get("SPC", 0.0))


if __name__ == "__main__":
    main()
