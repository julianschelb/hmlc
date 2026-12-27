"""Check the package rename across imports, the CLI and saved models."""

import json
import subprocess
import sys

import hmlc
from hmlc.cli import main
from hmlc.methods.persistence import _identity


def test_deprecated_import_keeps_class_identity():
    code = """
import hmlc
import shelver
assert shelver.Taxonomy is hmlc.Taxonomy
assert shelver.ShelverError is hmlc.HMLCError
assert shelver.ShelverWarning is hmlc.HMLCWarning
assert shelver.HierarchicalGLiClass is hmlc.HierarchicalGLiClass
"""
    result = subprocess.run(
        [sys.executable, "-Wd", "-c", code], check=True, text=True, capture_output=True
    )
    assert "import hmlc" in result.stderr


def test_old_folder_round_trip(tmp_path, example_dir, capsys):
    data = hmlc.load_example()
    model = hmlc.NameMatch(data.taxonomy).tune(data.dev)
    model.save(tmp_path)
    current = tmp_path / "hmlc.json"
    old = tmp_path / "shelver.json"
    state = json.loads(current.read_text())
    state["shelver_version"] = state.pop("hmlc_version")
    state["identity"] = _identity(tmp_path, state)
    current.rename(old)
    old.write_text(json.dumps(state))

    loaded = hmlc.load(tmp_path)
    assert loaded.predict(data.dev)[0].to_dict() == model.predict(data.dev)[0].to_dict()
    assert main(["-q", "evaluate", str(tmp_path), str(example_dir / "test.jsonl"), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["test_docs"] == len(data.test)
    loaded.save(tmp_path)
    assert current.exists() and not old.exists()
    assert hmlc.load(tmp_path).threshold == model.threshold
