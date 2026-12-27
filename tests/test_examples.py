"""The example scripts are documentation that readers copy, so they are tested like code.

Every script compiles, starts with a docstring that lists its steps, and is listed on the examples
page. The scripts that need no model weights run in a fresh process without network access to
the Hugging Face Hub, and their key output is checked.
"""

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
EXAMPLES = sorted((ROOT / "examples").glob("*.py"))
OFFLINE = {
    "offline.py": ["ALP Arts > Literature > Poetry\nAMJ Arts > Music > Jazz", "[4, 8) 'jazz'"],
    "compare.py": [
        "NameMatch minus LabelPrior on 8 documents",
        "SPC (Science > Physics > Cosmology)",
    ],
    "evaluate_dev.py": ["threshold 0.0001 (dev hF1 22.2)", "scores in %"],
    "extensions.py": ["SPQ (Science > Physics > Quantum physics) assigned", "top -> 1"],
}


WITH_WEIGHTS = {
    "real_model.py": ["Report: HierarchicalGLiClass on 8 documents", "SPA (Science > Physics"],
    "new_nodes.py": ["score of the new node:"],
    "zero_shot.py": ["Report: ZeroShotGLiClass on 8 documents"],
    "train_500.py": ["hierarchical GLiClass", "label prior"],
}
"""The scripts that load the GLiClass Edge weights; the slow tests run them on a CPU."""


def test_every_example_is_run_by_a_test():
    names = {path.name for path in EXAMPLES}
    assert names == set(OFFLINE) | set(WITH_WEIGHTS)


def run(name, tmp_path, **environment):
    env = {**os.environ, **environment, "PYTHONPATH": str(ROOT / "src")}
    return subprocess.run(
        [sys.executable, "-W", "ignore", str(ROOT / "examples" / name)],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env=env,
        timeout=900,
    )


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda path: path.name)
def test_an_example_compiles_states_its_steps_and_is_listed(path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    docstring = ast.get_docstring(tree)
    assert docstring and "\n1. " in docstring and "\n2. " in docstring, "no numbered steps"
    assert "Usage:" in docstring
    page = (ROOT / "docs" / "examples.md").read_text(encoding="utf-8")
    assert f"`{path.name}`" in page, "not listed in docs/examples.md"


@pytest.mark.parametrize("name", sorted(OFFLINE))
def test_an_offline_example_runs_and_prints_its_result(name, tmp_path):
    result = run(name, tmp_path, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    assert result.returncode == 0, result.stderr[-2000:]
    for expected in OFFLINE[name]:
        assert expected in result.stdout, f"{name} does not print {expected!r}"


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(WITH_WEIGHTS))
def test_an_example_with_model_weights_runs_on_a_cpu(name, tmp_path):
    result = run(name, tmp_path, CUDA_VISIBLE_DEVICES="")
    assert result.returncode == 0, result.stderr[-2000:]
    for expected in WITH_WEIGHTS[name]:
        assert expected in result.stdout, f"{name} does not print {expected!r}"
