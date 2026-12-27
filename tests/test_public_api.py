"""The exported names, the catalogue, the version and the documentation agree.

These are the facts a reader finds in several places: which names ``hmlc`` exports, which methods
exist, what the version is. Each test fails when one place moves and the others do not.
"""

import ast
import json
import re
from pathlib import Path

import numpy as np
import pytest
import tomllib

import hmlc
from hmlc.errors import LabelError, ModelFolderError
from hmlc.predictions import top_columns, top_scores

ROOT = Path(__file__).parents[1]
API_PAGES = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "docs" / "api").glob("*.md"))


# ---------- Names ----------


def test_the_listing_of_the_package_is_its_export_list():
    assert dir(hmlc) == sorted(hmlc.__all__) and len(set(hmlc.__all__)) == len(hmlc.__all__)


def test_lazy_names_are_declared_for_type_checkers():
    tree = ast.parse((ROOT / "src" / "hmlc" / "__init__.py").read_text(encoding="utf-8"))
    declared = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.If) and getattr(node.test, "id", "") == "TYPE_CHECKING"
        for statement in node.body
        if isinstance(statement, ast.ImportFrom)
        for alias in statement.names
    }
    from hmlc.methods import EXPORTS

    assert declared == set(EXPORTS) and declared <= set(hmlc.__all__)


@pytest.mark.parametrize("name", sorted(set(hmlc.__all__) - {"__version__"}))
def test_every_exported_name_is_on_an_api_page(name):
    documented = {
        directive.split(".")[-1] for directive in re.findall(r"^::: ([\w.]+)", API_PAGES, re.M)
    }
    in_module_page = name in dir(hmlc.errors) and "::: hmlc.errors" in API_PAGES
    assert (
        name in documented
        or in_module_page
        or f"`{name}`" in API_PAGES
        or f"`hmlc.{name}`" in API_PAGES
    )


def test_every_api_directive_names_something_that_exists():
    import importlib

    for directive in re.findall(r"^::: ([\w.]+)", API_PAGES, re.M):
        module, _, name = directive.rpartition(".")
        try:
            importlib.import_module(directive)
        except ImportError:
            assert hasattr(importlib.import_module(module), name), directive


# ---------- Methods ----------


def test_the_method_guide_lists_every_method_of_the_catalogue():
    page = (ROOT / "docs" / "choosing-a-method.md").read_text(encoding="utf-8")
    for method in hmlc.list_methods():
        assert f"`{method.name}`" in page, method.name


def test_the_readme_counts_the_methods_right():
    words = {20: "Twenty"}
    count = len(hmlc.list_methods(available_only=True))
    for page in ("README.md", "docs/index.md"):
        assert f"{words[count]} methods" in (ROOT / page).read_text(encoding="utf-8"), page


def test_only_the_hierarchical_gliclass_accepts_partial_labels(data):
    for method in hmlc.list_methods(available_only=True):
        cls = method.load()
        assert cls.accepts_partial_labels == (method.name == "hierarchical-gliclass"), method.name
    partial = hmlc.Corpus(
        [hmlc.LabelledDocument("p", "Stars.", {"S"}, observed_depth=1), *data.train],
        taxonomy=data.taxonomy,
    )
    with pytest.raises(LabelError, match="Partial labels"):
        hmlc.LabelPrior(data.taxonomy).fit(partial, dev=data.dev)
    with pytest.raises(LabelError, match="Partial labels"):
        hmlc.HierarchicalGLiClass(data.taxonomy).fit(partial)  # no separate development set


# ---------- Version ----------


def test_the_version_is_the_same_everywhere():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    newest = re.search(r"^## v(\d+\.\d+\.\d+)", changelog, re.M)
    assert hmlc.__version__ == project["version"]
    assert newest is not None and newest.group(1) == hmlc.__version__


# ---------- Behaviour a reader relies on ----------


def test_equal_scores_at_the_cap_follow_two_documented_rules():
    # Node ids B, A in taxonomy order, both with the same score, and room for one.
    nodes = ["B", "A"]
    assert list(top_scores({"B": 0.5, "A": 0.5}, 1)) == ["A"]  # the smaller id
    assert list(top_columns(np.array([[0.5, 0.5]]), nodes, 1)[0]) == ["B"]  # the earlier column


def test_a_folder_that_cannot_be_loaded_is_named_with_what_to_do(data, tmp_path):
    model = hmlc.LabelPrior(data.taxonomy).fit(data.train, dev=data.dev)
    folder = model.save(tmp_path / "prior")
    state = json.loads((folder / "hmlc.json").read_text())

    def refused(**change):
        (folder / "hmlc.json").write_text(json.dumps({**state, **change}))
        with pytest.raises(ModelFolderError) as error:
            hmlc.load(folder)
        return str(error.value)

    assert str(folder) in refused(format=9) and "version that saved it" in refused(format=9)
    assert str(folder) in refused(threshold=0.9) and "Restore" in refused(threshold=0.9)
    (folder / "hmlc.json").write_text(json.dumps(state))
    assert hmlc.load(folder).predict_scores(data.test) == model.predict_scores(data.test)
