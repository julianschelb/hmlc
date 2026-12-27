"""The code in the README and the guides runs, and prints what the pages show.

Readers copy these blocks, so they are held to the standard of the code. Every ``python`` block of
a page runs in one namespace, in page order and in a temporary folder. A ``text`` block right
after a ``python`` block, with only blank lines between them, is the output of that block and
must match it exactly. A snippet line (``--8<-- "examples/x.py:section"``) is replaced by the
file or section it includes, as the docs build does. A block that
needs model weights or a GPU carries the comment ``<!-- not run: reason -->`` on the line before
it and is skipped here; the slow tests cover those journeys.
"""

import contextlib
import io
import re
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
PAGES = [
    "README.md",
    "docs/index.md",
    "docs/getting-started.md",
    "docs/data-format.md",
    "docs/results.md",
    "docs/decisions.md",
    "docs/evaluation.md",
    "docs/calibration.md",
    "docs/growing-taxonomies.md",
    "docs/choosing-a-method.md",
    "docs/extensions.md",
    "docs/methods/hierarchical-gliclass.md",
    "docs/methods/index.md",
    "docs/methods/lexical.md",
    "docs/api/errors.md",
]
FENCE = re.compile(r"^```(\w*)[^\n]*\n(.*?)^```\s*$", re.M | re.S)
NOT_RUN = re.compile(r"<!-- not run: [^>]+ -->\s*$")
SNIPPET = re.compile(r'^--8<-- "([^":]+)(?::(\w+))?"\s*$', re.M)


def include(match: re.Match[str]) -> str:
    """The file, or the named section of the file, that a snippet line of a page includes."""
    text = (ROOT / match.group(1)).read_text(encoding="utf-8")
    section = match.group(2)
    if section is None:
        return text
    start = text.index(f"# --8<-- [start:{section}]")
    end = text.index(f"# --8<-- [end:{section}]")
    return text[text.index("\n", start) + 1 : end]


def blocks(page: str) -> list[tuple[str, str, bool, int, bool]]:
    """Every fenced block of a page.

    Returns:
        Per block its language, its code, whether it runs, its line, and whether it follows the
        previous block directly (only blank lines between them).
    """
    text = (ROOT / page).read_text(encoding="utf-8")
    out = []
    previous_end = 0
    for match in FENCE.finditer(text):
        before = text[: match.start()].rstrip()
        skip = bool(NOT_RUN.search(before.splitlines()[-1])) if before else False
        line = text.count("\n", 0, match.start()) + 1
        adjacent = not text[previous_end : match.start()].strip()
        code = SNIPPET.sub(include, match.group(2))
        out.append((match.group(1), code, not skip, line, adjacent))
        previous_end = match.end()
    return out


def lines(text: str) -> list[str]:
    """The lines of an output, without trailing spaces and trailing empty lines."""
    return [line.rstrip() for line in text.rstrip().splitlines()]


@pytest.mark.parametrize("page", PAGES)
def test_code_blocks_run_and_print_what_the_page_shows(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    namespace: dict = {"__name__": "__main__"}
    found = blocks(page)
    ran = 0
    for index, (language, code, runs, line, _) in enumerate(found):
        if language != "python" or not runs:
            continue
        stdout = io.StringIO()
        with warnings.catch_warnings(), contextlib.redirect_stdout(stdout):
            warnings.simplefilter("ignore")
            try:
                exec(compile(code, f"{page}:{line}", "exec"), namespace)
            except Exception as error:
                raise AssertionError(f"{page}, line {line}: the block raises {error!r}") from error
        ran += 1
        following = found[index + 1] if index + 1 < len(found) else None
        if following is not None and following[0] == "text" and following[4]:
            assert lines(stdout.getvalue()) == lines(following[1]), (
                f"{page}, line {following[3]}: the shown output differs from the real output"
            )
    assert ran, f"{page} has no python block that runs"


def test_pages_exist_in_the_navigation():
    nav = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    for page in PAGES:
        if page.startswith("docs/"):
            assert page.removeprefix("docs/") in nav, f"{page} is not in the navigation"
