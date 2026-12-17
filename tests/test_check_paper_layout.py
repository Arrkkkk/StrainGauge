"""Page-layout check (scripts/check_paper_layout.py) on synthetic page texts."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("cpl", ROOT / "scripts" / "check_paper_layout.py")
cpl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cpl)

HDR = "Under review as submission to TMLR\n"


def _pages(impact_page: int = 12, refs_page: int = 13, n: int = 16) -> list[str]:
    pages = [f"{HDR}Body text of page {i}.\n{i}" for i in range(1, n + 1)]
    pages[impact_page - 1] = (
        f"{HDR}• a list item\nBroader impact statement\nAny wording.\n{impact_page}"
    )
    pages[refs_page - 1] = f"{HDR}References\nA. Author. A title. 2026.\n{refs_page}"
    return pages


def test_passes_for_required_layout():
    assert cpl.check_pages(_pages()) == []
    assert cpl.check_pages(_pages(impact_page=11)) == []


def test_independent_of_paragraph_wording():
    pages = _pages()
    pages[11] = pages[11].replace("Any wording.", "Completely different closing sentence.")
    assert cpl.check_pages(pages) == []


def test_fails_when_impact_heading_late():
    pages = _pages()
    pages[11] = f"{HDR}More discussion.\n12"
    pages[12] = f"{HDR}Broader impact statement\nText.\nReferences\nA. Author.\n13"
    fails = cpl.check_pages(pages)
    assert any("Broader impact statement" in f for f in fails)
    assert any("page 13 starts with" in f for f in fails)


def test_fails_when_impact_heading_missing():
    pages = _pages()
    pages[11] = f"{HDR}No heading here.\n12"
    assert any("no 'Broader impact" in f for f in cpl.check_pages(pages))


def test_fails_when_references_early():
    pages = _pages()
    pages[11] += "\nReferences\nA. Author."
    assert any("before page 13" in f for f in cpl.check_pages(pages))


def test_fails_when_page_13_not_references():
    pages = _pages(refs_page=14)
    fails = cpl.check_pages(pages)
    assert fails == ["page 13 starts with 'Body text of page 13.\\n13', not 'References'"]


def test_word_references_in_body_is_not_a_heading():
    pages = _pages()
    pages[5] = f"{HDR}See the References for details.\n6"
    assert cpl.check_pages(pages) == []


def test_too_few_pages():
    assert cpl.check_pages(_pages()[:12]) == ["only 12 pages; need at least 13"]
