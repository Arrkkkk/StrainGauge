"""Check the page layout of paper/main.pdf.

Asserts, independently of the paragraphs' wording, that

- the "Broader impact statement" heading is on page 12 or earlier,
- no page up to 12 contains the "References" heading, and
- page 13 starts, after the running header, with the "References" heading.

Because References is forced onto a new page by ``\\clearpage``, these three
conditions together mean the main text ends on page 12.

Usage: python scripts/check_paper_layout.py [path/to/main.pdf]
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "paper" / "main.pdf"
LAST_MAIN_PAGE = 12
HEADER = re.compile(r"^\s*Under review as submission to TMLR\s*")
IMPACT_HEADING = re.compile(r"(?m)^\s*Broader impact statement\s*$")
REFS_HEADING = re.compile(r"(?m)^\s*References\s*$")


def check_pages(pages: list[str], last_main: int = LAST_MAIN_PAGE) -> list[str]:
    """Return the layout failures for a list of page texts (page 1 first).

    Parameters
    ----------
    pages : list of str
        Extracted text of each page, in order.
    last_main : int
        Last page that may hold main text; References must start on the next.

    Returns
    -------
    list of str
        One message per failed condition; empty when the layout is as required.
    """
    if len(pages) <= last_main:
        return [f"only {len(pages)} pages; need at least {last_main + 1}"]
    fails = []
    impact = [i + 1 for i, t in enumerate(pages) if IMPACT_HEADING.search(t)]
    if not impact:
        fails.append("no 'Broader impact statement' heading found")
    elif impact[0] > last_main:
        fails.append(f"'Broader impact statement' heading on page {impact[0]}, after {last_main}")
    early_refs = [i + 1 for i, t in enumerate(pages[:last_main]) if REFS_HEADING.search(t)]
    if early_refs:
        fails.append(f"References heading on page(s) {early_refs}, before page {last_main + 1}")
    body = HEADER.sub("", pages[last_main], count=1).lstrip()
    if not REFS_HEADING.match(body.splitlines()[0] if body else ""):
        fails.append(f"page {last_main + 1} starts with {body[:40]!r}, not 'References'")
    return fails


def read_pages(pdf: Path) -> list[str]:
    """Extract the text of every page of ``pdf`` with pypdf."""
    from pypdf import PdfReader

    return [p.extract_text() or "" for p in PdfReader(pdf).pages]


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    pdf = Path(args[0]) if args else PDF
    fails = check_pages(read_pages(pdf))
    for f in fails:
        print(f"FAIL: {f}")
    if not fails:
        nxt = LAST_MAIN_PAGE + 1
        print(f"ok: main text ends by page {LAST_MAIN_PAGE}; References starts page {nxt}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
