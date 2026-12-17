"""Check the page layout of paper/main.pdf.

Asserts that the main text ends on page 12 (the end of the Broader impact
statement is on page 12 and no References heading is there) and that page 13
starts, after the running header, with the References heading.

Usage: python scripts/check_paper_layout.py [path/to/main.pdf]
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "paper" / "main.pdf"
LAST_MAIN_PAGE = 12
# Last words of the Broader impact statement in main.tex.
IMPACT_END = "was also done only for O3a."
HEADER = re.compile(r"^\s*Under review as submission to TMLR\s*")


def _flat(text: str) -> str:
    """Join lines and collapse whitespace so line breaks do not matter."""
    return " ".join(text.replace("-\n", "").split())


def check(pdf: Path) -> list[str]:
    """Return a list of failures; empty when the layout is as required."""
    pages = [p.extract_text() or "" for p in PdfReader(pdf).pages]
    if len(pages) <= LAST_MAIN_PAGE:
        return [f"only {len(pages)} pages; need at least {LAST_MAIN_PAGE + 1}"]
    fails = []
    last, refs = pages[LAST_MAIN_PAGE - 1], pages[LAST_MAIN_PAGE]
    if IMPACT_END not in _flat(last):
        where = [i + 1 for i, t in enumerate(pages) if IMPACT_END in _flat(t)]
        fails.append(f"end of Broader impact not on page {LAST_MAIN_PAGE} (found on {where})")
    if re.search(r"(?m)^\s*References\s*$", last):
        fails.append(f"References heading on page {LAST_MAIN_PAGE}")
    body = HEADER.sub("", refs, count=1).lstrip()
    if not body.startswith("References"):
        fails.append(f"page {LAST_MAIN_PAGE + 1} starts with {body[:40]!r}, not 'References'")
    return fails


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    pdf = Path(args[0]) if args else PDF
    fails = check(pdf)
    for f in fails:
        print(f"FAIL: {f}")
    if not fails:
        nxt = LAST_MAIN_PAGE + 1
        print(f"ok: main text ends on page {LAST_MAIN_PAGE}; References starts page {nxt}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
