"""Scrub and scan of the anonymised review archive (scripts/make_anon_archive.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("maa", ROOT / "scripts" / "make_anon_archive.py")
maa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(maa)

# A small in-memory fixture: archive path -> content.
FIXTURE = {
    "LICENSE": "MIT License\n\nCopyright (c) 2026 Rajit Agrawal\n",
    "README.md": (
        "# StrainGauge\n"
        "[![DOI](https://zenodo.org/badge/github/1488378781.svg)](https://doi.org/10.5281/zenodo.25134072)\n"
        "Glitch labels: Gravity Spy (Zenodo record 5649212).\n"
        "To cite this work, use the DOI above.\n"
    ),
    "configs/k.yaml": "dir: /kaggle/input/datasets/rajitagrawall/bank\n",
    "notebooks/n.ipynb": '{"source": ["!git clone https://github.com/Arrkkkk/StrainGauge /w"]}\n',
    "pyproject.toml": 'authors = [{ name = "Rajit Agrawal" }]\n# Agrawal, R. and AGRAWAL R.\n',
    "docs/x.json": '"/Users/rajitagrawal/StrainGauge/a.json": "ab12"\n',
}


def test_excluded_paths():
    for rel in ("CITATION.cff", "paper/main.tex", ".github/workflows/ci.yml",
                "scripts/make_anon_archive.py"):  # fmt: skip
        assert maa.excluded(rel)
    for rel in ("README.md", "scripts/make_paper_tables.py", "papers.md"):
        assert not maa.excluded(rel)


def test_scrub_removes_every_planted_identifier():
    out = {rel: maa.scrub_text(rel, t) for rel, t in FIXTURE.items()}
    assert "Copyright (c) 2026 Anonymous authors" in out["LICENSE"]
    assert "zenodo.org/badge" not in out["README.md"]
    assert "use the DOI above" not in out["README.md"]
    assert "Zenodo record 5649212" in out["README.md"]  # third-party data record kept
    assert out["configs/k.yaml"] == "dir: /kaggle/input/datasets/ANONYMOUS/bank\n"
    assert "!git clone ANONYMOUS /w" in out["notebooks/n.ipynb"]
    assert 'name = "ANONYMOUS"' in out["pyproject.toml"]
    for rel, text in out.items():
        assert maa.scan_text(rel, text) == [], rel


def test_scan_fails_on_planted_name_and_email():
    # Built at runtime so the archive's own scan does not see an address in this file.
    addr = "someone" + "@" + "gmail.com"
    hits = maa.scan_text("src/a.py", f"x = 1\n# by Rajit\nmail = '{addr}'\n")
    assert hits == ["src/a.py:2: rajit", f"src/a.py:3: email {addr}"]
    assert maa.scan_text("t.py", "23BCE2371\n") == ["t.py:1: 23bce2371"]
    assert maa.scan_text("t.py", 'user.email = "t@example.com"\n') == []  # reserved domain


def test_as_text_skips_binary():
    assert maa.as_text(b"\x89PNG\x00\x01") is None
    assert maa.as_text("é".encode()) == "é"
