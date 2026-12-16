"""Build an anonymised code archive for double-blind review.

Exports the tracked files of HEAD with ``git archive`` into a temporary directory,
drops the files that cannot be anonymised (citation metadata, the paper, CI and this
script), replaces identifying strings in the copy, then scans every text file for any
identifier that is left. Any hit fails the run with ``file:line``; otherwise the copy
is written to ``straingauge_anon.zip`` in the current directory.

The repository itself is never modified. Run it in CI (.github/workflows/anon-archive.yml).
"""

from __future__ import annotations

import io
import re
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

ANON = "ANONYMOUS"
OUT = Path("straingauge_anon.zip")

# Top-level paths left out of the archive (a trailing slash means a directory).
EXCLUDE = ("CITATION.cff", "paper/", ".github/", "scripts/make_anon_archive.py")

# Applied in order, case-insensitively: longer, more specific patterns first.
REPLACEMENTS: tuple[tuple[str, str], ...] = (
    (r"https?://github\.com/arrkkkk/straingauge(?:\.git)?", ANON),  # repository URL
    (r"github\.com/arrkkkk/straingauge(?:\.git)?", ANON),
    (r"https?://zenodo\.org/badge/github/1488378781\.svg", ANON),  # DOI badge
    (r"https?://(?:dx\.)?doi\.org/10\.5281/zenodo\.2513407[23]", ANON),  # project DOIs
    (r"10\.5281/zenodo\.2513407[23]", ANON),
    (r"https?://zenodo\.org/(?:records?|doi)/[^\s)\]\"']*2513407[23]", ANON),
    (r"2513407[23]", ANON),  # bare project record numbers
    (r"rajit[\s._-]*agrawal\w*", ANON),  # Rajit Agrawal, rajitagrawal, Kaggle rajitagrawall
    (r"agrawal,?\s*rajit", ANON),
    (r"\bR\.\s*Agrawal", ANON),
    (r"agrawal", ANON),
    (r"rajit", ANON),
    (r"arrkkkk", ANON),  # GitHub user
    (r"23bce2371", ANON),  # VIT registration number
)

# Strings that must not survive anywhere in the copy (matched case-insensitively).
FORBIDDEN = (
    "rajit",
    "agrawal",
    "arrkkkk",
    "rajitagrawall",
    "23bce2371",
    "25134072",
    "25134073",
    "1488378781",
    "github.com/arrkkkk/straingauge",
)
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
# RFC 2606 reserved domains used in test fixtures identify no one.
RESERVED_EMAIL_DOMAINS = ("example.com", "example.org", "example.net")

# README lines that point to the project's own DOI or Zenodo record.
README_DROP = re.compile(r"zenodo\.org/badge|10\.5281/zenodo\.2513407|use the DOI above", re.I)


def excluded(rel: str) -> bool:
    """True if the archive-relative path ``rel`` is left out of the archive."""
    return any(rel == e or (e.endswith("/") and rel.startswith(e)) for e in EXCLUDE)


def scrub_text(rel: str, text: str) -> str:
    """Return the anonymised content of the file at archive path ``rel``."""
    if rel == "LICENSE":
        holder = r"(?im)^(Copyright \(c\) \d{4}(?:-\d{4})?) .+$"
        text = re.sub(holder, r"\1 Anonymous authors", text)
    if rel == "README.md":
        text = "".join(ln for ln in text.splitlines(keepends=True) if not README_DROP.search(ln))
    for pattern, repl in REPLACEMENTS:
        text = re.sub(pattern, repl, text, flags=re.I)
    return text


def scan_text(rel: str, text: str) -> list[str]:
    """Return ``file:line: match`` for every identifier left in ``text``."""
    hits = []
    for n, line in enumerate(text.splitlines(), 1):
        low = line.lower()
        for term in FORBIDDEN:
            if term in low:
                hits.append(f"{rel}:{n}: {term}")
        for m in EMAIL.finditer(line):
            if m.group(0).lower().rsplit("@", 1)[1] not in RESERVED_EMAIL_DOMAINS:
                hits.append(f"{rel}:{n}: email {m.group(0)}")
    return hits


def as_text(data: bytes) -> str | None:
    """Decode ``data`` as UTF-8 text, or return None for binary content."""
    if b"\x00" in data:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def export_head(dest: Path) -> None:
    """Extract the tracked files of HEAD into ``dest`` with ``git archive`` (no .git)."""
    cmd = ["git", "archive", "--format=tar", "HEAD"]
    tar = subprocess.run(cmd, check=True, capture_output=True)
    with tarfile.open(fileobj=io.BytesIO(tar.stdout)) as tf:
        tf.extractall(dest, filter="data")


def build(root: Path) -> list[str]:
    """Remove excluded files, scrub the rest in place and return the scan hits."""
    hits: list[str] = []
    for path in sorted(p for p in root.rglob("*") if p.is_file() or p.is_symlink()):
        rel = path.relative_to(root).as_posix()
        if excluded(rel):
            path.unlink()
            continue
        text = as_text(path.read_bytes())
        if text is None:
            continue
        new = scrub_text(rel, text)
        if new != text:
            path.write_text(new, encoding="utf-8")
        hits.extend(scan_text(rel, new))
    return hits


def write_zip(root: Path, out: Path) -> int:
    """Zip every file under ``root`` (paths under ``straingauge/``); return the file count."""
    files = sorted(p for p in root.rglob("*") if p.is_file())
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            zf.write(p, Path("straingauge") / p.relative_to(root))
    return len(files)


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        export_head(root)
        hits = build(root)
        if hits:
            print(f"identifying strings found ({len(hits)}):")
            print("\n".join(hits))
            return 1
        print("scan: no hits")
        count = write_zip(root, OUT)
    print(f"{OUT}: {OUT.stat().st_size} bytes, {count} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
