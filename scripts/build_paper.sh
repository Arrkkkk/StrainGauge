#!/usr/bin/env bash
# Build paper/main.pdf locally: regenerate numbers, figures and tables with the
# repo's .venv, then compile with tectonic (which runs BibTeX itself).
# Usage: bash scripts/build_paper.sh
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${root}"
py="${root}/.venv/bin/python"

if [ ! -x "${py}" ]; then
    echo "missing ${py}; create the .venv first" >&2
    exit 1
fi
if ! command -v tectonic >/dev/null 2>&1; then
    echo "tectonic not found; install it with: brew install tectonic" >&2
    exit 1
fi

"${py}" scripts/render_paper_numbers.py
"${py}" scripts/make_paper_figures.py
"${py}" scripts/make_paper_tables.py

cd paper
tectonic --keep-logs --keep-intermediates main.tex

"${py}" -c "import pypdf; print('pages:', len(pypdf.PdfReader('main.pdf').pages))"
