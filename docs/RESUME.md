# Resuming work after a fresh clone (macOS)

Written 2026-12-18, before the local copy was deleted. Planned resume: 2027-01-04.

## 1. Clone and create the environment

```bash
git clone https://github.com/Arrkkkk/StrainGauge.git
cd StrainGauge

# The project requires Python >=3.11,<3.14; the last local .venv used 3.12.
brew list python@3.12 >/dev/null 2>&1 || brew install python@3.12
"$(brew --prefix python@3.12)/bin/python3.12" -m venv .venv
.venv/bin/python -m pip install --upgrade pip

# Dependencies as pyproject.toml pins them: core + ml + dev extras.
.venv/bin/pip install -e ".[ml,dev]"
# Not in pyproject; the paper build and layout check need it (same pin as CI).
.venv/bin/pip install pypdf==7.4.1
# Optional, only for the PE comparisons: .venv/bin/pip install -e ".[pe]"
```

## 2. Install the git hooks

```bash
bash scripts/install_hooks.sh
```

This copies `scripts/hooks/commit-msg` into `.git/hooks/`. It rejects commit
messages that contain attribution trailers.

## 3. Build the paper

```bash
command -v tectonic >/dev/null 2>&1 || brew install tectonic
bash scripts/build_paper.sh
.venv/bin/python scripts/check_paper_layout.py
```

`build_paper.sh` regenerates the numbers, figures (`paper/figures/`) and tables
(`paper/tables/`) from tracked inputs, then compiles `paper/main.pdf`. None of
them are tracked, so they all have to be rebuilt after a fresh clone.

## 4. Run the tests

```bash
.venv/bin/ruff check . && .venv/bin/ruff format --check .
.venv/bin/pytest -q                    # full suite; needs internet for GWOSC tests
.venv/bin/pytest -q -m "not network"   # offline subset
```

## 5. Before every push

```bash
bash scripts/pre_push_gate.sh   # must end with GATE PASSED
```

## What was not in git

`data/` (≈2.4 GB: waveform banks, SVD basis, model weights, Kaggle run outputs),
`checkpoints/` and `outputs/` were local only. The paper and test suite don't
need them. The trained weights and run outputs are on Kaggle. If you didn't
keep a copy of these folders, you'd have to regenerate them through the
pipeline (BLUEPRINT.md) or download them again from Kaggle.

## Remaining paper work

1. **Your own read-through** of the built `paper/main.pdf`, start to finish.
2. **An outside reader**: send the PDF to someone who hasn't seen the project and
   fold in their comments.
3. **Submission (TMLR, double-blind):**
   - Run the `anon-archive` workflow (Actions → anon-archive → Run workflow). It
     builds `straingauge_anon.zip`, scans it for identifiers and fails above
     95 MB. Download the artifact and check its contents by hand.
   - Resolve `% SUBMISSION TODO` in `paper/main.tex` (checksums of the
     reference PSD, weights and threshold file go in the anonymised archive).
   - PDF checks: anonymous build (no `[preprint]`/`[accepted]` option), no
     author names or identifying links, the layout check passes, fonts embedded,
     page count within the TMLR limit, and the `paper` workflow is green.
   - OpenReview: fill in the TMLR submission form (title, abstract, keywords,
     PDF, anonymised supplementary zip, conflicts of interest).
   - Action editor: suggest action editors with relevant expertise
     (simulation-based inference / gravitational-wave data analysis) on the form.
