# Paper

LaTeX source for the TMLR submission. `PLAN.md` is the submission plan and `claims.md` the frozen claims table.

## Building the PDF

No local TeX install is needed. The `paper` GitHub Actions workflow (`.github/workflows/paper.yml`) builds `main.tex` with latexmk on every push that touches `paper/` or `scripts/render_paper_numbers.py`, and uploads `main.pdf` as the `paper-pdf` artifact. Download it from the workflow run's page under Actions, or with:

```bash
gh run download --name paper-pdf
```

With a local TeX Live, `cd paper && latexmk -pdf main.tex` gives the same result.

## Numbers

Every number in the text is a macro from `numbers.tex`, which is generated; do not edit it by hand. After any change to `docs/results/phase5/summary.json` or `post_hoc.json`, regenerate and commit it:

```bash
python scripts/render_paper_numbers.py
```

Each macro's comment names its JSON key and rounding. `tests/test_render_paper_numbers.py` fails if the committed file is out of date.

## Style files

`tmlr.sty`, `tmlr.bst`, `fancyhdr.sty` and `math_commands.tex` are copied unmodified from the official TMLR style repository, https://github.com/JmlrOrg/tmlr-style-file (commit 7bf90efe), linked from the TMLR author guide at https://jmlr.org/tmlr/author-guide.html. They are under the Apache License 2.0; see `LICENSE-tmlr-style`.

The submission uses the package's default anonymous mode. Use `\usepackage[preprint]{tmlr}` for a preprint and `[accepted]` for the camera-ready version.
