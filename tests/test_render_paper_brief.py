"""Drafting-brief renderer (scripts/render_paper_brief.py) and paper/main.md."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rpb", ROOT / "scripts" / "render_paper_brief.py")
rpb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rpb)

BRIEF = ROOT / "paper" / "main.md"
NUMBERS = ROOT / "paper" / "numbers.tex"


def _outside_blocks(text: str) -> str:
    return rpb.BLOCK.sub("", text)


def _macro_values() -> dict[str, str]:
    pat = re.compile(r"\\newcommand\{\\(\w+)\}\{(.*)\} % ")
    return dict(pat.findall(NUMBERS.read_text()))


def test_committed_brief_is_current():
    text = BRIEF.read_text()
    assert rpb.render(text, rpb.load()) == text, "run: python scripts/render_paper_brief.py"
    assert rpb.main(["--check"]) == 0


def test_numbers_block_equals_numbers_tex():
    body = re.search(r"BEGIN GENERATED: numbers -->\n(.*?)<!-- END", BRIEF.read_text(), re.S)
    rows = dict(re.findall(r"^\| `\\(\w+)` \| `(.*?)` \|", body.group(1), re.M))
    assert rows == _macro_values()


# Macros whose value is a pre-registered design constant, not a result: EoneLimit is the
# frozen E1 limit 0.05 (BLUEPRINT 14.10 item 7), which also equals the frozen 0.05 s gate
# extension, so it legitimately appears in the fact sheet. AlphaOthreeA and AlphaOthreeB are
# the pre-registered significance levels (BLUEPRINT 14.10 item 7, 14.12 (e)).
DESIGN_CONSTANTS = {"EoneLimit", "AlphaOthreeA", "AlphaOthreeB"}


def test_no_macro_value_typed_outside_generated_blocks():
    outside = _outside_blocks(BRIEF.read_text())
    for name, value in _macro_values().items():
        if name in DESIGN_CONSTANTS:
            continue
        if re.fullmatch(r"-?\d+\.\d+", value):  # decimal values only; integers are too common
            assert not re.search(rf"(?<![\d.]){re.escape(value)}(?![\d])", outside), name


def test_unknown_and_missing_blocks_fail():
    d = rpb.load()
    with pytest.raises(KeyError, match="unknown generated block"):
        rpb.render("<!-- BEGIN GENERATED: nope -->\n<!-- END GENERATED: nope -->", d)
    with pytest.raises(KeyError, match="lacks generated blocks"):
        rpb.render("no blocks here", d)


def test_text_outside_blocks_is_unchanged(tmp_path):
    text = BRIEF.read_text()
    stale = text.replace("BEGIN GENERATED: tests -->\n", "BEGIN GENERATED: tests -->\nstale\n", 1)
    assert _outside_blocks(rpb.render(stale, rpb.load())) == _outside_blocks(text)
    p = tmp_path / "main.md"
    p.write_text(stale)
    assert rpb.main(["--brief", str(p), "--check"]) == 1
    assert rpb.main(["--brief", str(p)]) == 0 and p.read_text() == text


def test_labels():
    assert rpb.label("summary", ("tests", "E1", "rate")) == "confirmatory"
    assert rpb.label("summary", ("arms", "R0")) == "descriptive"
    assert rpb.label("o3b", ("descriptive", "arms")) == "descriptive"
    assert rpb.label("o3b", ("tests", "F4", "n")).startswith("confirmatory")
    assert rpb.label("post_hoc", ("bins_by_status",)) == "post hoc"
    assert rpb.label("posthoc_o3a", ("median_bias",)) == "post hoc"
    assert rpb.label("sim", ("confirmatory",)) == "simulation"


def test_every_test_is_rendered():
    body = re.search(r"BEGIN GENERATED: tests -->\n(.*?)<!-- END", BRIEF.read_text(), re.S)
    ids = re.findall(r"^\| ([EF]\d) \|", body.group(1), re.M)
    assert ids == ["E1", "E2", "E3", "E4", "F1", "F2", "F3", "F4", "F5"]
