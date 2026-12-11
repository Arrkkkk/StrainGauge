"""Phase 5 convention check on synthetic whitened data."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("cc", ROOT / "scripts" / "phase5_check_convention.py")
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)


def test_unit_variance_noise_and_nan():
    rng = np.random.default_rng(3)
    band = np.arange(20.0, 512.0 + 0.25, 0.25)
    d = rng.standard_normal((2, len(band))) + 1j * rng.standard_normal((2, len(band)))
    r = cc.check_datum(d, band)
    assert r["shape"] == [2, len(band)] and r["finite"]
    v = np.array(r["variance_per_component"])
    # the lowest band has about 40 bins (80 components): 5 sigma is about 0.8
    assert v.shape == (2, 8) and np.all(np.abs(v - 1) < 0.8)
    d[1, 5] = np.nan
    assert not cc.check_datum(d, band)["finite"]
