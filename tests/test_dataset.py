"""Tests for the on-the-fly training data (BLUEPRINT.md sections 7, 8.4 and 10)."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from straingauge.data import load_config  # noqa: E402

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
SEED = 20261209


@pytest.fixture(scope="module")
def cfg():
    return load_config(ROOT / "configs" / "phase2.yaml")


def analytic_psd(f):
    """Smooth aLIGO-like one-sided PSD (1/Hz), as in the Phase 1 tests."""
    f = np.maximum(f, 5.0)
    return 1e-47 * ((f / 30.0) ** -8 + 2.0 + 2.0 * (f / 300.0) ** 2)


def test_decompress_torch_matches_numpy():
    from straingauge.sim.dataset import decompress_torch
    from straingauge.sim.waveforms import SVDBasis

    rng = np.random.default_rng(SEED)
    f = np.linspace(20, 512, 300)
    x = rng.standard_normal((80, 300)) + 1j * rng.standard_normal((80, 300))
    basis = SVDBasis.fit(x, 1.0 / np.sqrt(analytic_psd(f)), max_rank=40)
    c, norms = basis.compress(x, rank=30)
    ref = basis.decompress(c, norms)
    t = decompress_torch(
        torch.tensor(c), torch.tensor(norms), torch.tensor(basis.vh), torch.tensor(basis.weights)
    )
    # Same float64 arithmetic in a different order: agreement to rounding.
    assert np.allclose(t.numpy(), ref, rtol=1e-12, atol=1e-12 * np.abs(ref).max())
    t32 = decompress_torch(
        torch.tensor(c, dtype=torch.complex64),
        torch.tensor(norms, dtype=torch.float32),
        torch.tensor(basis.vh, dtype=torch.complex64),
        torch.tensor(basis.weights, dtype=torch.float32),
    )
    err = np.abs(t32.numpy() - ref).max() / np.abs(ref).max()
    log.warning("decompress float32 vs float64: max relative error %.1e", err)
    assert err < 1e-5  # float32 has ~6e-8 resolution; a 30-term sum stays well below 1e-5


def _adjacent_corr(segs):
    """Mean correlation of the real parts of neighbouring bins."""
    a, b = segs[:, :-1].real.ravel(), segs[:, 1:].real.ravel()
    return float(np.corrcoef(a, b)[0, 1])


def test_whitened_noise_matches_full_pipeline(cfg):
    """Direct whitened N(0, 1) sampling vs time-domain coloured noise -> Tukey window ->
    dt*rfft -> whitening with c*S, on 64 independent 4 s segments (126,016 values)."""
    from straingauge.data import (
        band_mask,
        to_frequency_domain,
        tukey_power_correction,
        whiten,
        whitening_diagnostics,
    )
    from straingauge.sim.noise import coloured_noise, whitened_noise

    s = cfg["segment"]
    fs, n = s["sample_rate"], int(s["duration"] * s["sample_rate"])
    rng = np.random.default_rng(SEED)
    fgrid = np.fft.rfftfreq(n, 1 / fs)
    c = tukey_power_correction(n, s["tukey_alpha"])
    full = []
    for _ in range(64):
        x = coloured_noise(fgrid, analytic_psd(fgrid), n, fs, rng)
        f, d_f = to_frequency_domain(x, fs, tukey_alpha=s["tukey_alpha"])
        m = band_mask(f, s["f_min"], s["f_max"])
        full.append(whiten(d_f, c * analytic_psd(f), f[1] - f[0])[m])
    full = np.array(full)
    gen = torch.Generator().manual_seed(SEED)
    direct = whitened_noise((64, full.shape[1]), gen, dtype=torch.complex128).numpy()

    stats = {k: whitening_diagnostics(v, f[m]) for k, v in (("full", full), ("direct", direct))}
    corr = {k: _adjacent_corr(v) for k, v in (("full", full), ("direct", direct))}
    # Analytic neighbour correlation of windowed white noise:
    # rho = sum(w^2 exp(2 pi i n / N)) / sum(w^2); Corr(Re X_k, Re X_k+1) = Re rho.
    from scipy.signal.windows import tukey

    w2 = tukey(n, s["tukey_alpha"]) ** 2
    rho = float(np.real(np.sum(w2 * np.exp(2j * np.pi * np.arange(n) / n)) / np.sum(w2)))
    for k in ("full", "direct"):
        d = stats[k]
        log.warning(
            "%s noise: var %.4f, tail ratio %.2f, AD %.2f, adjacent-bin corr %+.4f",
            k,
            d["var"],
            d["tail_ratio"],
            d["ad_stat"],
            corr[k],
        )
    log.warning("analytic adjacent-bin correlation of the Tukey window: %+.4f", rho)
    for d in stats.values():
        # Variance of the mean of 126,016 unit-variance squares: sd ~ 0.004, so a
        # [0.98, 1.02] window is 5 sigma; tails and AD use the BLUEPRINT 6.1 limits.
        assert 0.98 <= d["var"] <= 1.02
        assert 0.5 <= d["tail_ratio"] <= 2.0
    # Section 6.1 item 4: AD on the direct sampler within 3x of the full pipeline.
    assert stats["direct"]["ad_stat"] < 3 * max(stats["full"]["ad_stat"], 1.0)
    # 126,000 pairs: sd of a correlation estimate ~ 1/sqrt(126,000) = 0.0028 (bins
    # overlap, so allow 5 sd = 0.015).
    assert abs(corr["direct"]) < 0.015
    assert abs(corr["full"] - rho) < 0.015


def test_whitened_noise_dtype_and_seed():
    from straingauge.sim.noise import whitened_noise

    a = whitened_noise((3, 2, 5), torch.Generator().manual_seed(1))
    b = whitened_noise((3, 2, 5), torch.Generator().manual_seed(1))
    assert a.dtype == torch.complex64 and a.shape == (3, 2, 5)
    assert torch.equal(a, b)
