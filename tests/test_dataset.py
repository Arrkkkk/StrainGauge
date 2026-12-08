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


# --------------------------------------------------------------------------- simulator

T_TRIGGER = 1242459857.4  # GW190521_074359 (any GPS time would do)


@pytest.fixture(scope="module")
def setup(cfg):
    """12 bank-convention waveforms, an exact (full-rank) basis and two analytic PSDs."""
    from straingauge.data import tukey_power_correction
    from straingauge.sim.priors import INTRINSIC_KEYS, priors_from_config
    from straingauge.sim.projection import DetectorNetwork
    from straingauge.sim.waveforms import (
        SVDBasis,
        band_frequencies,
        band_waveform,
        whitening_weights,
    )

    s, w = cfg["segment"], cfg["waveform"]
    band = band_frequencies(s["f_min"], s["f_max"], w["delta_f"])
    intr, _ = priors_from_config(cfg)
    draw = intr.sample(12, np.random.default_rng(SEED))
    params = np.stack([draw[k] for k in INTRINSIC_KEYS], axis=1)
    h0 = np.stack([band_waveform(t, w, band) for t in params]).astype(complex)
    psd = np.stack([analytic_psd(band), 1.3 * analytic_psd(band * 1.05)])
    basis = SVDBasis.fit(h0, whitening_weights(psd[0], w["delta_f"]), max_rank=12)
    coeffs, norms = basis.compress(h0)
    c = tukey_power_correction(int(s["duration"] * s["sample_rate"]), s["tukey_alpha"])
    return {
        "band": band,
        "h0": basis.decompress(coeffs, norms),
        "params": params,
        "psd": psd,
        "basis": basis,
        "coeffs": coeffs,
        "norms": norms,
        "c": c,
        "net": DetectorNetwork(("H1", "L1"), T_TRIGGER),
    }


def _simulator(cfg, st, dtype):
    from straingauge.sim.dataset import StageASimulator

    p = cfg["priors"]
    return StageASimulator(
        torch.tensor(st["coeffs"]),
        torch.tensor(st["norms"]),
        torch.tensor(st["params"]),
        torch.tensor(st["basis"].vh),
        torch.tensor(st["basis"].weights),
        torch.tensor(st["psd"]),
        torch.tensor(st["band"]),
        st["net"],
        T_TRIGGER,
        st["c"],
        cfg["waveform"]["delta_f"],
        tuple(p["luminosity_distance"]),
        tuple(p["delta_tc"]),
        dtype=dtype,
    )


def _reference(cfg, st, rows, ext):
    """projection.py route: project in the segment frame (before = 3 s), whiten with
    c * S, then remove the segment ramp exp(-2 pi i f * 3 s), all in float64."""
    from straingauge.sim.projection import project, whiten

    before = cfg["segment"]["before"]
    f = torch.tensor(st["band"])
    h = project(torch.tensor(st["h0"][rows]), f, ext, st["net"], T_TRIGGER, before=before)
    hw = whiten(h, torch.tensor(st["psd"]), cfg["waveform"]["delta_f"], st["c"])
    return hw * torch.polar(torch.ones_like(f), 2 * np.pi * f * before)


def test_simulator_reproduces_projection_route(cfg, setup):
    st = setup
    gen = torch.Generator().manual_seed(SEED)
    out = _simulator(cfg, st, torch.complex128).sample(12, gen, noise=False)
    ref = _reference(cfg, st, out["rows"].numpy(), out["extrinsic"])
    err = (torch.abs(out["data"] - ref).amax(-1) / torch.abs(ref).amax(-1)).max().item()
    log.warning("offset-removed float64 vs project(before=3 s) * ramp removal: %.1e", err)
    # Both float64. The reference builds and cancels a phase of 2 pi * 512 Hz * 3 s
    # ~ 1e4 rad, which carries ~1e4 * 1e-16 ~ 1e-12 absolute phase error.
    assert err < 1e-10


def test_simulator_float32_matches_float64(cfg, setup):
    st = setup
    a = _simulator(cfg, st, torch.complex128).sample(
        12, torch.Generator().manual_seed(SEED), noise=False
    )
    b = _simulator(cfg, st, torch.complex64).sample(
        12, torch.Generator().manual_seed(SEED), noise=False
    )
    assert b["data"].dtype == torch.complex64
    assert torch.equal(a["rows"], b["rows"])
    diff = torch.abs(b["data"].to(torch.complex128) - a["data"])
    err = (diff.amax(-1) / torch.abs(a["data"]).amax(-1)).max().item()
    rel_power = (diff.pow(2).sum((-2, -1)) / a["data"].abs().pow(2).sum((-2, -1))).max().item()
    log.warning("float32 vs float64 signal: max rel error %.1e, error power %.1e", err, rel_power)
    # float32 resolution 6e-8 per factor and a ~10-factor product; 1e-5 leaves margin
    # and is far below the unit noise level for SNRs < 1e5.
    assert err < 1e-5
    assert torch.allclose(a["snr"], b["snr"].double(), rtol=1e-5)


def test_simulator_noise_and_parameters(cfg, setup):
    from straingauge.sim.dataset import chi_eff
    from straingauge.sim.priors import component_masses

    st = setup
    sim = _simulator(cfg, st, torch.complex64)
    a = sim.sample(64, torch.Generator().manual_seed(3))
    b = sim.sample(64, torch.Generator().manual_seed(3))
    assert torch.equal(a["data"], b["data"])  # deterministic for a fixed seed
    clean = sim.signals(a["rows"], a["extrinsic"])
    n = (a["data"] - clean).numpy()
    assert abs(np.var(n.real) - 1) < 0.05 and abs(np.var(n.imag) - 1) < 0.05
    m1, m2 = component_masses(st["params"][:, 0], st["params"][:, 1])
    ref = (m1 * st["params"][:, 2] + m2 * st["params"][:, 3]) / (m1 + m2)
    p = torch.tensor(st["params"])
    assert np.allclose(chi_eff(p[:, 1], p[:, 2], p[:, 3]).numpy(), ref, rtol=1e-12)
    th = a["theta"].numpy()
    assert th.shape == (64, 5) and a["sky"].shape == (64, 2)
    assert np.allclose(th[:, 4], np.cos(a["extrinsic"]["inclination"].numpy()))
    opt = torch.sqrt((clean.abs() ** 2).sum((-2, -1)))
    assert torch.allclose(a["snr"], opt, rtol=1e-6)


def test_torch_extrinsic_prior_matches_numpy_prior(cfg):
    from scipy import stats

    from straingauge.sim.dataset import sample_extrinsic
    from straingauge.sim.priors import priors_from_config

    _, extr = priors_from_config(cfg)
    p = cfg["priors"]
    t = sample_extrinsic(
        20000,
        tuple(p["luminosity_distance"]),
        tuple(p["delta_tc"]),
        torch.Generator().manual_seed(SEED),
    )
    for k, prior in extr.components.items():
        pv = stats.kstest(t[k].numpy(), prior.cdf).pvalue
        # Seven tests at a fixed seed; under the null each p is uniform, so 1e-3
        # rejects a correct sampler with probability < 1%.
        assert pv > 1e-3, (k, pv)


def test_fit_signal_basis_is_orthonormal_and_captures_fit_set(cfg, setup):
    from straingauge.sim.dataset import captured_fraction, fit_signal_basis, sample_extrinsic

    sim = _simulator(cfg, setup, torch.complex128)
    rows = torch.arange(12).repeat(5)  # 60 projections of 12 waveforms
    vh, ev = fit_signal_basis(sim, rows, torch.Generator().manual_seed(1), 80, batch=25)
    assert vh.shape == (2, 80, len(setup["band"])) and torch.all(ev[:, :-1] >= ev[:, 1:])
    eye = torch.eye(80, dtype=torch.complex128)
    assert torch.allclose(vh @ vh.conj().transpose(-2, -1), eye.expand(2, 80, 80), atol=1e-10)
    # Rank 80 > 60 fitted signals: their span is captured exactly (same generator seed
    # reproduces the extrinsics drawn during the fit).
    gen = torch.Generator().manual_seed(1)
    ext = [sample_extrinsic(m, sim.distance, sim.delta_tc, gen) for m in (25, 25, 10)]
    ext = {k: torch.cat([e[k] for e in ext]) for k in ext[0]}
    frac = captured_fraction(vh, sim.signals(rows, ext), 80)
    assert torch.allclose(frac, torch.ones_like(frac), atol=1e-10)
    assert torch.all(captured_fraction(vh, sim.signals(rows, ext), 10) <= 1 + 1e-12)
