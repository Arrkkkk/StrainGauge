"""Whitened Gaussian likelihood: exact value, marginalisations and noise statistics."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

torch = pytest.importorskip("torch")

from conftest import ROOT, T_TRIGGER, analytic_psd  # noqa: E402

FREQS = np.arange(0, 2049, 0.25)
PSD = {"H1": analytic_psd(FREQS), "L1": 1.2 * analytic_psd(FREQS)}


def _setup(n, seed, intrinsic=None):
    from straingauge.data import load_config
    from straingauge.evaluate.injections import add_noise, fresh_intrinsics, injection_signals

    sim_cfg = load_config(ROOT / "configs" / "phase2.yaml")
    intr = fresh_intrinsics(sim_cfg, n, seed) if intrinsic is None else intrinsic
    sig = injection_signals(sim_cfg, FREQS, PSD, ("H1", "L1"), T_TRIGGER, intr, seed + 1)
    data = add_noise(sig, "direct", seed + 2).astype(np.complex128)
    return sim_cfg, sig, data


def _likelihood(sim_cfg, sig, data_i):
    from straingauge.likelihood import WhitenedLikelihood
    from straingauge.sim.projection import DetectorNetwork

    p, w = sim_cfg["priors"], sim_cfg["waveform"]
    return WhitenedLikelihood(
        data_i,
        sig["band"],
        sig["sigma"],
        DetectorNetwork(("H1", "L1"), T_TRIGGER),
        T_TRIGGER,
        tuple(p["delta_tc"]),
        reference_distance=w["reference_distance"],
    )


def _row(sig, i):
    return sig["h0"][i : i + 1], {k: v[i : i + 1] for k, v in sig["extrinsic"].items()}


def test_exact_log_likelihood_matches_inner_products():
    from straingauge.data.whiten import inner_product

    sim_cfg, sig, data = _setup(2, 31)
    lik = _likelihood(sim_cfg, sig, data[0])
    h0, ext = _row(sig, 0)
    h = lik.signal(h0, ext)[0]
    expect = inner_product(data[0], h) - 0.5 * inner_product(h, h)
    assert lik.log_likelihood_ratio(h0, ext)[0] == pytest.approx(expect, abs=1e-8)
    np.testing.assert_allclose(h, sig["hw"].numpy()[0], rtol=0, atol=1e-12)


@pytest.mark.parametrize("target_snr", [15.0, 40.0, 80.0])
def test_phase_and_time_marginalisation_against_brute_force(target_snr):
    """Dense grids: 512 phases and delta_tc every 1e-5 s over the 0.2 s prior, with
    the overlap summed directly (no FFT). Required |error| in log L below 1e-3."""
    from straingauge.likelihood import logmeanexp

    intr = np.array([[30.0, 0.7, 0.3, -0.2]])
    sim_cfg, sig, data = _setup(1, 41, intr)
    ext0 = {k: v.copy() for k, v in sig["extrinsic"].items()}
    lik = _likelihood(sim_cfg, sig, data[0])
    snr0 = np.sqrt(np.sum(np.abs(lik.signal(sig["h0"], ext0)) ** 2))
    ext0["luminosity_distance"] = ext0["luminosity_distance"] * snr0 / target_snr
    # put a signal at the chosen distance into the data so the peak is sharp
    lik.data = data[0] - sig["hw"].numpy()[0] + lik.signal(sig["h0"], ext0)[0]
    lik.log_noise = -0.5 * float(np.sum(np.abs(lik.data) ** 2))
    fast = lik.log_likelihood_marginalised(sig["h0"], ext0)[0]

    hb = lik._base(sig["h0"], ext0)[0]
    x = np.sum(np.conj(lik.data) * hb, axis=0)  # [F]
    t = np.arange(-0.1, 0.1 + 1e-12, 1e-5)
    phi = np.arange(512) * 2 * np.pi / 512
    lt = []
    for i in range(0, len(t), 2000):
        c = np.exp(-2j * np.pi * np.outer(t[i : i + 2000], lik.band)) @ x  # [T]
        lt.append(logmeanexp(np.real(c[:, None] * np.exp(2j * phi[None, :])), axis=-1))
    brute = logmeanexp(np.concatenate(lt)) - 0.5 * np.sum(np.abs(hb) ** 2)
    snr = np.sqrt(np.sum(np.abs(hb) ** 2))
    print(f"SNR {snr:.1f}: marginalised log L ratio {fast:.6f}, brute force {brute:.6f}")
    assert abs(fast - brute) < 1e-3


def test_log_i0_is_stable():
    from scipy import special

    from straingauge.likelihood import log_i0

    x = np.array([0.0, 1e-3, 3.0, 50.0, 700.0, 1e5])
    small = x < 500
    np.testing.assert_allclose(
        log_i0(x[small]), np.log(special.i0(x[small])), rtol=1e-12, atol=1e-15
    )
    assert np.all(np.isfinite(log_i0(x)))
    # asymptotic I0(x) ~ e^x / sqrt(2 pi x)
    assert log_i0(1e5) == pytest.approx(1e5 - 0.5 * np.log(2 * np.pi * 1e5), abs=1e-5)


def test_log_likelihood_ratio_statistics_over_300_injections():
    """z = (LLR - SNR^2 / 2) / SNR = <n, h> / SNR is exactly N(0, 1) for whitened noise
    with unit variance per real and imaginary part."""
    sim_cfg, sig, data = _setup(300, 51)
    z = np.empty(300)
    for i in range(300):
        lik = _likelihood(sim_cfg, sig, data[i])
        h0, ext = _row(sig, i)
        llr = lik.log_likelihood_ratio(h0, ext)[0]
        z[i] = (llr - sig["snr"][i] ** 2 / 2) / sig["snr"][i]
    se = z.std(ddof=1) / np.sqrt(len(z))
    ks = stats.kstest(z, "norm").pvalue
    print(
        f"z over 300 injections: mean {z.mean():.4f} (se {se:.4f}), std {z.std(ddof=1):.4f}, "
        f"KS p {ks:.3f}"
    )
    assert abs(z.mean()) < 3 * se
    assert 0.9 <= z.std(ddof=1) <= 1.1
    assert ks > 0.01
