"""Profiled residual for the Phase 4d scores S_A and S_B (BLUEPRINT 14.8, amendment A2).

Stage A infers ``theta_A = (Mc, q, chi_eff, d_L, cos iota)``. The residual
``r = d_w - h_w`` needs a full waveform, so A2 fixes the four parameters the flow does
not infer:

- **spin split:** ``chi1z`` is the midpoint ``(a + b) / 2`` of the feasible segment
  ``[a, b]`` given ``(q, chi_eff)`` (``sim.stage_a_prior.chi1_segment``; the median of
  the Phase 4b conditional prior of ``draw_spins``), ``chi2z = ((1 + q) chi_eff -
  chi1z) / q``. If the segment is empty, equal spins ``chi1z = chi2z = chi_eff``
  (counted as a fallback);
- **psi:** a fixed grid of 16 values ``k pi / 16``, k = 0..15;
- **delta_tc:** from the joint detector-aligned overlap series ``|c(t_j)|`` over the
  ``delta_tc`` prior at native sample resolution (``WhitenedLikelihood.overlap_series``
  with ``n_fft = fs / df``);
- **phi_c:** analytic, ``phi_c = -arg(c) / 2`` (the model carries ``exp(2 i phi_c)``);
- no free amplitude: ``d_L`` and ``cos iota`` are the medians. The fit criterion is the
  profile likelihood ``<d, h> - <h, h> / 2`` maximised over psi and delta_tc, with phi_c
  analytic (``<h, h>`` does not depend on phi_c, so the phase maximum is ``|c|``). The first
  wording of A2, the maximum of ``<d, h>`` alone, failed the noiseless-recovery test and
  was replaced before any calibration score existed.

psi, phi_c and delta_tc are shared by the detectors; each detector has its own response
(ra and dec as known context). Calibration and evaluation rows use the same function.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..likelihood import WhitenedLikelihood
from ..sim.stage_a_prior import chi1_segment

N_PSI = 16


def spin_split(q: float, chi_eff: float, chi: tuple[float, float]) -> tuple[float, float, bool]:
    """``(chi1z, chi2z, fallback)`` by the A2 rule."""
    a, b = chi1_segment(np.asarray(q), np.asarray(chi_eff), chi)
    a, b = float(a), float(b)
    if b < a:
        return float(chi_eff), float(chi_eff), True
    c1 = 0.5 * (a + b)
    return c1, ((1.0 + q) * chi_eff - c1) / q, False


def profile_residual(
    data: np.ndarray,
    theta_hat: np.ndarray,
    ra: float,
    dec: float,
    *,
    h0_fn: Any,
    band: np.ndarray,
    sigma: np.ndarray,
    network: Any,
    t_trigger: float,
    delta_tc: tuple[float, float],
    chi: tuple[float, float],
    fs: float,
    reference_distance: float = 1.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Residual ``d - h`` [D, F] at the profiled template, and the fitted values.

    Parameters
    ----------
    data : complex ndarray [D, F]
        Training-frame whitened datum.
    theta_hat : ndarray [5]
        ``(Mc, q, chi_eff, d_L, cos iota)`` (detector-frame Msun, Mpc).
    h0_fn : callable
        ``h0_fn(intrinsic [4]) -> complex [F]``: the bank-convention waveform on ``band``
        (``sim.waveforms.band_waveform`` in production).
    fs : float
        Sample rate, Hz: the ``delta_tc`` grid spacing is ``1 / fs``.
    """
    mc, q, chi_eff, d_l, cos_i = (float(v) for v in theta_hat)
    c1, c2, fallback = spin_split(q, chi_eff, chi)
    h0 = np.asarray(h0_fn(np.array([mc, q, c1, c2])), dtype=np.complex128)
    lik = WhitenedLikelihood(
        data, band, sigma, network, t_trigger, delta_tc, reference_distance=reference_distance
    )
    psi = np.arange(N_PSI) * np.pi / N_PSI
    ext = {
        "luminosity_distance": np.full(N_PSI, d_l),
        "inclination": np.full(N_PSI, np.arccos(np.clip(cos_i, -1.0, 1.0))),
        "ra": np.full(N_PSI, ra),
        "dec": np.full(N_PSI, dec),
        "polarization": psi,
    }
    hb = lik._base(np.repeat(h0[None], N_PSI, axis=0), ext)  # [16, D, F], phase = dt = 0
    n_fft = int(round(fs / lik.df))
    mag, t = lik.overlap_series(hb, n_fft)  # [16, J]
    hh = np.sum(np.abs(hb) ** 2, axis=(-2, -1))  # [16], independent of phi_c and delta_tc
    k, j = np.unravel_index(int(np.argmax(mag - 0.5 * hh[:, None])), mag.shape)
    dt = float(t[j])
    one = {key: v[k : k + 1] for key, v in ext.items()}
    one["phase"] = np.zeros(1)
    one["delta_tc"] = np.array([dt])
    h_t = lik.signal(h0[None], one)[0]  # [D, F] at phi_c = 0
    c = np.sum(np.conj(lik.data) * h_t)
    phi = float(-np.angle(c) / 2.0)
    h = h_t * np.exp(2j * phi)
    info = {
        "chi1z": c1,
        "chi2z": c2,
        "spin_fallback": fallback,
        "psi": float(psi[k]),
        "delta_tc": dt,
        "phase": phi % np.pi,
        "overlap": float(np.abs(c)),
        "log_likelihood_ratio": float(np.abs(c) - 0.5 * hh[k]),
        "overlap_series_peak": float(mag[k, j]),
    }
    return lik.data - h, info


def flow_samples_log_q(
    model: Any, data: np.ndarray, sky: np.ndarray, n: int, seed: int, device: Any = "cpu"
) -> tuple[np.ndarray, np.ndarray]:
    """``n`` flow samples [n, P] (physical units) and their ``log q`` [n] in the flow's
    standardised parameter space (z-space, no Jacobian; BLUEPRINT 14.8.2 item 6).

    The base samples are drawn exactly as ``robustness.paired.shared_z_samples`` draws
    them (torch generator seeded with ``seed``), so the samples are identical to it.
    """
    import torch

    model.eval()
    with torch.no_grad():
        d = torch.as_tensor(data[None], device=device)
        k = torch.as_tensor(sky[None], device=device)
        ctx = model.context(d, k)
        dist = model.flow(ctx)
        p = dist.base.mean.shape[-1]
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        z0 = torch.randn((n, 1, p), generator=g, dtype=ctx.dtype).to(device)
        z = dist.transform.inv(z0)
        log_q = dist.log_prob(z)[:, 0]
        theta = model.params.inverse(z).transpose(0, 1)[0]
    return theta.cpu().numpy().astype(np.float64), log_q.double().cpu().numpy()


def flow_log_q_at(
    model: Any, data: np.ndarray, sky: np.ndarray, theta: np.ndarray, device: Any = "cpu"
) -> np.ndarray:
    """``log q`` [n] in the flow's standardised space (z-space, no Jacobian) at given
    physical samples ``theta`` [n, P] (for stored samples; 14.8.2 item 6)."""
    import torch

    model.eval()
    with torch.no_grad():
        d = torch.as_tensor(data[None], device=device)
        k = torch.as_tensor(sky[None], device=device)
        ctx = model.context(d, k)
        dist = model.flow(ctx)
        z, _ = model.params.forward(
            torch.as_tensor(np.asarray(theta, dtype=np.float64), device=device)
        )
        log_q = dist.log_prob(z.to(ctx.dtype)[:, None, :])[:, 0]
    return log_q.double().cpu().numpy()
