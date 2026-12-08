"""Batched extrinsic projection in torch (BLUEPRINT.md sections 6 and 8.3).

Shapes follow ``[batch, detector, freq]``. Use float64 / complex128 for validation;
lower precision is a later performance choice.

Conventions
-----------
Polarisations (fixed by comparison with PyCBC ``get_fd_waveform``, IMRPhenomD,
verified to ~1e-15 in ``tests/test_sim.py``). With ``h0`` the bank waveform
(``h_+`` at iota = 0, phi_c = 0, reference distance)::

    h_+ = h0 * (1 + cos^2 iota) / 2 * exp(+2 i phi_c)
    h_x = -i * h0 * cos(iota)  * exp(+2 i phi_c)

Time. ``t_c = t_trigger + delta_tc`` is the geocentric coalescence time. The arrival
time at detector ``d`` is ``t_c + dt_d`` with ``dt_d = -(r_d . n) / c`` (PyCBC's
``time_delay_from_earth_center``): ``dt_d > 0`` means the signal reaches ``d`` after the
geocentre. Antenna patterns and delays are evaluated at ``t_c``.

Projected strain is expressed in the frame of the Phase 1 analysis segment, which
starts at ``t_trigger - before``. A bank waveform has its coalescence at t = 0, so it
is shifted by ``before + delta_tc + dt_d``::

    h_d(f) = (d_ref / d_L) (F+ h_+ + Fx h_x) exp(-2 pi i f (before + delta_tc + dt_d))

which is BLUEPRINT's ``h(f) exp(-2 pi i f (delta_tc + dt_det))`` times the constant
segment-frame ramp ``exp(-2 pi i f before)``. Phase 1's matched filter then peaks at
sample ``n`` with ``segment_start + n / fs = t_c + dt_d``.

GMST is computed with LAL once at ``t_ref`` and advanced at the sidereal rate:
``gmst(t) = gmst(t_ref) + 2 pi (t - t_ref) / T_sid``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import torch

SPEED_OF_LIGHT = 299_792_458.0  # m/s
SIDEREAL_DAY = 86_164.0905  # s
EARTH_ROTATION_RATE = 2.0 * np.pi / SIDEREAL_DAY  # rad/s


class DetectorNetwork:
    """Detector response tensors and positions, precomputed once.

    Parameters
    ----------
    detectors : sequence of str
        e.g. ``("H1", "L1")``.
    t_ref : float
        GPS reference time for GMST, s.
    dtype : torch.dtype
        Real dtype (float64 for validation).
    device : str or torch.device
    """

    def __init__(
        self,
        detectors: Sequence[str],
        t_ref: float,
        *,
        dtype: torch.dtype = torch.float64,
        device: str | torch.device = "cpu",
    ) -> None:
        import lal
        from pycbc.detector import Detector

        self.names = tuple(detectors)
        self.t_ref = float(t_ref)
        self.dtype, self.device = dtype, device
        dets = [Detector(n) for n in self.names]
        kw = {"dtype": dtype, "device": device}
        self.response = torch.tensor(np.stack([d.response for d in dets]), **kw)  # [D,3,3]
        self.location = torch.tensor(np.stack([d.location for d in dets]), **kw)  # [D,3]
        self.gmst_ref = float(lal.GreenwichMeanSiderealTime(self.t_ref))

    def gmst(self, t_gps: torch.Tensor) -> torch.Tensor:
        """Greenwich mean sidereal time (rad) at GPS times ``t_gps`` [B].

        ``t_gps`` is cast to the network dtype first: GPS times ~1e9 s need float64
        (float32 resolves only ~64 s at that magnitude).
        """
        t = torch.as_tensor(t_gps, device=self.device).to(self.dtype)
        return self.gmst_ref + EARTH_ROTATION_RATE * (t - self.t_ref)

    def antenna_patterns(
        self, ra: torch.Tensor, dec: torch.Tensor, psi: torch.Tensor, t_gps: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(F+, Fx)``, each [B, D], for sky position, polarisation and GPS time [B]."""
        gha = self.gmst(t_gps) - ra
        cg, sg = torch.cos(gha), torch.sin(gha)
        cd, sd = torch.cos(dec), torch.sin(dec)
        cp, sp = torch.cos(psi), torch.sin(psi)
        x = torch.stack([-cp * sg - sp * cg * sd, -cp * cg + sp * sg * sd, sp * cd], -1)
        y = torch.stack([sp * sg - cp * cg * sd, sp * cg + cp * sg * sd, cp * cd], -1)
        dx = torch.einsum("dij,bj->bdi", self.response, x)
        dy = torch.einsum("dij,bj->bdi", self.response, y)
        fp = torch.einsum("bi,bdi->bd", x, dx) - torch.einsum("bi,bdi->bd", y, dy)
        fc = torch.einsum("bi,bdi->bd", x, dy) + torch.einsum("bi,bdi->bd", y, dx)
        return fp, fc

    def time_delays(self, ra: torch.Tensor, dec: torch.Tensor, t_gps: torch.Tensor) -> torch.Tensor:
        """Arrival time at each detector minus geocentre arrival, s, shape [B, D]."""
        gha = self.gmst(t_gps) - ra
        n = torch.stack(
            [torch.cos(dec) * torch.cos(gha), -torch.cos(dec) * torch.sin(gha), torch.sin(dec)],
            -1,
        )
        return -torch.einsum("dk,bk->bd", self.location, n) / SPEED_OF_LIGHT


def polarizations(
    h0: torch.Tensor, inclination: torch.Tensor, phase: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(h_+, h_x)`` [B, F] from bank waveforms ``h0`` [B, F] (see module docstring)."""
    ci = torch.cos(inclination)[:, None]
    rot = torch.polar(torch.ones_like(phase), 2.0 * phase)[:, None]
    hp = h0 * rot * (1.0 + ci**2) / 2.0
    hc = -1j * h0 * rot * ci
    return hp, hc


def project(
    h0: torch.Tensor,
    freqs: torch.Tensor,
    theta: Mapping[str, torch.Tensor],
    network: DetectorNetwork,
    t_trigger: float,
    *,
    before: float,
    reference_distance: float = 1.0,
) -> torch.Tensor:
    """Detector-frame strain [B, D, F] (1/Hz) in the analysis-segment frame.

    Parameters
    ----------
    h0 : complex tensor [B, F]
        Bank waveforms at ``reference_distance`` Mpc.
    freqs : tensor [F]
        Frequencies of ``h0``, Hz.
    theta : mapping of tensors [B]
        ``luminosity_distance`` (Mpc), ``inclination``, ``ra``, ``dec``,
        ``polarization``, ``phase`` (rad), ``delta_tc`` (s).
    network : DetectorNetwork
    t_trigger : float
        GPS trigger time, s; ``t_c = t_trigger + delta_tc``.
    before : float
        Seconds from the segment start to ``t_trigger`` (3 s).
    reference_distance : float
        Distance of ``h0``, Mpc.
    """
    hp, hc = polarizations(h0, theta["inclination"], theta["phase"])
    t_c = t_trigger + theta["delta_tc"]
    fp, fc = network.antenna_patterns(theta["ra"], theta["dec"], theta["polarization"], t_c)
    dt = network.time_delays(theta["ra"], theta["dec"], t_c)
    h = fp[..., None] * hp[:, None, :] + fc[..., None] * hc[:, None, :]
    shift = before + theta["delta_tc"][:, None] + dt  # [B, D]
    h = h * torch.polar(torch.ones_like(shift)[..., None], -2 * np.pi * freqs * shift[..., None])
    return h * (reference_distance / theta["luminosity_distance"])[:, None, None]


def whiten(
    h: torch.Tensor, psd: torch.Tensor, delta_f: float, window_factor: float
) -> torch.Tensor:
    """``h / sqrt(c * S / (4 df))`` (BLUEPRINT.md 6.3); ``psd`` is [D, F]."""
    return h / torch.sqrt(window_factor * psd / (4.0 * delta_f))


def optimal_snr(h_w: torch.Tensor, window_factor: float) -> dict[str, torch.Tensor]:
    """Optimal SNRs from whitened signals [B, D, F] (section 6.2 reporting rule).

    ``h_w`` must be whitened with the window factor ``c``. Returns per-detector [B, D]
    and network [B] SNRs, ``corrected`` (as whitened) and ``uncorrected`` (whitened
    without ``c``; equal to corrected times ``sqrt(c)``).
    """
    det = torch.sqrt(torch.sum(torch.abs(h_w) ** 2, dim=-1))
    net = torch.sqrt(torch.sum(det**2, dim=-1))
    s = float(np.sqrt(window_factor))
    return {
        "detector": det,
        "network": net,
        "detector_uncorrected": det * s,
        "network_uncorrected": net * s,
    }


def matched_filter_snr(
    d_w: torch.Tensor, h_w: torch.Tensor, window_factor: float
) -> dict[str, torch.Tensor]:
    """Phase-maximised matched-filter SNR at the template's time (no time search).

    ``|<d, h>| / sqrt(<h, h>)`` per detector [B, D] and root-sum-square network [B],
    with ``d_w`` and ``h_w`` whitened with the window factor ``c``. ``uncorrected``
    entries are for whitening without ``c`` (times ``sqrt(c)``).
    """
    ip = torch.sum(torch.conj(h_w) * d_w, dim=-1)
    sigma = torch.sqrt(torch.sum(torch.abs(h_w) ** 2, dim=-1))
    det = torch.abs(ip) / sigma
    net = torch.sqrt(torch.sum(det**2, dim=-1))
    s = float(np.sqrt(window_factor))
    return {
        "detector": det,
        "network": net,
        "detector_uncorrected": det * s,
        "network_uncorrected": net * s,
    }
