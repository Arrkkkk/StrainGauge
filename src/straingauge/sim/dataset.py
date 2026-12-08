"""On-the-fly stage-A training data on the device (BLUEPRINT.md sections 7, 8 and 10).

Bank rows are decompressed in torch, projected with fresh extrinsic parameters,
whitened with the fixed reference PSDs and summed with noise drawn directly in the
whitened domain (:func:`straingauge.sim.noise.whitened_noise`).
"""

from __future__ import annotations

import torch


def decompress_torch(
    coeffs: torch.Tensor, norms: torch.Tensor, vh: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """Torch version of :meth:`straingauge.sim.waveforms.SVDBasis.decompress`.

    Parameters
    ----------
    coeffs : complex tensor [B, r]
        SVD coefficients of the unit-norm whitened waveforms.
    norms : real tensor [B]
        Whitened norms.
    vh : complex tensor [r_max, F]
        Basis rows; the first ``r`` are used.
    weights : real tensor [F]
        Whitening weights of the basis, ``1 / sqrt(S / (4 df))``.

    Returns
    -------
    complex tensor [B, F]
        Waveforms (1/Hz) at the bank's reference distance.
    """
    r = coeffs.shape[-1]
    return (coeffs @ vh[:r]) * (norms[..., None] / weights)


STAGE_A_KEYS = ("chirp_mass", "mass_ratio", "chi_eff", "luminosity_distance", "cos_inclination")
EXTRINSIC_KEYS = (
    "luminosity_distance",
    "inclination",
    "ra",
    "dec",
    "polarization",
    "phase",
    "delta_tc",
)


def chi_eff(mass_ratio: torch.Tensor, chi1z: torch.Tensor, chi2z: torch.Tensor) -> torch.Tensor:
    """Effective aligned spin ``(m1 chi1 + m2 chi2) / (m1 + m2) = (chi1 + q chi2) / (1 + q)``."""
    return (chi1z + mass_ratio * chi2z) / (1.0 + mass_ratio)


def sample_extrinsic(
    n: int,
    luminosity_distance: tuple[float, float],
    delta_tc: tuple[float, float],
    generator: torch.Generator,
    *,
    dtype: torch.dtype = torch.float64,
) -> dict[str, torch.Tensor]:
    """Torch draw from :class:`straingauge.sim.priors.ExtrinsicPrior` (same distributions).

    ``d_L`` ∝ d² on ``luminosity_distance`` (Mpc), inclination uniform in cos,
    ``ra`` uniform on [0, 2π), ``dec`` uniform in sin, polarisation uniform on [0, π),
    phase uniform on [0, 2π), ``delta_tc`` uniform (s). Tensors are [n] on the
    generator's device.
    """
    kw = {"generator": generator, "dtype": dtype, "device": generator.device}
    u = torch.rand((7, n), **kw)
    lo, hi = luminosity_distance
    return {
        "luminosity_distance": (lo**3 + u[0] * (hi**3 - lo**3)) ** (1.0 / 3.0),
        "inclination": torch.arccos(1.0 - 2.0 * u[1]),
        "ra": 2.0 * torch.pi * u[2],
        "dec": torch.arcsin(2.0 * u[3] - 1.0),
        "polarization": torch.pi * u[4],
        "phase": 2.0 * torch.pi * u[5],
        "delta_tc": delta_tc[0] + (delta_tc[1] - delta_tc[0]) * u[6],
    }


def project_whitened(
    y: torch.Tensor,
    scale: torch.Tensor,
    freqs: torch.Tensor,
    theta: dict[str, torch.Tensor],
    network,
    t_trigger: float,
    *,
    reference_distance: float = 1.0,
) -> torch.Tensor:
    """Whitened detector strain [B, D, F] with the segment offset removed analytically.

    Equal to ``whiten(project(h0, ..., before=T), c S_d) * exp(+2 pi i f T)`` (tested),
    but the shift is ``delta_tc + dt_det`` only: the constant segment-frame ramp is
    never applied, so no large phase is built and cancelled. The data the network sees
    use the same frame (the ramp is removed from real data at the boundary).

    Geometry (antenna patterns, delays, amplitude factors) and the delay phase
    ``2 pi f shift`` are computed in float64 (``network`` must be float64) and reduced
    modulo 2π before the cast to the dtype of ``y``.

    Parameters
    ----------
    y : complex tensor [B, F]
        Bank waveform ``h0`` (h+ at iota = 0, phi_c = 0, ``reference_distance``)
        whitened by the per-bin factor that ``scale`` completes, e.g. the basis
        weights (``y = h0 * w_basis``).
    scale : real tensor [D, F]
        ``1 / (w_basis * sqrt(c S_d / (4 df)))``: turns ``y`` into strain whitened with
        detector ``d``'s PSD and the window factor ``c``.
    freqs : float64 tensor [F]
        Hz.
    theta : dict of float64 tensors [B]
        Extrinsic parameters (``EXTRINSIC_KEYS``; Mpc, rad, s).
    network : DetectorNetwork (float64)
    t_trigger : float
        GPS time, s; ``t_c = t_trigger + delta_tc``.
    """
    t_c = t_trigger + theta["delta_tc"]
    fp, fc = network.antenna_patterns(theta["ra"], theta["dec"], theta["polarization"], t_c)
    dt = network.time_delays(theta["ra"], theta["dec"], t_c)
    ci = torch.cos(theta["inclination"])[:, None]
    amp = reference_distance / theta["luminosity_distance"][:, None]
    # h = (F+ (1 + ci^2)/2 - i Fx ci) exp(2 i phi) h0 / d_L  (projection.py conventions)
    g = torch.complex(fp * (1.0 + ci**2) / 2.0, -fc * ci) * amp
    g = g * torch.polar(torch.ones_like(amp), 2.0 * theta["phase"][:, None])
    shift = theta["delta_tc"][:, None] + dt  # [B, D], s
    phi = torch.remainder(-2.0 * torch.pi * freqs * shift[..., None], 2.0 * torch.pi)
    real = torch.float64 if y.dtype == torch.complex128 else torch.float32
    ramp = torch.polar(torch.ones_like(phi, dtype=real), phi.to(real))
    return y[:, None, :] * scale.to(real) * (ramp * g[..., None].to(y.dtype))


class StageASimulator:
    """Stage-A training examples: bank intrinsics, fresh extrinsics and whitened noise.

    Parameters
    ----------
    coeffs : complex tensor [N, r]
        Compressed bank coefficients (rows available to this simulator only).
    norms : real tensor [N]
    params : float64 tensor [N, 4]
        ``(chirp_mass, mass_ratio, chi1z, chi2z)`` of the rows.
    vh : complex tensor [r_max, F]
        Bank SVD basis rows.
    basis_weights : float64 tensor [F]
        Bank basis whitening weights ``1 / sqrt(S_basis / (4 df))``.
    psd : float64 tensor [D, F]
        One-sided reference PSDs on the band (1/Hz).
    freqs : float64 tensor [F]
    network : DetectorNetwork (float64, same device)
    t_trigger : float
        Reference GPS time, s.
    window_factor : float
        Tukey power correction ``c``.
    delta_f : float
        Hz.
    luminosity_distance, delta_tc : tuple of float
        Prior bounds (Mpc, s).
    reference_distance : float
        Mpc.
    dtype : torch.dtype
        complex64 (training) or complex128 (validation of the pipeline).
    """

    def __init__(
        self,
        coeffs: torch.Tensor,
        norms: torch.Tensor,
        params: torch.Tensor,
        vh: torch.Tensor,
        basis_weights: torch.Tensor,
        psd: torch.Tensor,
        freqs: torch.Tensor,
        network,
        t_trigger: float,
        window_factor: float,
        delta_f: float,
        luminosity_distance: tuple[float, float],
        delta_tc: tuple[float, float],
        *,
        reference_distance: float = 1.0,
        dtype: torch.dtype = torch.complex64,
    ) -> None:
        real = torch.float64 if dtype == torch.complex128 else torch.float32
        self.coeffs, self.norms = coeffs.to(dtype), norms.to(real)
        self.params = params.to(torch.float64)
        self.vh = vh[: coeffs.shape[-1]].to(dtype)
        self.freqs = freqs.to(torch.float64)
        sigma = torch.sqrt(window_factor * psd / (4.0 * delta_f))
        self.scale = (1.0 / (basis_weights * sigma)).to(torch.float64)
        self.network, self.t_trigger = network, float(t_trigger)
        self.distance, self.delta_tc = tuple(luminosity_distance), tuple(delta_tc)
        self.reference_distance = float(reference_distance)
        self.dtype = dtype

    @property
    def n_rows(self) -> int:
        return int(self.coeffs.shape[0])

    def signals(self, rows: torch.Tensor, extrinsic: dict[str, torch.Tensor]) -> torch.Tensor:
        """Noise-free whitened signals [B, D, F] for bank ``rows`` and extrinsics."""
        y = (self.coeffs[rows] @ self.vh) * self.norms[rows, None]
        return project_whitened(
            y,
            self.scale,
            self.freqs,
            extrinsic,
            self.network,
            self.t_trigger,
            reference_distance=self.reference_distance,
        )

    def stage_a_theta(self, rows: torch.Tensor, ext: dict[str, torch.Tensor]) -> torch.Tensor:
        """Stage-A parameters [B, 5] (``STAGE_A_KEYS``) for bank rows and extrinsics."""
        p = self.params[rows]
        return torch.stack(
            [
                p[:, 0],
                p[:, 1],
                chi_eff(p[:, 1], p[:, 2], p[:, 3]),
                ext["luminosity_distance"],
                torch.cos(ext["inclination"]),
            ],
            dim=-1,
        )

    def sample_theta(self, n: int, generator: torch.Generator) -> torch.Tensor:
        """Prior draw of stage-A parameters [n, 5] without simulating data."""
        dev = generator.device
        rows = torch.randint(self.n_rows, (n,), generator=generator, device=dev)
        ext = sample_extrinsic(n, self.distance, self.delta_tc, generator)
        return self.stage_a_theta(rows, ext)

    def sample(
        self,
        batch: int,
        generator: torch.Generator,
        *,
        rows: torch.Tensor | None = None,
        noise: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Draw a batch.

        Rows are uniform over the available bank rows unless ``rows`` is given. Every
        random draw (rows, extrinsics, noise, in that order) comes from ``generator``.

        Returns
        -------
        dict
            ``theta`` [B, 5] float64 stage-A parameters (``STAGE_A_KEYS``),
            ``sky`` [B, 2] float64 ``(ra, dec)`` (known context), ``data`` [B, D, F]
            whitened complex data, ``snr`` [B] optimal network SNR (with ``c``),
            ``extrinsic`` (dict of [B]) and ``rows`` [B].
        """
        dev = generator.device
        if rows is None:
            rows = torch.randint(self.n_rows, (batch,), generator=generator, device=dev)
        ext = sample_extrinsic(len(rows), self.distance, self.delta_tc, generator)
        h = self.signals(rows, ext)
        snr = torch.sqrt(torch.sum(torch.abs(h) ** 2, dim=(-2, -1)))
        if noise:
            from .noise import whitened_noise

            h = h + whitened_noise(tuple(h.shape), generator, dtype=self.dtype)
        theta = self.stage_a_theta(rows, ext)
        sky = torch.stack([ext["ra"], ext["dec"]], dim=-1)
        return {"theta": theta, "sky": sky, "data": h, "snr": snr, "extrinsic": ext, "rows": rows}


def fit_signal_basis(
    sim: StageASimulator,
    rows: torch.Tensor,
    generator: torch.Generator,
    max_rank: int,
    *,
    batch: int = 2000,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-detector complex SVD basis of noise-free whitened, unit-norm signals.

    Each bank row in ``rows`` is projected once with fresh extrinsic parameters (so
    ``delta_tc`` and the detector delays cover their full range) and normalised to
    unit norm per detector; the basis is the top eigenvectors of the Gram matrix,
    accumulated in complex128.

    Returns
    -------
    vh : complex128 tensor [D, max_rank, F]
        Orthonormal rows per detector, descending eigenvalue.
    eigenvalues : float64 tensor [D, max_rank]
    """
    gram = None
    for i in range(0, len(rows), batch):
        r = rows[i : i + batch]
        ext = sample_extrinsic(len(r), sim.distance, sim.delta_tc, generator)
        x = sim.signals(r, ext).to(torch.complex128)
        x = x / torch.linalg.vector_norm(x, dim=-1, keepdim=True)
        g = torch.einsum("bdi,bdj->dij", x.conj(), x)
        gram = g if gram is None else gram + g
    evals, evecs = torch.linalg.eigh(gram)
    order = torch.argsort(evals, dim=-1, descending=True)[:, :max_rank]
    vecs = torch.stack([evecs[d][:, order[d]] for d in range(len(order))])
    vals = torch.stack([evals[d][order[d]] for d in range(len(order))])
    return vecs.conj().transpose(-2, -1), vals


def captured_fraction(vh: torch.Tensor, h: torch.Tensor, rank: int) -> torch.Tensor:
    """Fraction of each signal's power in the span of the first ``rank`` rows, [B, D].

    ``vh`` is [D, r_max, F]; ``h`` is [B, D, F].
    """
    c = torch.einsum("bdf,drf->bdr", h, vh[:, :rank].conj())
    return (c.abs() ** 2).sum(-1) / (h.abs() ** 2).sum(-1)
