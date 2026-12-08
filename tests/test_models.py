"""Tests for the parameter map, embedding and posterior flow (BLUEPRINT.md section 9)."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("zuko")

BOUNDS = [(15.0, 60.0), (0.125, 1.0), (-0.9, 0.9), (100.0, 2000.0), (-1.0, 1.0)]
SMALL = {
    "embedding": {"rank": 6, "width": 32, "blocks": 2, "out_features": 8},
    "flow": {"transforms": 2, "bins": 8, "hidden": [32, 32]},
}


def _uniform(n, bounds, gen):
    b = torch.tensor(bounds, dtype=torch.float64)
    return b[:, 0] + (b[:, 1] - b[:, 0]) * torch.rand(n, len(b), generator=gen, dtype=torch.float64)


def test_parameter_map_round_trip_and_jacobian():
    from straingauge.models.transforms import ParameterMap

    gen = torch.Generator().manual_seed(0)
    pm = ParameterMap(BOUNDS)
    pm.fit(_uniform(5000, BOUNDS, gen))
    x = _uniform(200, BOUNDS, gen)
    z, logdet = pm(x)
    assert torch.allclose(pm.inverse(z), x, rtol=0, atol=1e-10 * 2000)
    # Elementwise map: log|det J| = sum of log|dz_i/dx_i|; compare with autograd.
    xg = x[:5].clone().requires_grad_(True)
    jac = torch.autograd.functional.jacobian(lambda t: pm(t)[0].sum(0), xg)  # [P, 5, P]
    diag = torch.stack([jac[i, :, i] for i in range(len(BOUNDS))], -1)
    assert torch.allclose(torch.log(diag.abs()).sum(-1), logdet[:5], rtol=1e-10)
    # Standardised logits of the fitting sample have zero mean and unit std.
    zf, _ = pm(_uniform(5000, BOUNDS, torch.Generator().manual_seed(0)))
    assert torch.allclose(zf.mean(0), torch.zeros(5, dtype=torch.float64), atol=1e-10)


def test_periodic_mapping_wraps():
    """Stage-B periodic parameters (ra, polarization, phase): x and x + k*period map to
    the same point, and the inverse returns the wrapped value."""
    from straingauge.models.transforms import ParameterMap, wrap_periodic

    bounds = [(0.0, 2 * np.pi), (0.0, np.pi), (0.0, 2 * np.pi)]
    pm = ParameterMap(bounds, periodic=[True, True, True])
    x = _uniform(100, bounds, torch.Generator().manual_seed(1))
    shift = torch.tensor([2 * np.pi, -np.pi, 4 * np.pi], dtype=torch.float64)
    z0, l0 = pm(x)
    z1, l1 = pm(x + shift)
    assert torch.allclose(z0, z1, atol=1e-9) and torch.allclose(l0, l1, atol=1e-9)
    assert torch.allclose(pm.inverse(z1), x, atol=1e-9)
    w = wrap_periodic(torch.tensor([-0.5, 7.0], dtype=torch.float64), 0.0, 2 * np.pi)
    assert torch.allclose(w, torch.tensor([2 * np.pi - 0.5, 7.0 - 2 * np.pi], dtype=torch.float64))


def test_basis_initialised_projection_equals_complex_projection():
    from straingauge.models.embedding import DetectorProjection

    gen = torch.Generator().manual_seed(2)
    a = torch.randn(2, 30, 30, dtype=torch.complex128, generator=gen)
    vh = torch.linalg.qr(a)[0][:, :, :6].transpose(-2, -1).conj()  # [D=2, r=6, F=30]
    proj = DetectorProjection(2, 30, 6).double()
    proj.init_from_basis(vh)
    x = torch.randn(4, 2, 30, dtype=torch.complex128, generator=gen)
    c = torch.einsum("bdf,drf->bdr", x, vh.conj())
    expected = torch.cat([c.real, c.imag], dim=-1).flatten(1)
    assert torch.allclose(proj(x), expected, atol=1e-12)


@pytest.fixture(scope="module")
def model():
    from straingauge.models.flow import PosteriorModel

    torch.manual_seed(0)
    m = PosteriorModel(BOUNDS, 2, 30, SMALL["embedding"], SMALL["flow"])
    m.params.fit(_uniform(2000, BOUNDS, torch.Generator().manual_seed(3)))
    return m


def test_shapes_and_dtypes(model):
    gen = torch.Generator().manual_seed(4)
    data = torch.randn(7, 2, 30, dtype=torch.complex64, generator=gen)
    sky = torch.rand(7, 2, generator=gen, dtype=torch.float64)
    theta = _uniform(7, BOUNDS, gen)
    assert model.context(data, sky).shape == (7, 8 + 3)
    lp = model.log_prob(theta, data, sky)
    assert lp.shape == (7,) and lp.dtype == torch.float32 and torch.isfinite(lp).all()
    s = model.sample(11, data, sky)
    assert s.shape == (7, 11, 5) and s.dtype == torch.float64
    lo, hi = torch.tensor(BOUNDS, dtype=torch.float64).T
    assert torch.all((s > lo) & (s < hi))  # logit map: every sample inside the box


def test_log_prob_normalised_in_physical_units():
    """One parameter (d_L in [100, 2000] Mpc): exp(log q) integrates to 1 over the
    physical range, which checks the logit and standardisation Jacobian."""
    from straingauge.models.flow import PosteriorModel

    torch.manual_seed(5)
    m = PosteriorModel([(100.0, 2000.0)], 2, 30, SMALL["embedding"], SMALL["flow"]).double()
    m.params.fit(_uniform(2000, [(100.0, 2000.0)], torch.Generator().manual_seed(6)))
    gen = torch.Generator().manual_seed(7)
    data = torch.randn(1, 2, 30, dtype=torch.complex128, generator=gen)
    sky = torch.rand(1, 2, generator=gen, dtype=torch.float64)
    # Integrate in logit space, where the density is smooth on a finite grid:
    # int q(x) dx = int q(x(y)) dx/dy dy.
    y = torch.linspace(-30, 30, 200001, dtype=torch.float64)[:, None]
    x = 100.0 + 1900.0 * torch.sigmoid(y)
    with torch.no_grad():
        lp = m.log_prob(x, data.expand(len(x), 2, 30), sky.expand(len(x), 2))
    dxdy = 1900.0 * torch.sigmoid(y) * torch.sigmoid(-y)
    integral = torch.trapezoid(torch.exp(lp) * dxdy[:, 0], y[:, 0]).item()
    assert abs(integral - 1.0) < 1e-4  # trapezoid error on a smooth density ~1e-8


def test_sample_log_prob_consistency(model):
    """Samples and log_prob describe the same density: log q is finite at the samples,
    its sample mean respects Gibbs' inequality against the uniform density, and it
    exceeds the mean of log q at uniform points."""
    gen = torch.Generator().manual_seed(8)
    data = torch.randn(1, 2, 30, dtype=torch.complex64, generator=gen)
    sky = torch.rand(1, 2, generator=gen, dtype=torch.float64)
    s = model.sample(4000, data, sky)[0]
    with torch.no_grad():
        lp_s = model.log_prob(s, data.expand(4000, 2, 30), sky.expand(4000, 2))
        u = _uniform(4000, BOUNDS, gen)
        lp_u = model.log_prob(u, data.expand(4000, 2, 30), sky.expand(4000, 2))
    assert torch.isfinite(lp_s).all()
    # Gibbs' inequality: E_q[log q] >= E_q[log p_uniform] = -log(volume); the
    # difference is KL(q || uniform) >= 0 (the sample mean is within MC error).
    vol = float(np.prod([hi - lo for lo, hi in BOUNDS]))
    assert lp_s.mean().item() > -np.log(vol) - 0.05
    assert lp_s.mean().item() > lp_u.mean().item()
