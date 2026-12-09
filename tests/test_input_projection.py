"""Helpers of the exploratory input-projection analysis on synthetic data."""

from __future__ import annotations

import numpy as np
import pytest
from test_calibration_scale import _script


@pytest.fixture(scope="module")
def ip():
    return _script("analyse_input_projection")


def _weights(rng, d=2, k=6, f=10):
    return rng.normal(size=(d, k, 2 * f))


def test_row_space_projection_and_missing_snr(ip):
    rng = np.random.default_rng(1)
    w = _weights(rng)
    bases = ip.row_space_bases(w)
    for q, wd in zip(bases, w, strict=True):
        np.testing.assert_allclose(q.T @ q, np.eye(q.shape[1]), atol=1e-12)
        np.testing.assert_allclose(q @ (q.T @ wd.T), wd.T, atol=1e-12)  # rows are kept
    # a signal built inside the row space keeps all its SNR
    coef = rng.normal(size=(2, 6))
    x = np.stack([coef[d] @ w[d] for d in range(2)])  # [D, 2F]
    h_in = (x[:, :10] + 1j * x[:, 10:])[None]
    m = ip.snr_before_after(h_in, bases)
    np.testing.assert_allclose(m["ratio"], 1.0, atol=1e-12)
    assert m["missing"][0] < 1e-6
    # a random signal: before^2 = after^2 + missing^2, and the after-SNR matches a direct
    # least-squares projection onto the rows
    h = rng.normal(size=(3, 2, 10)) + 1j * rng.normal(size=(3, 2, 10))
    m = ip.snr_before_after(h, bases)
    np.testing.assert_allclose(m["before"] ** 2, m["after"] ** 2 + m["missing"] ** 2)
    np.testing.assert_allclose(m["before"], np.sqrt(np.sum(np.abs(h) ** 2, axis=(1, 2))))
    xr = ip.real_split(h)
    direct = sum(
        np.sum((w[d].T @ np.linalg.lstsq(w[d].T, xr[:, d].T, rcond=None)[0]) ** 2, axis=0)
        for d in range(2)
    )
    np.testing.assert_allclose(m["after"] ** 2, direct)
    assert np.all(m["ratio"] < 1)


def test_fisher_identity_projection_and_toy_signal(ip):
    """F_P equals F when P is the identity; the Fisher matrix of a toy signal matches its
    analytic value; central differences recover the analytic derivatives."""
    rng = np.random.default_rng(2)
    f = 12
    freqs = np.linspace(20.0, 200.0, f)
    amp = rng.uniform(0.5, 1.5, size=(2, f))

    def signal(p):  # amplitude A, time shift t, phase phi
        a, t, phi = p
        return a * amp * np.exp(-2j * np.pi * freqs * t + 1j * phi)

    p0 = np.array([2.0, 0.003, 0.4])
    dh, one = ip.central_derivatives(signal, p0, np.array([1e-4, 1e-7, 1e-4]))
    assert one == []
    analytic = np.stack(
        [
            signal(p0) / p0[0],
            -2j * np.pi * freqs * signal(p0),
            1j * signal(p0),
        ]
    )
    np.testing.assert_allclose(dh, analytic, rtol=1e-6, atol=1e-9)
    f_full = ip.fisher(dh)
    eye = [np.eye(2 * f), np.eye(2 * f)]
    np.testing.assert_allclose(ip.fisher(dh, eye), f_full, rtol=1e-12)
    a2 = np.sum(amp**2)
    np.testing.assert_allclose(f_full[0, 0], a2, rtol=1e-6)  # <h/A, h/A>
    np.testing.assert_allclose(f_full[2, 2], p0[0] ** 2 * a2, rtol=1e-6)  # <i h, i h>
    np.testing.assert_allclose(f_full[0, 2], 0.0, atol=1e-6)  # amplitude and phase decouple
    # a strict projection can only lose information: F - F_P is positive semidefinite
    bases = ip.row_space_bases(_weights(rng, f=f, k=8))
    assert np.linalg.eigvalsh(f_full - ip.fisher(dh, bases)).min() > -1e-9
    # one-sided differences where the central step is infeasible
    dh1, one = ip.central_derivatives(
        signal, p0, np.array([1e-4, 1e-7, 1e-4]), lambda p: p[0] <= p0[0]
    )
    assert one == [0]
    np.testing.assert_allclose(dh1[0], analytic[0], rtol=1e-6)


def test_regularisation_ratio_split_and_spearman(ip):
    f = np.diag([4.0, 1e-8, 9.0])
    f_p = np.diag([1.0, 1e-8, 9.0])
    prior = np.array([10.0, 1.0, 10.0])
    c, c_p, need = ip.regularised_covariances(f, f_p, prior)
    assert need == [1]
    np.testing.assert_allclose(np.diag(c), 1 / (np.diag(f) + prior**-2.0))
    r = ip.predicted_ratio(c, c_p, k=3)
    assert r[0] == pytest.approx(np.sqrt((1 / (1 + 0.01)) / (1 / (4 + 0.01))))
    assert r[2] == pytest.approx(1.0)
    _, _, none = ip.regularised_covariances(np.eye(3), np.eye(3), prior)
    assert none == []

    def row(i, pred, ratio, shift):
        return {
            "row": i,
            "predicted": dict.fromkeys(ip.STAGE, 1.0) | {"chi_eff": pred},
            "measured": {p: {"std_ratio": ratio, "median_shift": shift} for p in ip.STAGE},
        }

    rows = [row(1, 1.2, 1.5, 0.6), row(2, 1.0, 1.0, 0.1), row(3, 1.04, 1.3, 0.0)]
    s = ip.split_rows(rows, 1.03)
    assert s["loses"]["rows"] == [1, 3] and s["keeps"]["rows"] == [2]
    assert s["loses"]["pairs_measured_above_wide"] == 10
    assert s["loses"]["rows_shift_above"] == 1
    assert ip.split_rows(rows, 1.05)["loses"]["rows"] == [1]
    assert ip.spearman([1, 2], [2, 1])["rho"] is None
    assert ip.spearman([1, 2, 3], [3, 2, 1])["rho"] == pytest.approx(-1.0)
    np.testing.assert_allclose(
        list(ip.missing_fractions(np.array([0.1, 0.6, 1.5, 4.0])).values()), [0.75, 0.5, 0.25, 0.25]
    )
