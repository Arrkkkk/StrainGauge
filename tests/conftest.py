"""Shared fixtures: configuration, synthetic coloured noise and cached GWOSC data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from straingauge.data import event_gps, fetch_strain, load_config, off_source_window

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def cfg() -> dict:
    return load_config(ROOT / "configs" / "phase1.yaml")


def analytic_psd(f: np.ndarray) -> np.ndarray:
    """Smooth aLIGO-like one-sided PSD (1/Hz), steep below 20 Hz and rising above 300 Hz."""
    f = np.maximum(f, 5.0)
    return 1e-47 * ((f / 30.0) ** -8 + 2.0 + 2.0 * (f / 300.0) ** 2)


def coloured_noise(
    n: int, sample_rate: float, rng: np.random.Generator, psd_fn=analytic_psd
) -> np.ndarray:
    """Stationary Gaussian noise with one-sided PSD ``psd_fn`` (circular, length n).

    Frequency-domain components are drawn with variance ``S/(4 df)`` per real/imag
    part (BLUEPRINT.md convention), then ``x = irfft(d_f) / dt``.
    """
    dt = 1.0 / sample_rate
    df = 1.0 / (n * dt)
    f = np.fft.rfftfreq(n, dt)
    sd = np.sqrt(psd_fn(f) / (4.0 * df))
    d_f = sd * (rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size))
    d_f[0] = 0.0
    d_f[-1] = d_f[-1].real
    return np.fft.irfft(d_f, n=n) / dt


@pytest.fixture(scope="session")
def event_data(cfg):
    """Factory: download (or load cached) strain around an event for both detectors.

    Returns ``(t_trigger, {det: TimeSeries})`` covering the off-source window, the
    analysis segment and ``post`` seconds after the trigger.
    """
    cache: dict = {}

    def _load(event: str, post: float = 36.0):
        if event in cache:
            return cache[event]
        t = event_gps(event)
        start, _ = off_source_window(
            t,
            before=cfg["segment"]["before"],
            duration=cfg["off_source"]["duration"],
            gap=cfg["off_source"]["gap"],
        )
        start, end = np.floor(start), np.ceil(t + post)
        data = {
            d: fetch_strain(
                d, start, end, sample_rate=cfg["sample_rate"], cache_dir=ROOT / "data" / "cache"
            )
            for d in cfg["detectors"]
        }
        cache[event] = (t, data)
        return cache[event]

    return _load
