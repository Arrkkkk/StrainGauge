"""Phase 4d constants (BLUEPRINT 14.8.2 items 2 and 4): time-domain scale and usable interval.

Reads only the reference PSD and the simulator config. Writes
``docs/results/phase4d/constants.json``.

Time-domain scale
-----------------
A training-frame whitened datum ``d_w`` [F] (``to_training_frame``: Tukey window,
``dt * rfft``, band selection, division by ``sigma = sqrt(c S / (4 df))``, ramp removal)
is taken back to the segment frame by restoring the ramp ``exp(-2 pi i f before)``,
placing the F band bins on the full rfft grid (zeros elsewhere) and applying
``np.fft.irfft(., n_t)``. For bins whose real and imaginary parts are N(0, v), the
irfft output has variance ``4 F v / n_t**2`` per sample. On the Tukey plateau (w = 1)
the local power of whitened noise is ``1 / c`` times the window-averaged power that
``c`` normalises to v = 1, so v = 1 / c there. Unit variance per sample on the plateau
therefore needs::

    scale = n_t * sqrt(c) / (2 * sqrt(F))

Whitening-filter effective length L
-----------------------------------
The whitening filter of a detector is ``band_mask / sqrt(c S / (4 df))`` on the rfft
grid; its impulse response is the (zero-phase, circular) irfft. ``|h(t)|**2`` is
symmetric about t = 0, so the smallest interval holding 99.9% of its energy is
``[-tau, tau]``. L is that interval's duration, ``2 tau``, maximised over detectors.
The usable interval is ``[t_lo + L, t_hi - L]`` with ``[t_lo, t_hi]`` the Tukey plateau.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from straingauge.data import band_mask, load_config, tukey_power_correction

ROOT = Path(__file__).resolve().parents[1]
ENERGY_FRACTION = 0.99  # 14.8.2 item 4 as amended (A1, 2026-12-11); frozen text: 0.999
MERGER_MAX = 3.1  # s into the segment: 3.0 s + 0.1 s max |delta_tc|
STOP_L = 0.7  # s, frozen STOP rule
WINDOW_FIT_L = 1.675  # s, geometry: 3.6 - 2 L >= 0.25


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def grid(seg: Mapping[str, Any]) -> tuple[int, float, np.ndarray, np.ndarray]:
    """``n_t``, ``fs``, the rfft frequencies [n_t // 2 + 1] and the band mask on them."""
    fs = float(seg["sample_rate"])
    n_t = int(seg["duration"] * fs)
    f = np.fft.rfftfreq(n_t, 1.0 / fs)
    return n_t, fs, f, band_mask(f, seg["f_min"], seg["f_max"])


def time_scale(n_t: int, n_band: int, c: float) -> float:
    """Factor turning ``irfft`` of band-only whitened bins into unit variance per
    sample on the Tukey plateau: ``n_t sqrt(c) / (2 sqrt(F))``."""
    return n_t * np.sqrt(c) / (2.0 * np.sqrt(n_band))


def to_time(d_w: np.ndarray, seg: Mapping[str, Any], scale: float) -> np.ndarray:
    """Segment-frame time series [..., n_t] from training-frame whitened bins [..., F].

    Restores the ramp ``exp(-2 pi i f before)``, places the band bins on the full rfft
    grid (zeros elsewhere) and applies ``scale * irfft``.
    """
    n_t, _, f, m = grid(seg)
    full = np.zeros((*d_w.shape[:-1], f.size), dtype=complex)
    full[..., m] = d_w * np.exp(-2j * np.pi * f[m] * seg["before"])
    return scale * np.fft.irfft(full, n=n_t, axis=-1)


def plateau(seg: Mapping[str, Any]) -> tuple[float, float]:
    """Untapered part ``[alpha T / 2, T - alpha T / 2]`` of the segment, s."""
    T, a = float(seg["duration"]), float(seg["tukey_alpha"])
    return a * T / 2.0, T - a * T / 2.0


def filter_length(
    psd_freqs: np.ndarray,
    psd: np.ndarray,
    seg: Mapping[str, Any],
    fraction: float = ENERGY_FRACTION,
) -> float:
    """Duration ``2 tau`` (s) of the symmetric interval holding ``fraction`` of the
    squared impulse response of the whitening filter ``band_mask / sqrt(S)``."""
    n_t, fs, f, m = grid(seg)
    filt = np.zeros(f.size)
    filt[m] = 1.0 / np.sqrt(np.interp(f[m], psd_freqs, psd))
    h = np.fft.irfft(filt, n=n_t)
    e = h**2
    # energy within |t| <= k samples, k = 0 .. n_t / 2
    half = n_t // 2
    sym = np.empty(half + 1)
    sym[0] = e[0]
    sym[1:] = e[1 : half + 1] + e[::-1][:half]
    sym[-1] -= e[half] if n_t % 2 == 0 else 0.0  # the Nyquist lag is counted once
    cum = np.cumsum(sym) / e.sum()
    k = int(np.searchsorted(cum, fraction))
    return 2.0 * k / fs


def compute(
    sim_cfg: Mapping[str, Any], psd_path: Path, fraction: float = ENERGY_FRACTION
) -> dict[str, Any]:
    seg = sim_cfg["segment"]
    n_t, fs, f, m = grid(seg)
    c = tukey_power_correction(n_t, seg["tukey_alpha"])
    n_band = int(m.sum())
    ref = np.load(psd_path)
    dets = tuple(sim_cfg["reference_psd"]["detectors"])
    lengths = {d: filter_length(ref["freqs"], ref[d], seg, fraction) for d in dets}
    L = max(lengths.values())
    t_lo, t_hi = plateau(seg)
    return {
        "fs": fs,
        "n_t": n_t,
        "duration": float(seg["duration"]),
        "band_hz": [float(seg["f_min"]), float(seg["f_max"])],
        "n_band_bins": n_band,
        "window_factor_c": c,
        "time_scale": time_scale(n_t, n_band, c),
        "time_scale_formula": "n_t * sqrt(c) / (2 * sqrt(F))",
        "energy_fraction": fraction,
        "filter_length_definition": (
            f"duration 2*tau of the symmetric interval [-tau, tau] holding {fraction:.1%} of the "
            "squared impulse response of band_mask / sqrt(S) (irfft, zero phase), "
            "maximum over detectors"
        ),
        "filter_length_by_detector_s": lengths,
        "filter_length_s": L,
        "plateau_s": [t_lo, t_hi],
        "usable_interval_s": [t_lo + L, t_hi - L],
        "merger_max_s": MERGER_MAX,
        "stop_rule_L_max_s": STOP_L,
        "window_fit_L_max_s": WINDOW_FIT_L,
        "stop_rule_fired": bool(L > STOP_L),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--simulator-config", type=Path, default=Path("configs/phase2.yaml"))
    ap.add_argument(
        "--bank-config", type=Path, default=Path("data/kaggle_bank/phase2.yaml"),
        help="the bank's copy of the config; must hash equal to --simulator-config",
    )  # fmt: skip
    ap.add_argument(
        "--reference-psd", type=Path,
        default=Path("data/kaggle_bank/reference_psd/GW190521_074359.npz"),
    )  # fmt: skip
    ap.add_argument("--out", type=Path, default=Path("docs/results/phase4d/constants.json"))
    ap.add_argument("--energy-fraction", type=float, default=ENERGY_FRACTION)
    a = ap.parse_args(argv)
    if sha256(a.simulator_config) != sha256(a.bank_config):
        raise SystemExit("simulator config and bank config differ")
    out = compute(load_config(a.simulator_config), a.reference_psd, a.energy_fraction)
    out["inputs_sha256"] = {
        str(p): sha256(p) for p in (a.reference_psd, a.simulator_config, a.bank_config)
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in (
        "filter_length_by_detector_s", "filter_length_s", "usable_interval_s",
        "n_band_bins", "window_factor_c", "time_scale", "stop_rule_fired")}, indent=2))  # fmt: skip
    if out["stop_rule_fired"]:
        print(f"STOP: L = {out['filter_length_s']} s exceeds {STOP_L} s")
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
