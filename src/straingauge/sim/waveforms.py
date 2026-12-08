"""IMRPhenomD waveform generation, waveform bank and SVD compression (BLUEPRINT.md 8.2).

Merger-time convention
----------------------
Waveforms come from PyCBC's frequency-domain ``get_fd_waveform`` (IMRPhenomD,
aligned spins, (2,2) mode only). In that convention the coalescence time is t = 0:
the peak of the analytic-signal envelope of the inverse transform lies within a few
ms of t = 0 (measured -2 to -3 ms for the lowest-mass corner of the prior). The
waveform is therefore "anchored" at t = 0, and a time shift t0 is applied in the
frequency domain as ``h(f) exp(-2 pi i f t0)``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import multiprocessing as mp
import os
import platform
import shutil
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def fd_waveform(
    chirp_mass: float,
    mass_ratio: float,
    chi1z: float,
    chi2z: float,
    *,
    delta_f: float,
    f_lower: float,
    distance: float = 1.0,
    inclination: float = 0.0,
    phase: float = 0.0,
    approximant: str = "IMRPhenomD",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Plus and cross polarisations from PyCBC on a grid starting at f = 0.

    Parameters
    ----------
    chirp_mass : float
        Detector-frame chirp mass, Msun.
    mass_ratio : float
        ``q = m2 / m1 <= 1``.
    chi1z, chi2z : float
        Aligned dimensionless spins.
    delta_f, f_lower : float
        Frequency resolution and starting frequency, Hz.
    distance : float
        Luminosity distance, Mpc.
    inclination, phase : float
        Inclination and coalescence phase, rad.
    approximant : str
        LAL approximant; only IMRPhenomD is in scope.

    Returns
    -------
    freqs, hp, hc : ndarray
        Frequencies (Hz) and complex polarisations (1/Hz), shape (n_freq,).
    """
    from pycbc.waveform import get_fd_waveform

    from .priors import component_masses

    m1, m2 = component_masses(chirp_mass, mass_ratio)
    hp, hc = get_fd_waveform(
        approximant=approximant,
        mass1=float(m1),
        mass2=float(m2),
        spin1z=float(chi1z),
        spin2z=float(chi2z),
        delta_f=delta_f,
        f_lower=f_lower,
        distance=distance,
        inclination=inclination,
        coa_phase=phase,
    )
    return hp.sample_frequencies.numpy(), hp.numpy(), hc.numpy()


def group_delay(freqs: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Time-frequency relation ``t(f) = -(1 / 2 pi) d(arg h) / df`` in s.

    For ``h(f) = A(f) exp(i Psi(f))`` the stationary-phase time at which frequency
    ``f`` is emitted is ``-Psi'(f) / (2 pi)`` relative to the waveform's t = 0.
    Bins with ``h = 0`` return NaN.
    """
    nz = np.abs(h) > 0
    t = np.full(len(freqs), np.nan)
    psi = np.unwrap(np.angle(h[nz]))
    t[nz] = -np.gradient(psi, freqs[nz]) / (2 * np.pi)
    return t


def envelope_peak_time(h: np.ndarray, delta_f: float) -> float:
    """Time (s, in ``[-T/2, T/2)``, ``T = 1/delta_f``) of the peak of ``|h(t)|``.

    Uses the analytic signal, i.e. the complex inverse FFT of the one-sided series.
    """
    n = 2 * (len(h) - 1)
    full = np.zeros(n, dtype=complex)
    full[: len(h)] = h
    k = int(np.argmax(np.abs(np.fft.ifft(full))))
    t = k / (n * delta_f)
    period = 1.0 / delta_f
    return t - period if t >= period / 2 else t


def duration_from(
    chirp_mass: float,
    mass_ratio: float,
    chi1z: float,
    chi2z: float,
    *,
    f_start: float,
    delta_f: float = 1.0 / 256.0,
    approximant: str = "IMRPhenomD",
) -> float:
    """Time from frequency ``f_start`` to the envelope peak, s, from the actual phase.

    The waveform is generated from below ``f_start`` with fine ``delta_f`` so the
    group delay at ``f_start`` is well resolved and not affected by tapering.
    """
    f, hp, _ = fd_waveform(
        chirp_mass,
        mass_ratio,
        chi1z,
        chi2z,
        delta_f=delta_f,
        f_lower=0.75 * f_start,
        approximant=approximant,
    )
    t_start = float(np.interp(f_start, f, group_delay(f, hp)))
    return envelope_peak_time(hp, delta_f) - t_start


# --------------------------------------------------------------------------- bank


def band_frequencies(f_min: float, f_max: float, delta_f: float) -> np.ndarray:
    """Band grid ``f_min, f_min + df, ..., f_max`` (1,969 bins for 20-512 Hz at 0.25 Hz)."""
    n = int(round((f_max - f_min) / delta_f)) + 1
    return f_min + delta_f * np.arange(n)


def band_waveform(theta: np.ndarray, wcfg: Mapping[str, Any], band: np.ndarray) -> np.ndarray:
    """Bank row for intrinsic ``theta = (Mc, q, chi1z, chi2z)``: ``h_+`` at iota = 0, phi = 0.

    For aligned-spin (2,2)-only waveforms at zero inclination ``h_x = -i h_+`` exactly,
    so this single complex series carries the full intrinsic dependence. It is the
    plus polarisation at ``wcfg["reference_distance"]`` Mpc, restricted to ``band``,
    with coalescence at t = 0 (see the module docstring).
    """
    f, hp, _ = fd_waveform(
        *map(float, theta),
        delta_f=wcfg["delta_f"],
        f_lower=wcfg["f_lower"],
        distance=wcfg["reference_distance"],
        approximant=wcfg["approximant"],
    )
    k0 = int(round(band[0] / wcfg["delta_f"]))
    out = np.zeros(len(band), dtype=complex)
    seg = hp[k0 : k0 + len(band)]
    out[: len(seg)] = seg
    return out


def _shard_params(cfg: Mapping[str, Any], index: int, size: int) -> np.ndarray:
    from .priors import INTRINSIC_KEYS, priors_from_config

    intrinsic, _ = priors_from_config(cfg)
    rng = np.random.default_rng([int(cfg["bank"]["seed"]), index])
    draw = intrinsic.sample(size, rng)
    return np.stack([draw[k] for k in INTRINSIC_KEYS], axis=1)


def _write_shard(job: tuple[dict, int, int, str]) -> str:
    """Generate and atomically write one shard (worker entry point)."""
    import h5py

    from .priors import INTRINSIC_KEYS

    cfg, index, size, out_dir = job
    path = Path(out_dir) / f"shard_{index:05d}.h5"
    if path.exists():
        return path.name
    seg, wcfg = cfg["segment"], cfg["waveform"]
    band = band_frequencies(seg["f_min"], seg["f_max"], wcfg["delta_f"])
    params = _shard_params(cfg, index, size)
    h = np.stack([band_waveform(p, wcfg, band) for p in params]).astype(np.complex64)
    tmp = path.with_suffix(".tmp")
    with h5py.File(tmp, "w") as f:
        f.create_dataset("params", data=params)
        f.create_dataset("h", data=h)
        f.attrs["param_names"] = list(INTRINSIC_KEYS)
        f.attrs["shard_index"] = index
    tmp.rename(path)
    return path.name


def _write_compressed_shard(job: tuple[dict, int, int, str, str, int]) -> str:
    """Generate one shard raw into a temporary file, compress it with the saved basis,
    write coefficients up to ``store_rank`` (complex64), norms and params, then delete
    the temporary raw file (worker entry point; resumable)."""
    import h5py

    from .priors import INTRINSIC_KEYS

    cfg, index, size, out_dir, basis_path, store_rank = job
    out = Path(out_dir)
    path = out / f"shard_{index:05d}.h5"
    if path.exists():
        return path.name
    raw_tmp = out / f"shard_{index:05d}.raw.tmp"
    seg, wcfg = cfg["segment"], cfg["waveform"]
    band = band_frequencies(seg["f_min"], seg["f_max"], wcfg["delta_f"])
    params = _shard_params(cfg, index, size)
    with h5py.File(raw_tmp, "w") as f:
        f.create_dataset(
            "h", data=np.stack([band_waveform(p, wcfg, band) for p in params]).astype(np.complex64)
        )
    with h5py.File(raw_tmp, "r") as f:
        raw = f["h"][:]
    basis = SVDBasis.load(basis_path)
    coeffs, norms = basis.compress(raw, rank=store_rank)
    tmp = path.with_suffix(".tmp")
    with h5py.File(tmp, "w") as f:
        f.create_dataset("params", data=params)
        f.create_dataset("coeffs", data=coeffs.astype(np.complex64))
        f.create_dataset("norms", data=norms)
        f.attrs["param_names"] = list(INTRINSIC_KEYS)
        f.attrs["shard_index"] = index
        f.attrs["rank_stored"] = store_rank
    tmp.rename(path)
    raw_tmp.unlink()
    return path.name


def compressed_bytes_per_waveform(store_rank: int) -> int:
    """complex64 coefficients + float64 norm + 4 float64 parameters."""
    return 8 * store_rank + 8 + 4 * 8


def estimate_disk(
    n_remaining: int, shard_size: int, n_bins: int, store_rank: int, workers: int
) -> int:
    """Bytes needed: final compressed shards plus one raw complex64 temporary shard
    per concurrent worker."""
    final = n_remaining * compressed_bytes_per_waveform(store_rank)
    raw_peak = min(workers, -(-n_remaining // shard_size)) * shard_size * n_bins * 8
    return final + raw_peak


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def config_hash(cfg: Mapping[str, Any]) -> str:
    """SHA-256 of the prior, waveform and segment blocks (canonical JSON)."""
    blob = json.dumps(
        {k: cfg[k] for k in ("priors", "waveform", "segment")}, sort_keys=True
    ).encode()
    return hashlib.sha256(blob).hexdigest()


def package_versions() -> dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version

    out = {"python": platform.python_version()}
    for pkg in ("straingauge", "numpy", "scipy", "h5py", "pycbc", "lalsuite"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = "missing"
    return out


def generate_bank(
    cfg: Mapping[str, Any],
    *,
    n: int | None = None,
    out_dir: str | Path | None = None,
    workers: int | None = None,
    compress: str | Path | None = None,
    store_rank: int | None = None,
) -> Path:
    """Generate (or resume) the waveform bank as HDF5 shards plus ``manifest.json``.

    Shard ``i`` draws its parameters from ``default_rng([seed, i])``, so any subset of
    shards can be regenerated independently and the result does not depend on the
    number of workers. Existing shards are skipped (resumable); shards are written to
    a temporary name and renamed when complete.

    Parameters
    ----------
    cfg : mapping
        Phase 2 config (``priors``, ``segment``, ``waveform``, ``bank`` blocks).
    n : int, optional
        Number of waveforms; default ``cfg["bank"]["n"]``.
    out_dir : path, optional
        Output directory; default ``cfg["bank"]["out_dir"]``.
    workers : int, optional
        Processes; default ``cfg["bank"]["workers"]`` (0 = all CPUs).
    compress : path, optional
        Saved :class:`SVDBasis`. If given, each shard is generated raw into a temporary
        file, compressed, and only coefficients (up to ``store_rank``, complex64),
        whitened norms and parameters are kept. Default output directory is
        ``cfg["bank"]["compressed_out_dir"]``. Refuses to start unless at least twice
        the estimated disk need (:func:`estimate_disk`) is free.
    store_rank : int, optional
        Coefficients kept per waveform; default ``cfg["svd"]["store_rank"]``.

    Returns
    -------
    Path
        The manifest path.
    """
    bcfg, seg, wcfg = cfg["bank"], cfg["segment"], cfg["waveform"]
    n = int(n or bcfg["n"])
    default_out = bcfg["compressed_out_dir"] if compress else bcfg["out_dir"]
    out = Path(out_dir or default_out)
    out.mkdir(parents=True, exist_ok=True)
    size = int(bcfg["shard_size"])
    sizes = [min(size, n - i * size) for i in range(-(-n // size))]
    workers = int(workers if workers is not None else bcfg["workers"]) or os.cpu_count() or 1
    n_bins = len(band_frequencies(seg["f_min"], seg["f_max"], wcfg["delta_f"]))
    if compress:
        store_rank = int(store_rank or cfg["svd"]["store_rank"])
        basis = SVDBasis.load(compress)
        if len(basis.vh) < store_rank:
            raise ValueError(f"basis holds {len(basis.vh)} vectors < store_rank {store_rank}")
        for p in out.glob("shard_*.raw.tmp"):  # leftovers of an interrupted run (ours)
            p.unlink()
        todo = [s for i, s in enumerate(sizes) if not (out / f"shard_{i:05d}.h5").exists()]
        need = estimate_disk(sum(todo), size, n_bins, store_rank, workers)
        free = shutil.disk_usage(out).free
        logger.info("Disk: need %.2f GB (estimate), free %.2f GB", need / 1e9, free / 1e9)
        if free < 2 * need:
            raise RuntimeError(
                f"Need 2 x {need / 1e9:.2f} GB free for the compressed bank, have "
                f"{free / 1e9:.2f} GB. Free space or reduce --workers."
            )
        jobs = [(dict(cfg), i, s, str(out), str(compress), store_rank) for i, s in enumerate(sizes)]
        worker_fn = _write_compressed_shard
    else:
        jobs = [(dict(cfg), i, s, str(out)) for i, s in enumerate(sizes)]
        worker_fn = _write_shard
    t0 = time.perf_counter()
    if workers == 1:
        names = [worker_fn(j) for j in jobs]
    else:
        with mp.get_context("spawn").Pool(workers) as pool:
            names = list(pool.imap(worker_fn, jobs))
    elapsed = time.perf_counter() - t0
    manifest = {
        "n": n,
        "shard_size": size,
        "shards": names,
        "seed": int(bcfg["seed"]),
        "shard_seed_rule": "numpy.random.default_rng([seed, shard_index])",
        "param_names": ["chirp_mass", "mass_ratio", "chi1z", "chi2z"],
        "waveform": dict(wcfg),
        "frequency_grid": {
            "f_min": seg["f_min"],
            "f_max": seg["f_max"],
            "delta_f": wcfg["delta_f"],
            "n_bins": len(band_frequencies(seg["f_min"], seg["f_max"], wcfg["delta_f"])),
        },
        "content": "h_plus at inclination 0, phase 0, reference distance; h_cross = -i h_plus",
        "merger_time": "coalescence at t = 0 (PyCBC frequency-domain convention)",
        "config_sha256": config_hash(cfg),
        "versions": package_versions(),
        "generation_seconds": round(elapsed, 1),
        "workers": workers,
    }
    if compress:
        sv = cfg["svd"]
        n_tr, n_va, n_te = sv["n_train"], sv["n_validation"], sv["n_test"]
        manifest.update(
            format="svd",
            content="SVD coefficients (complex64) of whitened unit-norm h_plus at iota = 0, "
            "phase 0, reference distance, plus whitened norms; see SVDBasis",
            basis_path=str(compress),
            basis_sha256=file_sha256(compress),
            rank_stored=store_rank,
            default_rank=int(cfg["bank"]["default_rank"]),
            min_rank_meeting_targets=int(basis.rank),
            svd_index_ranges={
                "train": [0, n_tr],
                "validation": [n_tr, n_tr + n_va],
                "test": [n_tr + n_va, n_tr + n_va + n_te],
            },
        )
    path = out / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2))
    logger.info(
        "Bank of %d waveforms in %d shards written to %s (%.1f s)", n, len(names), out, elapsed
    )
    return path


def load_bank(out_dir: str | Path, *, limit: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Read ``(params [n, 4], h [n, n_bins] complex64)`` from a bank directory.

    Shards are read in manifest order (or, without a manifest, completed shards in
    index order) until ``limit`` waveforms are loaded.
    """
    import h5py

    out = Path(out_dir)
    man_path = out / "manifest.json"
    if man_path.exists():
        names = json.loads(man_path.read_text())["shards"]
    else:  # bank still being generated: use the completed shards in index order
        names = sorted(p.name for p in out.glob("shard_*.h5"))
        logger.warning("No manifest in %s; reading %d completed shards", out, len(names))
    params, hs, total = [], [], 0
    for name in names:
        with h5py.File(out / name, "r") as f:
            params.append(f["params"][:])
            hs.append(f["h"][:])
        total += len(params[-1])
        if limit is not None and total >= limit:
            break
    p, h = np.concatenate(params), np.concatenate(hs)
    return (p, h) if limit is None else (p[:limit], h[:limit])


def load_compressed_bank(
    out_dir: str | Path,
    basis: SVDBasis,
    *,
    rank: int | None = None,
    indices: slice | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Read a compressed bank and decompress on demand at ``rank``.

    Parameters
    ----------
    out_dir : path
        Directory with ``manifest.json`` and compressed shards.
    basis : SVDBasis
        The basis whose SHA-256 is in the manifest (checked by the caller).
    rank : int, optional
        Coefficients used, ``<= rank_stored``; default the manifest's ``default_rank``.
    indices : slice, optional
        Global waveform indices to return; default all.

    Returns
    -------
    params : ndarray, shape (m, 4)
    h : ndarray of complex128, shape (m, n_bins)
        Reconstructed waveforms (1/Hz), amplitude restored from the stored norms.
    """
    import h5py

    out = Path(out_dir)
    man = json.loads((out / "manifest.json").read_text())
    r = int(rank or man.get("default_rank", basis.rank))
    if r > man["rank_stored"]:
        raise ValueError(f"rank {r} > rank_stored {man['rank_stored']}")
    sel = indices or slice(0, man["n"])
    start, stop = sel.start or 0, sel.stop if sel.stop is not None else man["n"]
    size = man["shard_size"]
    params, hs = [], []
    for k in range(start // size, -(-stop // size)):
        lo, hi = max(start - k * size, 0), min(stop - k * size, size)
        with h5py.File(out / man["shards"][k], "r") as f:
            params.append(f["params"][lo:hi])
            c = f["coeffs"][lo:hi, :r].astype(complex)
            hs.append(basis.decompress(c, f["norms"][lo:hi]))
    return np.concatenate(params), np.concatenate(hs)


def main(argv: list[str] | None = None) -> None:
    from straingauge.data import load_config

    ap = argparse.ArgumentParser(description="Generate the IMRPhenomD waveform bank.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--n", type=int, help="number of waveforms (default from config)")
    ap.add_argument("--out", help="output directory (default from config)")
    ap.add_argument("--workers", type=int, help="processes (0 = all CPUs)")
    ap.add_argument("--compress", help="saved SVD basis (.npz): write a compressed bank")
    ap.add_argument("--store-rank", type=int, help="coefficients kept (default from config)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    generate_bank(
        load_config(args.config),
        n=args.n,
        out_dir=args.out,
        workers=args.workers,
        compress=args.compress,
        store_rank=args.store_rank,
    )


# --------------------------------------------------------------------------- SVD


def load_compressed_coefficients(
    out_dir: str | Path,
    ranges: Sequence[tuple[int, int]],
    *,
    rank: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read compressed-bank rows without decompressing them.

    Parameters
    ----------
    out_dir : path
        Directory with ``manifest.json`` and compressed shards.
    ranges : sequence of (start, stop)
        Half-open global index ranges, concatenated in the order given.
    rank : int, optional
        Coefficients kept, ``<= rank_stored``; default the manifest's ``default_rank``.

    Returns
    -------
    params : ndarray, shape (m, 4)
    coeffs : ndarray of complex64, shape (m, rank)
    norms : ndarray of float64, shape (m,)
    """
    import h5py

    out = Path(out_dir)
    man = json.loads((out / "manifest.json").read_text())
    r = int(rank or man["default_rank"])
    if r > man["rank_stored"]:
        raise ValueError(f"rank {r} > rank_stored {man['rank_stored']}")
    size = man["shard_size"]
    params, coeffs, norms = [], [], []
    for start, stop in ranges:
        if not 0 <= start < stop <= man["n"]:
            raise ValueError(f"range ({start}, {stop}) outside the bank of {man['n']}")
        for k in range(start // size, -(-stop // size)):
            lo, hi = max(start - k * size, 0), min(stop - k * size, size)
            with h5py.File(out / man["shards"][k], "r") as f:
                params.append(f["params"][lo:hi])
                coeffs.append(f["coeffs"][lo:hi, :r])
                norms.append(f["norms"][lo:hi])
    return np.concatenate(params), np.concatenate(coeffs), np.concatenate(norms)


def whitening_weights(psd: np.ndarray, delta_f: float) -> np.ndarray:
    """``1 / sqrt(S / (4 df))``: multiplying by this whitens per BLUEPRINT.md 6.3.

    The window power correction ``c`` is a global scale and does not change an SVD
    basis or a mismatch, so it is omitted here.
    """
    return 1.0 / np.sqrt(psd / (4.0 * delta_f))


def mismatch(
    h: np.ndarray, h_hat: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Mismatch between waveforms under a PSD (given as whitening weights).

    Parameters
    ----------
    h, h_hat : ndarray of complex, shape (n, n_bins)
        Waveforms on the same band grid.
    weights : ndarray, shape (n_bins,)
        :func:`whitening_weights` of the PSD.

    Returns
    -------
    plain : ndarray, shape (n,)
        ``1 - Re<h, h_hat> / sqrt(<h, h><h_hat, h_hat>)`` (no maximisation).
    phase_max : ndarray, shape (n,)
        Same with ``|<h, h_hat>|`` (maximised over a constant phase).
    """
    a, b = h * weights, h_hat * weights
    ip = np.sum(np.conj(a) * b, axis=-1)
    norm = np.sqrt(np.sum(np.abs(a) ** 2, axis=-1) * np.sum(np.abs(b) ** 2, axis=-1))
    return 1.0 - ip.real / norm, 1.0 - np.abs(ip) / norm


class SVDBasis:
    """Complex SVD basis of whitened, unit-norm waveforms.

    ``compress`` whitens with fixed weights, stores the whitened norm separately and
    projects the unit-norm waveform onto the first ``rank`` right-singular vectors;
    ``decompress`` restores the amplitude and un-whitens.

    Parameters
    ----------
    vh : ndarray of complex, shape (max_rank, n_bins)
        Orthonormal basis rows (descending singular value).
    weights : ndarray, shape (n_bins,)
        Whitening weights used for fitting.
    singular_values : ndarray, shape (max_rank,)
    rank : int, optional
        Number of basis vectors used; default all.
    """

    def __init__(
        self,
        vh: np.ndarray,
        weights: np.ndarray,
        singular_values: np.ndarray,
        rank: int | None = None,
    ) -> None:
        self.vh = vh
        self.weights = weights
        self.singular_values = singular_values
        self.rank = int(rank or len(vh))

    @classmethod
    def fit(cls, h: np.ndarray, weights: np.ndarray, max_rank: int, chunk: int = 5000) -> SVDBasis:
        """Fit on ``h`` (n, n_bins) via the Gram matrix ``X^H X`` in complex128."""
        n_bins = h.shape[1]
        gram = np.zeros((n_bins, n_bins), dtype=complex)
        for i in range(0, len(h), chunk):
            x = h[i : i + chunk].astype(complex) * weights
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            gram += x.conj().T @ x
        evals, evecs = np.linalg.eigh(gram)
        order = np.argsort(evals)[::-1][:max_rank]
        vh = evecs[:, order].conj().T  # rows: x ≈ c @ vh with c = x @ vh^H
        return cls(vh, weights, np.sqrt(np.clip(evals[order], 0, None)))

    def compress(self, h: np.ndarray, rank: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(coefficients [n, rank], whitened norms [n])``."""
        r = int(rank or self.rank)
        x = h.astype(complex) * self.weights
        norms = np.linalg.norm(x, axis=-1)
        return (x / norms[..., None]) @ self.vh[:r].conj().T, norms

    def decompress(self, coeffs: np.ndarray, norms: np.ndarray) -> np.ndarray:
        """Waveforms (n, n_bins) from coefficients and norms."""
        r = coeffs.shape[-1]
        return (coeffs @ self.vh[:r]) * norms[..., None] / self.weights

    def fitting_mismatch_curve(self, h: np.ndarray, ranks: np.ndarray) -> np.ndarray:
        """Mismatch on the fitting PSD for each rank, shape (len(ranks), n).

        The reconstruction is an orthogonal projection of the unit-norm whitened
        waveform, so ``<x, x_r> = |c_{1:r}|^2`` and the mismatch is ``1 - |c_{1:r}|``.
        """
        c, _ = self.compress(h, rank=int(max(ranks)))
        cum = np.sqrt(np.cumsum(np.abs(c) ** 2, axis=-1))
        return np.stack([1.0 - cum[:, r - 1] for r in ranks])

    def mismatch_curve(self, h: np.ndarray, ranks: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Plain mismatch under any PSD for each rank, shape (len(ranks), n)."""
        c, norms = self.compress(h, rank=int(max(ranks)))
        h = h.astype(complex)
        return np.stack([mismatch(h, self.decompress(c[:, :r], norms), weights)[0] for r in ranks])

    def save(self, path: str | Path, store_rank: int | None = None, **meta: Any) -> None:
        """Save the first ``store_rank`` (default ``rank``) vectors; ``rank`` is the
        default rank used by :meth:`compress` after loading."""
        k = int(store_rank or self.rank)
        np.savez(
            path,
            vh=self.vh[:k],
            weights=self.weights,
            singular_values=self.singular_values[:k],
            rank=self.rank,
            meta=json.dumps(meta),
        )

    @classmethod
    def load(cls, path: str | Path) -> SVDBasis:
        d = np.load(path)
        return cls(d["vh"], d["weights"], d["singular_values"], int(d["rank"]))


def select_rank(
    curve: np.ndarray, ranks: np.ndarray, median_target: float, p99_target: float
) -> int | None:
    """Smallest rank whose median and 99th-percentile mismatch meet both targets."""
    for r, mm in zip(ranks, curve, strict=True):
        if np.median(mm) < median_target and np.percentile(mm, 99) < p99_target:
            return int(r)
    return None


if __name__ == "__main__":
    main()
