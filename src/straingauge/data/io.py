"""Configuration loading, event lookup and cached strain download from GWOSC."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml
from gwpy.timeseries import TimeSeries

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = Path("data/cache")


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML experiment configuration.

    Parameters
    ----------
    path : str or Path
        Path to the YAML file.

    Returns
    -------
    dict
        Parsed configuration.
    """
    with open(path) as f:
        return yaml.safe_load(f)


def event_gps(event: str) -> float:
    """Return the catalogue GPS time of an event, in GPS seconds (geocentric).

    Parameters
    ----------
    event : str
        GWOSC event name, e.g. ``"GW150914"`` or ``"GW190521_074359"``.
    """
    from gwosc.datasets import event_gps as _event_gps

    return float(_event_gps(event))


def off_source_window(
    t_trigger: float, *, before: float, duration: float, gap: float
) -> tuple[float, float]:
    """GPS interval of off-source data used for PSD estimation.

    The window ends ``gap`` seconds before the analysis segment starts, i.e. it is
    ``[t_trigger - before - gap - duration, t_trigger - before - gap]``.

    Parameters
    ----------
    t_trigger : float
        Trigger time, GPS s.
    before : float
        Seconds of analysis segment before the trigger.
    duration : float
        Off-source duration, s.
    gap : float
        Gap between off-source end and analysis-segment start, s.

    Returns
    -------
    (start, end) : tuple of float
        GPS seconds.
    """
    end = t_trigger - before - gap
    return end - duration, end


def _cache_path(cache_dir: Path, detector: str, start: float, end: float, rate: int) -> Path:
    return cache_dir / f"{detector}_{start:.3f}_{end:.3f}_{rate}.hdf5"


def fetch_strain(
    detector: str,
    gps_start: float,
    gps_end: float,
    *,
    sample_rate: int = 4096,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
) -> TimeSeries:
    """Fetch open strain data from GWOSC, caching it on disk.

    Parameters
    ----------
    detector : str
        Interferometer, ``"H1"`` or ``"L1"``.
    gps_start, gps_end : float
        GPS interval in seconds.
    sample_rate : int
        Sample rate in Hz (4096 for the analyses here).
    cache_dir : str or Path
        Directory for cached HDF5 files (git-ignored ``data/cache`` by default).

    Returns
    -------
    gwpy.timeseries.TimeSeries
        Dimensionless strain, ``(gps_end - gps_start) * sample_rate`` samples.
    """
    cache_dir = Path(cache_dir)
    path = _cache_path(cache_dir, detector, gps_start, gps_end, sample_rate)
    if path.exists():
        logger.info("Loading cached strain %s", path)
        return TimeSeries.read(path, format="hdf5")
    logger.info("Downloading %s strain %.3f-%.3f", detector, gps_start, gps_end)
    ts = TimeSeries.fetch_open_data(detector, gps_start, gps_end, sample_rate=sample_rate)
    cache_dir.mkdir(parents=True, exist_ok=True)
    ts.write(path, format="hdf5")
    return ts
